"""Prepare benchmark banks from the published nanoTabPFN, nanoTabICL, and Kumo priors."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import importlib.util
import json
from pathlib import Path
import sys

import h5py
import numpy as np
import torch

from nanokumo.model import _sha256

from benchmark import MAX_CLASSES
from train.train import standardize_episode

PFN_DUMP_SHA256 = "410707b2205cf3bb4d9587fb79a7778e9cd0f1101d8daee81226ba5d40c70823"
ICL_REVISION = "4a7f9c7648f05c3efb34555e088105405a707469"
KUMO_REVISION = "3a487949e8ef16b22646f36bdfbae9c52344653b"
ROWS, COLS = 150, 5
SOURCES = ("pfn-dump", "icl-dump", "kumo-stage1")


@lru_cache(maxsize=None)
def _load_source(path: Path):
    spec = importlib.util.spec_from_file_location(f"_published_{path.parent.name}_{path.stem}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _binary_batches(dump: h5py.File, steps: int, batch_size: int, seed: int):
    splits = dump["single_eval_pos"][:].reshape(-1)
    rows = dump["num_datapoints"][:].reshape(-1)
    features = dump["num_features"][:].reshape(-1)
    assert len(splits) == len(rows) == len(features) == len(dump["X"]) == len(dump["y"])
    assert dump["max_num_classes"][0] == 2
    labels = dump["y"][:, :ROWS]
    observed = np.arange(ROWS)[None, :] < splits[:, None]
    valid = (rows == ROWS) & (features == COLS) & (splits >= 2) & (splits < ROWS)
    valid &= ((labels == 0) | (labels == 1)).all(axis=1)
    for label in (0, 1):
        valid &= ((labels == label) & observed).any(axis=1)
    rng = np.random.default_rng(seed)
    batches = []
    for support in np.unique(splits[valid]):
        indices = rng.permutation(np.flatnonzero(valid & (splits == support)))
        count = len(indices) // batch_size * batch_size
        batches.append(indices[:count].reshape(-1, batch_size))
    batches = np.concatenate(batches, axis=0)
    assert steps <= len(batches), f"Published dump supplies {len(batches)} complete batches"
    chosen = batches[rng.permutation(len(batches))[:steps]]
    return chosen, splits[chosen[:, 0]], labels


def _icl_batch(job):
    path, seed, step, support, batch_size = job
    stream = np.random.SeedSequence([seed, step])
    np.random.seed(stream.generate_state(1)[0])
    torch.manual_seed(int(stream.generate_state(1, dtype=np.uint64)[0]))
    rng = np.random.default_rng(stream.spawn(1)[0])
    prior = _load_source(path)
    x = np.empty((batch_size, ROWS, COLS), dtype=np.float32)
    y = np.empty((batch_size, ROWS), dtype=np.uint8)
    for i in range(batch_size):
        data = prior.rand_dataset_filtered([0] * COLS, [2], ROWS)
        labels = data["y_0"].reshape(-1).numpy()
        order = rng.permutation(ROWS)
        classes, first = np.unique(labels[order], return_index=True)
        assert np.array_equal(classes, [0, 1])
        mandatory = order[first]
        remaining = order[~np.isin(order, mandatory)]
        context = rng.permutation(np.concatenate((mandatory, remaining[:support - 2])))
        order = np.concatenate((context, remaining[support - 2:]))
        features = torch.cat([data[f"x_{col}"] for col in range(COLS)], dim=-1)
        x[i], y[i] = features.numpy()[order], labels[order]
    return x, y, np.zeros((batch_size, COLS), dtype=bool), support


def _raw_features(x: torch.Tensor, train_size: int) -> torch.Tensor:
    # Keep raw category codes for the benchmark's support-vocabulary transform.
    return x


@lru_cache(maxsize=1)
def _kumo_prior(path: Path):
    loader = _load_source(path / "loader.py")
    loader._standardize_features = _raw_features
    prior = _load_source(path / "prior.py").make_prior(
        loader.Task.classification,
        relabel_prob=0,
        coarsen_prob=0,
        high_cardinality_prob=0,
        near_empty_missingness_prob=0,
        latent_driver_missingness_prob=0,
        softmax_argmax_prob=0,
    )
    return loader.PriorDataset, prior


def _kumo_batch(job):
    path, seed, step, batch_size = job
    dataset_type, prior = _kumo_prior(path)
    dataset = dataset_type(
        prior=prior, batch_size=batch_size, group_size=batch_size,
        min_rows=1024, max_rows=1024, min_train_size=0.3, max_train_size=0.9,
        replay_small=False, seed=seed + step, rank=0, world_size=1, keep_trivial_prob=0,
    )
    group, = next(iter(dataset))
    return group.x.numpy(), group.y.numpy(), group.categorical_mask.numpy(), group.train_size


def _write_batch(bank, step, source, batch, prior_class_limit):
    x, y, categorical, support = batch
    x = torch.from_numpy(x.astype(np.float32, copy=False))
    cat_mask = torch.from_numpy(categorical)
    standardized = standardize_episode(x, support, cat_mask)
    assert not standardized.isinf().any()
    n_classes = int(y.max()) + 1
    assert 2 <= n_classes <= prior_class_limit and y.min() == 0
    for labels in y:
        classes = np.unique(labels[:support])
        assert len(classes) >= 2 and np.array_equal(classes, np.arange(len(classes)))
        assert np.isin(labels[support:], classes).all()
    group = bank.create_group(f"{step:06d}")
    group.attrs.update(
        rows=x.shape[1], cols=x.shape[2], support=support,
        n_classes=n_classes, recipe=source,
    )
    group.create_dataset("X", data=standardized.numpy(), compression="lzf")
    group["y"] = y.astype(np.uint8)
    group["categorical"] = categorical


def _batches(args):
    if args.source == "kumo-stage1":
        jobs = ((args.upstream / "kumo", args.seed, step, args.batch_size) for step in range(args.steps))
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            yield from pool.map(_kumo_batch, jobs)
        return

    with h5py.File(args.pfn_dump, "r") as dump:
        indices, splits, labels = _binary_batches(dump, args.steps, args.batch_size, args.seed)
        if args.source == "pfn-dump":
            features = dump["X"][:, :ROWS, :COLS]
            categorical = np.zeros((args.batch_size, COLS), dtype=bool)
            for ids, support in zip(indices, splits, strict=True):
                yield features[ids], labels[ids], categorical, int(support)
        else:
            prior = args.upstream / "nanotabicl-prior.py"
            jobs = ((prior, args.seed, step, int(support), args.batch_size) for step, support in enumerate(splits))
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                yield from pool.map(_icl_batch, jobs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=SOURCES, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--pfn-dump", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    assert args.steps > 0 and args.batch_size > 0 and args.workers > 0
    torch.set_num_threads(1)

    if args.source == "kumo-stage1":
        metadata = {
            "nvidia_revision": KUMO_REVISION, "classification_stage": 1,
            "rows": 1024, "support_fraction": [0.3, 0.9], "class_limit": 10,
            "prior_sha256": _sha256(args.upstream / "kumo/prior.py"),
            "loader_sha256": _sha256(args.upstream / "kumo/loader.py"),
        }
    else:
        assert _sha256(args.pfn_dump) == PFN_DUMP_SHA256, "Unexpected nanoTabPFN dump checksum"
        metadata = {"pfn_dump_sha256": PFN_DUMP_SHA256, "rows": ROWS, "features": COLS, "class_limit": 2}
        if args.source == "icl-dump":
            metadata.update(icl_revision=ICL_REVISION, prior_sha256=_sha256(args.upstream / "nanotabicl-prior.py"))
    config = {
        "steps": args.steps, "batch_size": args.batch_size, "data_seed": args.seed,
        "max_classes": MAX_CLASSES, "categorical_mask": True,
        "categorical_missing_value": -1, "categorical_support_vocab": True,
        "training_prior": {"name": args.source, **metadata},
    }
    args.out.mkdir(parents=True, exist_ok=True)
    bank_path = args.out / "training.h5"
    sha_path = args.out / "bank.sha256"
    if bank_path.exists():
        with h5py.File(bank_path, "r") as bank:
            assert json.loads(bank.attrs["config"]) == config and len(bank) == args.steps
        assert sha_path.read_text(encoding="utf-8").strip() == _sha256(bank_path)
        print(f"Reusing verified {bank_path}", flush=True)
        return

    tmp = bank_path.with_suffix(".tmp.h5")
    with h5py.File(tmp, "w") as bank:
        bank.attrs["config"] = json.dumps(config, sort_keys=True)
        for step, batch in enumerate(_batches(args)):
            _write_batch(bank, step, args.source, batch, metadata["class_limit"])
            if (step + 1) % 100 == 0 or step + 1 == args.steps:
                print(f"{args.source}: prepared {step + 1}/{args.steps} batches", flush=True)
        assert len(bank) == args.steps
        bank.attrs["recipe_episode_counts"] = json.dumps({args.source: args.steps * args.batch_size})
    sha = _sha256(tmp)
    tmp.replace(bank_path)
    temp_sha = sha_path.with_suffix(".tmp")
    temp_sha.write_text(f"{sha}\n", encoding="utf-8")
    temp_sha.replace(sha_path)
    print(f"Wrote {bank_path} (sha256={sha})", flush=True)


if __name__ == "__main__":
    main()
