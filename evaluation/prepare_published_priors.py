"""Prepare benchmark banks from the published nanoTabICL and Kumo priors."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import cache
import importlib.util
from itertools import batched
import json
from pathlib import Path
import random
import sys

import h5py
import numpy as np
import torch
from torch import Tensor

from nanokumo.model import _sha256

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train.train import PRIOR_SOURCES

ROWS = 1024
MIN_COLS, MAX_COLS = 2, 100
SUPPORT_FRACTION = (0.3, 0.9)
CLASS_LIMIT = 10


def standardize_episode(x: Tensor, support: int, categorical: Tensor) -> Tensor:
    """Standardize each feature using float64 support statistics and clip to [-100, 100].

    Categorical columns are ordinal-encoded against their support-observed vocabulary with
    missing and unseen query entries mapped to -1.0 before standardization.
    """
    assert x.ndim == 3 and 0 < support <= x.shape[1], (
        f"Expected [B, R, C] tensor with 0 < support <= R, got shape {tuple(x.shape)} and support={support}"
    )
    assert categorical.shape == (x.shape[0], x.shape[2]) and categorical.dtype == torch.bool, (
        "Expected boolean categorical mask of shape [B, C]"
    )
    x64 = x.to(dtype=torch.float64, copy=True)
    for batch_idx, col_idx in categorical.nonzero(as_tuple=False).tolist():
        col = x64[batch_idx, :, col_idx]
        support_col = col[:support]
        vocab = torch.unique(support_col[~support_col.isnan()])
        if vocab.numel() == 0:
            x64[batch_idx, :, col_idx] = -1.0
        else:
            finite = ~col.isnan()
            idx = torch.searchsorted(vocab, col.masked_fill(~finite, 0.0))
            in_vocab = (
                finite
                & (idx < vocab.numel())
                & (vocab[idx.clamp_max(vocab.numel() - 1)] == col)
            )
            x64[batch_idx, :, col_idx] = torch.where(in_vocab, idx.to(torch.float64), -1.0)
    context = x64[:, :support]
    mean = context.nanmean(dim=1, keepdim=True).nan_to_num(0.0)
    variance = (context - mean).square().nanmean(dim=1, keepdim=True).nan_to_num(0.0)
    scale = torch.where(variance > 0, variance.sqrt() + 1e-6, 1.0)
    return ((x64 - mean) / scale).clamp(-100.0, 100.0).to(x.dtype)


@cache
def _load_source(path: Path):
    spec = importlib.util.spec_from_file_location(f"_published_{path.parent.name}_{path.stem}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _icl_batch(job):
    path, seed, step, batch_size = job
    stream = np.random.SeedSequence([seed, step])
    np.random.seed(int(stream.generate_state(1)[0]))
    torch.manual_seed(int(stream.generate_state(1, dtype=np.uint64)[0]))
    rng = np.random.default_rng(stream.spawn(1)[0])
    prior = _load_source(path)

    cols = int(rng.integers(MIN_COLS, MAX_COLS + 1))
    support = int(round(ROWS * rng.uniform(*SUPPORT_FRACTION)))
    x = np.empty((batch_size, ROWS, cols), dtype=np.float32)
    y = np.empty((batch_size, ROWS), dtype=np.uint8)
    categorical = np.empty((batch_size, cols), dtype=bool)
    for i in range(batch_size):
        cat_sizes = rng.permutation(prior.rand_cat_sizes(cols)).tolist()
        target_classes = int(rng.integers(2, CLASS_LIMIT + 1))
        data = prior.rand_dataset_filtered(cat_sizes, [target_classes], ROWS)
        raw_labels = data["y_0"].reshape(-1).numpy()
        unique_classes, labels = np.unique(raw_labels, return_inverse=True)
        assert len(unique_classes) >= 2
        order = rng.permutation(ROWS)
        classes, first = np.unique(labels[order], return_index=True)
        assert np.array_equal(classes, np.arange(len(classes)))
        mandatory = order[first]
        remaining = order[~np.isin(order, mandatory)]
        context = rng.permutation(np.concatenate((mandatory, remaining[: support - len(classes)])))
        order = np.concatenate((context, remaining[support - len(classes) :]))
        features = torch.cat([data[f"x_{col}"].float() for col in range(cols)], dim=-1)
        x[i], y[i] = features.numpy()[order], labels[order]
        categorical[i] = [size > 0 for size in cat_sizes]
    return x, y, categorical, support


@cache
def _kumo_prior(path: Path):
    loader = _load_source(path / "loader.py")
    prior = _load_source(path / "prior.py").make_prior(
        loader.Task.classification,
        relabel_prob=0,
        coarsen_prob=0,
        high_cardinality_prob=0,
        near_empty_missingness_prob=0,
        latent_driver_missingness_prob=0,
        softmax_argmax_prob=0,
    )
    return loader, prior


def _kumo_batch(job):
    path, seed, step, batch_size = job
    stream = np.random.SeedSequence([seed, step])
    step_seed = int(stream.generate_state(1)[0])
    random.seed(step_seed)
    np.random.seed(step_seed)
    torch.manual_seed(step_seed)
    generator = torch.Generator().manual_seed(step_seed)
    rng, trivial_rng = (np.random.default_rng(s) for s in stream.spawn(2))
    loader, prior = _kumo_prior(path)
    dataset = loader.PriorDataset(
        prior=prior,
        batch_size=batch_size,
        group_size=batch_size,
        min_rows=ROWS,
        max_rows=ROWS,
        min_train_size=SUPPORT_FRACTION[0],
        max_train_size=SUPPORT_FRACTION[1],
        replay_small=False,
        seed=step_seed,
        rank=0,
        world_size=1,
        keep_trivial_prob=0,
    )
    cols = int(rng.integers(MIN_COLS, MAX_COLS + 1))
    support = int(round(ROWS * rng.uniform(*SUPPORT_FRACTION)))
    column_sampler = loader.UniformInt(cols, cols)
    x = np.empty((batch_size, ROWS, cols), dtype=np.float32)
    y = np.empty((batch_size, ROWS), dtype=np.uint8)
    categorical = np.empty((batch_size, cols), dtype=bool)
    for i in range(batch_size):
        num_classes = int(rng.integers(2, CLASS_LIMIT + 1))
        for _ in range(100):
            features, target, cat_mask = dataset._sample_dataset(
                column_sampler=column_sampler,
                num_classes=num_classes,
                num_rows=ROWS,
                train_size=support,
                generator=generator,
                trivial_rng=trivial_rng,
            )
            if features.size(-1) == cols:
                break
        else:
            raise RuntimeError(f"Failed to draw unpadded Kumo episode with cols={cols}")
        x[i] = features.numpy()
        y[i] = target.numpy()
        categorical[i] = cat_mask.numpy()
    return x, y, categorical, support


def _write_batch(bank, step, batch):
    x, y, categorical, support = batch
    assert x.shape[1] == ROWS and MIN_COLS <= x.shape[2] <= MAX_COLS
    x = torch.from_numpy(x.astype(np.float32, copy=False))
    cat_mask = torch.from_numpy(categorical)
    standardized = standardize_episode(x, support, cat_mask)
    assert not standardized.isinf().any()
    n_classes = int(y.max()) + 1
    assert 2 <= n_classes <= CLASS_LIMIT and y.min() == 0
    for labels in y:
        classes = np.unique(labels[:support])
        assert len(classes) >= 2 and np.array_equal(classes, np.arange(len(classes)))
        assert np.isin(labels[support:], classes).all()
    group = bank.create_group(f"{step:06d}")
    group.attrs.update(rows=x.shape[1], cols=x.shape[2], support=support, n_classes=n_classes)
    group.create_dataset("X", data=standardized.numpy(), compression="lzf")
    group["y"] = y.astype(np.uint8)
    group["categorical"] = categorical


def _batches(args):
    if args.source == "kumo-stage1":
        jobs = (
            (args.upstream / "kumo", args.seed, step, args.batch_size)
            for step in range(args.steps)
        )
        worker = _kumo_batch
    else:
        prior = args.upstream / "nanotabicl-prior.py"
        jobs = ((prior, args.seed, step, args.batch_size) for step in range(args.steps))
        worker = _icl_batch
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for chunk in batched(jobs, args.workers * 4):
            yield from pool.map(worker, chunk)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=PRIOR_SOURCES, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    assert args.steps > 0 and args.batch_size > 0 and args.workers > 0
    torch.set_num_threads(1)

    metadata = {
        "rows": ROWS,
        "features": [MIN_COLS, MAX_COLS],
        "support_fraction": list(SUPPORT_FRACTION),
        "class_limit": CLASS_LIMIT,
    }
    if args.source == "kumo-stage1":
        metadata.update(
            classification_stage=1,
            prior_sha256=_sha256(args.upstream / "kumo/prior.py"),
            loader_sha256=_sha256(args.upstream / "kumo/loader.py"),
        )
    else:
        metadata.update(prior_sha256=_sha256(args.upstream / "nanotabicl-prior.py"))
    config = {
        "steps": args.steps,
        "batch_size": args.batch_size,
        "data_seed": args.seed,
        "max_classes": CLASS_LIMIT,
        "categorical_mask": True,
        "categorical_missing_value": -1,
        "categorical_support_vocab": True,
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
            _write_batch(bank, step, batch)
            if (step + 1) % 100 == 0 or step + 1 == args.steps:
                print(f"{args.source}: prepared {step + 1}/{args.steps} batches", flush=True)
        assert len(bank) == args.steps
    sha = _sha256(tmp)
    temp_sha = sha_path.with_suffix(".tmp")
    temp_sha.write_text(f"{sha}\n", encoding="utf-8")
    temp_sha.replace(sha_path)
    tmp.replace(bank_path)
    print(f"Wrote {bank_path} (sha256={sha})", flush=True)


if __name__ == "__main__":
    main()
