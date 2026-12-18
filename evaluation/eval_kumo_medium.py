"""Evaluate pretrained NVIDIA Kumo Tabular M on the frozen TabArena-Lite folds.

Matches the TabBench-Bio ``KUMO-TABULAR-MEDIUM`` configuration:
size="medium", HF revision bd7fa122b516c7355583873ffcf38f5e79403ebd,
default_recipe() with SelectColumns removed, num_estimators=8, seed=42,
and float16 CUDA autocast.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import openml
import pandas as pd
import sdm.processing as sp
import torch
from huggingface_hub import hf_hub_download
from sdm import Stype, TableTensor, Task
from sdm.models.kumo.tabular import KumoTabular
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score

from nanokumotabular.classifier import _normalize_categoricals, _nullable_to_nan
from nanokumotabular.model import _sha256

CHECKPOINT_REVISION = "bd7fa122b516c7355583873ffcf38f5e79403ebd"


def _score_probabilities(y_true: np.ndarray, probs: np.ndarray, k: int) -> dict:
    preds = probs.argmax(axis=1)
    ll = float(log_loss(y_true, probs, labels=np.arange(k)))
    acc = float(accuracy_score(y_true, preds))
    if k == 2:
        auc = float(roc_auc_score(y_true, probs[:, 1]))
    elif np.unique(y_true).size == k:
        auc = float(
            roc_auc_score(
                y_true,
                probs,
                multi_class="ovr",
                average="macro",
                labels=np.arange(k),
            )
        )
    else:
        auc = None
    return {"roc_auc": auc, "log_loss": ll, "accuracy": acc}


def _eval_kumo_medium(
    model: KumoTabular,
    n_params: int,
    manifest: dict,
    manifest_sha: str,
    arena_dir: Path,
    base_dir: Path,
    device: torch.device,
    num_estimators: int,
    query_batch_size: int,
    gpu_name: str,
) -> None:
    name = "kumo_tabular_m"
    jsonl_path = base_dir / f"{name}.jsonl"
    pred_dir = base_dir / name
    pred_dir.mkdir(parents=True, exist_ok=True)
    if jsonl_path.exists():
        rows = [
            json.loads(line)
            for line in jsonl_path.read_text(encoding="utf-8").splitlines()
            if line
        ]
        assert len(rows) == len(manifest["folds"]) and all(
            row["manifest_sha256"] == manifest_sha
            and row["revision"] == CHECKPOINT_REVISION
            and row["num_estimators"] == num_estimators
            and row["query_batch_size"] == query_batch_size
            and row["gpu_name"] == gpu_name
            for row in rows
        ), f"Stale baseline cache at {jsonl_path}: provenance mismatch"
        print(f"Reusing {jsonl_path}", flush=True)
        return

    recipe = model.default_recipe()
    recipe.features = sp.Sequential(
        *(step for step in recipe.features if not isinstance(step, sp.SelectColumns))
    )
    use_cuda = device.type == "cuda"

    tmp_jsonl = jsonl_path.with_suffix(".tmp.jsonl")
    with tmp_jsonl.open("w", encoding="utf-8") as handle:
        for meta in manifest["folds"]:
            tid = int(meta["task_id"])
            k = int(meta["n_classes"])
            with np.load(arena_dir / meta["file"], allow_pickle=False) as fold:
                support_indices = fold["support_indices"]
                query_indices = fold["query_indices"]
                y_support = fold["y_support"]
                y_query = fold["y_query"]

            task = openml.tasks.get_task(tid, download_data=False)
            dataset = task.get_dataset()
            frame, _, _, _ = dataset.get_data(
                target=task.target_name, dataset_format="dataframe"
            )
            tr_raw = frame.iloc[support_indices]
            columns = tr_raw.columns[tr_raw.notna().any()]
            assert len(columns) > 0, f"Task {tid} has no observed columns in support"

            tr_obs = _nullable_to_nan(tr_raw.loc[:, columns])
            num_cols = set(tr_obs.select_dtypes(include="number").columns)
            cat_cols = columns[~columns.isin(num_cols)]
            tr_obs = _normalize_categoricals(tr_obs, cat_cols)

            qu_obs = _nullable_to_nan(frame.iloc[query_indices].loc[:, columns])
            qu_obs = _normalize_categoricals(qu_obs, cat_cols)

            stypes = {
                col: (Stype.numerical if col in num_cols else Stype.categorical)
                for col in columns
            }
            x_ctx = TableTensor.from_pandas(tr_obs, stypes=stypes, device=device)
            class_strs = [str(i) for i in range(k)]
            y_df = pd.DataFrame(
                {
                    "target": pd.Categorical(
                        [str(int(v)) for v in y_support], categories=class_strs
                    )
                }
            )
            y_ctx = TableTensor.from_pandas(
                y_df, stypes={"target": Stype.categorical}, device=device
            )

            # Cap per-chunk cells so wide tables (e.g. Bioresponse C=1776) stay well within GPU VRAM.
            chunk_q = max(
                1,
                min(query_batch_size, max(32, 131072 // max(1, len(columns)))),
            )

            if use_cuda:
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            gen = torch.Generator(device=device).manual_seed(42)
            with torch.inference_mode(), torch.autocast(
                "cuda", dtype=torch.float16, enabled=use_cuda
            ):
                model.fit(
                    x_ctx,
                    y_ctx,
                    recipe=recipe,
                    num_estimators=num_estimators,
                    estimator_batch_size=1,
                    generator=gen,
                )
                prob_chunks = []
                for start in range(0, len(qu_obs), chunk_q):
                    x_q = TableTensor.from_pandas(
                        qu_obs.iloc[start : start + chunk_q],
                        stypes=stypes,
                        device=device,
                    )
                    pred = model.predict(x_q)
                    assert set(pred.numerical_columns) >= set(class_strs), (
                        f"Missing class columns on {tid}: {pred.numerical_columns}"
                    )
                    p_chunk = (
                        torch.stack(
                            [pred[c].numerical.squeeze(-1) for c in class_strs], dim=-1
                        )
                        .float()
                        .cpu()
                        .numpy()
                    )
                    prob_chunks.append(p_chunk)
            if use_cuda:
                torch.cuda.synchronize(device)
            elapsed_s = time.perf_counter() - t0

            probs = np.concatenate(prob_chunks, axis=0).astype(np.float64)
            assert probs.shape == (len(y_query), k) and np.isfinite(probs).all(), (
                f"Invalid probabilities for {name} on task {tid}"
            )
            assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-3), (
                f"Probabilities do not sum to 1 for {name} on task {tid}"
            )
            probs = np.clip(probs, 0.0, 1.0)
            probs /= probs.sum(axis=1, keepdims=True)

            tmp_npz = pred_dir / f"{tid}.tmp.npz"
            with tmp_npz.open("wb") as nh:
                np.savez_compressed(
                    nh,
                    probabilities=probs,
                    predictions=probs.argmax(axis=1),
                    truth=y_query,
                    query_indices=query_indices,
                )
            tmp_npz.replace(pred_dir / f"{tid}.npz")
            metrics = _score_probabilities(y_query, probs, k)
            row = {
                "model": name,
                "params": n_params,
                "revision": CHECKPOINT_REVISION,
                "num_estimators": num_estimators,
                "query_batch_size": query_batch_size,
                "task_id": tid,
                "dataset": meta["dataset"],
                "n_classes": k,
                "elapsed_s": elapsed_s,
                "manifest_sha256": manifest_sha,
                "gpu_name": gpu_name,
                **metrics,
            }
            handle.write(json.dumps(row, allow_nan=False) + "\n")
            print(
                f"[{name}] task={tid} ({meta['dataset']}) K={k} C={len(columns)} "
                f"auc={metrics['roc_auc']} nll={metrics['log_loss']:.4f} dt={elapsed_s:.2f}s",
                flush=True,
            )
    tmp_jsonl.replace(jsonl_path)
    print(f"Wrote {jsonl_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-estimators", type=int, default=8)
    parser.add_argument("--query-batch-size", type=int, default=2048)
    args = parser.parse_args()

    arena_dir = args.out / "tabarena_lite"
    manifest_path = arena_dir / "manifest.json"
    manifest_sha = _sha256(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for entry in manifest["folds"]:
        assert _sha256(arena_dir / entry["file"]) == entry["sha256"], entry["file"]

    device = torch.device(args.device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        gpu_name = torch.cuda.get_device_name(device)
    else:
        gpu_name = "cpu"

    model = KumoTabular(
        task="classification", size="medium", pretrained=False, device="meta"
    )
    checkpoint = hf_hub_download(
        repo_id="nvidia/Kumo-Tabular",
        filename="medium/classifier.pt",
        revision=CHECKPOINT_REVISION,
    )
    clf = model.models[Task.classification]
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    if not any(".sdpa.query_scaling." in k for k in clf.state_dict()):
        state = {
            k.replace(".sdpa.query_scaling.", ".query_scaling."): v
            for k, v in state.items()
        }
    clf.load_state_dict(state, assign=True)
    model = model.eval()
    n_params = sum(p.numel() for p in model.models[Task.classification].parameters())
    print(
        f"Loaded KumoTabular(size='medium', rev={CHECKPOINT_REVISION[:8]}): "
        f"params={n_params:,} device={gpu_name}",
        flush=True,
    )

    base_dir = args.out / "baselines"
    base_dir.mkdir(parents=True, exist_ok=True)
    _eval_kumo_medium(
        model,
        n_params,
        manifest,
        manifest_sha,
        arena_dir,
        base_dir,
        device,
        args.num_estimators,
        args.query_batch_size,
        gpu_name,
    )


if __name__ == "__main__":
    main()
