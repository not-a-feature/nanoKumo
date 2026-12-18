"""Training, frozen TabArena-Lite evaluation, scaling, and invariant suite."""

import argparse
import importlib.util
import inspect
import json
import math
from pathlib import Path
import random
import sys
import time

import h5py
import numpy as np
import openml
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
import torch
from torch import nn
from torch.nn import functional as F

from nanokumotabular.classifier import _fit_preprocess
from nanokumotabular.model import NanoKumoTabular, _sha256

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.evaluate import subsample_support
from train.train import (
    HIDDEN_BLOCK_PREFIXES,
    MAX_CLASSES,
    SIZES,
    WEIGHT_DECAY,
    build_optimizers,
    cosine_warmup_lambda,
    load_bank_batch,
    train_step,
)

TASK_IDS = (
    363612, 363613, 363614, 363615, 363616, 363618, 363619, 363620, 363621,
    363623, 363624, 363625, 363626, 363627, 363628, 363629, 363630, 363631,
    363632, 363671, 363672, 363673, 363674, 363675, 363676, 363677, 363678,
    363679, 363681, 363682, 363683, 363684, 363685, 363686, 363689, 363691,
    363693, 363694, 363696, 363697, 363698, 363699, 363700, 363702, 363704,
    363705, 363706, 363707, 363708, 363711, 363712,
)
MODELS = (
    "nanotabpfn",
    "nanotabicl",
    "nanokumo-small",
    "nanokumo-medium",
    "nanokumo-large",
)
EXPECTED_PRIOR = {
    "nanotabpfn": "nanotabicl",
    "nanotabicl": "nanotabicl",
    "nanokumo-small": "kumo-stage1",
    "nanokumo-medium": "kumo-stage1",
    "nanokumo-large": "kumo-stage1",
}
BENCHMARK_HIDDEN_PREFIXES = (
    *HIDDEN_BLOCK_PREFIXES,
    "model.transformer_blocks.",
    "model.col_blocks.",
    "model.row_blocks.",
    "model.icl_blocks.",
)
ICL_MODEL_KWARGS = {
    "max_classes": MAX_CLASSES,
    "out_dim": MAX_CLASSES,
    "embed_dim": 96,
    "col_num_blocks": 2,
    "row_num_blocks": 2,
    "icl_num_blocks": 4,
    "col_nhead": 4,
    "row_nhead": 4,
    "icl_nhead": 4,
    "feature_group_size": 3,
    "n_cls_cols": 4,
    "n_cls_rows": 128,
}


def _supports_bf16(device: torch.device) -> bool:
    return device.type == "cuda" and torch.cuda.is_bf16_supported()


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _impute_support_mean(x: torch.Tensor, support: int) -> torch.Tensor:
    means = x[:, :support].nanmean(dim=1, keepdim=True).nan_to_num(0)
    return torch.where(x.isnan(), means, x)


class _PFNAdapter(nn.Module):
    def __init__(self, pfn_file: Path, max_classes: int = MAX_CLASSES) -> None:
        super().__init__()
        mod = _load_module(pfn_file, "_bench_nanotabpfn")
        self.model = mod.NanoTabPFNModel(
            embedding_size=96,
            num_attention_heads=4,
            mlp_hidden_size=192,
            num_layers=3,
            num_outputs=max_classes,
        )
        for module in self.model.modules():
            if isinstance(module, nn.MultiheadAttention):
                orig_forward = module.forward
                module.forward = lambda *args, _f=orig_forward, **kwargs: _f(
                    *args, **{**kwargs, "need_weights": False}
                )

    def forward(
        self, x: torch.Tensor, y_support: torch.Tensor, categorical: torch.Tensor | None = None
    ) -> torch.Tensor:
        support = y_support.shape[1]
        x_imp = _impute_support_mean(x, support)
        return self.model((x_imp, y_support.float()), train_test_split_index=support)


class _ICLAdapter(nn.Module):
    def __init__(self, icl_file: Path, model_kwargs: dict[str, int]) -> None:
        super().__init__()
        mod = _load_module(icl_file, "_bench_nanotabicl")
        self.model = mod.NanoTabICLv2(**model_kwargs)

    def forward(
        self, x: torch.Tensor, y_support: torch.Tensor, categorical: torch.Tensor | None = None
    ) -> torch.Tensor:
        x_imp = _impute_support_mean(x, y_support.shape[1])
        return self.model(x_imp, y_support)


def _model_source(name: str, pfn_file: Path, icl_file: Path) -> Path:
    if name == "nanotabpfn":
        return pfn_file
    if name == "nanotabicl":
        return icl_file
    return Path(inspect.getfile(NanoKumoTabular))


def _build_model(name: str, pfn_file: Path, icl_file: Path) -> nn.Module:
    if name == "nanotabpfn":
        return _PFNAdapter(pfn_file)
    if name == "nanotabicl":
        return _ICLAdapter(icl_file, ICL_MODEL_KWARGS)
    size = name.removeprefix("nanokumo-")
    return NanoKumoTabular(num_classes=MAX_CLASSES, **SIZES[size])


def _preprocess_fold(frame_train, frame_query) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    preprocess, categorical = _fit_preprocess(frame_train)
    return preprocess(frame_train).astype(np.float32), preprocess(frame_query).astype(np.float32), categorical


def _prepare_tabarena_lite(out: Path, max_support: int, eval_seed: int) -> dict:
    arena_dir = out / "tabarena_lite"
    arena_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = arena_dir / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert manifest["max_support"] == max_support and manifest["eval_seed"] == eval_seed
        assert manifest["categorical_encoding"] == "order_preserving_minus1"
        for entry in manifest["folds"]:
            assert _sha256(arena_dir / entry["file"]) == entry["sha256"]
        print(f"Reusing verified TabArena-Lite cache ({len(manifest['folds'])} tasks)", flush=True)
        return manifest

    folds = []
    skipped = []
    for task_id in TASK_IDS:
        task = openml.tasks.get_task(task_id, download_data=False)
        if not isinstance(task, openml.tasks.OpenMLClassificationTask):
            skipped.append({"task_id": task_id, "reason": "regression"})
            continue
        k = len(task.class_labels)
        class_limit = min(MAX_CLASSES, max_support)
        if k > class_limit:
            skipped.append({"task_id": task_id, "reason": f"classes={k} > {class_limit}"})
            continue
        train_idx, query_idx = task.get_train_test_split_indices(repeat=0, fold=0, sample=0)
        dataset = task.get_dataset()
        frame, y, _, _ = dataset.get_data(target=task.target_name, dataset_format="dataframe")
        assert len(train_idx) > 0 and len(query_idx) > 0, (
            f"Task {task_id} returned empty split (train={len(train_idx)}, query={len(query_idx)})"
        )
        assert len(train_idx) + len(query_idx) == len(frame), (
            f"Task {task_id} split size mismatch: {len(train_idx)}+{len(query_idx)} != {len(frame)}"
        )
        selected = subsample_support(train_idx, y, max_support, eval_seed)

        classes, y_support = np.unique(y.iloc[selected], return_inverse=True)
        assert len(classes) == k, f"Task {task_id} support misses classes"
        y_query = pd.Index(classes).get_indexer(y.iloc[query_idx]).astype(np.int64, copy=False)
        assert (y_query >= 0).all(), f"Task {task_id} has query labels missing from support"
        x_support, x_query, categorical = _preprocess_fold(
            frame.iloc[selected], frame.iloc[query_idx]
        )

        npz_name = f"{task_id}.npz"
        tmp_npz = arena_dir / f"{task_id}.tmp.npz"
        with tmp_npz.open("wb") as handle:
            np.savez_compressed(
                handle,
                X_support=x_support,
                y_support=y_support.astype(np.int64),
                X_query=x_query,
                y_query=y_query,
                categorical=categorical.astype(np.bool_),
                support_indices=np.asarray(selected, dtype=np.int64),
                query_indices=np.asarray(query_idx, dtype=np.int64),
                classes=classes.astype(str),
            )
        final_npz = arena_dir / npz_name
        tmp_npz.replace(final_npz)
        folds.append({
            "task_id": task_id,
            "dataset": dataset.name,
            "n_classes": k,
            "official_train_rows": len(train_idx),
            "support_rows": len(selected),
            "query_rows": len(query_idx),
            "features": x_support.shape[1],
            "n_categorical": int(categorical.sum()),
            "file": npz_name,
            "sha256": _sha256(final_npz),
        })
        print(f"Cached task {task_id} ({dataset.name}, K={k}, S={len(selected)}, Q={len(query_idx)}, C={x_support.shape[1]}, cat={int(categorical.sum())})", flush=True)

    manifest = {
        "suite_id": 457,
        "repeat": 0,
        "fold": 0,
        "max_support": max_support,
        "eval_seed": eval_seed,
        "categorical_encoding": "order_preserving_minus1",
        "folds": folds,
        "skipped": skipped,
    }
    _atomic_write_json(manifest_path, manifest)
    return manifest


def _score_probabilities(y_true: np.ndarray, probs: np.ndarray, k: int) -> dict:
    preds = probs.argmax(axis=1)
    ll = float(log_loss(y_true, probs, labels=np.arange(k)))
    acc = float(accuracy_score(y_true, preds))
    if k == 2:
        auc = float(roc_auc_score(y_true, probs[:, 1]))
    elif np.unique(y_true).size == k:
        auc = float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro", labels=np.arange(k)))
    else:
        auc = None
    return {"roc_auc": auc, "log_loss": ll, "accuracy": acc}


def _run_baselines(out: Path, manifest: dict, manifest_sha: str) -> None:
    base_dir = out / "baselines"
    arena_dir = out / "tabarena_lite"
    specs = (
        ("dummy", lambda: DummyClassifier(strategy="prior")),
        ("logreg", lambda: LogisticRegression(max_iter=1000, random_state=0)),
        (
            "rf",
            lambda: RandomForestClassifier(
                n_estimators=300,
                max_depth=None,
                max_leaf_nodes=15000,
                random_state=0,
                n_jobs=-1,
            ),
        ),
    )
    for name, ctor in specs:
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
                row["manifest_sha256"] == manifest_sha for row in rows
            ), f"Stale baseline cache for {name}: manifest_sha256 mismatch"
            print(f"Reusing baseline {name}", flush=True)
            continue
        tmp_jsonl = jsonl_path.with_suffix(".tmp.jsonl")
        with tmp_jsonl.open("w", encoding="utf-8") as handle:
            for meta in manifest["folds"]:
                with np.load(arena_dir / meta["file"], allow_pickle=False) as fold:
                    xs, ys, xq, yq = fold["X_support"], fold["y_support"], fold["X_query"], fold["y_query"]
                    qids = fold["query_indices"]
                means = np.nanmean(xs, axis=0)
                means = np.where(np.isnan(means), 0.0, means)
                xs_imp = np.where(np.isnan(xs), means, xs)
                xq_imp = np.where(np.isnan(xq), means, xq)
                clf = ctor()
                clf.fit(xs_imp, ys)
                probs = clf.predict_proba(xq_imp).astype(np.float64)
                tmp_npz = pred_dir / f"{meta['task_id']}.tmp.npz"
                with tmp_npz.open("wb") as nh:
                    np.savez_compressed(nh, probabilities=probs, predictions=probs.argmax(axis=1), truth=yq, query_indices=qids)
                tmp_npz.replace(pred_dir / f"{meta['task_id']}.npz")
                metrics = _score_probabilities(yq, probs, meta["n_classes"])
                row = {
                    "model": name,
                    "task_id": meta["task_id"],
                    "dataset": meta["dataset"],
                    "n_classes": meta["n_classes"],
                    "manifest_sha256": manifest_sha,
                    **metrics,
                }
                handle.write(json.dumps(row, allow_nan=False) + "\n")
        tmp_jsonl.replace(jsonl_path)
        print(f"Evaluated baseline {name}", flush=True)


def cmd_prepare(args: argparse.Namespace) -> None:
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = _prepare_tabarena_lite(args.out, args.max_support, args.eval_seed)
    manifest_sha = _sha256(args.out / "tabarena_lite" / "manifest.json")
    _run_baselines(args.out, manifest, manifest_sha)


@torch.no_grad()
def _evaluate_model(
    model: nn.Module,
    model_name: str,
    seed: int,
    step: int,
    ckpt_sha: str,
    bank_sha: str,
    manifest: dict,
    manifest_sha: str,
    arena_dir: Path,
    eval_path: Path,
    pred_dir: Path,
    device: torch.device,
    query_batch_size: int,
    gpu_name: str,
) -> None:
    was_training = model.training
    model.eval()
    pred_dir.mkdir(parents=True, exist_ok=True)
    tmp_eval = eval_path.with_suffix(".tmp.jsonl")
    with tmp_eval.open("w", encoding="utf-8") as handle:
        for meta in manifest["folds"]:
            with np.load(arena_dir / meta["file"], allow_pickle=False) as fold:
                xs = torch.from_numpy(fold["X_support"]).to(device)
                ys = torch.from_numpy(fold["y_support"]).to(device=device, dtype=torch.long)[None]
                xq = torch.from_numpy(fold["X_query"])
                yq = fold["y_query"]
                cat = torch.from_numpy(fold["categorical"]).to(device=device, dtype=torch.bool)[None]
                qids = fold["query_indices"]
            k = meta["n_classes"]
            chunk_q = max(1, min(query_batch_size, max(16, 65536 // xq.shape[1])))
            use_bf16 = _supports_bf16(device)
            t0 = time.perf_counter()
            logit_chunks = []
            for start in range(0, len(xq), chunk_q):
                qb = xq[start : start + chunk_q].to(device)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    logits = model(torch.cat((xs, qb), dim=0)[None], ys, cat)[0, :, :k]
                assert torch.isfinite(logits).all(), f"Non-finite logits on task {meta['task_id']}"
                logit_chunks.append(logits.float().cpu().numpy())
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed_s = time.perf_counter() - t0
            raw_logits = np.concatenate(logit_chunks, axis=0)
            probs = torch.softmax(torch.from_numpy(raw_logits).double(), dim=-1).numpy()
            tmp_npz = pred_dir / f"{meta['task_id']}.tmp.npz"
            with tmp_npz.open("wb") as nh:
                np.savez_compressed(
                    nh,
                    logits=raw_logits,
                    probabilities=probs,
                    predictions=probs.argmax(axis=1),
                    truth=yq,
                    query_indices=qids,
                )
            tmp_npz.replace(pred_dir / f"{meta['task_id']}.npz")
            metrics = _score_probabilities(yq, probs, k)
            row = {
                "model": model_name,
                "seed": seed,
                "step": step,
                "task_id": meta["task_id"],
                "dataset": meta["dataset"],
                "n_classes": k,
                "elapsed_s": elapsed_s,
                "checkpoint_sha256": ckpt_sha,
                "manifest_sha256": manifest_sha,
                "bank_sha256": bank_sha,
                "gpu_name": gpu_name,
                **metrics,
            }
            handle.write(json.dumps(row, allow_nan=False) + "\n")
    tmp_eval.replace(eval_path)
    if was_training:
        model.train()


def cmd_train_eval(args: argparse.Namespace) -> None:
    bank_dir = args.bank_dir
    bank_path = bank_dir / "training.h5"
    bank_sha = _sha256(bank_path)
    assert bank_sha == (bank_dir / "bank.sha256").read_text(encoding="utf-8").strip()
    arena_dir = args.out / "tabarena_lite"
    manifest_path = arena_dir / "manifest.json"
    manifest_sha = _sha256(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["categorical_encoding"] == "order_preserving_minus1", (
        f"Incompatible TabArena-Lite fold cache at {manifest_path}: re-run prepare"
    )

    device = torch.device(args.device)
    use_bf16 = _supports_bf16(device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        gpu_name = torch.cuda.get_device_name(device)
    else:
        gpu_name = "cpu"

    checkpoint_steps = set(args.checkpoints)
    with h5py.File(bank_path, "r") as bank:
        bank_cfg = json.loads(bank.attrs["config"])
        assert (
            bank_cfg["categorical_mask"] is True
            and bank_cfg["categorical_missing_value"] == -1
            and bank_cfg["categorical_support_vocab"] is True
        ), f"Incompatible training bank at {bank_path}: re-run prepare_published_priors.py"
        training_prior = bank_cfg["training_prior"]
        expected_prior = EXPECTED_PRIOR[args.model]
        assert training_prior["name"] == expected_prior, (
            f"Model {args.model} requires bank '{expected_prior}', got '{training_prior['name']}'"
        )
        assert int(training_prior["class_limit"]) <= MAX_CLASSES, (
            f"Bank class_limit={training_prior['class_limit']} exceeds MAX_CLASSES={MAX_CLASSES}"
        )
        steps = int(bank_cfg["steps"])
        batch_size = int(bank_cfg["batch_size"])
        assert len(bank) == steps
        assert 1 <= args.microbatch_size <= batch_size and batch_size % args.microbatch_size == 0
        assert checkpoint_steps and min(checkpoint_steps) >= 1 and max(checkpoint_steps) <= steps

        model_src_sha = _sha256(_model_source(args.model, args.pfn_file, args.icl_file))
        sorted_checkpoints = sorted(checkpoint_steps)
        for seed in args.seeds:
            run_dir = args.out / args.model / f"seed-{seed}"
            run_json = run_dir / "run.json"
            if run_json.exists():
                saved = json.loads(run_json.read_text(encoding="utf-8"))
                assert saved["bank_sha256"] == bank_sha
                assert saved["manifest_sha256"] == manifest_sha
                assert saved["model_file_sha256"] == model_src_sha
                assert (
                    saved["optimizer"] == "muon"
                    and saved["lr"] == args.lr
                    and saved["weight_decay"] == WEIGHT_DECAY
                    and saved["microbatch_size"] == args.microbatch_size
                    and saved["query_batch_size"] == args.query_batch_size
                    and saved["device"] == args.device
                    and saved["checkpoints"] == sorted_checkpoints
                ), "Completed run used different settings. Use a fresh --out directory."
                loss_steps = {
                    int(json.loads(line)["step"])
                    for line in (run_dir / "loss.jsonl").read_text(encoding="utf-8").splitlines()
                    if line
                }
                assert checkpoint_steps <= loss_steps, f"Missing checkpoint loss rows in {run_dir}"
                for ckpt_step in sorted_checkpoints:
                    assert (run_dir / "checkpoints" / f"step-{ckpt_step:06d}.pt").is_file(), (
                        f"Missing checkpoint for step {ckpt_step} in {run_dir}"
                    )
                    assert (run_dir / "eval" / f"step-{ckpt_step:06d}.jsonl").is_file(), (
                        f"Missing eval for step {ckpt_step} in {run_dir}"
                    )
                print(f"Reusing completed run {args.model} seed={seed}", flush=True)
                continue

            (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
            (run_dir / "eval").mkdir(parents=True, exist_ok=True)
            (run_dir / "predictions").mkdir(parents=True, exist_ok=True)

            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(seed)
                torch.cuda.reset_peak_memory_stats(device)

            model = _build_model(args.model, args.pfn_file, args.icl_file).to(device)
            n_params = sum(p.numel() for p in model.parameters())
            optimizers = build_optimizers(model, args.lr, hidden_prefixes=BENCHMARK_HIDDEN_PREFIXES)
            warmup = min(250, steps - 1)
            schedule = cosine_warmup_lambda(steps, warmup=warmup)
            schedulers = [
                torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
                for optimizer in optimizers
            ]

            train_time_s = 0.0
            train_peak_vram_mb = eval_peak_vram_mb = 0.0
            loss_path = run_dir / "loss.jsonl"
            tmp_loss = loss_path.with_suffix(".tmp.jsonl")
            print(
                f"[{args.model} seed={seed}] params={n_params:,} device={gpu_name} "
                f"bf16={use_bf16} optimizer=muon",
                flush=True,
            )

            with tmp_loss.open("w", encoding="utf-8") as loss_f:
                model.train()
                for t in range(steps):
                    step = t + 1
                    xb, yb, cb, support, n_classes = load_bank_batch(
                        bank[f"{t:06d}"], batch_size, MAX_CLASSES, device
                    )

                    t0 = time.perf_counter()
                    step_loss = train_step(
                        model,
                        optimizers,
                        schedulers,
                        xb,
                        yb,
                        cb,
                        support,
                        n_classes,
                        args.microbatch_size,
                        use_bf16,
                    )
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    step_dt = time.perf_counter() - t0
                    train_time_s += step_dt

                    if device.type == "cuda":
                        train_peak_vram_mb = max(
                            train_peak_vram_mb,
                            torch.cuda.max_memory_allocated(device) / (1024 ** 2),
                        )
                    if step == 1 or step % 25 == 0 or step == steps or step in checkpoint_steps:
                        loss_f.write(
                            json.dumps(
                                {
                                    "step": step,
                                    "loss": step_loss,
                                    "lr": float(optimizers[0].param_groups[0]["lr"]),
                                    "elapsed_s": train_time_s,
                                    "step_ms": step_dt * 1000.0,
                                    "peak_vram_mb": train_peak_vram_mb,
                                },
                                allow_nan=False,
                            )
                            + "\n"
                        )
                        loss_f.flush()
                    if step % 250 == 0 or step == 1:
                        print(
                            f"[{args.model} seed={seed}] step {step}/{steps} "
                            f"loss={step_loss:.4f} elapsed={train_time_s:.1f}s",
                            flush=True,
                        )

                    if step in checkpoint_steps:
                        ckpt_path = run_dir / "checkpoints" / f"step-{step:06d}.pt"
                        tmp_ckpt = ckpt_path.with_suffix(".tmp.pt")
                        checkpoint = {
                            "model_name": args.model,
                            "seed": seed,
                            "step": step,
                            "params": n_params,
                            "max_classes": MAX_CLASSES,
                            "optimizer": "muon",
                            "bank_sha256": bank_sha,
                            "model": model.state_dict(),
                        }
                        if args.model.startswith("nanokumo-"):
                            checkpoint["model_kwargs"] = {
                                "num_classes": MAX_CLASSES,
                                **SIZES[args.model.removeprefix("nanokumo-")],
                            }
                        elif args.model == "nanotabicl":
                            checkpoint["model_kwargs"] = ICL_MODEL_KWARGS
                        torch.save(checkpoint, tmp_ckpt)
                        tmp_ckpt.replace(ckpt_path)
                        ckpt_sha = _sha256(ckpt_path)
                        eval_path = run_dir / "eval" / f"step-{step:06d}.jsonl"
                        pred_dir = run_dir / "predictions" / f"step-{step:06d}"
                        if device.type == "cuda":
                            torch.cuda.reset_peak_memory_stats(device)
                        _evaluate_model(
                            model,
                            args.model,
                            seed,
                            step,
                            ckpt_sha,
                            bank_sha,
                            manifest,
                            manifest_sha,
                            arena_dir,
                            eval_path,
                            pred_dir,
                            device,
                            args.query_batch_size,
                            gpu_name,
                        )
                        if device.type == "cuda":
                            eval_peak_vram_mb = max(
                                eval_peak_vram_mb,
                                torch.cuda.max_memory_allocated(device) / (1024 ** 2),
                            )
                            torch.cuda.reset_peak_memory_stats(device)
            tmp_loss.replace(loss_path)
            _atomic_write_json(
                run_json,
                {
                    "model": args.model,
                    "seed": seed,
                    "params": n_params,
                    "max_classes": MAX_CLASSES,
                    "steps": steps,
                    "checkpoints": sorted_checkpoints,
                    "optimizer": "muon",
                    "lr": args.lr,
                    "weight_decay": WEIGHT_DECAY,
                    "device": args.device,
                    "bf16": use_bf16,
                    "microbatch_size": args.microbatch_size,
                    "query_batch_size": args.query_batch_size,
                    "training_prior": training_prior,
                    "bank_sha256": bank_sha,
                    "manifest_sha256": manifest_sha,
                    "model_file_sha256": model_src_sha,
                    "gpu_name": gpu_name,
                    "torch_version": torch.__version__,
                    "train_time_s": train_time_s,
                    "sec_per_1k_steps": train_time_s * 1000.0 / steps,
                    "train_peak_vram_mb": train_peak_vram_mb,
                    "eval_peak_vram_mb": eval_peak_vram_mb,
                    "peak_vram_mb": train_peak_vram_mb,
                },
            )


@torch.inference_mode()
def cmd_scaling(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    use_bf16 = _supports_bf16(device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    regimes = (
        [("rows", s, 16) for s in (128, 512, 2048, 4096)]
        + [("cols", 256, c) for c in (8, 32, 128)]
    )
    query_rows = 128
    records = []
    for name in MODELS:
        model = _build_model(name, args.pfn_file, args.icl_file).to(device).eval()
        for axis, s, c in regimes:
            status = "ok"
            times_ms = []
            peak_mb = None
            try:
                x = torch.randn(1, s + query_rows, c, device=device, dtype=torch.float32)
                y = torch.randint(MAX_CLASSES, (1, s), device=device, dtype=torch.long)
                cat = (torch.arange(c, device=device) % 2 == 1)[None]
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(device)
                for _ in range(5):
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        _ = model(x, y, cat)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                for _ in range(20):
                    t0 = time.perf_counter()
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        _ = model(x, y, cat)
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    times_ms.append((time.perf_counter() - t0) * 1000.0)
                peak_mb = (
                    torch.cuda.max_memory_allocated(device) / (1024 ** 2)
                    if device.type == "cuda"
                    else 0.0
                )
            except torch.cuda.OutOfMemoryError:
                status = "oom"
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            records.append(
                {
                    "model": name,
                    "axis": axis,
                    "support": s,
                    "query": query_rows,
                    "features": c,
                    "status": status,
                    "median_ms": float(np.median(times_ms)) if times_ms else None,
                    "iqr_ms": float(np.quantile(times_ms, 0.75) - np.quantile(times_ms, 0.25))
                    if times_ms
                    else None,
                    "peak_vram_mb": peak_mb,
                }
            )
            print(f"Scaling {name} {axis} S={s} C={c}: {status} median={records[-1]['median_ms']}", flush=True)
    _atomic_write_json(
        args.out / "scaling.json",
        {
            "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
            "bf16": use_bf16,
            "records": records,
        },
    )


def _unpruned_gradients(
    model: NanoKumoTabular,
    x: torch.Tensor,
    y_support: torch.Tensor,
    y_query: torch.Tensor,
    categorical: torch.Tensor,
    *,
    use_bf16: bool = False,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    support = y_support.shape[1]
    batch, rows, columns = x.shape
    with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=use_bf16):
        missing = x.isnan()
        observed = (~missing[:, :support]).sum(dim=1, keepdim=True)
        total = (
            x[:, :support]
            .masked_fill(missing[:, :support], 0)
            .sum(dim=1, keepdim=True, dtype=torch.float32)
        )
        values = torch.where(missing, total / observed.clamp_min(1), x.float())
        indices = (
            torch.arange(columns, device=x.device)[:, None]
            + x.new_tensor([0, 1, 3], dtype=torch.long)
        ) % columns
        is_cat = categorical[:, indices][:, None]
        freq = torch.where(
            is_cat[..., None], model.cat_frequencies.float(), model.num_frequencies.float()
        )
        angles = values[..., indices, None] * freq
        fourier = torch.cat((angles.sin(), angles.cos()), dim=-1).to(x.dtype)
        cells = torch.where(
            is_cat[..., None], model.cat_project(fourier), model.num_project(fourier)
        ).sum(dim=-2)
        cells = cells + model.missing_project(missing[..., indices].to(cells.dtype))
        cells = cells + F.pad(
            model.cell_label(y_support).to(cells.dtype), (0, 0, 0, rows - support)
        ).unsqueeze(-2)

        readouts = model.readouts.to(cells.dtype).expand(batch, rows, -1, -1)
        frequency = 100_000 ** (
            -torch.arange(0, model.head_width, 2, device=x.device) / model.head_width
        )
        positions = torch.arange(columns + model.readouts.size(0), device=x.device)
        rot_angles = positions[:, None] * frequency
        rotary = rot_angles.cos().to(cells.dtype), rot_angles.sin().to(cells.dtype)
        for inducing, read, write, row in zip(
            model.inducing, model.column_read, model.column_write, model.row_mix, strict=True
        ):
            by_column = cells.transpose(1, 2)
            summary = read(
                inducing.to(cells.dtype).expand(batch, columns, -1, -1),
                by_column[:, :, :support],
            )
            cells = write(by_column, summary).transpose(1, 2)
            tokens = torch.cat((readouts, cells), dim=-2)
            readouts, cells = row(tokens, tokens, rotary).split(
                (model.readouts.size(0), columns), dim=-2
            )

        encoded = model.row_project(model.row_norm(readouts).to(readouts.dtype).flatten(-2))
        encoded = encoded + F.pad(
            model.row_label(y_support).to(encoded.dtype), (0, 0, 0, rows - support)
        )
        for block in model.icl:
            encoded = block(encoded, encoded[:, :support])

        present = F.one_hot(y_support, num_classes=model.num_classes).any(dim=1)
        logits = model.head(encoded[:, support:]).masked_fill(~present[:, None, :], -torch.inf)
        loss = F.cross_entropy(logits.float().flatten(0, 1), y_query.flatten())
    grads = torch.autograd.grad(
        loss, [p for p in model.parameters() if p.requires_grad], allow_unused=True
    )
    return logits.detach(), grads


def _verify_tokenizer_edge_cases(model: NanoKumoTabular, device: torch.device) -> None:
    """Verify factored dual Fourier parity across small C, heterogeneous masks, and all-missing columns."""
    with torch.inference_mode():
        for columns in (1, 2, 3):
            x = torch.randn(2, 10, columns, device=device)
            x[0, :6, 0] = float("nan")  # entirely missing support column
            y = torch.randint(4, (2, 6), device=device)
            y[:, :4] = torch.arange(4, device=device)

            all_false = torch.zeros(2, columns, dtype=torch.bool, device=device)
            assert torch.allclose(
                model._embed_cells(x, y, None),
                model._embed_cells(x, y, all_false),
                atol=1e-6,
            ), f"None vs all-false mask mismatch for C={columns}"

            masks = [
                all_false,
                torch.ones(2, columns, dtype=torch.bool, device=device),
                torch.arange(columns, device=device) % 2 == 1,
                torch.stack(
                    (
                        torch.arange(columns, device=device) % 2 == 0,
                        torch.arange(columns, device=device) % 2 == 1,
                    )
                ),
            ]
            for cat in masks:
                cat2d = cat[None].expand(2, columns) if cat.ndim == 1 else cat
                fast = model._embed_cells(x, y, cat)
                missing = x.isnan()
                observed = (~missing[:, :6]).sum(dim=1, keepdim=True)
                total = (
                    x[:, :6]
                    .masked_fill(missing[:, :6], 0)
                    .sum(dim=1, keepdim=True, dtype=torch.float32)
                )
                values = torch.where(missing, total / observed.clamp_min(1), x.float())
                indices = (
                    torch.arange(columns, device=device)[:, None]
                    + x.new_tensor([0, 1, 3], dtype=torch.long)
                ) % columns
                is_cat = cat2d[:, indices][:, None]
                freq = torch.where(
                    is_cat[..., None], model.cat_frequencies.float(), model.num_frequencies.float()
                )
                angles = values[..., indices, None] * freq
                fourier = torch.cat((angles.sin(), angles.cos()), dim=-1).to(x.dtype)
                ref = torch.where(
                    is_cat[..., None], model.cat_project(fourier), model.num_project(fourier)
                ).sum(dim=-2)
                ref = ref + model.missing_project(missing[..., indices].to(ref.dtype))
                ref = ref + F.pad(model.cell_label(y).to(ref.dtype), (0, 0, 0, 4)).unsqueeze(-2)
                diff = float((fast - ref).abs().max().item())
                assert math.isfinite(diff) and diff < 1e-5, (
                    f"Tokenizer parity failed for C={columns} shape={tuple(cat.shape)}: {diff}"
                )


def cmd_invariants(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    torch.manual_seed(0)
    results = {}
    bf16_supported = device.type == "cpu" or _supports_bf16(device)
    for size in SIZES:
        model = NanoKumoTabular(num_classes=MAX_CLASSES, **SIZES[size]).to(device).eval()
        # Activate zero-initialized residual projections so attention paths contribute.
        with torch.no_grad():
            for block in (*model.column_read, *model.column_write, *model.row_mix, *model.icl):
                nn.init.normal_(block.out_proj.weight, std=0.02)
                nn.init.normal_(block.ff[-1].weight, std=0.02)
        _verify_tokenizer_edge_cases(model, device)
        s, q, c = 24, 12, 8
        xs = torch.randn(1, s, c, device=device)
        xq = torch.randn(1, q, c, device=device)
        xs[0, :4, 0] = float("nan")
        xq[0, :2, 0] = float("nan")
        xq[0, 3, 2] = float("nan")
        ys = torch.randint(4, (1, s), device=device)
        ys[0, :4] = torch.arange(4, device=device)
        cat = torch.tensor([[False, True, False, True, False, True, False, True]], device=device)

        with torch.inference_mode():
            p_full = model(torch.cat((xs, xq), dim=1), ys, cat)[0].softmax(-1)
            p_single = torch.cat(
                [model(torch.cat((xs, xq[:, i : i + 1]), dim=1), ys, cat)[0] for i in range(q)],
                dim=0,
            ).softmax(-1)
            perm = torch.randperm(q, device=device)
            p_perm = model(torch.cat((xs, xq[:, perm]), dim=1), ys, cat)[0].softmax(-1)
            query_batch_diff = float((p_full - p_single).abs().max().item())
            query_perm_diff = float((p_full[perm] - p_perm).abs().max().item())
            absent_prob_max = float(p_full[:, 4:].max().item())

            xq_nan = xq.clone()
            xq_nan[0, 0, 1] = float("nan")
            p_q1 = model(torch.cat((xs, xq), dim=1), ys, cat)[0, 1:].softmax(-1)
            p_q2 = model(torch.cat((xs, xq_nan), dim=1), ys, cat)[0, 1:].softmax(-1)
            query_nan_isolation = float((p_q1 - p_q2).abs().max().item())

        yq = torch.randint(4, (1, q), device=device)
        x_both = torch.cat((xs, xq), dim=1)
        named_params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        params = [p for _, p in named_params]
        logits_pruned = model(x_both, ys, cat)
        loss_pruned = F.cross_entropy(logits_pruned.flatten(0, 1), yq.flatten())
        grads_pruned = torch.autograd.grad(loss_pruned, params)
        logits_ref, grads_ref = _unpruned_gradients(model, x_both, ys, yq, cat)
        assert all(gr is not None for gr in grads_ref), "Reference pass left unused parameters"
        assert torch.isfinite(logits_pruned[:, :, :4]).all() and torch.isfinite(logits_ref[:, :, :4]).all()
        assert torch.isneginf(logits_pruned[:, :, 4:]).all() and torch.isneginf(logits_ref[:, :, 4:]).all()
        pruned_logit_diff = float((logits_pruned.detach()[:, :, :4] - logits_ref[:, :, :4]).abs().max().item())
        grad_diffs = []
        for (name, _), gp, gr in zip(named_params, grads_pruned, grads_ref, strict=True):
            assert torch.isfinite(gp).all() and torch.isfinite(gr).all(), f"Non-finite gradient for {name}"
            grad_diffs.append(float((gp - gr).abs().max().item()))
        pruned_grad_diff = max(grad_diffs)

        entry: dict[str, float] = {
            "query_batch_max_diff": query_batch_diff,
            "query_perm_max_diff": query_perm_diff,
            "query_nan_isolation_max_diff": query_nan_isolation,
            "absent_class_max_prob": absent_prob_max,
            "pruned_logit_max_diff": pruned_logit_diff,
            "pruned_grad_max_diff": pruned_grad_diff,
        }
        assert math.isfinite(query_batch_diff) and query_batch_diff < 1e-5
        assert math.isfinite(query_perm_diff) and query_perm_diff < 1e-5
        assert math.isfinite(query_nan_isolation) and query_nan_isolation < 1e-5
        assert absent_prob_max == 0.0
        assert math.isfinite(pruned_logit_diff) and pruned_logit_diff < 1e-5
        assert math.isfinite(pruned_grad_diff) and pruned_grad_diff < 1e-5

        if bf16_supported:
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                cells_bf16 = model._embed_cells(x_both, ys, cat)
                assert cells_bf16.dtype == torch.bfloat16, (
                    f"Expected bfloat16 cells under autocast, got {cells_bf16.dtype}"
                )
                logits_bf16 = model(x_both, ys, cat)
                loss_bf16 = F.cross_entropy(logits_bf16.float().flatten(0, 1), yq.flatten())
            grads_bf16 = torch.autograd.grad(loss_bf16, params)
            logits_ref_bf16, grads_ref_bf16 = _unpruned_gradients(
                model, x_both, ys, yq, cat, use_bf16=True
            )
            assert all(gr is not None for gr in grads_ref_bf16), "BF16 reference left unused parameters"
            assert torch.isfinite(logits_bf16[:, :, :4]).all() and torch.isfinite(logits_ref_bf16[:, :, :4]).all()
            bf16_logit_diff = float(
                (logits_bf16.detach().float()[:, :, :4] - logits_ref_bf16.float()[:, :, :4])
                .abs()
                .max()
                .item()
            )
            bf16_grad_diffs = []
            for (name, _), gp, gr in zip(named_params, grads_bf16, grads_ref_bf16, strict=True):
                assert torch.isfinite(gp).all() and torch.isfinite(gr).all(), (
                    f"Non-finite bf16 gradient for {name}"
                )
                bf16_grad_diffs.append(float((gp.float() - gr.float()).abs().max().item()))
            bf16_grad_diff = max(bf16_grad_diffs)
            entry["bf16_pruned_logit_max_diff"] = bf16_logit_diff
            entry["bf16_pruned_grad_max_diff"] = bf16_grad_diff
            assert math.isfinite(bf16_logit_diff) and bf16_logit_diff < 5e-2
            assert math.isfinite(bf16_grad_diff) and bf16_grad_diff < 5e-2

        results[size] = entry
    _atomic_write_json(args.out / "invariants.json", results)
    print("Invariants verified:", json.dumps(results, indent=2), flush=True)


def cmd_export(args: argparse.Namespace) -> None:
    """Export TabArena-Lite runs, scores, losses, baselines, scaling, and invariants."""
    args.data.mkdir(parents=True, exist_ok=True)
    arena_manifest = json.loads((args.out / "tabarena_lite" / "manifest.json").read_text(encoding="utf-8"))
    _atomic_write_json(args.data / "tasks.json", arena_manifest)

    runs_out: dict[str, dict[str, dict]] = {}
    score_rows: list[dict] = []
    loss_rows: list[dict] = []
    for model in sorted(MODELS):
        model_dir = args.out / model
        assert model_dir.is_dir(), f"Missing model directory: {model_dir}"
        runs_out[model] = {}
        for seed_dir in sorted(model_dir.glob("seed-*")):
            seed = int(seed_dir.name.removeprefix("seed-"))
            run_info = json.loads((seed_dir / "run.json").read_text(encoding="utf-8"))
            runs_out[model][str(seed)] = {
                k: v for k, v in run_info.items() if k not in ("model", "seed", "model_file_sha256")
            }
            for ckpt_step in run_info["checkpoints"]:
                eval_file = seed_dir / "eval" / f"step-{ckpt_step:06d}.jsonl"
                for line in eval_file.read_text(encoding="utf-8").splitlines():
                    if not line:
                        continue
                    row = json.loads(line)
                    score_rows.append(
                        {
                            k: row[k]
                            for k in (
                                "accuracy",
                                "dataset",
                                "elapsed_s",
                                "log_loss",
                                "model",
                                "n_classes",
                                "roc_auc",
                                "seed",
                                "step",
                                "task_id",
                            )
                        }
                    )
            for line in (seed_dir / "loss.jsonl").read_text(encoding="utf-8").splitlines():
                if not line:
                    continue
                row = json.loads(line)
                loss_rows.append(
                    {
                        "elapsed_s": row["elapsed_s"],
                        "loss": row["loss"],
                        "model": model,
                        "seed": seed,
                        "step": row["step"],
                    }
                )
    _atomic_write_json(args.data / "runs.json", runs_out)

    for fname, rows in (("scores.jsonl", score_rows), ("losses.jsonl", loss_rows)):
        tmp = (args.data / fname).with_suffix(".tmp.jsonl")
        tmp.write_text(
            "".join(json.dumps(r, sort_keys=True, allow_nan=False) + "\n" for r in rows),
            encoding="utf-8",
        )
        tmp.replace(args.data / fname)

    base_rows: list[dict] = []
    for base_name in ("dummy", "kumo_tabular_m", "logreg", "rf"):
        base_file = args.out / "baselines" / f"{base_name}.jsonl"
        assert base_file.is_file(), f"Missing baseline results: {base_file}"
        for line in base_file.read_text(encoding="utf-8").splitlines():
            if not line:
                continue
            row = json.loads(line)
            base_rows.append(
                {
                    k: row[k]
                    for k in ("accuracy", "dataset", "log_loss", "model", "n_classes", "roc_auc", "task_id")
                }
            )
    tmp_base = (args.data / "baselines.jsonl").with_suffix(".tmp.jsonl")
    tmp_base.write_text(
        "".join(json.dumps(r, sort_keys=True, allow_nan=False) + "\n" for r in base_rows),
        encoding="utf-8",
    )
    tmp_base.replace(args.data / "baselines.jsonl")

    for name in ("scaling.json", "invariants.json"):
        src = args.out / name
        assert src.is_file(), f"Missing {src}"
        _atomic_write_json(args.data / name, json.loads(src.read_text(encoding="utf-8")))
    print(f"Exported benchmark data to {args.data}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare")
    p_prep.add_argument("--out", required=True, type=Path)
    p_prep.add_argument("--eval-seed", type=int, default=0)
    p_prep.add_argument("--max-support", type=int, default=512)
    p_prep.set_defaults(run=cmd_prepare)

    p_run = sub.add_parser("train-eval")
    p_run.add_argument("--out", required=True, type=Path)
    p_run.add_argument("--bank-dir", required=True, type=Path)
    p_run.add_argument("--model", required=True, choices=MODELS)
    p_run.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p_run.add_argument("--pfn-file", required=True, type=Path)
    p_run.add_argument("--icl-file", required=True, type=Path)
    p_run.add_argument("--device", default="cuda")
    p_run.add_argument("--lr", type=float, default=3e-4)
    p_run.add_argument("--microbatch-size", type=int, default=4)
    p_run.add_argument("--checkpoints", nargs="+", type=int, default=[500, 1000, 2000, 3500, 5000])
    p_run.add_argument("--query-batch-size", type=int, default=512)
    p_run.set_defaults(run=cmd_train_eval)

    p_scale = sub.add_parser("scaling")
    p_scale.add_argument("--out", required=True, type=Path)
    p_scale.add_argument("--pfn-file", required=True, type=Path)
    p_scale.add_argument("--icl-file", required=True, type=Path)
    p_scale.add_argument("--device", default="cuda")
    p_scale.set_defaults(run=cmd_scaling)

    p_inv = sub.add_parser("invariants")
    p_inv.add_argument("--out", required=True, type=Path)
    p_inv.add_argument("--device", default="cpu")
    p_inv.set_defaults(run=cmd_invariants)

    p_exp = sub.add_parser("export")
    p_exp.add_argument("--out", required=True, type=Path)
    p_exp.add_argument("--data", required=True, type=Path)
    p_exp.set_defaults(run=cmd_export)

    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
