"""Evaluate nanoKumoTabular, nanoTabPFN, and nanoTabICL checkpoints on TabBench-Bio (cap_2000_n100)."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.multiclass import type_of_target
from sklearn.utils.validation import check_is_fitted
from tabbench_bio import Leaderboard
import torch

from nanokumotabular.classifier import NanoKumoTabularClassifier, _as_frame, _fit_preprocess
from nanokumotabular.model import _sha256, resolve_checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark import (
    MODELS,
    _ICLAdapter,
    _PFNAdapter,
    _atomic_write_json,
    _supports_bf16,
)

PREPROCESSING_VERSION = "order_preserving_minus1"

# The TabBench-Bio cap_2000_n100 classification datasets used in the benchmark.
DATASETS = (
    "FusionAI-NTv2-GeneFusion",
    "GEO-GSE10893",
    "GEO-GSE147221-Methylation-Schizophrenia",
    "GEO-GSE42861-Methylation-RA",
    "GEO-GSE50660-Methylation-Smoking",
    "MGYS00001056",
    "MGYS00001255",
    "MGYS00002425",
    "MGYS00005285",
    "MGYS00005379",
    "MGYS00005380",
    "MGYS00005381",
    "MGYS00005384",
    "MGYS00006282",
    "MoleculeNet-Tox21-NR-AhR",
    "MoleculeNet-Tox21-SR-MMP",
    "OpenML-1083",
    "OpenML-1084",
    "OpenML-1088",
    "OpenML-1106",
    "OpenML-1137",
    "OpenML-1138",
    "OpenML-1140",
    "OpenML-1458",
    "TCGA-TCGA-BRCA_Gene-Expression-Quantification",
    "TCGA-TCGA-HNSC_Gene-Expression-Quantification",
    "TDC-AMES",
    "TDC-BBB-Martins",
    "TDC-CYP3A4-Veith",
    "gut-cirrhosis",
    "local-BRCA_Evo2-VEP",
    "local-DeepLoc2-Fungi-ESM2",
)
METRICS = ("accuracy", "balanced_accuracy", "f1_macro", "matthews_corrcoef")


def _checkpoint_max_classes(kind: str, state: dict) -> int:
    if kind == "nanokumo":
        return state["model_kwargs"]["num_classes"]
    if kind == "nanotabicl":
        return state["model_kwargs"]["max_classes"]
    return state["max_classes"]


class _AdapterClassifier(ClassifierMixin, BaseEstimator):
    """Minimal scikit-learn wrapper for nanoTabPFN / nanoTabICL benchmark checkpoints."""

    def __init__(
        self,
        kind: str,
        checkpoint: str | Path,
        model_file: str | Path,
        device: str = "cpu",
        query_batch_size: int = 32,
    ) -> None:
        self.kind = kind
        self.checkpoint = checkpoint
        self.model_file = model_file
        self.device = device
        self.query_batch_size = query_batch_size

    def fit(self, X, y):
        frame = _as_frame(X)
        targets = np.asarray(y)
        assert targets.ndim == 1 and len(targets) == len(frame)
        assert type_of_target(targets) in ("binary", "multiclass")
        classes, labels = np.unique(targets, return_inverse=True)
        state = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
        max_classes = _checkpoint_max_classes(self.kind, state)
        assert 2 <= len(classes) <= max_classes, (
            f"Checkpoint supports 2 to {max_classes} classes, got {len(classes)}"
        )

        preprocess, _ = _fit_preprocess(frame)

        if self.kind == "nanotabpfn":
            adapter = _PFNAdapter(Path(self.model_file), max_classes)
        else:
            adapter = _ICLAdapter(Path(self.model_file), state["model_kwargs"])
        adapter.load_state_dict(state["model"])
        self.model_ = adapter.to(self.device).eval()
        self.classes_ = classes
        self.n_features_in_ = frame.shape[1]
        self.input_columns_ = frame.columns
        self._fitted_on_dataframe_ = isinstance(X, pd.DataFrame)
        self.preprocess_ = preprocess
        self.x_support_ = torch.as_tensor(preprocess(frame), dtype=torch.float32, device=self.device)
        self.y_support_ = torch.as_tensor(labels, dtype=torch.long, device=self.device)[None]
        return self

    @torch.inference_mode()
    def predict_proba(self, X):
        check_is_fitted(self)
        frame = _as_frame(X)
        assert len(frame) > 0, "Expected at least one query row"
        assert frame.shape[1] == self.n_features_in_, (
            f"Expected {self.n_features_in_} features, got {frame.shape[1]}"
        )
        if isinstance(X, pd.DataFrame):
            if self._fitted_on_dataframe_:
                assert frame.columns.equals(self.input_columns_), (
                    "Query DataFrame columns must match fit columns"
                )
            else:
                frame = frame.set_axis(self.input_columns_, axis="columns")
        else:
            frame.columns = self.input_columns_
        device = self.x_support_.device
        query = torch.as_tensor(self.preprocess_(frame), dtype=torch.float32, device=device)
        use_bf16 = _supports_bf16(device)
        probs = []
        for batch in query.split(self.query_batch_size):
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits = self.model_(torch.cat((self.x_support_, batch), dim=0)[None], self.y_support_)[
                    0, :, : len(self.classes_)
                ]
            assert torch.isfinite(logits).all(), f"Non-finite logits from {self.kind}"
            probs.append(logits.float().softmax(dim=-1).cpu().numpy())
        return np.concatenate(probs, axis=0)

    def predict(self, X):
        probabilities = self.predict_proba(X)
        return self.classes_[probabilities.argmax(axis=1)]


class _BF16NanoKumoTabularClassifier(NanoKumoTabularClassifier):
    """Run NanoKumoTabularClassifier under CUDA bfloat16 autocast to match benchmark.py and adapters."""

    @torch.inference_mode()
    def predict_proba(self, X):
        device = torch.device(self.device)
        with torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=_supports_bf16(device)
        ):
            return super().predict_proba(X)


def create_model(task: str):
    """TabBench-Bio model factory loaded by `python -m tabbench_bio.evaluate`."""
    assert task == "classification", f"Unsupported task: {task}"
    torch.set_num_threads(int(os.environ["NANOKUMO_TBB_THREADS"]))
    kind = os.environ["NANOKUMO_TBB_MODEL"]
    checkpoint = os.environ["NANOKUMO_TBB_CHECKPOINT"]
    device = os.environ["NANOKUMO_TBB_DEVICE"]
    query_batch_size = int(os.environ["NANOKUMO_TBB_QUERY_BATCH_SIZE"])
    if kind == "nanokumo":
        return _BF16NanoKumoTabularClassifier(checkpoint, device, query_batch_size)
    assert kind in ("nanotabpfn", "nanotabicl"), f"Unsupported model kind: {kind}"
    return _AdapterClassifier(
        kind, checkpoint, os.environ["NANOKUMO_TBB_MODEL_FILE"], device, query_batch_size
    )


def _run_one(
    kind: str,
    checkpoint: str | Path,
    output: Path,
    name: str,
    device: str,
    query_batch_size: int,
    threads: int,
    datasets: tuple[str, ...] | list[str],
    model_file: Path | None = None,
    baseline: str | None = None,
    cache_dir: Path | None = None,
) -> None:
    ckpt = (
        resolve_checkpoint(str(checkpoint))
        if kind == "nanokumo"
        else Path(checkpoint)
    ).resolve(strict=True)
    datasets = datasets or DATASETS
    env = {
        **os.environ,
        "NANOKUMO_TBB_MODEL": kind,
        "NANOKUMO_TBB_CHECKPOINT": str(ckpt),
        "NANOKUMO_TBB_DEVICE": device,
        "NANOKUMO_TBB_QUERY_BATCH_SIZE": str(query_batch_size),
        "NANOKUMO_TBB_THREADS": str(threads),
    }
    if kind != "nanokumo":
        assert model_file is not None and model_file.is_file(), f"--model-file is required for {kind}"
        env["NANOKUMO_TBB_MODEL_FILE"] = str(model_file.resolve(strict=True))

    command = [
        sys.executable,
        "-m",
        "tabbench_bio.evaluate",
        "--model",
        str(Path(__file__).resolve()),
        "--task",
        "classification",
        "--cell",
        "cap_2000_n100",
        "--name",
        name,
        "--threads",
        str(threads),
        "--output",
        str(output),
    ]
    for dataset in datasets:
        command.extend(("--dataset", dataset))
    frozen_reference = {}
    if baseline and cache_dir:
        version = f"v{baseline.removeprefix('v')}"
        if version[1:].replace(".", "").isdigit():
            reference = cache_dir / "releases" / version / "baseline.json"
            if reference.is_file():
                frozen_reference = json.loads(reference.read_text(encoding="utf-8"))
                assert frozen_reference["tag"] == version
                baseline = str(Path(frozen_reference["path"]).resolve(strict=True))
    if baseline:
        command.extend(("--baseline", baseline))
    if cache_dir:
        command.extend(("--cache-dir", str(cache_dir)))
    subprocess.run(command, env=env, check=True)
    if frozen_reference:
        produced = json.loads((output / "baseline.json").read_text(encoding="utf-8"))
        assert produced["sha256"] == frozen_reference["sha256"], "Cached baseline digest mismatch"
        _atomic_write_json(output / "baseline.json", frozen_reference)


def _step_dir(run_dir: Path, model: str, seed: int, step: int) -> Path:
    return run_dir / "tabbench_bio" / model / f"seed-{seed}" / f"step-{step:06d}"


def cmd_single(args: argparse.Namespace) -> None:
    assert args.query_batch_size > 0 and args.threads > 0
    _run_one(
        kind=args.model,
        checkpoint=args.checkpoint,
        output=args.output,
        name=args.name or args.model,
        device=args.device,
        query_batch_size=args.query_batch_size,
        threads=args.threads,
        datasets=args.dataset,
        model_file=args.model_file,
        baseline=args.baseline,
        cache_dir=args.cache_dir,
    )


def cmd_suite(args: argparse.Namespace) -> None:
    assert args.query_batch_size > 0 and args.threads > 0 and args.steps
    local_baseline_sha = (
        _sha256(Path(args.baseline))
        if args.baseline and Path(args.baseline).is_file()
        else None
    )
    for model in args.models:
        kind = "nanokumo" if model.startswith("nanokumo-") else model
        model_file = (
            args.pfn_file
            if kind == "nanotabpfn"
            else (args.icl_file if kind == "nanotabicl" else None)
        )
        model_file_sha = _sha256(model_file) if model_file is not None else None
        for step in args.steps:
            for seed in args.seeds:
                ckpt = args.run_dir / model / f"seed-{seed}" / "checkpoints" / f"step-{step:06d}.pt"
                assert ckpt.is_file(), f"Missing checkpoint: {ckpt}"
                ckpt_sha = _sha256(ckpt)
                out_dir = _step_dir(args.run_dir, model, seed, step)
                meta_path = out_dir / "tbb_meta.json"
                if (
                    meta_path.is_file()
                    and (out_dir / "baseline.json").is_file()
                    and (out_dir / "report" / "leaderboard.csv").is_file()
                    and (out_dir / "metrics" / "classification_metrics.csv").is_file()
                ):
                    saved_meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    saved_baseline = json.loads((out_dir / "baseline.json").read_text(encoding="utf-8"))
                    baseline_ok = saved_meta["baseline_sha256"] == saved_baseline["sha256"] and (
                        local_baseline_sha is None or saved_baseline["sha256"] == local_baseline_sha
                    )
                    if (
                        saved_meta["checkpoint_sha256"] == ckpt_sha
                        and saved_meta["model_file_sha256"] == model_file_sha
                        and saved_meta["baseline"] == args.baseline
                        and baseline_ok
                        and saved_meta["preprocessing_version"] == PREPROCESSING_VERSION
                        and tuple(saved_meta["datasets"]) == DATASETS
                    ):
                        print(f"Reusing {out_dir}", flush=True)
                        continue
                if out_dir.exists():
                    shutil.rmtree(out_dir)
                out_dir.parent.mkdir(parents=True, exist_ok=True)
                run_name = f"{model}-s{seed}-step{step}"
                print(f"[TBB] {model} seed={seed} step={step} -> {out_dir}", flush=True)
                _run_one(
                    kind=kind,
                    checkpoint=ckpt,
                    output=out_dir,
                    name=run_name,
                    device=args.device,
                    query_batch_size=args.query_batch_size,
                    threads=args.threads,
                    datasets=DATASETS,
                    model_file=model_file,
                    baseline=args.baseline,
                    cache_dir=args.cache_dir,
                )
                baseline_info = json.loads((out_dir / "baseline.json").read_text(encoding="utf-8"))
                _atomic_write_json(
                    meta_path,
                    {
                        "checkpoint_sha256": ckpt_sha,
                        "model_file_sha256": model_file_sha,
                        "baseline": args.baseline,
                        "baseline_sha256": baseline_info["sha256"],
                        "preprocessing_version": PREPROCESSING_VERSION,
                        "datasets": list(DATASETS),
                    },
                )


def _summarize_seed(out_dir: Path, run_name: str) -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    metadata = json.loads((out_dir / "tbb_meta.json").read_text(encoding="utf-8"))
    assert tuple(metadata["datasets"]) == DATASETS, f"Unexpected benchmark datasets in {out_dir}"
    clf_df = pd.read_csv(out_dir / "metrics" / "classification_metrics.csv")
    lb_df = pd.read_csv(out_dir / "report" / "leaderboard.csv")
    sub = clf_df.loc[clf_df["model"] == run_name].copy()
    assert len(sub) == len(DATASETS) * 5, f"Expected {len(DATASETS) * 5} folds in {out_dir}, got {len(sub)}"
    ds_means = sub.groupby("key")[list(METRICS)].mean()
    assert set(ds_means.index) == {f"{dataset}_0" for dataset in DATASETS}, (
        f"Unexpected metrics datasets in {out_dir}"
    )
    elo_rows = lb_df.loc[lb_df["model_id"] == run_name, "Elo"]
    assert len(elo_rows) == 1, f"Missing Elo row for {run_name} in {out_dir}"
    entry = {f"{m}_mean": float(ds_means[m].mean()) for m in METRICS}
    entry["elo"] = float(elo_rows.iloc[0])
    entry["n_datasets"] = len(DATASETS)
    entry["n_folds"] = len(sub)
    return entry, sub, clf_df, lb_df


def cmd_export(args: argparse.Namespace) -> None:
    """Aggregate multi-step TabBench-Bio outputs into evaluation/data/tabbench_bio.json and folds CSV."""
    args.data.mkdir(parents=True, exist_ok=True)
    steps = sorted(args.steps)
    final_step = steps[-1]
    baselines: dict[str, dict] = {}
    release_tag: str | None = None
    baseline_sha: str | None = None
    models_final: dict[str, dict] = {}
    steps_summary: dict[str, dict[str, dict]] = {}
    fold_frames: list[pd.DataFrame] = []

    for model in sorted(MODELS):
        steps_summary[model] = {}
        for step in steps:
            per_seed: dict[str, dict] = {}
            for seed in sorted(args.seeds):
                out_dir = _step_dir(args.run_dir, model, seed, step)
                run_name = f"{model}-s{seed}-step{step}"
                entry, sub, clf_df, lb_df = _summarize_seed(out_dir, run_name)
                per_seed[str(seed)] = entry
                sub["arch"] = model
                sub["train_seed"] = seed
                sub["step"] = step
                fold_frames.append(sub)

                saved_meta = json.loads((out_dir / "tbb_meta.json").read_text(encoding="utf-8"))
                base_json = json.loads((out_dir / "baseline.json").read_text(encoding="utf-8"))
                cur_sha = base_json["sha256"]
                cur_tag = base_json["tag"]
                assert saved_meta["baseline_sha256"] == cur_sha, (
                    f"Meta/baseline digest mismatch in {out_dir}"
                )
                if not baselines:
                    release_tag = cur_tag
                    baseline_sha = cur_sha
                    base_clf = clf_df.loc[clf_df["model"] != run_name].copy()
                    base_lb = Leaderboard(pd.DataFrame(), base_clf).rank("classification")
                    ref_models = sorted(set(base_clf["model"]))
                    elo_map = dict(zip(base_lb["model_id"], base_lb["Elo"], strict=True))
                    for ref in ref_models:
                        rsub = base_clf.loc[base_clf["model"] == ref]
                        rds = rsub.groupby("key")[list(METRICS)].mean()
                        assert set(rds.index) <= set(sub["key"])
                        b_entry = {f"{m}_mean": float(rds[m].mean()) for m in METRICS}
                        b_entry["elo"] = float(elo_map[ref])
                        b_entry["n_datasets"] = len(rds)
                        b_entry["n_folds"] = len(rsub)
                        baselines[ref] = b_entry
                else:
                    assert cur_sha == baseline_sha and cur_tag == release_tag, (
                        f"Baseline provenance mismatch in {out_dir}: "
                        f"expected {release_tag} ({baseline_sha}), got {cur_tag} ({cur_sha})"
                    )

            agg: dict[str, object] = {}
            for m in METRICS:
                vals = [per_seed[str(s)][f"{m}_mean"] for s in sorted(args.seeds)]
                agg[f"{m}_mean"] = float(np.mean(vals))
                agg[f"{m}_sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            elos = [per_seed[str(s)]["elo"] for s in sorted(args.seeds)]
            agg["elo_mean"] = float(np.mean(elos))
            agg["elo_sd"] = float(np.std(elos, ddof=1)) if len(elos) > 1 else 0.0
            agg["per_seed"] = per_seed
            steps_summary[model][str(step)] = agg
            if step == final_step:
                models_final[model] = agg

    payload = {
        "baseline_release": release_tag,
        "baseline_sha256": baseline_sha,
        "cell": "cap_2000_n100",
        "n_datasets": len(DATASETS),
        "n_folds_per_seed": len(DATASETS) * 5,
        "baselines": baselines,
        "models": models_final,
        "steps": steps_summary,
    }
    _atomic_write_json(args.data / "tabbench_bio.json", payload)
    folds_out = pd.concat(fold_frames, ignore_index=True)
    tmp_csv = (args.data / "tabbench_bio_folds.csv").with_suffix(".tmp.csv")
    folds_out.to_csv(tmp_csv, index=False)
    tmp_csv.replace(args.data / "tabbench_bio_folds.csv")
    print(f"Exported TabBench-Bio summary ({len(steps)} steps) to {args.data}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_single = sub.add_parser("single")
    p_single.add_argument("--model", choices=("nanokumo", "nanotabpfn", "nanotabicl"), default="nanokumo")
    p_single.add_argument("--checkpoint", required=True)
    p_single.add_argument("--model-file", type=Path)
    p_single.add_argument("--name")
    p_single.add_argument("--output", required=True, type=Path)
    p_single.add_argument("--device", default="cpu")
    p_single.add_argument("--query-batch-size", type=int, default=32)
    p_single.add_argument("--threads", type=int, default=4)
    p_single.add_argument("--dataset", action="append", default=[])
    p_single.add_argument("--baseline")
    p_single.add_argument("--cache-dir", type=Path)
    p_single.set_defaults(run=cmd_single)

    p_suite = sub.add_parser("suite")
    p_suite.add_argument("--run-dir", required=True, type=Path)
    p_suite.add_argument("--pfn-file", required=True, type=Path)
    p_suite.add_argument("--icl-file", required=True, type=Path)
    p_suite.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    p_suite.add_argument("--steps", nargs="+", type=int, default=[500, 1000, 2000, 3500, 5000])
    p_suite.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p_suite.add_argument("--device", default="cuda")
    p_suite.add_argument("--query-batch-size", type=int, default=64)
    p_suite.add_argument("--threads", type=int, default=8)
    p_suite.add_argument("--baseline")
    p_suite.add_argument("--cache-dir", type=Path)
    p_suite.set_defaults(run=cmd_suite)

    p_exp = sub.add_parser("export")
    p_exp.add_argument("--run-dir", required=True, type=Path)
    p_exp.add_argument("--data", required=True, type=Path)
    p_exp.add_argument("--steps", nargs="+", type=int, default=[500, 1000, 2000, 3500, 5000])
    p_exp.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p_exp.set_defaults(run=cmd_export)

    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
