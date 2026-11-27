"""Summarize multi-seed TabArena-Lite runs, throughput, scaling, and invariants."""

import argparse
import json
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / "data"
MODELS = (
    "nanotabpfn",
    "nanokumo-small",
    "nanotabicl",
    "nanokumo-medium",
)
DEFAULT_PAIRS = (
    ("nanokumo-small", "nanotabpfn"),
    ("nanokumo-medium", "nanotabicl"),
)


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def load_benchmark(data: Path) -> dict:
    manifest = json.loads((data / "tasks.json").read_text(encoding="utf-8"))
    folds = manifest["folds"]
    binary_ids = sorted(f["task_id"] for f in folds if f["n_classes"] == 2)
    multi_ids = sorted(f["task_id"] for f in folds if f["n_classes"] > 2)
    all_ids = {f["task_id"] for f in folds}

    raw_runs = json.loads((data / "runs.json").read_text(encoding="utf-8"))
    runs: dict[str, dict[int, dict]] = {}
    for model in MODELS:
        if model not in raw_runs:
            continue
        runs[model] = {
            int(seed): {"run": info, "evals": {}, "losses": {}, "elapsed": {}}
            for seed, info in sorted(raw_runs[model].items(), key=lambda item: int(item[0]))
        }

    for row in _read_jsonl(data / "scores.jsonl"):
        model = row["model"]
        if model not in runs:
            continue
        seed_entry = runs[model][int(row["seed"])]
        step = int(row["step"])
        evals = seed_entry["evals"]
        if step not in evals:
            evals[step] = {}
        task_id = int(row["task_id"])
        assert task_id not in evals[step], (
            f"Duplicate task {task_id} for {model} seed {row['seed']} step {step}"
        )
        evals[step][task_id] = row

    for row in _read_jsonl(data / "losses.jsonl"):
        model = row["model"]
        if model not in runs:
            continue
        seed_entry = runs[model][int(row["seed"])]
        step = int(row["step"])
        seed_entry["losses"][step] = float(row["loss"])
        seed_entry["elapsed"][step] = float(row["elapsed_s"])

    for model, seeds in runs.items():
        assert seeds, f"No seeds for {model}"
        for seed, entry in seeds.items():
            assert entry["evals"], f"No eval rows for {model} seed {seed}"
            assert entry["losses"], f"No loss rows for {model} seed {seed}"
            for step, by_task in entry["evals"].items():
                assert by_task.keys() == all_ids, (
                    f"Task mismatch in {model} seed {seed} step {step}"
                )

    baselines: dict[str, dict[int, dict]] = {}
    for row in _read_jsonl(data / "baselines.jsonl"):
        model = row["model"]
        if model not in baselines:
            baselines[model] = {}
        task_id = int(row["task_id"])
        assert task_id not in baselines[model], (
            f"Duplicate baseline task {task_id} for {model}"
        )
        baselines[model][task_id] = row
    for name, by_task in baselines.items():
        assert by_task.keys() == all_ids, f"Baseline task mismatch in {name}"

    return {
        "manifest": manifest,
        "binary_ids": binary_ids,
        "multi_ids": multi_ids,
        "runs": runs,
        "baselines": baselines,
    }


def _summarize_model(seeds: dict[int, dict], binary_ids: list[int], multi_ids: list[int]) -> dict:
    seed_keys = sorted(seeds)
    steps = sorted(seeds[seed_keys[0]]["evals"])
    assert all(sorted(seeds[s]["evals"]) == steps for s in seed_keys)
    by_step = {}
    for step in steps:
        bin_means = [
            float(np.mean([seeds[s]["evals"][step][tid]["roc_auc"] for tid in binary_ids]))
            for s in seed_keys
        ]
        bin_medians = [
            float(np.median([seeds[s]["evals"][step][tid]["roc_auc"] for tid in binary_ids]))
            for s in seed_keys
        ]
        step_entry: dict[str, object] = {
            "binary_auc_mean": float(np.mean(bin_means)),
            "binary_auc_sd": float(np.std(bin_means, ddof=1)) if len(seed_keys) > 1 else 0.0,
            "binary_auc_median": float(np.mean(bin_medians)),
        }
        if multi_ids:
            multi_nll = [
                float(np.mean([seeds[s]["evals"][step][tid]["log_loss"] for tid in multi_ids]))
                for s in seed_keys
            ]
            multi_acc = [
                float(np.mean([seeds[s]["evals"][step][tid]["accuracy"] for tid in multi_ids]))
                for s in seed_keys
            ]
            step_entry["multi_nll_mean"] = float(np.mean(multi_nll))
            step_entry["multi_nll_sd"] = float(np.std(multi_nll, ddof=1)) if len(seed_keys) > 1 else 0.0
            step_entry["multi_acc_mean"] = float(np.mean(multi_acc))
            step_entry["multi_acc_sd"] = float(np.std(multi_acc, ddof=1)) if len(seed_keys) > 1 else 0.0
        if all(step in seeds[s]["losses"] for s in seed_keys):
            step_losses = [seeds[s]["losses"][step] for s in seed_keys]
            step_entry["train_loss_mean"] = float(np.mean(step_losses))
            step_entry["train_loss_sd"] = float(np.std(step_losses, ddof=1)) if len(seed_keys) > 1 else 0.0
        if all(step in seeds[s]["elapsed"] for s in seed_keys):
            step_elapsed = [seeds[s]["elapsed"][step] for s in seed_keys]
            step_entry["elapsed_s_mean"] = float(np.mean(step_elapsed))
            step_entry["elapsed_s_sd"] = float(np.std(step_elapsed, ddof=1)) if len(seed_keys) > 1 else 0.0
        by_step[str(step)] = step_entry

    first = seeds[seed_keys[0]]["run"]
    sec_per_1k = [seeds[s]["run"]["sec_per_1k_steps"] for s in seed_keys]
    peak_vram = [seeds[s]["run"]["peak_vram_mb"] for s in seed_keys]
    final_train_losses = [seeds[s]["losses"][steps[-1]] for s in seed_keys]
    return {
        "params": first["params"],
        "seeds": seed_keys,
        "gpu_name": first["gpu_name"],
        "sec_per_1k_mean": float(np.mean(sec_per_1k)),
        "sec_per_1k_sd": float(np.std(sec_per_1k, ddof=1)) if len(seed_keys) > 1 else 0.0,
        "peak_vram_mb_max": float(np.max(peak_vram)),
        "final_train_loss_mean": float(np.mean(final_train_losses)),
        "steps": by_step,
    }


def _paired_comparison(
    runs: dict[str, dict[int, dict]],
    candidate: str,
    reference: str,
    task_ids: list[int],
    metric: str,
    step: int,
    *,
    higher_is_better: bool = True,
) -> dict:
    seeds = sorted(runs[candidate])
    assert seeds == sorted(runs[reference]), f"Seed mismatch: {candidate} vs {reference}"
    diff = np.array([
        [
            runs[candidate][s]["evals"][step][tid][metric]
            - runs[reference][s]["evals"][step][tid][metric]
            for tid in task_ids
        ]
        for s in seeds
    ])
    rng = np.random.default_rng(0)
    s_idx = rng.integers(len(seeds), size=(2000, len(seeds), 1))
    t_idx = rng.integers(len(task_ids), size=(2000, 1, len(task_ids)))
    boot = diff[s_idx, t_idx].mean(axis=(1, 2))
    task_means = diff.mean(axis=0)
    signed = task_means if higher_is_better else -task_means
    return {
        "candidate": candidate,
        "reference": reference,
        "step": step,
        "metric": metric,
        "tasks": len(task_ids),
        "seeds": len(seeds),
        "mean_difference": float(diff.mean()),
        "bootstrap_95_ci": np.quantile(boot, [0.025, 0.975]).tolist(),
        "wins": int((signed > 1e-8).sum()),
        "ties": int((np.abs(signed) <= 1e-8).sum()),
        "losses": int((signed < -1e-8).sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--compare", nargs=2, action="append", default=[])
    args = parser.parse_args()

    loaded = load_benchmark(args.data)
    runs = loaded["runs"]
    binary_ids = loaded["binary_ids"]
    multi_ids = loaded["multi_ids"]

    summary: dict[str, object] = {
        "binary_tasks": len(binary_ids),
        "multiclass_tasks": len(multi_ids),
        "models": {
            model: _summarize_model(runs[model], binary_ids, multi_ids)
            for model in MODELS
            if model in runs
        },
        "baselines": {
            name: {
                "binary_auc_mean": float(np.mean([rows[t]["roc_auc"] for t in binary_ids])),
                "binary_auc_median": float(np.median([rows[t]["roc_auc"] for t in binary_ids])),
                "multi_nll_mean": float(np.mean([rows[t]["log_loss"] for t in multi_ids]))
                if multi_ids
                else None,
                "multi_acc_mean": float(np.mean([rows[t]["accuracy"] for t in multi_ids]))
                if multi_ids
                else None,
            }
            for name, rows in loaded["baselines"].items()
        },
    }

    if runs:
        first_model = next(iter(runs.values()))
        first_seed = next(iter(first_model.values()))
        final_step = max(first_seed["evals"])
        pairs = list(DEFAULT_PAIRS) + [tuple(p) for p in args.compare]
        summary["comparisons"] = [
            _paired_comparison(runs, cand, ref, binary_ids, "roc_auc", final_step)
            for cand, ref in pairs
            if cand in runs and ref in runs
        ]
        if multi_ids:
            summary["multiclass_comparisons"] = [
                _paired_comparison(
                    runs,
                    cand,
                    ref,
                    multi_ids,
                    "log_loss",
                    final_step,
                    higher_is_better=False,
                )
                for cand, ref in pairs
                if cand in runs and ref in runs
            ]

    for extra in ("scaling.json", "invariants.json", "tabbench_bio.json"):
        path = args.data / extra
        if path.exists():
            summary[path.stem] = json.loads(path.read_text(encoding="utf-8"))

    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
