# Evaluation Data

Archived results from the shared-trainer TabArena-Lite v0.1 benchmark (`30` binary + `8` multiclass `K<=8` classification tasks, `repeat=0`, `fold=0`, `max_support=512`, `eval_seed=0`) across `nanotabpfn`, `nanokumo-small`, `nanotabicl`, and `nanokumo-medium` (`5,000` steps = `160,000` episodes, seeds `0..2`, H100 `bf16`), alongside the four matched reference baselines shared with TabBench-Bio: `DummyClassifier(strategy="prior")`, `RandomForestClassifier(n_estimators=300, max_depth=None, max_leaf_nodes=15000)`, `LogisticRegression(max_iter=1000)`, and pretrained NVIDIA `KumoTabular` Medium (`61.49M` parameters, HF revision `bd7fa122`, 8 estimators without `SelectColumns`).

## Files

- `tasks.json`: Frozen TabArena-Lite v0.1 task manifest (`suite_id=457`, split sizes, skipped regression tasks, and fold digests).
- `runs.json`: Per-model, per-seed run configuration, parameter counts, throughput (`sec_per_1k_steps`), separate `train_peak_vram_mb` / `eval_peak_vram_mb`, SHA-256 digests, and episode mixture counts.
- `scores.jsonl`: Per-checkpoint evaluation scores (`step` in `{500, 1000, 2000, 3500, 5000}`) across all 38 tasks and 3 seeds.
- `losses.jsonl`: Training cross-entropy trajectories and cumulative elapsed time across steps `1..5000`.
- `baselines.jsonl`: Matched reference baseline scores (`dummy`, `rf`, `logreg`, `kumo_tabular_m`) on the same frozen splits.
- `scaling.json`: H100 `bf16` forward latency and peak VRAM across sequence and feature widths.
- `invariants.json`: Active-weight H100 numerical query-independence, NaN-isolation, absent-class masking, and pruning parity checks.
- `tabbench_bio.json` & `tabbench_bio_folds.csv`: Zero-shot TabBench-Bio (`cap_2000_n100`, `v1.5.0`) evaluation across all five checkpoints (`step` in `{500, 1000, 2000, 3500, 5000}`) and all 31 $K \le 10$ biological classification tasks (155 folds/seed).
- `environment.txt`: Exact `uv pip freeze` of the Python 3.13.5 / `torch==2.9.1+cu128` / `open-tabular-priors==0.1.1` environment that produced these results.

## Reproduce Analysis & Plots

```sh
bash evaluation/run_all.sh
uv run python evaluation/analyze.py --data evaluation/data
uv run --with matplotlib python evaluation/plot.py --data evaluation/data --out evaluation/figures
```
