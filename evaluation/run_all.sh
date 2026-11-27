#!/usr/bin/env bash
# End-to-end benchmark pipeline for nanoKumo (TabArena-Lite v0.1 + TabBench-Bio cap_2000_n100).
# Usage:
#   OUT=/path/to/run PFN_FILE=/path/to/nanoTabPFN/model.py ICL_FILE=/path/to/nanoTabICL/model.py \
#     PYTHON=python SDM_PYTHON=python bash evaluation/run_all.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCRIPTS="$ROOT/evaluation"
DATA="$ROOT/evaluation/data"
OUT="${OUT:?Set OUT to the benchmark output directory}"
PFN_FILE="${PFN_FILE:?Set PFN_FILE to nanoTabPFN/model.py}"
ICL_FILE="${ICL_FILE:?Set ICL_FILE to nanoTabICL/model.py}"
PYTHON="${PYTHON:-python}"
SDM_PYTHON="${SDM_PYTHON:-$PYTHON}"
DEVICE="${DEVICE:-cuda}"
STEPS="${STEPS:-500 1000 2000 3500 5000}"

# 1. Prepare deterministic training bank, frozen TabArena-Lite v0.1 folds, and classical baselines
"$PYTHON" "$SCRIPTS/benchmark.py" prepare \
    --out "$OUT" --steps 5000 --batch-size 32 --data-seed 1729 --eval-seed 0 --max-support 512 --workers 8

# 2. Train and evaluate all four size-matched models across seeds 0..2
for MODEL in nanotabpfn nanokumo-small nanotabicl nanokumo-medium; do
    "$PYTHON" "$SCRIPTS/benchmark.py" train-eval \
        --out "$OUT" --model "$MODEL" --seeds 0 1 2 \
        --pfn-file "$PFN_FILE" --icl-file "$ICL_FILE" \
        --device "$DEVICE" --lr 3e-4 --microbatch-size 4 \
        --checkpoints $STEPS --query-batch-size 512
done

# 3. H100 latency/memory scaling sweep and active-weight numerical invariants
"$PYTHON" "$SCRIPTS/benchmark.py" scaling \
    --out "$OUT" --pfn-file "$PFN_FILE" --icl-file "$ICL_FILE" --device "$DEVICE"
"$PYTHON" "$SCRIPTS/benchmark.py" invariants --out "$OUT" --device "$DEVICE"

# 4. Pretrained NVIDIA Kumo Tabular M baseline (exact TabBench-Bio configuration)
"$SDM_PYTHON" "$SCRIPTS/eval_kumo_medium.py" \
    --out "$OUT" --device "$DEVICE" --num-estimators 8 --query-batch-size 2048

# 5. Zero-shot TabBench-Bio (cap_2000_n100, v1.5.0) across all checkpoints and seeds
"$PYTHON" "$SCRIPTS/eval_tbb.py" suite \
    --run-dir "$OUT" --pfn-file "$PFN_FILE" --icl-file "$ICL_FILE" \
    --steps $STEPS --seeds 0 1 2 --device "$DEVICE" --query-batch-size 64 --threads 8
"$PYTHON" "$SCRIPTS/eval_tbb.py" export \
    --run-dir "$OUT" --data "$DATA" --steps $STEPS --seeds 0 1 2

# 6. Export TabArena-Lite results, print summary statistics, and render all figures
"$PYTHON" "$SCRIPTS/benchmark.py" export --out "$OUT" --data "$DATA"
"$PYTHON" "$SCRIPTS/analyze.py" --data "$DATA"
"$PYTHON" "$SCRIPTS/plot.py" --data "$DATA" --out "$ROOT/evaluation/figures"
