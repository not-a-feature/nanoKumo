#!/usr/bin/env bash
# End-to-end benchmark pipeline for nanoKumoTabular (TabArena-Lite v0.1 + TabBench-Bio cap_2000_n100).
# Usage:
#   OUT=/path/to/run UPSTREAM=/path/to/upstream \
#     PFN_FILE=/path/to/nanoTabPFN/model.py ICL_FILE=/path/to/nanoTabICL/model.py \
#     PYTHON=python SDM_PYTHON=python bash evaluation/run_all.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCRIPTS="$ROOT/evaluation"
DATA="$ROOT/evaluation/data"
OUT="${OUT:?Set OUT to the benchmark output directory}"
UPSTREAM="${UPSTREAM:?Set UPSTREAM to directory with nanotabicl-prior.py, kumo/prior.py, and kumo/loader.py}"
PFN_FILE="${PFN_FILE:?Set PFN_FILE to nanoTabPFN/model.py}"
ICL_FILE="${ICL_FILE:?Set ICL_FILE to nanoTabICL/model.py}"
PYTHON="${PYTHON:-python}"
SDM_PYTHON="${SDM_PYTHON:-$PYTHON}"
DEVICE="${DEVICE:-cuda}"
STEPS="${STEPS:-500 1000 2000 3500 5000}"

# 1. Prepare frozen TabArena-Lite v0.1 folds, classical baselines, and training banks
"$PYTHON" "$SCRIPTS/benchmark.py" prepare \
    --out "$OUT" --eval-seed 0 --max-support 512
"$PYTHON" "$SCRIPTS/prepare_published_priors.py" \
    --source nanotabicl --out "$OUT/banks/nanotabicl" --upstream "$UPSTREAM" \
    --seed 1729 --steps 5000 --batch-size 32 --workers 8
"$SDM_PYTHON" "$SCRIPTS/prepare_published_priors.py" \
    --source kumo-stage1 --out "$OUT/banks/kumo-stage1" --upstream "$UPSTREAM" \
    --seed 1729 --steps 5000 --batch-size 32 --workers 8

# 2. Train and evaluate all four models across seeds 0..2 with Muon
for MODEL in nanotabpfn nanotabicl; do
    "$PYTHON" "$SCRIPTS/benchmark.py" train-eval \
        --out "$OUT" --bank-dir "$OUT/banks/nanotabicl" --model "$MODEL" --seeds 0 1 2 \
        --pfn-file "$PFN_FILE" --icl-file "$ICL_FILE" \
        --device "$DEVICE" --lr 3e-4 --microbatch-size 4 \
        --checkpoints $STEPS --query-batch-size 512
done
for MODEL in nanokumo-small nanokumo-medium nanokumo-large; do
    "$PYTHON" "$SCRIPTS/benchmark.py" train-eval \
        --out "$OUT" --bank-dir "$OUT/banks/kumo-stage1" --model "$MODEL" --seeds 0 1 2 \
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
    --steps $STEPS --seeds 0 1 2 --device "$DEVICE" --query-batch-size 64 --threads 8 --baseline 1.5.0
"$PYTHON" "$SCRIPTS/eval_tbb.py" export \
    --run-dir "$OUT" --data "$DATA" --steps $STEPS --seeds 0 1 2

# 6. Held-out cross-prior validation loss across both prior families (seed 2026, 64 batches = 2,048 episodes)
"$PYTHON" "$SCRIPTS/prepare_published_priors.py" \
    --source nanotabicl --out "$OUT/banks/nanotabicl-val" --upstream "$UPSTREAM" \
    --seed 2026 --steps 64 --batch-size 32 --workers 8
"$SDM_PYTHON" "$SCRIPTS/prepare_published_priors.py" \
    --source kumo-stage1 --out "$OUT/banks/kumo-stage1-val" --upstream "$UPSTREAM" \
    --seed 2026 --steps 64 --batch-size 32 --workers 8
"$PYTHON" "$SCRIPTS/eval_cross_prior.py" \
    --run-dir "$OUT" \
    --kumo-bank "$OUT/banks/kumo-stage1-val/training.h5" \
    --icl-bank "$OUT/banks/nanotabicl-val/training.h5" \
    --pfn-file "$PFN_FILE" --icl-file "$ICL_FILE" \
    --steps $STEPS --seeds 0 1 2 --microbatch-size 8 --device "$DEVICE" \
    --out "$DATA/cross_prior_loss.json"

# 7. Export TabArena-Lite results, print summary statistics, and render all figures
"$PYTHON" "$SCRIPTS/benchmark.py" export --out "$OUT" --data "$DATA"
"$PYTHON" "$SCRIPTS/analyze.py" --data "$DATA"
"$PYTHON" "$SCRIPTS/plot.py" --data "$DATA" --out "$ROOT/evaluation/figures"
