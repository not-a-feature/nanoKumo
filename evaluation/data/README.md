# v4 evaluation results

nanoTabPFN used its published binary dump. nanoTabICL used the pinned published sampler to generate binary episodes. Both nanoKumo sizes used NVIDIA's published stage-1 classification prior. Muon updated the hidden matrix weights with AdamW RMS matching. AdamW updated the remaining parameters. Both used a peak learning rate of `3e-4` and weight decay of `0.1` on their decay groups.

Each model trained for 5,000 steps with 32 episodes per step and seeds 0 through 2.
Checkpoints at steps 500, 1000, 2000, 3500, and 5000 were evaluated on the frozen
38-task TabArena-Lite suite and the 32 classification datasets in the TabBench-Bio
v1.5.0 `cap_2000_n100` cell. TabBench-Bio reports macro-F1 and related metrics
from hard predictions.

- `runs.json` records the run settings, training bank digests, and model parameter counts.
- `tasks.json`, `scores.jsonl`, `losses.jsonl`, and `baselines.jsonl` contain the TabArena-Lite manifest and results.
- `tabbench_bio.json` and `tabbench_bio_folds.csv` contain the TabBench-Bio summaries and fold scores.
- `scaling.json` and `invariants.json` contain the H100 scaling and numerical checks shared across v4 runs.
- `environment.txt` lists the package versions in the Ferranti benchmark environment.

Use `prepare_published_priors.py` to build the three training banks, then pass the corresponding `--bank-dir` to `benchmark.py train-eval`. Pass `--optimizer muon` to `benchmark.py train-eval`.

## Regenerate the paper plots

```sh
uv run --with matplotlib python evaluation/plot.py --data evaluation/data --out evaluation/figures
```

The five original PDFs from this run are in [evaluation/figures](../figures).
