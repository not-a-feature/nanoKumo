# nanoKumo

A small PyTorch implementation of NVIDIA Kumo Tabular for in-context classification. Given a table with labeled support rows, the model predicts the labels of its query rows in one pass.

## Install

From the project root, run this with Python 3.13 or later. Installing the package pulls PyTorch, NumPy, pandas, and scikit-learn.

```sh
python -m pip install .
```

To install directly from GitHub:

```sh
python -m pip install "nanokumo @ git+ssh://git@github.com/not-a-feature/nanoKumo.git"
```

## Classify a table

Pass `NanoKumoClassifier` either a local checkpoint path or a release preset name (`"s"` or `"m"`, defaulting to `"m"`). Release presets are cached under `~/.nanokumo/models/` and verified against their SHA-256 digests on download and every load (note: updated `0.2.0` release presets are not yet uploaded, so pass a local checkpoint path until new presets are published). Pass mixed-type tables as typed pandas DataFrames. Numeric missing values and nullable numeric extension dtypes pass through as `NaN` to the model's internal imputation and missingness projection. Categorical columns are string-normalized, ordinal-encoded with missing and unseen entries mapped to `-1`, and passed alongside a boolean categorical column mask while preserving input column order. All columns are standardized in `float64` (`sqrt(var) + 1e-6` on positive variance, `1.0` fallback on constant columns) and clipped to `[-100, 100]`.

```python
from nanokumo import NanoKumoClassifier

model = NanoKumoClassifier(model="m", device="cpu")
model.fit(X_train, y_train)
probabilities = model.predict_proba(X_test)
predictions = model.predict(X_test)
```

Fitting stores the labeled support rows and learns their preprocessing. The checkpoint weights are fixed. The number of classes in the training labels must fit the checkpoint.

## Train

Install the training dependencies, prepare an HDF5 training bank with [`evaluation/prepare_published_priors.py`](evaluation/prepare_published_priors.py), and run [`train/train.py`](train/train.py):

```sh
python -m pip install ".[train]"
python evaluation/prepare_published_priors.py --source kumo-stage1 --out banks/kumo-stage1 --upstream /path/to/upstream
python train/train.py --bank banks/kumo-stage1/training.h5 --steps 100 --warmup 20 --output nanokumo.pt
```

[`evaluation/prepare_published_priors.py`](evaluation/prepare_published_priors.py) builds deterministic HDF5 banks (`1,024` rows, `2–100` mixed numeric/categorical features, `0.3–0.9` support fraction, `2–10` classes) from:

- `kumo-stage1` (used for both nanoKumo sizes): `train/kumo/tabular/prior.py` and `train/kumo/tabular/loader.py` from [`NVIDIA/structured-data-models`](https://github.com/NVIDIA/structured-data-models) (placed under `<upstream>/kumo/prior.py` and `<upstream>/kumo/loader.py`; requires `sdm` installed in the bank-generation Python environment).
- `nanotabicl` (used for both nanoTabPFN and nanoTabICL): `prior.py` from [`soda-inria/nanotabicl`](https://github.com/soda-inria/nanotabicl) (placed at `<upstream>/nanotabicl-prior.py`).

Each batch is standardized using `float64` support statistics, with a scale of `1.0` for constant or all-missing support columns, and clipped to `[-100, 100]`. Training optimizes models with Muon at peak learning rate `3e-4`, weight decay `0.1`, linear warmup, and cosine decay.

Select `--size small` (`width=32`, 2 table layers, 2 ICL layers, 16 inducing points), `--size medium` (`width=64`, 4 table layers, 5 ICL layers, 16 inducing points), or `--size large` (`width=96`, 2 table layers, 4 ICL layers, 128 inducing points, `icl_width=384`) for standalone nanoKumo training.

```sh
python train/train.py --bank banks/kumo-stage1/training.h5 --size medium \
  --device cuda --microbatch-size 4 --steps 5000 --save-at 1000 --output medium.pt
```

Each checkpoint atomically saves model weights, `model_kwargs`, training config, and step count.

## PyTorch interface

Pass a preset name (`"s"` or `"m"`; default `"m"`) or a local checkpoint path to `NanoKumo.from_checkpoint`.

```python
import torch
from nanokumo import NanoKumo

model = NanoKumo.from_checkpoint("m")

x = torch.randn(1, 48, 8)  # 32 support + 16 query rows, 8 features
y_support = torch.randint(0, model.num_classes, (1, 32))
with torch.inference_mode():
    probabilities = model(x, y_support).softmax(dim=-1)
```

The model takes floating-point features `x[B, S+Q, C]` matching the model's dtype (or active autocast dtype such as `bfloat16`) with the support rows first, integer labels `y_support[B, S]` from `0` to `K-1`, and an optional boolean `categorical` mask of shape `[C]` or `[B, C]`. Each batch shares its table shape and support size. The output has shape `[B, Q, K]`. A class absent from a table's support rows receives zero probability.

## Architecture

1. **Embed cells.** For column $j$, gather columns $j$, $j+1$, and $j+3$ modulo the table width. Map each numeric or categorical value through its respective learned sine and cosine features and linear projection, then sum over the group. Impute NaNs from the support-column mean, using zero for empty support columns, and project the group's missingness flags. Add the support label embedding to every cell token in its row.
2. **Alternate column and row attention.** Let $H_j$ be the current tokens of column $j$ and $H_{S,j}$ its support tokens. With the first argument supplying queries and the second supplying keys and values, the column updates are $U_j=\mathrm{Block}(I,H_{S,j})$ and $\widetilde H_j=\mathrm{Block}(H_j,U_j)$. The learned inducing tokens $I$ are shared across columns within a layer. Then each row mixes its updated cells with four learned readout tokens using rotary positions. The readouts carry state across layers and bypass the column blocks. Concatenating the final readouts gives one vector per row.
3. **Predict query labels.** Add a separate label embedding to each support row vector. Every non-final in-context layer updates all rows from support-only keys and values, $Z^{\ell+1}=\mathrm{Block}(Z^\ell,Z^\ell_S)$; the final layer updates only query rows. A two-layer MLP maps the final query vectors to logits. Cross-entropy uses only the query targets. The support state and each query prediction are independent of the other query rows.

nanoKumo uses separate pre-RMSNorm for queries and sources and normalizes projected queries and keys within each head. Column-read, row-mixing, and in-context blocks use learned per-head log-length scaling; row-mixing blocks also apply a bounded gate to normalized queries before length scaling. Zero-initialized attention and feed-forward outputs make each block start as an identity on its query stream.

The implementation uses full multi-head attention and a single inference pass for tabular classification. [Kumo Tabular report](https://arxiv.org/html/2611.23001v1#S2) · [Reference model](https://github.com/NVIDIA/structured-data-models/tree/main/sdm/models/kumo/tabular)

### Comparison with NVIDIA Kumo Tabular

| Aspect | `nanoKumo-S` | `nanoKumo-M` | `nanoKumo-L` | Kumo Tabular S | Kumo Tabular M |
|---|---:|---:|---:|---:|---:|
| Parameters (`K=14` / ref) | 362,622 | 2,039,382 | 5,540,014 | ~27.5M | 61,485,274 |
| Cell width (`width`) | 32 | 64 | 96 | 128 | 256 |
| Table layers (`table_layers`) | 2 | 4 | 2 | 4 | 6 |
| Encoder heads (`num_heads`) | 4 | 4 | 4 | 4 | 4 |
| Inducing points (`inducing_points`) | 16 | 16 | 128 | 128 | 256 |
| Fourier frequencies (`frequencies`) | 32 | 32 | 32 | 32 | 32 |
| Readout tokens (`num_readouts`) | 4 | 4 | 4 | 4 | 4 |
| Row-to-ICL projection | `Identity` (128) | `Linear(256→192)` | `Identity` (384) | `Identity` (512) | `Linear(1024→512)` |
| ICL layers (`icl_layers`) | 2 | 5 | 4 | 12 | 24 |
| ICL width / heads | 128 / 8 | 192 / 8 | 384 / 8 | 512 / 8 | 512 / 8 |
| Query-KV GQA heads | Full MHA | Full MHA | Full MHA | Full MHA | 2 KV heads |
| Inference / >10 classes | Single pass | Single pass | Single pass | Ensembling + ECOC | Ensembling + ECOC |

## Evaluation

Evaluate any checkpoint or release preset (`s`, `m`) on TabArena-Lite v0.1 (`repeat=0`, `fold=0` of OpenML suite 457) with [`evaluation/evaluate.py`](evaluation/evaluate.py):

```sh
python -m pip install ".[eval]"
python evaluation/evaluate.py --checkpoint m --output tabarena-lite.jsonl
```

The runner reports ROC AUC for binary tasks and log loss for multiclass tasks, writing to a fresh output file (exclusive creation). It skips regression tasks and tasks whose class count exceeds the checkpoint's capacity or `--max-support` cap (default `512`, preserving at least one row per class). Pass `--task-id` to run specific tasks, and `--device` or `--query-batch-size` to control inference.

Run the full benchmark pipeline (TabArena-Lite v0.1, TabBench-Bio `cap_2000_n100`, scaling, invariants, analysis, and figures) with [`evaluation/run_all.sh`](evaluation/run_all.sh) after installing `".[train,eval]"`, `tabbench-bio`, and `matplotlib` in `PYTHON` (plus `sdm` and `".[train]"` in `SDM_PYTHON` for Kumo bank generation and the Kumo Tabular M baseline).
