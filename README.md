# nanoKumo

A small PyTorch implementation of NVIDIA Kumo Tabular for in-context classification. Given a numerical table with labeled support rows, the model predicts the labels of its query rows in one pass.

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

Pass `NanoKumoClassifier` either a local checkpoint path or a release preset name (`"s"` or `"m"`, defaulting to `"m"`). Named presets are downloaded once from the pinned `v0.1.0` GitHub release to `~/.nanokumo/models/v0.1.0/` and verified against their SHA-256 digests on download and every load. Pass mixed-type tables as typed pandas DataFrames. Missing values and nullable pandas extension dtypes pass through as `NaN` to the model's internal imputation and missingness projection. During preprocessing, `ColumnTransformer` places string-normalized, ordinal-encoded categorical columns ahead of numeric columns, which fixes the column order seen by circular grouping and rotary embeddings, and standardizes columns in `float64` (`sqrt(var) + 1e-6` on positive variance, `1.0` fallback on constant columns) before clipping outputs to `[-100, 100]`.

```python
from nanokumo import NanoKumoClassifier

model = NanoKumoClassifier(model="m", device="cpu")
model.fit(X_train, y_train)
probabilities = model.predict_proba(X_test)
predictions = model.predict(X_test)
```

Fitting stores the labeled support rows and learns their preprocessing. The checkpoint weights are fixed. The number of classes in the training labels must fit the checkpoint.

## Train

Install the training prior dependency and run [`train/train.py`](train/train.py):

```sh
python -m pip install ".[train]"
python train/train.py --steps 100 --output nanokumo.pt
```

Training draws synthetic classification episodes from [`open-tabular-priors`](https://github.com/not-a-feature/open-tabular-priors). The recipes cover standard, dense wide, sparse wide (`wide_zero_fraction=0.85`), and categorical-heavy mixed tables in a `50:18:12:20` ratio. Each recipe uses the same mixture of graph, functional, and tree SCMs (`4:8:3`) with `class_logit_scale=1.2` and uniform missingness rates up to `--missing-rate`. The standard and wide recipes sample continuous, mixed, and all-categorical tables, with up to 10 values per categorical feature. All benchmark models train on the same bank of tables with 128–640 total rows and 2–14 target classes.

Each batch is standardized using `float64` support statistics, with a scale of `1.0` for constant or all-missing support columns, and clipped to `[-100, 100]`. AdamW uses weight decay of `0.1` on the decay group and `0.0` on Fourier frequencies, normalization gains, and biases.

Select `--size small` (`width=32`, 2 table layers, 2 ICL layers) or `--size medium` (`width=64`, 4 table layers, 5 ICL layers) for standalone nanoKumo training.

```sh
python train/train.py --size medium --classes 14 --features 16 --support 96 --query 54 \
  --device cuda --batch-size 16 --steps 2500 --save-at 1000 --output medium.pt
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

The model takes floating-point features `x[B, S+Q, C]` matching the model's dtype (or active autocast dtype such as `bfloat16`) with the support rows first and integer labels `y_support[B, S]` from `0` to `K-1`. Each batch shares its table shape and support size. The output has shape `[B, Q, K]`. A class absent from a table's support rows receives zero probability.

## Architecture

1. **Embed cells.** For column $j$, gather columns $j$, $j+1$, and $j+3$ modulo the table width. Map each value to learned sine and cosine features, project them, and sum over the group. Impute NaNs from the support-column mean, using zero for empty support columns, and project the group's missingness flags. Add the support label embedding to every cell token in its row.
2. **Alternate column and row attention.** Let $H_j$ be the current tokens of column $j$ and $H_{S,j}$ its support tokens. With the first argument supplying queries and the second supplying keys and values, the column updates are $U_j=\mathrm{Block}(I,H_{S,j})$ and $\widetilde H_j=\mathrm{Block}(H_j,U_j)$. The learned inducing tokens $I$ are shared across columns within a layer. Then each row mixes its updated cells with four learned readout tokens using rotary positions. The readouts carry state across layers and bypass the column blocks. Concatenating the final readouts gives one vector per row.
3. **Predict query labels.** Add a separate label embedding to each support row vector. Every non-final in-context layer updates all rows from support-only keys and values, $Z^{\ell+1}=\mathrm{Block}(Z^\ell,Z^\ell_S)$; the final layer updates only query rows. A two-layer MLP maps the final query vectors to logits. Cross-entropy uses only the query targets. The support state and each query prediction are independent of the other query rows.

nanoKumo uses separate pre-RMSNorm for queries and sources and normalizes projected queries and keys within each head. Column-read, row-mixing, and in-context blocks use learned per-head log-length scaling; row-mixing blocks also apply a bounded gate to normalized queries before length scaling. Zero-initialized attention and feed-forward outputs make each block start as an identity on its query stream.

The implementation uses full multi-head attention and a single inference pass for numerical classification. [Kumo Tabular report](https://arxiv.org/html/2611.23001v1#S2) · [Reference model](https://github.com/NVIDIA/structured-data-models/tree/main/sdm/models/kumo/tabular) · [Open Tabular Priors](https://github.com/not-a-feature/open-tabular-priors)

## Evaluation

Evaluate any checkpoint or release preset (`s`, `m`) on TabArena-Lite v0.1 (`repeat=0`, `fold=0` of OpenML suite 457) with [`evaluation/evaluate.py`](evaluation/evaluate.py):

```sh
python -m pip install ".[eval]"
python evaluation/evaluate.py --checkpoint m --output tabarena-lite.jsonl
```

The runner reports ROC AUC for binary tasks and log loss for multiclass tasks, writing to a fresh output file (exclusive creation). It skips regression tasks and tasks whose class count exceeds the checkpoint's capacity or `--max-support` cap (default `512`, preserving at least one row per class). Pass `--task-id` to run specific tasks, and `--device` or `--query-batch-size` to control inference.

### TabArena-Lite v0.1 summary

Shared-trainer evaluation at step `5,000` (`30` binary + `8` multiclass `K<=8` tasks, `max_support=512`, `160,000` episodes, H100 `bf16`, mean ± SD across seeds `0..2`):

| Model | Params | Binary ROC AUC (30) | Multiclass NLL (8) | H100 sec/1k steps | Train / Eval VRAM (MiB) |
|---|---:|---:|---:|---:|---:|
| `nanoTabPFN` | 357,610 | 0.707 ± 0.061 | 0.688 ± 0.048 | 110.2 ± 5.1 | 2,090 / 1,879 |
| `nanoKumo-S` | 357,162 | 0.755 ± 0.006 | 0.555 ± 0.031 | 132.6 ± 5.3 | 936 / 1,936 |
| `nanoTabICL` | 2,015,722 | 0.771 ± 0.002 | 0.456 ± 0.022 | 180.2 ± 4.4 | 2,324 / 61,880 |
| `nanoKumo-M` | 2,032,502 | 0.760 ± 0.010 | 0.489 ± 0.004 | 190.0 ± 5.9 | 2,469 / 2,678 |
| `Dummy` | — | 0.500 | 0.837 | — | — |
| `Random Forest` | — | 0.782 | 0.419 | — | — |
| `Logistic Regression` | — | 0.765 | 0.549 | — | — |
| `Kumo Tabular M` | 61,485,274 | 0.821 | 0.263 | — | — |
