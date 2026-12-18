<p align="center">
  <img src="https://raw.githubusercontent.com/not-a-feature/nanoKumoTabular/main/assets/nanokumotabular.svg" alt="nanoKumoTabular cube logo" width="125">
</p>

<h1 align="center">nanoKumoTabular</h1>

A small PyTorch implementation of NVIDIA Kumo Tabular for in-context classification. Given a table with labeled support rows, the model predicts the labels of its query rows in one pass.

## Installation

nanoKumoTabular requires Python 3.11 or later and PyTorch `>=2.4,<3` (training requires PyTorch `>=2.9,<3`). Install from PyPI:

```bash
pip install nanokumotabular
```

To install directly from GitHub, run the following command:

```sh
python -m pip install "nanokumotabular @ git+https://github.com/not-a-feature/nanoKumoTabular.git"
```

## Classify a table

Use `NanoKumoTabularClassifier` with a release preset (`"s"`, `"m"`, or `"l"`) or a local checkpoint. Fit on labeled support rows, then predict classes or probabilities for query rows.

```python
from nanokumotabular import NanoKumoTabularClassifier

model = NanoKumoTabularClassifier(model="m", device="cpu")
model.fit(X_train, y_train)
probabilities = model.predict_proba(X_test)
predictions = model.predict(X_test)
```

## Train

Install the training dependencies, prepare an HDF5 training bank with [`evaluation/prepare_published_priors.py`](https://github.com/not-a-feature/nanoKumoTabular/blob/main/evaluation/prepare_published_priors.py), and run [`train/train.py`](https://github.com/not-a-feature/nanoKumoTabular/blob/main/train/train.py):

```sh
python -m pip install ".[train]"
python evaluation/prepare_published_priors.py --source kumo-stage1 --out banks/kumo-stage1 --upstream /path/to/upstream
python train/train.py --bank banks/kumo-stage1/training.h5 --steps 100 --warmup 20 --output nanokumotabular.pt
```

[`evaluation/prepare_published_priors.py`](https://github.com/not-a-feature/nanoKumoTabular/blob/main/evaluation/prepare_published_priors.py) builds deterministic HDF5 banks (`1,024` rows, `2–100` mixed numeric/categorical features, `0.3–0.9` support fraction, `2–10` classes) from:

- `kumo-stage1` (used for all three nanoKumoTabular sizes): `train/kumo/tabular/prior.py` and `train/kumo/tabular/loader.py` from [`NVIDIA/structured-data-models`](https://github.com/NVIDIA/structured-data-models) (placed under `<upstream>/kumo/prior.py` and `<upstream>/kumo/loader.py`; requires `sdm` installed in the bank-generation Python environment).
- `nanotabicl` (used for both nanoTabPFN and nanoTabICL): `prior.py` from [`soda-inria/nanotabicl`](https://github.com/soda-inria/nanotabicl) (placed at `<upstream>/nanotabicl-prior.py`).

Each batch is standardized using `float64` support statistics, with a scale of `1.0` for constant or all-missing support columns, and clipped to `[-100, 100]`. Training optimizes models with Muon at peak learning rate `3e-4`, weight decay `0.1`, linear warmup, and cosine decay.

Select `--size small` (`width=32`, 2 table layers, 2 ICL layers, 32 inducing points, 16 frequencies), `--size medium` (`width=64`, 2 table layers, 3 ICL layers, 64 inducing points, 16 frequencies), or `--size large` (`width=96`, 4 table layers, 4 ICL layers, 128 inducing points, 16 frequencies, `icl_width=384`) for standalone nanoKumoTabular training.

```sh
python train/train.py --bank banks/kumo-stage1/training.h5 --size medium \
  --device cuda --microbatch-size 4 --steps 5000 --save-at 1000 --output medium.pt
```

Each checkpoint atomically saves model weights, `model_kwargs`, training config, and step count.

## PyTorch interface

Pass a preset name (`"s"`, `"m"`, or `"l"`; default `"m"`) or a local checkpoint path to `NanoKumoTabular.from_checkpoint`.

```python
import torch
from nanokumotabular import NanoKumoTabular

model = NanoKumoTabular.from_checkpoint("m")

x = torch.randn(1, 48, 8)  # 32 support + 16 query rows, 8 features
y_support = torch.randint(0, model.num_classes, (1, 32))
with torch.inference_mode():
    probabilities = model(x, y_support).softmax(dim=-1)
```

The model takes floating-point features `x[B, S+Q, C]` matching the model's dtype (or active autocast dtype such as `bfloat16`) with the support rows first, integer labels `y_support[B, S]` from `0` to `K-1`, and an optional boolean `categorical` mask of shape `[C]` or `[B, C]`. Each batch shares its table shape and support size. The output has shape `[B, Q, K]`. A class absent from a table's support rows receives zero probability.

## Architecture

nanoKumoTabular embeds groups of cells with learned sine and cosine features and adds support label embeddings. It alternates column attention through learned inducing tokens with row attention using learned readout tokens. The in-context layers use only labeled support rows as attention keys and values, allowing the model to predict all query labels in one forward pass.

[Kumo Tabular report](https://arxiv.org/html/2611.23001v1#S2) · [Reference model](https://github.com/NVIDIA/structured-data-models/tree/main/sdm/models/kumo/tabular)

## Evaluation

Run a checkpoint or release preset on TabArena-Lite v0.1 with [`evaluation/evaluate.py`](https://github.com/not-a-feature/nanoKumoTabular/blob/main/evaluation/evaluate.py). The runner reports ROC AUC for binary tasks and log loss for multiclass tasks.

```sh
python -m pip install ".[eval]"
python evaluation/evaluate.py --checkpoint m --output tabarena-lite.jsonl
```

For the full benchmark, including TabBench-Bio and scaling experiments, use [`evaluation/run_all.sh`](https://github.com/not-a-feature/nanoKumoTabular/blob/main/evaluation/run_all.sh). Install `.[train,eval]`, `tabbench-bio`, and `matplotlib` in `PYTHON`, and `sdm` and `.[train]` in `SDM_PYTHON`.
