from dataclasses import replace
from functools import partial
import math
import os
from pathlib import Path
from typing import Annotated, Literal
from unittest.mock import patch

import numpy as np
from open_tabular_priors import (
    FunctionalSCMPrior,
    Mixture,
    SCMPrior,
    TrainingConfig,
    TrainingMixture,
    sample_episode,
)
import torch
from torch import Tensor
from torch.nn import functional as F
from torch.utils.data import DataLoader
import tyro

from nanokumo import NanoKumo

SIZES = {
    "small": {
        "width": 32,
        "num_heads": 4,
        "table_layers": 2,
        "icl_layers": 2,
        "inducing_points": 16,
        "frequencies": 32,
        "num_readouts": 4,
        "icl_width": 128,
        "icl_heads": 8,
    },
    "medium": {
        "width": 64,
        "num_heads": 4,
        "table_layers": 4,
        "icl_layers": 5,
        "inducing_points": 16,
        "frequencies": 32,
        "num_readouts": 4,
        "icl_width": 192,
        "icl_heads": 8,
    },
}
RECIPE_NAMES = ("standard", "dense_wide", "sparse_wide", "categorical")
RECIPE_WEIGHTS = (50, 18, 12, 20)
ADAMW_WEIGHT_DECAY = 0.1
MAX_CLASSES = 14


def weighted_prior_mixture(
    max_classes: int = MAX_CLASSES,
    max_features: int = 128,
    missing_rate: float = 0.10,
) -> TrainingMixture:
    """Build the four-recipe weighted open-tabular-priors classification mixture."""
    assert max_classes >= 2 and max_features >= 64 and 0.0 <= missing_rate <= 1.0
    scm = Mixture(
        (
            TrainingConfig().scm,
            FunctionalSCMPrior(
                active_features=(2, 4),
                tree_count=(2, 8),
                distractor_weights=(1, 1, 1),
            ),
            SCMPrior("tree"),
        ),
        (4, 8, 3),
    )
    standard = TrainingConfig(
        n_rows=(128, 640),
        n_features=(5, 64),
        n_classes=(2, max_classes),
        families=("scm",),
        feature_types=("continuous", "categorical", "mixed"),
        width_modes=("direct",),
        context_fraction=(0.5, 0.85),
        max_categories=10,
        class_logit_scale=1.2,
        missing_rate=(0.0, missing_rate),
        scm=scm,
    )
    dense = replace(
        standard,
        n_features=(64, max_features),
        width_modes=("wide",),
        wide_base_features=16,
        wide_noise=0.5,
        wide_numerical_mode="dense",
    )
    sparse = replace(dense, wide_numerical_mode="binary", wide_zero_fraction=0.85)
    categorical = replace(
        standard,
        n_features=(8, 64),
        feature_types=("mixed",),
        categorical_fraction=(0.45, 0.80),
    )
    return TrainingMixture((standard, dense, sparse, categorical), RECIPE_WEIGHTS)


def standardize_episode(
    x: Tensor, support: int, categorical: Tensor | None = None
) -> Tensor:
    """Standardize each feature using float64 support statistics and clip to [-100, 100].

    When `categorical` is provided, each categorical column is ordinal-encoded against its
    support-observed vocabulary with missing and unseen query entries mapped to -1.0 before
    standardization, matching inference preprocessing.
    """
    assert x.ndim == 3 and 0 < support <= x.shape[1], (
        f"Expected [B, R, C] tensor with 0 < support <= R, got shape {tuple(x.shape)} and support={support}"
    )
    x64 = x.to(dtype=torch.float64, copy=categorical is not None)
    if categorical is not None:
        assert (
            categorical.shape == (x.shape[0], x.shape[2])
            and categorical.dtype == torch.bool
        ), "Expected boolean categorical mask of shape [B, C]"
        for batch_idx, col_idx in categorical.nonzero(as_tuple=False).tolist():
            col = x64[batch_idx, :, col_idx]
            support_col = col[:support]
            vocab = torch.unique(support_col[~support_col.isnan()])
            if vocab.numel() == 0:
                x64[batch_idx, :, col_idx] = -1.0
            else:
                finite = ~col.isnan()
                idx = torch.searchsorted(vocab, col.masked_fill(~finite, 0.0))
                in_vocab = (
                    finite
                    & (idx < vocab.numel())
                    & (vocab[idx.clamp_max(vocab.numel() - 1)] == col)
                )
                x64[batch_idx, :, col_idx] = torch.where(
                    in_vocab, idx.to(torch.float64), -1.0
                )
    context = x64[:, :support]
    mean = context.nanmean(dim=1, keepdim=True).nan_to_num(0.0)
    variance = (context - mean).square().nanmean(dim=1, keepdim=True).nan_to_num(0.0)
    scale = torch.where(variance > 0, variance.sqrt() + 1e-6, 1.0)
    return ((x64 - mean) / scale).clamp(-100.0, 100.0).to(x.dtype)

def sample_batch(
    batch_size: int,
    support: int,
    query: int,
    features: int,
    classes: int,
    missing_rate: float,
    seed: int,
    step: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Sample one standardized batch and categorical mask from the weighted mixture."""
    assert batch_size > 0 and query > 0 and features > 0 and support >= classes >= 2
    assert 0.0 <= missing_rate <= 1.0 and seed >= 0 and step >= 0
    rows = support + query
    fraction = math.nextafter(support / rows, 1.0)
    assert 0.0 < fraction < 1.0
    mixture = weighted_prior_mixture(
        max_classes=classes, max_features=max(64, features), missing_rate=missing_rate
    )
    shape = dict(n_rows=rows, n_features=features, n_classes=classes, context_fraction=fraction)
    if features >= 2:
        standard, dense, sparse, categorical = mixture.recipes
        wide = {
            "wide_base_features": min(16, features // 2),
            "feature_types": tuple(
                kind for kind in dense.feature_types if kind != "mixed" or features >= 4
            ),
        }
        recipes = (
            replace(standard, **shape),
            replace(dense, **shape, **wide),
            replace(sparse, **shape, **wide),
            replace(categorical, **shape),
        )
        prior: TrainingConfig | TrainingMixture = TrainingMixture(recipes, mixture.weights)
    else:
        prior = replace(mixture.recipes[0], **shape, feature_types=("continuous",))
    return sample_episodes(
        prior, batch_size, support, query, features, classes, seed, step
    )


def sample_episodes(
    prior: TrainingConfig | TrainingMixture,
    batch_size: int,
    support: int,
    query: int,
    features: int,
    classes: int,
    seed: int,
    step: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Sample and standardize the episodes of one step, retaining their categorical masks."""
    episodes = [
        sample_episode(prior, seed=seed, index=step * batch_size + index)
        for index in range(batch_size)
    ]
    for episode in episodes:
        assert len(episode.y_context) == support and len(episode.y_query) == query
        assert np.array_equal(np.unique(episode.y_context), np.arange(classes))
        assert ((0 <= episode.y_query) & (episode.y_query < classes)).all()
        assert episode.categorical.shape == (features,) and episode.categorical.dtype == np.bool_

    x_raw = np.stack([np.concatenate((e.X_context, e.X_query)) for e in episodes])
    y_support = np.stack([e.y_context for e in episodes]).astype(np.int64, copy=False)
    y_query = np.stack([e.y_query for e in episodes]).astype(np.int64, copy=False)
    categorical = torch.from_numpy(np.stack([e.categorical for e in episodes]))
    x_std = standardize_episode(torch.from_numpy(x_raw.astype(np.float32, copy=False)), support, categorical)
    assert not x_std.isinf().any()
    return x_std, torch.from_numpy(y_support), torch.from_numpy(y_query), categorical


def train(
    steps: int = 100,
    batch_size: int = 4,
    support: int = 32,
    query: int = 16,
    features: int = 8,
    classes: int = 3,
    missing_rate: float = 0.1,
    size: Literal["small", "medium"] = "small",
    save_at: tuple[int, ...] = (),
    lr: float = 3e-4,
    seed: int = 0,
    device: str = "cpu",
    output: Path = Path("nanokumo.pt"),
    workers: int = 4,
    width: int | None = None,
    num_heads: Annotated[int | None, tyro.conf.arg(aliases=("--heads",))] = None,
    table_layers: int | None = None,
    icl_layers: int | None = None,
    inducing_points: int | None = None,
    frequencies: int | None = None,
    num_readouts: int | None = None,
    icl_width: int | None = None,
    icl_heads: int | None = None,
) -> None:
    """Train nanoKumo on open-tabular-priors episodes.

    Args:
        save_at: Additional steps to save.
        workers: Processes that sample batches ahead of training; 0 samples in the main process.
    """
    config = {**locals(), "output": str(output), "weight_decay": ADAMW_WEIGHT_DECAY}
    assert steps > 0 and 0 < lr < float("inf") and workers >= 0
    assert batch_size > 0 and query > 0 and features > 0
    assert support >= classes >= 2 and 0.0 <= missing_rate <= 1.0
    assert seed >= 0
    assert all(0 < step < steps for step in save_at), (
        "Extra checkpoints must precede the final step"
    )
    torch.manual_seed(seed)
    if torch.device(device).type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))

    model_kwargs = {"num_classes": classes, **SIZES[size]}
    model_kwargs.update((name, config[name]) for name in SIZES[size] if config[name] is not None)
    model = NanoKumo(**model_kwargs).to(device)
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        (no_decay if parameter.ndim < 2 or name.endswith("frequencies") else decay).append(
            parameter
        )
    assert decay and no_decay
    optimizer = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": ADAMW_WEIGHT_DECAY},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=lr,
    )
    print(
        f"{size}: {sum(p.numel() for p in model.parameters()):,} parameters",
        flush=True,
    )
    sample = partial(
        sample_batch, batch_size, support, query, features, classes, missing_rate, seed
    )
    # Spawned workers copy the environment as they start. oneDNN sizes its OpenMP pool when torch
    # is imported, deaf to torch.set_num_threads: the pools of many workers oversubscribe the cores.
    with patch.dict(os.environ, OMP_NUM_THREADS="1"):
        batches = iter(
            DataLoader(
                range(steps),
                batch_size=None,
                collate_fn=sample,
                num_workers=workers,
                multiprocessing_context="spawn" if workers else None,
                pin_memory=torch.device(device).type == "cuda",
            )
        )
    for step, (x, y_support, y_query, categorical) in enumerate(batches, start=1):
        logits = model(x.to(device), y_support.to(device), categorical.to(device))
        loss = F.cross_entropy(logits.flatten(0, 1), y_query.flatten().to(device))
        assert torch.isfinite(loss), "Non-finite query loss"
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % 10 == 0 or step == steps:
            print(f"step {step}/{steps}  query loss {loss.item():.4f}", flush=True)

        if step in save_at or step == steps:
            path = output if step == steps else output.with_stem(f"{output.stem}-step{step}")
            temporary = path.with_suffix(path.suffix + ".tmp")
            checkpoint = {
                "model_kwargs": model_kwargs,
                "model": model.state_dict(),
                "training": config,
                "step": step,
            }
            if step < steps:  # an intermediate checkpoint can resume the run
                checkpoint["optimizer"] = optimizer.state_dict()
            torch.save(checkpoint, temporary)
            temporary.replace(path)
            print(f"Saved {path}", flush=True)


if __name__ == "__main__":
    tyro.cli(train)
