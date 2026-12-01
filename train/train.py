from dataclasses import replace
from functools import partial
import math
import os
from pathlib import Path
from typing import Literal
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
    "small": {"width": 32, "table_layers": 2, "icl_layers": 2},
    "medium": {"width": 64, "table_layers": 3, "icl_layers": 3},
}
RECIPE_NAMES = ("standard", "dense_wide", "sparse_wide", "categorical")
RECIPE_WEIGHTS = (50, 18, 12, 20)


def weighted_prior_mixture(
    max_classes: int = 10,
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
        ),
        (1, 2),
    )
    standard = TrainingConfig(
        n_rows=(128, 224),
        n_features=(5, 64),
        n_classes=(2, max_classes),
        families=("scm",),
        feature_types=("continuous",),
        width_modes=("direct",),
        class_logit_scale=1.2,
        missing_rate=(0.0, missing_rate),
        scm=scm,
    )
    dense = replace(
        standard,
        n_rows=(140, 260),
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
        scm=SCMPrior("tree"),
    )
    return TrainingMixture((standard, dense, sparse, categorical), RECIPE_WEIGHTS)


def standardize_episode(x: Tensor, support: int) -> Tensor:
    """Standardize each feature using float64 support statistics and clip to [-100, 100]."""
    x64 = x.to(torch.float64)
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
) -> tuple[Tensor, Tensor, Tensor]:
    """Sample one standardized batch from the weighted open-tabular-priors mixture."""
    rows = support + query
    fraction = math.nextafter(support / rows, 1.0)
    assert 0.0 < fraction < 1.0
    mixture = weighted_prior_mixture(
        max_classes=classes, max_features=max(64, features), missing_rate=missing_rate
    )
    shape = dict(n_rows=rows, n_features=features, n_classes=classes, context_fraction=fraction)
    if features >= 2:  # the wide and the mixed recipes refuse a single feature
        standard, dense, sparse, categorical = (replace(r, **shape) for r in mixture.recipes)
        dense, sparse = (
            replace(r, wide_base_features=min(16, features // 2)) for r in (dense, sparse)
        )
        recipes = (standard, dense, sparse, categorical)
        prior: TrainingConfig | TrainingMixture = TrainingMixture(recipes, RECIPE_WEIGHTS)
    else:
        prior = replace(mixture.recipes[0], **shape)
    return sample_episodes(prior, batch_size, support, seed, step)


def sample_episodes(
    prior: TrainingConfig | TrainingMixture, batch_size: int, support: int, seed: int, step: int
) -> tuple[Tensor, Tensor, Tensor]:
    """Sample the episodes of one step, standardized by their support rows."""
    episodes = [
        sample_episode(prior, seed=seed, index=step * batch_size + index)
        for index in range(batch_size)
    ]
    # A query label absent from support makes the loss infinite, which `train` refuses.
    assert all(len(e.y_context) == support for e in episodes)
    x_raw = np.stack([np.concatenate((e.X_context, e.X_query)) for e in episodes])
    x_std = standardize_episode(torch.from_numpy(x_raw.astype(np.float32)), support)
    assert not x_std.isinf().any()
    y_support = torch.from_numpy(np.stack([e.y_context for e in episodes]))
    y_query = torch.from_numpy(np.stack([e.y_query for e in episodes]))
    return x_std, y_support, y_query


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
) -> None:
    """Train nanoKumo on open-tabular-priors episodes.

    Args:
        save_at: Additional steps to save.
        workers: Processes that sample batches ahead of training; 0 samples in the main process.
    """
    config = {**locals(), "output": str(output)}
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
    model = NanoKumo(**model_kwargs).to(device)
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        (no_decay if parameter.ndim < 2 or name == "frequencies" else decay).append(
            parameter
        )
    assert decay and no_decay
    optimizer = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": 0.01},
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
    for step, (x, y_support, y_query) in enumerate(batches, start=1):
        logits = model(x.to(device), y_support.to(device))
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
