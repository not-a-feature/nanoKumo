import argparse
from dataclasses import replace
import math
from pathlib import Path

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

from nanokumo import NanoKumo

SIZES = {
    "small": {
        "width": 32,
        "heads": 4,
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
        "heads": 4,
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
    wide_cap: int = 128,
    missing_rate: float = 0.10,
) -> TrainingMixture:
    """Build the four-recipe weighted open-tabular-priors classification mixture."""
    assert max_classes >= 2 and wide_cap >= 64 and 0.0 <= missing_rate <= 1.0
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
        n_features=(64, wide_cap),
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
    x64 = x.to(torch.float64).clone()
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
    observed = ~context.isnan()
    count = observed.sum(dim=1, keepdim=True).clamp_min(1)
    mean = context.masked_fill(~observed, 0).sum(dim=1, keepdim=True) / count
    variance = (context - mean).masked_fill(~observed, 0).square().sum(
        dim=1, keepdim=True
    ) / count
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
        max_classes=classes, wide_cap=max(64, features), missing_rate=missing_rate
    )
    shape = {
        "n_rows": rows,
        "n_features": features,
        "n_classes": classes,
        "context_fraction": fraction,
    }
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
    x_raw = np.empty((batch_size, rows, features), dtype=np.float32)
    y_support = np.empty((batch_size, support), dtype=np.int64)
    y_query = np.empty((batch_size, query), dtype=np.int64)
    cat_raw = np.empty((batch_size, features), dtype=np.bool_)
    base = step * batch_size
    for index in range(batch_size):
        episode = sample_episode(prior, seed=seed, index=base + index)
        assert len(episode.y_context) == support and len(episode.y_query) == query
        assert np.unique(episode.y_context).tolist() == list(range(classes))
        assert ((0 <= episode.y_query) & (episode.y_query < classes)).all()
        assert episode.categorical.shape == (features,) and episode.categorical.dtype == np.bool_
        x_raw[index] = np.concatenate((episode.X_context, episode.X_query), axis=0)
        y_support[index] = episode.y_context
        y_query[index] = episode.y_query
        cat_raw[index] = episode.categorical
    cat_mask = torch.from_numpy(cat_raw)
    x_std = standardize_episode(torch.from_numpy(x_raw), support, cat_mask)
    assert not x_std.isinf().any()
    return x_std, torch.from_numpy(y_support), torch.from_numpy(y_query), cat_mask


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train nanoKumo on open-tabular-priors episodes"
    )
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--support", type=int, default=32)
    parser.add_argument("--query", type=int, default=16)
    parser.add_argument("--features", type=int, default=8)
    parser.add_argument("--classes", type=int, default=3)
    parser.add_argument("--missing-rate", type=float, default=0.1)
    parser.add_argument("--size", choices=SIZES, default="small")
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--heads", type=int, default=None)
    parser.add_argument("--table-layers", type=int, default=None)
    parser.add_argument("--icl-layers", type=int, default=None)
    parser.add_argument("--inducing-points", type=int, default=None)
    parser.add_argument("--frequencies", type=int, default=None)
    parser.add_argument("--num-readouts", type=int, default=None)
    parser.add_argument("--icl-width", type=int, default=None)
    parser.add_argument("--icl-heads", type=int, default=None)
    parser.add_argument(
        "--save-at",
        type=int,
        action="append",
        default=[],
        help="Additional steps to save",
    )
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, default=Path("nanokumo.pt"))
    args = parser.parse_args()
    assert args.steps > 0 and 0 < args.lr < float("inf")
    assert args.batch_size > 0 and args.query > 0 and args.features > 0
    assert args.support >= args.classes >= 2 and 0.0 <= args.missing_rate <= 1.0
    assert args.seed >= 0
    assert all(0 < step < args.steps for step in args.save_at), (
        "Extra checkpoints must precede the final step"
    )
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    train(args, device)


def train(args: argparse.Namespace, device: torch.device) -> None:
    model_kwargs = {"num_classes": args.classes, **SIZES[args.size]}
    for key in (
        "width",
        "heads",
        "table_layers",
        "icl_layers",
        "inducing_points",
        "frequencies",
        "num_readouts",
        "icl_width",
        "icl_heads",
    ):
        value = vars(args)[key]
        if value is not None:
            model_kwargs[key] = value
    model = NanoKumo(**model_kwargs).to(device)
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        (
            no_decay
            if parameter.ndim < 2 or name.endswith("frequencies")
            else decay
        ).append(parameter)
    assert decay and no_decay
    optimizer = torch.optim.AdamW(
        [
            {"params": decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=args.lr,
        weight_decay=ADAMW_WEIGHT_DECAY,
    )
    config = {**vars(args), "output": str(args.output), "weight_decay": ADAMW_WEIGHT_DECAY}
    print(
        f"{args.size}: {sum(p.numel() for p in model.parameters()):,} parameters",
        flush=True,
    )
    for step in range(1, args.steps + 1):
        x, y_support, y_query, categorical = sample_batch(
            args.batch_size,
            args.support,
            args.query,
            args.features,
            args.classes,
            args.missing_rate,
            args.seed,
            step - 1,
        )
        logits = model(x.to(device), y_support.to(device), categorical.to(device))
        loss = F.cross_entropy(logits.flatten(0, 1), y_query.flatten().to(device))
        assert torch.isfinite(loss), "Non-finite query loss"
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % 10 == 0 or step == args.steps:
            print(f"step {step}/{args.steps}  query loss {loss.item():.4f}", flush=True)

        if step in args.save_at or step == args.steps:
            path = (
                args.output
                if step == args.steps
                else args.output.with_stem(f"{args.output.stem}-step{step}")
            )
            temporary = path.with_suffix(path.suffix + ".tmp")
            torch.save(
                {
                    "model_kwargs": model_kwargs,
                    "model": model.state_dict(),
                    "training": config,
                    "step": step,
                },
                temporary,
            )
            temporary.replace(path)
            print(f"Saved {path}", flush=True)


if __name__ == "__main__":
    main()
