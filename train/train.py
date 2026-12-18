from collections.abc import Callable
import json
import math
import os
from pathlib import Path
from typing import Literal

import h5py
import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
import tyro

from nanokumotabular import NanoKumoTabular

SIZES = {
    "small": {
        "width": 32,
        "num_heads": 4,
        "table_layers": 2,
        "icl_layers": 2,
        "inducing_points": 32,
        "frequencies": 16,
        "num_readouts": 4,
        "icl_width": 128,
        "icl_heads": 8,
    },
    "medium": {
        "width": 64,
        "num_heads": 4,
        "table_layers": 2,
        "icl_layers": 3,
        "inducing_points": 64,
        "frequencies": 16,
        "num_readouts": 4,
        "icl_width": 192,
        "icl_heads": 8,
    },
    "large": {
        "width": 96,
        "num_heads": 4,
        "table_layers": 4,
        "icl_layers": 4,
        "inducing_points": 128,
        "frequencies": 16,
        "num_readouts": 4,
        "icl_width": 384,
        "icl_heads": 8,
    },
}
WEIGHT_DECAY = 0.1
MAX_CLASSES = 14
PRIOR_SOURCES = ("nanotabicl", "kumo-stage1")
HIDDEN_BLOCK_PREFIXES = (
    "column_read.",
    "column_write.",
    "row_mix.",
    "icl.",
    "row_project.",
)


def build_optimizers(
    model: nn.Module,
    lr: float,
    weight_decay: float = WEIGHT_DECAY,
    hidden_prefixes: tuple[str, ...] = HIDDEN_BLOCK_PREFIXES,
) -> list[torch.optim.Optimizer]:
    """Build Muon for hidden 2D matrices and auxiliary optimizer for remaining parameters."""
    muon, decay, no_decay = [], [], []
    for name, param in model.named_parameters():
        if param.ndim < 2 or name.endswith(("frequencies", "head_scale")):
            no_decay.append(param)
        elif param.ndim == 2 and name.startswith(hidden_prefixes):
            muon.append(param)
        else:
            decay.append(param)
    assert muon and decay and no_decay
    return [
        torch.optim.Muon(
            muon,
            lr=lr,
            weight_decay=weight_decay,
            adjust_lr_fn="match_rms_adamw",
        ),
        torch.optim.AdamW(
            [{"params": decay}, {"params": no_decay, "weight_decay": 0.0}],
            lr=lr,
            weight_decay=weight_decay,
        ),
    ]


def cosine_warmup_lambda(total_steps: int, warmup: int) -> Callable[[int], float]:
    """Linear warmup followed by cosine decay to 0.1x peak learning rate."""
    assert 0 <= warmup < total_steps, f"Expected 0 <= warmup < total_steps, got {warmup} and {total_steps}"

    def schedule(step_idx: int) -> float:
        if step_idx < warmup:
            return (step_idx + 1) / warmup
        progress = (step_idx - warmup) / max(1, total_steps - warmup - 1)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    return schedule


def load_bank_batch(
    grp: h5py.Group, batch_size: int, max_classes: int, device: torch.device
) -> tuple[Tensor, Tensor, Tensor, int, int]:
    """Read and validate one training bank step group."""
    name = grp.name
    x_raw = grp["X"][:]
    y_raw = grp["y"][:]
    cat_raw = grp["categorical"][:]
    support = int(grp.attrs["support"])
    n_classes = int(grp.attrs["n_classes"])
    assert x_raw.ndim == 3 and x_raw.shape[0] == batch_size and x_raw.shape[2] > 0, (
        f"Invalid X shape {x_raw.shape} in {name}"
    )
    assert np.issubdtype(x_raw.dtype, np.floating) and not np.isinf(x_raw).any(), (
        f"Invalid X dtype or infinities in {name}"
    )
    assert y_raw.shape == x_raw.shape[:2] and np.issubdtype(y_raw.dtype, np.integer), (
        f"Invalid y shape/dtype {y_raw.shape}/{y_raw.dtype} in {name}"
    )
    assert cat_raw.shape == (batch_size, x_raw.shape[2]) and cat_raw.dtype == np.bool_, (
        f"Invalid categorical mask {cat_raw.shape}/{cat_raw.dtype} in {name}"
    )
    assert 0 < support < x_raw.shape[1], f"Invalid support={support} for rows={x_raw.shape[1]} in {name}"
    assert 2 <= n_classes <= max_classes, f"Invalid n_classes={n_classes} in {name}"
    assert int(y_raw.min()) >= 0 and int(y_raw.max()) < n_classes, f"Labels out of range in {name}"
    xb = torch.from_numpy(x_raw).to(device)
    yb = torch.from_numpy(y_raw.astype(np.int64, copy=False)).to(device)
    cb = torch.from_numpy(cat_raw).to(device=device, dtype=torch.bool)
    return xb, yb, cb, support, n_classes


def train_step(
    model: nn.Module,
    optimizers: list[torch.optim.Optimizer],
    schedulers: list[torch.optim.lr_scheduler.LRScheduler],
    x: Tensor,
    y: Tensor,
    categorical: Tensor,
    support: int,
    n_classes: int,
    microbatch_size: int,
    use_bf16: bool,
) -> float:
    """Run one gradient-accumulated optimization step and return the mean query loss."""
    model.zero_grad(set_to_none=True)
    micro_losses = []
    for x_mb, y_mb, c_mb in zip(
        x.split(microbatch_size),
        y.split(microbatch_size),
        categorical.split(microbatch_size),
        strict=True,
    ):
        with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=use_bf16):
            logits = model(x_mb, y_mb[:, :support], c_mb)[..., :n_classes]
            loss = F.cross_entropy(
                logits.float().flatten(0, 1), y_mb[:, support:].flatten()
            ) * (len(x_mb) / len(x))
        assert torch.isfinite(loss), "Non-finite query loss"
        loss.backward()
        micro_losses.append(loss.detach())
    step_loss = float(torch.stack(micro_losses).sum().item())
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    for optimizer, scheduler in zip(optimizers, schedulers, strict=True):
        optimizer.step()
        scheduler.step()
    return step_loss


def train(
    bank: Path,
    size: Literal["small", "medium", "large"] = "small",
    steps: int | None = None,
    microbatch_size: int | None = None,
    save_at: tuple[int, ...] = (),
    lr: float = 3e-4,
    warmup: int = 250,
    seed: int = 0,
    device: str = "cpu",
    output: Path = Path("nanokumotabular.pt"),
    classes: int = MAX_CLASSES,
    width: int | None = None,
    num_heads: int | None = None,
    table_layers: int | None = None,
    icl_layers: int | None = None,
    inducing_points: int | None = None,
    frequencies: int | None = None,
    num_readouts: int | None = None,
    icl_width: int | None = None,
    icl_heads: int | None = None,
) -> None:
    """Train nanoKumoTabular with Muon on a pre-built HDF5 training bank.

    Args:
        bank: Path to a `training.h5` file built by `evaluation/prepare_published_priors.py`.
        steps: Training steps to run; defaults to the full bank length.
        microbatch_size: Episodes per forward/backward pass; defaults to the bank batch size.
        save_at: Additional steps to save.
    """
    config = {
        **locals(),
        "bank": str(bank),
        "output": str(output),
        "optimizer": "muon",
        "weight_decay": WEIGHT_DECAY,
    }
    assert bank.is_file(), f"Missing training bank: {bank}"
    assert output.resolve() != bank.resolve(), "Output path must not overwrite the training bank"
    assert not output.is_dir(), f"Output path is a directory: {output}"
    assert 0 < lr < float("inf") and warmup >= 0 and seed >= 0 and classes >= 2
    output.parent.mkdir(parents=True, exist_ok=True)
    torch_device = torch.device(device)
    use_bf16 = torch_device.type == "cuda" and torch.cuda.is_bf16_supported()
    if torch_device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    elif torch_device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    with h5py.File(bank, "r") as handle:
        bank_cfg = json.loads(handle.attrs["config"])
        assert (
            bank_cfg["categorical_mask"] is True
            and bank_cfg["categorical_missing_value"] == -1
            and bank_cfg["categorical_support_vocab"] is True
        ), f"Incompatible training bank at {bank}"
        prior = bank_cfg["training_prior"]
        assert prior["name"] in PRIOR_SOURCES, f"Unsupported training prior: {prior['name']}"
        bank_steps = int(bank_cfg["steps"])
        batch_size = int(bank_cfg["batch_size"])
        assert len(handle) == bank_steps
        total_steps = bank_steps if steps is None else steps
        mb_size = batch_size if microbatch_size is None else microbatch_size
        assert 0 < total_steps <= bank_steps
        assert warmup < total_steps, f"warmup={warmup} must be smaller than steps={total_steps}"
        assert 1 <= mb_size <= batch_size and batch_size % mb_size == 0
        assert all(0 < step < total_steps for step in save_at), (
            "Extra checkpoints must precede the final step"
        )
        assert classes >= int(prior["class_limit"]), (
            f"classes={classes} is smaller than prior class_limit={prior['class_limit']}"
        )
        config["steps"] = total_steps
        config["microbatch_size"] = mb_size
        config["training_prior"] = prior

        torch.manual_seed(seed)
        if torch_device.type == "cuda":
            torch.cuda.manual_seed_all(seed)

        model_kwargs = {"num_classes": classes, **SIZES[size]}
        model_kwargs.update((name, config[name]) for name in SIZES[size] if config[name] is not None)
        model = NanoKumoTabular(**model_kwargs).to(torch_device)
        optimizers = build_optimizers(model, lr)
        schedule = cosine_warmup_lambda(total_steps, warmup)
        schedulers = [
            torch.optim.lr_scheduler.LambdaLR(optimizer, schedule) for optimizer in optimizers
        ]
        print(f"{size}: {sum(p.numel() for p in model.parameters()):,} parameters", flush=True)

        model.train()
        for t in range(total_steps):
            step = t + 1
            xb, yb, cb, support, n_classes = load_bank_batch(
                handle[f"{t:06d}"], batch_size, classes, torch_device
            )
            step_loss = train_step(
                model, optimizers, schedulers, xb, yb, cb, support, n_classes, mb_size, use_bf16
            )

            if step == 1 or step % 10 == 0 or step == total_steps:
                print(f"step {step}/{total_steps}  query loss {step_loss:.4f}", flush=True)

            if step in save_at or step == total_steps:
                path = output if step == total_steps else output.with_stem(f"{output.stem}-step{step}")
                temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
                checkpoint = {
                    "model_kwargs": model_kwargs,
                    "model": model.state_dict(),
                    "training": config,
                    "step": step,
                }
                torch.save(checkpoint, temporary)
                temporary.replace(path)
                print(f"Saved {path}", flush=True)


if __name__ == "__main__":
    tyro.cli(train)
