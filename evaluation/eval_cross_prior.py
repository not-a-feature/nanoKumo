"""Evaluate saved checkpoints across held-out batches from both prior banks."""

import argparse
import json
from pathlib import Path
import sys

import h5py
import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.benchmark import (
    EXPECTED_PRIOR,
    MAX_CLASSES,
    MODELS,
    _atomic_write_json,
    _build_model,
    _supports_bf16,
)
from nanokumotabular.model import _sha256
from train.train import load_bank_batch


def _preload_bank(bank_path: Path) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]]:
    batches = []
    cpu = torch.device("cpu")
    with h5py.File(bank_path, "r") as bank:
        config = json.loads(bank.attrs["config"])
        batch_size = int(config["batch_size"])
        step_keys = sorted(bank.keys())
        assert len(step_keys) == int(config["steps"]) and len(step_keys) > 0
        for key in step_keys:
            batches.append(load_bank_batch(bank[key], batch_size, MAX_CLASSES, cpu))
    return batches


def _eval_bank(
    model: torch.nn.Module,
    batches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]],
    bank_label: str,
    microbatch_size: int,
    device: torch.device,
    use_bf16: bool,
) -> dict:
    model.eval()
    batch_losses: list[float] = []
    with torch.inference_mode():
        for idx, (x_cpu, y_cpu, c_cpu, support, n_classes) in enumerate(batches):
            x = x_cpu.to(device, non_blocking=True)
            y = y_cpu.to(device, non_blocking=True)
            categorical = c_cpu.to(device, non_blocking=True)
            micro_losses = []
            for x_mb, y_mb, c_mb in zip(
                x.split(microbatch_size),
                y.split(microbatch_size),
                categorical.split(microbatch_size),
                strict=True,
            ):
                with torch.autocast(
                    device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16
                ):
                    logits = model(x_mb, y_mb[:, :support], c_mb)[..., :n_classes]
                    loss = F.cross_entropy(
                        logits.float().flatten(0, 1), y_mb[:, support:].flatten()
                    ) * (len(x_mb) / len(x))
                assert torch.isfinite(loss), f"Non-finite loss on {bank_label} batch {idx}"
                micro_losses.append(loss)
            batch_losses.append(float(torch.stack(micro_losses).sum().item()))
    arr = np.asarray(batch_losses, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "sd_batches": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "batch_losses": [float(v) for v in batch_losses],
    }


def _prior_dummy_loss(bank_path: Path) -> float:
    batch_losses: list[float] = []
    with h5py.File(bank_path, "r") as bank:
        config = json.loads(bank.attrs["config"])
        batch_size = int(config["batch_size"])
        for key in sorted(bank.keys()):
            grp = bank[key]
            y = grp["y"][:]
            support = int(grp.attrs["support"])
            n_classes = int(grp.attrs["n_classes"])
            assert y.shape[0] == batch_size
            ep_losses = []
            for row in y:
                counts = np.bincount(row[:support], minlength=n_classes).astype(np.float64)
                probs = counts / counts.sum()
                q_probs = probs[row[support:]]
                assert (q_probs > 0).all()
                ep_losses.append(float(-np.log(q_probs).mean()))
            batch_losses.append(float(np.mean(ep_losses)))
    return float(np.mean(batch_losses))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--kumo-bank", type=Path, required=True)
    parser.add_argument("--icl-bank", type=Path, required=True)
    parser.add_argument("--pfn-file", type=Path, required=True)
    parser.add_argument("--icl-file", type=Path, required=True)
    parser.add_argument("--steps", type=int, nargs="+", default=[500, 1000, 2000, 3500, 5000])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--microbatch-size", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    device = torch.device(args.device)
    use_bf16 = _supports_bf16(device)
    banks = {"kumo-stage1": args.kumo_bank, "nanotabicl": args.icl_bank}

    bank_meta = {}
    preloaded_banks = {}
    for prior_name, path in banks.items():
        assert path.is_file(), f"Missing bank: {path}"
        with h5py.File(path, "r") as bank:
            cfg = json.loads(bank.attrs["config"])
        assert cfg["training_prior"]["name"] == prior_name
        preloaded_banks[prior_name] = _preload_bank(path)
        bank_meta[prior_name] = {
            "sha256": _sha256(path),
            "steps": int(cfg["steps"]),
            "batch_size": int(cfg["batch_size"]),
            "n_episodes": int(cfg["steps"]) * int(cfg["batch_size"]),
            "data_seed": int(cfg["data_seed"]),
            "dummy_cross_entropy": _prior_dummy_loss(path),
        }
        print(
            f"Bank {prior_name}: {bank_meta[prior_name]['steps']} batches "
            f"({bank_meta[prior_name]['n_episodes']} episodes, "
            f"seed={bank_meta[prior_name]['data_seed']}, "
            f"dummy CE={bank_meta[prior_name]['dummy_cross_entropy']:.4f})",
            flush=True,
        )

    results: dict[str, dict] = {}
    for model_name in MODELS:
        model = _build_model(model_name, args.pfn_file, args.icl_file).to(device)
        model_res: dict[str, dict] = {
            "train_prior": EXPECTED_PRIOR[model_name],
            "steps": {},
        }
        for step in args.steps:
            step_key = str(step)
            by_prior: dict[str, dict[str, dict]] = {p: {} for p in banks}
            for seed in args.seeds:
                ckpt_path = (
                    args.run_dir / model_name / f"seed-{seed}" / "checkpoints" / f"step-{step:06d}.pt"
                )
                assert ckpt_path.is_file(), f"Missing checkpoint: {ckpt_path}"
                ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
                assert ckpt["model_name"] == model_name
                assert int(ckpt["seed"]) == seed and int(ckpt["step"]) == step
                model.load_state_dict(ckpt["model"])
                for prior_name, batches in preloaded_banks.items():
                    ev = _eval_bank(
                        model, batches, prior_name, args.microbatch_size, device, use_bf16
                    )
                    by_prior[prior_name][str(seed)] = {
                        "mean": ev["mean"],
                        "sd_batches": ev["sd_batches"],
                    }
                    print(
                        f"[{model_name} s={seed} step={step}] on {prior_name}: {ev['mean']:.4f}",
                        flush=True,
                    )
            step_summary = {}
            for prior_name in banks:
                vals = np.asarray(
                    [by_prior[prior_name][str(s)]["mean"] for s in args.seeds], dtype=np.float64
                )
                step_summary[prior_name] = {
                    "mean": float(vals.mean()),
                    "sd": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
                    "per_seed": by_prior[prior_name],
                }
            model_res["steps"][step_key] = step_summary
        results[model_name] = model_res

    payload = {
        "microbatch_size": args.microbatch_size,
        "bf16": use_bf16,
        "seeds": args.seeds,
        "steps": args.steps,
        "banks": bank_meta,
        "models": results,
    }
    _atomic_write_json(args.out, payload)
    print(f"Wrote cross-prior evaluation to {args.out}", flush=True)


if __name__ == "__main__":
    main()
