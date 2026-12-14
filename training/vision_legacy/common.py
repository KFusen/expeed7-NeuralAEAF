"""Shared training-loop / CLI utilities for the three Stage-B models."""

from __future__ import annotations

import argparse
import itertools
import json
import pathlib
import random
import sys
import time
from typing import Callable, Iterable, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from selftrain.train.models import (  # noqa: E402
    MODEL_SPECS,
    Z8Backbone,
    build_model,
    count_macs,
    count_params,
)
from selftrain.train.export_z8ai import export_model  # noqa: E402


ARTIFACTS = ROOT / "selftrain" / "artifacts"


def add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="auto prefers CUDA (RTX 5070 Ti) and falls back to CPU",
    )
    parser.add_argument("--smoke", action="store_true", help="fast synthetic smoke run")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--qat-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2.0e-3)
    parser.add_argument("--qat-lr", type=float, default=4.0e-4)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--calib-batches", type=int, default=4)
    parser.add_argument("--output", type=pathlib.Path, default=None)
    parser.add_argument("--checkpoint", type=pathlib.Path, default=None)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str) -> torch.device:
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is unavailable")
    if requested in ("auto", "cuda") and torch.cuda.is_available():
        # Heuristic cudnn selection is dramatically faster for the first
        # (cold) smoke pass; autotuning can cost >10s on a cold 5070 Ti.
        torch.backends.cudnn.benchmark = False
        return torch.device("cuda")
    return torch.device("cpu")


def device_name(device: torch.device) -> str:
    if device.type == "cuda":
        return f"cuda ({torch.cuda.get_device_name(device)})"
    return "cpu"


def to_device(batch, device: torch.device):
    if isinstance(batch, torch.Tensor):
        return batch.to(device, non_blocking=True)
    if isinstance(batch, (tuple, list)):
        return type(batch)(to_device(item, device) for item in batch)
    if isinstance(batch, dict):
        return {key: to_device(value, device) for key, value in batch.items()}
    return batch


def train_batches(
    model: Z8Backbone,
    batches: Iterable,
    optimizer: torch.optim.Optimizer,
    loss_fn: Callable[[Z8Backbone, object], torch.Tensor],
    device: torch.device,
    *,
    steps: int | None = None,
    qat: bool = False,
    log_every: int = 0,
    label: str = "",
) -> float:
    """Train for ``steps`` batches (or one pass when steps is None)."""
    model.train()
    model.set_qat(qat)
    if steps is None:
        iterator = iter(batches)
        total_steps = None
    else:
        iterator = itertools.islice(itertools.cycle(batches), steps)
        total_steps = steps
    total_loss = 0.0
    count = 0
    for step, batch in enumerate(iterator):
        batch = to_device(batch, device)
        loss = loss_fn(model, batch)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.detach().item())
        count += 1
        if log_every and label and (step + 1) % log_every == 0:
            print(f"[{label}] step {step + 1}: loss={total_loss / count:.5f}")
    if count == 0:
        raise RuntimeError("empty training loader")
    return total_loss / count


def make_optimizer(
    params, lr: float, weight_decay: float
) -> torch.optim.Optimizer:
    return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)


def default_paths(spec_name: str, smoke: bool) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    stem = spec_name + ("_smoke" if smoke else "")
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    return (
        ARTIFACTS / f"{stem}.z8ai",
        ARTIFACTS / f"{stem}.pt",
        ARTIFACTS / f"{stem}.json",
    )


def save_checkpoint(
    path: pathlib.Path,
    model: Z8Backbone,
    spec_name: str,
    *,
    bn_folded: bool,
    args: argparse.Namespace,
    extra: dict | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state": model.state_dict(),
        "model": spec_name,
        "kind": MODEL_SPECS[spec_name].kind,
        "bn_folded": bool(bn_folded),
        "args": {k: str(v) if isinstance(v, pathlib.Path) else v for k, v in vars(args).items()},
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def collect_calibration(loader_or_batches, count: int) -> list[torch.Tensor]:
    batches: list[torch.Tensor] = []
    for batch in loader_or_batches:
        x = batch[0] if isinstance(batch, (tuple, list)) else batch
        batches.append(x.detach().cpu())
        if len(batches) >= count:
            break
    if not batches:
        raise RuntimeError("could not collect calibration batches")
    return batches


def finish(
    model: Z8Backbone,
    spec_name: str,
    calibration_batches: Sequence[torch.Tensor],
    output_path: pathlib.Path,
    checkpoint_path: pathlib.Path,
    args: argparse.Namespace,
    *,
    start_time: float,
    extra: dict | None = None,
) -> dict:
    spec = MODEL_SPECS[spec_name]
    model.eval()
    model.set_qat(False)
    save_checkpoint(
        checkpoint_path, model, spec_name, bn_folded=True, args=args, extra=extra
    )
    report = export_model(
        model,
        spec,
        calibration_batches,
        output_path,
        source=str(checkpoint_path),
    )
    elapsed = time.time() - start_time
    report["elapsed_s"] = elapsed
    report["device"] = device_name(next(model.parameters()).device)
    sidecar = output_path.with_suffix(".json")
    sidecar.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"[{spec_name}] done in {elapsed:.2f}s | {report['bytes']} bytes | "
        f"{report['macs_m']:.4f} MMACs | "
        f"int8-vs-fp32 max_abs={report['fp32_int8']['max_abs']:.6f}"
    )
    return report


def print_model_header(spec_name: str, model: Z8Backbone, device: torch.device) -> None:
    spec = MODEL_SPECS[spec_name]
    macs = count_macs(model, spec.in_w, spec.in_h)
    print(
        f"[{spec_name}] device={device_name(device)} params={count_params(model)} "
        f"macs={macs} ({macs / 1e6:.4f} MMAC) input={spec.in_w}x{spec.in_h}x3"
    )


__all__ = [
    "ARTIFACTS",
    "add_common_args",
    "collect_calibration",
    "default_paths",
    "device_name",
    "finish",
    "make_optimizer",
    "print_model_header",
    "resolve_device",
    "save_checkpoint",
    "seed_everything",
    "to_device",
    "train_batches",
]
