"""Train BirdRefineNet (BIRD_REFINE) with FP32 warm-up + QAT fine-tuning.

Real data: CUB-200-2011 root containing images.txt, bounding_boxes.txt,
parts/part_locs.txt and images/.  Optional --negatives points at a directory
tree of hard negatives (non-bird crops).

Smoke data: deterministic synthetic blobs; trains and exports in a few seconds.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import pathlib
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from selftrain.train.bird_metrics import summarize_outputs  # noqa: E402
from selftrain.train.common import (  # noqa: E402
    ARTIFACTS,
    add_common_args,
    collect_calibration,
    default_paths,
    finish,
    make_optimizer,
    print_model_header,
    resolve_device,
    seed_everything,
    train_batches,
)
from selftrain.train.data import CUBBirdDataset  # noqa: E402
from selftrain.train.export_z8ai import export_model  # noqa: E402
from selftrain.train.models import (  # noqa: E402
    MODEL_SPECS,
    build_model,
    count_macs,
    count_params,
)
from selftrain.train.real_datasets import BirdRefineDataset  # noqa: E402
from selftrain.train.smoke import make_smoke_batches  # noqa: E402


def bird_loss(model, batch) -> torch.Tensor:
    x, target = batch
    out = model(x)
    bird_logit = out[:, 0]
    vis_logit = out[:, 1]
    coords = out[:, 2:4]
    loss_bird = F.binary_cross_entropy_with_logits(bird_logit, target[:, 0])
    loss_vis = F.binary_cross_entropy_with_logits(vis_logit, target[:, 1])
    mask = target[:, 1]
    coord = F.smooth_l1_loss(
        coords, target[:, 2:4], reduction="none", beta=0.05
    ).mean(dim=1)
    loss_coord = (coord * mask).sum() / mask.sum().clamp_min(1.0)
    return loss_bird + 0.5 * loss_vis + 2.0 * loss_coord


# ---------------------------------------------------------------------------
# Real-data training path (Stage 3a)
# ---------------------------------------------------------------------------


def bird_loss_outputs(
    out: torch.Tensor, target: torch.Tensor, coord_weight: float = 10.0
) -> torch.Tensor:
    """BCE bird + positive-only visibility BCE + visible-eye smooth L1."""
    bird_logit = out[:, 0]
    vis_logit = out[:, 1]
    coords = out[:, 2:4]
    loss_bird = F.binary_cross_entropy_with_logits(bird_logit, target[:, 0])
    positive = target[:, 0] > 0.5
    visibility = F.binary_cross_entropy_with_logits(
        vis_logit, target[:, 1], reduction="none"
    )
    loss_vis = (visibility * positive).sum() / positive.sum().clamp_min(1.0)
    coord_mask = positive & (target[:, 1] > 0.5)
    coord = F.smooth_l1_loss(
        coords, target[:, 2:4], reduction="none", beta=0.01
    ).mean(dim=1)
    loss_coord = (coord * coord_mask).sum() / coord_mask.sum().clamp_min(1.0)
    return loss_bird + 0.5 * loss_vis + float(coord_weight) * loss_coord


def _branch_mask(
    height: int, width: int, device: torch.device, rng: random.Random
) -> torch.Tensor:
    ys = torch.linspace(0.0, 1.0, height, device=device)
    xs = torch.linspace(0.0, 1.0, width, device=device)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    mask = torch.zeros((height, width), device=device)
    for _ in range(rng.randint(1, 3)):
        angle = rng.uniform(0.0, math.pi)
        cx = rng.uniform(0.0, 1.0)
        cy = rng.uniform(0.0, 1.0)
        half_width = rng.uniform(0.006, 0.018)
        half_length = rng.uniform(0.15, 0.50)
        cos_a, sin_a = math.cos(angle), math.sin(angle)
        dx = xx - cx
        dy = yy - cy
        distance = torch.abs(dx * sin_a - dy * cos_a)
        along = torch.abs(dx * cos_a + dy * sin_a)
        mask = torch.maximum(
            mask, ((distance < half_width) & (along < half_length)).float()
        )
    return mask


def augment_batch(
    images: torch.Tensor,
    targets: torch.Tensor,
    rng: random.Random,
    *,
    pad: int = 8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Geometric/photometric/branch augmentation for 96x64 bird ROIs.

    The eye coordinates are transformed with the same flip + pad/crop/resize
    operation as the image, so the target stays aligned to the sub-pixel eye.
    """
    height, width = int(images.shape[2]), int(images.shape[3])
    if (height, width) != (64, 96):
        raise ValueError(f"expected 64x96 bird ROI, got {height}x{width}")
    out = images.clone()
    target = targets.clone()
    for index in range(out.shape[0]):
        image = out[index]
        if rng.random() < 0.5:
            image = torch.flip(image, dims=[2])
            target[index, 2] = 1.0 - target[index, 2]
        scale = rng.uniform(0.90, 1.10)
        crop_w = max(32, min(int(round(width * scale)), width + 2 * pad))
        crop_h = max(24, min(int(round(height * scale)), height + 2 * pad))
        padded = F.pad(
            image.unsqueeze(0), (pad, pad, pad, pad), mode="reflect"
        )
        padded_h, padded_w = int(padded.shape[2]), int(padded.shape[3])
        x0 = rng.randint(0, max(0, padded_w - crop_w))
        y0 = rng.randint(0, max(0, padded_h - crop_h))
        crop = padded[:, :, y0 : y0 + crop_h, x0 : x0 + crop_w]
        image = F.interpolate(
            crop, size=(height, width), mode="bilinear", align_corners=False
        )[0]
        # Transform the eye point through the same normalized crop/resize.
        target[index, 2] = torch.clamp(
            (target[index, 2] * width + pad - x0) / crop_w, 0.0, 1.0
        )
        target[index, 3] = torch.clamp(
            (target[index, 3] * height + pad - y0) / crop_h, 0.0, 1.0
        )
        mean = image.mean()
        contrast = rng.uniform(0.85, 1.15)
        brightness = rng.uniform(-0.08, 0.08)
        image = (image - mean) * contrast + mean + brightness
        if rng.random() < 0.5:
            image = image + torch.randn_like(image) * rng.uniform(0.01, 0.04)
        if rng.random() < 0.3:
            image = F.avg_pool2d(
                image.unsqueeze(0), kernel_size=3, stride=1, padding=1
            )[0]
        if rng.random() < 0.5:
            mask = _branch_mask(height, width, image.device, rng)
            colour = rng.uniform(0.02, 0.15)
            alpha = 0.80
            image = image * (1.0 - mask * alpha) + colour * (mask * alpha)
        out[index] = torch.clamp(image, 0.0, 1.0)
    return out, target


@torch.no_grad()
def _collect_outputs(
    model, loader: DataLoader, device: torch.device, qat: bool
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    model.set_qat(qat)
    outputs: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []
    for images, target in loader:
        images = images.to(device, non_blocking=True)
        outputs.append(model(images).detach().float().cpu())
        targets.append(target.float().cpu())
    if not outputs:
        raise RuntimeError("empty validation loader")
    return torch.cat(outputs).numpy(), torch.cat(targets).numpy()


def _evaluate(
    model,
    loader: DataLoader,
    device: torch.device,
    coord_weight: float,
    qat: bool,
) -> tuple[dict, float]:
    outputs, targets = _collect_outputs(model, loader, device, qat)
    metrics = summarize_outputs(outputs, targets, output_scale=1.0)
    loss = float(
        bird_loss_outputs(
            torch.from_numpy(outputs), torch.from_numpy(targets), coord_weight
        ).item()
    )
    return metrics, loss


def _composite_score(metrics: dict) -> float:
    median = float(metrics["eye"]["median_px"])
    if not math.isfinite(median):
        median = 100.0
    return float(metrics["auroc"]) - 0.005 * median


def _run_real(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
    device: torch.device,
    model,
    spec,
    start: float,
) -> int:
    if args.smoke:
        parser.error("--real and --smoke are mutually exclusive")
    train_dataset = BirdRefineDataset("train", augment=False)
    val_dataset = BirdRefineDataset("val", augment=False)
    test_count = len(BirdRefineDataset("test", augment=False))
    print(
        f"[bird-real] train={len(train_dataset)} val={len(val_dataset)} "
        f"test={test_count}"
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        drop_last=True,
        persistent_workers=args.workers > 0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=max(64, args.batch_size * 2),
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
    )
    # Balanced calibration for export: 64 positives + 64 hard negatives,
    # sampled deterministically across the whole manifest rather than taking
    # the first (all-positive) rows.
    calibration_rng = random.Random(args.seed ^ 0xCA11B)
    positive_indices = [
        index
        for index, row in enumerate(train_dataset.rows)
        if int(row["label"]) == 1
    ]
    negative_indices = [
        index
        for index, row in enumerate(train_dataset.rows)
        if int(row["label"]) == 0
    ]
    calibration_indices = calibration_rng.sample(
        positive_indices, min(64, len(positive_indices))
    ) + calibration_rng.sample(negative_indices, min(64, len(negative_indices)))
    calibration_indices.sort()
    calibration_batches: list[torch.Tensor] = []
    for batch_start in range(0, len(calibration_indices), 64):
        batch_indices = calibration_indices[batch_start : batch_start + 64]
        if batch_indices:
            calibration_batches.append(
                torch.stack([train_dataset[index][0] for index in batch_indices])
            )
    if not calibration_batches:
        raise RuntimeError("could not collect calibration batches")

    history: dict = {
        "dataset": {
            "train": len(train_dataset),
            "val": len(val_dataset),
            "test": test_count,
        },
        "args": {
            key: (str(value) if isinstance(value, pathlib.Path) else value)
            for key, value in vars(args).items()
        },
        "fp32": [],
        "qat": [],
    }
    rng = random.Random(args.seed)
    best_score = -math.inf
    best_state = None
    best_epoch = -1
    best_metrics: dict | None = None

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=max(1, args.epochs),
        eta_min=args.lr * 0.01,
    )
    print(
        f"[bird-real] FP32 {args.epochs} epochs, batch={args.batch_size}, "
        f"lr={args.lr}, coord_weight={args.coord_weight}"
    )
    for epoch in range(1, args.epochs + 1):
        model.train()
        model.set_qat(False)
        total_loss = 0.0
        steps = 0
        for images, target in train_loader:
            images = images.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            images, target = augment_batch(images, target, rng)
            out = model(images)
            loss = bird_loss_outputs(out, target, args.coord_weight)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach().item())
            steps += 1
        train_loss = total_loss / max(1, steps)
        metrics, val_loss = _evaluate(
            model, val_loader, device, args.coord_weight, qat=False
        )
        score = _composite_score(metrics)
        if score > best_score:
            best_score = score
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            best_metrics = metrics
        scheduler.step()
        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_auroc": metrics["auroc"],
            "val_accuracy": metrics["at_0_5"]["accuracy"],
            "val_median_px": metrics["eye"]["median_px"],
            "val_mean_px": metrics["eye"]["mean_px"],
            "val_hit_3px": metrics["eye"]["hit_3px"],
            "val_hit_5px": metrics["eye"]["hit_5px"],
            "score": score,
        }
        history["fp32"].append(record)
        print(
            f"[bird-real][fp32 {epoch:02d}/{args.epochs}] "
            f"loss={train_loss:.5f} val={val_loss:.5f} "
            f"auroc={metrics['auroc']:.5f} "
            f"med={metrics['eye']['median_px']:.3f}px "
            f"hit5={metrics['eye']['hit_5px']:.4f} "
            f"best_epoch={best_epoch}"
        )
    if best_state is None:
        raise RuntimeError("FP32 training produced no checkpoint")
    model.load_state_dict(best_state)
    model.fold_bn()
    history["best_fp32"] = {
        "epoch": best_epoch,
        "score": best_score,
        "metrics": best_metrics,
    }
    print(f"[bird-real] folded BN; best FP32 epoch={best_epoch}")

    # ---- QAT -------------------------------------------------------------
    model.set_qat(True)
    qat_optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.qat_lr, weight_decay=args.weight_decay
    )
    qat_scheduler = CosineAnnealingLR(
        qat_optimizer,
        T_max=max(1, args.qat_epochs),
        eta_min=args.qat_lr * 0.01,
    )
    best_qat_score = -math.inf
    best_qat_state = None
    best_qat_epoch = -1
    best_qat_metrics: dict | None = None
    print(
        f"[bird-real] QAT {args.qat_epochs} epochs, batch={args.batch_size}, "
        f"lr={args.qat_lr}"
    )
    for epoch in range(1, args.qat_epochs + 1):
        model.train()
        model.set_qat(True)
        total_loss = 0.0
        steps = 0
        for images, target in train_loader:
            images = images.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            images, target = augment_batch(images, target, rng)
            out = model(images)
            loss = bird_loss_outputs(out, target, args.coord_weight)
            qat_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            qat_optimizer.step()
            total_loss += float(loss.detach().item())
            steps += 1
        train_loss = total_loss / max(1, steps)
        metrics, val_loss = _evaluate(
            model, val_loader, device, args.coord_weight, qat=True
        )
        score = _composite_score(metrics)
        if score > best_qat_score:
            best_qat_score = score
            best_qat_state = copy.deepcopy(model.state_dict())
            best_qat_epoch = epoch
            best_qat_metrics = metrics
        qat_scheduler.step()
        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_auroc": metrics["auroc"],
            "val_accuracy": metrics["at_0_5"]["accuracy"],
            "val_median_px": metrics["eye"]["median_px"],
            "val_mean_px": metrics["eye"]["mean_px"],
            "val_hit_3px": metrics["eye"]["hit_3px"],
            "val_hit_5px": metrics["eye"]["hit_5px"],
            "score": score,
        }
        history["qat"].append(record)
        print(
            f"[bird-real][qat {epoch:02d}/{args.qat_epochs}] "
            f"loss={train_loss:.5f} val={val_loss:.5f} "
            f"auroc={metrics['auroc']:.5f} "
            f"med={metrics['eye']['median_px']:.3f}px "
            f"hit5={metrics['eye']['hit_5px']:.4f} "
            f"best_epoch={best_qat_epoch}"
        )
    if best_qat_state is None:
        raise RuntimeError("QAT produced no checkpoint")
    model.load_state_dict(best_qat_state)
    model.set_qat(False)
    model.eval()
    history["best_qat"] = {
        "epoch": best_qat_epoch,
        "score": best_qat_score,
        "metrics": best_qat_metrics,
    }
    print(f"[bird-real] best QAT epoch={best_qat_epoch}")

    # ---- export + artifacts ---------------------------------------------
    output_path = args.output or (ARTIFACTS / "bird_refine_real.z8ai")
    checkpoint_path = args.checkpoint or (ARTIFACTS / "bird_refine_real.pt")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    export_report = export_model(
        model,
        spec,
        calibration_batches,
        output_path,
        source=str(checkpoint_path),
        verify_samples=8,
        verbose=True,
    )
    elapsed = time.time() - start
    history["wall_s"] = elapsed
    history["export"] = export_report
    history["artifact"] = {
        "z8ai": str(output_path),
        "checkpoint": str(checkpoint_path),
        "bytes": export_report["bytes"],
        "macs": export_report["macs"],
        "params": count_params(model),
        "scratch_bytes": export_report["scratch_bytes"],
        "sha256": export_report["sha256"],
    }
    payload = {
        "model_state": model.state_dict(),
        "model": "bird",
        "kind": spec.kind,
        "bn_folded": True,
        "args": history["args"],
        "history": history,
        "export": export_report,
    }
    torch.save(payload, checkpoint_path)
    history_path = ARTIFACTS / "bird_refine_real_history.json"
    history_path.write_text(
        json.dumps(history, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"[bird-real] wrote {output_path} ({export_report['bytes']} B), "
        f"{checkpoint_path}, {history_path} in {elapsed:.1f}s"
    )
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    parser.add_argument("--data", type=pathlib.Path, default=None, help="CUB-200-2011 root")
    parser.add_argument(
        "--negatives", type=pathlib.Path, default=None, help="optional hard-negative image tree"
    )
    parser.add_argument(
        "--real",
        action="store_true",
        help="train on the prepared selftrain/datasets manifests (Stage 3a)",
    )
    parser.add_argument(
        "--coord-weight",
        type=float,
        default=10.0,
        help="weight of the visible-eye smooth-L1 term in the real path",
    )
    parser.set_defaults(
        epochs=40,
        qat_epochs=10,
        batch_size=64,
        lr=2.0e-3,
        qat_lr=4.0e-4,
        workers=4,
    )
    args = parser.parse_args(argv)
    if args.real and args.smoke:
        parser.error("--real and --smoke are mutually exclusive")

    seed_everything(args.seed)
    start = time.time()
    device = resolve_device(args.device)
    spec = MODEL_SPECS["bird"]
    model = build_model("bird").to(device)
    print_model_header("bird", model, device)

    if args.real:
        return _run_real(args, parser, device, model, spec, start)

    if args.smoke:
        batches = make_smoke_batches("bird", device=device, batch_size=8, num_batches=4)
        calibration = [batch[0] for batch in batches[:2]]
        epochs = 0
        fp32_steps = 16
        qat_steps = 8
    else:
        if args.data is None:
            parser.error("--data is required unless --smoke is used")
        dataset = CUBBirdDataset(args.data, train=True, negatives_dir=args.negatives)
        if len(dataset) == 0:
            raise RuntimeError(f"no CUB samples found under {args.data}")
        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.workers,
            pin_memory=device.type == "cuda",
            drop_last=True,
        )
        print(f"[bird] CUB samples={len(dataset)} batches/epoch={len(loader)}")
        calibration = collect_calibration(loader, args.calib_batches)
        epochs = args.epochs
        fp32_steps = None
        qat_steps = None

    optimizer = make_optimizer(model.parameters(), args.lr, args.weight_decay)
    if args.smoke:
        loss = train_batches(
            model,
            batches,
            optimizer,
            bird_loss,
            device,
            steps=fp32_steps,
            qat=False,
            label="bird/fp32",
        )
        print(f"[bird] FP32 smoke loss={loss:.5f}")
    else:
        for epoch in range(epochs):
            loss = train_batches(
                model,
                loader,
                optimizer,
                bird_loss,
                device,
                steps=None,
                qat=False,
                log_every=args.log_every,
                label=f"bird/fp32/{epoch}",
            )
            print(f"[bird] epoch {epoch + 1}/{epochs} fp32 loss={loss:.5f}")

    model.fold_bn()
    print("[bird] BatchNorm folded into conv")
    optimizer = make_optimizer(model.parameters(), args.qat_lr, args.weight_decay)
    if args.smoke:
        loss = train_batches(
            model,
            batches,
            optimizer,
            bird_loss,
            device,
            steps=qat_steps,
            qat=True,
            label="bird/qat",
        )
        print(f"[bird] QAT smoke loss={loss:.5f}")
    else:
        for epoch in range(args.qat_epochs):
            loss = train_batches(
                model,
                loader,
                optimizer,
                bird_loss,
                device,
                steps=None,
                qat=True,
                log_every=args.log_every,
                label=f"bird/qat/{epoch}",
            )
            print(f"[bird] epoch {epoch + 1}/{args.qat_epochs} QAT loss={loss:.5f}")

    model.set_qat(False)
    default_out, default_ckpt, _ = default_paths("bird_refine", args.smoke)
    output = args.output or default_out
    checkpoint = args.checkpoint or default_ckpt
    report = finish(
        model,
        "bird",
        calibration,
        output,
        checkpoint,
        args,
        start_time=start,
        extra={"smoke": args.smoke},
    )
    if args.smoke and report["elapsed_s"] > 15.0:
        print(
            f"[bird] WARNING: smoke wall time {report['elapsed_s']:.2f}s exceeds 15s"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
