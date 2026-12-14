"""Train Land5Net (LAND5) with FP32 warm-up + QAT fine-tuning.

Real data: WFLW root containing WFLW_images/ and
WFLW_annotations/list_98pt_rect_attr_train_test/.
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
from selftrain.train.data import WFLWLand5Dataset  # noqa: E402
from selftrain.train.export_z8ai import export_model  # noqa: E402
from selftrain.train.land5_metrics import (  # noqa: E402
    flip_landmarks_torch,
    quantisation_report,
    selftest_flip_swap,
    summarize_land5,
)
from selftrain.train.models import (  # noqa: E402
    MODEL_SPECS,
    build_model,
    count_macs,
    count_params,
)
from selftrain.train.real_datasets import DATASETS, Land5Dataset  # noqa: E402
from selftrain.train.smoke import make_smoke_batches  # noqa: E402


def land_loss(model, batch) -> torch.Tensor:
    x, target = batch
    out = model(x)
    return F.smooth_l1_loss(out, target, beta=0.02)


# ---------------------------------------------------------------------------
# Real-data training path (Stage 3b)
# ---------------------------------------------------------------------------


def wing_loss(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    *,
    w: float = 0.05,
    epsilon: float = 0.01,
) -> torch.Tensor:
    """Wing loss over all 10 normalised landmark coordinates."""
    if w <= 0.0 or epsilon <= 0.0:
        raise ValueError(f"wing loss requires w>0 and epsilon>0, got {w}/{epsilon}")
    difference = (predictions - targets).abs()
    constant = w * math.log1p(w / epsilon)
    loss = torch.where(
        difference < w,
        w * torch.log1p(difference / epsilon),
        difference - w + constant,
    )
    return loss.mean()


def _affine_theta(
    angle: torch.Tensor,
    scale: torch.Tensor,
    tx: torch.Tensor,
    ty: torch.Tensor,
) -> torch.Tensor:
    """Build the 2x3 backward-warp matrix in the [-1,1] grid system."""
    cos_a = torch.cos(angle)
    sin_a = torch.sin(angle)
    tx_u = 2.0 * tx
    ty_u = 2.0 * ty
    theta = torch.zeros((angle.shape[0], 2, 3), device=angle.device)
    theta[:, 0, 0] = cos_a / scale
    theta[:, 0, 1] = sin_a / scale
    theta[:, 0, 2] = -(cos_a * tx_u + sin_a * ty_u) / scale
    theta[:, 1, 0] = -sin_a / scale
    theta[:, 1, 1] = cos_a / scale
    theta[:, 1, 2] = -(-sin_a * tx_u + cos_a * ty_u) / scale
    return theta


def _warp_landmarks(
    coords: torch.Tensor,
    angle: torch.Tensor,
    scale: torch.Tensor,
    tx: torch.Tensor,
    ty: torch.Tensor,
) -> torch.Tensor:
    """Apply the forward p_out = s R (p_in - .5) + .5 + t transform."""
    cos_a = torch.cos(angle)
    sin_a = torch.sin(angle)
    tx_u = 2.0 * tx
    ty_u = 2.0 * ty
    ux = 2.0 * coords[:, 0::2] - 1.0
    uy = 2.0 * coords[:, 1::2] - 1.0
    ux_out = (
        scale[:, None] * (cos_a[:, None] * ux - sin_a[:, None] * uy)
        + tx_u[:, None]
    )
    uy_out = (
        scale[:, None] * (sin_a[:, None] * ux + cos_a[:, None] * uy)
        + ty_u[:, None]
    )
    x_out = (ux_out + 1.0) * 0.5
    y_out = (uy_out + 1.0) * 0.5
    return torch.stack([x_out, y_out], dim=2).reshape(coords.shape[0], 10)


def selftest_affine_alignment() -> dict:
    """Check that the image warp and the 5-point transform agree.

    A Gaussian blob is placed at a known coordinate, the same affine matrix
    is applied to the image and to the point, and the warped intensity
    centroid is compared with the transformed point.
    """
    height = width = 48
    device = torch.device("cpu")
    ys = torch.arange(height, dtype=torch.float64) / (height - 1)
    xs = torch.arange(width, dtype=torch.float64) / (width - 1)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    point = torch.tensor(
        [[0.30, 0.40, 0.70, 0.40, 0.50, 0.55, 0.35, 0.70, 0.65, 0.70]],
        dtype=torch.float64,
    )
    sigma = 1.5 / float(width)
    blob = torch.exp(
        -((xx - point[0, 0]) ** 2 + (yy - point[0, 1]) ** 2) / (2.0 * sigma * sigma)
    )
    image = blob.reshape(1, 1, height, width).float()
    cases = {
        "translation": (0.0, 1.0, 0.10, 0.0),
        "scale": (0.0, 1.10, 0.0, 0.0),
        "rotation": (math.radians(5.0), 1.0, 0.0, 0.0),
    }
    report: dict = {"passed": True, "cases": {}}
    for name, (angle_deg, scale_value, tx_value, ty_value) in cases.items():
        angle = torch.tensor([angle_deg], dtype=torch.float32)
        scale = torch.tensor([scale_value], dtype=torch.float32)
        tx = torch.tensor([tx_value], dtype=torch.float32)
        ty = torch.tensor([ty_value], dtype=torch.float32)
        theta = _affine_theta(angle, scale, tx, ty)
        grid = F.affine_grid(theta, image.shape, align_corners=True)
        warped = F.grid_sample(
            image, grid, mode="bilinear", padding_mode="reflection", align_corners=True
        )[0, 0].double()
        total = warped.sum().clamp_min(1.0e-12)
        centroid = torch.stack(
            [(warped * xx).sum() / total, (warped * yy).sum() / total]
        )
        expected = _warp_landmarks(
            point.float(), angle, scale, tx, ty
        )[0, :2].double()
        error = torch.linalg.norm(centroid - expected).item()
        passed = error <= 1.0 / float(width)
        report["cases"][name] = {
            "centroid": [float(centroid[0]), float(centroid[1])],
            "expected": [float(expected[0]), float(expected[1])],
            "error_px": float(error * width),
            "passed": bool(passed),
        }
        if not passed:
            report["passed"] = False
    if not report["passed"]:
        raise AssertionError(f"affine image/point alignment failed: {report}")
    return report


def augment_batch_land5(
    images: torch.Tensor,
    coords: torch.Tensor,
    rng: random.Random,
    *,
    max_angle_deg: float = 8.0,
    max_scale_delta: float = 0.10,
    max_shift: float = 0.05,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Flip / affine / photometric augmentation with synchronised points.

    The horizontal flip is the critical gate: x -> 1-x *and* swap the eye
    pair (0<->1) and the mouth-corner pair (3<->4).  ``flip_landmarks_torch``
    implements exactly that permutation.  The affine warp uses the inverse
    matrix for ``grid_sample`` and the forward matrix for the points, so the
    5 landmarks stay on the same facial features.
    """
    batch = int(images.shape[0])
    device = images.device
    # --- horizontal flip + semantic pair swap --------------------------
    flip_mask = torch.rand(batch, device=device) < 0.5
    if bool(flip_mask.any()):
        flipped_images = torch.flip(images, dims=[3])
        images = torch.where(
            flip_mask[:, None, None, None], flipped_images, images
        )
        flipped_coords = flip_landmarks_torch(coords)
        coords = torch.where(flip_mask[:, None], flipped_coords, coords)

    # --- random affine (translation / scale / rotation) ----------------
    angle = torch.empty(batch, device=device).uniform_(
        -math.radians(max_angle_deg), math.radians(max_angle_deg)
    )
    scale = torch.empty(batch, device=device).uniform_(
        1.0 - max_scale_delta, 1.0 + max_scale_delta
    )
    tx = torch.empty(batch, device=device).uniform_(-max_shift, max_shift)
    ty = torch.empty(batch, device=device).uniform_(-max_shift, max_shift)
    theta = _affine_theta(angle, scale, tx, ty)
    grid = F.affine_grid(theta, images.shape, align_corners=True)
    images = F.grid_sample(
        images, grid, mode="bilinear", padding_mode="reflection", align_corners=True
    )
    coords = _warp_landmarks(coords, angle, scale, tx, ty).clamp(0.0, 1.0)

    # --- photometric ---------------------------------------------------
    mean = images.mean(dim=(1, 2, 3), keepdim=True)
    contrast = torch.empty((batch, 1, 1, 1), device=device).uniform_(0.85, 1.15)
    brightness = torch.empty((batch, 1, 1, 1), device=device).uniform_(-0.08, 0.08)
    images = ((images - mean) * contrast + mean + brightness).clamp(0.0, 1.0)
    if rng.random() < 0.30:
        images = F.avg_pool2d(images, kernel_size=3, stride=1, padding=1)
    if rng.random() < 0.30:
        images = (images + torch.randn_like(images) * 0.02).clamp(0.0, 1.0)
    return images, coords


@torch.no_grad()
def _collect_outputs(
    model, loader: DataLoader, device: torch.device, qat: bool
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    model.set_qat(qat)
    outputs: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []
    for images, coords in loader:
        images = images.to(device, non_blocking=True)
        outputs.append(model(images).detach().float().cpu())
        targets.append(coords.float().cpu())
    if not outputs:
        raise RuntimeError("empty validation loader")
    return torch.cat(outputs).numpy(), torch.cat(targets).numpy()


def _evaluate(
    model,
    loader: DataLoader,
    device: torch.device,
    wing_w: float,
    wing_epsilon: float,
    qat: bool,
) -> tuple[dict, float]:
    outputs, targets = _collect_outputs(model, loader, device, qat)
    metrics = summarize_land5(outputs, targets)
    loss = float(
        wing_loss(
            torch.from_numpy(outputs),
            torch.from_numpy(targets),
            w=wing_w,
            epsilon=wing_epsilon,
        ).item()
    )
    return metrics, loss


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
    flip_test = selftest_flip_swap()
    print(
        "[land5-real] flip self-test: permutation="
        f"{flip_test['permutation']} eyes={flip_test['eye_pairs']} "
        f"mouth={flip_test['mouth_pairs']} passed={flip_test['passed']}"
    )
    affine_test = selftest_affine_alignment()
    print(
        "[land5-real] affine self-test: "
        + " ".join(
            f"{name}={case['error_px']:.3f}px"
            for name, case in affine_test["cases"].items()
        )
        + f" passed={affine_test['passed']}"
    )
    train_dataset = Land5Dataset(
        "train", augment=False, cache_dir=args.cache_dir
    )
    val_dataset = Land5Dataset("val", augment=False, cache_dir=args.cache_dir)
    test_count = len(
        Land5Dataset("test", augment=False, cache_dir=args.cache_dir)
    )
    print(
        f"[land5-real] train={len(train_dataset)} val={len(val_dataset)} "
        f"test={test_count} cache={args.cache_dir}"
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
        batch_size=max(512, args.batch_size),
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
    )
    calibration_rng = random.Random(args.seed ^ 0x1A5D)
    calibration_indices = calibration_rng.sample(
        range(len(train_dataset)), min(128, len(train_dataset))
    )
    calibration_indices.sort()
    # Separate dataset object: this keeps the loader's dataset free of an
    # open memmap when Windows spawn pickles it for the workers.
    calibration_dataset = Land5Dataset(
        "train", augment=False, cache_dir=args.cache_dir
    )
    calibration_batches: list[torch.Tensor] = []
    for batch_start in range(0, len(calibration_indices), 64):
        indices = calibration_indices[batch_start : batch_start + 64]
        calibration_batches.append(
            torch.stack([calibration_dataset[index][0] for index in indices])
        )
    if not calibration_batches:
        raise RuntimeError("could not collect calibration batches")

    history: dict = {
        "dataset": {
            "train": len(train_dataset),
            "val": len(val_dataset),
            "test": test_count,
        },
        "cache": str(args.cache_dir),
        "flip_selftest": flip_test,
        "affine_selftest": affine_test,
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
        optimizer, T_max=max(1, args.epochs), eta_min=args.lr * 0.01
    )
    print(
        f"[land5-real] FP32 {args.epochs} epochs, batch={args.batch_size}, "
        f"lr={args.lr}, wing=({args.wing_w},{args.wing_epsilon})"
    )
    for epoch in range(1, args.epochs + 1):
        model.train()
        model.set_qat(False)
        total_loss = 0.0
        steps = 0
        for images, coords in train_loader:
            images = images.to(device, non_blocking=True)
            coords = coords.to(device, non_blocking=True)
            images, coords = augment_batch_land5(images, coords, rng)
            out = model(images)
            loss = wing_loss(
                out, coords, w=args.wing_w, epsilon=args.wing_epsilon
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach().item())
            steps += 1
        train_loss = total_loss / max(1, steps)
        metrics, val_loss = _evaluate(
            model,
            val_loader,
            device,
            args.wing_w,
            args.wing_epsilon,
            qat=False,
        )
        score = -float(metrics["nme_iod_percent_median"])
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
            "nme_iod_mean_percent": metrics["nme_iod_percent_mean"],
            "nme_iod_median_percent": metrics["nme_iod_percent_median"],
            "failure_rate_10_percent": metrics["failure_rate_10_percent"],
            "failure_rate_8_percent": metrics["failure_rate_8_percent"],
            "pixel_median": metrics["pixel_error_median"],
            "pixel_mean": metrics["pixel_error_mean"],
            "eye_median_px": metrics["eye_median_px"],
            "eye_mean_px": metrics["eye_mean_px"],
            "score": score,
        }
        history["fp32"].append(record)
        print(
            f"[land5-real][fp32 {epoch:02d}/{args.epochs}] "
            f"loss={train_loss:.5f} val={val_loss:.5f} "
            f"NME mean/med={metrics['nme_iod_percent_mean']:.3f}/"
            f"{metrics['nme_iod_percent_median']:.3f}% "
            f"FR10={metrics['failure_rate_10_percent']:.4f} "
            f"eye_med={metrics['eye_median_px']:.3f}px "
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
    print(f"[land5-real] folded BN; best FP32 epoch={best_epoch}")

    # ---- QAT -------------------------------------------------------------
    model.set_qat(True)
    qat_optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.qat_lr, weight_decay=args.weight_decay
    )
    qat_scheduler = CosineAnnealingLR(
        qat_optimizer, T_max=max(1, args.qat_epochs), eta_min=args.qat_lr * 0.01
    )
    best_qat_score = -math.inf
    best_qat_state = None
    best_qat_epoch = -1
    best_qat_metrics: dict | None = None
    print(
        f"[land5-real] QAT {args.qat_epochs} epochs, batch={args.batch_size}, "
        f"lr={args.qat_lr}"
    )
    for epoch in range(1, args.qat_epochs + 1):
        model.train()
        model.set_qat(True)
        total_loss = 0.0
        steps = 0
        for images, coords in train_loader:
            images = images.to(device, non_blocking=True)
            coords = coords.to(device, non_blocking=True)
            images, coords = augment_batch_land5(images, coords, rng)
            out = model(images)
            loss = wing_loss(
                out, coords, w=args.wing_w, epsilon=args.wing_epsilon
            )
            qat_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            qat_optimizer.step()
            total_loss += float(loss.detach().item())
            steps += 1
        train_loss = total_loss / max(1, steps)
        metrics, val_loss = _evaluate(
            model,
            val_loader,
            device,
            args.wing_w,
            args.wing_epsilon,
            qat=True,
        )
        score = -float(metrics["nme_iod_percent_median"])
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
            "nme_iod_mean_percent": metrics["nme_iod_percent_mean"],
            "nme_iod_median_percent": metrics["nme_iod_percent_median"],
            "failure_rate_10_percent": metrics["failure_rate_10_percent"],
            "failure_rate_8_percent": metrics["failure_rate_8_percent"],
            "pixel_median": metrics["pixel_error_median"],
            "pixel_mean": metrics["pixel_error_mean"],
            "eye_median_px": metrics["eye_median_px"],
            "eye_mean_px": metrics["eye_mean_px"],
            "score": score,
        }
        history["qat"].append(record)
        print(
            f"[land5-real][qat {epoch:02d}/{args.qat_epochs}] "
            f"loss={train_loss:.5f} val={val_loss:.5f} "
            f"NME mean/med={metrics['nme_iod_percent_mean']:.3f}/"
            f"{metrics['nme_iod_percent_median']:.3f}% "
            f"FR10={metrics['failure_rate_10_percent']:.4f} "
            f"eye_med={metrics['eye_median_px']:.3f}px "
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
    print(f"[land5-real] best QAT epoch={best_qat_epoch}")

    # ---- export + artifacts ---------------------------------------------
    output_path = args.output or (ARTIFACTS / "land5_real.z8ai")
    checkpoint_path = args.checkpoint or (ARTIFACTS / "land5_real.pt")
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
    size_bytes = output_path.stat().st_size
    if size_bytes > 45 * 1024:
        raise RuntimeError(f"land5_real.z8ai size {size_bytes} exceeds 45 KB")
    elapsed = time.time() - start
    history["wall_s"] = elapsed
    history["export"] = export_report
    history["artifact"] = {
        "z8ai": str(output_path),
        "checkpoint": str(checkpoint_path),
        "bytes": size_bytes,
        "macs": export_report["macs"],
        "params": count_params(model),
        "scratch_bytes": export_report["scratch_bytes"],
        "sha256": export_report["sha256"],
    }
    payload = {
        "model_state": model.state_dict(),
        "model": "land5",
        "kind": spec.kind,
        "bn_folded": True,
        "args": history["args"],
        "history": history,
        "export": export_report,
    }
    torch.save(payload, checkpoint_path)
    history_path = ARTIFACTS / "land5_real_history.json"
    history_path.write_text(
        json.dumps(history, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"[land5-real] wrote {output_path} ({size_bytes} B), "
        f"{checkpoint_path}, {history_path} in {elapsed:.1f}s"
    )
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    parser.add_argument("--data", type=pathlib.Path, default=None, help="WFLW root")
    parser.add_argument(
        "--real",
        action="store_true",
        help="train on the prepared selftrain/datasets LAND5 manifests (Stage 3b)",
    )
    parser.add_argument(
        "--cache-dir",
        type=pathlib.Path,
        default=DATASETS / "land5_cache",
        help="48x48 memmap cache built by selftrain/tools/cache_land5.py",
    )
    parser.add_argument("--wing-w", type=float, default=0.05)
    parser.add_argument("--wing-epsilon", type=float, default=0.01)
    parser.set_defaults(
        epochs=25,
        qat_epochs=6,
        batch_size=256,
        lr=3.0e-3,
        qat_lr=3.0e-4,
        workers=8,
    )
    args = parser.parse_args(argv)
    if args.real and args.smoke:
        parser.error("--real and --smoke are mutually exclusive")

    seed_everything(args.seed)
    start = time.time()
    device = resolve_device(args.device)
    model = build_model("land5").to(device)
    print_model_header("land5", model, device)

    if args.real:
        return _run_real(args, parser, device, model, MODEL_SPECS["land5"], start)

    if args.smoke:
        batches = make_smoke_batches("land5", device=device, batch_size=8, num_batches=4)
        calibration = [batch[0] for batch in batches[:2]]
        fp32_steps = 20
        qat_steps = 8
    else:
        if args.data is None:
            parser.error("--data is required unless --smoke is used")
        dataset = WFLWLand5Dataset(args.data, train=True)
        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.workers,
            pin_memory=device.type == "cuda",
            drop_last=True,
        )
        print(f"[land5] WFLW samples={len(dataset)} batches/epoch={len(loader)}")
        calibration = collect_calibration(loader, args.calib_batches)
        fp32_steps = None
        qat_steps = None

    optimizer = make_optimizer(model.parameters(), args.lr, args.weight_decay)
    if args.smoke:
        loss = train_batches(
            model,
            batches,
            optimizer,
            land_loss,
            device,
            steps=fp32_steps,
            qat=False,
            label="land5/fp32",
        )
        print(f"[land5] FP32 smoke loss={loss:.5f}")
    else:
        for epoch in range(args.epochs):
            loss = train_batches(
                model,
                loader,
                optimizer,
                land_loss,
                device,
                steps=None,
                qat=False,
                log_every=args.log_every,
                label=f"land5/fp32/{epoch}",
            )
            print(f"[land5] epoch {epoch + 1}/{args.epochs} fp32 loss={loss:.5f}")

    model.fold_bn()
    print("[land5] BatchNorm folded into conv")
    optimizer = make_optimizer(model.parameters(), args.qat_lr, args.weight_decay)
    if args.smoke:
        loss = train_batches(
            model,
            batches,
            optimizer,
            land_loss,
            device,
            steps=qat_steps,
            qat=True,
            label="land5/qat",
        )
        print(f"[land5] QAT smoke loss={loss:.5f}")
    else:
        for epoch in range(args.qat_epochs):
            loss = train_batches(
                model,
                loader,
                optimizer,
                land_loss,
                device,
                steps=None,
                qat=True,
                log_every=args.log_every,
                label=f"land5/qat/{epoch}",
            )
            print(f"[land5] epoch {epoch + 1}/{args.qat_epochs} QAT loss={loss:.5f}")

    model.set_qat(False)
    default_out, default_ckpt, _ = default_paths("land5", args.smoke)
    output = args.output or default_out
    checkpoint = args.checkpoint or default_ckpt
    report = finish(
        model,
        "land5",
        calibration,
        output,
        checkpoint,
        args,
        start_time=start,
        extra={"smoke": args.smoke},
    )
    if args.smoke and report["elapsed_s"] > 15.0:
        print(
            f"[land5] WARNING: smoke wall time {report['elapsed_s']:.2f}s exceeds 15s"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
