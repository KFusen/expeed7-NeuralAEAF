"""Train FaceVipDualNet (FACE_VIP_DUAL) with ArcFace + 5-point refinement.

Real data: --data points at a WebFace / LFW-WebFace identity-folder corpus.
Optional --landmarks points at WFLW and jointly supervises the 5-point head.
The ArcFace classifier is a training-only module and is not exported; the
exported model is a single 138-D concatenated LINEAR head (128 embedding +
10 landmark values).
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import math
import pathlib
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from selftrain.train.bird_metrics import auroc  # noqa: E402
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
from selftrain.train.data import WebFaceDataset, WFLWLand5Dataset  # noqa: E402
from selftrain.train.export_z8ai import _load_checkpoint, export_model  # noqa: E402
from selftrain.train.land5_metrics import (  # noqa: E402
    selftest_flip_swap,
    summarize_land5,
)
from selftrain.train.models import (  # noqa: E402
    MODEL_SPECS,
    build_model,
    count_macs,
    count_params,
)
from selftrain.train.real_datasets import (  # noqa: E402
    DATASETS,
    FaceIdentityDataset,
    Land5Dataset,
)
from selftrain.train.smoke import make_smoke_batches  # noqa: E402
from selftrain.train.train_land5 import (  # noqa: E402
    augment_batch_land5,
    selftest_affine_alignment,
    wing_loss,
)


class ArcMarginProduct(nn.Module):
    """Training-only additive angular margin classifier (ArcFace)."""

    def __init__(
        self, in_features: int, num_classes: int, scale: float = 30.0, margin: float = 0.3
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_classes, in_features))
        nn.init.xavier_uniform_(self.weight)
        self.scale = float(scale)
        self.margin = float(margin)

    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        cosine = F.linear(
            F.normalize(features, dim=1), F.normalize(self.weight, dim=1)
        )
        cosine = cosine.clamp(-1.0 + 1.0e-7, 1.0 - 1.0e-7)
        theta = torch.acos(cosine)
        target = torch.cos(theta + self.margin)
        one_hot = F.one_hot(labels, num_classes=self.weight.shape[0]).to(cosine.dtype)
        logits = cosine * (1.0 - one_hot) + target * one_hot
        return logits * self.scale


class CosMarginProduct(nn.Module):
    """Training-only cosine-margin classifier (CosFace).

    ``logits = s * (cos - m * one_hot)``.  The additive cosine margin is
    easier to optimise than ArcFace's acos form for a compact backbone and
    tends to generalise better to unseen identities.
    """

    def __init__(
        self, in_features: int, num_classes: int, scale: float = 24.0, margin: float = 0.30
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_classes, in_features))
        nn.init.xavier_uniform_(self.weight)
        self.scale = float(scale)
        self.margin = float(margin)

    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        cosine = F.linear(
            F.normalize(features, dim=1), F.normalize(self.weight, dim=1)
        )
        one_hot = F.one_hot(labels, num_classes=self.weight.shape[0]).to(cosine.dtype)
        logits = cosine - one_hot * self.margin
        return logits * self.scale


def _split_output(out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return out[:, :128], out[:, 128:]


def face_loss_factory(arc: ArcMarginProduct, land_weight: float = 2.0):
    def loss_fn(model, batch) -> torch.Tensor:
        x, (labels, landmarks) = batch
        out = model(x)
        embedding, landmark_pred = _split_output(out)
        loss_arc = F.cross_entropy(arc(embedding, labels), labels)
        loss_lm = F.smooth_l1_loss(landmark_pred, landmarks, beta=0.02)
        return loss_arc + land_weight * loss_lm

    return loss_fn


def arc_only_loss_factory(arc: ArcMarginProduct):
    def loss_fn(model, batch) -> torch.Tensor:
        x, labels = batch
        out = model(x)
        embedding, _ = _split_output(out)
        return F.cross_entropy(arc(embedding, labels), labels)

    return loss_fn


def landmark_loss(model, batch) -> torch.Tensor:
    x, coords = batch
    out = model(x)
    _, landmark_pred = _split_output(out)
    return F.smooth_l1_loss(landmark_pred, coords, beta=0.02)


# ---------------------------------------------------------------------------
# Real-data joint identity + landmark training path (Stage 3c)
# ---------------------------------------------------------------------------


def augment_identity_batch(
    images: torch.Tensor, rng: random.Random
) -> torch.Tensor:
    """Flip / scale-translate / colour / blur augmentation for identity crops."""
    batch = int(images.shape[0])
    device = images.device
    flip_mask = torch.rand(batch, device=device) < 0.5
    images = torch.where(
        flip_mask[:, None, None, None], torch.flip(images, dims=[3]), images
    )
    # Small scale/translation jitter, in the [-1,1] grid coordinate system.
    scale = torch.empty(batch, device=device).uniform_(0.92, 1.08)
    tx = torch.empty(batch, device=device).uniform_(-0.06, 0.06)
    ty = torch.empty(batch, device=device).uniform_(-0.06, 0.06)
    theta = torch.zeros((batch, 2, 3), device=device)
    theta[:, 0, 0] = 1.0 / scale
    theta[:, 1, 1] = 1.0 / scale
    theta[:, 0, 2] = -tx / scale
    theta[:, 1, 2] = -ty / scale
    grid = F.affine_grid(theta, images.shape, align_corners=True)
    images = F.grid_sample(
        images, grid, mode="bilinear", padding_mode="reflection", align_corners=True
    )
    # Colour jitter and occasional grayscale (LFW has very different capture
    # conditions from CelebA portraits).
    gain = torch.empty((batch, 3, 1, 1), device=device).uniform_(0.90, 1.10)
    images = images * gain
    gray_mask = torch.rand(batch, device=device) < 0.20
    gray = images.mean(dim=1, keepdim=True).expand_as(images)
    images = torch.where(gray_mask[:, None, None, None], gray, images)
    mean = images.mean(dim=(1, 2, 3), keepdim=True)
    contrast = torch.empty((batch, 1, 1, 1), device=device).uniform_(0.85, 1.15)
    brightness = torch.empty((batch, 1, 1, 1), device=device).uniform_(-0.10, 0.10)
    images = ((images - mean) * contrast + mean + brightness).clamp(0.0, 1.0)
    if rng.random() < 0.30:
        images = F.avg_pool2d(images, kernel_size=3, stride=1, padding=1)
    if rng.random() < 0.30:
        images = (images + torch.randn_like(images) * 0.02).clamp(0.0, 1.0)
    return images


@torch.no_grad()
def _collect_embeddings(
    model, loader: DataLoader, device: torch.device, qat: bool
) -> torch.Tensor:
    model.eval()
    model.set_qat(qat)
    chunks: list[torch.Tensor] = []
    for images, _labels in loader:
        outputs = model(images.to(device, non_blocking=True))
        chunks.append(outputs[:, :128].detach().float().cpu())
    if not chunks:
        raise RuntimeError("empty identity validation loader")
    return F.normalize(torch.cat(chunks), dim=1)


def _build_val_pairs(
    dataset: FaceIdentityDataset,
    *,
    n_pairs: int = 2500,
    seed: int = 0xFA11,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    by_identity: dict[int, list[int]] = {}
    for index, row in enumerate(dataset.rows):
        by_identity.setdefault(int(row["identity"]), []).append(index)
    identities = sorted(by_identity)
    eligible = [identity for identity in identities if len(by_identity[identity]) >= 2]
    if len(eligible) < 2:
        raise RuntimeError("not enough identities for validation pairs")
    rng = random.Random(seed)
    same: list[tuple[int, int]] = []
    seen_same: set[tuple[int, int]] = set()
    tries = 0
    while len(same) < n_pairs and tries < n_pairs * 50:
        tries += 1
        identity = rng.choice(eligible)
        first, second = rng.sample(by_identity[identity], 2)
        key = (min(first, second), max(first, second))
        if key not in seen_same:
            seen_same.add(key)
            same.append(key)
    different: list[tuple[int, int]] = []
    seen_diff: set[tuple[int, int]] = set()
    tries = 0
    while len(different) < n_pairs and tries < n_pairs * 50:
        tries += 1
        identity_a, identity_b = rng.sample(identities, 2)
        first = rng.choice(by_identity[identity_a])
        second = rng.choice(by_identity[identity_b])
        key = (min(first, second), max(first, second))
        if key not in seen_diff:
            seen_diff.add(key)
            different.append(key)
    first_index = np.asarray([pair[0] for pair in same + different], dtype=np.int64)
    second_index = np.asarray([pair[1] for pair in same + different], dtype=np.int64)
    labels = np.asarray([1.0] * len(same) + [0.0] * len(different), dtype=np.float64)
    return first_index, second_index, labels, {
        "pairs": int(labels.size),
        "same_pairs": len(same),
        "diff_pairs": len(different),
        "identities": len(identities),
    }


def _face_val_auroc(
    model,
    loader: DataLoader,
    device: torch.device,
    qat: bool,
    pairs: tuple[np.ndarray, np.ndarray, np.ndarray, dict],
) -> tuple[float, dict]:
    embeddings = _collect_embeddings(model, loader, device, qat)
    first, second, labels, stats = pairs
    scores = (
        (embeddings[first] * embeddings[second]).sum(dim=1).numpy()
    )
    auc = float(auroc(labels, scores))
    return auc, {
        **stats,
        "mean_same_similarity": float(np.mean(scores[labels > 0.5])),
        "mean_diff_similarity": float(np.mean(scores[labels < 0.5])),
    }


@torch.no_grad()
def _land5_val_metrics(
    model, loader: DataLoader, device: torch.device, qat: bool
) -> dict:
    model.eval()
    model.set_qat(qat)
    predictions: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []
    for images, coords in loader:
        outputs = model(images.to(device, non_blocking=True))
        predictions.append(outputs[:, 128:].detach().float().cpu())
        targets.append(coords.float().cpu())
    if not predictions:
        raise RuntimeError("empty landmark validation loader")
    return summarize_land5(
        torch.cat(predictions).numpy(),
        torch.cat(targets).numpy(),
        width=64,
        height=64,
    )


def _evaluate_joint(
    model,
    id_loader: DataLoader,
    lm_loader: DataLoader,
    device: torch.device,
    pairs: tuple[np.ndarray, np.ndarray, np.ndarray, dict],
    qat: bool,
) -> tuple[dict, float]:
    face_auroc, face_stats = _face_val_auroc(
        model, id_loader, device, qat, pairs
    )
    land5 = _land5_val_metrics(model, lm_loader, device, qat)
    score = face_auroc - 0.005 * float(land5["nme_iod_percent_median"])
    return {
        "face_val_auroc": face_auroc,
        "face_val_pairs": face_stats,
        "land5_val": land5,
        "score": score,
    }, score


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
    if args.init_checkpoint:
        print(f"[face-real] initialising from {args.init_checkpoint}")
        model, _init_payload = _load_checkpoint(
            pathlib.Path(args.init_checkpoint), "face_vip"
        )
        model.to(device)
    flip_test = selftest_flip_swap()
    affine_test = selftest_affine_alignment()
    print(
        "[face-real] flip self-test passed="
        f"{flip_test['passed']} permutation={flip_test['permutation']}"
    )
    print(
        "[face-real] affine self-test passed="
        f"{affine_test['passed']} "
        + " ".join(
            f"{name}={case['error_px']:.3f}px"
            for name, case in affine_test["cases"].items()
        )
    )
    train_manifest = (
        DATASETS / "manifests" / "face_reid_train_dual.jsonl"
        if args.face_dual
        else None
    )
    face_train = FaceIdentityDataset(
        "train",
        augment=False,
        cache_dir=args.face_cache,
        manifest_path=train_manifest,
    )
    face_val = FaceIdentityDataset(
        "val", augment=False, cache_dir=args.face_val_cache
    )
    land5_train = Land5Dataset(
        "train", out_w=64, out_h=64, augment=False, cache_dir=args.land5_cache
    )
    land5_val = Land5Dataset(
        "val", out_w=64, out_h=64, augment=False, cache_dir=args.land5_cache
    )
    print(
        f"[face-real] identity train={len(face_train)} "
        f"({len(face_train.identities)} ids) val={len(face_val)} "
        f"({len(face_val.identities)} ids); landmark train={len(land5_train)} "
        f"val={len(land5_val)}"
    )
    id_loader = DataLoader(
        face_train,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        drop_last=True,
        persistent_workers=args.workers > 0,
    )
    lm_loader = DataLoader(
        land5_train,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        drop_last=True,
        persistent_workers=args.workers > 0,
    )
    id_val_loader = DataLoader(
        face_val,
        batch_size=256,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
    )
    lm_val_loader = DataLoader(
        land5_val,
        batch_size=512,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
    )
    val_pairs = _build_val_pairs(face_val)
    print(
        f"[face-real] val pairs={val_pairs[3]['pairs']} "
        f"(same={val_pairs[3]['same_pairs']}, diff={val_pairs[3]['diff_pairs']})"
    )

    calibration_rng = random.Random(args.seed ^ 0x3C3C)
    calibration_face = FaceIdentityDataset(
        "train",
        augment=False,
        cache_dir=args.face_cache,
        manifest_path=train_manifest,
    )
    calibration_land = Land5Dataset(
        "train", out_w=64, out_h=64, augment=False, cache_dir=args.land5_cache
    )
    face_indices = calibration_rng.sample(
        range(len(calibration_face)), min(64, len(calibration_face))
    )
    land_indices = calibration_rng.sample(
        range(len(calibration_land)), min(64, len(calibration_land))
    )
    calibration_batches = [
        torch.cat(
            [
                torch.stack(
                    [calibration_face[index][0] for index in face_indices]
                ),
                torch.stack(
                    [calibration_land[index][0] for index in land_indices]
                ),
            ],
            dim=0,
        )
    ]

    num_classes = len(face_train.identities)
    arc = ArcMarginProduct(
        128,
        num_classes,
        scale=args.real_arc_scale,
        margin=args.real_arc_margin,
    ).to(device)
    history: dict = {
        "dataset": {
            "identity_train": len(face_train),
            "identity_val": len(face_val),
            "identity_train_classes": num_classes,
            "identity_val_classes": len(face_val.identities),
            "landmark_train": len(land5_train),
            "landmark_val": len(land5_val),
        },
        "args": {
            key: (str(value) if isinstance(value, pathlib.Path) else value)
            for key, value in vars(args).items()
        },
        "flip_selftest": flip_test,
        "affine_selftest": affine_test,
        "val_pairs": val_pairs[3],
        "fp32": [],
        "qat": [],
    }
    rng = random.Random(args.seed)
    best_score = -math.inf
    best_state = None
    best_epoch = -1
    best_metrics: dict | None = None

    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(arc.parameters()),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs), eta_min=args.lr * 0.01
    )
    print(
        f"[face-real] FP32 {args.epochs} epochs, id/lm batch={args.batch_size}, "
        f"steps/epoch={args.steps_per_epoch}, lr={args.lr}, "
        f"arc=({args.real_arc_scale},{args.real_arc_margin}), "
        f"land_weight={args.land_weight}"
    )
    for epoch in range(1, args.epochs + 1):
        model.train()
        model.set_qat(False)
        arc.train()
        id_iterator = itertools.cycle(id_loader)
        lm_iterator = itertools.cycle(lm_loader)
        total_identity = 0.0
        total_landmark = 0.0
        steps = 0
        for _ in range(args.steps_per_epoch):
            id_images, id_labels = next(id_iterator)
            lm_images, lm_coords = next(lm_iterator)
            id_images = id_images.to(device, non_blocking=True)
            id_labels = id_labels.to(device, non_blocking=True)
            lm_images = lm_images.to(device, non_blocking=True)
            lm_coords = lm_coords.to(device, non_blocking=True)
            id_images = augment_identity_batch(id_images, rng)
            lm_images, lm_coords = augment_batch_land5(
                lm_images, lm_coords, rng
            )
            images = torch.cat([id_images, lm_images], dim=0)
            outputs = model(images)
            id_count = int(id_images.shape[0])
            embeddings = outputs[:id_count, :128]
            landmarks = outputs[id_count:, 128:]
            loss_identity = F.cross_entropy(
                arc(embeddings, id_labels), id_labels
            )
            loss_landmark = wing_loss(
                landmarks,
                lm_coords,
                w=args.wing_w,
                epsilon=args.wing_epsilon,
            )
            loss = loss_identity + args.land_weight * loss_landmark
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_identity += float(loss_identity.detach().item())
            total_landmark += float(loss_landmark.detach().item())
            steps += 1
        metrics, score = _evaluate_joint(
            model,
            id_val_loader,
            lm_val_loader,
            device,
            val_pairs,
            qat=False,
        )
        if score > best_score:
            best_score = score
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            best_metrics = metrics
        scheduler.step()
        record = {
            "epoch": epoch,
            "train_identity_loss": total_identity / max(1, steps),
            "train_landmark_loss": total_landmark / max(1, steps),
            "face_val_auroc": metrics["face_val_auroc"],
            "land5_val_nme_mean": metrics["land5_val"]["nme_iod_percent_mean"],
            "land5_val_nme_median": metrics["land5_val"][
                "nme_iod_percent_median"
            ],
            "land5_val_eye_median_px": metrics["land5_val"]["eye_median_px"],
            "score": score,
        }
        history["fp32"].append(record)
        print(
            f"[face-real][fp32 {epoch:02d}/{args.epochs}] "
            f"id={record['train_identity_loss']:.4f} "
            f"lm={record['train_landmark_loss']:.5f} "
            f"val_auc={metrics['face_val_auroc']:.5f} "
            f"lm_nme_med={record['land5_val_nme_median']:.3f}% "
            f"eye_med={record['land5_val_eye_median_px']:.3f}px "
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
    print(f"[face-real] folded BN; best FP32 epoch={best_epoch}")

    # ---- QAT -------------------------------------------------------------
    model.set_qat(True)
    qat_optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(arc.parameters()),
        lr=args.qat_lr,
        weight_decay=args.weight_decay,
    )
    qat_scheduler = CosineAnnealingLR(
        qat_optimizer, T_max=max(1, args.qat_epochs), eta_min=args.qat_lr * 0.01
    )
    best_qat_score = -math.inf
    best_qat_state = None
    best_qat_epoch = -1
    best_qat_metrics: dict | None = None
    print(
        f"[face-real] QAT {args.qat_epochs} epochs, lr={args.qat_lr}"
    )
    for epoch in range(1, args.qat_epochs + 1):
        model.train()
        model.set_qat(True)
        arc.train()
        id_iterator = itertools.cycle(id_loader)
        lm_iterator = itertools.cycle(lm_loader)
        total_identity = 0.0
        total_landmark = 0.0
        steps = 0
        for _ in range(args.steps_per_epoch):
            id_images, id_labels = next(id_iterator)
            lm_images, lm_coords = next(lm_iterator)
            id_images = id_images.to(device, non_blocking=True)
            id_labels = id_labels.to(device, non_blocking=True)
            lm_images = lm_images.to(device, non_blocking=True)
            lm_coords = lm_coords.to(device, non_blocking=True)
            id_images = augment_identity_batch(id_images, rng)
            lm_images, lm_coords = augment_batch_land5(
                lm_images, lm_coords, rng
            )
            images = torch.cat([id_images, lm_images], dim=0)
            outputs = model(images)
            id_count = int(id_images.shape[0])
            embeddings = outputs[:id_count, :128]
            landmarks = outputs[id_count:, 128:]
            loss_identity = F.cross_entropy(
                arc(embeddings, id_labels), id_labels
            )
            loss_landmark = wing_loss(
                landmarks,
                lm_coords,
                w=args.wing_w,
                epsilon=args.wing_epsilon,
            )
            loss = loss_identity + args.land_weight * loss_landmark
            qat_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            qat_optimizer.step()
            total_identity += float(loss_identity.detach().item())
            total_landmark += float(loss_landmark.detach().item())
            steps += 1
        metrics, score = _evaluate_joint(
            model,
            id_val_loader,
            lm_val_loader,
            device,
            val_pairs,
            qat=True,
        )
        if score > best_qat_score:
            best_qat_score = score
            best_qat_state = copy.deepcopy(model.state_dict())
            best_qat_epoch = epoch
            best_qat_metrics = metrics
        qat_scheduler.step()
        record = {
            "epoch": epoch,
            "train_identity_loss": total_identity / max(1, steps),
            "train_landmark_loss": total_landmark / max(1, steps),
            "face_val_auroc": metrics["face_val_auroc"],
            "land5_val_nme_mean": metrics["land5_val"]["nme_iod_percent_mean"],
            "land5_val_nme_median": metrics["land5_val"][
                "nme_iod_percent_median"
            ],
            "land5_val_eye_median_px": metrics["land5_val"]["eye_median_px"],
            "score": score,
        }
        history["qat"].append(record)
        print(
            f"[face-real][qat {epoch:02d}/{args.qat_epochs}] "
            f"id={record['train_identity_loss']:.4f} "
            f"lm={record['train_landmark_loss']:.5f} "
            f"val_auc={metrics['face_val_auroc']:.5f} "
            f"lm_nme_med={record['land5_val_nme_median']:.3f}% "
            f"eye_med={record['land5_val_eye_median_px']:.3f}px "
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
    print(f"[face-real] best QAT epoch={best_qat_epoch}")

    # ---- export + artifacts ---------------------------------------------
    output_path = args.output or (ARTIFACTS / "face_vip_dual_real.z8ai")
    checkpoint_path = args.checkpoint or (ARTIFACTS / "face_vip_dual_real.pt")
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
    if size_bytes > 220 * 1024:
        raise RuntimeError(
            f"face_vip_dual_real.z8ai size {size_bytes} exceeds 220 KB"
        )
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
        "model": "face_vip",
        "kind": spec.kind,
        "bn_folded": True,
        "args": history["args"],
        "history": history,
        "export": export_report,
    }
    torch.save(payload, checkpoint_path)
    history_path = ARTIFACTS / "face_vip_dual_real_history.json"
    history_path.write_text(
        json.dumps(history, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"[face-real] wrote {output_path} ({size_bytes} B), "
        f"{checkpoint_path}, {history_path} in {elapsed:.1f}s"
    )
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    parser.add_argument("--data", type=pathlib.Path, default=None, help="WebFace root")
    parser.add_argument(
        "--landmarks", type=pathlib.Path, default=None, help="optional WFLW root"
    )
    parser.add_argument("--arc-scale", type=float, default=30.0)
    parser.add_argument("--arc-margin", type=float, default=0.3)
    parser.add_argument(
        "--real",
        action="store_true",
        help="joint identity + landmark training on the Stage-2 real manifests",
    )
    parser.add_argument(
        "--face-cache",
        type=pathlib.Path,
        default=DATASETS / "face_cache_64_canonical",
    )
    parser.add_argument(
        "--face-val-cache",
        type=pathlib.Path,
        default=DATASETS / "face_cache_64_canonical",
    )
    parser.add_argument(
        "--face-dual",
        action="store_true",
        help="use raw + LAND5-canonical dual-view training cache",
    )
    parser.add_argument(
        "--land5-cache",
        type=pathlib.Path,
        default=DATASETS / "land5_cache_64",
    )
    parser.add_argument("--init-checkpoint", type=pathlib.Path, default=None)
    parser.add_argument("--steps-per-epoch", type=int, default=300)
    parser.add_argument("--land-weight", type=float, default=5.0)
    parser.add_argument("--wing-w", type=float, default=0.05)
    parser.add_argument("--wing-epsilon", type=float, default=0.01)
    parser.add_argument("--real-arc-scale", type=float, default=28.0)
    parser.add_argument("--real-arc-margin", type=float, default=0.35)
    parser.set_defaults(
        epochs=40,
        qat_epochs=7,
        batch_size=256,
        lr=2.0e-3,
        qat_lr=3.0e-4,
        workers=6,
    )
    args = parser.parse_args(argv)
    if args.real and args.smoke:
        parser.error("--real and --smoke are mutually exclusive")

    seed_everything(args.seed)
    start = time.time()
    device = resolve_device(args.device)
    model = build_model("face_vip").to(device)
    print_model_header("face_vip", model, device)

    if args.real:
        return _run_real(
            args, parser, device, model, MODEL_SPECS["face_vip"], start
        )

    land_loader = None
    if args.smoke:
        batches = make_smoke_batches(
            "face_vip", device=device, batch_size=8, num_batches=4
        )
        calibration = [batch[0] for batch in batches[:2]]
        num_classes = 8
        fp32_steps = 18
        qat_steps = 8
        loss_fn = None
    else:
        if args.data is None:
            parser.error("--data is required unless --smoke is used")
        dataset = WebFaceDataset(args.data, train=True)
        num_classes = len(dataset.classes)
        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.workers,
            pin_memory=device.type == "cuda",
            drop_last=True,
        )
        print(
            f"[face_vip] WebFace identities={num_classes} samples={len(dataset)} "
            f"batches/epoch={len(loader)}"
        )
        calibration = collect_calibration(loader, args.calib_batches)
        if args.landmarks is not None:
            land_dataset = WFLWLand5Dataset(
                args.landmarks, train=True, out_w=64, out_h=64
            )
            land_loader = DataLoader(
                land_dataset,
                batch_size=args.batch_size,
                shuffle=True,
                num_workers=args.workers,
                pin_memory=device.type == "cuda",
                drop_last=True,
            )
            print(f"[face_vip] joint WFLW samples={len(land_dataset)}")
        else:
            print(
                "[face_vip] warning: no --landmarks; only the 128-D embedding "
                "head is supervised (5-point head stays at initialisation)"
            )
        fp32_steps = None
        qat_steps = None
        loss_fn = None

    arc = ArcMarginProduct(
        128, num_classes, scale=args.arc_scale, margin=args.arc_margin
    ).to(device)
    if args.smoke:
        smoke_loss = face_loss_factory(arc)
        loss_fn = smoke_loss
    else:
        # The real WebFace loader is embedding-only; WFLW batches (if any)
        # supervise the landmark head in the alternating loop below.
        loss_fn = arc_only_loss_factory(arc)

    params = list(model.parameters()) + list(arc.parameters())
    optimizer = make_optimizer(params, args.lr, args.weight_decay)
    if args.smoke:
        loss = train_batches(
            model,
            batches,
            optimizer,
            loss_fn,
            device,
            steps=fp32_steps,
            qat=False,
            label="face/fp32",
        )
        print(f"[face_vip] FP32 smoke loss={loss:.5f}")
    else:
        for epoch in range(args.epochs):
            loss = train_batches(
                model,
                loader,
                optimizer,
                loss_fn,
                device,
                steps=None,
                qat=False,
                log_every=args.log_every,
                label=f"face/fp32/{epoch}",
            )
            land_loss = None
            if land_loader is not None:
                land_loss = train_batches(
                    model,
                    land_loader,
                    optimizer,
                    landmark_loss,
                    device,
                    steps=None,
                    qat=False,
                    log_every=args.log_every,
                    label=f"face/land/{epoch}",
                )
            suffix = "" if land_loss is None else f" landmark_loss={land_loss:.5f}"
            print(
                f"[face_vip] epoch {epoch + 1}/{args.epochs} "
                f"arc_loss={loss:.5f}{suffix}"
            )

    model.fold_bn()
    print("[face_vip] BatchNorm folded into conv")
    params = list(model.parameters()) + list(arc.parameters())
    optimizer = make_optimizer(params, args.qat_lr, args.weight_decay)
    if args.smoke:
        loss = train_batches(
            model,
            batches,
            optimizer,
            loss_fn,
            device,
            steps=qat_steps,
            qat=True,
            label="face/qat",
        )
        print(f"[face_vip] QAT smoke loss={loss:.5f}")
    else:
        for epoch in range(args.qat_epochs):
            loss = train_batches(
                model,
                loader,
                optimizer,
                loss_fn,
                device,
                steps=None,
                qat=True,
                log_every=args.log_every,
                label=f"face/qat/{epoch}",
            )
            land_loss = None
            if land_loader is not None:
                land_loss = train_batches(
                    model,
                    land_loader,
                    optimizer,
                    landmark_loss,
                    device,
                    steps=None,
                    qat=True,
                    log_every=args.log_every,
                    label=f"face/qatland/{epoch}",
                )
            suffix = "" if land_loss is None else f" landmark_loss={land_loss:.5f}"
            print(
                f"[face_vip] epoch {epoch + 1}/{args.qat_epochs} "
                f"QAT loss={loss:.5f}{suffix}"
            )

    model.set_qat(False)
    default_out, default_ckpt, _ = default_paths("face_vip_dual", args.smoke)
    output = args.output or default_out
    checkpoint = args.checkpoint or default_ckpt
    report = finish(
        model,
        "face_vip",
        calibration,
        output,
        checkpoint,
        args,
        start_time=start,
        extra={"smoke": args.smoke, "num_classes": num_classes},
    )
    if args.smoke and report["elapsed_s"] > 15.0:
        print(
            f"[face_vip] WARNING: smoke wall time {report['elapsed_s']:.2f}s exceeds 15s"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
