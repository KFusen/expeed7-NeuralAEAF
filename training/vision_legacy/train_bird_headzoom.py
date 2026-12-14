#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Train BIRD_REFINE v2 (bird-head-zoom 96x64) with SimCC dual heads.

Step-1B upgraded trainer:

* hybrid standard-3x3 stem + 1x1 ReLU6 neck + GDConv(8x12) + SimCC 48x32
* RAM-cached train positives (2.2x head-box tile) and all hard negatives
* realistic photometric augmentation (mild blur/branch, no 8 px smear)
* FP32 110 epochs + QAT 15 epochs, select on AUROC - 0.01 * median_px
* deterministic 512-sample stratified calibration and Z8AI export

Legacy ``train_bird.py`` / ``BirdRefineNet`` are untouched.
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
import zlib
from typing import Iterator, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Sampler

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from selftrain.train.bird_head_dataset import (  # noqa: E402
    BIRD_HEAD_ROOT,
    BirdHeadZoomDataset,
    apply_branch_occlusion,
    collate_bird_head,
    crop_resize,
    jitter_crop_box,
    load_rgb,
    make_crop_box,
    resolve_path,
    to_tensor,
)
from selftrain.train.bird_metrics import (  # noqa: E402
    auroc,
    binary_metrics,
    fpr_at_recall,
    sigmoid,
)
from selftrain.train.common import (  # noqa: E402
    ARTIFACTS,
    print_model_header,
    resolve_device,
    seed_everything,
)
from selftrain.train.export_z8ai import export_model  # noqa: E402
from selftrain.train.models import (  # noqa: E402
    MODEL_SPECS,
    build_model,
    count_macs,
    count_params,
)
from selftrain.train.simcc import (  # noqa: E402
    BINS_X,
    BINS_Y,
    decode_float,
    simcc_ce,
    simcc_expectation,
)

MODEL_KEY = "bird_headzoom"
SOURCE_ORDER = ("v2_fp_mine", "cub_nonhead_body_branch", "coco_nonbird")
NEGATIVE_MIX = {"v2_fp_mine": 0.50, "cub_nonhead_body_branch": 0.25, "coco_nonbird": 0.25}
POS_TILE_FACTOR = 2.2
POS_TILE_MAX_W = 160
OUT_W, OUT_H = 96, 64


def log(message: str) -> None:
    print(message, flush=True)


# ---------------------------------------------------------------------------
# SimCC loss / decoding
# ---------------------------------------------------------------------------


def bird_simcc_loss(
    outputs: torch.Tensor,
    target: torch.Tensor,
    *,
    simcc_weight: float = 1.0,
    aux_weight: float = 2.0,
    vis_weight: float = 0.3,
) -> tuple[torch.Tensor, dict[str, float]]:
    bird_logit = outputs[:, 0]
    vis_logit = outputs[:, 1]
    x_logits = outputs[:, 2 : 2 + BINS_X]
    y_logits = outputs[:, 2 + BINS_X : 2 + BINS_X + BINS_Y]
    loss_bird = F.binary_cross_entropy_with_logits(bird_logit, target[:, 0])
    positive = target[:, 0] > 0.5
    visibility = F.binary_cross_entropy_with_logits(
        vis_logit, target[:, 1], reduction="none"
    )
    loss_vis = (visibility * positive).sum() / positive.sum().clamp_min(1.0)
    mask = positive & (target[:, 1] > 0.5)
    loss_simcc = simcc_ce(
        x_logits, y_logits, target[:, 2:4], mask, sigma=1.5
    )
    expectation = simcc_expectation(x_logits, y_logits)
    aux = F.smooth_l1_loss(
        expectation, target[:, 2:4], reduction="none", beta=0.01
    ).mean(dim=1)
    loss_aux = (aux * mask).sum() / mask.sum().clamp_min(1.0)
    total = (
        loss_bird
        + float(vis_weight) * loss_vis
        + float(simcc_weight) * loss_simcc
        + float(aux_weight) * loss_aux
    )
    return total, {
        "bird": float(loss_bird.detach()),
        "vis": float(loss_vis.detach()),
        "simcc": float(loss_simcc.detach()),
        "aux": float(loss_aux.detach()),
    }


@torch.no_grad()
def collect_outputs(
    model, loader: DataLoader, device: torch.device, *, qat: bool
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    model.set_qat(bool(qat))
    outputs: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        target = batch["target"].to(device, non_blocking=True)
        outputs.append(model(images).detach().float().cpu())
        targets.append(target.float().cpu())
    if not outputs:
        raise RuntimeError("empty evaluation loader")
    return torch.cat(outputs).numpy(), torch.cat(targets).numpy()


def summarise(outputs: np.ndarray, target: np.ndarray) -> dict:
    outputs = np.asarray(outputs, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    labels = target[:, 0]
    positive = labels > 0.5
    visible = positive & (target[:, 1] > 0.5)
    p_bird = sigmoid(outputs[:, 0])
    coordinates = decode_float(
        outputs[:, 2 : 2 + BINS_X], outputs[:, 2 + BINS_X : 2 + BINS_X + BINS_Y]
    )
    errors = np.linalg.norm(
        (coordinates[visible] - target[visible, 2:4])
        * np.asarray([OUT_W, OUT_H], dtype=np.float64),
        axis=1,
    )
    at_05 = binary_metrics(labels, p_bird, 0.5)
    fpr = at_05["fp"] / max(1, at_05["fp"] + at_05["tn"])
    vis_labels = target[positive, 1]
    vis_scores = outputs[positive, 1]
    return {
        "count": int(labels.size),
        "positives": int(positive.sum()),
        "negatives": int((~positive).sum()),
        "auroc": float(auroc(labels, p_bird)),
        "accuracy": float(at_05["accuracy"]),
        "positive_recall": float(at_05["recall"]),
        "hard_negative_pass_rate": float(1.0 - fpr),
        "fpr": float(fpr),
        "at_95_recall": fpr_at_recall(labels, p_bird, 0.95),
        "eye_visibility": {
            "count": int(vis_labels.size),
            "visible": int((vis_labels > 0.5).sum()),
            "auroc": float(
                auroc((vis_labels > 0.5).astype(np.float64), vis_scores)
            ),
            "accuracy_at_0": float(
                np.mean((vis_scores >= 0.0) == (vis_labels > 0.5))
            ),
        },
        "eye_localisation": {
            "count": int(errors.size),
            "median_px": float(np.median(errors)) if errors.size else float("nan"),
            "mean_px": float(np.mean(errors)) if errors.size else float("nan"),
            "p90_px": float(np.percentile(errors, 90)) if errors.size else float("nan"),
            "hit_2px": float(np.mean(errors <= 2.0)) if errors.size else float("nan"),
            "hit_3px": float(np.mean(errors <= 3.0)) if errors.size else float("nan"),
            "hit_5px": float(np.mean(errors <= 5.0)) if errors.size else float("nan"),
        },
    }


def evaluate(
    model, loader: DataLoader, device: torch.device, *, qat: bool
) -> tuple[dict, float]:
    outputs, targets = collect_outputs(model, loader, device, qat=qat)
    metrics = summarise(outputs, targets)
    with torch.no_grad():
        loss, _ = bird_simcc_loss(
            torch.from_numpy(outputs), torch.from_numpy(targets)
        )
    return metrics, float(loss.item())


def composite_score(metrics: dict) -> float:
    median = float(metrics["eye_localisation"]["median_px"])
    if not math.isfinite(median):
        median = 100.0
    return float(metrics["auroc"]) - 0.01 * median


# ---------------------------------------------------------------------------
# RAM cache
# ---------------------------------------------------------------------------


class CachedBirdHeadTrainDataset:
    """RAM-cached train set preserving the Step-1A split and target contract.

    Positives keep a 2.2x head-box tile so the same +-20% / +-25% online
    jitter is exact but fast.  Negatives are the frozen 96x64 PNG crops.
    """

    def __init__(
        self,
        base: BirdHeadZoomDataset,
        *,
        seed: int = 42,
        positive_limit: int | None = None,
        negative_per_source: dict[str, int] | None = None,
    ) -> None:
        self.seed = int(seed)
        self._rng = random.Random(seed)
        pos_rows = list(base.positive_rows)
        neg_rows = list(base.negative_rows)
        if positive_limit is not None and positive_limit < len(pos_rows):
            # Keep occluded-eye positives represented.
            no_eye = [
                row for row in pos_rows if int(row.get("eye_visible", 1)) == 0
            ]
            visible = [
                row for row in pos_rows if int(row.get("eye_visible", 1)) == 1
            ]
            rng = random.Random(seed ^ 0x5051)
            take_no_eye = min(len(no_eye), max(1, positive_limit // 16))
            chosen = rng.sample(no_eye, take_no_eye) if no_eye else []
            chosen += rng.sample(visible, positive_limit - len(chosen))
            pos_rows = chosen
        if negative_per_source is not None:
            rng = random.Random(seed ^ 0x4E4547)
            chosen_neg: list[dict] = []
            for source in SOURCE_ORDER:
                pool = [row for row in neg_rows if row.get("source") == source]
                count = min(len(pool), int(negative_per_source.get(source, 0)))
                chosen_neg.extend(rng.sample(pool, count))
            neg_rows = chosen_neg
        self.positive_rows = pos_rows
        self.negative_rows = neg_rows
        self.rows = self.positive_rows + self.negative_rows
        cache_dir = ARTIFACTS / (
            "_cache_bird_headzoom_smoke" if positive_limit is not None else "_cache_bird_headzoom"
        )
        cache_dir.mkdir(parents=True, exist_ok=True)
        self._pos_path = cache_dir / "positives.npy"
        self._neg_path = cache_dir / "negatives.npy"
        self._meta_path = cache_dir / "meta.npz"
        pos_h = int(round(POS_TILE_MAX_W * OUT_H / OUT_W))
        reuse = all(
            path.is_file() for path in (self._pos_path, self._neg_path, self._meta_path)
        )
        if reuse:
            try:
                meta = np.load(self._meta_path)
                pos_map = np.load(self._pos_path, mmap_mode="r")
                neg_map = np.load(self._neg_path, mmap_mode="r")
                expected_pos = (len(self.positive_rows), pos_h, POS_TILE_MAX_W, 3)
                expected_neg = (len(self.negative_rows), OUT_H, OUT_W, 3)
                if (
                    pos_map.shape == expected_pos
                    and neg_map.shape == expected_neg
                    and meta["pos_sizes"].shape[0] == len(self.positive_rows)
                ):
                    self.pos_sizes = meta["pos_sizes"]
                    self.pos_head_boxes = meta["head_boxes"]
                    self.pos_eyes = meta["eyes"]
                    self.pos_visible = meta["visible"]
                    self.pos_image_ids = meta["image_ids"]
                    self.pos_padded = meta["padded"]
                    self._pos_map = None
                    self._neg_map = None
                    pos_bytes = int(
                        self.pos_sizes.nbytes
                        + self.pos_head_boxes.nbytes
                        + self.pos_eyes.nbytes
                    )
                    neg_bytes = len(self.negative_rows) * OUT_H * OUT_W * 3
                    self.cache_info = {
                        "positives": len(self.positive_rows),
                        "negatives": len(self.negative_rows),
                        "positive_tile_max": [POS_TILE_MAX_W, pos_h],
                        "positive_tile_factor": POS_TILE_FACTOR,
                        "negative_shape": list(expected_neg),
                        "cache_dir": str(cache_dir),
                        "approx_mb": round(
                            (
                                pos_bytes
                                + neg_bytes
                                + len(self.positive_rows) * pos_h * POS_TILE_MAX_W * 3
                            )
                            / (1024.0 * 1024.0),
                            1,
                        ),
                        "memmap": True,
                        "reused": True,
                    }
                    log(f"[cache] reused {self.cache_info}")
                    self._ensure_maps()
                    return
            except Exception as exc:
                log(f"[cache] reuse failed ({exc}); rebuilding")
        pos_map = np.lib.format.open_memmap(
            self._pos_path,
            mode="w+",
            dtype=np.uint8,
            shape=(len(self.positive_rows), pos_h, POS_TILE_MAX_W, 3),
        )
        pos_sizes: list[list[int]] = []
        head_boxes: list[list[float]] = []
        eyes: list[list[float]] = []
        visible: list[int] = []
        image_ids: list[int] = []
        padded: list[int] = []
        for index, row in enumerate(self.positive_rows):
            item = self._make_positive_tile(row)
            array = item["image"]
            h, w = int(array.shape[0]), int(array.shape[1])
            if h > pos_h or w > POS_TILE_MAX_W:
                raise RuntimeError(f"positive tile {array.shape} exceeds cache shape")
            pos_map[index, :h, :w] = array
            pos_sizes.append([h, w])
            head_boxes.append(item["head_box"])
            eyes.append(item["eye"])
            visible.append(int(item["visible"]))
            image_ids.append(int(item["image_id"]))
            padded.append(int(item["padded"]))
            if (index + 1) % 1000 == 0:
                log(f"[cache] positives {index + 1}/{len(self.positive_rows)}")
                pos_map.flush()
        pos_map.flush()
        del pos_map
        neg_map = np.lib.format.open_memmap(
            self._neg_path,
            mode="w+",
            dtype=np.uint8,
            shape=(len(self.negative_rows), OUT_H, OUT_W, 3),
        )
        for index, row in enumerate(self.negative_rows):
            with Image.open(resolve_path(row["image_path"])) as handle:
                array = np.asarray(handle.convert("RGB"), dtype=np.uint8)
            if array.shape != (OUT_H, OUT_W, 3):
                raise RuntimeError(f"bad negative crop {array.shape}: {row['image_path']}")
            neg_map[index] = array
            if (index + 1) % 4000 == 0:
                log(f"[cache] negatives {index + 1}/{len(self.negative_rows)}")
                neg_map.flush()
        neg_map.flush()
        del neg_map
        np.savez(
            self._meta_path,
            pos_sizes=np.asarray(pos_sizes, dtype=np.int16),
            head_boxes=np.asarray(head_boxes, dtype=np.float32),
            eyes=np.asarray(eyes, dtype=np.float32),
            visible=np.asarray(visible, dtype=np.uint8),
            image_ids=np.asarray(image_ids, dtype=np.int32),
            padded=np.asarray(padded, dtype=np.uint8),
        )
        meta = np.load(self._meta_path)
        self.pos_sizes = meta["pos_sizes"]
        self.pos_head_boxes = meta["head_boxes"]
        self.pos_eyes = meta["eyes"]
        self.pos_visible = meta["visible"]
        self.pos_image_ids = meta["image_ids"]
        self.pos_padded = meta["padded"]
        self._pos_map = None
        self._neg_map = None
        pos_bytes = int(self.pos_sizes.nbytes + self.pos_head_boxes.nbytes + self.pos_eyes.nbytes)
        neg_bytes = len(self.negative_rows) * OUT_H * OUT_W * 3
        self.cache_info = {
            "positives": len(self.positive_rows),
            "negatives": len(self.negative_rows),
            "positive_tile_max": [POS_TILE_MAX_W, pos_h],
            "positive_tile_factor": POS_TILE_FACTOR,
            "negative_shape": [len(self.negative_rows), OUT_H, OUT_W, 3],
            "cache_dir": str(cache_dir),
            "approx_mb": round((pos_bytes + neg_bytes + len(self.positive_rows) * pos_h * POS_TILE_MAX_W * 3) / (1024.0 * 1024.0), 1),
            "memmap": True,
        }
        log(f"[cache] ready {self.cache_info}")
        self._ensure_maps()

    def _ensure_maps(self) -> None:
        if self._pos_map is None:
            self._pos_map = np.load(self._pos_path, mmap_mode="r")
        if self._neg_map is None:
            self._neg_map = np.load(self._neg_path, mmap_mode="r")

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_pos_map"] = None
        state["_neg_map"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._pos_map = None
        self._neg_map = None

    def _make_positive_tile(self, row: dict) -> dict:
        image = load_rgb(resolve_path(row["image_path"]))
        x0, y0, x1, y1 = (float(value) for value in row["head_box"])
        width = max(8.0, (x1 - x0) * POS_TILE_FACTOR)
        height = max(6.0, (y1 - y0) * POS_TILE_FACTOR)
        tile_box = make_crop_box(
            (x0 + x1) / 2.0, (y0 + y1) / 2.0, width, image.width, image.height
        )
        tw = max(1, tile_box[2] - tile_box[0])
        th = max(1, tile_box[3] - tile_box[1])
        out_w = min(tw, POS_TILE_MAX_W)
        out_h = max(8, int(round(out_w * th / tw)))
        tile, padded = crop_resize(image, tile_box, out_w, out_h)
        sx = out_w / float(tw)
        sy = out_h / float(th)
        eye = row["eye_primary"]
        return {
            "image": np.asarray(tile, dtype=np.uint8),
            "head_box": [
                (x0 - tile_box[0]) * sx,
                (y0 - tile_box[1]) * sy,
                (x1 - tile_box[0]) * sx,
                (y1 - tile_box[1]) * sy,
            ],
            "eye": [
                (float(eye[0]) - tile_box[0]) * sx,
                (float(eye[1]) - tile_box[1]) * sy,
            ],
            "visible": int(row.get("eye_visible", 1)),
            "image_id": int(row.get("image_id", -1)),
            "padded": bool(padded),
        }

    def __len__(self) -> int:
        return len(self.positive_rows) + len(self.negative_rows)

    def _flip(self, image: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        image = torch.flip(image, dims=[2])
        target[2] = 1.0 - target[2]
        return image

    def _lowlight(self, image: torch.Tensor) -> torch.Tensor:
        rng = self._rng
        ev = -rng.uniform(0.5, 1.8)
        shot = rng.uniform(0.003, 0.008)
        read = rng.uniform(0.001, 0.004)
        linear = torch.where(
            image <= 0.04045,
            image / 12.92,
            ((image + 0.055) / 1.055).pow(2.4),
        ) * (2.0 ** ev)
        sigma = torch.sqrt(torch.clamp(linear, min=0.0) * shot) + read
        noise = torch.randn_like(linear) * sigma
        x = torch.clamp(linear + noise, 0.0, 1.0)
        srgb = torch.where(
            x <= 0.0031308,
            x * 12.92,
            1.055 * x.pow(1.0 / 2.4) - 0.055,
        )
        return srgb

    def _mild_blur(self, image: torch.Tensor) -> torch.Tensor:
        rng = self._rng
        if rng.random() < 0.5:
            sigma = rng.uniform(0.3, 0.6)
            size = 5
            axis = torch.arange(size, dtype=torch.float32) - (size - 1) / 2.0
            g1 = torch.exp(-0.5 * (axis / sigma) ** 2)
            g1 = g1 / g1.sum()
            kernel = (g1[:, None] * g1[None, :]).reshape(1, 1, size, size)
            kernel = kernel.repeat(3, 1, 1, 1)
            with torch.inference_mode():
                padded = F.pad(image[None], (2, 2, 2, 2), mode="replicate")
                out = F.conv2d(padded, kernel, groups=3)[0]
        else:
            length = rng.uniform(1.5, 3.5)
            angle = rng.uniform(-15.0, 15.0)
            size = 5
            kernel = torch.zeros((size, size), dtype=torch.float32)
            theta = math.radians(angle)
            centre = (size - 1) / 2.0
            for t in np.linspace(-length / 2.0, length / 2.0, max(8, int(length * 8))):
                x = centre + math.cos(theta) * t
                y = centre + math.sin(theta) * t
                x0, y0 = int(math.floor(x)), int(math.floor(y))
                fx, fy = x - x0, y - y0
                for yy, wy in ((y0, 1 - fy), (y0 + 1, fy)):
                    for xx, wx in ((x0, 1 - fx), (x0 + 1, fx)):
                        if 0 <= yy < size and 0 <= xx < size:
                            kernel[yy, xx] += wy * wx
            kernel = kernel / kernel.sum().clamp_min(1e-8)
            kernel = kernel.reshape(1, 1, size, size).repeat(3, 1, 1, 1)
            with torch.inference_mode():
                padded = F.pad(image[None], (2, 2, 2, 2), mode="replicate")
                out = F.conv2d(padded, kernel, groups=3)[0]
        return torch.clamp(out, 0.0, 1.0)

    def _backlit_haze(self, image: torch.Tensor) -> torch.Tensor:
        """Washed-out backlit / overexposed camera-domain augmentation."""
        rng = self._rng
        alpha = rng.uniform(0.25, 0.72)
        base = rng.uniform(0.85, 0.98)
        warm = rng.uniform(-0.015, 0.025)
        veil = torch.tensor(
            [
                min(1.0, base + warm),
                min(1.0, base),
                min(1.0, base - 0.025),
            ],
            dtype=torch.float32,
        ).reshape(3, 1, 1)
        image = (1.0 - alpha) * image + alpha * veil
        contrast = rng.uniform(0.30, 0.75)
        image = 0.5 + (image - 0.5) * contrast
        gamma = rng.uniform(0.65, 0.95)
        image = torch.clamp(image, 0.0, 1.0).pow(gamma)
        lift = rng.uniform(0.0, 0.12)
        image = torch.clamp(image + lift, 0.0, 1.0)
        # Gentle low-contrast bloom, matching the bench backlit veil.
        sigma = rng.uniform(1.0, 2.0)
        axis = torch.arange(5, dtype=torch.float32) - 2.0
        g1 = torch.exp(-0.5 * (axis / sigma) ** 2)
        g1 = g1 / g1.sum()
        kernel = (g1[:, None] * g1[None, :]).reshape(1, 1, 5, 5).repeat(3, 1, 1, 1)
        with torch.inference_mode():
            padded = F.pad(image[None], (2, 2, 2, 2), mode="replicate")
            glow = F.conv2d(padded, kernel, groups=3)[0]
        image = image + rng.uniform(0.08, 0.25) * glow
        return torch.clamp(image, 0.0, 1.0)

    def _camera_motion_blur(self, image: torch.Tensor) -> torch.Tensor:
        """Fast directional 2.0-7.5 px panning/wingbeat motion blur."""
        rng = self._rng
        length = rng.uniform(2.0, 7.5)
        angle = math.radians(rng.uniform(0.0, 180.0))
        size = 9
        radius = size // 2
        coords = torch.arange(size, dtype=torch.float32) - radius
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        along = xx * math.cos(angle) + yy * math.sin(angle)
        perp = -xx * math.sin(angle) + yy * math.cos(angle)
        kernel = torch.exp(-(perp ** 2) / (2.0 * 0.60 ** 2))
        kernel = kernel * (along.abs() <= length / 2.0).float()
        kernel = kernel / kernel.sum().clamp_min(1e-8)
        kernel = kernel.reshape(1, 1, size, size).expand(3, 1, size, size)
        with torch.inference_mode():
            padded = F.pad(image[None], (radius, radius, radius, radius), mode="replicate")
            out = F.conv2d(padded, kernel, groups=3)[0]
        return torch.clamp(out, 0.0, 1.0)

    def _photometric(self, image: torch.Tensor) -> torch.Tensor:
        rng = self._rng
        if rng.random() < 0.5:
            brightness = rng.uniform(-0.06, 0.06)
            contrast = rng.uniform(0.92, 1.08)
            image = (image - 0.5) * contrast + 0.5 + brightness
        if rng.random() < 0.5:
            gains = torch.tensor(
                [rng.uniform(0.95, 1.05) for _ in range(3)], dtype=torch.float32
            ).reshape(3, 1, 1)
            gray = image.mean(dim=0, keepdim=True)
            saturation = rng.uniform(0.95, 1.05)
            image = gray + (image - gray) * saturation
            image = image * gains
        if rng.random() < 0.20:
            image = self._lowlight(image)
        if rng.random() < 0.18:
            image = self._backlit_haze(image)
        if rng.random() < 0.18:
            image = self._camera_motion_blur(image)
        if rng.random() < 0.12:
            image = self._mild_blur(image)
        if rng.random() < 0.10:
            image = apply_branch_occlusion(torch.clamp(image, 0.0, 1.0), rng)
        return torch.clamp(image, 0.0, 1.0)

    def __getitem__(self, index: int) -> dict:
        self._ensure_maps()
        row = self.rows[index]
        label = int(row.get("label", 1))
        if label == 1:
            h, w = int(self.pos_sizes[index][0]), int(self.pos_sizes[index][1])
            tile = Image.fromarray(np.asarray(self._pos_map[index, :h, :w]), "RGB")
            head_box = self.pos_head_boxes[index].tolist()
            eye = self.pos_eyes[index].tolist()
            visible = int(self.pos_visible[index])
            image_id = int(self.pos_image_ids[index])
            if visible:
                box, (eye_x, eye_y), _meta = jitter_crop_box(
                    head_box,
                    eye,
                    tile.size,
                    self._rng,
                    translate=0.20,
                    scale=0.25,
                    eye_margin=0.02,
                    tries=16,
                )
                target = torch.tensor(
                    [1.0, 1.0, float(eye_x), float(eye_y)], dtype=torch.float32
                )
            else:
                centre = (
                    (head_box[0] + head_box[2]) / 2.0,
                    (head_box[1] + head_box[3]) / 2.0,
                )
                box, _eye, _meta = jitter_crop_box(
                    head_box,
                    centre,
                    tile.size,
                    self._rng,
                    translate=0.20,
                    scale=0.25,
                    eye_margin=0.0,
                    tries=1,
                )
                target = torch.tensor(
                    [1.0, 0.0, 0.5, 0.5], dtype=torch.float32
                )
            crop, _padded = crop_resize(tile, box, OUT_W, OUT_H)
            image = to_tensor(crop)
            if self._rng.random() < 0.5:
                image = self._flip(image, target)
            image = self._photometric(image)
            meta = {
                "sample_id": row.get("sample_id"),
                "source": "cub",
                "split": "train",
                "image_id": image_id,
                "label": 1,
            }
        else:
            neg_index = index - len(self.positive_rows)
            image = to_tensor(Image.fromarray(np.asarray(self._neg_map[neg_index]), "RGB"))
            target = torch.tensor([0.0, 0.0, 0.5, 0.5], dtype=torch.float32)
            if self._rng.random() < 0.5:
                image = torch.flip(image, dims=[2])
            image = self._photometric(image)
            meta = {
                "sample_id": row.get("sample_id"),
                "source": row.get("source"),
                "split": "train",
                "image_id": row.get("source_image_id"),
                "label": 0,
            }
        return {"image": image, "target": target, "meta": meta}


def _worker_init(worker_id: int) -> None:
    info = torch.utils.data.get_worker_info()
    if info is None:
        return
    dataset = info.dataset
    if isinstance(dataset, CachedBirdHeadTrainDataset):
        dataset._rng = random.Random(dataset.seed ^ ((worker_id + 1) * 0x9E3779B1))


# ---------------------------------------------------------------------------
# Stratified sampler
# ---------------------------------------------------------------------------


class StratifiedHardNegativeSampler(Sampler[int]):
    def __init__(
        self,
        dataset,
        *,
        seed: int = 42,
        negative_per_epoch: int | None = None,
        mix: dict[str, float] | None = None,
    ) -> None:
        self.dataset = dataset
        self.seed = int(seed)
        self.epoch = 0
        rows = dataset.rows
        self.positive_indices = [
            index for index, row in enumerate(rows) if int(row.get("label", 1)) == 1
        ]
        self.negative_by_source: dict[str, list[int]] = {source: [] for source in SOURCE_ORDER}
        for index, row in enumerate(rows):
            if int(row.get("label", 1)) == 0:
                self.negative_by_source.setdefault(str(row.get("source")), []).append(index)
        for source in SOURCE_ORDER:
            if not self.negative_by_source.get(source):
                raise RuntimeError(f"train cache has no negatives for {source!r}")
        self.negative_per_epoch = int(
            negative_per_epoch if negative_per_epoch is not None else len(self.positive_indices)
        )
        self.mix = dict(mix or NEGATIVE_MIX)
        self.counts: dict[str, int] = {}
        remaining = self.negative_per_epoch
        for index, source in enumerate(SOURCE_ORDER):
            if index == len(SOURCE_ORDER) - 1:
                count = remaining
            else:
                count = int(round(self.negative_per_epoch * self.mix[source]))
                remaining -= count
            self.counts[source] = max(0, min(count, len(self.negative_by_source[source])))
        self.orders: dict[str, list[int]] = {}
        for source in SOURCE_ORDER:
            order = list(self.negative_by_source[source])
            random.Random(self.seed ^ zlib.crc32(source.encode("utf-8"))).shuffle(order)
            self.orders[source] = order

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.positive_indices) + sum(self.counts.values())

    def __iter__(self) -> Iterator[int]:
        rng = random.Random(self.seed ^ ((self.epoch + 1) * 0x9E3779B1))
        positives = list(self.positive_indices)
        rng.shuffle(positives)
        selected: list[int] = []
        for source in SOURCE_ORDER:
            count = self.counts[source]
            order = self.orders[source]
            if count <= 0:
                continue
            start = (self.epoch * count) % len(order)
            selected.extend(order[(start + offset) % len(order)] for offset in range(count))
        indices = positives + selected
        rng.shuffle(indices)
        yield from indices


# ---------------------------------------------------------------------------
# Calibration / checkpoints
# ---------------------------------------------------------------------------


def build_calibration(
    dataset: BirdHeadZoomDataset,
    *,
    seed: int,
    positive_count: int = 256,
    negative_counts: dict[str, int] | None = None,
) -> tuple[list[torch.Tensor], dict]:
    negative_counts = dict(
        negative_counts or {"v2_fp_mine": 128, "cub_nonhead_body_branch": 64, "coco_nonbird": 64}
    )
    positive_indices = [
        index for index, row in enumerate(dataset.rows) if int(row.get("label", 1)) == 1
    ]
    negative_by_source: dict[str, list[int]] = {source: [] for source in SOURCE_ORDER}
    for index, row in enumerate(dataset.rows):
        if int(row.get("label", 1)) == 0:
            negative_by_source.setdefault(str(row.get("source")), []).append(index)
    rng = random.Random(seed ^ 0xCA11B)
    no_eye = [
        index
        for index in positive_indices
        if int(dataset.rows[index].get("eye_visible", 1)) == 0
    ]
    no_eye_set = set(no_eye)
    visible = [index for index in positive_indices if index not in no_eye_set]
    take_no_eye = min(len(no_eye), max(0, positive_count // 16))
    selected = list(rng.sample(no_eye, take_no_eye)) if no_eye else []
    selected.extend(rng.sample(visible, min(positive_count - len(selected), len(visible))))
    for source in SOURCE_ORDER:
        pool = negative_by_source[source]
        count = min(int(negative_counts.get(source, 0)), len(pool))
        selected.extend(rng.sample(pool, count))
    selected.sort()
    images = [dataset[index]["image"] for index in selected]
    batches = [torch.stack(images[start : start + 64]) for start in range(0, len(images), 64)]
    counts = {
        "total": len(images),
        "positives": int(sum(1 for index in selected if int(dataset.rows[index]["label"]) == 1)),
        "no_eye": int(take_no_eye),
        "negatives": {
            source: int(sum(1 for index in selected if dataset.rows[index].get("source") == source))
            for source in SOURCE_ORDER
        },
    }
    return batches, counts


def save_checkpoint(
    path: pathlib.Path,
    model,
    *,
    epoch: int,
    metrics: dict,
    history: dict,
    folded: bool,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "model": MODEL_KEY,
            "kind": MODEL_SPECS[MODEL_KEY].kind,
            "bn_folded": bool(folded),
            "epoch": int(epoch),
            "metrics": metrics,
            "history": history,
        },
        path,
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--model", default="bird_headzoom", choices=sorted(MODEL_SPECS))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=110)
    parser.add_argument("--qat-epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2.0e-3)
    parser.add_argument("--qat-lr", type=float, default=1.5e-4)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke-steps", type=int, default=12)
    parser.add_argument("--smoke-val", type=int, default=128)
    parser.add_argument("--output", type=pathlib.Path, default=None)
    parser.add_argument("--checkpoint", type=pathlib.Path, default=None)
    args = parser.parse_args(argv)
    global MODEL_KEY
    MODEL_KEY = args.model
    artifact_base = MODEL_SPECS[MODEL_KEY].name
    if args.smoke:
        args.epochs = min(args.epochs, 2)
        args.qat_epochs = min(args.qat_epochs, 1)

    def artifact(suffix: str) -> pathlib.Path:
        stem = artifact_base + ("_smoke" if args.smoke else "")
        return ARTIFACTS / (stem + suffix)

    seed_everything(args.seed)
    device = resolve_device(args.device)
    spec = MODEL_SPECS[MODEL_KEY]
    model = build_model(MODEL_KEY).to(device)
    print_model_header(MODEL_KEY, model, device)
    log(
        f"[headzoom] spec out={spec.out_dim} head1={spec.head1_dim} "
        f"head2={spec.head2_dim} budget=[{spec.mac_min:.0e},{spec.mac_max:.0e}] "
        f"size_max={spec.size_max_bytes}"
    )

    base_train = BirdHeadZoomDataset("train", negative_fraction=None, augment=False)
    if args.smoke:
        cache = CachedBirdHeadTrainDataset(
            base_train,
            seed=args.seed,
            positive_limit=256,
            negative_per_source={"v2_fp_mine": 96, "cub_nonhead_body_branch": 64, "coco_nonbird": 64},
        )
    else:
        cache = CachedBirdHeadTrainDataset(base_train, seed=args.seed)
    sampler = StratifiedHardNegativeSampler(
        cache,
        seed=args.seed,
        negative_per_epoch=len(cache.positive_rows),
    )
    log(
        f"[headzoom] train positives={len(cache.positive_rows)} negatives={len(cache.negative_rows)} "
        f"sampler/epoch={len(sampler)} mix={sampler.counts}"
    )
    train_loader = DataLoader(
        cache,
        batch_size=args.batch_size,
        sampler=sampler,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        drop_last=True,
        persistent_workers=args.workers > 0,
        prefetch_factor=4 if args.workers > 0 else None,
        collate_fn=collate_bird_head,
        worker_init_fn=_worker_init if args.workers > 0 else None,
    )
    val_dataset = BirdHeadZoomDataset("val", augment=False)
    if args.smoke:
        smoke_pos = [
            index for index, row in enumerate(val_dataset.rows) if int(row.get("label", 1)) == 1
        ][: args.smoke_val // 2]
        smoke_neg = [
            index for index, row in enumerate(val_dataset.rows) if int(row.get("label", 1)) == 0
        ][: args.smoke_val // 2]
        val_dataset.rows = [val_dataset.rows[index] for index in smoke_pos + smoke_neg]
    val_loader = DataLoader(
        val_dataset,
        batch_size=max(128, args.batch_size),
        shuffle=False,
        num_workers=min(4, args.workers),
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
        collate_fn=collate_bird_head,
    )
    log(f"[headzoom] val rows={len(val_dataset)} cache={cache.cache_info}")

    history: dict = {
        "model": MODEL_KEY,
        "dataset": {
            "train_positives": len(cache.positive_rows),
            "train_negatives": len(cache.negative_rows),
            "train_sampler_rows": len(sampler),
            "train_negative_mix": dict(sampler.counts),
            "val_rows": len(val_dataset),
            "cache": cache.cache_info,
        },
        "args": {
            key: (str(value) if isinstance(value, pathlib.Path) else value)
            for key, value in vars(args).items()
        },
        "spec": {
            "in_w": spec.in_w,
            "in_h": spec.in_h,
            "out_dim": spec.out_dim,
            "head1_dim": spec.head1_dim,
            "head2_dim": spec.head2_dim,
            "macs": count_macs(model, spec.in_w, spec.in_h),
            "params": count_params(model),
            "size_max_bytes": spec.size_max_bytes,
        },
        "fp32": [],
        "qat": [],
    }

    best_score = -math.inf
    best_state = None
    best_epoch = -1
    best_metrics = None
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=2.0e-5)
    log(f"[headzoom][fp32] epochs={args.epochs} batch={args.batch_size} lr={args.lr}")
    start_all = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        model.set_qat(False)
        sampler.set_epoch(epoch)
        total_loss = 0.0
        steps = 0
        for step, batch in enumerate(train_loader):
            if args.smoke and step >= args.smoke_steps:
                break
            images = batch["image"].to(device, non_blocking=True)
            target = batch["target"].to(device, non_blocking=True)
            outputs = model(images)
            loss, _parts = bird_simcc_loss(outputs, target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach())
            steps += 1
            if args.log_every and (step + 1) % args.log_every == 0:
                log(
                    f"[headzoom][fp32 {epoch:03d}/{args.epochs}] step {step + 1} "
                    f"loss={total_loss / steps:.5f}"
                )
        train_loss = total_loss / max(1, steps)
        metrics, val_loss = evaluate(model, val_loader, device, qat=False)
        score = composite_score(metrics)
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
            "val_accuracy": metrics["accuracy"],
            "val_positive_recall": metrics["positive_recall"],
            "val_hard_negative_pass_rate": metrics["hard_negative_pass_rate"],
            "val_median_px": metrics["eye_localisation"]["median_px"],
            "val_mean_px": metrics["eye_localisation"]["mean_px"],
            "val_p90_px": metrics["eye_localisation"]["p90_px"],
            "val_hit_2px": metrics["eye_localisation"]["hit_2px"],
            "val_eye_vis_auroc": metrics["eye_visibility"]["auroc"],
            "score": score,
        }
        history["fp32"].append(record)
        log(
            f"[headzoom][fp32 {epoch:03d}/{args.epochs}] loss={train_loss:.5f} "
            f"val={val_loss:.5f} auroc={metrics['auroc']:.5f} "
            f"med={metrics['eye_localisation']['median_px']:.3f}px "
            f"hit2={metrics['eye_localisation']['hit_2px']:.4f} "
            f"vis={metrics['eye_visibility']['auroc']:.5f} "
            f"hardpass={metrics['hard_negative_pass_rate']:.4f} best={best_epoch}"
        )
    if best_state is None:
        raise RuntimeError("FP32 training produced no checkpoint")
    model.load_state_dict(best_state)
    history["best_fp32"] = {"epoch": best_epoch, "score": best_score, "metrics": best_metrics}
    fp32_ckpt = artifact("_fp32.pt")
    save_checkpoint(
        fp32_ckpt, model, epoch=best_epoch, metrics=best_metrics or {}, history=history, folded=False
    )
    log(f"[headzoom] best FP32 epoch={best_epoch}; fold BN for QAT")

    model.fold_bn()
    model.set_qat(True)
    qat_optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.qat_lr, weight_decay=args.weight_decay
    )
    qat_scheduler = CosineAnnealingLR(qat_optimizer, T_max=max(1, args.qat_epochs), eta_min=1.0e-5)
    best_qat_score = -math.inf
    best_qat_state = None
    best_qat_epoch = -1
    best_qat_metrics = None
    log(f"[headzoom][qat] epochs={args.qat_epochs} batch={args.batch_size} lr={args.qat_lr}->1e-5")
    for epoch in range(1, args.qat_epochs + 1):
        model.train()
        model.set_qat(True)
        sampler.set_epoch(epoch + args.epochs)
        total_loss = 0.0
        steps = 0
        for step, batch in enumerate(train_loader):
            if args.smoke and step >= max(4, args.smoke_steps // 2):
                break
            images = batch["image"].to(device, non_blocking=True)
            target = batch["target"].to(device, non_blocking=True)
            outputs = model(images)
            loss, _parts = bird_simcc_loss(outputs, target)
            qat_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            qat_optimizer.step()
            total_loss += float(loss.detach())
            steps += 1
        train_loss = total_loss / max(1, steps)
        metrics, val_loss = evaluate(model, val_loader, device, qat=True)
        score = composite_score(metrics)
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
            "val_accuracy": metrics["accuracy"],
            "val_positive_recall": metrics["positive_recall"],
            "val_hard_negative_pass_rate": metrics["hard_negative_pass_rate"],
            "val_median_px": metrics["eye_localisation"]["median_px"],
            "val_mean_px": metrics["eye_localisation"]["mean_px"],
            "val_p90_px": metrics["eye_localisation"]["p90_px"],
            "val_hit_2px": metrics["eye_localisation"]["hit_2px"],
            "val_eye_vis_auroc": metrics["eye_visibility"]["auroc"],
            "score": score,
        }
        history["qat"].append(record)
        log(
            f"[headzoom][qat {epoch:02d}/{args.qat_epochs}] loss={train_loss:.5f} "
            f"val={val_loss:.5f} auroc={metrics['auroc']:.5f} "
            f"med={metrics['eye_localisation']['median_px']:.3f}px "
            f"hit2={metrics['eye_localisation']['hit_2px']:.4f} "
            f"vis={metrics['eye_visibility']['auroc']:.5f} "
            f"hardpass={metrics['hard_negative_pass_rate']:.4f} best={best_qat_epoch}"
        )
    if best_qat_state is None:
        raise RuntimeError("QAT produced no checkpoint")
    model.load_state_dict(best_qat_state)
    model.set_qat(False)
    model.eval()
    history["best_qat"] = {"epoch": best_qat_epoch, "score": best_qat_score, "metrics": best_qat_metrics}
    qat_ckpt = artifact("_qat.pt")
    save_checkpoint(
        qat_ckpt, model, epoch=best_qat_epoch, metrics=best_qat_metrics or {}, history=history, folded=True
    )
    log(f"[headzoom] best QAT epoch={best_qat_epoch}")

    calibration_batches, calibration_counts = build_calibration(
        BirdHeadZoomDataset("val", augment=False),
        seed=args.seed,
        positive_count=32 if args.smoke else 256,
        negative_counts=(
            {"v2_fp_mine": 16, "cub_nonhead_body_branch": 8, "coco_nonbird": 8}
            if args.smoke
            else {"v2_fp_mine": 128, "cub_nonhead_body_branch": 64, "coco_nonbird": 64}
        ),
    )
    history["calibration"] = calibration_counts
    log(f"[headzoom] calibration={calibration_counts}")
    output = args.output or artifact(".z8ai")
    checkpoint = args.checkpoint or artifact(".pt")
    export_report = export_model(
        model,
        spec,
        calibration_batches,
        output,
        source=str(qat_ckpt),
        verify_samples=8 if args.smoke else 16,
        verbose=True,
    )
    history["export"] = export_report
    history["wall_s"] = time.perf_counter() - start_all
    history["artifact"] = {
        "z8ai": str(output),
        "checkpoint": str(checkpoint),
        "fp32_checkpoint": str(fp32_ckpt),
        "qat_checkpoint": str(qat_ckpt),
        "bytes": export_report["bytes"],
        "macs": export_report["macs"],
        "params": count_params(model),
        "scratch_bytes": export_report["scratch_bytes"],
        "sha256": export_report["sha256"],
    }
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "model": MODEL_KEY,
            "kind": spec.kind,
            "bn_folded": True,
            "args": history["args"],
            "history": history,
            "export": export_report,
            "metrics_val": best_qat_metrics,
        },
        checkpoint,
    )
    history_path = artifact("_history.json")
    history_path.write_text(json.dumps(history, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    log(
        f"[headzoom] wrote {output} ({export_report['bytes']} B), {checkpoint}, {history_path} "
        f"in {history['wall_s']:.1f}s"
    )
    log(
        f"[headzoom] final: {export_report['macs_m']:.4f} MMACs, "
        f"scratch={export_report['scratch_bytes']} B, "
        f"val AUROC={best_qat_metrics['auroc']:.5f}, "
        f"median={best_qat_metrics['eye_localisation']['median_px']:.3f}px"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
