#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Bird-head 96x64 zoom dataset for the BIRD_REFINE / BIRDNP route.

This module is the single source of truth for the local head-ROI geometry,
the PCNNP-744-slot-1-style jitter and the training/evaluation loader.  The
dataset builder (``build_bird_head_zoom.py``) imports the crop helpers from
here so that the JSONL manifests, the saved evaluation crops and the online
training crops all use exactly the same coordinate convention.

Sample layout
-------------
Each ``__getitem__`` returns::

    {
        "image":  float32 tensor [3, 64, 96] in [0, 1],
        "target": float32 tensor [4] = [bird, eye_visible, eye_x, eye_y],
        "meta":   dict with source / split / crop provenance,
    }

``eye_x`` and ``eye_y`` are normalised to the *actual* crop rectangle.  For a
positive with one visible eye the target is that eye; with two visible eyes it
is their midpoint (the same convention already used by the previous 4-D bird
head).  A positive with no visible eye keeps ``bird == 1`` but uses
``[1, 0, 0.5, 0.5]`` and the coordinate loss must be masked.  Hard negatives
use ``[0, 0, 0.5, 0.5]``.

The loader is deliberately dependency-light: Pillow + NumPy + PyTorch.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFilter
from torch.utils.data import DataLoader, Dataset

try:  # Pillow >= 9
    _LANCZOS = Image.Resampling.LANCZOS
    _BILINEAR = Image.Resampling.BILINEAR
except AttributeError:  # pragma: no cover - Pillow < 9
    _LANCZOS = Image.LANCZOS
    _BILINEAR = Image.BILINEAR

ROOT = Path(__file__).resolve().parents[2]
DATASETS = ROOT / "selftrain" / "datasets"
BIRD_HEAD_ROOT = DATASETS / "bird_head_zoom"
OUT_W = 96
OUT_H = 64
ASPECT = OUT_W / OUT_H
TARGET_LAYOUT = ("bird", "eye_visible", "eye_x", "eye_y")
SPLITS = ("train", "val", "test")

# Stage-1A deterministic seeds.  The builder and the evaluation loader share
# them; changing them changes the fixed val/test crops, so bump the schema too.
SEED = 20261209
BASE_FILL_RANGE = (0.52, 0.64)


# ---------------------------------------------------------------------------
# Small I/O helpers
# ---------------------------------------------------------------------------


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True))
            handle.write("\n")
            count += 1
    return count


def resolve_path(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else ROOT / value


def relative_path(path: str | Path) -> str:
    value = Path(path).resolve()
    try:
        return str(value.relative_to(ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return str(value)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_rgb(path: str | Path) -> Image.Image:
    with Image.open(resolve_path(path)) as handle:
        return handle.convert("RGB")


# ---------------------------------------------------------------------------
# Crop geometry shared by builder and loader
# ---------------------------------------------------------------------------


def _pad_reflect(array: np.ndarray, pad_t: int, pad_b: int, pad_l: int, pad_r: int) -> np.ndarray:
    if not (pad_t or pad_b or pad_l or pad_r):
        return array
    height, width = array.shape[:2]
    # np.pad(mode="reflect") requires pad < size.  Large pads only happen for
    # tiny CUB images; edge padding is a safe fallback there.
    mode = "reflect"
    if max(pad_t, pad_b) >= height or max(pad_l, pad_r) >= width:
        mode = "edge"
    return np.pad(array, ((pad_t, pad_b), (pad_l, pad_r), (0, 0)), mode=mode)


def crop_resize(
    image: Image.Image,
    box: Sequence[int],
    out_w: int = OUT_W,
    out_h: int = OUT_H,
) -> tuple[Image.Image, bool]:
    """Crop an integer source box and resize to ``out_w x out_h``.

    Returns ``(image, padded)``.  Boxes may extend outside the source image;
    the out-of-bounds part is filled by reflection (edge for very small
    images) so the coordinate frame of ``box`` is preserved exactly.
    """
    x0, y0, x1, y1 = (int(v) for v in box)
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"empty crop box {box!r}")
    width, height = image.size
    pad_l = max(0, -x0)
    pad_t = max(0, -y0)
    pad_r = max(0, x1 - width)
    pad_b = max(0, y1 - height)
    padded = bool(pad_l or pad_t or pad_r or pad_b)
    if padded:
        array = np.asarray(image.convert("RGB"))
        array = _pad_reflect(array, pad_t, pad_b, pad_l, pad_r)
        crop = array[pad_t : pad_t + (y1 - y0), pad_l : pad_l + (x1 - x0)]
        image = Image.fromarray(crop, "RGB")
    else:
        image = image.crop((x0, y0, x1, y1))
    return image.resize((out_w, out_h), _LANCZOS), padded


def clamp_crop_to_image(
    x0: float,
    y0: float,
    width: int,
    height: int,
    src_w: int,
    src_h: int,
) -> tuple[int, int]:
    """Shift an integer crop into the image when it fits; centre when it does not."""
    if width <= src_w:
        x0 = max(0.0, min(x0, float(src_w - width)))
    else:
        x0 = (src_w - width) / 2.0
    if height <= src_h:
        y0 = max(0.0, min(y0, float(src_h - height)))
    else:
        y0 = (src_h - height) / 2.0
    return int(round(x0)), int(round(y0))


def make_crop_box(
    center_x: float,
    center_y: float,
    width: float,
    src_w: int,
    src_h: int,
    *,
    snap: bool = True,
) -> tuple[int, int, int, int]:
    """Create a 3:2 integer box around a centre, shifted into the image."""
    width_i = max(8, int(round(width)))
    height_i = max(6, int(round(width_i / ASPECT)))
    x0, y0 = clamp_crop_to_image(
        center_x - width_i / 2.0,
        center_y - height_i / 2.0,
        width_i,
        height_i,
        src_w,
        src_h,
    )
    return x0, y0, x0 + width_i, y0 + height_i


def jitter_crop_box(
    base_box: Sequence[float],
    eye_xy: Sequence[float],
    src_size: Sequence[int],
    rng: random.Random,
    *,
    translate: float = 0.20,
    scale: float = 0.25,
    eye_margin: float = 0.03,
    tries: int = 24,
) -> tuple[tuple[int, int, int, int], tuple[float, float], dict[str, Any]]:
    """Simulate a PCNNP-744 slot-1 head-box jitter.

    ``base_box`` is ``[x0, y0, x1, y1]`` in source pixels.  The jitter is
    ``scale`` multiplicative (U[1-scale, 1+scale], log-uniform) and
    ``translate`` of the base box size in x and y.  Boxes that would push the
    eye outside ``[eye_margin, 1-eye_margin]`` are resampled; this is still a
    true +-20% / +-25% jitter for 99.9% of images and guarantees a valid
    supervised target.
    """
    src_w, src_h = int(src_size[0]), int(src_size[1])
    x0, y0, x1, y1 = (float(v) for v in base_box)
    base_w = x1 - x0
    base_h = y1 - y0
    if base_w <= 0 or base_h <= 0:
        raise ValueError(f"bad base box {base_box!r}")
    cx = (x0 + x1) / 2.0
    cy = (y0 + y1) / 2.0
    ex, ey = float(eye_xy[0]), float(eye_xy[1])
    log_lo = math.log(max(1e-6, 1.0 - scale))
    log_hi = math.log(1.0 + scale)
    best: tuple[float, tuple[int, int, int, int], tuple[float, float], float, float] | None = None
    for attempt in range(1, tries + 1):
        factor = math.exp(rng.uniform(log_lo, log_hi))
        dx = rng.uniform(-translate, translate) * base_w
        dy = rng.uniform(-translate, translate) * base_h
        box = make_crop_box(cx + dx, cy + dy, base_w * factor, src_w, src_h)
        bx0, by0, bx1, by1 = box
        nx = (ex - bx0) / max(1.0, bx1 - bx0)
        ny = (ey - by0) / max(1.0, by1 - by0)
        margin = min(nx, ny, 1.0 - nx, 1.0 - ny)
        if best is None or margin > best[0]:
            best = (margin, box, (nx, ny), factor, attempt)
        if eye_margin <= nx <= 1.0 - eye_margin and eye_margin <= ny <= 1.0 - eye_margin:
            return box, (float(nx), float(ny)), {
                "scale": float(factor),
                "dx_frac": float(dx / base_w),
                "dy_frac": float(dy / base_h),
                "attempts": int(attempt),
            }
    # Degenerate fallback: centre the crop on the eye with the base size.
    box = make_crop_box(ex, ey, base_w, src_w, src_h)
    bx0, by0, bx1, by1 = box
    nx = (ex - bx0) / max(1.0, bx1 - bx0)
    ny = (ey - by0) / max(1.0, by1 - by0)
    return box, (float(nx), float(ny)), {
        "scale": 1.0,
        "dx_frac": 0.0,
        "dy_frac": 0.0,
        "attempts": int(tries + 1),
        "fallback": True,
    }


# ---------------------------------------------------------------------------
# Tensor / augmentation helpers
# ---------------------------------------------------------------------------


def to_tensor(image: Image.Image) -> torch.Tensor:
    array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


def _srgb_to_linear(value: torch.Tensor) -> torch.Tensor:
    return torch.where(
        value <= 0.04045,
        value / 12.92,
        ((value + 0.055) / 1.055).pow(2.4),
    )


def _linear_to_srgb(value: torch.Tensor) -> torch.Tensor:
    value = torch.clamp(value, 0.0, 1.0)
    return torch.where(
        value <= 0.0031308,
        value * 12.92,
        1.055 * value.pow(1.0 / 2.4) - 0.055,
    )


def apply_lowlight_iso(image: torch.Tensor, rng: random.Random) -> torch.Tensor:
    """Linear-light underexposure plus deterministic shot/read noise."""
    ev = -rng.uniform(0.6, 2.2)
    shot_k = rng.uniform(0.004, 0.012)
    read_sigma = rng.uniform(0.002, 0.006)
    generator = np.random.default_rng(rng.getrandbits(32))
    linear = _srgb_to_linear(image) * (2.0 ** ev)
    sigma = torch.sqrt(torch.clamp(linear, min=0.0) * shot_k) + read_sigma
    noise = torch.from_numpy(
        generator.standard_normal((image.shape[1], image.shape[2], 3), dtype=np.float32)
    ).permute(2, 0, 1)
    noisy = linear + noise * sigma
    return torch.clamp(_linear_to_srgb(noisy), 0.0, 1.0)


def _line_psf(length: float, angle_deg: float, size: int = 13) -> np.ndarray:
    kernel = np.zeros((size, size), dtype=np.float64)
    theta = math.radians(angle_deg)
    centre = (size - 1) / 2.0
    samples = max(8, int(length * 6))
    for t in np.linspace(-length / 2.0, length / 2.0, samples):
        x = centre + math.cos(theta) * t
        y = centre + math.sin(theta) * t
        x0, y0 = int(math.floor(x)), int(math.floor(y))
        fx, fy = x - x0, y - y0
        for yy, wy in ((y0, 1.0 - fy), (y0 + 1, fy)):
            for xx, wx in ((x0, 1.0 - fx), (x0 + 1, fx)):
                if 0 <= yy < size and 0 <= xx < size:
                    kernel[yy, xx] += wy * wx
    total = kernel.sum()
    return kernel / total if total else kernel


def _gauss_psf(sigma: float, size: int = 7) -> np.ndarray:
    axis = np.arange(size) - (size - 1) / 2.0
    xx, yy = np.meshgrid(axis, axis)
    kernel = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
    return kernel / kernel.sum()


def apply_motion_defocus(image: torch.Tensor, rng: random.Random) -> torch.Tensor:
    """Directional motion blur plus a small defocus kernel."""
    length = rng.uniform(3.0, 8.0)
    angle = rng.uniform(-12.0, 12.0)
    sigma = rng.uniform(0.35, 0.9)
    motion = torch.from_numpy(_line_psf(length, angle).astype(np.float32))[None, None]
    defocus = torch.from_numpy(_gauss_psf(sigma).astype(np.float32))[None, None]
    motion = motion.repeat(3, 1, 1, 1)
    defocus = defocus.repeat(3, 1, 1, 1)
    with torch.inference_mode():
        value = image[None]
        value = F.pad(value, (6, 6, 6, 6), mode="replicate")
        value = F.conv2d(value, motion, groups=3)
        value = F.pad(value, (3, 3, 3, 3), mode="replicate")
        value = F.conv2d(value, defocus, groups=3)
    return torch.clamp(value[0], 0.0, 1.0)


def _branch_overlay(rng: random.Random, width: int = OUT_W, height: int = OUT_H) -> Image.Image:
    scale = 4
    canvas = Image.new("RGBA", (width * scale, height * scale), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    branches = rng.randint(1, 2)
    for _ in range(branches):
        # A slightly curved twig crossing the tile, not a straight synthetic bar.
        edge = rng.randrange(4)
        if edge == 0:
            start = (-0.05 * width, rng.uniform(0.1, 0.9) * height)
            end = (1.05 * width, rng.uniform(0.1, 0.9) * height)
        elif edge == 1:
            start = (rng.uniform(0.1, 0.9) * width, -0.05 * height)
            end = (rng.uniform(0.1, 0.9) * width, 1.05 * height)
        elif edge == 2:
            start = (1.05 * width, rng.uniform(0.1, 0.9) * height)
            end = (-0.05 * width, rng.uniform(0.1, 0.9) * height)
        else:
            start = (rng.uniform(0.1, 0.9) * width, 1.05 * height)
            end = (rng.uniform(0.1, 0.9) * width, -0.05 * height)
        mid_a = (
            start[0] * 0.65 + end[0] * 0.35 + rng.uniform(-0.10, 0.10) * width,
            start[1] * 0.65 + end[1] * 0.35 + rng.uniform(-0.10, 0.10) * height,
        )
        mid_b = (
            start[0] * 0.32 + end[0] * 0.68 + rng.uniform(-0.10, 0.10) * width,
            start[1] * 0.32 + end[1] * 0.68 + rng.uniform(-0.10, 0.10) * height,
        )
        points = [start, mid_a, mid_b, end]
        base_width = rng.uniform(4.0, 10.0) * scale
        alpha = rng.randint(205, 246)
        colour = (
            rng.randint(18, 44),
            rng.randint(14, 36),
            rng.randint(10, 28),
            alpha,
        )
        for index in range(len(points) - 1):
            taper = 1.0 - 0.30 * (index / max(1, len(points) - 2))
            p0 = (points[index][0] * scale, points[index][1] * scale)
            p1 = (points[index + 1][0] * scale, points[index + 1][1] * scale)
            draw.line([p0, p1], fill=colour, width=max(1, int(base_width * taper)))
        # Small dead twigs.
        for _ in range(rng.randint(2, 4)):
            anchor = points[rng.randrange(len(points))]
            angle = rng.uniform(-1.4, 1.4)
            length = rng.uniform(0.05, 0.16) * width
            tip = (
                anchor[0] + math.cos(angle) * length,
                anchor[1] + math.sin(angle) * length,
            )
            draw.line(
                [(anchor[0] * scale, anchor[1] * scale), (tip[0] * scale, tip[1] * scale)],
                fill=colour,
                width=max(1, int(base_width * 0.28)),
            )
    canvas = canvas.resize((width, height), _LANCZOS).filter(ImageFilter.GaussianBlur(0.35))
    return canvas


def apply_branch_occlusion(image: torch.Tensor, rng: random.Random) -> torch.Tensor:
    overlay = _branch_overlay(rng, image.shape[2], image.shape[1])
    array = (torch.clamp(image, 0.0, 1.0).permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    background = Image.fromarray(array, "RGB").convert("RGBA")
    composited = Image.alpha_composite(background, overlay).convert("RGB")
    return to_tensor(composited)


def apply_brightness_contrast(image: torch.Tensor, rng: random.Random) -> torch.Tensor:
    gain = rng.uniform(0.85, 1.15)
    contrast = rng.uniform(0.90, 1.10)
    value = (image - 0.5) * contrast + 0.5
    return torch.clamp(value * gain, 0.0, 1.0)


def flip_image_target(
    image: torch.Tensor, target: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Horizontal flip with the exact ``x -> 1-x`` target transform."""
    flipped_image = torch.flip(image, dims=[2])
    flipped_target = target.clone()
    flipped_target[2] = 1.0 - flipped_target[2]
    return flipped_image, flipped_target


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


class BirdHeadZoomDataset(Dataset):
    """96x64 bird-head zoom positives plus real / CUB / COCO hard negatives.

    Parameters
    ----------
    split:
        ``train``, ``val`` or ``test``.  The manifest split is authoritative;
        the loader never mixes files from different splits.
    negative_fraction:
        Only used for ``train``.  Sample negatives so that at most this
        fraction of the epoch is negative (default 0.5).  ``None`` keeps all.
    augment:
        Photometric / branch augmentation.  Defaults to true only for train.
    force_flip:
        ``True``/``False`` force the horizontal flip, ``None`` uses the seeded
        coin toss when augmentation is on.
    """

    def __init__(
        self,
        split: str = "train",
        *,
        root: str | Path | None = None,
        out_w: int = OUT_W,
        out_h: int = OUT_H,
        include_negatives: bool = True,
        negative_fraction: float | None = 0.5,
        augment: bool | None = None,
        seed: int = 0xB12D,
        jitter_translate: float = 0.20,
        jitter_scale: float = 0.25,
        force_flip: bool | None = None,
        branch_prob: float = 0.35,
    ) -> None:
        if split not in SPLITS:
            raise ValueError(f"unknown split {split!r}")
        self.split = split
        self.root = Path(root) if root else BIRD_HEAD_ROOT
        self.out_w = int(out_w)
        self.out_h = int(out_h)
        self.augment = (split == "train") if augment is None else bool(augment)
        self.seed = int(seed)
        self.jitter_translate = float(jitter_translate)
        self.jitter_scale = float(jitter_scale)
        self.force_flip = force_flip
        self.branch_prob = float(branch_prob)
        self.epoch = 0
        self._worker_rngs: dict[int, random.Random] = {}

        positive_path = self.root / f"bird_head_{split}.jsonl"
        if not positive_path.exists():
            raise FileNotFoundError(
                f"missing {positive_path}; run selftrain/train/build_bird_head_zoom.py first"
            )
        self.positive_rows = read_jsonl(positive_path)
        for row in self.positive_rows:
            row.setdefault("label", 1)
            row.setdefault("kind", "pos")
        self.negative_rows: list[dict[str, Any]] = []
        negative_path = self.root / f"hard_neg_{split}.jsonl"
        if include_negatives and negative_path.exists():
            self.negative_rows = read_jsonl(negative_path)
            for row in self.negative_rows:
                row["label"] = 0
                row["kind"] = "neg"
        if not self.positive_rows:
            raise RuntimeError(f"empty positive manifest {positive_path}")

        self.negative_fraction = (
            float(negative_fraction) if split == "train" and negative_fraction is not None else None
        )
        if self.negative_fraction is not None and not 0.0 <= self.negative_fraction < 1.0:
            raise ValueError("negative_fraction must be in [0, 1)")
        self._negative_per_epoch = self._negative_count_for_epoch(self.negative_fraction)
        self.rows = self._compose_rows(self.epoch)

    # -- epoch / sampling ---------------------------------------------------

    def _negative_count_for_epoch(self, fraction: float | None) -> int:
        if not self.negative_rows:
            return 0
        # Validation/test loaders expose the entire hard-negative pool by
        # default; only the training loader sub-samples it.
        if self.split != "train":
            return len(self.negative_rows)
        if fraction is None:
            return len(self.negative_rows)
        if fraction <= 0.0:
            return 0
        if fraction >= 1.0:
            return len(self.negative_rows)
        positives = len(self.positive_rows)
        count = int(round(positives * fraction / (1.0 - fraction)))
        return min(len(self.negative_rows), max(0, count))

    def _compose_rows(self, epoch: int) -> list[dict[str, Any]]:
        count = self._negative_count_for_epoch(self.negative_fraction)
        if count <= 0:
            sampled: list[dict[str, Any]] = []
        elif count >= len(self.negative_rows):
            sampled = list(self.negative_rows)
        else:
            rng = random.Random(self.seed ^ ((epoch + 1) * 0x9E3779B1))
            sampled = rng.sample(self.negative_rows, count)
        return list(self.positive_rows) + sampled

    def set_epoch(self, epoch: int) -> None:
        """Resample the train negatives once per epoch (deterministic)."""
        self.epoch = int(epoch)
        if self.split == "train" and self.negative_fraction is not None:
            self.rows = self._compose_rows(self.epoch)
        self._worker_rngs.clear()

    def __len__(self) -> int:
        return len(self.rows)

    def _rng_for(self, index: int) -> random.Random:
        info = torch.utils.data.get_worker_info()
        worker = int(info.id) if info is not None else 0
        key = worker
        if key not in self._worker_rngs:
            self._worker_rngs[key] = random.Random(
                (self.seed ^ (index + 1) * 0x9E3779B1 ^ (self.epoch + 1) * 0x85EBCA6B)
                & 0xFFFFFFFF
            )
        # Re-seed per sample; avoids order-dependent duplicate streams in a
        # worker while remaining fully reproducible for a given epoch.
        self._worker_rngs[key].seed(
            (self.seed ^ (index + 1) * 0x9E3779B1 ^ (self.epoch + 1) * 0x85EBCA6B ^ worker * 0xC2B2AE35)
            & 0xFFFFFFFF
        )
        return self._worker_rngs[key]

    # -- per-sample loading -------------------------------------------------

    def _apply_common_augment(
        self, image: torch.Tensor, target: torch.Tensor, rng: random.Random, positive: bool
    ) -> torch.Tensor:
        if not self.augment:
            return image
        if rng.random() < 0.40:
            if rng.random() < 0.5:
                image = apply_lowlight_iso(image, rng)
            else:
                image = apply_brightness_contrast(image, rng)
        else:
            image = apply_brightness_contrast(image, rng)
        if rng.random() < 0.30:
            image = apply_motion_defocus(image, rng)
        if rng.random() < self.branch_prob:
            image = apply_branch_occlusion(image, rng)
        return torch.clamp(image, 0.0, 1.0)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        rng = self._rng_for(index)
        label = int(row.get("label", 1))
        positive = label == 1
        flipped = False
        meta: dict[str, Any] = {
            "sample_id": row.get("sample_id", f"{self.split}_{index:06d}"),
            "source": row.get("source", "cub"),
            "split": self.split,
            "label": label,
            "positive": positive,
            "index": int(index),
        }
        if positive:
            visible = int(row.get("eye_visible", 1))
            if row.get("eval_crop") and self.split != "train":
                crop_path = resolve_path(row["eval_crop"]["path"])
                image = to_tensor(load_rgb(crop_path))
                eye = row["eval_crop"]["eye_primary_norm"]
                eye_x, eye_y = float(eye[0]), float(eye[1])
                if not visible:
                    eye_x, eye_y = 0.5, 0.5
                meta.update(
                    {
                        "image_id": row.get("image_id"),
                        "image_path": relative_path(crop_path),
                        "crop_box": row["eval_crop"].get("crop_box"),
                        "eval_crop": True,
                        "eyes_norm": row["eval_crop"].get("eyes_norm"),
                        "eye_visible": visible,
                    }
                )
            else:
                image_path = resolve_path(row["image_path"])
                image_src = load_rgb(image_path)
                box, (eye_x, eye_y), jitter_meta = jitter_crop_box(
                    row["head_box"],
                    row["eye_primary"],
                    image_src.size,
                    rng,
                    translate=self.jitter_translate,
                    scale=self.jitter_scale,
                    eye_margin=0.03 if visible else 0.0,
                )
                image, padded = crop_resize(image_src, box, self.out_w, self.out_h)
                image = to_tensor(image)
                if not visible:
                    eye_x, eye_y = 0.5, 0.5
                meta.update(
                    {
                        "image_id": row.get("image_id"),
                        "image_path": relative_path(image_path),
                        "crop_box": list(box),
                        "padded": padded,
                        "jitter": jitter_meta,
                        "eval_crop": False,
                        "eye_visible": visible,
                    }
                )
            target = torch.tensor([1.0, float(visible), eye_x, eye_y], dtype=torch.float32)
        else:
            image_path = resolve_path(row["image_path"])
            image = to_tensor(load_rgb(image_path).resize((self.out_w, self.out_h), _LANCZOS))
            target = torch.tensor([0.0, 0.0, 0.5, 0.5], dtype=torch.float32)
            meta.update(
                {
                    "source": row.get("source", "hard_negative"),
                    "subtype": row.get("subtype"),
                    "image_id": row.get("source_image_id"),
                    "image_path": relative_path(image_path),
                    "crop_box": row.get("crop_box"),
                }
            )

        # Horizontal flip is applied before photometric augmentation so the
        # target transform is independent of the camera-noise path.
        do_flip = self.force_flip
        if do_flip is None and self.augment:
            do_flip = rng.random() < 0.5
        if do_flip:
            image, target = flip_image_target(image, target)
            flipped = True

        if not positive:
            # Hard negatives have no eye target; keep the sentinel exact.
            target = torch.tensor([0.0, 0.0, 0.5, 0.5], dtype=torch.float32)
        image = self._apply_common_augment(image, target, rng, positive)
        if positive:
            if visible:
                if not (0.0 <= float(target[2]) <= 1.0 and 0.0 <= float(target[3]) <= 1.0):
                    raise AssertionError(
                        f"eye target outside [0,1] for {meta['sample_id']}: {target.tolist()}"
                    )
            elif not torch.allclose(target, torch.tensor([1.0, 0.0, 0.5, 0.5])):
                raise AssertionError(
                    f"no-eye positive lost its masked target for {meta['sample_id']}: {target.tolist()}"
                )
        meta["flipped"] = bool(flipped)
        meta["augmented"] = bool(self.augment)
        return {"image": image, "target": target, "meta": meta}


def collate_bird_head(samples: Sequence[dict[str, Any]]) -> dict[str, Any]:
    images = torch.stack([sample["image"] for sample in samples], dim=0)
    targets = torch.stack([sample["target"] for sample in samples], dim=0)
    return {
        "image": images,
        "target": targets,
        "meta": [sample["meta"] for sample in samples],
    }


# ---------------------------------------------------------------------------
# Self-check
# ---------------------------------------------------------------------------


def _check_manifest(root: Path, split: str) -> list[dict[str, Any]]:
    positive_path = root / f"bird_head_{split}.jsonl"
    if not positive_path.exists():
        raise FileNotFoundError(positive_path)
    return read_jsonl(positive_path)


def run_self_check(
    root: str | Path | None = None,
    *,
    samples: int = 96,
    verbose: bool = True,
) -> dict[str, Any]:
    """py_compile-friendly, no-training self-check used by Stage 1A."""
    root = Path(root) if root else BIRD_HEAD_ROOT
    report: dict[str, Any] = {"root": str(root), "splits": {}}
    for split in SPLITS:
        rows = _check_manifest(root, split)
        dataset = BirdHeadZoomDataset(
            split,
            root=root,
            negative_fraction=None if split != "train" else 0.5,
            augment=False,
        )
        val_dataset = BirdHeadZoomDataset(split, root=root, augment=False)
        limit = min(samples, len(dataset))
        indices = list(range(0, len(dataset), max(1, len(dataset) // limit)))[:limit]
        eye_values: list[tuple[float, float]] = []
        negatives = 0
        no_eye_positives = 0
        for index in indices:
            sample = dataset[index]
            image = sample["image"]
            target = sample["target"]
            if tuple(image.shape) != (3, OUT_H, OUT_W):
                raise AssertionError(f"{split}[{index}] image shape {tuple(image.shape)}")
            if not torch.isfinite(image).all():
                raise AssertionError(f"{split}[{index}] non-finite image")
            if int(target[0]) == 1:
                if int(target[1]) == 1:
                    eye_x, eye_y = float(target[2]), float(target[3])
                    if not (0.0 <= eye_x <= 1.0 and 0.0 <= eye_y <= 1.0):
                        raise AssertionError(f"{split}[{index}] eye outside [0,1]: {eye_x},{eye_y}")
                    eye_values.append((eye_x, eye_y))
                else:
                    no_eye_positives += 1
                    if not torch.allclose(target, torch.tensor([1.0, 0.0, 0.5, 0.5])):
                        raise AssertionError(f"{split}[{index}] bad no-eye target {target.tolist()}")
            else:
                negatives += 1
                if not torch.allclose(target, torch.tensor([0.0, 0.0, 0.5, 0.5])):
                    raise AssertionError(f"{split}[{index}] bad negative target {target.tolist()}")

        # Flip involution and forced-flip target symmetry on a positive row.
        positive_index = next(
            (i for i, row in enumerate(dataset.rows) if int(row.get("label", 1)) == 1),
            None,
        )
        if positive_index is None:
            raise AssertionError(f"{split} has no positive rows")
        base = dataset[positive_index]
        flipped = flip_image_target(base["image"], base["target"])
        restored = flip_image_target(flipped[0], flipped[1])
        if not torch.allclose(base["image"], restored[0], atol=0.0, rtol=0.0):
            raise AssertionError(f"{split} flip image is not an involution")
        if not torch.allclose(base["target"], restored[1], atol=1e-6, rtol=0.0):
            raise AssertionError(f"{split} flip target is not an involution")
        # The dataset's own forced flip must agree with the explicit transform.
        forced = BirdHeadZoomDataset(
            split, root=root, augment=False, force_flip=True, negative_fraction=None
        )
        forced_sample = forced[positive_index]
        if not torch.allclose(flipped[0], forced_sample["image"], atol=0.0, rtol=0.0):
            raise AssertionError(f"{split} forced flip image mismatch")
        if abs(float(flipped[1][2]) - float(forced_sample["target"][2])) > 1e-6:
            raise AssertionError(f"{split} forced flip eye_x mismatch")
        if abs((1.0 - float(base["target"][2])) - float(forced_sample["target"][2])) > 1e-6:
            raise AssertionError(f"{split} x -> 1-x symmetry failed")
        # Determinism: a second dataset instance must return the same pixels.
        repeat = val_dataset[positive_index]
        if not torch.equal(base["image"], repeat["image"]):
            raise AssertionError(f"{split} deterministic eval crop mismatch")

        loader = DataLoader(
            dataset,
            batch_size=min(8, len(dataset)),
            shuffle=False,
            num_workers=0,
            collate_fn=collate_bird_head,
        )
        batch = next(iter(loader))
        if batch["image"].shape[1:] != (3, OUT_H, OUT_W):
            raise AssertionError(f"{split} batch image shape {tuple(batch['image'].shape)}")
        if batch["image"].dtype != torch.float32 or batch["target"].dtype != torch.float32:
            raise AssertionError(f"{split} batch dtype mismatch")
        if not torch.isfinite(batch["image"]).all():
            raise AssertionError(f"{split} batch has non-finite values")
        augmented_batch_shape = None
        if split == "train":
            augmented = BirdHeadZoomDataset(
                split, root=root, augment=True, negative_fraction=0.5
            )
            aug_loader = DataLoader(
                augmented,
                batch_size=min(8, len(augmented)),
                shuffle=False,
                num_workers=0,
                collate_fn=collate_bird_head,
            )
            aug_batch = next(iter(aug_loader))
            if aug_batch["image"].shape[1:] != (3, OUT_H, OUT_W):
                raise AssertionError(f"{split} augmented batch shape {tuple(aug_batch['image'].shape)}")
            if not torch.isfinite(aug_batch["image"]).all():
                raise AssertionError(f"{split} augmented batch has non-finite values")
            for target in aug_batch["target"]:
                if int(target[0]) == 1 and int(target[1]) == 1:
                    if not (
                        0.0 <= float(target[2]) <= 1.0 and 0.0 <= float(target[3]) <= 1.0
                    ):
                        raise AssertionError(f"{split} augmented eye outside [0,1]: {target.tolist()}")
                elif int(target[0]) == 1 and not torch.allclose(
                    target, torch.tensor([1.0, 0.0, 0.5, 0.5])
                ):
                    raise AssertionError(f"{split} augmented no-eye target drift: {target.tolist()}")
            augmented_batch_shape = list(aug_batch["image"].shape)
        report["splits"][split] = {
            "rows": len(dataset),
            "positives": len(dataset.positive_rows),
            "negative_pool": len(dataset.negative_rows),
            "sampled_rows": len(dataset.rows),
            "checked": len(indices),
            "checked_positive": len(eye_values),
            "checked_no_eye_positive": no_eye_positives,
            "checked_negative": negatives,
            "batch_shape": list(batch["image"].shape),
            "augmented_batch_shape": augmented_batch_shape,
            "eye_min": [min(v[0] for v in eye_values), min(v[1] for v in eye_values)] if eye_values else None,
            "eye_max": [max(v[0] for v in eye_values), max(v[1] for v in eye_values)] if eye_values else None,
            "flip_symmetry": True,
        }
        if verbose:
            print(
                f"[self-check] {split:5s} rows={len(dataset):6d} pos={len(dataset.positive_rows):6d} "
                f"neg_pool={len(dataset.negative_rows):6d} checked={len(indices):3d} "
                f"batch={tuple(batch['image'].shape)} flip=OK"
            )
    report["passed"] = True
    if verbose:
        print("[self-check] PASS: all positive eyes in [0,1], flip symmetry exact, batch OK")
    return report


def manifest_summary(root: str | Path | None = None) -> dict[str, Any]:
    root = Path(root) if root else BIRD_HEAD_ROOT
    path = root / "manifest.json"
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=BIRD_HEAD_ROOT)
    parser.add_argument("--check", action="store_true", help="run the Stage-1A self-check")
    parser.add_argument("--samples", type=int, default=96)
    parser.add_argument("--summary", action="store_true", help="print manifest.json")
    args = parser.parse_args(argv)
    if args.summary:
        print(json.dumps(manifest_summary(args.root), indent=2, ensure_ascii=False))
        return 0
    if args.check or not any((args.check, args.summary)):
        run_self_check(args.root, samples=args.samples)
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
