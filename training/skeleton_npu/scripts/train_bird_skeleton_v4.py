#!/usr/bin/env python3
"""
train_bird_skeleton_v4.py -- Bird 0x20 v4: 8-class full-anatomy schema.

v4 ConvNeXt-Small-FPN teacher (CUB 15 parts + NABirds 11 parts + 25% negatives) -> pseudo
labels (real-Z8 train split, COCO wild birds, NABirds legs) -> 5-branch ACB-RepVGG student
(stock backbone, KD, EMA, training-only AuxBirdV4Head, eye-cell ranking, intra-bird
anti-drift, rotation + foliage augmentation, 2 mining rounds) -> fold -> INT16 range
alignment -> QAT -> export.  The deploy graph is the stock 15-conv bird_0x20 graph.

Classes: eye, head_box, beak, crown_nape, wing, legs_feet, tail, bird_body.
The real-Z8 eval split is never used for training or pseudo-labelling.

Smoke:  python train_bird_skeleton_v4.py --smoke --steps 2
Full:   python train_bird_skeleton_v4.py
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("TORCH_HOME", os.path.join(os.environ.get("Z8_TRAIN_ROOT", "."), "cache", "torch"))
os.environ.setdefault("CUDA_CACHE_PATH", os.path.join(os.environ.get("Z8_TRAIN_ROOT", "."), "cache", "cuda"))
os.environ.setdefault("TEMP", os.path.join(os.environ.get("Z8_TRAIN_ROOT", "."), "cache", "tmp"))
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"          # inherited by loader workers
sys.dont_write_bytecode = True
os.makedirs(os.environ["TEMP"], exist_ok=True)

import argparse                                                  # noqa: E402
import json                                                      # noqa: E402
import math                                                      # noqa: E402
import time                                                      # noqa: E402
from collections import defaultdict                              # noqa: E402
from functools import partial                                    # noqa: E402
from pathlib import Path                                         # noqa: E402
from typing import Any, Dict, List, Optional, Sequence           # noqa: E402

import numpy as np                                               # noqa: E402
import torch                                                     # noqa: E402
import torch.nn as nn                                            # noqa: E402
import torch.nn.functional as F                                  # noqa: E402
from PIL import Image, ImageDraw, ImageFilter                    # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as C                                              # noqa: E402
import repvgg_kd as R                                            # noqa: E402
import train_bird_skeleton_v2 as V2                              # noqa: E402
import train_bird_skeleton_v3 as V3                              # noqa: E402
from prepare_z8_real_birds import (                              # noqa: E402
    DATA_DIR, SMOKE_DATA_DIR, load_manifest, record_arrays,
)
from train_bird_skeleton import CUBBirdDataset                   # noqa: E402
from train_people_skeleton_v2 import (                           # noqa: E402
    NegImageDataset, _even_subset, _fast_to_np2k_input, _load_rgb,
)
from yuv420_augment import (                                     # noqa: E402
    augment_sample, bark_strip_occlusion, random_horizontal_flip, random_scale_crop_shift,
)

VARIANT = "bird_0x20"
CLASSES = ("eye", "head_box", "beak", "crown_nape", "wing", "legs_feet", "tail", "bird_body")
CLS_WEIGHTS = (1.50, 1.25, 1.25, 1.20, 1.35, 1.35, 1.30, 1.30)
W, H = 384, 256
GRIDS = ((16, 24, 16.0), (8, 12, 32.0))

# canonical anatomy = CUB 15 parts, 0-indexed
N_PTS = 15
BACK, BEAK, BELLY, BREAST, CROWN, FOREHEAD, L_EYE, L_LEG, L_WING, NAPE, R_EYE, R_LEG, \
    R_WING, TAIL, THROAT = range(N_PTS)
EYES, LEGS, WINGS = (L_EYE, R_EYE), (L_LEG, R_LEG), (L_WING, R_WING)
HEAD_PTS = (L_EYE, R_EYE, BEAK, CROWN, FOREHEAD, NAPE, THROAT)
AUX_PTS = (NAPE, THROAT, FOREHEAD, BREAST, BELLY, BACK)
CROWN_ORDER = (CROWN, NAPE, FOREHEAD)
FLIP_PAIRS = ((L_EYE, R_EYE), (L_LEG, R_LEG), (L_WING, R_WING))
NAB_NAMES = {"bill": BEAK, "crown": CROWN, "nape": NAPE, "left eye": L_EYE,
             "right eye": R_EYE, "belly": BELLY, "breast": BREAST, "back": BACK,
             "tail": TAIL, "left wing": L_WING, "right wing": R_WING}
NAB_AUX = tuple(float(p in NAB_NAMES.values()) for p in AUX_PTS)
KP_SIZE = {0: 12.0, 2: 14.0, 3: 18.0, 4: 42.0, 5: 24.0, 6: 48.0}

HEAD_DIST, WING_DIST = V3.HEAD_DIST, V3.WING_DIST
REAL_REPEAT, OFFENDER_REPEAT, DRIFT_SCORE_W = 3, 4, 0.20
FORBIDDEN_EXPORTS = ("bird_skeleton_0x20.bin", "bird_skeleton_0x20_v2.bin",
                     "bird_skeleton_0x20_v3.bin")


# --------------------------------------------------------------------------
# samples and data indices
# --------------------------------------------------------------------------
class Sample:
    """One image.  ``hboxes`` rows of zeros mean "derive from the head points"."""

    def __init__(self, path, pts, vis, boxes, hboxes=None, human: bool = True,
                 has_legs: bool = False, aux_valid: Sequence[float] = (0,) * 6,
                 ignore=(), repeat: int = 1):
        self.path = Path(path)
        self.pts = np.asarray(pts, np.float64).reshape(-1, N_PTS, 2)
        self.vis = np.asarray(vis, np.float64).reshape(-1, N_PTS)
        self.boxes = np.asarray(boxes, np.float64).reshape(-1, 4)
        self.hboxes = (np.zeros_like(self.boxes) if hboxes is None
                       else np.asarray(hboxes, np.float64).reshape(-1, 4))
        self.human, self.has_legs, self.repeat = human, has_legs, repeat
        self.aux_valid = np.asarray(aux_valid, np.float32)
        self.ignore = np.asarray(ignore, np.float64).reshape(-1, 2)

    def eyes(self) -> np.ndarray:
        return self.pts[:, list(EYES)][self.vis[:, list(EYES)] > 0.5].reshape(-1, 2)


def _rows(path: Path) -> List[List[str]]:
    with open(path, "r", encoding="utf-8") as f:
        return [line.split() for line in f if line.strip()]


def _cub_file(name: str) -> Path:
    for d in ("", "parts", "CUB_200_2011", "CUB_200_2011/parts"):
        p = C.CUB_DIR / d / name
        if p.is_file():
            return p
    raise FileNotFoundError(f"CUB file {name} not found under {C.CUB_DIR}")


def load_cub(split: str, max_samples: Optional[int] = None) -> List[Sample]:
    """Same images/boxes/sampling as ``CUBBirdDataset``, with all 15 parts attached."""
    base = CUBBirdDataset(root=C.CUB_DIR, split=split, augment=(split == "train"),
                          max_samples=max_samples, **({"neg_limit": 0} if split == "train" else {}))
    ids = {" ".join(r[1:]).replace("\\", "/"): r[0] for r in _rows(_cub_file("images.txt"))}
    locs: Dict[str, List[List[str]]] = defaultdict(list)
    for r in _rows(_cub_file("part_locs.txt")):
        locs[r[0]].append(r)
    out = []
    for rel, _, _, box in base.items:
        pts, vis = np.zeros((N_PTS, 2)), np.zeros(N_PTS)
        for _, part, x, y, v in locs[ids[str(rel).replace("\\", "/")]]:
            if int(float(v)) > 0:
                pts[int(part) - 1] = (float(x), float(y))
                vis[int(part) - 1] = 1.0
        out.append(Sample(C.CUB_DIR / "images" / rel, pts, vis, box,
                          has_legs=True, aux_valid=(1,) * 6))
    return out


def load_nabirds15() -> Optional[tuple]:
    """``(train, test)`` Sample lists with all 11 NABirds parts, or None if absent."""
    root = V2.NABIRDS_DIR
    if (root / "nabirds" / "images.txt").exists():
        root = root / "nabirds"
    if not (root / "images.txt").exists():
        return None
    names = {r[0]: " ".join(r[1:]).lower() for r in _rows(root / "parts" / "parts.txt")}
    missing = set(NAB_NAMES) - set(names.values())
    if missing:
        raise RuntimeError(f"NABirds parts.txt lacks {sorted(missing)}")
    pts: Dict[str, np.ndarray] = defaultdict(lambda: np.zeros((N_PTS, 2)))
    vis: Dict[str, np.ndarray] = defaultdict(lambda: np.zeros(N_PTS))
    for img_id, part, x, y, v in _rows(root / "parts" / "part_locs.txt"):
        j = NAB_NAMES.get(names.get(part, ""))
        if j is not None and int(v) > 0:
            pts[img_id][j] = (float(x), float(y))
            vis[img_id][j] = 1.0
    boxes = {r[0]: [float(v) for v in r[1:5]] for r in _rows(root / "bounding_boxes.txt")}
    split = {r[0]: int(r[1]) for r in _rows(root / "train_test_split.txt")}
    train: List[Sample] = []
    test: List[Sample] = []
    for row in _rows(root / "images.txt"):
        img_id, rel = row[0], " ".join(row[1:])
        if img_id in vis and img_id in boxes and vis[img_id].sum() >= 3:
            s = Sample(root / "images" / rel, pts[img_id], vis[img_id], boxes[img_id],
                       aux_valid=NAB_AUX)
            (train if split.get(img_id) == 1 else test).append(s)
    return train, test


# --------------------------------------------------------------------------
# geometry
# --------------------------------------------------------------------------
def derive_head_box(pts: np.ndarray, vis: np.ndarray, body: np.ndarray) -> np.ndarray:
    """Tight xywh head box (min 16x16, clamped to the body); zeros if unknown."""
    seen = [j for j in HEAD_PTS if vis[j] > 0.5]
    if not seen or (len(seen) < 2 and seen[0] not in EYES):
        return np.zeros(4)
    lo, hi = pts[seen].min(0), pts[seen].max(0)
    margin = 0.12 * float((hi - lo).max()) + 3.0
    size = np.maximum(hi - lo + 2 * margin, 16.0)
    lo = (lo + hi) / 2 - size / 2
    hi = lo + size
    bx, by, bw, bh = body
    if bw >= 16 and bh >= 16:
        blo, bhi = np.array([bx, by]), np.array([bx + bw, by + bh])
        size = np.minimum(size, bhi - blo)
        lo = np.clip(lo, blo, bhi - size)
        hi = lo + size
    return np.array([lo[0], lo[1], hi[0] - lo[0], hi[1] - lo[1]])


def _ellipse(box: np.ndarray, n: int = 32) -> np.ndarray:
    x, y, w, h = box
    a = np.linspace(0.0, 2 * np.pi, n, endpoint=False)
    return np.stack([x + w / 2 * (1 + np.cos(a)), y + h / 2 * (1 + np.sin(a))], axis=1)


def rotate_fit(img: np.ndarray, kps: np.ndarray, vis: np.ndarray, boxes: np.ndarray,
               angle: float):
    """Rotate about the centre, then shrink/shift so every visible point stays in frame.

    Boxes are recomputed from their rotated inscribed ellipse (much tighter than
    rotating the corners); body/head boxes are also grown to their keypoints.
    """
    h, w = img.shape[:2]
    c = np.array([w / 2.0, h / 2.0])
    t = math.radians(angle)
    rot = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])

    def turn(p):
        return (p - c) @ rot.T + c

    kr = turn(kps.reshape(-1, 2)).reshape(kps.shape)
    rings = [turn(_ellipse(b)) if b[2] > 1 and b[3] > 1 else None for b in boxes]
    groups = [kr[vis > 0.5].reshape(-1, 2)] + [r for r in rings if r is not None]
    cloud = np.concatenate(groups)
    scale, shift = 1.0, np.zeros(2)
    if len(cloud):
        lo, hi = cloud.min(0), cloud.max(0)
        ext = np.maximum(hi - lo, 1.0)
        scale = float(min(1.0, (w - 8) / ext[0], (h - 8) / ext[1]))
        lo_s, hi_s = c + scale * (lo - c), c + scale * (hi - c)
        shift = np.minimum(np.maximum(0.0, 4.0 - lo_s), np.array([w - 4.0, h - 4.0]) - hi_s)

    def place(p):
        return c + scale * (p - c) + shift

    # output -> input affine on a reflect-padded canvas
    pad = 128
    src = np.pad(img, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
    inv = rot.T / scale
    off = c + pad - inv @ (c + shift)
    out = np.asarray(Image.fromarray(src).transform(
        (w, h), Image.AFFINE,
        (inv[0, 0], inv[0, 1], off[0], inv[1, 0], inv[1, 1], off[1]),
        resample=Image.BILINEAR), dtype=np.uint8).copy()
    kr = place(kr)
    vis = vis * ((kr[..., 0] >= 0) & (kr[..., 0] < w) & (kr[..., 1] >= 0) & (kr[..., 1] < h))
    nb = np.zeros_like(boxes)
    for i, ring in enumerate(rings):
        if ring is None:
            continue
        p = place(ring)
        lo, hi = np.clip(p.min(0), 0, [w, h]), np.clip(p.max(0), 0, [w, h])
        nb[i] = (lo[0], lo[1], max(hi[0] - lo[0], 0), max(hi[1] - lo[1], 0))
    return out, kr, vis, nb


def grow_boxes(boxes: np.ndarray, pts: np.ndarray, vis: np.ndarray) -> np.ndarray:
    """Make each body box cover its visible keypoints."""
    out = boxes.copy()
    for i in range(len(out)):
        p = pts[i][vis[i] > 0.5]
        x, y, w, h = out[i]
        if len(p) and w > 1 and h > 1:
            lo = np.minimum((x, y), p.min(0))
            hi = np.maximum((x + w, y + h), p.max(0))
            out[i] = (*lo, *(hi - lo))
    return out


def foliage_occlusion(img: np.ndarray, pts: np.ndarray, vis: np.ndarray, boxes: np.ndarray,
                      rng: np.random.Generator):
    """2-5 soft leaf/petal/branch blobs across body edges or the beak.

    Returns ``(img, vis, hidden_points)``.  Rejected if it would hide every head part.
    """
    cand = [i for i in range(len(boxes)) if boxes[i, 2] > 16 and boxes[i, 3] > 16]
    if not cand:
        return img, vis, np.zeros((0, 2))
    palette = ((60, 120, 40), (110, 160, 55), (40, 90, 35), (225, 110, 160),
               (240, 170, 195), (120, 85, 55))
    base = Image.fromarray(img).convert("RGBA")
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    for _ in range(int(rng.integers(2, 6))):
        i = int(rng.choice(cand))
        x, y, bw, bh = boxes[i]
        if vis[i, BEAK] > 0.5 and rng.random() < 0.2:
            centre = pts[i, BEAK] + rng.normal(0, 5, 2)
        else:
            centre = _ellipse(boxes[i])[int(rng.integers(0, 32))]
        size = math.sqrt(bw * bh)
        major = max(8.0, size * rng.uniform(0.12, 0.30))
        minor = max(3.0, major * rng.uniform(0.18, 0.55))
        a = rng.uniform(0, math.pi)
        e = _ellipse(np.array([-major, -minor, 2 * major, 2 * minor]), 24)
        e = e @ np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]]) + centre
        col = np.clip(np.array(palette[int(rng.integers(0, len(palette)))])
                      + rng.normal(0, 14, 3), 0, 255).astype(int)
        blob = Image.new("RGBA", base.size, (0, 0, 0, 0))
        ImageDraw.Draw(blob).polygon([tuple(p) for p in e.tolist()],
                                     fill=(*col.tolist(), int(rng.integers(200, 256))))
        layer = Image.alpha_composite(
            layer, blob.filter(ImageFilter.GaussianBlur(float(rng.uniform(1.5, 4.5)))))
    alpha = np.asarray(layer)[..., 3] / 255.0
    new_vis, hidden = vis.copy(), []
    for i in range(len(vis)):
        had_head = bool((vis[i, list(HEAD_PTS)] > 0.5).any())
        for j in range(N_PTS):
            if vis[i, j] > 0.5:
                px = int(np.clip(pts[i, j, 0], 0, img.shape[1] - 1))
                py = int(np.clip(pts[i, j, 1], 0, img.shape[0] - 1))
                if alpha[py, px] > 0.75:
                    new_vis[i, j] = 0.0
                    if j in HEAD_PTS:
                        hidden.append(pts[i, j])
        if had_head and not (new_vis[i, list(HEAD_PTS)] > 0.5).any():
            return img, vis, np.zeros((0, 2))
    out = np.asarray(Image.alpha_composite(base, layer).convert("RGB"), dtype=np.uint8).copy()
    return out, new_vis, np.asarray(hidden).reshape(-1, 2)


def legs_ignore_points(box: np.ndarray) -> np.ndarray:
    """Points covering the lower body, where unlabelled legs may be."""
    x, y, w, h = box
    if w <= 4 or h <= 4:
        return np.zeros((0, 2))
    return np.array([(x + fx * w, y + fy * h) for fx in (0.15, 0.38, 0.62, 0.85)
                     for fy in (0.55, 0.78, 1.0)])


# --------------------------------------------------------------------------
# target encoding
# --------------------------------------------------------------------------
def encode_v4(pts, vis, boxes, hboxes, human, ig_head, ig_legs, spec) -> Dict[str, torch.Tensor]:
    items = []
    paf_k = np.zeros((len(pts), 7, 2))
    paf_v = np.zeros((len(pts), 7))
    for i in range(len(pts)):
        bx, by, bw, bh = boxes[i]
        scale = math.sqrt(max(bw * bh, 400.0)) / 140.0 if (bw > 4 and bh > 4) else 1.0
        scale = float(np.clip(scale, 0.55, 1.35))

        def add(cls, j):
            if vis[i, j] > 0.5:
                sz = float(np.clip(KP_SIZE[cls] * scale, 8.0, 64.0))
                items.append((cls, float(pts[i, j, 0]), float(pts[i, j, 1]), sz, sz, 1.0))

        for j in EYES:
            add(0, j)
        add(2, BEAK)
        crown = next((j for j in CROWN_ORDER if vis[i, j] > 0.5), None)
        if crown is not None:
            add(3, crown)
        for j in WINGS:
            add(4, j)
        for j in LEGS:
            add(5, j)
        add(6, TAIL)
        hx, hy, hw, hh = hboxes[i]
        if hw >= 8 and hh >= 8:
            items.append((1, hx + hw / 2, hy + hh / 2, hw, hh, 1.0))
        if bw >= 8 and bh >= 8:
            items.append((7, bx + bw / 2, by + bh / 2, bw, bh, 1.0))
        for k, j in enumerate((L_EYE, R_EYE, BEAK, CROWN, L_WING, R_WING, TAIL)):
            paf_k[i, k], paf_v[i, k] = pts[i, j], vis[i, j]
    t = C.build_box_targets(items, spec, img_w=W, img_h=H)
    for n, (gh, gw, stride) in enumerate(GRIDS, start=1):
        t[f"paf{n}"] = C.build_paf_multi(paf_k, paf_v, C.BIRD_LIMBS, 7, gh, gw, stride)

    order = sorted(range(len(pts)), key=lambda i: -boxes[i, 2] * boxes[i, 3])
    for n, (gh, gw, stride) in enumerate(GRIDS, start=1):
        px, py = V3._cells(gh, gw, stride)

        def near(p, r):
            return np.hypot(px - p[0], py - p[1]) <= r

        def cell(p):
            return (int(np.clip(p[1] / stride, 0, gh - 1)), int(np.clip(p[0] / stride, 0, gw - 1)))

        region = np.zeros((gh, gw), bool)
        blocked = np.zeros((gh, gw), bool)
        off = np.zeros((2, gh, gw), np.float32)
        offw = np.zeros((gh, gw), np.float32)
        heat = np.zeros((len(AUX_PTS), gh, gw), np.float32)
        for i in order:                       # small birds overwrite large ones
            x, y, bw, bh = boxes[i]
            in_box = ((px >= x) & (px <= x + bw) & (py >= y) & (py <= y + bh)
                      if bw >= 8 and bh >= 8 else np.zeros((gh, gw), bool))
            eyes = [pts[i, j] for j in EYES if vis[i, j] > 0.5]
            known = [j for j in HEAD_PTS if vis[i, j] > 0.5]
            if (known if human else eyes):
                region |= in_box
                for j in WINGS + LEGS + (TAIL,):
                    if vis[i, j] > 0.5:
                        region |= near(pts[i, j], WING_DIST)
            else:
                blocked |= in_box
            for j in (L_EYE, R_EYE, BEAK, CROWN, NAPE, FOREHEAD):
                if vis[i, j] > 0.5:
                    blocked |= near(pts[i, j], HEAD_DIST)
            hx, hy, hw, hh = hboxes[i]
            if hw > 0 and hh > 0:
                blocked |= (px >= hx) & (px <= hx + hw) & (py >= hy) & (py <= hy + hh)
            if eyes:
                on = in_box.copy()
                for j in range(N_PTS):
                    if j not in EYES and vis[i, j] > 0.5:
                        on[cell(pts[i, j])] = True
                e = np.stack(eyes)
                d = np.stack([np.hypot(px - p[0], py - p[1]) for p in e])
                nearest = e[d.argmin(0)]
                off[0][on] = ((nearest[..., 0] - px) / 64.0)[on]
                off[1][on] = ((nearest[..., 1] - py) / 64.0)[on]
                offw[on] = 1.0
            for c, j in enumerate(AUX_PTS):
                if vis[i, j] > 0.5:
                    d2 = (px - pts[i, j, 0]) ** 2 + (py - pts[i, j, 1]) ** 2
                    heat[c] = np.maximum(heat[c], np.exp(-d2 / (2 * (0.75 * stride) ** 2)))
                    heat[c][cell(pts[i, j])] = 1.0
        for p in ig_head:
            blocked |= near(p, HEAD_DIST)

        ig = np.zeros((len(CLASSES), gh, gw), np.float32)
        for p in ig_head:
            ig[0:4][:, near(p, HEAD_DIST)] = 1.0
        for p, r in ig_legs:
            ig[5][near(p, r)] = 1.0
        t[f"intra{n}"] = torch.from_numpy(region & ~blocked)
        t[f"ig{n}"] = torch.from_numpy(ig)
        t[f"off{n}"] = torch.from_numpy(off)
        t[f"offw{n}"] = torch.from_numpy(offw)
        t[f"aux{n}"] = torch.from_numpy(heat)

    eyecell = np.zeros((16, 24), bool)
    for i in range(len(pts)):
        for j in EYES:
            x, y = pts[i, j]
            if vis[i, j] > 0.5 and 0 <= x < W and 0 <= y < H:
                eyecell[int(y / 16), int(x / 16)] = True
    t["eyecell"] = torch.from_numpy(eyecell)
    return t


class BirdV4Dataset(V2.BirdV2Dataset):
    """Full-anatomy samples + 25% negatives, with rotation and foliage occlusion."""

    def __init__(self, samples: Sequence[Sample], neg_coco, neg_bird, seed: int = 0):
        super().__init__([], neg_coco, neg_bird, seed=seed)
        self.samples = list(samples)
        self.offenders: set = set()
        self._reindex()

    def _reindex(self) -> None:
        self.index: List[int] = []
        for i, s in enumerate(self.samples):
            n = s.repeat * (OFFENDER_REPEAT if str(s.path) in self.offenders else 1)
            self.index += [i] * n

    def add_offenders(self, paths: Sequence[str]) -> None:
        self.offenders.update(paths)
        self._reindex()

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, key) -> Dict[str, Any]:
        epoch, pos = key if isinstance(key, tuple) else (0, key)
        rng = np.random.default_rng(self.seed * 100003 + epoch * 999983 + pos)
        use_neg = rng.random() < self.neg_prob
        if use_neg:
            pool = self.neg_pools[int(rng.integers(0, len(self.neg_pools)))]
            img = _load_rgb(pool[int(rng.integers(0, len(pool)))])
            s = Sample("neg", [], [], [], aux_valid=(1,) * 6)
        else:
            s = self.samples[self.index[pos]]
            img = _load_rgb(s.path)

        n, n_head_ig = len(s.pts), len(s.ignore)
        legs = ([] if s.has_legs else [p for b in s.boxes for p in legs_ignore_points(b)])
        extra = np.concatenate([s.ignore, np.asarray(legs).reshape(-1, 2)])
        # ignore points ride through the geometry as one-point instances
        ek = np.zeros((len(extra), N_PTS, 2))
        ev = np.zeros((len(extra), N_PTS))
        ek[:, 0], ev[:, 0] = extra, 1.0
        kps = np.concatenate([s.pts, ek])
        vis = np.concatenate([s.vis, ev])
        boxes = np.concatenate([s.boxes, s.hboxes])

        img, kps, vis, boxes, _ = random_scale_crop_shift(
            img, kps, vis, boxes, out_size=(W, H), scale_range=(0.60, 1.35),
            distant_prob=0.0 if use_neg else 0.28, distant_scale=(0.25, 0.65), rng=rng)
        roll = rng.random()
        if roll < 0.40:
            angle = (float(rng.uniform(35, 150)) * (1 if rng.random() < 0.5 else -1)
                     if roll < 0.25 else float(rng.uniform(-25, 25)))
            img, kps, vis, boxes = rotate_fit(img, kps, vis, boxes, angle)
        img, kps, vis, boxes, _ = random_horizontal_flip(
            img, kps, vis, boxes, flip_pairs=FLIP_PAIRS, rng=rng, p=0.5)

        ig_head = kps[n:n + n_head_ig][vis[n:n + n_head_ig] > 0.5].reshape(-1, 2)
        ig_legs = kps[n + n_head_ig:][vis[n + n_head_ig:] > 0.5].reshape(-1, 2)
        kps, vis = kps[:n], vis[:n]
        body, hb = boxes[:n].copy(), boxes[n:].copy()
        body = grow_boxes(body, kps, vis)

        if n and rng.random() < 0.25:
            img, vis, hidden = foliage_occlusion(img, kps, vis, body, rng)
            ig_head = np.concatenate([ig_head, hidden])
        if n and rng.random() < 0.20:
            protect = (BEAK, L_EYE, R_EYE) if rng.random() < 0.5 else ()
            img, kps, vis, _ = bark_strip_occlusion(
                img, kps, vis, rng=rng, n_strips=1, width_range=(0.06, 0.16), protect=protect)
        img, kps, vis, _ = augment_sample(img, kps, vis, rng=rng, enable_bark=False)

        for i in range(n):
            if not (hb[i, 2] >= 4 and hb[i, 3] >= 4):
                hb[i] = derive_head_box(kps[i], vis[i], body[i])
        legs_r = max([12.0] + [float(max(b[2], b[3])) / 7.0 for b in body])
        t = encode_v4(kps, vis, body, hb, s.human, ig_head,
                      [(p, legs_r) for p in ig_legs], self.spec)
        return {"image": torch.from_numpy(_fast_to_np2k_input(img)), **t,
                "auxv": torch.from_numpy(s.aux_valid.copy()),
                "is_neg": torch.tensor(float(use_neg), dtype=torch.float32)}


# --------------------------------------------------------------------------
# training-only auxiliary head
# --------------------------------------------------------------------------
class AuxBirdV4Head(nn.Module):
    """Body-to-eye offset (2 ch) + torso/head part heatmaps (6 ch); never deployed."""

    def __init__(self, fine_c: int, coarse_c: int, hidden: int = 64):
        super().__init__()

        def branch(c_in):
            net = nn.Sequential(nn.Conv2d(c_in, hidden, 3, 1, 1), nn.SiLU(),
                                nn.Conv2d(hidden, 2 + len(AUX_PTS), 1))
            nn.init.normal_(net[2].weight, 0.0, 0.01)
            nn.init.zeros_(net[2].bias)
            with torch.no_grad():
                net[2].bias[2:] = -4.0
            return net

        self.fine = branch(fine_c)
        self.coarse = branch(coarse_c)

    def forward(self, f1: torch.Tensor, f2: torch.Tensor):
        return self.fine(f1), self.coarse(f2)


class RepBirdV4Net(R.RepZ8SkeletonNet):
    """``to_deploy_z8net()`` copies only trunk/heads/PAF, so ``aux`` is dropped."""

    def __init__(self, variant: str = VARIANT, kd_dim: int = 256):
        super().__init__(variant, use_paf_aux=True, kd_dim=kd_dim)
        self.aux = AuxBirdV4Head(self.spec.layer(12).c_out,
                                 self.spec.layer(self.coarse_num).c_out)

    def forward(self, x: torch.Tensor) -> Dict[str, Any]:
        out = super().forward(x)
        out["aux1"], out["aux2"] = self.aux(out["feat1"], out["feat2"])
        return out


# --------------------------------------------------------------------------
# losses
# --------------------------------------------------------------------------
_STEP: Dict[str, torch.Tensor] = {}
EXTRA_KEYS = ("intra1", "intra2", "eyecell", "off1", "off2", "offw1", "offw2",
              "aux1", "aux2", "auxv")


def eye_rank_loss(out, targets, n_classes: int, margin: float = 0.25) -> torch.Tensor:
    """The true eye cell must outscore its 8 neighbours (other eye cells excluded)."""
    pred = C.split_head(out["head1"].float(), n_classes)
    p = (torch.sigmoid(pred[:, :, 4]) * torch.sigmoid(pred[:, :, 5])).amax(1)
    eye = targets["eyecell"].bool()
    if not bool(eye.any()):
        return p.sum() * 0.0
    # eye cells (incl. the centre itself) are zeroed, so max-pool = best true neighbour
    nbr = F.max_pool2d((p * (~eye).float())[:, None], 3, 1, 1)[:, 0]
    return F.relu(nbr[eye] - p[eye] + margin).mean()


def aux_losses(out, targets):
    l_off = out["head1"].new_zeros(()).float()
    l_heat = out["head1"].new_zeros(()).float()
    for n in (1, 2):
        pred = out[f"aux{n}"].float()
        w = targets[f"offw{n}"].float()[:, None]
        sl1 = F.smooth_l1_loss(pred[:, :2], targets[f"off{n}"].float(), beta=0.1,
                               reduction="none")
        l_off = l_off + (sl1 * w).sum() / (w.sum() * 2.0).clamp_min(1.0)
        t = targets[f"aux{n}"].float()
        valid = targets["auxv"].float()[:, :, None, None]
        logit = pred[:, 2:]
        p = torch.sigmoid(logit)
        pos = (t >= 0.999).float()
        fl = -(pos * (1 - p).pow(2) * F.logsigmoid(logit)
               + (1 - pos) * (1 - t).pow(4) * p.pow(2) * F.logsigmoid(-logit))
        l_heat = l_heat + (fl * valid).sum() / (pos * valid).sum().clamp_min(1.0)
    return l_off, l_heat


def make_loss(spec, paf_weight: float, wing_neg_weight: float, eye_rank_weight: float):
    base = partial(R.compute_loss_v3, n_classes=spec.n_classes, spec=spec, box_cls_id=7,
                   cls_weights=CLS_WEIGHTS, paf_weight=paf_weight)

    def loss_fn(out, targets):
        _STEP["intra1"], _STEP["intra2"] = targets["intra1"], targets["intra2"]
        total, parts = base(out, targets)
        drift = V3.anti_drift_loss(out, targets, spec.n_classes)      # classes 0..3
        rank = eye_rank_loss(out, targets, spec.n_classes)
        total = total + wing_neg_weight * drift + eye_rank_weight * rank
        parts["drift"], parts["rank"] = float(drift.detach()), float(rank.detach())
        if "aux1" in out:                                             # RepVGG student only
            l_off, l_heat = aux_losses(out, targets)
            total = total + 1.0 * l_off + 0.4 * l_heat
            parts["aux_off"], parts["aux_heat"] = float(l_off.detach()), float(l_heat.detach())
        return total, parts

    return loss_fn


def install_hooks() -> None:
    R.TARGET_KEYS = R.TARGET_KEYS + EXTRA_KEYS
    base_kd = R.compute_kd_loss

    def kd_with_intra(student_out, teacher_out, n_classes, is_neg, **kw):
        total, parts = base_kd(student_out, teacher_out, n_classes, is_neg, **kw)
        temp, logit_w = kw.get("temp", 2.0), kw.get("logit_w", 0.6)
        extra = total.new_zeros(())
        for head, mkey in (("head1", "intra1"), ("head2", "intra2")):
            s = C.split_head(student_out[head].float(), n_classes)
            t = C.split_head(teacher_out[head].detach().float(), n_classes)
            eye = (torch.sigmoid(t[:, :, 4]) * torch.sigmoid(t[:, :, 5])).amax(dim=1)
            sel = (_STEP[mkey] & (eye < 0.05))[:, None].expand(-1, 2, -1, -1).float()
            kl = (R._soft_kl(s[:, :, 4], t[:, :, 4], temp)
                  + R._soft_kl(s[:, :, 5:9], t[:, :, 5:9], temp).mean(2))
            extra = extra + (kl * sel).sum() / sel.sum().clamp_min(1.0) * temp * temp
        total = total + 2.0 * logit_w * extra
        parts["kd_intra"] = float(extra.detach())
        return total, parts

    R.compute_kd_loss = kd_with_intra


# --------------------------------------------------------------------------
# validation and mining
# --------------------------------------------------------------------------
class EvalSet(torch.utils.data.Dataset):
    def __init__(self, samples: Sequence[Sample]):
        self.samples = list(samples)

    def __len__(self) -> int:
        return len(self.samples)

    def load(self, i: int):
        s = self.samples[i]
        with Image.open(s.path) as im:
            ow, oh = im.size
            img = np.asarray(im.convert("RGB").resize((W, H), Image.BILINEAR), dtype=np.uint8)
        sx, sy = W / ow, H / oh
        return img, s.pts * (sx, sy), s.vis, s.boxes * (sx, sy, sx, sy)

    def __getitem__(self, i: int) -> Dict[str, Any]:
        return {"image": torch.from_numpy(_fast_to_np2k_input(self.load(i)[0])), "i": i}


@torch.no_grad()
def _decode_batches(model, loader, device, spec, conf: float):
    model.eval()
    for batch in loader:
        out = model(batch["image"].to(device, non_blocking=True))
        h1 = out["head1"].float().cpu().numpy()
        h2 = out["head2"].float().cpu().numpy()
        for b, i in enumerate(batch["i"].tolist() if "i" in batch else range(len(h1))):
            yield i, C.decode_skeleton_boxes(h1[b], h2[b], spec, conf_thr=conf)


def far_eye_score(dets, eyes: np.ndarray) -> float:
    return max((d[0] for d in dets[0]
                if all(math.hypot(d[1] - e[0], d[2] - e[1]) > HEAD_DIST for e in eyes)),
               default=0.0)


def _eval_positives(model, loader, device, spec) -> Dict[str, float]:
    ds = loader.dataset
    stat: Dict[str, List[int]] = defaultdict(lambda: [0, 0])

    def count(key, ok):
        stat[key][0] += int(ok)
        stat[key][1] += 1

    for i, dets in _decode_batches(model, loader, device, spec, 0.25):
        _, pts, vis, boxes = ds.load(i)
        p, v, b = pts[0], vis[0], boxes[0]
        eyes = p[list(EYES)][v[list(EYES)] > 0.5]
        if len(eyes):
            top = dets[0][0] if dets[0] else None
            count("eye", top is not None
                  and np.hypot(*(eyes - top[1:3]).T).min() < 15)
            count("drift", far_eye_score(dets, eyes) >= 0.25)
        for cls, idx in ((2, (BEAK,)), (3, (CROWN,)), (4, WINGS), (5, LEGS), (6, (TAIL,))):
            for j in idx:
                if v[j] > 0.5:
                    hit = any(math.hypot(d[1] - p[j, 0], d[2] - p[j, 1]) < 15 for d in dets[cls][:2])
                    count("kp", hit)
                    if cls == 5:
                        count("legs", hit)
        for name, cls, box in (("body", 7, b), ("head", 1, derive_head_box(p, v, b))):
            x, y, w, h = box
            if w > 4 and h > 4:
                gt = (x + w / 2, y + h / 2, w, h)
                count(name, any(C.box_iou_cxcywh(d[1:], gt) >= 0.5 for d in dets[cls][:2]))
    return {k: stat[k][0] / max(stat[k][1], 1)
            for k in ("eye", "drift", "kp", "legs", "body", "head")}


def evaluate_v4(model, val_loaders, neg_coco_loader, neg_bird_loader, device) -> Dict[str, Any]:
    spec = C.p2q.VARIANTS[VARIANT]
    res = {n: _eval_positives(model, ld, device, spec) for n, ld in val_loaders.items()}
    mean = {k: float(np.mean([r[k] for n, r in res.items() if k != "legs" or n == "cub"]))
            for k in ("eye", "drift", "kp", "legs", "body", "head")}
    fp = []
    for loader in (neg_coco_loader, neg_bird_loader):
        flags = [any(d.values()) for _, d in _decode_batches(model, loader, device, spec, 0.25)]
        fp.append(float(np.mean(flags)) if flags else 0.0)
    score = (0.38 * mean["eye"] + 0.22 * mean["body"] + 0.22 * mean["kp"] + 0.12 * mean["head"]
             + 0.06 * mean["legs"] - 0.18 * fp[0] - 0.12 * fp[1] - DRIFT_SCORE_W * mean["drift"])
    flat = {f"{n}_{k}": round(v, 4) for n, r in res.items() for k, v in r.items()}
    return {"score": round(score, 4), **flat,
            "neg_coco_fp": round(fp[0], 4), "neg_bird_fp": round(fp[1], 4)}


def mine_offenders(model, samples, device, spec, *, batch_size: int, num_workers: int,
                   top_k: int) -> List[str]:
    """Positive images where the student fires an eye away from all true eyes."""
    ds = EvalSet(samples)
    loader = C.make_loader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    scored = []
    for i, dets in _decode_batches(model, loader, device, spec, 0.20):
        s = ds.samples[i]
        with Image.open(s.path) as im:
            ow, oh = im.size
        score = far_eye_score(dets, s.eyes() * (W / ow, H / oh))
        if score >= 0.20:
            scored.append((score, str(s.path)))
    scored.sort(reverse=True)
    print(f"[mine-drift] scanned={len(ds)} offenders={len(scored)} "
          f"kept={min(len(scored), top_k)}", flush=True)
    return [p for _, p in scored[:top_k]]


# --------------------------------------------------------------------------
# teacher pseudo labels
# --------------------------------------------------------------------------
@torch.no_grad()
def teacher_tta(teacher, paths: Sequence[Path], device, batch_size: int, num_workers: int):
    """Yield per-image detections (384x256) confirmed by horizontal-flip TTA."""
    spec = C.p2q.VARIANTS[VARIANT]
    teacher.eval()
    loader = C.make_loader(NegImageDataset(list(paths)), batch_size=batch_size, shuffle=False,
                           num_workers=num_workers)
    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        views = []
        for img in (x, x.flip(-1)):
            out = teacher(img)
            views.append((out["head1"].float().cpu().numpy(), out["head2"].float().cpu().numpy()))
        for b in range(len(x)):
            a, m = (C.decode_skeleton_boxes(h1[b], h2[b], spec, conf_thr=0.25, max_per_cls=32)
                    for h1, h2 in views)
            merged = {}
            for c in range(len(CLASSES)):
                mirrored = [(s, W - cx, cy, w, h) for s, cx, cy, w, h in m[c]]
                keep = []
                for d in a[c]:
                    match = [o for o in mirrored
                             if (C.box_iou_cxcywh(d[1:], o[1:]) >= 0.5 if c in (1, 7)
                                 else math.hypot(d[1] - o[1], d[2] - o[2]) <= 14.0)]
                    score = 0.5 * (d[0] + max(o[0] for o in match)) if match else 0.5 * d[0]
                    keep.append((score, *d[1:]))
                merged[c] = sorted(keep, reverse=True)
            yield merged


def pseudo_parts(dets, boxes: np.ndarray, ow: int, oh: int, conf: float = 0.42):
    """Assign detections to GT bird boxes with a geometric head-consistency filter."""
    sx, sy = ow / W, oh / H
    m = len(boxes)
    pts = np.zeros((m, N_PTS, 2))
    vis = np.zeros((m, N_PTS))
    hboxes = np.zeros((m, 4))
    used: set = set()

    def pick(i, cls, k, thr):
        bx, by, bw, bh = boxes[i]
        found = []
        for n, (s, cx, cy, w, h) in enumerate(dets[cls]):
            x, y = cx * sx, cy * sy
            if (s >= thr and (cls, n) not in used and bx - 0.12 * bw <= x <= bx + 1.12 * bw
                    and by - 0.12 * bh <= y <= by + 1.12 * bh):
                used.add((cls, n))
                found.append((s, min(max(x, 0.0), ow - 1.0), min(max(y, 0.0), oh - 1.0),
                              w * sx, h * sy))
                if len(found) == k:
                    break
        return found

    for i in sorted(range(m), key=lambda i: boxes[i, 2] * boxes[i, 3]):
        head = pick(i, 1, 1, conf)
        beak = pick(i, 2, 1, conf)
        crown = pick(i, 3, 1, conf)

        def in_head(d):
            if not head:
                return True
            _, cx, cy, w, h = head[0]
            return abs(d[1] - cx) <= 0.6 * w and abs(d[2] - cy) <= 0.6 * h

        beak = [d for d in beak if in_head(d)]
        crown = [d for d in crown if in_head(d)]
        reach = 0.45 * math.sqrt(max(boxes[i, 2] * boxes[i, 3], 1.0)) + 16.0 * sx
        eyes = []
        for d in pick(i, 0, 2, conf):
            anchors = beak + crown
            if not in_head(d):
                continue
            if anchors and min(math.hypot(d[1] - a[1], d[2] - a[2]) for a in anchors) > reach:
                continue
            if not head and not anchors and d[0] < 0.55:
                continue
            eyes.append(d)
        for slots, found in ((EYES, eyes), ((BEAK,), beak), ((CROWN,), crown),
                             (WINGS, pick(i, 4, 2, conf)), (LEGS, pick(i, 5, 2, 0.40)),
                             ((TAIL,), pick(i, 6, 1, conf))):
            for j, d in zip(slots, found):
                pts[i, j], vis[i, j] = (d[1], d[2]), 1.0
        if head and (eyes or beak or crown):
            _, cx, cy, w, h = head[0]
            x1, y1 = max(cx - w / 2, boxes[i, 0]), max(cy - h / 2, boxes[i, 1])
            x2 = min(cx + w / 2, boxes[i, 0] + boxes[i, 2])
            y2 = min(cy + h / 2, boxes[i, 1] + boxes[i, 3])
            if x2 > x1 and y2 > y1:
                hboxes[i] = (x1, y1, x2 - x1, y2 - y1)
    return pts, vis, hboxes


def pseudo_label_paths(teacher, paths, boxes_list, device, batch_size, num_workers):
    out = []
    for path, boxes, dets in zip(paths, boxes_list,
                                 teacher_tta(teacher, paths, device, batch_size, num_workers)):
        with Image.open(path) as im:
            ow, oh = im.size
        out.append(pseudo_parts(dets, np.asarray(boxes, np.float64).reshape(-1, 4), ow, oh))
    return out


def _write_json(path: Path, payload: Any) -> None:
    def default(o):
        return o.tolist() if isinstance(o, (np.ndarray, np.generic)) else str(o)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, default=default, ensure_ascii=False), encoding="utf-8")


def pseudo_real_z8(teacher, manifest: Path, out_path: Path, limit, device, bs, nw) -> List[Sample]:
    """Relabel the real-Z8 TRAIN split only; every record keeps its original split."""
    records = [dict(r) for r in load_manifest(manifest)]
    train = [r for r in records if r["split"] == "train" and r["labelled"]][:limit]
    boxes = [record_arrays(r)[2] for r in train]
    labels = pseudo_label_paths(teacher, [Path(r["path"]) for r in train], boxes, device, bs, nw)
    samples = []
    for r, b, (pts, vis, hb) in zip(train, boxes, labels):
        r.update(v4_pts=pts, v4_vis=vis, v4_hboxes=hb)
        samples.append(Sample(r["path"], pts, vis, b, hb, human=False,
                              ignore=r["ignore_eye_points"], repeat=REAL_REPEAT))
    _write_json(out_path, {"source_manifest": str(manifest), "records": records})
    print(f"[pseudo-z8] train_images={len(samples)} "
          f"eyes={sum(len(s.eyes()) for s in samples)} -> {out_path}", flush=True)
    return samples


def pseudo_coco(teacher, records, img_dir: Path, out_path: Path, device, bs, nw) -> List[Sample]:
    paths = [img_dir / r["file_name"] for r in records]
    labels = pseudo_label_paths(teacher, paths, [r["boxes"] for r in records], device, bs, nw)
    samples, dump = [], []
    for r, p, (pts, vis, hb) in zip(records, paths, labels):
        samples.append(Sample(p, pts, vis, r["boxes"], hb, human=False))
        dump.append({"file_name": r["file_name"], "boxes": r["boxes"], "pts": pts,
                     "vis": vis, "hboxes": hb})
    _write_json(out_path, {"schema": list(CLASSES), "images": dump})
    print(f"[pseudo-coco] images={len(samples)} "
          f"eyes={sum(len(s.eyes()) for s in samples)} -> {out_path}", flush=True)
    return samples


def harvest_nabirds_legs(teacher, samples: Sequence[Sample], device, bs, nw) -> None:
    """Add teacher legs (>= 0.40, inside the body) as positives; cls 5 stays ignored elsewhere."""
    labels = pseudo_label_paths(teacher, [s.path for s in samples], [s.boxes for s in samples],
                                device, bs, nw)
    n = 0
    for s, (pts, vis, _) in zip(samples, labels):
        for j in LEGS:
            s.pts[:, j], s.vis[:, j] = pts[:, j], vis[:, j]
        n += int(vis[:, list(LEGS)].sum())
    print(f"[pseudo-legs] nabirds images={len(samples)} legs={n}", flush=True)


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--skip-teacher", action="store_true", help="reuse the teacher if present")
    ap.add_argument("--resume-student", action="store_true", help="continue from student_last")
    ap.add_argument("--teacher-epochs", type=int, default=25)
    ap.add_argument("--epochs", type=int, default=45)
    ap.add_argument("--qat-epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--teacher-batch-size", type=int, default=32)
    ap.add_argument("--epoch-samples", type=int, default=24000, help="0 = full dataset")
    ap.add_argument("--mine-epochs", default="15,30")
    ap.add_argument("--mine-scan", type=int, default=0, help="0 = all positive images")
    ap.add_argument("--wing-neg-weight", type=float, default=5.0)
    ap.add_argument("--eye-rank-weight", type=float, default=2.5)
    ap.add_argument("--teacher-lr", type=float, default=2e-4)
    ap.add_argument("--lr", type=float, default=8e-4)
    ap.add_argument("--final-lr", type=float, default=1e-5)
    ap.add_argument("--qat-lr", type=float, default=1.0e-4)
    ap.add_argument("--num-workers", type=int, default=6)
    ap.add_argument("--eval-every", type=int, default=2)
    ap.add_argument("--val-samples", type=int, default=500)
    ap.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    C.set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    smoke = args.smoke
    if smoke and device.type != "cuda":
        raise SystemExit("smoke test requires CUDA")
    torch.backends.cudnn.benchmark = True
    bs = 2 if smoke else args.batch_size
    teacher_bs = 2 if smoke else args.teacher_batch_size
    nw = 0 if smoke else args.num_workers
    max_steps = args.steps if smoke else None
    t_epochs = 1 if smoke else args.teacher_epochs
    s_epochs = 2 if smoke else args.epochs
    q_epochs = 1 if smoke else args.qat_epochs
    mine_epochs = [1, 2] if smoke else R.parse_epochs(args.mine_epochs)
    spec = C.p2q.VARIANTS[VARIANT]
    C.RUN_DIR.mkdir(parents=True, exist_ok=True)
    tag = "_smoke" if smoke else ""
    teacher_path = C.RUN_DIR / f"bird_v4_teacher{tag}_best.pt"
    rep_path = C.RUN_DIR / f"bird_v4_rep{tag}_best.pt"
    qat_path = C.RUN_DIR / f"bird_v4_qat{tag}_best.pt"
    last_path = C.RUN_DIR / f"bird_v4_student{tag}_last.pt"
    out = Path(args.out) if args.out else (
        (C.SMOKE_EXPORT_DIR if smoke else C.EXPORT_DIR) / "bird_skeleton_0x20_v4.bin")
    if out.name.lower() in FORBIDDEN_EXPORTS:
        raise SystemExit(f"refusing to overwrite an earlier export: {out}")
    if not out.resolve().is_relative_to(C.WORKSPACE.resolve()):
        raise SystemExit(f"--out must be inside {C.WORKSPACE}: {out}")
    manifest = Path(args.manifest) if args.manifest else DATA_DIR / "manifest.json"
    if smoke and not args.manifest and (SMOKE_DATA_DIR / "manifest.json").is_file():
        manifest = SMOKE_DATA_DIR / "manifest.json"
    for p in [manifest] + ([last_path] if args.resume_student else []):
        if not p.is_file():
            raise SystemExit(f"missing input: {p}")
    t_start = time.time()

    # ---- data ----
    cub = load_cub("train", 6 if smoke else None)
    nab = load_nabirds15()
    if nab is None and not smoke:
        raise SystemExit(f"NABirds not found under {V2.NABIRDS_DIR}")
    nab_train, nab_test = nab if nab is not None else ([], [])
    if smoke:
        nab_train = nab_train[:6]
    neg_coco_train, wild_records = V2.load_coco_bird_index("val" if smoke else "train")
    neg_coco_val, _ = V2.load_coco_bird_index("val")
    neg_bird_train, neg_bird_val, _ = V2.bird_negative_splits()
    wild_dir = C.COCO_DIR / "images" / ("val2017" if smoke else "train2017")
    if smoke:
        neg_coco_train, neg_bird_train = neg_coco_train[:32], neg_bird_train[:32]
        wild_records = wild_records[:16]
    print(f"[data] cub={len(cub)} nabirds={len(nab_train)} coco_bird_imgs={len(wild_records)} "
          f"neg_coco={len(neg_coco_train)} neg_bird={len(neg_bird_train)}", flush=True)

    val_n = 4 if smoke else args.val_samples
    cub_val = EvalSet(load_cub("test", val_n)[:val_n])
    val_loaders = {"cub": C.make_loader(cub_val, batch_size=bs, shuffle=False)}
    if nab_test:
        nab_val = EvalSet(V2.nabirds_eval_split(nab_test, val_n, final=False))
        val_loaders["nabirds"] = C.make_loader(nab_val, batch_size=bs, shuffle=False)
    sel_coco = _even_subset(neg_coco_val[0::2], 4 if smoke else 300)
    sel_bird = neg_bird_val[:4] if smoke else neg_bird_val
    neg_coco_loader = C.make_loader(NegImageDataset(sel_coco), batch_size=bs, shuffle=False)
    neg_bird_loader = C.make_loader(NegImageDataset(sel_bird), batch_size=bs, shuffle=False)

    def eval_fn(model):
        return evaluate_v4(model, val_loaders, neg_coco_loader, neg_bird_loader, device)

    install_hooks()

    def loader_for(ds, batch: int):
        return R.make_epoch_loader(ds, batch, nw, drop_last=not smoke,
                                   epoch_samples=0 if smoke else args.epoch_samples,
                                   seed=args.seed)

    # ---- stage 0: teacher ----
    teacher_loss = make_loss(spec, 0.5, 0.0, 0.0)
    if args.skip_teacher and teacher_path.is_file():
        teacher = R.FPNTeacherNet(VARIANT, backbone="convnext_small", pretrained=False)
        R.load_model_ckpt(teacher, teacher_path)
        teacher.to(device).eval().requires_grad_(False)
        print(f"[teacher] loaded {teacher_path}", flush=True)
    else:
        teacher = R.FPNTeacherNet(VARIANT, backbone="convnext_small")
        t_loader = loader_for(BirdV4Dataset(cub + nab_train, neg_coco_train, neg_bird_train,
                                            seed=args.seed), teacher_bs)
        R.train_teacher(teacher, t_loader, teacher_loss, eval_fn, device, epochs=t_epochs,
                        lr=args.teacher_lr, use_amp=args.amp, best_path=teacher_path,
                        eval_every=args.eval_every, max_steps=max_steps, auto_resume=not smoke)
        del t_loader

    # ---- stage 1: pseudo labels ----
    z8_out = (C.SMOKE_EXPORT_DIR / "z8_real_manifest_v4_smoke.json" if smoke
              else C.WORKSPACE / "datasets" / "z8_real_birds" / "manifest_v4.json")
    coco_out = (C.SMOKE_EXPORT_DIR / "coco_bird_pseudo_v4_smoke.json" if smoke
                else C.WORKSPACE / "datasets" / "coco_bird_pseudo_v4.json")
    real = pseudo_real_z8(teacher, manifest, z8_out, 6 if smoke else None, device, teacher_bs, nw)
    wild = pseudo_coco(teacher, wild_records, wild_dir, coco_out, device, teacher_bs, nw)
    if nab_train:
        harvest_nabirds_legs(teacher, nab_train, device, teacher_bs, nw)

    # ---- stage 2: RepVGG student from the stock backbone ----
    student = RepBirdV4Net(VARIANT, kd_dim=teacher.fpn_dim)
    base = C.p2q.Z8SkeletonNet(VARIANT, use_paf_aux=True)
    C.init_backbone_from_stock(base, VARIANT)
    student.load_from_z8net_state(base.state_dict())
    print("[init] stock backbone", flush=True)

    samples = cub + nab_train + real + wild
    train_ds = BirdV4Dataset(samples, neg_coco_train, neg_bird_train, seed=args.seed)
    candidates = [s for s in cub + nab_train + real if len(s.eyes())]

    def mine_file(ep: int) -> Path:
        return C.RUN_DIR / f"bird_v4_mine{tag}_ep{ep}.json"

    def after_epoch(ep: int, ema: R.ModelEMA):
        if ep not in mine_epochs:
            return None
        rng = np.random.default_rng(args.seed + ep)
        max_scan = 16 if smoke else 6000
        pools: List[Path] = []
        for pool in (neg_bird_train, neg_coco_train):
            n = min(len(pool), max_scan // 2)
            pools += [pool[int(i)] for i in rng.choice(len(pool), size=n, replace=False)]
        hard, quantiles = R.mine_hard_negatives(
            ema.module, pools, device, max_scan=max_scan, top_k=8 if smoke else 1000,
            batch_size=bs, num_workers=nw, seed=args.seed + ep)
        train_ds.add_hard_negatives(hard, weight=4)
        scan = candidates
        limit = 8 if smoke else args.mine_scan
        if limit and limit < len(scan):
            scan = [scan[int(i)] for i in rng.choice(len(scan), size=limit, replace=False)]
        offenders = mine_offenders(ema.module, scan, device, spec, batch_size=bs,
                                   num_workers=nw, top_k=8 if smoke else 3000)
        train_ds.add_offenders(offenders)
        _write_json(mine_file(ep), {"quantiles": quantiles, "offenders": offenders})
        return loader_for(train_ds, bs)          # fresh workers see the new pools

    if args.resume_student:
        done = torch.load(str(last_path), map_location="cpu", weights_only=False)["epoch"]
        for ep in mine_epochs:
            if ep <= done and mine_file(ep).is_file():
                train_ds.add_offenders(
                    json.loads(mine_file(ep).read_text(encoding="utf-8"))["offenders"])

    loss_fn = make_loss(spec, 0.5, args.wing_neg_weight, args.eye_rank_weight)
    qat_loss_fn = make_loss(spec, 0.3, args.wing_neg_weight, args.eye_rank_weight)
    cosine = R._warm_cosine
    R._warm_cosine = partial(cosine, floor=args.final_lr / args.lr)
    loader = R.train_student(student, teacher, loader_for(train_ds, bs), loss_fn, eval_fn, device,
                             epochs=s_epochs, lr=args.lr, use_amp=args.amp, best_path=rep_path,
                             eval_every=args.eval_every, max_steps=max_steps, warmup=3,
                             after_epoch=after_epoch, last_path=last_path,
                             resume_path=last_path if args.resume_student else None,
                             hnm_ds=train_ds)
    R._warm_cosine = cosine

    # ---- stage 3: fold + align + QAT + export ----
    R.load_model_ckpt(student, rep_path)
    deploy = student.to_deploy_z8net(verify_tol=1e-4)
    R.align_int16_dynamic_range(deploy, loader, device, n_batches=2 if smoke else 16)
    metrics = R.train_qat(deploy, teacher, loader, qat_loss_fn, eval_fn, device, epochs=q_epochs,
                          lr=args.qat_lr, best_path=qat_path, epoch_offset=s_epochs,
                          max_steps=max_steps)
    cal = [cub_val[i]["image"] for i in range(min(len(cub_val), 2 if smoke else 16))]
    neg_cal = NegImageDataset(sel_coco[: 1 if smoke else 4])
    cal += [neg_cal[i]["image"] for i in range(len(neg_cal))]
    info = C.export_and_verify(deploy, VARIANT, out, [torch.stack(cal)], metrics=metrics)
    # the shared schema writer knows only the 7-keypoint names
    schema_path = Path(info["schema_path"])
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    schema["classes"] = {str(i): n for i, n in enumerate(CLASSES)}
    schema["schema_version"] = "bird_v4"
    schema_path.write_text(json.dumps(schema, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[done] elapsed={time.time() - t_start:.1f}s export={info['path']} "
          f"size={info['size']:,} B checks={info['checks']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
