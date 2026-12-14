#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Stage 1A builder: bird-head zoom 96x64 dataset + real hard negatives.

What this script produces (all new files, nothing outside the Stage-1A roots)
-------------------------------------------------------------------------
``selftrain/datasets/bird_head_zoom/``
    bird_head_{train,val,test}.jsonl   CUB head-zoom positives
    hard_neg_{train,val,test}.jsonl    three hard-negative families
    pos/{val,test}/*.png               deterministic jittered eval crops
    hard_neg/{v2_fp_mine,cub_nonhead_body_branch,coco_nonbird}/...
    manifest.json                      counts, scale stats, leakage audit

``selftrain/datasets/previews/preview_bird_head_zoom_gt.png``
    16 head-zoom positives + 12 labelled hard negatives for human review.

It deliberately does **not** start training.  The only model execution is the
already-validated PCNNP744_V2 physical stream from ``bench_v2_v3`` used for
hard-negative mining, exactly as requested.
"""

from __future__ import annotations

import argparse
import collections
import ctypes as C
import json
import math
import os
import random
import re
import statistics
import sys
import time
import zlib
from pathlib import Path
from typing import Any, Iterable, Sequence

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bird_head_dataset import (  # noqa: E402
    ASPECT,
    BASE_FILL_RANGE,
    BIRD_HEAD_ROOT,
    DATASETS,
    OUT_H,
    OUT_W,
    ROOT,
    SEED,
    crop_resize,
    jitter_crop_box,
    make_crop_box,
    read_jsonl,
    relative_path,
    resolve_path,
    sha256_file,
    write_jsonl,
)

# ---------------------------------------------------------------------------
# Paths and constants
# ---------------------------------------------------------------------------

CUB_ROOT = DATASETS / "cub"
CUB_IMAGES = CUB_ROOT / "images"
CUB_ANN = DATASETS / "raw" / "cub_annotations"
E7RUN = Path(os.environ.get("E7RUN", r"C:\Users\chyfa\AppData\Local\Temp\e7run"))
COCO_ROOT = E7RUN / "coco"
COCO_IMAGES = COCO_ROOT / "val2017" / "val2017"
COCO_ANN = COCO_ROOT / "annotations" / "annotations" / "instances_val2017.json"
COCO_CAP = COCO_ROOT / "annotations" / "annotations" / "captions_val2017.json"
COCO_LIST = E7RUN / "coco-list.json"
FLY_ROOT = E7RUN / "fly"
BENCH = ROOT / "bench_v2_v3"
REF = ROOT / "repos" / "e7-bird-network"
V2_BIN = ROOT / "repos" / "expeed7-models" / "optimized_models" / "ipu" / "PCNNP744_V2.BIN"
V2_DLL = BENCH / "_work" / "physcuda.dll"

OUT = BIRD_HEAD_ROOT
POS_DIR = OUT / "pos"
NEG_DIR = OUT / "hard_neg"
WORK_DIR = OUT / "_work"
PREVIEW = DATASETS / "previews" / "preview_bird_head_zoom_gt.png"

HEAD_IDS = (2, 5, 6, 7, 10, 11, 15)
HEAD_ID_NAMES = {
    2: "beak",
    5: "crown",
    6: "forehead",
    7: "left_eye",
    10: "nape",
    11: "right_eye",
    15: "throat",
}
EYE_IDS = (7, 11)
CUB_OFFICIAL_COUNT = 11788
V2_SLOTS = (1, 2, 3, 5)
V2_THRESHOLD = 100
V2_BATCH = 16
PREVIEW_POS = 16
PREVIEW_NEG = 12


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def ensure_dirs() -> None:
    for path in (OUT, POS_DIR, NEG_DIR, WORK_DIR, PREVIEW.parent):
        path.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def mean(values: Iterable[float]) -> float:
    values = list(values)
    return float(sum(values) / len(values)) if values else 0.0


def percentiles(values: Iterable[float], qs: Sequence[float] = (0.10, 0.50, 0.90)) -> dict[str, float]:
    values = [float(v) for v in values]
    if not values:
        return {f"p{int(q * 100):02d}": 0.0 for q in qs}
    array = np.asarray(values, dtype=np.float64)
    return {f"p{int(q * 100):02d}": float(np.percentile(array, q * 100.0)) for q in qs}


def round_floats(value: Any, ndigits: int = 4) -> Any:
    if isinstance(value, float):
        return round(value, ndigits)
    if isinstance(value, dict):
        return {key: round_floats(item, ndigits) for key, item in value.items()}
    if isinstance(value, list):
        return [round_floats(item, ndigits) for item in value]
    return value


def split_from_crc(path: Path) -> str:
    bucket = zlib.crc32(str(path).encode("utf-8")) % 10
    if bucket < 8:
        return "train"
    if bucket == 8:
        return "val"
    return "test"


def sample_id_from(*parts: Any) -> str:
    return "_".join(str(part) for part in parts)


# ---------------------------------------------------------------------------
# CUB annotations and head geometry
# ---------------------------------------------------------------------------


def load_cub() -> dict[str, Any]:
    images: dict[int, str] = {}
    for line in (CUB_ROOT / "images.txt").read_text(encoding="utf-8").splitlines():
        fields = line.split(maxsplit=1)
        images[int(fields[0])] = fields[1]
    boxes: dict[int, tuple[float, float, float, float]] = {}
    for line in (CUB_ROOT / "bounding_boxes.txt").read_text(encoding="utf-8").splitlines():
        fields = line.split()
        boxes[int(fields[0])] = tuple(float(value) for value in fields[1:5])
    parts: dict[int, dict[int, tuple[float, float, int]]] = collections.defaultdict(dict)
    for line in (CUB_ROOT / "part_locs.txt").read_text(encoding="utf-8").splitlines():
        fields = line.split()
        parts[int(fields[0])][int(fields[1])] = (
            float(fields[2]),
            float(fields[3]),
            int(fields[4]),
        )
    official: dict[int, int] = {}
    for line in (CUB_ROOT / "train_test_split.txt").read_text(encoding="utf-8").splitlines():
        fields = line.split()
        official[int(fields[0])] = int(fields[1])
    labels: dict[int, int] = {}
    for line in (CUB_ROOT / "image_class_labels.txt").read_text(encoding="utf-8").splitlines():
        fields = line.split()
        labels[int(fields[0])] = int(fields[1])
    classes: dict[int, str] = {}
    for line in (CUB_ROOT / "classes.txt").read_text(encoding="utf-8").splitlines():
        fields = line.split(maxsplit=1)
        classes[int(fields[0])] = fields[1]
    if len(images) != CUB_OFFICIAL_COUNT:
        raise RuntimeError(f"CUB images.txt has {len(images)} rows, expected {CUB_OFFICIAL_COUNT}")
    for image_id, relative in images.items():
        if not (CUB_IMAGES / relative).is_file():
            raise FileNotFoundError(f"missing CUB image {image_id}: {CUB_IMAGES / relative}")
    if len(boxes) != CUB_OFFICIAL_COUNT or len(parts) != CUB_OFFICIAL_COUNT:
        raise RuntimeError("CUB annotation row count mismatch")
    return {
        "images": images,
        "boxes": boxes,
        "parts": parts,
        "official": official,
        "labels": labels,
        "classes": classes,
    }


def cub_split(image_id: int, official: dict[int, int]) -> str:
    """Official train/test split, then 10% of official train as val."""
    if official[image_id] == 0:
        return "test"
    return "val" if image_id % 10 == 0 else "train"


def _bbox_of(points: Sequence[tuple[float, float]]) -> tuple[float, float, float, float]:
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    return min(xs), min(ys), max(xs), max(ys)


def _expand_bbox(
    box: tuple[float, float, float, float], min_width: float, min_height: float
) -> tuple[float, float, float, float]:
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    width = max(x1 - x0, min_width)
    height = max(y1 - y0, min_height)
    return cx - width / 2.0, cy - height / 2.0, cx + width / 2.0, cy + height / 2.0


def compute_head_geometry(image_id: int, cub: dict[str, Any]) -> dict[str, Any] | None:
    """Build a compact 3:2 bird-head crop from official head keypoints.

    Visible head points 2/5/6/7/10/11/15 are the envelope.  Points farther
    than 1.15x the fallback head scale from the anchor are treated as
    annotation outliers (CUB has a few nape/throat points on the body).  If
    only eye points exist, the requested 0.30-0.35 whole-bird fallback is
    used instead.  Images with no visible eye still produce a bird-head crop
    (anchored on the remaining head points or the bird box) with
    ``eye_visible=0`` so the official split is represented completely.
    """
    parts = cub["parts"][image_id]
    bx, by, bw, bh = cub["boxes"][image_id]
    image_path = CUB_IMAGES / cub["images"][image_id]
    with Image.open(image_path) as handle:
        src_w, src_h = handle.size

    eyes = {
        part: (parts[part][0], parts[part][1])
        for part in EYE_IDS
        if parts.get(part, (0.0, 0.0, 0))[2] == 1
    }
    visible_head = [part for part in HEAD_IDS if parts.get(part, (0.0, 0.0, 0))[2] == 1]
    head_no_eye = [part for part in visible_head if part not in EYE_IDS]
    eye_points = list(eyes.values())
    if eye_points:
        ex = float(np.mean([point[0] for point in eye_points]))
        ey = float(np.mean([point[1] for point in eye_points]))
        anchor_source = "eyes"
    elif head_no_eye:
        ex = float(np.mean([parts[part][0] for part in head_no_eye]))
        ey = float(np.mean([parts[part][1] for part in head_no_eye]))
        anchor_source = "head_points"
    else:
        # Extremely rare (4 CUB images have no visible head point at all).
        # A top-centre bird-bbox anchor still gives a usable head-ish crop;
        # the sample is marked eye_visible=0 and its coordinate loss is masked.
        ex = bx + 0.5 * bw
        ey = by + 0.25 * bh
        anchor_source = "bird_fallback"

    # Fallback head size: 30-35% of the whole-bird box, per the task spec.
    fallback = 0.32 * min(bw, bh)
    fallback = max(fallback, 6.0)
    trust_radius = 1.15 * fallback
    kept = [
        part
        for part in visible_head
        if math.hypot(parts[part][0] - ex, parts[part][1] - ey) <= trust_radius
    ]
    for part in eyes:
        if part not in kept:
            kept.append(part)
    non_eye_kept = [part for part in kept if part not in EYE_IDS]

    raw_points = [
        (parts[part][0], parts[part][1])
        for part in visible_head
        if part in parts and parts[part][2] == 1
    ]
    if len(raw_points) >= 2:
        raw_box = _bbox_of(raw_points)
    else:
        raw_box = (ex - fallback / 2.0, ey - fallback / 2.0, ex + fallback / 2.0, ey + fallback / 2.0)

    if eyes and len(non_eye_kept) >= 1 and len(kept) >= 2:
        used_points = [(parts[part][0], parts[part][1]) for part in kept]
        head_box = _expand_bbox(_bbox_of(used_points), 0.5 * fallback, 0.5 * fallback)
        head_box_source = "points_envelope"
    elif not eyes and len(kept) >= 2:
        used_points = [(parts[part][0], parts[part][1]) for part in kept]
        head_box = _expand_bbox(_bbox_of(used_points), 0.5 * fallback, 0.5 * fallback)
        head_box_source = "no_eye_points_envelope"
    else:
        head_box = (ex - fallback / 2.0, ey - fallback / 2.0, ex + fallback / 2.0, ey + fallback / 2.0)
        head_box_source = "eye_only_fallback" if eyes else "no_eye_bird_fallback"

    hx0, hy0, hx1, hy1 = head_box
    head_w = hx1 - hx0
    head_h = hy1 - hy0
    head_span = max(head_w, head_h)
    if head_span <= 0:
        return None

    rng = random.Random((SEED ^ ((image_id * 2654435761) & 0xFFFFFFFF)) & 0xFFFFFFFF)
    fill = rng.uniform(*BASE_FILL_RANGE)
    # The 3:2 crop must contain the head in both axes; max(w, 1.5*h) / fill
    # makes the larger of the two fill ratios exactly the sampled fill.
    crop_w = max(head_w, 1.5 * head_h) / fill
    crop_h = crop_w / ASPECT
    bbox_cx = (hx0 + hx1) / 2.0
    bbox_cy = (hy0 + hy1) / 2.0
    center_x = 0.65 * bbox_cx + 0.35 * ex
    center_y = 0.65 * bbox_cy + 0.35 * ey
    # Explicit 12% eye margin where the image permits it (eye-visible rows).
    margin = 0.12
    if eyes:
        if ex < center_x - crop_w * (0.5 - margin):
            center_x = ex + crop_w * (0.5 - margin)
        if ex > center_x + crop_w * (0.5 - margin):
            center_x = ex - crop_w * (0.5 - margin)
        if ey < center_y - crop_h * (0.5 - margin):
            center_y = ey + crop_h * (0.5 - margin)
        if ey > center_y + crop_h * (0.5 - margin):
            center_y = ey - crop_h * (0.5 - margin)

    box = make_crop_box(center_x, center_y, crop_w, src_w, src_h)
    # If integer snapping + image-bound shifting pushed the eye out, centre
    # the crop on the eye (still 3:2 and still inside the image).
    if eyes:
        for _ in range(2):
            x0, y0, x1, y1 = box
            nx = (ex - x0) / max(1.0, x1 - x0)
            ny = (ey - y0) / max(1.0, y1 - y0)
            if -1e-6 <= nx <= 1.0 + 1e-6 and -1e-6 <= ny <= 1.0 + 1e-6:
                break
            box = make_crop_box(ex, ey, crop_w, src_w, src_h)

    x0, y0, x1, y1 = box
    box_w = x1 - x0
    box_h = y1 - y0
    eyes_norm_base: dict[str, list[float] | None] = {"left": None, "right": None}
    for part, name in ((7, "left"), (11, "right")):
        if part in eyes:
            eyes_norm_base[name] = [
                float((eyes[part][0] - x0) / box_w),
                float((eyes[part][1] - y0) / box_h),
            ]
    if len(eyes) == 1:
        target_kind = "single"
        eye_primary = next(iter(eyes.values()))
        primary_norm = [
            float((eye_primary[0] - x0) / box_w),
            float((eye_primary[1] - y0) / box_h),
        ]
    elif len(eyes) == 2:
        target_kind = "midpoint"
        eye_primary = (float(np.mean([p[0] for p in eye_points])), float(np.mean([p[1] for p in eye_points])))
        primary_norm = [
            float((eye_primary[0] - x0) / box_w),
            float((eye_primary[1] - y0) / box_h),
        ]
    else:
        target_kind = "none"
        eye_primary = (ex, ey)
        primary_norm = [0.5, 0.5]
    padded = bool(x0 < 0 or y0 < 0 or x1 > src_w or y1 > src_h)
    raw_w = max(0.0, raw_box[2] - raw_box[0])
    raw_h = max(0.0, raw_box[3] - raw_box[1])
    head_fill_kept = max(head_w / box_w, head_h / box_h)
    head_fill_raw = max(raw_w / box_w, raw_h / box_h)
    return {
        "sample_id": f"cub_pos_{int(image_id):05d}",
        "kind": "pos",
        "label": 1,
        "image_id": int(image_id),
        "image_path": relative_path(image_path),
        "src_size": [int(src_w), int(src_h)],
        "class_id": int(cub["labels"][image_id]),
        "class_name": cub["classes"][cub["labels"][image_id]],
        "bird_box": [float(value) for value in (bx, by, bw, bh)],
        "head_box": [int(x0), int(y0), int(x1), int(y1)],
        "head_box_wh": [int(box_w), int(box_h)],
        "raw_head_box": [round(float(value), 3) for value in raw_box],
        "head_box_source": head_box_source,
        "head_anchor_source": anchor_source,
        "head_points_visible": [int(part) for part in visible_head],
        "head_points_used": [int(part) for part in kept],
        "head_points_rejected": [int(part) for part in visible_head if part not in kept],
        "head_point_coords": {
            str(part): [round(float(parts[part][0]), 3), round(float(parts[part][1]), 3)]
            for part in visible_head
        },
        "fallback_scale_px": round(float(fallback), 3),
        "head_span_px": round(float(head_span), 3),
        "head_w_px": round(float(head_w), 3),
        "head_h_px": round(float(head_h), 3),
        "head_fill_kept": round(float(head_fill_kept), 5),
        "head_fill_raw": round(float(head_fill_raw), 5),
        "effective_scale": round(float(box_w / head_span), 5),
        "eye_count": int(len(eyes)),
        "both_eyes_visible": int(len(eyes) == 2),
        "eye_visible": int(bool(eyes)),
        "eyes": {
            name: ([round(float(eyes[part][0]), 3), round(float(eyes[part][1]), 3)] if part in eyes else None)
            for part, name in ((7, "left"), (11, "right"))
        },
        "eyes_norm_base": eyes_norm_base,
        "eye_primary": [round(float(eye_primary[0]), 3), round(float(eye_primary[1]), 3)],
        "eye_target_kind": target_kind,
        "eye_primary_norm_base": [round(primary_norm[0], 6), round(primary_norm[1], 6)],
        "crop_padded": bool(padded),
        "split": cub_split(image_id, cub["official"]),
    }


# ---------------------------------------------------------------------------
# CUB positives + deterministic val/test evaluation crops
# ---------------------------------------------------------------------------


def build_positives(cub: dict[str, Any], force: bool = False) -> tuple[dict[str, list[dict]], dict]:
    rows = {split: [] for split in ("train", "val", "test")}
    stats = collections.Counter()
    head_source = collections.Counter()
    eye_counts = collections.Counter()
    fills: list[float] = []
    raw_fills: list[float] = []
    scales: list[float] = []
    spans: list[float] = []
    eval_jitter: dict[str, list[float]] = collections.defaultdict(list)
    failures: list[dict[str, Any]] = []
    started = time.perf_counter()

    for index, image_id in enumerate(sorted(cub["images"])):
        geometry = compute_head_geometry(image_id, cub)
        if geometry is None:
            stats["excluded_degenerate"] += 1
            continue
        if geometry["head_span_px"] < 8.0:
            stats["excluded_head_too_small"] += 1
            failures.append({"image_id": image_id, "reason": "head_too_small", "span": geometry["head_span_px"]})
            continue
        split = geometry["split"]
        rows[split].append(geometry)
        stats[f"pos_{split}"] += 1
        stats[f"eye_visible_{split}_{int(geometry['eye_visible'])}"] += 1
        head_source[geometry["head_box_source"]] += 1
        eye_counts[str(geometry["eye_count"])] += 1
        fills.append(float(geometry["head_fill_kept"]))
        raw_fills.append(float(geometry["head_fill_raw"]))
        scales.append(float(geometry["effective_scale"]))
        spans.append(float(geometry["head_span_px"]))

        if split in ("val", "test"):
            with Image.open(CUB_IMAGES / cub["images"][image_id]) as handle:
                source_image = handle.convert("RGB")
            eval_rng = random.Random(
                (SEED ^ ((image_id * 0x9E3779B1) & 0xFFFFFFFF) ^ (0 if split == "val" else 1) * 0x85EBCA6B)
                & 0xFFFFFFFF
            )
            visible = int(geometry["eye_visible"])
            box, (eye_x, eye_y), jitter_meta = jitter_crop_box(
                geometry["head_box"],
                geometry["eye_primary"],
                geometry["src_size"],
                eval_rng,
                translate=0.20,
                scale=0.25,
                eye_margin=0.03 if visible else 0.0,
                tries=24,
            )
            crop, padded = crop_resize(source_image, box)
            out_path = POS_DIR / split / f"{image_id:05d}.png"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            crop.save(out_path, format="PNG", optimize=False)
            bx0, by0, bx1, by1 = box
            bw = max(1, bx1 - bx0)
            bh = max(1, by1 - by0)
            eyes_norm: dict[str, list[float] | None] = {"left": None, "right": None}
            for name in ("left", "right"):
                point = geometry["eyes"].get(name)
                if point is not None:
                    eyes_norm[name] = [
                        round(float((point[0] - bx0) / bw), 6),
                        round(float((point[1] - by0) / bh), 6),
                    ]
            if visible:
                primary_norm = [round(float(eye_x), 6), round(float(eye_y), 6)]
            else:
                # Coordinate loss is masked when eye_visible == 0; keep a
                # neutral sentinel rather than pretending the anchor is an eye.
                primary_norm = [0.5, 0.5]
            geometry["eval_crop"] = {
                "path": relative_path(out_path),
                "crop_box": [int(value) for value in box],
                "crop_wh": [int(bw), int(bh)],
                "padded": bool(padded),
                "scale": round(float(jitter_meta["scale"]), 6),
                "dx_frac": round(float(jitter_meta["dx_frac"]), 6),
                "dy_frac": round(float(jitter_meta["dy_frac"]), 6),
                "attempts": int(jitter_meta["attempts"]),
                "eye_visible": visible,
                "eye_primary_norm": primary_norm,
                "eyes_norm": eyes_norm,
                "head_fill": round(
                    max(
                        geometry["head_w_px"] / bw,
                        geometry["head_h_px"] / bh,
                    ),
                    5,
                ),
            }
            if not (0.0 <= primary_norm[0] <= 1.0 and 0.0 <= primary_norm[1] <= 1.0):
                raise AssertionError(f"eval eye outside [0,1] image {image_id}: {primary_norm}")
            eval_jitter["scale"].append(float(jitter_meta["scale"]))
            eval_jitter["dx_frac"].append(float(jitter_meta["dx_frac"]))
            eval_jitter["dy_frac"].append(float(jitter_meta["dy_frac"]))
            eval_jitter["attempts"].append(float(jitter_meta["attempts"]))
            if visible:
                eval_jitter["eye_x"].append(float(eye_x))
                eval_jitter["eye_y"].append(float(eye_y))
            eval_jitter["head_fill"].append(float(geometry["eval_crop"]["head_fill"]))
        if (index + 1) % 2000 == 0:
            log(f"CUB geometry {index + 1}/{CUB_OFFICIAL_COUNT}: pos={sum(len(v) for v in rows.values())}")

    for split in rows:
        rows[split].sort(key=lambda row: int(row["image_id"]))
        path = OUT / f"bird_head_{split}.jsonl"
        write_jsonl(path, rows[split])
        log(f"wrote {path.relative_to(ROOT)} rows={len(rows[split])}")

    summary = {
        "images": CUB_OFFICIAL_COUNT,
        "split_rule": "official train_test_split; val = official train image_id % 10 == 0; test = all official test (5794); zero overlap",
        "head_points": {str(part): HEAD_ID_NAMES[part] for part in HEAD_IDS},
        "target_convention": "single visible eye if eye_count==1, midpoint if both eyes are visible, [1,0,0.5,0.5] when no eye is visible; hard-negative sentinel (0,0,0.5,0.5)",
        "counts": {split: len(rows[split]) for split in rows},
        "eye_visible_counts": {
            split: {
                "visible": int(sum(1 for row in rows[split] if int(row["eye_visible"]) == 1)),
                "no_eye": int(sum(1 for row in rows[split] if int(row["eye_visible"]) == 0)),
            }
            for split in rows
        },
        "no_eye_positives": int(sum(1 for split in rows for row in rows[split] if int(row["eye_visible"]) == 0)),
        "excluded_degenerate": int(stats["excluded_degenerate"]),
        "excluded_head_too_small": int(stats["excluded_head_too_small"]),
        "head_box_source": dict(head_source),
        "eye_count": dict(eye_counts),
        "head_fill_kept": percentiles(fills),
        "head_fill_kept_in_0.45_0.70": round(
            float(sum(1 for value in fills if 0.45 <= value <= 0.70) / max(1, len(fills))), 5
        ),
        "head_fill_raw": percentiles(raw_fills),
        "effective_scale": percentiles(scales),
        "head_span_px": percentiles(spans),
        "eval_jitter": {key: percentiles(values) for key, values in eval_jitter.items()},
        "eval_jitter_samples": len(eval_jitter["scale"]),
        "failures": failures[:50],
        "seconds": round(time.perf_counter() - started, 2),
    }
    write_json(WORK_DIR / "cub_positives_summary.json", summary)
    return rows, summary


def load_positive_rows() -> dict[str, list[dict]]:
    rows = {split: read_jsonl(OUT / f"bird_head_{split}.jsonl") for split in ("train", "val", "test")}
    if not any(rows.values()):
        raise FileNotFoundError("positive manifests missing; run the 'pos' stage first")
    return rows


# ---------------------------------------------------------------------------
# CUB non-head regions (feathers / wings / branches / background)
# ---------------------------------------------------------------------------


def _texture_metrics(array: np.ndarray) -> tuple[float, float]:
    gray = array.astype(np.float32).mean(axis=2)
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0, 0.0
    gx = np.abs(np.diff(gray, axis=1)).mean()
    gy = np.abs(np.diff(gray, axis=0)).mean()
    return float(gx + gy), float(gray.std())


def _overlap_area(a: Sequence[float], b: Sequence[float]) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    width = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    height = max(0.0, min(ay1, by1) - max(ay0, by0))
    return width * height


def find_nonhead_crop(
    image: Image.Image,
    geometry: dict[str, Any],
    rng: random.Random,
    *,
    want_body: bool,
) -> tuple[tuple[int, int, int, int], dict[str, Any]] | None:
    """Pick a 3:2 crop whose centre is >= 2.5x head span from every head point."""
    array = np.asarray(image.convert("RGB"))
    src_h, src_w = array.shape[:2]
    head_span = float(geometry["head_span_px"])
    hx0, hy0, hx1, hy1 = geometry["head_box"]
    bird_x, bird_y, bird_w, bird_h = geometry["bird_box"]
    points = [
        (geometry["eyes"][name][0], geometry["eyes"][name][1])
        for name in ("left", "right")
        if geometry["eyes"].get(name)
    ]
    for part in geometry["head_points_visible"]:
        point = geometry.get("head_point_coords", {}).get(str(part)) if geometry.get("head_point_coords") else None
        if point:
            points.append(tuple(point))
    if not points:
        points = [(geometry["eye_primary"][0], geometry["eye_primary"][1])]
    exclusion_pad = 0.35 * head_span
    exclusion = (
        hx0 - exclusion_pad,
        hy0 - exclusion_pad,
        hx1 + exclusion_pad,
        hy1 + exclusion_pad,
    )
    base_scale = rng.uniform(2.2, 3.4)
    crop_w = int(round(head_span * base_scale))
    crop_w = max(96, min(crop_w, src_w))
    crop_h = max(64, int(round(crop_w / ASPECT)))
    if crop_h > src_h:
        crop_h = src_h
        crop_w = min(src_w, max(96, int(round(crop_h * ASPECT))))
        crop_h = max(64, min(src_h, int(round(crop_w / ASPECT))))
    if crop_w < 64 or crop_h < 48:
        return None
    best: tuple[float, tuple[int, int, int, int], dict[str, Any]] | None = None
    for trial in range(72):
        if want_body and trial < 56:
            cx = rng.uniform(bird_x, bird_x + bird_w)
            cy = rng.uniform(bird_y, bird_y + bird_h)
        elif want_body:
            cx = rng.uniform(0, src_w)
            cy = rng.uniform(0, src_h)
        elif trial < 44:
            # Branch/perch candidates: stay near the bird, where the twig it
            # is perched on actually is, instead of drifting to open water/sky.
            cx = rng.uniform(bird_x - 0.35 * bird_w, bird_x + 1.35 * bird_w)
            cy = rng.uniform(bird_y - 0.35 * bird_h, bird_y + 1.35 * bird_h)
        else:
            cx = rng.uniform(0, src_w)
            cy = rng.uniform(0, src_h)
        x0 = int(round(max(0.0, min(cx - crop_w / 2.0, src_w - crop_w))))
        y0 = int(round(max(0.0, min(cy - crop_h / 2.0, src_h - crop_h))))
        x1, y1 = x0 + crop_w, y0 + crop_h
        box = (x0, y0, x1, y1)
        centre = ((x0 + x1) / 2.0, (y0 + y1) / 2.0)
        min_dist = min(math.hypot(centre[0] - px, centre[1] - py) for px, py in points)
        if min_dist < 2.5 * head_span:
            continue
        if _overlap_area(box, exclusion) > 0.005 * crop_w * crop_h:
            continue
        bird_overlap = _overlap_area(box, (bird_x, bird_y, bird_x + bird_w, bird_y + bird_h))
        bird_fraction = bird_overlap / float(crop_w * crop_h)
        if want_body and bird_fraction < 0.25:
            continue
        if not want_body and bird_fraction > 0.45:
            continue
        patch = array[y0:y1, x0:x1]
        texture, std = _texture_metrics(patch)
        if texture < 1.0 and std < 3.0:
            continue
        rgb_mean = patch.astype(np.float32).mean(axis=(0, 1))
        brown = (float(rgb_mean[0]) - float(rgb_mean[2])) / 255.0
        blue = (float(rgb_mean[2]) - float(rgb_mean[0])) / 255.0
        score = texture + 0.25 * std + rng.uniform(0.0, 2.0)
        if want_body:
            score += 1.5 * bird_fraction
        else:
            # Prefer bark/twig/leaf texture over smooth blue water or sky.
            score += 1.6 * brown - 2.0 * max(0.0, blue)
            score -= 0.8 * bird_fraction
        if best is None or score > best[0]:
            best = (
                score,
                box,
                {
                    "min_eye_distance_px": round(float(min_dist), 3),
                    "head_span_px": round(float(head_span), 3),
                    "distance_over_span": round(float(min_dist / max(1e-6, head_span)), 4),
                    "bird_overlap_fraction": round(float(bird_fraction), 4),
                    "texture": round(float(texture), 3),
                    "std": round(float(std), 3),
                    "subtype": "cub_body" if want_body else "cub_branch_bg",
                },
            )
    if best is None:
        # Relaxed second pass: still keeps the crop away from the head box.
        for trial in range(36):
            cx = rng.uniform(0, src_w)
            cy = rng.uniform(0, src_h)
            x0 = int(round(max(0.0, min(cx - crop_w / 2.0, src_w - crop_w))))
            y0 = int(round(max(0.0, min(cy - crop_h / 2.0, src_h - crop_h))))
            box = (x0, y0, x0 + crop_w, y0 + crop_h)
            centre = ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)
            min_dist = min(math.hypot(centre[0] - px, centre[1] - py) for px, py in points)
            if min_dist < 2.2 * head_span:
                continue
            if _overlap_area(box, exclusion) > 0.02 * crop_w * crop_h:
                continue
            texture, std = _texture_metrics(array[y0:y0 + crop_h, x0:x0 + crop_w])
            bird_overlap = _overlap_area(box, (bird_x, bird_y, bird_x + bird_w, bird_y + bird_h))
            return box, {
                "min_eye_distance_px": round(float(min_dist), 3),
                "head_span_px": round(float(head_span), 3),
                "distance_over_span": round(float(min_dist / max(1e-6, head_span)), 4),
                "bird_overlap_fraction": round(float(bird_overlap / float(crop_w * crop_h)), 4),
                "texture": round(float(texture), 3),
                "std": round(float(std), 3),
                "subtype": "cub_body" if want_body else "cub_branch_bg",
                "relaxed": True,
            }
    return None if best is None else (best[1], best[2])


def build_cub_nonhead(
    positives: dict[str, list[dict]], force: bool = False
) -> tuple[dict[str, list[dict]], dict]:
    rows = {split: [] for split in ("train", "val", "test")}
    stats = collections.Counter()
    subtypes = collections.Counter()
    distances: list[float] = []
    failures = 0
    started = time.perf_counter()
    for split in ("train", "val", "test"):
        for index, geometry in enumerate(positives[split]):
            image_path = resolve_path(geometry["image_path"])
            with Image.open(image_path) as handle:
                image = handle.convert("RGB")
            base_rng = random.Random(
                (SEED ^ 0xC0B ^ ((int(geometry["image_id"]) * 2654435761) & 0xFFFFFFFF)) & 0xFFFFFFFF
            )
            first_body = (base_rng.getrandbits(8) % 100) < 68
            wanted = [first_body]
            if split == "train" and int(geometry["image_id"]) % 4 == 0:
                wanted.append(not first_body)
            for crop_index, want_body in enumerate(wanted):
                found = find_nonhead_crop(image, geometry, base_rng, want_body=want_body)
                if found is None:
                    failures += 1
                    stats["no_candidate"] += 1
                    continue
                box, meta = found
                # The task requires a >= 2.5x head-span separation.  The
                # relaxed candidate is deliberately rejected rather than
                # silently weakening the hard-negative spec.
                if meta.get("relaxed") or float(meta["distance_over_span"]) < 2.5:
                    stats["rejected_below_2.5x"] += 1
                    continue
                out_path = (
                    NEG_DIR
                    / "cub_nonhead_body_branch"
                    / split
                    / f"{int(geometry['image_id']):05d}_{crop_index}.png"
                )
                out_path.parent.mkdir(parents=True, exist_ok=True)
                crop, padded = crop_resize(image, box)
                crop.save(out_path, format="PNG", optimize=False)
                rgb_mean = np.asarray(crop, dtype=np.float32).mean(axis=(0, 1))
                twig_hint = int(
                    meta["subtype"] == "cub_branch_bg"
                    and float(meta["texture"]) >= 2.5
                    and float(rgb_mean[0]) >= float(rgb_mean[2]) - 10.0
                )
                row = {
                    "sample_id": f"cub_neg_{int(geometry['image_id']):05d}_{crop_index}",
                    "kind": "neg",
                    "label": 0,
                    "source": "cub_nonhead_body_branch",
                    "subtype": meta["subtype"],
                    "split": split,
                    "image_path": relative_path(out_path),
                    "source_image": geometry["image_path"],
                    "source_image_id": int(geometry["image_id"]),
                    "crop_box": [int(value) for value in box],
                    "src_size": geometry["src_size"],
                    "crop_padded": bool(padded),
                    "eye_visible": 0,
                    "eye_mid": [0.5, 0.5],
                    "head_span_px": meta["head_span_px"],
                    "min_eye_distance_px": meta["min_eye_distance_px"],
                    "distance_over_span": meta["distance_over_span"],
                    "bird_overlap_fraction": meta["bird_overlap_fraction"],
                    "texture": meta["texture"],
                    "std": meta["std"],
                    "relaxed": bool(meta.get("relaxed", False)),
                    "twig_hint": twig_hint,
                }
                rows[split].append(row)
                stats[f"rows_{split}"] += 1
                subtypes[meta["subtype"]] += 1
                distances.append(float(meta["distance_over_span"]))
            if (index + 1) % 1000 == 0:
                log(
                    f"CUB non-head {split} {index + 1}/{len(positives[split])}: "
                    f"rows={sum(len(v) for v in rows.values())}"
                )

    for split in rows:
        rows[split].sort(key=lambda row: int(row["source_image_id"]))
        staged = WORK_DIR / f"cub_nonhead_{split}.jsonl"
        write_jsonl(staged, rows[split])
        log(f"staged {relative_path(staged)} rows={len(rows[split])} (merged into hard_neg_{split}.jsonl later)")
    summary = {
        "counts": {split: len(rows[split]) for split in rows},
        "total": sum(len(value) for value in rows.values()),
        "subtypes": dict(subtypes),
        "distance_over_span": percentiles(distances),
        "distance_over_span_min": round(min(distances), 4) if distances else None,
        "distance_rule": "crop centre >= 2.5x head_span from every visible head/eye point; head box overlap <= 0.5% (relaxed candidates are rejected, never saved)",
        "no_candidate": int(stats["no_candidate"]),
        "rejected_below_2.5x": int(stats["rejected_below_2.5x"]),
        "seconds": round(time.perf_counter() - started, 2),
    }
    write_json(WORK_DIR / "cub_nonhead_summary.json", summary)
    return rows, summary


# ---------------------------------------------------------------------------
# COCO non-bird pool and texture backgrounds
# ---------------------------------------------------------------------------

COCO_BIRD_TERMS = (
    "bird", "gull", "seagull", "duck", "goose", "swan", "eagle", "hawk", "owl",
    "penguin", "chicken", "pigeon", "dove", "crow", "raven", "sparrow", "finch",
    "parrot", "pelican", "heron", "stork", "flamingo", "turkey", "ostrich",
    "vulture", "falcon", "kite", "crane", "kingfisher", "woodpecker",
    "hummingbird", "albatross", "egret", "ibis", "loon", "puffin",
)
COCO_NATURE_TERMS = (
    "tree", "branch", "forest", "wood", "leaf", "leaves", "grass", "rock",
    "stone", "sky", "cloud", "water", "sea", "ocean", "beach", "sand", "field",
    "bush", "plant", "flower", "garden", "park", "mountain", "hill", "river",
    "lake", "snow", "desert", "dirt", "sun", "sunlight", "shadow", "twig",
)
COCO_HOLDOUT_IDS = {347664}  # used as the benchmark's small-bird paste background


def load_coco_pool() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    instances = json.loads(COCO_ANN.read_text(encoding="utf-8"))
    captions = json.loads(COCO_CAP.read_text(encoding="utf-8"))
    bird_id = next(category["id"] for category in instances["categories"] if category["name"] == "bird")
    bird_ann = {
        int(annotation["image_id"])
        for annotation in instances["annotations"]
        if int(annotation["category_id"]) == bird_id
    }
    caption_by_image: dict[int, list[str]] = collections.defaultdict(list)
    for annotation in captions["annotations"]:
        caption_by_image[int(annotation["image_id"])].append(str(annotation["caption"]).lower())
    bird_caption: set[int] = set()
    for image_id, texts in caption_by_image.items():
        joined = " ".join(texts)
        if any(re.search(r"\b" + re.escape(term) + r"\b", joined) for term in COCO_BIRD_TERMS):
            bird_caption.add(image_id)
    listed_bird: set[int] = set()
    if COCO_LIST.exists():
        for entry in json.loads(COCO_LIST.read_text(encoding="utf-8")):
            if entry.get("label") == "bird":
                listed_bird.add(int(entry["coco_id"]))
    strict: list[dict[str, Any]] = []
    for item in instances["images"]:
        image_id = int(item["id"])
        path = COCO_IMAGES / item["file_name"]
        if image_id in bird_ann or image_id in bird_caption or image_id in listed_bird:
            continue
        if image_id in COCO_HOLDOUT_IDS:
            continue
        if not path.is_file():
            continue
        texts = " ".join(caption_by_image.get(image_id, []))
        nature_score = sum(1 for term in COCO_NATURE_TERMS if re.search(r"\b" + re.escape(term) + r"\b", texts))
        strict.append(
            {
                "source_kind": "coco",
                "coco_id": image_id,
                "path": path,
                "file_name": item["file_name"],
                "split": split_from_crc(path),
                "nature_score": int(nature_score),
                "captions": texts[:500],
            }
        )
    strict.sort(key=lambda item: item["coco_id"])
    audit = {
        "val2017_images": len(instances["images"]),
        "bird_annotation_images": len(bird_ann),
        "bird_caption_images": len(bird_caption),
        "bird_listed_images": len(listed_bird),
        "bird_annotation_ids": sorted(bird_ann),
        "bird_caption_ids": sorted(bird_caption),
        "bird_listed_ids": sorted(listed_bird),
        "holdout_excluded": sorted(COCO_HOLDOUT_IDS),
        "strict_nonbird_images": len(strict),
        "strict_with_nature_caption": sum(1 for item in strict if item["nature_score"] > 0),
        "split": dict(collections.Counter(item["split"] for item in strict)),
        "caption_filter": "excluded any image with a COCO bird annotation, a bird caption term, or coco-list label=bird",
    }
    write_json(WORK_DIR / "coco_pool_summary.json", audit)
    return strict, audit


def _choose_coco_crop(
    array: np.ndarray,
    rng: random.Random,
    *,
    previous: tuple[int, int, int, int] | None = None,
    scale_range: tuple[float, float] = (0.35, 0.85),
) -> tuple[tuple[int, int, int, int], dict[str, Any]]:
    src_h, src_w = array.shape[:2]
    base = min(src_w, src_h * ASPECT)
    crop_w = int(round(base * rng.uniform(*scale_range)))
    crop_w = max(96, min(crop_w, src_w))
    crop_h = max(64, int(round(crop_w / ASPECT)))
    if crop_h > src_h:
        crop_h = src_h
        crop_w = min(src_w, max(96, int(round(crop_h * ASPECT))))
        crop_h = max(64, min(src_h, int(round(crop_w / ASPECT))))
    best: tuple[float, tuple[int, int, int, int], dict[str, Any]] | None = None
    for _ in range(24):
        x0 = rng.randint(0, max(0, src_w - crop_w))
        y0 = rng.randint(0, max(0, src_h - crop_h))
        box = (x0, y0, x0 + crop_w, y0 + crop_h)
        if previous is not None and _overlap_area(box, previous) > 0.30 * crop_w * crop_h:
            continue
        patch = array[y0:y0 + crop_h, x0:x0 + crop_w]
        texture, std = _texture_metrics(patch)
        brightness = float(patch.astype(np.float32).mean() / 255.0)
        score = texture + 0.3 * std + rng.uniform(0.0, 2.0)
        # A small deliberate bias toward high-key / glare backgrounds.
        if brightness > 0.62:
            score += 0.8
        if best is None or score > best[0]:
            best = (
                score,
                box,
                {
                    "texture": round(float(texture), 3),
                    "std": round(float(std), 3),
                    "brightness": round(float(brightness), 4),
                    "subtype": (
                        "coco_bright_background"
                        if brightness > 0.64
                        else ("coco_texture" if texture >= 3.0 else "coco_lowtexture")
                    ),
                },
            )
    if best is None:
        # Fallback: deterministic grid crop.
        x0 = (src_w - crop_w) // 2
        y0 = (src_h - crop_h) // 2
        box = (x0, y0, x0 + crop_w, y0 + crop_h)
        patch = array[y0:y0 + crop_h, x0:x0 + crop_w]
        texture, std = _texture_metrics(patch)
        return box, {
            "texture": round(float(texture), 3),
            "std": round(float(std), 3),
            "brightness": round(float(patch.astype(np.float32).mean() / 255.0), 4),
            "subtype": "coco_texture",
            "fallback": True,
        }
    return best[1], best[2]


def build_coco_generic(
    pool: list[dict[str, Any]], force: bool = False, limit: int | None = None
) -> tuple[dict[str, list[dict]], dict]:
    rows = {split: [] for split in ("train", "val", "test")}
    stats = collections.Counter()
    subtypes = collections.Counter()
    textures: list[float] = []
    started = time.perf_counter()
    items = pool[:limit] if limit else pool
    for index, item in enumerate(items):
        split = item["split"]
        with Image.open(item["path"]) as handle:
            image = handle.convert("RGB")
        array = np.asarray(image)
        rng = random.Random(
            (SEED ^ 0xC0C0 ^ ((int(item["coco_id"]) * 2654435761) & 0xFFFFFFFF)) & 0xFFFFFFFF
        )
        wanted = 2 if split == "train" and item["nature_score"] > 0 else 1
        previous = None
        for crop_index in range(wanted):
            box, meta = _choose_coco_crop(
                array,
                rng,
                previous=previous,
                scale_range=(0.30, 0.55) if crop_index else (0.45, 0.85),
            )
            previous = box
            out_path = (
                NEG_DIR
                / "coco_nonbird"
                / split
                / f"{int(item['coco_id']):012d}_{crop_index}.png"
            )
            out_path.parent.mkdir(parents=True, exist_ok=True)
            crop, padded = crop_resize(image, box)
            crop.save(out_path, format="PNG", optimize=False)
            row = {
                "sample_id": f"coco_neg_{int(item['coco_id']):012d}_{crop_index}",
                "kind": "neg",
                "label": 0,
                "source": "coco_nonbird",
                "subtype": meta["subtype"] if meta.get("subtype") != "coco_lowtexture" else "coco_texture",
                "split": split,
                "image_path": relative_path(out_path),
                "source_image": str(item["path"]),
                "source_image_id": int(item["coco_id"]),
                "crop_box": [int(value) for value in box],
                "src_size": [int(image.width), int(image.height)],
                "crop_padded": bool(padded),
                "eye_visible": 0,
                "eye_mid": [0.5, 0.5],
                "nature_score": int(item["nature_score"]),
                "texture": meta["texture"],
                "std": meta["std"],
                "brightness": meta["brightness"],
                "captions": item["captions"][:220],
                "twig_hint": int(
                    any(
                        re.search(r"\b" + re.escape(term) + r"\b", item["captions"])
                        for term in ("branch", "twig", "tree", "forest", "wood", "leaf", "leaves", "bush", "plant")
                    )
                ),
            }
            rows[split].append(row)
            stats[f"rows_{split}"] += 1
            subtypes[row["subtype"]] += 1
            textures.append(float(meta["texture"]))
        if (index + 1) % 500 == 0:
            log(
                f"COCO generic {index + 1}/{len(items)}: "
                f"rows={sum(len(v) for v in rows.values())}"
            )
    for split in rows:
        rows[split].sort(key=lambda row: int(row["source_image_id"]))
        write_jsonl(WORK_DIR / f"coco_nonbird_{split}.jsonl", rows[split])
        log(f"staged COCO nonbird {split} rows={len(rows[split])}")
    summary = {
        "counts": {split: len(rows[split]) for split in rows},
        "total": sum(len(value) for value in rows.values()),
        "subtypes": dict(subtypes),
        "texture": percentiles(textures),
        "images_used": len({row["source_image_id"] for split in rows for row in rows[split]}),
        "images_available": len(pool),
        "seconds": round(time.perf_counter() - started, 2),
    }
    write_json(WORK_DIR / "coco_nonbird_summary.json", summary)
    return rows, summary


# ---------------------------------------------------------------------------
# PCNNP744_V2 real false-positive mining
# ---------------------------------------------------------------------------


def _load_v2() -> tuple[Any, Any, Any]:
    if not V2_BIN.is_file():
        raise FileNotFoundError(V2_BIN)
    if not V2_DLL.is_file():
        raise FileNotFoundError(V2_DLL)
    sys.path.insert(0, str(REF))
    sys.path.insert(0, str(BENCH))
    import torch
    import run_benchmark as rb
    from consumer import Consumer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the PCNNP744_V2 hard-negative mining step")
    lib = C.CDLL(str(V2_DLL))
    lib.phys_matrix_accum.restype = C.c_int
    lib.phys_matrix_accum.argtypes = [C.c_void_p] * 5 + [C.c_int] * 16 + [C.c_void_p] * 3
    body = rb.load_reference_body(V2_BIN, 0x40)
    expected = rb.MODEL_SPECS["v2"]["expected_body_sha256"]
    actual = rb.sha256_bytes(body)
    if actual != expected:
        raise RuntimeError(f"V2 body SHA mismatch: {actual} != {expected}")
    model = rb.CudaPhysicalStream(body, lib)
    consumer = Consumer()
    return model, consumer, rb


def _v2_sources(pool: list[dict[str, Any]]) -> list[dict[str, Any]]:
    sources: list[dict[str, Any]] = []
    for item in pool:
        sources.append(
            {
                "source_kind": "coco",
                "source_id": int(item["coco_id"]),
                "path": item["path"],
                "split": item["split"],
            }
        )
    for path in sorted(FLY_ROOT.glob("*")):
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        if "bird" in path.stem.lower():
            continue
        sources.append(
            {
                "source_kind": "fly",
                "source_id": path.stem,
                "path": path,
                "split": split_from_crc(path),
            }
        )
    return sources


def mine_v2_records(
    sources: list[dict[str, Any]], force: bool = False
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    cache = WORK_DIR / "v2_mined.jsonl"
    if cache.exists() and not force:
        rows = read_jsonl(cache)
        summary = read_json(WORK_DIR / "v2_mining_summary.json", {})
        log(f"reused V2 mining cache {cache.relative_to(ROOT)} rows={len(rows)}")
        return rows, summary

    model, consumer, rb = _load_v2()
    import torch

    rows: list[dict[str, Any]] = []
    raw_by_slot = collections.Counter()
    kept_by_slot = collections.Counter()
    kept_per_source = collections.Counter()
    images_with_raw = 0
    started = time.perf_counter()
    batch_size = V2_BATCH

    def preprocess(path: Path) -> np.ndarray:
        with Image.open(path) as handle:
            return np.asarray(
                handle.convert("RGB").resize((384, 256), Image.Resampling.BILINEAR),
                dtype=np.uint8,
            )

    for start in range(0, len(sources), batch_size):
        chunk = sources[start:start + batch_size]
        arrays = np.stack([preprocess(item["path"]) for item in chunk])
        pixels = (
            torch.from_numpy(arrays)
            .permute(0, 3, 1, 2)
            .contiguous()
            .cuda()
            .float()
            / 256.0
        )
        with torch.inference_mode():
            fine, coarse = model(pixels)
        for index, item in enumerate(chunk):
            records = rb.decode_heads(consumer, fine[index:index + 1], coarse[index:index + 1])
            raw: list[dict[str, Any]] = []
            for record in records:
                slot = int(record[5])
                score = int(record[4])
                if slot not in V2_SLOTS or score < V2_THRESHOLD:
                    continue
                x, y, w, h = (float(value) for value in record[:4])
                if w < 2.0 or h < 2.0:
                    continue
                raw.append(
                    {
                        "slot": slot,
                        "score": score,
                        "net_box": [round(x, 3), round(y, 3), round(w, 3), round(h, 3)],
                    }
                )
                raw_by_slot[str(slot)] += 1
            if raw:
                images_with_raw += 1
            raw.sort(key=lambda record: (-record["score"], record["slot"]))
            kept: list[dict[str, Any]] = []
            for candidate in raw:
                if len(kept) >= 4:
                    break
                cx, cy, cw, ch = candidate["net_box"]
                box = (cx, cy, cx + cw, cy + ch)
                duplicate = False
                for existing in kept:
                    ex, ey, ew, eh = existing["net_box"]
                    ebox = (ex, ey, ex + ew, ey + eh)
                    inter = _overlap_area(box, ebox)
                    union = cw * ch + ew * eh - inter
                    if union > 0 and inter / union > 0.45:
                        duplicate = True
                        break
                if duplicate:
                    continue
                kept.append(candidate)
                kept_by_slot[str(candidate["slot"])] += 1
            if kept:
                kept_per_source[item["source_kind"]] += len(kept)
            with Image.open(item["path"]) as handle:
                src_size = [int(handle.width), int(handle.height)]
            rows.append(
                {
                    "source_kind": item["source_kind"],
                    "source_id": item["source_id"],
                    "source_path": str(item["path"]),
                    "split": item["split"],
                    "src_size": src_size,
                    "raw_count": len(raw),
                    "raw_by_slot": dict(collections.Counter(str(r["slot"]) for r in raw)),
                    "kept": kept,
                }
            )
        if (start // batch_size + 1) % 20 == 0:
            log(
                f"V2 mined {start + len(chunk)}/{len(sources)} images: "
                f"raw={sum(raw_by_slot.values())} kept={sum(kept_by_slot.values())}"
            )
    write_jsonl(cache, rows)
    summary = {
        "model": "PCNNP744_V2.BIN",
        "body_sha256": "de9703fcc8d1711a9121581140cf376c7fe25dbf46fc493ad38da2d95fb0e838",
        "threshold": V2_THRESHOLD,
        "slots": list(V2_SLOTS),
        "images_scanned": len(sources),
        "images_scanned_by_kind": dict(collections.Counter(item["source_kind"] for item in sources)),
        "images_with_raw_ge100": images_with_raw,
        "raw_boxes_ge100": int(sum(raw_by_slot.values())),
        "raw_by_slot": dict(raw_by_slot),
        "kept_boxes_after_dedup": int(sum(kept_by_slot.values())),
        "kept_by_slot": dict(kept_by_slot),
        "kept_by_source_kind": dict(kept_per_source),
        "dedup": "max 4 boxes/image, greedy score order, skip IoU>0.45",
        "seconds": round(time.perf_counter() - started, 2),
    }
    write_json(WORK_DIR / "v2_mining_summary.json", summary)
    log(f"V2 mining done: {summary}")
    return rows, summary


def _v2_crop_box(net_box: Sequence[float], src_size: Sequence[int]) -> list[int]:
    src_w, src_h = int(src_size[0]), int(src_size[1])
    x, y, w, h = (float(value) for value in net_box)
    sx = x * src_w / 384.0
    sy = y * src_h / 256.0
    sw = w * src_w / 384.0
    sh = h * src_h / 256.0
    crop_w = max(sw, 1.5 * sh) * 1.35
    crop_w = max(crop_w, 24.0)
    crop_h = crop_w / ASPECT
    if crop_w > src_w:
        crop_w = float(src_w)
        crop_h = crop_w / ASPECT
    if crop_h > src_h:
        crop_h = float(src_h)
        crop_w = crop_h * ASPECT
    box = make_crop_box(sx + sw / 2.0, sy + sh / 2.0, crop_w, src_w, src_h)
    return [int(value) for value in box]


def build_v2_crops(
    mined: list[dict[str, Any]], force: bool = False
) -> tuple[dict[str, list[dict]], dict]:
    rows = {split: [] for split in ("train", "val", "test")}
    stats = collections.Counter()
    slots = collections.Counter()
    sources = collections.Counter()
    upscales: list[float] = []
    kept_texture: list[float] = []
    kept_std: list[float] = []
    started = time.perf_counter()
    for index, item in enumerate(mined):
        if not item.get("kept"):
            continue
        with Image.open(item["source_path"]) as handle:
            image = handle.convert("RGB")
        source_id = item["source_id"]
        for crop_index, record in enumerate(item["kept"]):
            box = _v2_crop_box(record["net_box"], item["src_size"])
            x0, y0, x1, y1 = box
            if x1 - x0 < 16 or y1 - y0 < 10:
                stats["skipped_too_small"] += 1
                continue
            crop, padded = crop_resize(image, box)
            array = np.asarray(crop).astype(np.float32)
            std = float(array.std())
            rgb_mean = array.mean(axis=(0, 1))
            if std < 2.0:
                stats["skipped_flat"] += 1
                continue
            texture, _ = _texture_metrics(np.asarray(crop))
            split = item["split"]
            source_tag = str(source_id).replace("\\", "_").replace("/", "_")
            out_path = (
                NEG_DIR
                / "v2_fp_mine"
                / split
                / f"{item['source_kind']}_{source_tag}_{crop_index}.png"
            )
            out_path.parent.mkdir(parents=True, exist_ok=True)
            crop.save(out_path, format="PNG", optimize=False)
            row = {
                "sample_id": f"v2_{item['source_kind']}_{source_tag}_{crop_index}",
                "kind": "neg",
                "label": 0,
                "source": "v2_fp_mine",
                "subtype": "v2_fp",
                "split": split,
                "image_path": relative_path(out_path),
                "source_image": str(item["source_path"]),
                "source_image_id": source_id,
                "source_kind": item["source_kind"],
                "crop_box": [int(value) for value in box],
                "src_size": item["src_size"],
                "crop_padded": bool(padded),
                "net_box": record["net_box"],
                "slot": int(record["slot"]),
                "score": int(record["score"]),
                "eye_visible": 0,
                "eye_mid": [0.5, 0.5],
                "texture": round(float(texture), 3),
                "std": round(float(std), 3),
                "upscale": round(96.0 / max(1, x1 - x0), 4),
                "twig_hint": int(texture >= 3.0 and std >= 12.0 and rgb_mean[0] >= rgb_mean[2] - 8.0),
            }
            rows[split].append(row)
            stats[f"rows_{split}"] += 1
            slots[str(record["slot"])] += 1
            sources[item["source_kind"]] += 1
            upscales.append(float(row["upscale"]))
            kept_texture.append(float(texture))
            kept_std.append(std)
        if (index + 1) % 500 == 0:
            log(
                f"V2 crops {index + 1}/{len(mined)}: "
                f"rows={sum(len(v) for v in rows.values())}"
            )
    for split in rows:
        rows[split].sort(key=lambda row: (str(row["source_kind"]), str(row["source_image_id"]), int(row["slot"])))
        write_jsonl(WORK_DIR / f"v2_fp_{split}.jsonl", rows[split])
        log(f"staged V2 FP {split} rows={len(rows[split])}")
    summary = {
        "counts": {split: len(rows[split]) for split in rows},
        "total": sum(len(value) for value in rows.values()),
        "by_slot": dict(slots),
        "by_source_kind": dict(sources),
        "upscale": percentiles(upscales),
        "texture": percentiles(kept_texture),
        "std": percentiles(kept_std),
        "skipped_too_small": int(stats["skipped_too_small"]),
        "skipped_flat": int(stats["skipped_flat"]),
        "seconds": round(time.perf_counter() - started, 2),
    }
    write_json(WORK_DIR / "v2_crops_summary.json", summary)
    return rows, summary


def build_hard_neg_manifests() -> dict[str, int]:
    """Merge the three staged families into the public hard_neg_*.jsonl files."""
    counts: dict[str, int] = {}
    for split in ("train", "val", "test"):
        rows: list[dict] = []
        for name in ("cub_nonhead", "coco_nonbird", "v2_fp"):
            path = WORK_DIR / f"{name}_{split}.jsonl"
            if path.exists():
                rows.extend(read_jsonl(path))
        rows.sort(key=lambda row: (str(row["source"]), str(row.get("source_image_id", "")), str(row["sample_id"])))
        write_jsonl(OUT / f"hard_neg_{split}.jsonl", rows)
        counts[split] = len(rows)
        log(f"wrote hard_neg_{split}.jsonl rows={len(rows)}")
    return counts


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------


def _count_by(rows: Sequence[dict], key: str) -> dict[str, int]:
    return dict(collections.Counter(str(row.get(key)) for row in rows))


def build_manifest() -> dict[str, Any]:
    positives = load_positive_rows()
    negatives = {split: read_jsonl(OUT / f"hard_neg_{split}.jsonl") for split in ("train", "val", "test")}
    cub_summary = read_json(WORK_DIR / "cub_positives_summary.json", {})
    cub_neg_summary = read_json(WORK_DIR / "cub_nonhead_summary.json", {})
    coco_pool_summary = read_json(WORK_DIR / "coco_pool_summary.json", {})
    coco_neg_summary = read_json(WORK_DIR / "coco_nonbird_summary.json", {})
    v2_mining = read_json(WORK_DIR / "v2_mining_summary.json", {})
    v2_crops = read_json(WORK_DIR / "v2_crops_summary.json", {})

    pos_counts = {split: len(positives[split]) for split in positives}
    neg_counts = {split: len(negatives[split]) for split in negatives}
    by_source = {
        split: dict(collections.Counter(str(row["source"]) for row in negatives[split]))
        for split in negatives
    }
    by_source_total = dict(
        collections.Counter(str(row["source"]) for split in negatives for row in negatives[split])
    )
    by_subtype_total = dict(
        collections.Counter(str(row.get("subtype")) for split in negatives for row in negatives[split])
    )
    eye_counts = dict(collections.Counter(str(row["eye_count"]) for split in positives for row in positives[split]))
    eye_visible_counts = {
        split: {
            "visible": int(sum(1 for row in positives[split] if int(row.get("eye_visible", 1)) == 1)),
            "no_eye": int(sum(1 for row in positives[split] if int(row.get("eye_visible", 1)) == 0)),
        }
        for split in positives
    }
    cub = load_cub()
    official_by_split = collections.Counter(cub_split(image_id, cub["official"]) for image_id in cub["images"])
    split_audit = {
        split: {
            "official_images": int(official_by_split[split]),
            "positives": int(len(positives[split])),
            "eye_visible": int(eye_visible_counts[split]["visible"]),
            "no_eye_visible": int(eye_visible_counts[split]["no_eye"]),
        }
        for split in ("train", "val", "test")
    }
    head_sources = dict(
        collections.Counter(str(row["head_box_source"]) for split in positives for row in positives[split])
    )
    fills = [float(row["head_fill_kept"]) for split in positives for row in positives[split]]
    raw_fills = [float(row["head_fill_raw"]) for split in positives for row in positives[split]]
    spans = [float(row["head_span_px"]) for split in positives for row in positives[split]]
    head_ws = [float(row["head_w_px"]) for split in positives for row in positives[split]]
    head_hs = [float(row["head_h_px"]) for split in positives for row in positives[split]]
    scales = [float(row["effective_scale"]) for split in positives for row in positives[split]]
    eval_fills = [
        float(row["eval_crop"]["head_fill"])
        for split in ("val", "test")
        for row in positives[split]
        if row.get("eval_crop")
    ]
    eval_scales = [
        float(row["eval_crop"]["scale"])
        for split in ("val", "test")
        for row in positives[split]
        if row.get("eval_crop")
    ]

    manifest: dict[str, Any] = {
        "schema": "bird_head_zoom_v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "route": "BIRD_REFINE / BIRDNP bird-head zoom (96x64), faces abandoned",
        "stage": "1A dataset construction + hard-negative mining + GT preview; NO training",
        "seed": SEED,
        "paths": {
            "root": relative_path(OUT),
            "positives": {split: relative_path(OUT / f"bird_head_{split}.jsonl") for split in positives},
            "hard_negatives": {split: relative_path(OUT / f"hard_neg_{split}.jsonl") for split in negatives},
            "pos_crops": relative_path(POS_DIR),
            "neg_crops": relative_path(NEG_DIR),
            "preview": relative_path(PREVIEW),
        },
        "spec": {
            "input_size": [OUT_W, OUT_H],
            "aspect": "3:2",
            "head_points": {str(part): HEAD_ID_NAMES[part] for part in HEAD_IDS},
            "head_box": (
                "visible head-point envelope, outlier-trimmed at 1.15x head scale; "
                "3:2 crop sized by max(head_w,1.5*head_h)/fill with fill target 0.52-0.64; "
                "eye-only images use a 0.32*min(bird_w,bird_h) box around the eye anchor"
            ),
            "head_box_scale_note": (
                "The effective crop/head-span factor is 1.61-2.50 (p50 1.81). "
                "Near-square heads need >1.8 to keep the 3:2 frame from clipping and "
                "to meet the requested 45-70% head fill; the exact per-image fill is "
                "reported in cub.head_fill_kept_all."
            ),
            "eval_fill_note": (
                "Base crops are 100% inside 0.45-0.70. The +-20% translation / +-25% "
                "scale evaluation jitter can push the displayed fill to ~0.73 at p90; "
                "the manifest reports the realised eval distribution separately."
            ),
            "eye_target": "single visible eye if eye_count==1; midpoint if both eyes visible; [1,0,0.5,0.5] (coordinate loss masked) when no eye is visible; negatives (0,0,0.5,0.5)",
            "splits": {
                "cub": "official train_test_split.txt; val = official train image_id%10==0; test = all 5794 official test images; no overlap. All 11788 official images are represented; the 335 images without a visible eye keep eye_visible=0 and a masked coordinate target.",
                "coco": "strict non-bird COCO val2017 images, split by CRC32(path)%10 (<8 train, ==8 val, else test), source-image disjoint",
                "fly": "non-bird fly/*.jpg, split by CRC32(path)%10, source-image disjoint; fly-bird.jpg excluded",
            },
            "online_train_jitter": {"translate": 0.20, "scale": 0.25},
            "eval_jitter": {
                "translate": 0.20,
                "scale": 0.25,
                "log_uniform_scale": True,
                "eye_margin": 0.03,
                "deterministic_seed": "SEED ^ image_id*0x9E3779B1 ^ split_bit*0x85EBCA6B",
                "saved_size": [OUT_W, OUT_H],
            },
            "augmentations": {
                "horizontal_flip": 0.5,
                "lowlight_iso": "EV -0.6..-2.2, shot/read noise",
                "brightness_contrast": "0.85-1.15 / 0.90-1.10",
                "motion_defocus": "3-8 px directional + 0.35-0.9 px gaussian, p=0.30",
                "dark_twig_occlusion": "1-2 thin branches + twigs, p=0.35",
            },
        },
        "counts": {
            "positives": {**pos_counts, "total": sum(pos_counts.values())},
            "positive_eye_visible": eye_visible_counts,
            "hard_negatives": {**neg_counts, "total": sum(neg_counts.values())},
            "hard_negatives_by_source": {**by_source, "total": by_source_total},
            "hard_negatives_by_subtype": by_subtype_total,
            "all_samples": {
                split: pos_counts[split] + neg_counts[split]
                for split in ("train", "val", "test")
            },
        },
        "loader": {
            "train_negative_fraction": 0.5,
            "train_rows_per_epoch": pos_counts["train"] + min(neg_counts["train"], pos_counts["train"]),
            "val_rows": pos_counts["val"] + neg_counts["val"],
            "test_rows": pos_counts["test"] + neg_counts["test"],
            "note": (
                "Train sees all 5380 positives plus 5380 deterministically sampled "
                "hard negatives per epoch (set_epoch resamples); val/test expose the "
                "full hard-negative pools."
            ),
        },
        "cub": {
            **cub_summary,
            "eye_count_distribution": eye_counts,
            "eye_visible_counts": eye_visible_counts,
            "split_audit": split_audit,
            "head_box_source_distribution": head_sources,
            "head_fill_kept_all": percentiles(fills),
            "head_fill_kept_in_0.45_0.70": round(
                float(sum(1 for value in fills if 0.45 <= value <= 0.70) / max(1, len(fills))), 5
            ),
            "head_fill_raw_all": percentiles(raw_fills),
            "head_w_px_all": percentiles(head_ws),
            "head_h_px_all": percentiles(head_hs),
            "head_span_px_all": percentiles(spans),
            "effective_scale_all": percentiles(scales),
            "eval_crop_head_fill": percentiles(eval_fills),
            "eval_crop_scale": percentiles(eval_scales),
            "eval_crops": sum(
                1 for split in ("val", "test") for row in positives[split] if row.get("eval_crop")
            ),
        },
        "hard_negatives": {
            "v2_fp_mine": {
                "mining": v2_mining,
                "crops": v2_crops,
                "note": "PCNNP744_V2 raw/near-threshold boxes at score>=100 on strict non-bird COCO + fly; slots 1/2/3/5; 3:2 crop from the original image, not from the 384x256 detector canvas",
            },
            "cub_nonhead_body_branch": cub_neg_summary,
            "coco_nonbird": {
                "pool": coco_pool_summary,
                "crops": coco_neg_summary,
            },
        },
        "leakage": {},
        "checksums": {},
        "preview": {"path": relative_path(PREVIEW), "positives": PREVIEW_POS, "hard_negatives": PREVIEW_NEG},
    }
    manifest["leakage"] = leakage_audit(positives, negatives, coco_pool_summary)
    for split in ("train", "val", "test"):
        manifest["checksums"][f"bird_head_{split}.jsonl"] = sha256_file(OUT / f"bird_head_{split}.jsonl")
        manifest["checksums"][f"hard_neg_{split}.jsonl"] = sha256_file(OUT / f"hard_neg_{split}.jsonl")
    if PREVIEW.exists():
        manifest["checksums"][PREVIEW.name] = sha256_file(PREVIEW)
    write_json(OUT / "manifest.json", round_floats(manifest, 6))
    log(f"wrote {relative_path(OUT / 'manifest.json')}")
    return manifest


def leakage_audit(
    positives: dict[str, list[dict]],
    negatives: dict[str, list[dict]],
    coco_pool_summary: dict[str, Any],
) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    def check(name: str, ok: bool, detail: Any) -> None:
        checks.append({"check": name, "ok": bool(ok), "detail": detail})

    cub_sets = {split: {int(row["image_id"]) for row in positives[split]} for split in positives}
    check("cub_pos_train_val_disjoint", not (cub_sets["train"] & cub_sets["val"]), len(cub_sets["train"] & cub_sets["val"]))
    check("cub_pos_train_test_disjoint", not (cub_sets["train"] & cub_sets["test"]), len(cub_sets["train"] & cub_sets["test"]))
    check("cub_pos_val_test_disjoint", not (cub_sets["val"] & cub_sets["test"]), len(cub_sets["val"] & cub_sets["test"]))

    cub_neg_sets = {
        split: {
            int(row["source_image_id"])
            for row in negatives[split]
            if row["source"] == "cub_nonhead_body_branch"
        }
        for split in negatives
    }
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        check(
            f"cub_neg_{left}_{right}_disjoint",
            not (cub_neg_sets[left] & cub_neg_sets[right]),
            len(cub_neg_sets[left] & cub_neg_sets[right]),
        )
    check(
        "cub_pos_same_split_as_nonhead",
        all(cub_neg_sets[split] <= cub_sets[split] for split in positives),
        {
            split: len(cub_neg_sets[split] - cub_sets[split])
            for split in positives
        },
    )

    coco_sets = {
        split: {
            int(row["source_image_id"])
            for row in negatives[split]
            if row["source"] in {"coco_nonbird", "v2_fp_mine"} and row.get("source_kind", "coco") == "coco"
        }
        for split in negatives
    }
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        check(
            f"coco_source_{left}_{right}_disjoint",
            not (coco_sets[left] & coco_sets[right]),
            len(coco_sets[left] & coco_sets[right]),
        )
    fly_sets = {
        split: {
            str(row["source_image_id"])
            for row in negatives[split]
            if row["source"] == "v2_fp_mine" and row.get("source_kind") == "fly"
        }
        for split in negatives
    }
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        check(
            f"fly_source_{left}_{right}_disjoint",
            not (fly_sets[left] & fly_sets[right]),
            len(fly_sets[left] & fly_sets[right]),
        )
    check(
        "coco_bird_images_absent_from_v2_negatives",
        not (
            set().union(*coco_sets.values())
            & (
                set(int(value) for value in coco_pool_summary.get("bird_annotation_ids", []))
                | set(int(value) for value in coco_pool_summary.get("bird_caption_ids", []))
                | set(int(value) for value in coco_pool_summary.get("bird_listed_ids", []))
            )
        ),
        {
            "bird_annotation_images": coco_pool_summary.get("bird_annotation_images"),
            "bird_caption_images": coco_pool_summary.get("bird_caption_images"),
            "strict_nonbird_images": coco_pool_summary.get("strict_nonbird_images"),
            "negative_source_ids": len(set().union(*coco_sets.values())),
            "filter": coco_pool_summary.get("caption_filter"),
        },
    )
    fly_ids = {value for values in fly_sets.values() for value in values}
    check(
        "fly_bird_image_excluded",
        all("bird" not in value.lower() for value in fly_ids),
        {"fly_negative_sources": sorted(fly_ids)},
    )
    all_pos = sum(len(value) for value in positives.values())
    all_neg = sum(len(value) for value in negatives.values())
    check("nonempty", all_pos > 0 and all_neg > 0, {"positives": all_pos, "hard_negatives": all_neg})
    return {"passed": all(item["ok"] for item in checks), "checks": checks}


# ---------------------------------------------------------------------------
# Human review sheet
# ---------------------------------------------------------------------------


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for name in ("arial.ttf", "segoeui.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            continue
    return ImageFont.load_default()


def _draw_cross(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    *,
    arm: int = 7,
    colour: tuple[int, int, int] = (235, 20, 20),
    halo: bool = True,
) -> None:
    if halo:
        draw.line([x - arm - 2, y, x + arm + 2, y], fill=(255, 255, 255), width=5)
        draw.line([x, y - arm - 2, x, y + arm + 2], fill=(255, 255, 255), width=5)
    draw.line([x - arm, y, x + arm, y], fill=colour, width=2)
    draw.line([x, y - arm, x, y + arm], fill=colour, width=2)


def _draw_diamond(draw: ImageDraw.ImageDraw, x: float, y: float, r: int, colour: tuple[int, int, int]) -> None:
    draw.polygon([(x, y - r), (x + r, y), (x, y + r), (x - r, y)], outline=colour, width=2)


def _pick_preview_positives(positives: dict[str, list[dict]]) -> list[dict]:
    rng = random.Random(0xB12D5EED)
    picked: list[dict] = []
    used_classes: set[int] = set()
    for split, count in (("val", PREVIEW_POS // 2), ("test", PREVIEW_POS - PREVIEW_POS // 2)):
        pool = [
            row
            for row in positives[split]
            if row.get("eval_crop") and int(row.get("eye_visible", 1)) == 1
        ]
        rng.shuffle(pool)
        # First include one dual-eye sample per split if available.
        dual = next((row for row in pool if int(row.get("both_eyes_visible", 0)) == 1), None)
        split_picked: list[dict] = []
        if dual is not None:
            split_picked.append(dual)
        for row in pool:
            if len(split_picked) >= count:
                break
            if row in split_picked:
                continue
            if int(row["class_id"]) in used_classes and len(split_picked) < count - 2:
                continue
            split_picked.append(row)
            used_classes.add(int(row["class_id"]))
        if len(split_picked) < count:
            for row in pool:
                if len(split_picked) >= count:
                    break
                if row not in split_picked:
                    split_picked.append(row)
        picked.extend(split_picked[:count])
    if len(picked) < PREVIEW_POS:
        pool = [
            row
            for split in ("val", "test")
            for row in positives[split]
            if row.get("eval_crop") and int(row.get("eye_visible", 1)) == 1 and row not in picked
        ]
        rng.shuffle(pool)
        picked.extend(pool[: PREVIEW_POS - len(picked)])
    return picked[:PREVIEW_POS]


def _pick_preview_negatives(negatives: dict[str, list[dict]]) -> list[dict]:
    rng = random.Random(0xBAD5EED)
    pool = [row for split in ("val", "test") for row in negatives[split]]
    if len(pool) < PREVIEW_NEG:
        pool += [row for row in negatives["train"]]
    picked: list[dict] = []

    def take(predicate, count: int, *, prefer_twig: bool = False) -> None:
        candidates = [row for row in pool if row not in picked and predicate(row)]
        if prefer_twig:
            # Show the reviewer actual twig/leaf/feather hard negatives where
            # available, but keep some diversity via the seeded tie-break.
            decorated = [
                (
                    int(row.get("twig_hint", 0)),
                    int(row.get("nature_score", 0)),
                    float(row.get("texture", 0.0)),
                    rng.random(),
                    row,
                )
                for row in candidates
            ]
            decorated.sort(key=lambda item: item[:4], reverse=True)
            picked.extend(item[4] for item in decorated[:count])
        else:
            rng.shuffle(candidates)
            picked.extend(candidates[:count])

    v2 = [row for row in pool if row["source"] == "v2_fp_mine"]
    # Prefer sharp, minimally upscaled crops for the human sheet; fall back to
    # the remaining high-score real false positives to keep slot diversity.
    v2_sharp = [
        row
        for row in v2
        if float(row.get("upscale", 99.0)) <= 2.0 and float(row.get("std", 0.0)) >= 10.0
    ]
    v2_ordered = sorted(
        v2_sharp, key=lambda row: (-int(row.get("score", 0)), -int(row.get("twig_hint", 0)))
    ) + sorted(
        (row for row in v2 if row not in v2_sharp),
        key=lambda row: (-int(row.get("score", 0)), -int(row.get("twig_hint", 0))),
    )
    slots_seen: set[int] = set()
    for row in v2_ordered:
        if len([item for item in picked if item["source"] == "v2_fp_mine"]) >= 4:
            break
        if int(row.get("slot", 0)) in slots_seen and len(slots_seen) < 4:
            continue
        picked.append(row)
        slots_seen.add(int(row.get("slot", 0)))
    take(lambda row: row["source"] == "cub_nonhead_body_branch" and row.get("subtype") == "cub_body", 2)
    take(
        lambda row: row["source"] == "cub_nonhead_body_branch" and row.get("subtype") == "cub_branch_bg",
        2,
        prefer_twig=True,
    )
    take(lambda row: row["source"] == "coco_nonbird", 4, prefer_twig=True)
    if len(picked) < PREVIEW_NEG:
        take(lambda row: True, PREVIEW_NEG - len(picked))
    return picked[:PREVIEW_NEG]


def render_preview(force: bool = False) -> Path:
    positives = load_positive_rows()
    negatives = {split: read_jsonl(OUT / f"hard_neg_{split}.jsonl") for split in ("train", "val", "test")}
    pos_rows = _pick_preview_positives(positives)
    neg_rows = _pick_preview_negatives(negatives)
    if len(pos_rows) != PREVIEW_POS or len(neg_rows) != PREVIEW_NEG:
        raise RuntimeError(
            f"preview selection incomplete: {len(pos_rows)} positives, {len(neg_rows)} negatives"
        )

    tile_w, tile_h = OUT_W * 2, OUT_H * 2  # 192 x 128
    cell_w, cell_h = 214, 186
    cols = 4
    header = 92
    section = 30
    pos_origin = header + section + 4
    neg_origin = pos_origin + 4 * cell_h + section
    width = cols * cell_w
    height = neg_origin + 3 * cell_h + 56
    canvas = Image.new("RGB", (width, height), (250, 250, 250))
    draw = ImageDraw.Draw(canvas)
    title_font = _font(20)
    small_font = _font(10)
    label_font = _font(11)
    header_font = _font(14)
    draw.text((14, 12), "Bird-head zoom 96x64 - Stage 1A GT review", fill=(20, 20, 20), font=title_font)
    draw.text(
        (14, 40),
        "Green frame = 96x64 head ROI (2x) | red cross = visible bird eye | yellow diamond = midpoint target when both eyes are visible",
        fill=(70, 70, 70),
        font=small_font,
    )
    draw.text(
        (14, 55),
        "Red frame = hard negative (v2_fp_mine / cub_nonhead_body_branch / coco_nonbird) | no model training was started",
        fill=(70, 70, 70),
        font=small_font,
    )
    draw.text(
        (14, 70),
        "Review set: 16 real CUB head crops + 12 hard negatives | fill = displayed eval crop (base boxes 0.45-0.70; +-25% eval jitter applies)",
        fill=(70, 70, 70),
        font=small_font,
    )

    def draw_tile(row: dict, index: int, positive: bool) -> None:
        col = index % cols
        row_idx = index // cols
        x = col * cell_w + 8
        origin = pos_origin if positive else neg_origin
        y = origin + row_idx * cell_h + 4
        image_path = resolve_path(row["eval_crop"]["path"]) if positive else resolve_path(row["image_path"])
        with Image.open(image_path) as handle:
            image = handle.convert("RGB").resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        canvas.paste(image, (x, y))
        border = (0, 170, 60) if positive else (220, 30, 30)
        draw.rectangle([x - 2, y - 2, x + tile_w + 2, y + tile_h + 2], outline=border, width=3)
        if positive:
            eye_norm = row["eval_crop"].get("eyes_norm", {})
            for name in ("left", "right"):
                point = eye_norm.get(name)
                if point:
                    px = x + float(point[0]) * tile_w
                    py = y + float(point[1]) * tile_h
                    _draw_cross(draw, px, py, arm=7)
            target = row["eval_crop"]["eye_primary_norm"]
            if int(row.get("both_eyes_visible", 0)) == 1:
                _draw_diamond(draw, x + float(target[0]) * tile_w, y + float(target[1]) * tile_h, 5, (250, 200, 0))
            split = row["split"]
            class_name = str(row["class_name"]).split(".")[-1].replace("_", " ")
            draw.text(
                (x, y + tile_h + 6),
                f"#{int(row['image_id']):05d} {split}  {class_name[:26]}",
                fill=(20, 20, 20),
                font=label_font,
            )
            draw.text(
                (x, y + tile_h + 21),
                f"eyes={int(row['eye_count'])}  fill={float(row['eval_crop'].get('head_fill', row['head_fill_kept'])):.2f}  span={float(row['head_span_px']):.0f}px",
                fill=(70, 70, 70),
                font=small_font,
            )
        else:
            source = row["source"]
            if source == "v2_fp_mine":
                detail = f"slot {int(row.get('slot', 0))}  score {int(row.get('score', 0))}"
            elif source == "cub_nonhead_body_branch":
                detail = f"{row.get('subtype', 'cub')}  d/head {float(row.get('distance_over_span', 0)):.1f}x"
            else:
                detail = f"{row.get('subtype', 'coco')}  tex {float(row.get('texture', 0)):.1f}"
            draw.text((x, y + tile_h + 6), f"{source}  [{row['split']}]", fill=(180, 20, 20), font=label_font)
            draw.text((x, y + tile_h + 21), detail, fill=(70, 70, 70), font=small_font)

    # Section bars are laid out before their tile grids, never behind them.
    draw.rectangle([0, header - 4, width, header + section - 8], fill=(226, 244, 232))
    draw.text((14, header + 2), f"POSITIVES - real CUB head-zoom 96x64 ({PREVIEW_POS})", fill=(0, 110, 40), font=header_font)
    for index, row in enumerate(pos_rows):
        draw_tile(row, index, True)
    neg_header_y = pos_origin + 4 * cell_h - 6
    draw.rectangle([0, neg_header_y - 4, width, neg_header_y + section - 8], fill=(252, 232, 232))
    draw.text(
        (14, neg_header_y + 2),
        f"HARD NEGATIVES - real V2 false positives + CUB non-head + COCO non-bird ({PREVIEW_NEG})",
        fill=(150, 20, 20),
        font=header_font,
    )
    for index, row in enumerate(neg_rows):
        draw_tile(row, index, False)

    draw.text(
        (14, height - 34),
        "All tiles are the actual 96x64 dataset pixels upscaled 2x for inspection. Stage 1A stops here; training starts only after human approval.",
        fill=(90, 90, 90),
        font=small_font,
    )
    PREVIEW.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(PREVIEW, format="PNG", optimize=True)
    log(f"wrote preview {relative_path(PREVIEW)} size={canvas.size}")
    return PREVIEW


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def validate_dataset() -> dict[str, Any]:
    positives = load_positive_rows()
    negatives = {split: read_jsonl(OUT / f"hard_neg_{split}.jsonl") for split in ("train", "val", "test")}
    checks: list[dict[str, Any]] = []

    def check(name: str, ok: bool, detail: Any) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    all_pos = [row for split in positives for row in positives[split]]
    all_neg = [row for split in negatives for row in negatives[split]]
    check("positive_files_exist", all(resolve_path(row["image_path"]).is_file() for row in all_pos), len(all_pos))
    check("positive_eval_crops_exist", all(resolve_path(row["eval_crop"]["path"]).is_file() for split in ("val", "test") for row in positives[split]), sum(len(positives[split]) for split in ("val", "test")))
    check("negative_files_exist", all(resolve_path(row["image_path"]).is_file() for row in all_neg), len(all_neg))
    sizes_ok = True
    for row in all_pos:
        if row.get("eval_crop"):
            with Image.open(resolve_path(row["eval_crop"]["path"])) as handle:
                sizes_ok &= handle.size == (OUT_W, OUT_H)
    for row in all_neg:
        with Image.open(resolve_path(row["image_path"])) as handle:
            sizes_ok &= handle.size == (OUT_W, OUT_H)
    check("all_crops_96x64", sizes_ok, True)
    eye_ok = True
    for split in ("val", "test"):
        for row in positives[split]:
            point = row["eval_crop"]["eye_primary_norm"]
            eye_ok &= 0.0 <= float(point[0]) <= 1.0 and 0.0 <= float(point[1]) <= 1.0
    check("eval_eye_targets_in_0_1", eye_ok, True)
    base_ok = all(
        0.0 <= float(row["eye_primary_norm_base"][0]) <= 1.0
        and 0.0 <= float(row["eye_primary_norm_base"][1]) <= 1.0
        for row in all_pos
    )
    check("base_eye_targets_in_0_1", base_ok, True)
    fill_ok = all(0.45 <= float(row["head_fill_kept"]) <= 0.701 for row in all_pos)
    check(
        "head_fill_kept_0.45_0.70",
        fill_ok,
        {
            "min": min(float(row["head_fill_kept"]) for row in all_pos),
            "max": max(float(row["head_fill_kept"]) for row in all_pos),
        },
    )
    eye_count_ok = all(
        (int(row["eye_count"]) >= 1) == (int(row.get("eye_visible", 1)) == 1)
        for row in all_pos
    )
    check(
        "positive_eye_count",
        eye_count_ok,
        {
            "eye_visible": sum(1 for row in all_pos if int(row.get("eye_visible", 1)) == 1),
            "no_eye": sum(1 for row in all_pos if int(row.get("eye_visible", 1)) == 0),
        },
    )
    cub = load_cub()
    official_ok = all(
        row["split"] == cub_split(int(row["image_id"]), cub["official"]) for row in all_pos
    )
    check("cub_official_split", official_ok, {"positives": len(all_pos)})
    official_counts = collections.Counter(cub_split(image_id, cub["official"]) for image_id in cub["images"])
    used_counts = collections.Counter(row["split"] for row in all_pos)
    split_audit_ok = (
        official_counts["test"] == 5794
        and used_counts["test"] == 5794
        and all(official_counts[split] == used_counts[split] for split in ("train", "val", "test"))
    )
    check(
        "cub_all_official_images_represented",
        split_audit_ok,
        {
            split: {
                "official": int(official_counts[split]),
                "positives": int(used_counts[split]),
            }
            for split in ("train", "val", "test")
        },
    )
    distance_ok = all(
        float(row["distance_over_span"]) >= 2.5 - 1e-6
        for row in all_neg
        if row["source"] == "cub_nonhead_body_branch"
    )
    check(
        "cub_nonhead_distance_ge_2.5x",
        distance_ok,
        {
            "rows": sum(1 for row in all_neg if row["source"] == "cub_nonhead_body_branch"),
            "min": min(
                (
                    float(row["distance_over_span"])
                    for row in all_neg
                    if row["source"] == "cub_nonhead_body_branch"
                ),
                default=None,
            ),
        },
    )
    jitter_ok = True
    jitter_detail = {"rows": 0, "min_scale": None, "max_scale": None}
    for split in ("val", "test"):
        for row in positives[split]:
            crop = row.get("eval_crop", {})
            scale = float(crop.get("scale", 0.0))
            dx = float(crop.get("dx_frac", 0.0))
            dy = float(crop.get("dy_frac", 0.0))
            point = crop.get("eye_primary_norm", [0.5, 0.5])
            jitter_ok &= 0.75 - 1e-6 <= scale <= 1.25 + 1e-6
            jitter_ok &= abs(dx) <= 0.20 + 1e-6 and abs(dy) <= 0.20 + 1e-6
            jitter_ok &= 0.0 <= float(point[0]) <= 1.0 and 0.0 <= float(point[1]) <= 1.0
            jitter_detail["rows"] += 1
            jitter_detail["min_scale"] = scale if jitter_detail["min_scale"] is None else min(jitter_detail["min_scale"], scale)
            jitter_detail["max_scale"] = scale if jitter_detail["max_scale"] is None else max(jitter_detail["max_scale"], scale)
    check("eval_jitter_within_spec", jitter_ok, jitter_detail)
    repro_jitter_ok = True
    repro_pixels_ok = True
    repro_samples = 0
    repro_bad: list[dict[str, Any]] = []
    for split in ("val", "test"):
        candidates = positives[split][:2] + positives[split][-2:]
        for row in candidates:
            crop_meta = row["eval_crop"]
            visible = int(row.get("eye_visible", 1))
            eval_rng = random.Random(
                (SEED ^ ((int(row["image_id"]) * 0x9E3779B1) & 0xFFFFFFFF) ^ (0 if split == "val" else 1) * 0x85EBCA6B)
                & 0xFFFFFFFF
            )
            box, _eye, _meta = jitter_crop_box(
                row["head_box"],
                row["eye_primary"],
                row["src_size"],
                eval_rng,
                translate=0.20,
                scale=0.25,
                eye_margin=0.03 if visible else 0.0,
                tries=24,
            )
            if list(box) != list(crop_meta["crop_box"]):
                repro_jitter_ok = False
                repro_bad.append({"sample": row["sample_id"], "kind": "jitter_box", "got": list(box), "want": crop_meta["crop_box"]})
            with Image.open(resolve_path(row["image_path"])) as handle:
                source = handle.convert("RGB")
            recomputed, _ = crop_resize(source, crop_meta["crop_box"])
            with Image.open(resolve_path(crop_meta["path"])) as handle:
                saved = handle.convert("RGB")
            if np.asarray(recomputed).tobytes() != np.asarray(saved).tobytes():
                repro_pixels_ok = False
                repro_bad.append({"sample": row["sample_id"], "kind": "pixels"})
            repro_samples += 1
    check(
        "eval_jitter_seed_reproducible",
        repro_jitter_ok,
        {"samples": repro_samples, "bad": repro_bad[:10]},
    )
    check(
        "eval_crop_pixels_reproducible",
        repro_pixels_ok,
        {"samples": repro_samples, "bad": repro_bad[:10]},
    )
    source_split_ok = True
    source_split_bad: list[dict[str, Any]] = []
    for row in all_neg:
        if row["source"] == "cub_nonhead_body_branch":
            continue
        expected = split_from_crc(Path(row["source_image"]))
        if row["split"] != expected:
            source_split_ok = False
            if len(source_split_bad) < 10:
                source_split_bad.append(
                    {"sample": row["sample_id"], "split": row["split"], "expected": expected}
                )
    check("negative_source_crc_split", source_split_ok, {"bad": source_split_bad})
    ids = [str(row["sample_id"]) for row in all_pos + all_neg]
    check("sample_ids_unique", len(ids) == len(set(ids)), {"rows": len(ids), "unique": len(set(ids))})
    leakage = leakage_audit(positives, negatives, read_json(WORK_DIR / "coco_pool_summary.json", {}))
    check("leakage_audit", leakage["passed"], leakage["checks"])
    check("preview_exists", PREVIEW.is_file(), relative_path(PREVIEW))
    check("counts", sum(len(v) for v in positives.values()) > 0 and len(all_neg) > 0, {"positives": len(all_pos), "negatives": len(all_neg)})
    passed = all(item["ok"] for item in checks)
    report = {
        "passed": passed,
        "checks": checks,
        "counts": {
            "positives": {split: len(positives[split]) for split in positives},
            "hard_negatives": {split: len(negatives[split]) for split in negatives},
            "hard_negatives_by_source": dict(collections.Counter(str(row["source"]) for row in all_neg)),
        },
    }
    write_json(WORK_DIR / "validation.json", report)
    if not passed:
        failed = [item for item in checks if not item["ok"]]
        raise RuntimeError(f"dataset validation failed: {failed}")
    log("validation PASS")
    return report


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=("all", "pos", "cubneg", "coconeg", "v2", "manifest", "preview", "validate"),
        default="all",
    )
    parser.add_argument("--force", action="store_true", help="rebuild even if caches exist")
    parser.add_argument("--limit-cub", type=int, default=None, help="smoke-test only")
    parser.add_argument("--limit-coco", type=int, default=None, help="smoke-test only")
    parser.add_argument("--skip-v2", action="store_true", help="do not run the GPU miner")
    args = parser.parse_args(argv)
    ensure_dirs()
    started = time.perf_counter()

    positives: dict[str, list[dict]] | None = None
    if args.stage in ("all", "pos"):
        cub = load_cub()
        if args.limit_cub:
            cub["images"] = dict(list(sorted(cub["images"].items()))[: args.limit_cub])
        positives, summary = build_positives(cub, force=args.force)
        log(f"positives summary: {json.dumps(summary['counts'])}")
    if args.stage in ("all", "cubneg"):
        positives = positives or load_positive_rows()
        _, summary = build_cub_nonhead(positives, force=args.force)
        log(f"CUB non-head summary: {json.dumps(summary['counts'])}")
    if args.stage in ("all", "coconeg"):
        pool, audit = load_coco_pool()
        _, summary = build_coco_generic(pool, force=args.force, limit=args.limit_coco)
        log(f"COCO non-bird summary: {json.dumps(summary['counts'])}")
    if args.stage in ("all", "v2"):
        if args.skip_v2:
            log("V2 mining skipped by --skip-v2")
        else:
            pool, _ = load_coco_pool()
            sources = _v2_sources(pool)
            if args.limit_coco:
                sources = [item for item in sources if item["source_kind"] == "fly" or str(item["source_id"]) in {str(x["coco_id"]) for x in pool[: args.limit_coco]}]
            mined, mining_summary = mine_v2_records(sources, force=args.force)
            _, crop_summary = build_v2_crops(mined, force=args.force)
            log(f"V2 mining summary: raw={mining_summary.get('raw_boxes_ge100')} crops={crop_summary.get('total')}")
    if args.stage in ("all", "manifest", "preview"):
        hard_neg_files = [OUT / f"hard_neg_{split}.jsonl" for split in ("train", "val", "test")]
        if args.stage == "manifest" or not all(path.exists() for path in hard_neg_files):
            build_hard_neg_manifests()
    if args.stage in ("all", "preview"):
        render_preview(force=args.force)
    if args.stage in ("all", "manifest"):
        # Rebuild after the preview so manifest.json carries its checksum.
        manifest = build_manifest()
        log(f"manifest counts: {json.dumps(manifest['counts']['hard_negatives_by_source'])}")
    if args.stage in ("all", "validate"):
        validate_dataset()
    log(f"stage {args.stage} complete in {time.perf_counter() - started:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
