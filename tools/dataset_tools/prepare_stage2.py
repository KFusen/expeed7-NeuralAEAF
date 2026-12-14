#!/usr/bin/env python3
"""Stage-2 dataset preparation for BIRD_REFINE, LAND5 and FACE_VIP_DUAL.

Everything is written under ``selftrain/datasets/``.  The local ``e7run``
COCO/fly corpus is only *read*; derived 96x64 crops are copied into this
tree so the dataset is self-contained.

Sources
-------
* CUB-200-2011 images: Hugging Face mirror of the official CUB archive
  (``alkzar90/CC6204-Hackaton-Cub-Dataset``) and the official annotation
  files mirrored by ``Jaszczurix7652/CUB-200-2011``.  The canonical record is
  https://data.caltech.edu/records/65de6-vp158.
* CelebA original images + 5-point landmarks + bboxes: Hugging Face
  ``hfaus/CelebA_bbox_and_facepoints``.
* CelebA aligned images + identity ids: Hugging Face ``flwrlabs/celeba``
  (``img_align+identity+attr``).
* LFW funneled images + official 10-fold ``pairs.txt``: Hugging Face
  ``DerrickUnleashed/LFW`` (upstream http://vis-www.cs.umass.edu/lfw/).
* COCO val2017 non-bird images and ``e7run/fly`` non-bird images: local
  read-only corpus under ``C:\\Users\\chyfa\\AppData\\Local\\Temp\\e7run``.

The script is idempotent: extracted files are reused, manifests are
rewritten, and previews are regenerated.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import pathlib
import random
import shutil
import tarfile
import time
import zipfile
import zlib
from typing import Iterable, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:  # Pillow >= 9
    RESAMPLE = Image.Resampling.BILINEAR
except AttributeError:  # pragma: no cover
    RESAMPLE = Image.BILINEAR

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

ROOT = pathlib.Path(__file__).resolve().parents[2]
SELFTRAIN = ROOT / "selftrain"
DATASETS = SELFTRAIN / "datasets"
RAW = DATASETS / "raw"
MANIFESTS = DATASETS / "manifests"
PREVIEWS = DATASETS / "previews"

CUB_ROOT = DATASETS / "cub"
CUB_IMAGES = CUB_ROOT / "images"
CUB_ANN = RAW / "cub_annotations"

LFW_ROOT = DATASETS / "lfw"
LFW_FUNNELED = LFW_ROOT / "lfw_funneled"

CELEBA_ROOT = DATASETS / "celeba"
CELEBA_ORIG = CELEBA_ROOT / "original"
CELEBA_ALIGNED = CELEBA_ROOT / "aligned"
CELEBA_ANN = CELEBA_ROOT / "annotations"
CELEBA_ID_META = CELEBA_ROOT / "identity_metadata.jsonl"

BIRD_ROI = DATASETS / "bird_roi"
BIRD_NEG = DATASETS / "bird_negatives"

COCO_ROOT = pathlib.Path(r"C:\Users\chyfa\AppData\Local\Temp\e7run\coco")
COCO_LIST = pathlib.Path(r"C:\Users\chyfa\AppData\Local\Temp\e7run\coco-list.json")
FLY_ROOT = pathlib.Path(r"C:\Users\chyfa\AppData\Local\Temp\e7run\fly")

CUB_BOX_MARGIN = 0.18
FACE_BOX_MARGIN = 0.12


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _ensure_dirs() -> None:
    for path in (
        RAW,
        MANIFESTS,
        PREVIEWS,
        CUB_ROOT,
        CUB_IMAGES,
        LFW_ROOT,
        CELEBA_ROOT,
        CELEBA_ORIG,
        CELEBA_ALIGNED,
        CELEBA_ANN,
        BIRD_ROI,
        BIRD_NEG,
    ):
        path.mkdir(parents=True, exist_ok=True)


def sha256_file(path: pathlib.Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path: pathlib.Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: pathlib.Path, rows: Iterable[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            count += 1
    return count


def rel(path: pathlib.Path) -> str:
    return path.resolve().relative_to(DATASETS.resolve()).as_posix()


def _count_images(path: pathlib.Path) -> int:
    if not path.is_dir():
        return 0
    return sum(
        1
        for child in path.rglob("*")
        if child.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    )


def _font(size: int = 12) -> ImageFont.ImageFont:
    for candidate in (
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
        "arial.ttf",
        "DejaVuSans.ttf",
    ):
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _draw_cross(
    draw: ImageDraw.ImageDraw, x: float, y: float, colour: str, radius: int = 5
) -> None:
    x, y = float(x), float(y)
    draw.line((x - radius, y, x + radius, y), fill=colour, width=2)
    draw.line((x, y - radius, x, y + radius), fill=colour, width=2)


def _crop_box(
    width: int, height: int, box: Sequence[float], margin: float
) -> tuple[int, int, int, int]:
    x, y, w, h = (float(value) for value in box)
    x0 = x - margin * w
    y0 = y - margin * h
    x1 = x + (1.0 + margin) * w
    y1 = y + (1.0 + margin) * h
    x0 = max(0.0, min(x0, width - 2.0))
    y0 = max(0.0, min(y0, height - 2.0))
    x1 = max(x0 + 2.0, min(x1, width))
    y1 = max(y0 + 2.0, min(y1, height))
    return (int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1)))


def _normalise_points(
    points: np.ndarray, box: tuple[int, int, int, int]
) -> np.ndarray:
    x0, y0, x1, y1 = box
    denom = np.asarray([max(1.0, x1 - x0), max(1.0, y1 - y0)], dtype=np.float64)
    return (np.asarray(points, dtype=np.float64) - np.asarray([x0, y0])) / denom


def _find_background_box(
    width: int,
    height: int,
    bbox: Sequence[float],
    eye_xy: tuple[float, float] | None,
    *,
    rng: random.Random,
) -> tuple[int, int, int, int] | None:
    """Find a 3:2 crop that does not overlap the expanded bird bbox."""
    x, y, w, h = (float(value) for value in bbox)
    fx0 = max(0.0, x - 0.05 * w)
    fy0 = max(0.0, y - 0.05 * h)
    fx1 = min(float(width), x + 1.05 * w)
    fy1 = min(float(height), y + 1.05 * h)
    if eye_xy is None:
        eye_xy = (x + 0.5 * w, y + 0.5 * h)
    for scale in (0.55, 0.40, 0.30):
        crop_w = int(round(width * scale))
        crop_h = int(round(crop_w * 2.0 / 3.0))
        if crop_w < 96 or crop_h < 64:
            crop_w, crop_h = 96, 64
        if crop_w > width or crop_h > height:
            crop_w, crop_h = width, height
        if crop_w < 96 or crop_h < 64:
            continue
        best: tuple[float, int, int] | None = None
        for gy in np.linspace(0, max(0, height - crop_h), 7):
            for gx in np.linspace(0, max(0, width - crop_w), 7):
                ox = max(0.0, min(gx + crop_w, fx1) - max(gx, fx0))
                oy = max(0.0, min(gy + crop_h, fy1) - max(gy, fy0))
                if ox * oy > 0.01 * crop_w * crop_h:
                    continue
                cx = gx + crop_w / 2.0
                cy = gy + crop_h / 2.0
                distance = math.hypot(cx - eye_xy[0], cy - eye_xy[1])
                if best is None or distance > best[0]:
                    best = (distance, int(round(gx)), int(round(gy)))
        if best is not None and best[0] >= 0.30 * max(width, height):
            return (best[1], best[2], best[1] + crop_w, best[2] + crop_h)
    return None


def _save_resized(image: Image.Image, box: Sequence[int], size: tuple[int, int], path: pathlib.Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image.crop(tuple(int(value) for value in box)).resize(size, RESAMPLE).save(
        path, format="PNG", optimize=False
    )


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------


def extract_cub() -> None:
    if CUB_IMAGES.is_dir() and _count_images(CUB_IMAGES) >= 11788:
        print(f"[cub] images already extracted: {CUB_IMAGES}")
    else:
        archive = RAW / "cub_images.zip"
        if not archive.exists():
            raise FileNotFoundError(
                f"{archive} missing; download the CUB images zip first"
            )
        print(f"[cub] extracting {archive} -> {CUB_ROOT}")
        CUB_ROOT.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as handle:
            members = [
                info
                for info in handle.infolist()
                if info.filename.startswith("images/") and not info.filename.startswith("__MACOSX")
            ]
            for index, info in enumerate(members, 1):
                handle.extract(info, CUB_ROOT)
                if index % 2000 == 0:
                    print(f"    {index}/{len(members)}")
    if not CUB_IMAGES.is_dir():
        raise RuntimeError(f"CUB images directory not found: {CUB_IMAGES}")
    for name in (
        "images.txt",
        "bounding_boxes.txt",
        "part_locs.txt",
        "train_test_split.txt",
        "image_class_labels.txt",
        "classes.txt",
    ):
        source = CUB_ANN / name
        if not source.exists():
            raise FileNotFoundError(f"missing CUB annotation {source}")
        shutil.copy2(source, CUB_ROOT / name)
    (CUB_ROOT / "parts").mkdir(parents=True, exist_ok=True)
    shutil.copy2(CUB_ANN / "part_locs.txt", CUB_ROOT / "parts" / "part_locs.txt")
    print(f"[cub] {_count_images(CUB_IMAGES)} images, annotations ready")


def extract_lfw() -> None:
    if LFW_FUNNELED.is_dir() and _count_images(LFW_FUNNELED) >= 13000:
        print(f"[lfw] images already extracted: {LFW_FUNNELED}")
    else:
        archive = RAW / "lfwfunneled.tgz"
        if not archive.exists():
            raise FileNotFoundError(f"{archive} missing")
        print(f"[lfw] extracting {archive} -> {LFW_ROOT}")
        LFW_ROOT.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive, "r:gz") as handle:
            handle.extractall(LFW_ROOT, filter="data")
    pairs = RAW / "lfw_pairs.txt"
    if not pairs.exists():
        raise FileNotFoundError(f"{pairs} missing")
    shutil.copy2(pairs, LFW_ROOT / "pairs.txt")
    print(f"[lfw] {_count_images(LFW_FUNNELED)} funneled images")


def _extract_zip_images(archive: pathlib.Path, destination: pathlib.Path) -> int:
    destination.mkdir(parents=True, exist_ok=True)
    written = 0
    with zipfile.ZipFile(archive) as handle:
        members = [
            info
            for info in handle.infolist()
            if not info.is_dir()
            and not info.filename.startswith("__MACOSX")
            and pathlib.PurePosixPath(info.filename).suffix.lower()
            in {".jpg", ".jpeg", ".png"}
        ]
        print(f"[extract] {archive.name}: {len(members)} images")
        for index, info in enumerate(members, 1):
            name = pathlib.PurePosixPath(info.filename).name
            target = destination / name
            if not target.exists():
                with handle.open(info) as source, target.open("wb") as sink:
                    shutil.copyfileobj(source, sink, length=1 << 20)
                written += 1
            if index % 20000 == 0:
                print(f"    {index}/{len(members)}")
    return written


def extract_celeba_original() -> None:
    mapping = (
        ("train", "celebA_train.zip"),
        ("val", "celebA_val.zip"),
        ("test", "celebA_test.zip"),
    )
    for split, filename in mapping:
        archive = RAW / filename
        if not archive.exists():
            raise FileNotFoundError(
                f"{archive} missing; CelebA original images are required for "
                "the 5-point landmark annotations"
            )
        out = CELEBA_ORIG / split
        count = _count_images(out)
        if count >= 1000:
            print(f"[celeba] original {split}: {count} images already extracted")
            continue
        _extract_zip_images(archive, out)
        print(f"[celeba] original {split}: {_count_images(out)} images")
    for name in (
        "list_bbox_celeba.txt",
        "list_landmarks_celeba.txt",
        "list_eval_partition.txt",
    ):
        source = pathlib.Path(os.environ["TEMP"]) / "z8_stage2_small" / f"{name}"
        if not source.exists():
            raise FileNotFoundError(
                f"{source} missing; re-download the CelebA annotation files"
            )
        shutil.copy2(source, CELEBA_ANN / name)


def extract_celeba_aligned() -> None:
    import pyarrow.parquet as pq

    parquets = sorted(RAW.glob("celeba_train_*.parquet")) + sorted(
        RAW.glob("celeba_valid_*.parquet")
    ) + sorted(RAW.glob("celeba_test_*.parquet"))
    if not parquets:
        raise FileNotFoundError("no CelebA identity parquet shards found")
    rows: list[dict] = []
    written = 0
    for path in parquets:
        name = path.name
        if "train" in name:
            split = "train"
        elif "valid" in name:
            split = "val"
        elif "test" in name:
            split = "test"
        else:
            raise RuntimeError(f"cannot infer split from {name}")
        parquet = pq.ParquetFile(path)
        total = parquet.metadata.num_rows
        print(f"[celeba] aligned {name}: {total} rows")
        done = 0
        for batch in parquet.iter_batches(batch_size=256, columns=["image", "celeb_id"]):
            for row in batch.to_pylist():
                image = row["image"]
                image_name = str(image["path"])
                target = CELEBA_ALIGNED / image_name[:3] / image_name
                if not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(image["bytes"])
                    written += 1
                rows.append(
                    {
                        "image": rel(target),
                        "name": image_name,
                        "identity": int(row["celeb_id"]),
                        "split": split,
                        "shard": name,
                    }
                )
                done += 1
                if done % 20000 == 0:
                    print(f"    {done}/{total}")
    write_jsonl(CELEBA_ID_META, rows)
    print(
        f"[celeba] aligned images: {len(rows)} rows, {written} newly written, "
        f"{len({row['identity'] for row in rows})} identities"
    )


# ---------------------------------------------------------------------------
# CUB bird positives / background negatives
# ---------------------------------------------------------------------------


def _read_cub_annotations() -> tuple[
    dict[int, str],
    dict[int, tuple[float, float, float, float]],
    dict[int, dict[int, tuple[float, float, int]]],
    dict[int, int],
    dict[int, int],
    dict[int, str],
]:
    images: dict[int, str] = {}
    for line in (CUB_ROOT / "images.txt").read_text(encoding="utf-8").splitlines():
        fields = line.strip().split(maxsplit=1)
        if len(fields) == 2:
            images[int(fields[0])] = fields[1]
    boxes: dict[int, tuple[float, float, float, float]] = {}
    for line in (CUB_ROOT / "bounding_boxes.txt").read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if len(fields) >= 5:
            boxes[int(fields[0])] = tuple(float(value) for value in fields[1:5])  # type: ignore[assignment]
    parts: dict[int, dict[int, tuple[float, float, int]]] = collections.defaultdict(dict)
    for line in (CUB_ROOT / "part_locs.txt").read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if len(fields) >= 5:
            parts[int(fields[0])][int(fields[1])] = (
                float(fields[2]),
                float(fields[3]),
                int(float(fields[4])),
            )
    split: dict[int, int] = {}
    for line in (CUB_ROOT / "train_test_split.txt").read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if len(fields) >= 2:
            split[int(fields[0])] = int(fields[1])
    labels: dict[int, int] = {}
    for line in (CUB_ROOT / "image_class_labels.txt").read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if len(fields) >= 2:
            labels[int(fields[0])] = int(fields[1])
    classes: dict[int, str] = {}
    for line in (CUB_ROOT / "classes.txt").read_text(encoding="utf-8").splitlines():
        fields = line.strip().split(maxsplit=1)
        if len(fields) == 2:
            classes[int(fields[0])] = fields[1]
    return images, boxes, parts, split, labels, classes


def prepare_cub_bird() -> None:
    images, boxes, parts, split, labels, classes = _read_cub_annotations()
    if len(images) != 11788:
        raise RuntimeError(f"CUB images.txt has {len(images)} rows, expected 11788")
    positive: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    background: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    eye_missing = 0
    background_missing = 0
    for index, image_id in enumerate(sorted(images)):
        image_path = CUB_IMAGES / images[image_id]
        if not image_path.exists():
            raise FileNotFoundError(f"CUB image missing: {image_path}")
        official_train = split.get(image_id, 0) == 1
        if not official_train:
            image_split = "test"
        elif image_id % 10 == 0:
            image_split = "val"
        else:
            image_split = "train"
        with Image.open(image_path) as handle:
            image = handle.convert("RGB")
            width, height = image.size
            box = _crop_box(width, height, boxes[image_id], CUB_BOX_MARGIN)
            roi_path = BIRD_ROI / f"{image_id:05d}.png"
            if not roi_path.exists():
                _save_resized(image, box, (96, 64), roi_path)
            left = parts[image_id].get(7)
            right = parts[image_id].get(11)
            left_visible = left is not None and left[2] == 1
            right_visible = right is not None and right[2] == 1
            visible_points = []
            if left_visible:
                visible_points.append((left[0], left[1]))
            if right_visible:
                visible_points.append((right[0], right[1]))
            eye_count = len(visible_points)
            # CUB marks both eyes visible on only ~483 images.  The 4-D model
            # head therefore targets the visible eye (one point) or the
            # midpoint when both are visible.  Per-eye flags remain available.
            eye_visible = int(eye_count > 0)
            if eye_count:
                eye_mid_src = (
                    float(np.mean([point[0] for point in visible_points])),
                    float(np.mean([point[1] for point in visible_points])),
                )
                norm = _normalise_points(
                    np.asarray([eye_mid_src, (left[0], left[1]) if left_visible else eye_mid_src,
                                (right[0], right[1]) if right_visible else eye_mid_src]),
                    box,
                )
                eye_mid = [round(float(norm[0, 0]), 6), round(float(norm[0, 1]), 6)]
                eye_left = (
                    [round(float(norm[1, 0]), 6), round(float(norm[1, 1]), 6)]
                    if left_visible
                    else None
                )
                eye_right = (
                    [round(float(norm[2, 0]), 6), round(float(norm[2, 1]), 6)]
                    if right_visible
                    else None
                )
            else:
                eye_missing += 1
                eye_mid = [0.5, 0.5]
                eye_left = None
                eye_right = None
            positive[image_split].append(
                {
                    "image": rel(roi_path),
                    "source": "cub",
                    "image_id": int(image_id),
                    "class_id": int(labels[image_id]),
                    "class_name": classes[labels[image_id]],
                    "split": image_split,
                    "label": 1,
                    "eye_visible": eye_visible,
                    "eye_count": int(eye_count),
                    "both_eyes_visible": int(eye_count == 2),
                    "eye_mid": eye_mid,
                    "eye_left": eye_left,
                    "eye_right": eye_right,
                    "roi_box": [int(value) for value in box],
                    "src_size": [int(width), int(height)],
                }
            )
            eye_for_bg = (
                (
                    float(np.mean([point[0] for point in visible_points])),
                    float(np.mean([point[1] for point in visible_points])),
                )
                if eye_count
                else None
            )
            neg_box = _find_background_box(
                width,
                height,
                boxes[image_id],
                eye_for_bg,
                rng=random.Random(0xC0B ^ image_id),
            )
            if neg_box is None:
                background_missing += 1
            else:
                neg_path = BIRD_NEG / "cub_bg" / f"{image_id:05d}.png"
                _save_resized(image, neg_box, (96, 64), neg_path)
                background[image_split].append(
                    {
                        "image": rel(neg_path),
                        "source": "cub_background",
                        "source_image_id": int(image_id),
                        "split": image_split,
                        "label": 0,
                        "eye_visible": 0,
                        "eye_mid": [0.5, 0.5],
                        "neg_box": [int(value) for value in neg_box],
                    }
                )
        if (index + 1) % 2000 == 0:
            print(f"[cub] processed {index + 1}/{len(images)}")
    for image_split in ("train", "val", "test"):
        write_jsonl(MANIFESTS / f"bird_{image_split}.jsonl", positive[image_split])
        write_jsonl(
            MANIFESTS / f"bird_negatives_{image_split}.jsonl", background[image_split]
        )
    print(
        "[cub] positives "
        + " ".join(f"{key}={len(value)}" for key, value in positive.items())
        + f", eye_missing={eye_missing}"
    )
    print(
        "[cub] background negatives "
        + " ".join(f"{key}={len(value)}" for key, value in background.items())
        + f", no_crop={background_missing}"
    )


# ---------------------------------------------------------------------------
# COCO / fly hard negatives
# ---------------------------------------------------------------------------


def prepare_external_negatives() -> None:
    if not COCO_LIST.exists():
        raise FileNotFoundError(f"missing local COCO list {COCO_LIST}")
    annotation_path = (
        COCO_ROOT / "annotations" / "annotations" / "instances_val2017.json"
    )
    if not annotation_path.exists():
        raise FileNotFoundError(f"missing COCO annotations {annotation_path}")
    annotations = json.loads(annotation_path.read_text(encoding="utf-8"))
    categories = {item["id"]: item["name"] for item in annotations["categories"]}
    bird_id = next(key for key, value in categories.items() if value == "bird")
    strict_bird_images = {
        int(item["image_id"])
        for item in annotations["annotations"]
        if int(item["category_id"]) == bird_id
    }
    entries = json.loads(COCO_LIST.read_text(encoding="utf-8"))
    negatives = [
        item
        for item in entries
        if item.get("label") == "neg" and int(item["coco_id"]) not in strict_bird_images
    ]
    print(
        f"[neg] strict COCO non-bird candidates: {len(negatives)} "
        f"(excluded {len(entries) - len(negatives)} bird/unlabelled candidates)"
    )
    rows: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    rng = random.Random(0xC0C0)
    for item in negatives:
        source_path = pathlib.Path(item["path"])
        if not source_path.exists():
            continue
        with Image.open(source_path) as handle:
            image = handle.convert("RGB")
            width, height = image.size
            for crop_index in range(2):
                crop_w = int(round(width * rng.uniform(0.55, 0.95)))
                crop_h = int(round(crop_w * 2.0 / 3.0))
                if crop_h > height:
                    crop_h = height
                    crop_w = int(round(crop_h * 3.0 / 2.0))
                crop_w = max(96, min(crop_w, width))
                crop_h = max(64, min(crop_h, height))
                if crop_w > width or crop_h > height:
                    continue
                x0 = rng.randint(0, max(0, width - crop_w))
                y0 = rng.randint(0, max(0, height - crop_h))
                box = (x0, y0, x0 + crop_w, y0 + crop_h)
                target = (
                    BIRD_NEG
                    / "coco"
                    / f"{int(item['coco_id']):012d}_{crop_index}.png"
                )
                _save_resized(image, box, (96, 64), target)
                split = ("train", "train", "train", "train", "train", "train", "train", "train", "val", "test")[
                    zlib.crc32(str(source_path).encode("utf-8")) % 10
                ]
                rows[split].append(
                    {
                        "image": rel(target),
                        "source": "coco_nonbird",
                        "source_image_id": int(item["coco_id"]),
                        "split": split,
                        "label": 0,
                        "eye_visible": 0,
                        "eye_mid": [0.5, 0.5],
                        "neg_box": [int(value) for value in box],
                    }
                )
    for source_path in sorted(FLY_ROOT.glob("*")):
        if source_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        # The local corpus contains an explicit fly-bird.jpg.  It is a bird
        # image and must never be used as a non-bird hard negative.
        if "bird" in source_path.stem.lower():
            print(f"[neg] skipping bird-like fly source: {source_path.name}")
            continue
        with Image.open(source_path) as handle:
            image = handle.convert("RGB")
            width, height = image.size
            for crop_index in range(2):
                crop_w = int(round(width * rng.uniform(0.55, 0.95)))
                crop_h = int(round(crop_w * 2.0 / 3.0))
                if crop_h > height:
                    crop_h = height
                    crop_w = int(round(crop_h * 3.0 / 2.0))
                crop_w = max(96, min(crop_w, width))
                crop_h = max(64, min(crop_h, height))
                if crop_w > width or crop_h > height:
                    continue
                x0 = rng.randint(0, max(0, width - crop_w))
                y0 = rng.randint(0, max(0, height - crop_h))
                box = (x0, y0, x0 + crop_w, y0 + crop_h)
                target = (
                    BIRD_NEG / "fly" / f"{source_path.stem}_{crop_index}.png"
                )
                _save_resized(image, box, (96, 64), target)
                split = ("train", "train", "train", "train", "train", "train", "train", "train", "val", "test")[
                    zlib.crc32(str(source_path).encode("utf-8")) % 10
                ]
                rows[split].append(
                    {
                        "image": rel(target),
                        "source": "fly",
                        "source_image_id": source_path.stem,
                        "split": split,
                        "label": 0,
                        "eye_visible": 0,
                        "eye_mid": [0.5, 0.5],
                        "neg_box": [int(value) for value in box],
                    }
                )
    for split in ("train", "val", "test"):
        existing_path = MANIFESTS / f"bird_negatives_{split}.jsonl"
        existing = read_jsonl(existing_path) if existing_path.exists() else []
        # Rebuild the external part from scratch so this step is idempotent.
        cub_background = [
            row for row in existing if row.get("source") == "cub_background"
        ]
        combined = cub_background + rows[split]
        write_jsonl(existing_path, combined)
    print(
        "[neg] external crops "
        + " ".join(f"{key}={len(value)}" for key, value in rows.items())
    )


# ---------------------------------------------------------------------------
# CelebA 5-point landmarks
# ---------------------------------------------------------------------------


def _load_celeba_annotations() -> tuple[
    dict[str, np.ndarray], dict[str, tuple[int, int, int, int]], dict[str, int]
]:
    landmarks: dict[str, np.ndarray] = {}
    lines = (CELEBA_ANN / "list_landmarks_celeba.txt").read_text(
        encoding="utf-8"
    ).splitlines()
    for line in lines[2:]:
        fields = line.split()
        if len(fields) < 11:
            continue
        values = np.asarray([float(value) for value in fields[1:11]], dtype=np.float64)
        landmarks[fields[0]] = values.reshape(5, 2)
    boxes: dict[str, tuple[int, int, int, int]] = {}
    lines = (CELEBA_ANN / "list_bbox_celeba.txt").read_text(
        encoding="utf-8"
    ).splitlines()
    for line in lines[2:]:
        fields = line.split()
        if len(fields) < 5:
            continue
        boxes[fields[0]] = tuple(int(float(value)) for value in fields[1:5])  # type: ignore[assignment]
    partition: dict[str, int] = {}
    for line in (CELEBA_ANN / "list_eval_partition.txt").read_text(
        encoding="utf-8"
    ).splitlines():
        fields = line.split()
        if len(fields) >= 2:
            partition[fields[0]] = int(fields[1])
    return landmarks, boxes, partition


def prepare_land5() -> None:
    landmarks, boxes, partition = _load_celeba_annotations()
    split_names = {0: "train", 1: "val", 2: "test"}
    rows: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    missing = 0
    for name, points in sorted(landmarks.items()):
        split = split_names[partition[name]]
        source = CELEBA_ORIG / split / name
        if not source.exists():
            missing += 1
            continue
        box = boxes.get(name)
        if box is None:
            missing += 1
            continue
        rows[split].append(
            {
                "image": rel(source),
                "image_name": name,
                "split": split,
                "bbox": [int(value) for value in box],
                "landmarks5": [
                    [round(float(x), 6), round(float(y), 6)] for x, y in points
                ],
                "landmark_order": [
                    "lefteye",
                    "righteye",
                    "nose",
                    "leftmouth",
                    "rightmouth",
                ],
            }
        )
    for split in ("train", "val", "test"):
        write_jsonl(MANIFESTS / f"land5_{split}.jsonl", rows[split])
    print(
        "[land5] "
        + " ".join(f"{key}={len(value)}" for key, value in rows.items())
        + f", missing_images={missing}"
    )


# ---------------------------------------------------------------------------
# CelebA identity Re-ID split
# ---------------------------------------------------------------------------


def prepare_face_reid() -> None:
    if not CELEBA_ID_META.exists():
        raise FileNotFoundError(
            f"{CELEBA_ID_META} missing; run the aligned CelebA extraction first"
        )
    rows = [row for row in read_jsonl(CELEBA_ID_META) if row["split"] == "train"]
    by_identity: dict[int, list[dict]] = collections.defaultdict(list)
    for row in rows:
        by_identity[int(row["identity"])].append(row)
    eligible = sorted(
        (identity for identity, items in by_identity.items() if len(items) >= 20)
    )
    if len(eligible) < 1000:
        raise RuntimeError(
            f"only {len(eligible)} identities with >=20 images; download more "
            "CelebA train parquet shards (target >=1000 identities)"
        )
    rng = random.Random(0xFACE)
    shuffled = list(eligible)
    rng.shuffle(shuffled)
    n_val = max(100, int(round(0.10 * len(shuffled))))
    val_ids = set(shuffled[:n_val])
    train_ids = set(shuffled[n_val:])
    if len(train_ids) < 1000:
        raise RuntimeError(f"only {len(train_ids)} training identities")
    selected_rng = random.Random(0x1D5)
    train_rows: list[dict] = []
    val_rows: list[dict] = []
    for identity in sorted(train_ids | val_ids):
        items = sorted(by_identity[identity], key=lambda row: row["name"])
        if len(items) > 100:
            items = selected_rng.sample(items, 100)
            items.sort(key=lambda row: row["name"])
        target_rows = val_rows if identity in val_ids else train_rows
        split = "val" if identity in val_ids else "train"
        for row in items:
            target_rows.append(
                {
                    "image": row["image"],
                    "identity": int(identity),
                    "split": split,
                }
            )
    write_jsonl(MANIFESTS / "face_reid_train.jsonl", train_rows)
    write_jsonl(MANIFESTS / "face_reid_val.jsonl", val_rows)
    print(
        f"[reid] train identities={len(train_ids)} images={len(train_rows)}; "
        f"val identities={len(val_ids)} images={len(val_rows)}"
    )


# ---------------------------------------------------------------------------
# LFW official 10-fold pairs
# ---------------------------------------------------------------------------


def prepare_lfw() -> None:
    pairs_path = LFW_ROOT / "pairs.txt"
    if not pairs_path.exists():
        raise FileNotFoundError(f"missing {pairs_path}")
    lines = pairs_path.read_text(encoding="utf-8").splitlines()
    header = lines[0].split()
    if len(header) < 2:
        raise RuntimeError(f"unexpected LFW pairs header: {lines[0]!r}")
    folds = int(header[0])
    pairs_per_fold = int(header[1])
    expected = 1 + folds * pairs_per_fold * 2
    if len(lines) < expected:
        raise RuntimeError(
            f"LFW pairs.txt has {len(lines)} lines, expected at least {expected}"
        )
    rows: list[dict] = []
    cursor = 1
    for fold in range(1, folds + 1):
        for _ in range(pairs_per_fold):
            fields = lines[cursor].split()
            cursor += 1
            if len(fields) != 3:
                raise RuntimeError(f"bad same-pair line: {lines[cursor - 1]!r}")
            name, index1, index2 = fields
            rows.append(
                {
                    "fold": fold,
                    "same": True,
                    "name1": name,
                    "name2": name,
                    "image1": f"lfw/lfw_funneled/{name}/{name}_{int(index1):04d}.jpg",
                    "image2": f"lfw/lfw_funneled/{name}/{name}_{int(index2):04d}.jpg",
                }
            )
        for _ in range(pairs_per_fold):
            fields = lines[cursor].split()
            cursor += 1
            if len(fields) != 4:
                raise RuntimeError(f"bad diff-pair line: {lines[cursor - 1]!r}")
            name1, index1, name2, index2 = fields
            rows.append(
                {
                    "fold": fold,
                    "same": False,
                    "name1": name1,
                    "name2": name2,
                    "image1": f"lfw/lfw_funneled/{name1}/{name1}_{int(index1):04d}.jpg",
                    "image2": f"lfw/lfw_funneled/{name2}/{name2}_{int(index2):04d}.jpg",
                }
            )
    missing = [
        row["image1"]
        for row in rows
        if not (DATASETS / row["image1"]).exists()
    ] + [
        row["image2"]
        for row in rows
        if not (DATASETS / row["image2"]).exists()
    ]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} LFW images missing, first={missing[:3]}"
        )
    write_jsonl(MANIFESTS / "lfw_pairs.jsonl", rows)
    same = sum(1 for row in rows if row["same"])
    print(
        f"[lfw] folds={folds} pairs={len(rows)} same={same} diff={len(rows) - same}"
    )


# ---------------------------------------------------------------------------
# Previews
# ---------------------------------------------------------------------------


def preview_bird() -> None:
    rows = []
    for split in ("train", "val", "test"):
        rows.extend(read_jsonl(MANIFESTS / f"bird_{split}.jsonl"))
    negatives = []
    for split in ("train", "val", "test"):
        negatives.extend(read_jsonl(MANIFESTS / f"bird_negatives_{split}.jsonl"))
    rng = random.Random(0xB12D)
    positives = [row for row in rows if row.get("both_eyes_visible") == 1]
    chosen_pos = rng.sample(positives, min(10, len(positives)))
    chosen_cub = [row for row in negatives if row["source"] == "cub_background"][:4]
    chosen_coco = [row for row in negatives if row["source"] == "coco_nonbird"][:3]
    chosen_fly = [row for row in negatives if row["source"] == "fly"][:3]
    tiles = [(row, True) for row in chosen_pos] + [(row, False) for row in chosen_cub + chosen_coco + chosen_fly]
    tile_w, tile_h = 192, 128
    label_h = 28
    cols = 4
    rows_n = int(math.ceil(len(tiles) / cols))
    header = 46
    canvas = Image.new("RGB", (cols * (tile_w + 8), header + rows_n * (tile_h + label_h + 8)), "white")
    draw = ImageDraw.Draw(canvas)
    font = _font(12)
    small = _font(10)
    draw.text(
        (8, 8),
        "CUB-200-2011 eye ROI 96x64 (red + = left/right eye, yellow o = midpoint)",
        fill="black",
        font=font,
    )
    draw.text(
        (8, 26),
        "green border = bird positive, red border = hard negative (CUB background / COCO non-bird / fly)",
        fill="black",
        font=small,
    )
    for index, (row, positive) in enumerate(tiles):
        col = index % cols
        row_index = index // cols
        x = col * (tile_w + 8) + 4
        y = header + row_index * (tile_h + label_h + 8) + 4
        image = Image.open(DATASETS / row["image"]).convert("RGB").resize((tile_w, tile_h), RESAMPLE)
        canvas.paste(image, (x, y))
        draw.rectangle((x, y, x + tile_w - 1, y + tile_h - 1), outline="green" if positive else "red", width=3)
        if positive:
            for key, colour in (("eye_left", "red"), ("eye_right", "red")):
                point = row.get(key)
                if point is not None:
                    _draw_cross(draw, x + point[0] * tile_w, y + point[1] * tile_h, colour, radius=6)
            mid = row["eye_mid"]
            cx, cy = x + mid[0] * tile_w, y + mid[1] * tile_h
            draw.ellipse((cx - 4, cy - 4, cx + 4, cy + 4), outline="yellow", width=2)
            label = f"pos {row['split']} id={row['image_id']}"
        else:
            label = f"neg {row['source']} {row['split']}"
        draw.text((x + 2, y + tile_h + 3), label, fill="black", font=small)
    PREVIEWS.mkdir(parents=True, exist_ok=True)
    out = PREVIEWS / "preview_bird_gt.png"
    canvas.save(out, format="PNG")
    print(f"[preview] {out} ({len(tiles)} tiles)")


def preview_land5() -> None:
    rows = []
    for split in ("train", "val", "test"):
        rows.extend(read_jsonl(MANIFESTS / f"land5_{split}.jsonl"))
    rng = random.Random(0x1A5D)
    chosen = []
    for split in ("train", "val", "test"):
        pool = [row for row in rows if row["split"] == split]
        chosen.extend(rng.sample(pool, min(8, len(pool))))
    tile = 192
    label_h = 26
    cols = 4
    rows_n = int(math.ceil(len(chosen) / cols))
    header = 52
    canvas = Image.new("RGB", (cols * (tile + 8), header + rows_n * (tile + label_h + 8)), "white")
    draw = ImageDraw.Draw(canvas)
    font = _font(13)
    small = _font(10)
    draw.text(
        (8, 8),
        "CelebA 5-point landmarks, 48x48 crop (4x upscale)",
        fill="black",
        font=font,
    )
    legend = [
        ("1 L-eye", "red"),
        ("2 R-eye", "lime"),
        ("3 nose", "blue"),
        ("4 L-mouth", "orange"),
        ("5 R-mouth", "magenta"),
    ]
    x_legend = 8
    for text, colour in legend:
        draw.text((x_legend, 30), text, fill=colour, font=small)
        x_legend += 90
    colours = ["red", "lime", "blue", "orange", "magenta"]
    for index, row in enumerate(chosen):
        col = index % cols
        row_index = index // cols
        x = col * (tile + 8) + 4
        y = header + row_index * (tile + label_h + 8) + 4
        with Image.open(DATASETS / row["image"]) as handle:
            image = handle.convert("RGB")
            box = _crop_box(image.width, image.height, row["bbox"], FACE_BOX_MARGIN)
            crop = image.crop(box).resize((tile, tile), RESAMPLE)
        canvas.paste(crop, (x, y))
        draw.rectangle((x, y, x + tile - 1, y + tile - 1), outline="black", width=1)
        points = _normalise_points(np.asarray(row["landmarks5"]), box)
        for point_index, (point, colour) in enumerate(zip(points, colours)):
            px, py = x + float(point[0]) * tile, y + float(point[1]) * tile
            draw.ellipse((px - 8, py - 8, px + 8, py + 8), outline="white", width=4)
            draw.ellipse((px - 6, py - 6, px + 6, py + 6), outline=colour, width=3)
            _draw_cross(draw, px, py, colour, radius=3)
            draw.text((px + 7, py - 7), str(point_index + 1), fill="white", font=small)
        draw.text(
            (x + 2, y + tile + 3),
            f"{row['split']} {row['image_name']}",
            fill="black",
            font=small,
        )
    out = PREVIEWS / "preview_land5_gt.png"
    canvas.save(out, format="PNG")
    print(f"[preview] {out} ({len(chosen)} tiles)")


def preview_lfw() -> None:
    rows = read_jsonl(MANIFESTS / "lfw_pairs.jsonl")
    rng = random.Random(0x1F10)
    chosen = []
    for fold in range(1, 7):
        same = [row for row in rows if row["fold"] == fold and row["same"]]
        diff = [row for row in rows if row["fold"] == fold and not row["same"]]
        if same:
            chosen.append(rng.choice(same))
        if diff:
            chosen.append(rng.choice(diff))
    chosen = chosen[:12]
    tile = 192
    pair_w = tile * 2 + 6
    label_h = 28
    cols = 3
    rows_n = int(math.ceil(len(chosen) / cols))
    header = 44
    canvas = Image.new("RGB", (cols * (pair_w + 10), header + rows_n * (tile + label_h + 10)), "white")
    draw = ImageDraw.Draw(canvas)
    font = _font(13)
    small = _font(10)
    draw.text(
        (8, 8),
        "LFW official pairs (funneled -> 64x64, 3x upscale); green=Same, red=Diff",
        fill="black",
        font=font,
    )
    for index, row in enumerate(chosen):
        col = index % cols
        row_index = index // cols
        x = col * (pair_w + 10) + 5
        y = header + row_index * (tile + label_h + 10) + 5
        images = []
        for key in ("image1", "image2"):
            with Image.open(DATASETS / row[key]) as handle:
                images.append(handle.convert("RGB").resize((tile, tile), RESAMPLE))
        canvas.paste(images[0], (x, y))
        canvas.paste(images[1], (x + tile + 6, y))
        colour = "green" if row["same"] else "red"
        draw.rectangle((x, y, x + pair_w - 1, y + tile - 1), outline=colour, width=3)
        label = f"{'Same' if row['same'] else 'Diff'} fold={row['fold']}"
        draw.text((x + 2, y + tile + 3), label, fill="black", font=small)
        draw.text(
            (x + 2, y + tile + 14),
            f"{row['name1']} / {row['name2']}",
            fill="black",
            font=small,
        )
    out = PREVIEWS / "preview_face_lfw_gt.png"
    canvas.save(out, format="PNG")
    print(f"[preview] {out} ({len(chosen)} pairs)")


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------


def _count_jsonl(path: pathlib.Path) -> int:
    if not path.exists():
        return 0
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def write_manifest() -> None:
    sources = []
    raw_files = [
        ("cub_images.zip", "CUB-200-2011 images (HF mirror of official archive)"),
        ("cub_annotations/bounding_boxes.txt", "CUB official bounding boxes"),
        ("cub_annotations/part_locs.txt", "CUB official part locations"),
        ("cub_annotations/images.txt", "CUB official image list"),
        ("cub_annotations/train_test_split.txt", "CUB official train/test split"),
        ("cub_annotations/image_class_labels.txt", "CUB official class labels"),
        ("cub_annotations/classes.txt", "CUB official classes"),
        ("celebA_train.zip", "CelebA original train images"),
        ("celebA_val.zip", "CelebA original validation images"),
        ("celebA_test.zip", "CelebA original test images"),
        ("lfwfunneled.tgz", "LFW funneled images"),
        ("lfw_pairs.txt", "LFW official 10-fold pairs"),
    ]
    raw_files.extend(
        (path.name, f"CelebA aligned identity shard ({path.name})")
        for path in sorted(RAW.glob("celeba_*.parquet"))
    )
    for filename, description in raw_files:
        path = RAW / filename
        if not path.exists():
            print(f"[manifest] warning: missing {path}")
            continue
        sources.append(
            {
                "file": f"raw/{filename}",
                "description": description,
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    split = {}
    for prefix, keys in (
        ("bird", ("train", "val", "test")),
        ("bird_negatives", ("train", "val", "test")),
        ("land5", ("train", "val", "test")),
    ):
        split[prefix] = {
            key: _count_jsonl(MANIFESTS / f"{prefix}_{key}.jsonl") for key in keys
        }
    face_train = read_jsonl(MANIFESTS / "face_reid_train.jsonl")
    face_val = read_jsonl(MANIFESTS / "face_reid_val.jsonl")
    lfw_rows = read_jsonl(MANIFESTS / "lfw_pairs.jsonl")
    lfw_identities = {row["name1"] for row in lfw_rows} | {
        row["name2"] for row in lfw_rows
    }
    bird_rows = {
        key: read_jsonl(MANIFESTS / f"bird_{key}.jsonl")
        for key in ("train", "val", "test")
    }
    bird_negatives = {
        key: read_jsonl(MANIFESTS / f"bird_negatives_{key}.jsonl")
        for key in ("train", "val", "test")
    }
    eye_counts: collections.Counter[int] = collections.Counter()
    both_eyes = 0
    for rows in bird_rows.values():
        for row in rows:
            eye_counts[int(row.get("eye_count", 0))] += 1
            both_eyes += int(row.get("both_eyes_visible", 0))
    negative_sources = {
        key: dict(collections.Counter(row["source"] for row in rows))
        for key, rows in bird_negatives.items()
    }
    manifest = {
        "version": 2,
        "stage": 2,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "root": "selftrain/datasets",
        "sources": sources,
        "canonical_sources": {
            "cub": "https://data.caltech.edu/records/65de6-vp158",
            "cub_hf_images": "https://huggingface.co/datasets/alkzar90/CC6204-Hackaton-Cub-Dataset",
            "cub_hf_annotations": "https://huggingface.co/datasets/Jaszczurix7652/CUB-200-2011",
            "celeba_original": "https://huggingface.co/datasets/hfaus/CelebA_bbox_and_facepoints",
            "celeba_aligned_identity": "https://huggingface.co/datasets/flwrlabs/celeba",
            "lfw": "https://huggingface.co/datasets/DerrickUnleashed/LFW",
            "lfw_upstream": "http://vis-www.cs.umass.edu/lfw/",
            "coco_local_readonly": str(COCO_ROOT),
            "fly_local_readonly": str(FLY_ROOT),
        },
        "licenses": {
            "cub": "Caltech-UCSD Birds-200-2011 research use terms",
            "celeba": "CC BY-NC-ND 4.0 (non-commercial research)",
            "lfw": "LFW research use terms",
            "coco": "COCO annotations CC BY 4.0; images per Flickr terms",
            "fly": "local read-only reference corpus",
        },
        "normalization": {
            "bird": {
                "input": "96x64 RGB",
                "roi": "CUB bbox expanded by 18% then resized to 96x64",
                "eye_mid": (
                    "visible eye when exactly one of part ids 7/11 is annotated, "
                    "midpoint when both are visible; normalized to ROI [0,1]"
                ),
                "eye_visible": (
                    "1 when at least one of official part ids 7/11 has "
                    "visibility flag 1"
                ),
                "both_eyes_visible": (
                    "1 only when both part ids 7/11 have visibility flag 1"
                ),
                "target": "[bird, eye_visible, eye_mid_x, eye_mid_y]",
            },
            "land5": {
                "input": "48x48 RGB",
                "roi": "CelebA bbox expanded by 12% then resized to 48x48",
                "order": [
                    "lefteye",
                    "righteye",
                    "nose",
                    "leftmouth",
                    "rightmouth",
                ],
                "coords": "official CelebA pixel coordinates normalized to ROI [0,1]",
            },
            "face_vip": {
                "input_aligned": "64x64 RGB (aligned CelebA identity images)",
                "input_landmark": "64x64 RGB from the land5 crop pipeline",
                "identity": "CelebA celeb_id, identity-disjoint train/val",
                "landmark_head": "same 5-point order as LAND5",
            },
            "lfw": {
                "input": "64x64 RGB",
                "protocol": "official LFW 10-fold pairs.txt, 600 pairs/fold, 6000 pairs total",
            },
        },
        "splits": {
            "bird": {
                "positives": split["bird"],
                "negatives": split["bird_negatives"],
                "total": {
                    key: split["bird"][key] + split["bird_negatives"][key]
                    for key in ("train", "val", "test")
                },
                "eye_stats": {
                    "images": sum(len(rows) for rows in bird_rows.values()),
                    "eye_count_0": int(eye_counts.get(0, 0)),
                    "eye_count_1": int(eye_counts.get(1, 0)),
                    "eye_count_2": int(eye_counts.get(2, 0)),
                    "both_eyes_visible": int(both_eyes),
                    "coordinate_supervised": int(
                        sum(len(rows) for rows in bird_rows.values()) - eye_counts.get(0, 0)
                    ),
                    "target_note": (
                        "eye_mid is the visible eye when one eye is annotated, "
                        "or the midpoint when both are visible"
                    ),
                },
                "negatives_by_source": negative_sources,
            },
            "land5": split["land5"],
            "face_reid": {
                "train_identities": len({row["identity"] for row in face_train}),
                "train_images": len(face_train),
                "train_pool_images": sum(
                    1
                    for row in read_jsonl(CELEBA_ID_META)
                    if row.get("split") == "train"
                ),
                "val_identities": len({row["identity"] for row in face_val}),
                "val_images": len(face_val),
                "test": "LFW official 10-fold pairs",
            },
            "lfw": {
                "folds": len({row["fold"] for row in lfw_rows}),
                "pairs": len(lfw_rows),
                "same": sum(1 for row in lfw_rows if row["same"]),
                "diff": sum(1 for row in lfw_rows if not row["same"]),
                "identities_in_pairs": len(lfw_identities),
                "note": "identity count is the number of names appearing in the 6000 pairs",
            },
        },
        "manifests": {
            "bird_train": "manifests/bird_train.jsonl",
            "bird_val": "manifests/bird_val.jsonl",
            "bird_test": "manifests/bird_test.jsonl",
            "bird_negatives_train": "manifests/bird_negatives_train.jsonl",
            "bird_negatives_val": "manifests/bird_negatives_val.jsonl",
            "bird_negatives_test": "manifests/bird_negatives_test.jsonl",
            "land5_train": "manifests/land5_train.jsonl",
            "land5_val": "manifests/land5_val.jsonl",
            "land5_test": "manifests/land5_test.jsonl",
            "face_reid_train": "manifests/face_reid_train.jsonl",
            "face_reid_val": "manifests/face_reid_val.jsonl",
            "lfw_pairs": "manifests/lfw_pairs.jsonl",
        },
        "previews": {
            "bird": "previews/preview_bird_gt.png",
            "land5": "previews/preview_land5_gt.png",
            "lfw": "previews/preview_face_lfw_gt.png",
        },
        "inventory": {
            "cub_images": 11788,
            "cub_classes": 200,
            "land5_images": sum(split["land5"].values()),
            "face_reid_aligned_images": len(read_jsonl(CELEBA_ID_META))
            if CELEBA_ID_META.exists()
            else 0,
            "lfw_funneled_images": _count_images(LFW_FUNNELED),
            "bird_negative_crops": sum(split["bird_negatives"].values()),
            "bird_negative_source_images": len(
                {
                    (row["source"], str(row.get("source_image_id")))
                    for rows in bird_negatives.values()
                    for row in rows
                }
            ),
        },
        "leakage_notes": {
            "cub": (
                "Official train/test split respected. Val is a 10% subset of the "
                "official train split selected by image_id % 10 == 0; no image occurs "
                "in more than one split."
            ),
            "land5": "Official CelebA train/val/test partition (0/1/2).",
            "face_reid": (
                "Train/val identities are disjoint. LFW images are never used for "
                "training. LFW is the only reported face-verification test protocol. "
                "CelebA identity ids are numeric; cross-dataset celebrity name overlap "
                "with LFW cannot be excluded by name, so the LFW pairs protocol is the "
                "sole test metric."
            ),
            "negatives": (
                "COCO images with any bird annotation (including crowd) are excluded. "
                "Source images are assigned to exactly one split by CRC32."
            ),
        },
    }
    path = DATASETS / "dataset_manifest.json"
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[manifest] wrote {path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--step",
        choices=[
            "all",
            "extract",
            "cub",
            "land5",
            "reid",
            "lfw",
            "negatives",
            "previews",
            "manifest",
        ],
        default="all",
    )
    args = parser.parse_args(argv)
    _ensure_dirs()
    steps = (
        [
            "extract",
            "cub",
            "negatives",
            "land5",
            "reid",
            "lfw",
            "previews",
            "manifest",
        ]
        if args.step == "all"
        else [args.step]
    )
    if "extract" in steps:
        extract_cub()
        extract_lfw()
        extract_celeba_original()
        extract_celeba_aligned()
    if "cub" in steps:
        prepare_cub_bird()
    if "negatives" in steps:
        prepare_external_negatives()
    if "land5" in steps:
        prepare_land5()
    if "reid" in steps:
        prepare_face_reid()
    if "lfw" in steps:
        prepare_lfw()
    if "previews" in steps:
        preview_bird()
        preview_land5()
        preview_lfw()
    if "manifest" in steps:
        write_manifest()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
