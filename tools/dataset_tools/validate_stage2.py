#!/usr/bin/env python3
"""Validate the Stage-2 manifests, splits, crops and coordinate ranges.

This is a read-only Gate-2 self-check.  It samples images for decode checks
but validates every manifest row for split/identity leakage and coordinate
ranges.  Exit code 0 means every check passed.
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib
import random
import sys
from typing import Iterable

import numpy as np
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[2]
SELFTRAIN = ROOT / "selftrain"
DATASETS = SELFTRAIN / "datasets"
MANIFESTS = DATASETS / "manifests"
PREVIEWS = DATASETS / "previews"

try:
    RESAMPLE = Image.Resampling.BILINEAR
except AttributeError:  # pragma: no cover
    RESAMPLE = Image.BILINEAR


def read_jsonl(path: pathlib.Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


class Checker:
    def __init__(self, sample: int) -> None:
        self.sample = int(sample)
        self.failures: list[str] = []
        self.checks = 0

    def check(self, condition: bool, message: str) -> None:
        self.checks += 1
        if not condition:
            self.failures.append(message)

    def finish(self) -> dict:
        return {
            "checks": self.checks,
            "failures": self.failures,
            "ok": not self.failures,
        }


def _sample(rows: list[dict], count: int, seed: int) -> list[dict]:
    if len(rows) <= count:
        return rows
    return random.Random(seed).sample(rows, count)


def _image_size(path: pathlib.Path) -> tuple[int, int]:
    with Image.open(path) as handle:
        return handle.size


def _crop_box(
    width: int, height: int, box: Iterable[float], margin: float
) -> tuple[int, int, int, int]:
    x, y, w, h = (float(value) for value in box)
    x0 = max(0.0, min(x - margin * w, width - 2.0))
    y0 = max(0.0, min(y - margin * h, height - 2.0))
    x1 = max(x0 + 2.0, min(x + (1.0 + margin) * w, width))
    y1 = max(y0 + 2.0, min(y + (1.0 + margin) * h, height))
    return (int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1)))


def validate_bird(checker: Checker, manifest: dict) -> dict:
    positives = {
        split: read_jsonl(MANIFESTS / f"bird_{split}.jsonl")
        for split in ("train", "val", "test")
    }
    negatives = {
        split: read_jsonl(MANIFESTS / f"bird_negatives_{split}.jsonl")
        for split in ("train", "val", "test")
    }
    counts = {split: len(rows) for split, rows in positives.items()}
    neg_counts = {split: len(rows) for split, rows in negatives.items()}
    checker.check(
        counts == manifest["splits"]["bird"]["positives"],
        f"bird positive counts {counts} != manifest",
    )
    checker.check(
        neg_counts == manifest["splits"]["bird"]["negatives"],
        f"bird negative counts {neg_counts} != manifest",
    )
    ids = {split: {int(row["image_id"]) for row in rows} for split, rows in positives.items()}
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = ids[left] & ids[right]
        checker.check(not overlap, f"bird image ids overlap {left}/{right}: {len(overlap)}")
    eye_hist: collections.Counter[int] = collections.Counter()
    both = 0
    for rows in positives.values():
        for row in rows:
            eye_hist[int(row["eye_count"])] += 1
            both += int(row["both_eyes_visible"])
            checker.check(
                int(row["eye_count"]) in (0, 1, 2),
                f"bird bad eye_count {row['eye_count']}",
            )
            checker.check(
                int(row["both_eyes_visible"]) == int(int(row["eye_count"]) == 2),
                f"bird both_eyes_visible mismatch {row['eye_count']}/{row['both_eyes_visible']}",
            )
            checker.check(
                int(row["eye_visible"]) == int(int(row["eye_count"]) > 0),
                f"bird eye_visible mismatch {row['eye_count']}/{row['eye_visible']}",
            )
            if int(row["eye_visible"]):
                x, y = (float(value) for value in row["eye_mid"])
                checker.check(0.0 <= x <= 1.0 and 0.0 <= y <= 1.0, f"bird eye_mid out of range {row['eye_mid']}")
            for key in ("eye_left", "eye_right"):
                point = row.get(key)
                if point is not None:
                    checker.check(
                        0.0 <= float(point[0]) <= 1.0
                        and 0.0 <= float(point[1]) <= 1.0,
                        f"bird {key} out of range {point}",
                    )
    for split, rows in negatives.items():
        for row in _sample(rows, checker.sample, 0xB1 + len(split)):
            checker.check(int(row["label"]) == 0, f"bird negative label != 0: {row['image']}")
            size = _image_size(DATASETS / row["image"])
            checker.check(size == (96, 64), f"bird negative size {size}: {row['image']}")
    for split, rows in positives.items():
        for row in _sample(rows, checker.sample, 0xB2 + len(split)):
            checker.check(int(row["label"]) == 1, f"bird positive label != 1: {row['image']}")
            size = _image_size(DATASETS / row["image"])
            checker.check(size == (96, 64), f"bird positive size {size}: {row['image']}")
    source_splits: dict[tuple[str, str], set[str]] = collections.defaultdict(set)
    for split, rows in negatives.items():
        for row in rows:
            source_splits[(row["source"], str(row.get("source_image_id")))].add(split)
    cross = [key for key, value in source_splits.items() if len(value) > 1]
    checker.check(not cross, f"bird negative sources cross splits: {cross[:3]}")
    return {
        "positives": counts,
        "negatives": neg_counts,
        "total": {key: counts[key] + neg_counts[key] for key in counts},
        "eye_count": dict(eye_hist),
        "both_eyes_visible": both,
        "negative_sources": {
            split: dict(collections.Counter(row["source"] for row in rows))
            for split, rows in negatives.items()
        },
    }


def validate_land5(checker: Checker, manifest: dict) -> dict:
    rows = {
        split: read_jsonl(MANIFESTS / f"land5_{split}.jsonl")
        for split in ("train", "val", "test")
    }
    counts = {split: len(rows) for split, rows in rows.items()}
    checker.check(counts == manifest["splits"]["land5"], f"land5 counts {counts} != manifest")
    order = ["lefteye", "righteye", "nose", "leftmouth", "rightmouth"]
    for split, split_rows in rows.items():
        for row in _sample(split_rows, checker.sample, 0x1A5 + len(split)):
            checker.check(
                row.get("landmark_order") == order,
                f"land5 order mismatch: {row.get('landmark_order')}",
            )
            path = DATASETS / row["image"]
            size = _image_size(path)
            width, height = size
            x, y, w, h = (float(value) for value in row["bbox"])
            checker.check(
                x >= -2 and y >= -2 and w > 0 and h > 0 and x + w <= width + 2 and y + h <= height + 2,
                f"land5 bbox outside image {row['bbox']} {size}",
            )
            points = np.asarray(row["landmarks5"], dtype=np.float64)
            checker.check(points.shape == (5, 2), f"land5 point shape {points.shape}")
            checker.check(
                np.all(points >= -2.0) and np.all(points <= np.asarray([width, height]) + 2.0),
                f"land5 point outside image {points.tolist()} {size}",
            )
            box = _crop_box(width, height, row["bbox"], 0.12)
            checker.check(box[2] > box[0] and box[3] > box[1], f"land5 empty crop {box}")
    return {"counts": counts, "order": order}


def validate_reid(checker: Checker, manifest: dict) -> dict:
    train = read_jsonl(MANIFESTS / "face_reid_train.jsonl")
    val = read_jsonl(MANIFESTS / "face_reid_val.jsonl")
    train_ids = {int(row["identity"]) for row in train}
    val_ids = {int(row["identity"]) for row in val}
    checker.check(not (train_ids & val_ids), "face_reid train/val identities overlap")
    checker.check(len(train_ids) >= 1000, f"face_reid train identities {len(train_ids)} < 1000")
    checker.check(len(train) >= 20000, f"face_reid train images {len(train)} < 20000")
    for split, rows in (("train", train), ("val", val)):
        for row in _sample(rows, checker.sample, 0xFACE + len(split)):
            size = _image_size(DATASETS / row["image"])
            checker.check(size == (178, 218), f"face_reid aligned size {size}: {row['image']}")
    return {
        "train_identities": len(train_ids),
        "train_images": len(train),
        "val_identities": len(val_ids),
        "val_images": len(val),
    }


def validate_lfw(checker: Checker, manifest: dict) -> dict:
    rows = read_jsonl(MANIFESTS / "lfw_pairs.jsonl")
    checker.check(len(rows) == 6000, f"LFW pairs {len(rows)} != 6000")
    folds = collections.defaultdict(lambda: {"same": 0, "diff": 0})
    for row in rows:
        folds[int(row["fold"])]["same" if row["same"] else "diff"] += 1
        if row["same"]:
            checker.check(row["name1"] == row["name2"], f"LFW same pair names differ {row}")
        else:
            checker.check(row["name1"] != row["name2"], f"LFW diff pair names equal {row}")
    checker.check(len(folds) == 10, f"LFW folds {len(folds)} != 10")
    for fold, counts in sorted(folds.items()):
        checker.check(counts == {"same": 300, "diff": 300}, f"LFW fold {fold} counts {counts}")
    for row in _sample(rows, checker.sample, 0x1F10):
        for key in ("image1", "image2"):
            size = _image_size(DATASETS / row[key])
            checker.check(size == (250, 250), f"LFW image size {size}: {row[key]}")
    return {
        "pairs": len(rows),
        "folds": len(folds),
        "per_fold": {str(key): value for key, value in sorted(folds.items())},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=int, default=300)
    args = parser.parse_args()
    manifest_path = DATASETS / "dataset_manifest.json"
    if not manifest_path.exists():
        print(f"missing {manifest_path}", file=sys.stderr)
        return 2
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    checker = Checker(args.sample)
    bird = validate_bird(checker, manifest)
    land5 = validate_land5(checker, manifest)
    reid = validate_reid(checker, manifest)
    lfw = validate_lfw(checker, manifest)
    for name, path in manifest["previews"].items():
        checker.check((DATASETS / path).is_file(), f"missing preview {name}: {path}")
    summary = {
        "bird": bird,
        "land5": land5,
        "face_reid": reid,
        "lfw": lfw,
        "validation": checker.finish(),
    }
    print(json.dumps(summary, indent=2))
    if checker.failures:
        print(f"\nFAILED: {len(checker.failures)} checks", file=sys.stderr)
        return 1
    print(f"\nOK: {checker.checks} checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
