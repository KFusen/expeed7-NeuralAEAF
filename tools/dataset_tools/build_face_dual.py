#!/usr/bin/env python3
"""Build a dual-view (raw aligned + LAND5 canonical) identity cache.

Each source identity image appears twice: the raw CelebA aligned 64x64 crop
and its LAND5-canonical 64x64 counterpart.  The duplicated manifest keeps the
same 1,977 / 220 identity splits; only the view augmentation doubles the row
count.  Validation during adaptation still uses the canonical-only val cache
(the LFW target domain).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from selftrain.train.real_datasets import DATASETS, MANIFESTS  # noqa: E402

RAW = DATASETS / "face_cache_64"
CANON = DATASETS / "face_cache_64_canonical"
DUAL = DATASETS / "face_cache_64_dual"


def _read_jsonl(path: pathlib.Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def build(split: str) -> dict:
    raw_images = np.load(RAW / f"{split}_images.npy", mmap_mode="r")
    raw_labels = np.load(RAW / f"{split}_labels.npy", mmap_mode="r")
    canon_images = np.load(CANON / f"{split}_images.npy", mmap_mode="r")
    canon_labels = np.load(CANON / f"{split}_labels.npy", mmap_mode="r")
    if len(raw_images) != len(canon_images) or not np.array_equal(
        raw_labels, canon_labels
    ):
        raise RuntimeError(f"{split}: raw/canonical cache mismatch")
    count = len(raw_images)
    DUAL.mkdir(parents=True, exist_ok=True)
    image_path = DUAL / f"{split}_images.npy"
    label_path = DUAL / f"{split}_labels.npy"
    images = np.lib.format.open_memmap(
        image_path, mode="w+", dtype=np.uint8, shape=(2 * count, 64, 64, 3)
    )
    labels = np.lib.format.open_memmap(
        label_path, mode="w+", dtype=np.int32, shape=(2 * count,)
    )
    images[:count] = raw_images
    images[count:] = canon_images
    labels[:count] = raw_labels
    labels[count:] = canon_labels
    images.flush()
    labels.flush()
    del images
    del labels
    source_rows = _read_jsonl(MANIFESTS / f"face_reid_{split}.jsonl")
    if len(source_rows) != count:
        raise RuntimeError(f"{split}: manifest/cache count mismatch")
    dual_manifest = MANIFESTS / f"face_reid_{split}_dual.jsonl"
    with dual_manifest.open("w", encoding="utf-8", newline="\n") as handle:
        for row in source_rows + source_rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    return {
        "split": split,
        "source_images": count,
        "dual_images": 2 * count,
        "manifest": str(dual_manifest),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", default="train,val")
    args = parser.parse_args(argv)
    results = [build(split) for split in args.splits.split(",") if split.strip()]
    metadata = {
        "format": "npy-memmap",
        "image_shape": [64, 64, 3],
        "views": ["raw", "land5_canonical"],
        "splits": results,
    }
    (DUAL / "cache_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[dual] wrote {DUAL / 'cache_metadata.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
