#!/usr/bin/env python3
"""Build 64x64 memmapped caches for aligned CelebA identity images.

The Stage-2 identity manifests contain 50,682 train / 5,696 val images from
178x218 aligned PNGs.  Decoding and resizing those every epoch is wasteful;
this script stores the exact ``FaceIdentityDataset`` output once.

Run from the repository root::

    python selftrain/tools/cache_face.py --workers 8 --splits train,val
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from selftrain.train.real_datasets import (  # noqa: E402
    DATASETS,
    FaceIdentityDataset,
)

DEFAULT_CACHE = DATASETS / "face_cache_64"


def _sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def build_split(
    split: str, workers: int, batch_size: int, cache_dir: pathlib.Path
) -> dict:
    dataset = FaceIdentityDataset(split, augment=False)
    count = len(dataset)
    image_path = cache_dir / f"{split}_images.npy"
    label_path = cache_dir / f"{split}_labels.npy"
    if (
        image_path.exists()
        and label_path.exists()
        and np.load(image_path, mmap_mode="r").shape == (count, 64, 64, 3)
        and np.load(label_path, mmap_mode="r").shape == (count,)
    ):
        print(f"[face-cache] {split}: existing shape OK ({count})")
        return {
            "split": split,
            "count": count,
            "identities": len(dataset.identities),
            "reused": True,
        }
    cache_dir.mkdir(parents=True, exist_ok=True)
    images = np.lib.format.open_memmap(
        image_path, mode="w+", dtype=np.uint8, shape=(count, 64, 64, 3)
    )
    labels = np.lib.format.open_memmap(
        label_path, mode="w+", dtype=np.int32, shape=(count,)
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=False,
        persistent_workers=False,
    )
    offset = 0
    start = time.time()
    for batch_index, (image_batch, label_batch) in enumerate(loader):
        size = int(image_batch.shape[0])
        if offset + size > count:
            raise RuntimeError(f"{split}: batch overflow {offset}+{size}>{count}")
        uint8 = (
            (image_batch.clamp(0.0, 1.0) * 255.0)
            .round()
            .to(torch.uint8)
            .permute(0, 2, 3, 1)
            .contiguous()
            .numpy()
        )
        images[offset : offset + size] = uint8
        labels[offset : offset + size] = label_batch.numpy().astype(np.int32)
        offset += size
        if (batch_index + 1) % 20 == 0 or offset == count:
            rate = offset / max(1e-9, time.time() - start)
            print(
                f"[face-cache] {split}: {offset}/{count} "
                f"({rate:.0f} img/s, {time.time() - start:.1f}s)"
            )
    if offset != count:
        raise RuntimeError(f"{split}: wrote {offset}/{count}")
    images.flush()
    labels.flush()
    del images
    del labels
    return {
        "split": split,
        "count": count,
        "identities": len(dataset.identities),
        "reused": False,
        "wall_s": time.time() - start,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--splits", default="train,val")
    parser.add_argument("--cache-dir", type=pathlib.Path, default=DEFAULT_CACHE)
    args = parser.parse_args(argv)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for split in [item.strip() for item in args.splits.split(",") if item.strip()]:
        results.append(
            build_split(split, args.workers, args.batch_size, args.cache_dir)
        )
    manifest_path = DATASETS / "manifests" / "face_reid_train.jsonl"
    metadata = {
        "format": "npy-memmap",
        "image_shape": [64, 64, 3],
        "image_dtype": "uint8_nhwc",
        "label_dtype": "int32_class_index",
        "manifest_sha256": _sha256(manifest_path)
        if manifest_path.exists()
        else None,
        "splits": results,
    }
    (args.cache_dir / "cache_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[face-cache] wrote {args.cache_dir / 'cache_metadata.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
