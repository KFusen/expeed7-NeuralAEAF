#!/usr/bin/env python3
"""Build a memmapped 48x48 LAND5 cache from the Stage-2 manifests.

The CelebA originals are large portraits; decoding them every epoch would
dominate training time.  This script runs ``Land5Dataset(augment=False)``
once and stores its exact crops (uint8 NHWC) and normalised 5-point targets
(float32) in ``selftrain/datasets/land5_cache``.

Run from the repository root::

    python selftrain/tools/cache_land5.py --workers 8 --batch-size 512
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

from selftrain.train.real_datasets import DATASETS, Land5Dataset  # noqa: E402

DEFAULT_CACHE = DATASETS / "land5_cache"


def _sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def build_split(
    split: str,
    workers: int,
    batch_size: int,
    out_size: int,
    cache_dir: pathlib.Path,
) -> dict:
    dataset = Land5Dataset(
        split, out_w=out_size, out_h=out_size, augment=False
    )
    count = len(dataset)
    image_path = cache_dir / f"{split}_images.npy"
    coord_path = cache_dir / f"{split}_coords.npy"
    if (
        image_path.exists()
        and coord_path.exists()
        and np.load(image_path, mmap_mode="r").shape
        == (count, out_size, out_size, 3)
        and np.load(coord_path, mmap_mode="r").shape == (count, 10)
    ):
        print(f"[cache] {split}: existing shape OK ({count})")
        return {"split": split, "count": count, "reused": True}
    cache_dir.mkdir(parents=True, exist_ok=True)
    images = np.lib.format.open_memmap(
        image_path,
        mode="w+",
        dtype=np.uint8,
        shape=(count, out_size, out_size, 3),
    )
    coords = np.lib.format.open_memmap(
        coord_path, mode="w+", dtype=np.float32, shape=(count, 10)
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
    for batch_index, (image_batch, coord_batch) in enumerate(loader):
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
        coords[offset : offset + size] = coord_batch.numpy().astype(np.float32)
        offset += size
        if (batch_index + 1) % 20 == 0 or offset == count:
            rate = offset / max(1e-9, time.time() - start)
            print(
                f"[cache] {split}: {offset}/{count} "
                f"({rate:.0f} img/s, {time.time() - start:.1f}s)"
            )
    if offset != count:
        raise RuntimeError(f"{split}: wrote {offset}/{count}")
    images.flush()
    coords.flush()
    del images
    del coords
    return {
        "split": split,
        "count": count,
        "reused": False,
        "wall_s": time.time() - start,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--splits", default="train,val,test")
    parser.add_argument("--out-size", type=int, default=48)
    parser.add_argument("--cache-dir", type=pathlib.Path, default=DEFAULT_CACHE)
    args = parser.parse_args(argv)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for split in [item.strip() for item in args.splits.split(",") if item.strip()]:
        results.append(
            build_split(
                split,
                args.workers,
                args.batch_size,
                args.out_size,
                args.cache_dir,
            )
        )
    manifest_path = DATASETS / "manifests" / "land5_train.jsonl"
    metadata = {
        "format": "npy-memmap",
        "image_shape": [args.out_size, args.out_size, 3],
        "image_dtype": "uint8_nhwc",
        "coord_shape": [10],
        "coord_dtype": "float32",
        "margin": 0.12,
        "manifest_sha256": _sha256(manifest_path) if manifest_path.exists() else None,
        "splits": results,
    }
    (args.cache_dir / "cache_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[cache] wrote {args.cache_dir / 'cache_metadata.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
