#!/usr/bin/env python3
"""Re-align CelebA identity crops to the same LAND5 canonical 64x64 domain as LFW.

The identity model trained on raw CelebA aligned crops is sensitive to the
LAND5 canonical framing: held-out CelebA val AUROC drops from 0.928 (raw) to
0.674 (canonical).  This script applies the *same* LAND5 -> Umeyama warp to
the 50,682 train / 5,696 val identity images, producing a cache whose domain
matches the LFW ``land5`` protocol exactly.

Run from the repository root::

    python selftrain/tools/cache_face_canonical.py --workers 6
"""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
import time

import numpy as np
from PIL import Image
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from selftrain.tools.align_lfw import (  # noqa: E402
    _estimate_similarity,
    _warp_lfw,
)
from selftrain.train.real_datasets import (  # noqa: E402
    DATASETS,
    FaceIdentityDataset,
)
import selftrain.run_verify as verify  # noqa: E402

try:
    RESAMPLE = Image.Resampling.BILINEAR
except AttributeError:  # pragma: no cover
    RESAMPLE = Image.BILINEAR

ARTIFACTS = ROOT / "selftrain" / "artifacts"
CANONICAL_JSON = DATASETS / "lfw_alignment.json"
MODEL = ARTIFACTS / "land5_real.z8ai"
RAW_CACHE = DATASETS / "face_cache_64"
OUT_CACHE = DATASETS / "face_cache_64_canonical"


def _run_land5(raw_path: pathlib.Path, frames: int, csv_path: pathlib.Path) -> np.ndarray:
    binary = verify.BUILD / "test_batch"
    command = (
        f"cd {verify.q(verify.to_wsl(verify.BUILD))} && "
        f"{verify.q(verify.to_wsl(binary))} "
        f"{verify.q(verify.to_wsl(MODEL))} "
        f"{verify.q(verify.to_wsl(raw_path))} {frames} "
        f"{verify.q(verify.to_wsl(csv_path))} 0"
    )
    result = verify.wsl(command, timeout=900)
    verify.require_ok(result, "LAND5 batch inference")
    data = np.loadtxt(csv_path, delimiter=",", skiprows=1)
    if data.shape != (frames, 11):
        raise RuntimeError(f"unexpected LAND5 CSV shape {data.shape}")
    return np.clip(data[:, 1:].astype(np.float64) / 4096.0, 0.0, 1.0)


def build_split(split: str) -> dict:
    dataset = FaceIdentityDataset(
        split, augment=False, cache_dir=RAW_CACHE
    )
    count = len(dataset)
    canonical = np.asarray(
        json.loads(CANONICAL_JSON.read_text(encoding="utf-8"))["canonical_mean5_64"],
        dtype=np.float64,
    )
    raw_path = ARTIFACTS / f"_face_align_{split}.raw"
    csv_path = ARTIFACTS / f"_face_align_{split}.csv"
    start = time.time()
    with raw_path.open("wb") as handle:
        for index in range(count):
            image, _label = dataset[index]
            array = (
                (image.clamp(0.0, 1.0) * 255.0)
                .round()
                .to(torch.uint8)
                .permute(1, 2, 0)
                .numpy()
            )
            resized = Image.fromarray(array, mode="RGB").resize(
                (48, 48), RESAMPLE
            )
            handle.write(np.asarray(resized, dtype=np.uint8).tobytes())
    points = _run_land5(raw_path, count, csv_path).reshape(count, 5, 2)
    OUT_CACHE.mkdir(parents=True, exist_ok=True)
    image_path = OUT_CACHE / f"{split}_images.npy"
    label_path = OUT_CACHE / f"{split}_labels.npy"
    images = np.lib.format.open_memmap(
        image_path, mode="w+", dtype=np.uint8, shape=(count, 64, 64, 3)
    )
    labels = np.lib.format.open_memmap(
        label_path, mode="w+", dtype=np.int32, shape=(count,)
    )
    for index in range(count):
        image, label = dataset[index]
        array = (
            (image.clamp(0.0, 1.0) * 255.0)
            .round()
            .to(torch.uint8)
            .permute(1, 2, 0)
            .numpy()
        )
        source = Image.fromarray(array, mode="RGB")
        src_px = points[index] * 64.0
        dst_px = canonical * 64.0
        scale, rotation, translation = _estimate_similarity(src_px, dst_px)
        warped = _warp_lfw(source, scale, rotation, translation)
        images[index] = np.asarray(warped, dtype=np.uint8)
        labels[index] = int(label)
        if (index + 1) % 5000 == 0:
            print(f"[face-align] {split}: {index + 1}/{count}")
    images.flush()
    labels.flush()
    del images
    del labels
    for path in (raw_path, csv_path):
        try:
            path.unlink()
        except OSError:
            pass
    return {
        "split": split,
        "count": count,
        "identities": len(dataset.identities),
        "wall_s": time.time() - start,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", default="train,val")
    args = parser.parse_args(argv)
    results = []
    for split in [item.strip() for item in args.splits.split(",") if item.strip()]:
        results.append(build_split(split))
    metadata = {
        "format": "npy-memmap",
        "image_shape": [64, 64, 3],
        "image_dtype": "uint8_nhwc",
        "label_dtype": "int32_class_index",
        "canonical": str(CANONICAL_JSON),
        "land5_model": str(MODEL),
        "splits": results,
    }
    (OUT_CACHE / "cache_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[face-align] wrote {OUT_CACHE / 'cache_metadata.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
