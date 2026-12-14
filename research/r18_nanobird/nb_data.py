#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Data plumbing for Z8-NanoBird (64x48) with leakage-safe splits.

Training/validation use the frozen ``bird_head_zoom`` manifests (official CUB
train/val split).  The 1,200-image CUB benchmark is the exact held-out cache
used by Stage S2b (``sony_research/stage_s2b_npu_distill/cache/test``); only its
sample ids / CUB ids are read, the pixels come from the same ``eval_crop`` PNGs
that the S2b CUB suite used.  Nothing here writes outside stage_r18_nanobird/.
"""

from __future__ import annotations

import json
import pathlib
import sys
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

HERE = pathlib.Path(__file__).resolve().parent
PROJ = HERE.parents[1]
if str(PROJ) not in sys.path:
    sys.path.insert(0, str(PROJ))

from selftrain.train.bird_head_dataset import (  # noqa: E402
    BirdHeadZoomDataset,
    collate_bird_head,
    read_jsonl,
    resolve_path,
)

IN_W = 64
IN_H = 48
DATASETS = PROJ / "selftrain" / "datasets"
BIRD_HEAD = DATASETS / "bird_head_zoom"
CUB1200_META = (
    PROJ
    / "selftrain/sony_research/stage_s2b_npu_distill/cache/test/meta.json"
)
TRY_LANCZOS = Image.Resampling.LANCZOS
FRAMES_MANIFEST = (
    PROJ / "selftrain/sony_research/stage_s1_bench/frames_manifest.json"
)


def benchmark_source_exclusions() -> tuple[set[int], set[str]]:
    """COCO ids / fly filenames used by the 645-frame benchmark.

    The pre-built bird_head_zoom hard negatives were generated before Stage S2b
    excluded these ids, so the effective training/validation datasets must drop
    them explicitly to keep the benchmark source-disjoint.
    """
    manifest = json.loads(FRAMES_MANIFEST.read_text(encoding="utf-8"))
    audit = manifest["negative_audit"]
    coco = set(int(x) for x in audit["selected_coco_ids"])
    coco.add(int(audit["background_coco_id"]))
    fly = {str(x) for x in audit["fly_files_used"]}
    return coco, fly


def filter_benchmark_sources(dataset: BirdHeadZoomDataset) -> dict:
    coco, fly = benchmark_source_exclusions()
    kept, dropped = [], []
    for row in dataset.negative_rows:
        source = str(row.get("source", ""))
        if source == "coco_nonbird":
            sid = row.get("source_image_id")
            if sid is not None and int(sid) in coco:
                dropped.append(row)
                continue
        if source == "fly":
            name = pathlib.Path(str(row.get("source_image", row.get("image_path", "")))).name
            if name in fly:
                dropped.append(row)
                continue
        kept.append(row)
    dataset.negative_rows = kept
    if dataset.split == "train":
        dataset._negative_per_epoch = dataset._negative_count_for_epoch(
            dataset.negative_fraction
        )
        dataset.rows = dataset._compose_rows(dataset.epoch)
    else:
        dataset.rows = list(dataset.positive_rows) + list(kept)
    return {"dropped": len(dropped), "remaining": len(kept)}


def _to_chw(images: np.ndarray) -> torch.Tensor:
    arr = np.ascontiguousarray(images, dtype=np.uint8)
    return torch.from_numpy(arr).permute(0, 3, 1, 2).float() / 255.0


def _pil_resize_to_nano(image: Image.Image) -> Image.Image:
    if image.size == (IN_W, IN_H):
        return image
    return image.resize((IN_W, IN_H), TRY_LANCZOS)


class NanoResizeDataset(Dataset):
    """Wrap BirdHeadZoomDataset so every sample is exactly 48x64."""

    def __init__(self, dataset: BirdHeadZoomDataset) -> None:
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.dataset[index]
        image = sample["image"]
        if tuple(image.shape[-2:]) != (IN_H, IN_W):
            image = F.interpolate(
                image.unsqueeze(0),
                size=(IN_H, IN_W),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            ).squeeze(0)
            sample = dict(sample)
            sample["image"] = image.clamp(0.0, 1.0)
        return sample


def make_train_dataset(seed: int = 0xB12D) -> NanoResizeDataset:
    ds = BirdHeadZoomDataset(
        "train",
        out_w=IN_W,
        out_h=IN_H,
        negative_fraction=0.5,
        augment=True,
        seed=seed,
    )
    info = filter_benchmark_sources(ds)
    print(f"[data-leakage] train negatives dropped={info['dropped']} remaining={info['remaining']}")
    return NanoResizeDataset(ds)


def make_val_dataset() -> NanoResizeDataset:
    ds = BirdHeadZoomDataset(
        "val",
        out_w=IN_W,
        out_h=IN_H,
        negative_fraction=None,
        augment=False,
        seed=0xB12D,
    )
    info = filter_benchmark_sources(ds)
    print(f"[data-leakage] val negatives dropped={info['dropped']} remaining={info['remaining']}")
    return NanoResizeDataset(ds)


def train_loader(dataset: NanoResizeDataset, batch: int, workers: int) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch,
        shuffle=True,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
        prefetch_factor=4 if workers > 0 else None,
        collate_fn=collate_bird_head,
        drop_last=True,
    )


def val_loader(dataset: NanoResizeDataset, batch: int, workers: int) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=False,
        collate_fn=collate_bird_head,
    )


def load_cub1200() -> dict[str, Any]:
    """The exact 1,200 held-out CUB official-test images used by Stage S2b."""
    meta = json.loads(CUB1200_META.read_text(encoding="utf-8"))
    rows = {r["sample_id"]: r for r in read_jsonl(BIRD_HEAD / "bird_head_test.jsonl")}
    images = np.empty((len(meta), IN_H, IN_W, 3), np.uint8)
    eyes = np.zeros((len(meta), 2), np.float32)
    visible = np.zeros(len(meta), np.int64)
    sample_ids: list[str] = []
    cub_ids: list[int] = []
    crop_paths: list[str] = []
    for i, m in enumerate(meta):
        row = rows[m["sample_id"]]
        ec = row.get("eval_crop")
        if ec is None:
            raise RuntimeError(f"missing eval_crop for {m['sample_id']}")
        path = resolve_path(ec["path"])
        with Image.open(path) as handle:
            image = _pil_resize_to_nano(handle.convert("RGB"))
        images[i] = np.asarray(image, np.uint8)
        eye = ec["eye_primary_norm"]
        eyes[i] = (float(eye[0]), float(eye[1]))
        visible[i] = int(row.get("eye_visible", ec.get("eye_visible", 1)))
        sample_ids.append(m["sample_id"])
        cub_ids.append(int(m["cub_image_id"]))
        crop_paths.append(str(path))
    return {
        "images": images,
        "eyes": eyes,
        "visible": visible,
        "sample_ids": sample_ids,
        "cub_ids": cub_ids,
        "crop_paths": crop_paths,
        "canvas": np.load(
            PROJ
            / "selftrain/sony_research/stage_s2b_npu_distill/cache/test/images_u8.npy",
            mmap_mode="r",
        ),
    }


def load_neg_test(limit: int | None = None) -> dict[str, Any]:
    """Held-out hard negatives from the official val/test split (never trained)."""
    rows = read_jsonl(BIRD_HEAD / "hard_neg_test.jsonl")
    if limit is not None:
        rows = rows[: int(limit)]
    images = np.empty((len(rows), IN_H, IN_W, 3), np.uint8)
    keep = []
    for i, row in enumerate(rows):
        path = resolve_path(row["image_path"])
        with Image.open(path) as handle:
            image = _pil_resize_to_nano(handle.convert("RGB"))
        images[i] = np.asarray(image, np.uint8)
        keep.append(row)
    return {"images": images, "rows": keep}


def tensors_from_u8(images: np.ndarray) -> torch.Tensor:
    return _to_chw(images)


__all__ = [
    "IN_H",
    "IN_W",
    "NanoResizeDataset",
    "load_cub1200",
    "load_neg_test",
    "make_train_dataset",
    "make_val_dataset",
    "tensors_from_u8",
    "train_loader",
    "val_loader",
]
