"""Manifest-backed loaders for the Stage-2 real datasets.

The preparation script (``selftrain/tools/prepare_stage2.py``) writes JSONL
manifests under ``selftrain/datasets/manifests`` and derived crops under
``selftrain/datasets``.  These loaders are deliberately small and read the
manifests directly, so training and evaluation use exactly the same sample
order and coordinate conventions as the Gate-2 previews.

Classes
-------
* ``BirdRefineDataset``   -- CUB eye-midpoint ROI + hard negatives
* ``Land5Dataset``        -- CelebA 5-point landmarks (48x48)
* ``FaceIdentityDataset`` -- CelebA identity-disjoint Re-ID train/val
* ``LfwPairsDataset``     -- official LFW 10-fold verification pairs
"""

from __future__ import annotations

import json
import pathlib
import random
from typing import Iterable, Sequence

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

try:  # Pillow >= 9
    RESAMPLE = Image.Resampling.BILINEAR
except AttributeError:  # pragma: no cover
    RESAMPLE = Image.BILINEAR

ROOT = pathlib.Path(__file__).resolve().parents[2]
SELFTRAIN = ROOT / "selftrain"
DATASETS = SELFTRAIN / "datasets"
MANIFESTS = DATASETS / "manifests"

LAND5_ORDER = ("lefteye", "righteye", "nose", "leftmouth", "rightmouth")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def read_jsonl(path: str | pathlib.Path) -> list[dict]:
    path = pathlib.Path(path)
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        raise RuntimeError(f"empty manifest: {path}")
    return rows


def _to_tensor(image: Image.Image) -> torch.Tensor:
    array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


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


def _map_points(
    points: Sequence[Sequence[float]], box: tuple[int, int, int, int]
) -> np.ndarray:
    x0, y0, x1, y1 = box
    denom = np.asarray([max(1.0, x1 - x0), max(1.0, y1 - y0)], dtype=np.float64)
    values = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    return np.clip((values - np.asarray([x0, y0])) / denom, 0.0, 1.0)


def _brightness(image: torch.Tensor, factor: float) -> torch.Tensor:
    return torch.clamp(image * factor, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Bird eye ROI
# ---------------------------------------------------------------------------


class BirdRefineDataset(Dataset):
    """CUB 96x64 eye ROI positives plus CUB/COCO/fly hard negatives.

    Target layout is ``[bird, eye_visible, eye_x, eye_y]``.  For a negative
    the target is ``[0, 0, 0.5, 0.5]``.  A positive with one or both eyes
    occluded keeps ``bird == 1`` and sets ``eye_visible == 0``; the training
    loss masks its coordinate term.
    """

    def __init__(
        self,
        split: str = "train",
        *,
        manifest_dir: str | pathlib.Path | None = None,
        include_negatives: bool = True,
        out_w: int = 96,
        out_h: int = 64,
        augment: bool | None = None,
    ) -> None:
        self.split = str(split)
        self.out_w = int(out_w)
        self.out_h = int(out_h)
        self.manifest_dir = pathlib.Path(manifest_dir) if manifest_dir else MANIFESTS
        self.augment = self.split == "train" if augment is None else bool(augment)
        self.rng = random.Random(0xB1D + (0 if self.split == "train" else 1))
        rows = read_jsonl(self.manifest_dir / f"bird_{self.split}.jsonl")
        if include_negatives:
            negative_path = self.manifest_dir / f"bird_negatives_{self.split}.jsonl"
            if negative_path.exists():
                rows = rows + read_jsonl(negative_path)
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.rows[index]
        with Image.open(DATASETS / row["image"]) as handle:
            image = handle.convert("RGB").resize((self.out_w, self.out_h), RESAMPLE)
        tensor = _to_tensor(image)
        if int(row["label"]) == 1:
            visible = float(row.get("eye_visible", 0))
            eye = row.get("eye_mid", [0.5, 0.5])
            eye_x, eye_y = float(eye[0]), float(eye[1])
            target = torch.tensor(
                [1.0, visible, eye_x, eye_y], dtype=torch.float32
            )
        else:
            target = torch.tensor([0.0, 0.0, 0.5, 0.5], dtype=torch.float32)
        if self.augment:
            if self.rng.random() < 0.5:
                tensor = torch.flip(tensor, dims=[2])
                target[2] = 1.0 - target[2]
            tensor = _brightness(tensor, self.rng.uniform(0.85, 1.15))
        return tensor, target


# ---------------------------------------------------------------------------
# 5-point landmarks
# ---------------------------------------------------------------------------


class Land5Dataset(Dataset):
    """CelebA 48x48 5-point landmark crops.

    ``landmarks5`` order is ``(lefteye, righteye, nose, leftmouth,
    rightmouth)`` exactly as in the official CelebA annotation file.
    """

    def __init__(
        self,
        split: str = "train",
        *,
        manifest_path: str | pathlib.Path | None = None,
        out_w: int = 48,
        out_h: int = 48,
        margin: float = 0.12,
        augment: bool | None = None,
        cache_dir: str | pathlib.Path | None = None,
    ) -> None:
        self.split = str(split)
        self.out_w = int(out_w)
        self.out_h = int(out_h)
        self.margin = float(margin)
        self.augment = self.split == "train" if augment is None else bool(augment)
        self.rng = random.Random(0x5A17 + (0 if self.split == "train" else 1))
        self.cache_dir = pathlib.Path(cache_dir) if cache_dir else None
        path = (
            pathlib.Path(manifest_path)
            if manifest_path
            else MANIFESTS / f"land5_{self.split}.jsonl"
        )
        self.rows = read_jsonl(path)
        # Memmaps are opened lazily inside each DataLoader worker; storing an
        # open memmap in the dataset object is fragile on Windows spawn.
        self._cache_image_path = None
        self._cache_coord_path = None
        self._cache_images = None
        self._cache_coords = None
        if self.cache_dir is not None:
            image_path = self.cache_dir / f"{self.split}_images.npy"
            coord_path = self.cache_dir / f"{self.split}_coords.npy"
            if not image_path.exists() or not coord_path.exists():
                raise FileNotFoundError(
                    f"LAND5 cache missing: {image_path} / {coord_path}; "
                    "run selftrain/tools/cache_land5.py first"
                )
            images = np.load(image_path, mmap_mode="r")
            coords = np.load(coord_path, mmap_mode="r")
            if len(images) != len(self.rows) or len(coords) != len(self.rows):
                raise RuntimeError(
                    f"LAND5 cache length mismatch for {self.split}: "
                    f"{len(images)}/{len(coords)} vs {len(self.rows)}"
                )
            del images
            del coords
            self._cache_image_path = image_path
            self._cache_coord_path = coord_path

    def __len__(self) -> int:
        return len(self.rows)

    def __getstate__(self):
        # DataLoader workers on Windows use spawn + pickle.  An open
        # np.memmap cannot be pickled reliably, so workers re-open it lazily
        # from the stored paths instead.
        state = self.__dict__.copy()
        state["_cache_images"] = None
        state["_cache_coords"] = None
        return state

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self._cache_image_path is not None:
            if self._cache_images is None or self._cache_coords is None:
                self._cache_images = np.load(
                    self._cache_image_path, mmap_mode="r"
                )
                self._cache_coords = np.load(
                    self._cache_coord_path, mmap_mode="r"
                )
            image = np.array(self._cache_images[index], dtype=np.uint8, copy=True)
            tensor = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
            coords = np.array(self._cache_coords[index], dtype=np.float32)
        else:
            row = self.rows[index]
            with Image.open(DATASETS / row["image"]) as handle:
                image = handle.convert("RGB")
                width, height = image.size
                box = _crop_box(width, height, row["bbox"], self.margin)
                crop = image.crop(box).resize((self.out_w, self.out_h), RESAMPLE)
            tensor = _to_tensor(crop)
            coords = _map_points(row["landmarks5"], box).reshape(-1).astype(np.float32)
        # Horizontal flip: x -> 1-x and swap the eye pair (0<->1) and the
        # mouth-corner pair (3<->4).  This keeps L/R semantic identity.
        if self.augment and self.rng.random() < 0.5:
            tensor = torch.flip(tensor, dims=[2])
            points = coords.reshape(5, 2)
            points[:, 0] = 1.0 - points[:, 0]
            coords = points[[1, 0, 2, 4, 3]].reshape(-1)
        if self.augment:
            tensor = _brightness(tensor, self.rng.uniform(0.85, 1.15))
        return tensor, torch.from_numpy(coords.astype(np.float32))


# ---------------------------------------------------------------------------
# Face identity Re-ID
# ---------------------------------------------------------------------------


class FaceIdentityDataset(Dataset):
    """Identity-labelled aligned CelebA crops for embedding training.

    The train and val manifests are identity-disjoint.  ``class_to_idx`` is
    local to each split; ``identities`` exposes the original CelebA ids for
    verification / logging.
    """

    def __init__(
        self,
        split: str = "train",
        *,
        manifest_path: str | pathlib.Path | None = None,
        out_w: int = 64,
        out_h: int = 64,
        augment: bool | None = None,
        cache_dir: str | pathlib.Path | None = None,
    ) -> None:
        self.split = str(split)
        self.out_w = int(out_w)
        self.out_h = int(out_h)
        self.augment = self.split == "train" if augment is None else bool(augment)
        self.rng = random.Random(0xFACE + (0 if self.split == "train" else 1))
        self.cache_dir = pathlib.Path(cache_dir) if cache_dir else None
        path = (
            pathlib.Path(manifest_path)
            if manifest_path
            else MANIFESTS / f"face_reid_{self.split}.jsonl"
        )
        self.rows = read_jsonl(path)
        self.identities = sorted({int(row["identity"]) for row in self.rows})
        self.class_to_idx = {
            identity: index for index, identity in enumerate(self.identities)
        }
        self.classes = [str(identity) for identity in self.identities]
        self._cache_image_path = None
        self._cache_label_path = None
        self._cache_images = None
        self._cache_labels = None
        if self.cache_dir is not None:
            image_path = self.cache_dir / f"{self.split}_images.npy"
            label_path = self.cache_dir / f"{self.split}_labels.npy"
            if not image_path.exists() or not label_path.exists():
                raise FileNotFoundError(
                    f"face cache missing: {image_path} / {label_path}; "
                    "run selftrain/tools/cache_face.py first"
                )
            images = np.load(image_path, mmap_mode="r")
            labels = np.load(label_path, mmap_mode="r")
            if (
                len(images) != len(self.rows)
                or len(labels) != len(self.rows)
                or images.shape[1:] != (self.out_h, self.out_w, 3)
            ):
                raise RuntimeError(
                    f"face cache mismatch for {self.split}: "
                    f"{images.shape}/{labels.shape} vs {len(self.rows)}"
                )
            del images
            del labels
            self._cache_image_path = image_path
            self._cache_label_path = label_path

    def __len__(self) -> int:
        return len(self.rows)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_cache_images"] = None
        state["_cache_labels"] = None
        return state

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        if self._cache_image_path is not None:
            if self._cache_images is None or self._cache_labels is None:
                self._cache_images = np.load(
                    self._cache_image_path, mmap_mode="r"
                )
                self._cache_labels = np.load(
                    self._cache_label_path, mmap_mode="r"
                )
            image_array = np.array(
                self._cache_images[index], dtype=np.uint8, copy=True
            )
            tensor = torch.from_numpy(image_array).permute(2, 0, 1).float() / 255.0
            label = int(self._cache_labels[index])
            if self.augment:
                if self.rng.random() < 0.5:
                    tensor = torch.flip(tensor, dims=[2])
                tensor = _brightness(tensor, self.rng.uniform(0.90, 1.10))
            return tensor, label
        row = self.rows[index]
        with Image.open(DATASETS / row["image"]) as handle:
            image = handle.convert("RGB").resize((self.out_w, self.out_h), RESAMPLE)
        tensor = _to_tensor(image)
        if self.augment:
            if self.rng.random() < 0.5:
                tensor = torch.flip(tensor, dims=[2])
            tensor = _brightness(tensor, self.rng.uniform(0.90, 1.10))
        return tensor, int(self.class_to_idx[int(row["identity"])])


# ---------------------------------------------------------------------------
# LFW 10-fold pairs
# ---------------------------------------------------------------------------


class LfwPairsDataset(Dataset):
    """Official LFW verification pairs (600 per fold, 6000 total)."""

    def __init__(
        self,
        *,
        manifest_path: str | pathlib.Path | None = None,
        folds: Iterable[int] | None = None,
        out_w: int = 64,
        out_h: int = 64,
    ) -> None:
        self.out_w = int(out_w)
        self.out_h = int(out_h)
        path = (
            pathlib.Path(manifest_path)
            if manifest_path
            else MANIFESTS / "lfw_pairs.jsonl"
        )
        rows = read_jsonl(path)
        if folds is not None:
            wanted = set(int(fold) for fold in folds)
            rows = [row for row in rows if int(row["fold"]) in wanted]
        if not rows:
            raise RuntimeError(f"no LFW pairs selected from {path}")
        self.rows = rows
        self.folds = sorted({int(row["fold"]) for row in rows})

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        row = self.rows[index]
        images = []
        for key in ("image1", "image2"):
            with Image.open(DATASETS / row[key]) as handle:
                images.append(
                    _to_tensor(handle.convert("RGB").resize((self.out_w, self.out_h), RESAMPLE))
                )
        label = torch.tensor(1.0 if row["same"] else 0.0, dtype=torch.float32)
        return images[0], images[1], label


def manifest_summary(path: str | pathlib.Path | None = None) -> dict:
    """Return the top-level counts from ``dataset_manifest.json``."""
    path = pathlib.Path(path) if path else DATASETS / "dataset_manifest.json"
    return json.loads(path.read_text(encoding="utf-8"))


__all__ = [
    "BirdRefineDataset",
    "FaceIdentityDataset",
    "LAND5_ORDER",
    "Land5Dataset",
    "LfwPairsDataset",
    "manifest_summary",
    "read_jsonl",
]
