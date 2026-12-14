"""Dataset adapters for the three real training corpora.

These loaders are deliberately dependency-light (Pillow + numpy + torch):

* ``CUBBirdDataset``   -- CUB-200-2011 bounding boxes + part annotations
* ``WFLWLand5Dataset`` -- WFLW 98-point annotations reduced to 5 points
* ``WebFaceDataset``   -- identity-folder WebFace / LFW-WebFace corpus

The smoke path used by run_verify.py does not touch these classes.
"""

from __future__ import annotations

import pathlib
import random
from collections import defaultdict
from typing import Iterable

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Official WFLW 98-point layout:
#   0..32 contour, 33..41 subject-right brow, 42..50 subject-left brow,
#   51..59 nose, 60..67 subject-right eye, 68..75 subject-left eye,
#   76..87 outer lip, 88..95 inner lip, 96/97 pupils.
# Image-left is the subject's right, so a conventional 5-point target
# [eye-left, eye-right, nose, mouth-left, mouth-right] is:
WFLW_EYE_LEFT = 96  # subject-right pupil (image left)
WFLW_EYE_RIGHT = 97  # subject-left pupil (image right)
WFLW_NOSE_TIP = 57
WFLW_MOUTH_LEFT = 76  # outer lip, image left
WFLW_MOUTH_RIGHT = 82  # outer lip, image right


def _to_tensor(image: Image.Image) -> torch.Tensor:
    array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


def _crop_box(
    width: int, height: int, box: tuple[float, float, float, float], margin: float
) -> tuple[int, int, int, int]:
    x, y, w, h = box
    x0 = x - margin * w
    y0 = y - margin * h
    x1 = x + (1.0 + margin) * w
    y1 = y + (1.0 + margin) * h
    x0 = max(0.0, min(x0, width - 2.0))
    y0 = max(0.0, min(y0, height - 2.0))
    x1 = max(x0 + 2.0, min(x1, width))
    y1 = max(y0 + 2.0, min(y1, height))
    return (int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1)))


def _map_point(
    px: float,
    py: float,
    box: tuple[float, float, float, float],
    out_w: int,
    out_h: int,
) -> tuple[float, float]:
    x0, y0, x1, y1 = box
    return (
        (px - x0) / max(1.0, (x1 - x0)),
        (py - y0) / max(1.0, (y1 - y0)),
    )


class CUBBirdDataset(Dataset):
    """CUB positives (bird box + eye midpoint) plus optional hard negatives."""

    def __init__(
        self,
        root: str | pathlib.Path,
        *,
        train: bool = True,
        out_w: int = 96,
        out_h: int = 64,
        margin: float = 0.18,
        negatives_dir: str | pathlib.Path | None = None,
        augment: bool | None = None,
    ) -> None:
        self.root = pathlib.Path(root)
        self.out_w = int(out_w)
        self.out_h = int(out_h)
        self.margin = float(margin)
        self.train = bool(train)
        self.augment = self.train if augment is None else bool(augment)
        self.rng = random.Random(0xB1D if train else 0xB1D + 1)

        images: dict[int, str] = {}
        for line in (self.root / "images.txt").read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) >= 2:
                images[int(parts[0])] = parts[1]
        boxes: dict[int, tuple[float, float, float, float]] = {}
        for line in (self.root / "bounding_boxes.txt").read_text(
            encoding="utf-8"
        ).splitlines():
            parts = line.split()
            if len(parts) >= 5:
                boxes[int(parts[0])] = tuple(float(v) for v in parts[1:5])  # type: ignore[assignment]
        eyes: dict[int, dict[int, tuple[float, float, int]]] = defaultdict(dict)
        parts_path = self.root / "parts" / "part_locs.txt"
        if parts_path.exists():
            for line in parts_path.read_text(encoding="utf-8").splitlines():
                fields = line.split()
                if len(fields) >= 5:
                    eyes[int(fields[0])][int(fields[1])] = (
                        float(fields[2]),
                        float(fields[3]),
                        int(float(fields[4])),
                    )
        split: dict[int, bool] = {}
        split_path = self.root / "train_test_split.txt"
        if split_path.exists():
            for line in split_path.read_text(encoding="utf-8").splitlines():
                fields = line.split()
                if len(fields) >= 2:
                    split[int(fields[0])] = bool(int(fields[1]))

        self.samples: list[
            tuple[pathlib.Path, int, tuple[float, float, float] | None]
        ] = []
        for image_id, rel in sorted(images.items()):
            if split and split.get(image_id, False) != self.train:
                continue
            if image_id not in boxes:
                continue
            path = self.root / "images" / rel
            if not path.exists():
                continue
            left = eyes.get(image_id, {}).get(7)
            right = eyes.get(image_id, {}).get(11)
            target = None
            if left is not None and right is not None and left[2] and right[2]:
                ex = 0.5 * (left[0] + right[0])
                ey = 0.5 * (left[1] + right[1])
                target = (ex, ey, 1.0)
            self.samples.append((path, 1, target))

        if negatives_dir is not None:
            neg_root = pathlib.Path(negatives_dir)
            for path in sorted(neg_root.rglob("*")):
                if path.suffix.lower() in IMAGE_EXTS:
                    self.samples.append((path, 0, None))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        path, label, eye = self.samples[index]
        with Image.open(path) as img:
            img = img.convert("RGB")
            if label == 0:
                if self.augment:
                    w, h = img.size
                    side = int(min(w, h) * self.rng.uniform(0.55, 0.95))
                    x0 = self.rng.randint(0, max(0, w - side))
                    y0 = self.rng.randint(0, max(0, h - side))
                    img = img.crop((x0, y0, x0 + side, y0 + side))
                img = img.resize((self.out_w, self.out_h), Image.BILINEAR)
                image = _to_tensor(img)
                if self.augment and self.rng.random() < 0.5:
                    image = torch.flip(image, dims=[2])
                target = torch.tensor([0.0, 0.0, 0.5, 0.5], dtype=torch.float32)
                return image, target

            width, height = img.size
            box = _crop_box(width, height, self._box(path), self.margin)
            img = img.crop(box).resize((self.out_w, self.out_h), Image.BILINEAR)
            image = _to_tensor(img)
            assert eye is not None
            nx, ny = _map_point(eye[0], eye[1], box, self.out_w, self.out_h)
            nx = float(np.clip(nx, 0.0, 1.0))
            ny = float(np.clip(ny, 0.0, 1.0))
            flip = self.augment and self.rng.random() < 0.5
            if flip:
                image = torch.flip(image, dims=[2])
                nx = 1.0 - nx
            if self.augment:
                image = torch.clamp(
                    image * self.rng.uniform(0.85, 1.15), 0.0, 1.0
                )
            target = torch.tensor([1.0, 1.0, nx, ny], dtype=torch.float32)
            return image, target

    def _box(self, path: pathlib.Path) -> tuple[float, float, float, float]:
        # Cache image id -> box on the side to avoid storing it per sample.
        if not hasattr(self, "_boxes"):
            boxes: dict[str, tuple[float, float, float, float]] = {}
            for line in (self.root / "bounding_boxes.txt").read_text(
                encoding="utf-8"
            ).splitlines():
                fields = line.split()
                if len(fields) < 5:
                    continue
                image_id = int(fields[0])
                boxes[str(image_id)] = tuple(float(v) for v in fields[1:5])  # type: ignore[assignment]
            images = {}
            for line in (self.root / "images.txt").read_text(encoding="utf-8").splitlines():
                fields = line.split()
                if len(fields) >= 2:
                    images[fields[1]] = int(fields[0])
            self._boxes = boxes
            self._image_ids = images
        image_id = self._image_ids[path.relative_to(self.root / "images").as_posix()]
        return self._boxes[str(image_id)]


class WFLWLand5Dataset(Dataset):
    """WFLW 98-point corpus reduced to a 5-point landmark target."""

    def __init__(
        self,
        root: str | pathlib.Path,
        *,
        train: bool = True,
        out_w: int = 48,
        out_h: int = 48,
        margin: float = 0.12,
        augment: bool | None = None,
    ) -> None:
        self.root = pathlib.Path(root)
        self.out_w = int(out_w)
        self.out_h = int(out_h)
        self.margin = float(margin)
        self.train = bool(train)
        self.augment = self.train if augment is None else bool(augment)
        self.rng = random.Random(0x5A17 if train else 0x5A18)
        list_dir = (
            self.root
            / "WFLW_annotations"
            / "list_98pt_rect_attr_train_test"
        )
        filename = (
            "list_98pt_rect_attr_train.txt"
            if self.train
            else "list_98pt_rect_attr_test.txt"
        )
        annotation = list_dir / filename
        if not annotation.exists():
            raise FileNotFoundError(
                f"WFLW annotation not found: {annotation}. Expected the "
                "WFLW_annotations/ and WFLW_images/ directories under --data."
            )
        self.samples: list[
            tuple[pathlib.Path, np.ndarray, tuple[float, float, float, float]]
        ] = []
        for line in annotation.read_text(encoding="utf-8").splitlines():
            fields = line.split()
            if len(fields) < 1 + 98 * 2 + 4:
                continue
            rel = fields[0]
            values = np.asarray([float(v) for v in fields[1 : 1 + 98 * 2]], dtype=np.float64)
            points = values.reshape(98, 2)
            x_min, y_min, x_max, y_max = (
                float(v) for v in fields[1 + 98 * 2 : 1 + 98 * 2 + 4]
            )
            bbox = (x_min, y_min, x_max - x_min, y_max - y_min)
            path = self.root / "WFLW_images" / rel
            if not path.exists():
                alt = self.root / rel
                if alt.exists():
                    path = alt
                else:
                    continue
            five = np.stack(
                [
                    points[WFLW_EYE_LEFT],
                    points[WFLW_EYE_RIGHT],
                    points[WFLW_NOSE_TIP],
                    points[WFLW_MOUTH_LEFT],
                    points[WFLW_MOUTH_RIGHT],
                ]
            )
            self.samples.append((path, five, bbox))
        if not self.samples:
            raise RuntimeError(f"no usable WFLW samples under {annotation.parent}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        path, five, bbox = self.samples[index]
        with Image.open(path) as img:
            img = img.convert("RGB")
            width, height = img.size
            box = _crop_box(width, height, bbox, self.margin)
            img = img.crop(box).resize((self.out_w, self.out_h), Image.BILINEAR)
            image = _to_tensor(img)
            coords = np.stack(
                [_map_point(float(x), float(y), box, self.out_w, self.out_h) for x, y in five]
            ).reshape(-1)
            coords = np.clip(coords, 0.0, 1.0).astype(np.float32)
            if self.augment and self.rng.random() < 0.5:
                image = torch.flip(image, dims=[2])
                coords = coords.reshape(5, 2)
                coords[:, 0] = 1.0 - coords[:, 0]
                coords = coords[[1, 0, 2, 4, 3]].reshape(-1)
            if self.augment:
                image = torch.clamp(image * self.rng.uniform(0.85, 1.15), 0.0, 1.0)
            return image, torch.from_numpy(coords.astype(np.float32))


class WebFaceDataset(Dataset):
    """Identity-folder face corpus (WebFace / LFW-WebFace layout)."""

    def __init__(
        self,
        root: str | pathlib.Path,
        *,
        train: bool = True,
        out_w: int = 64,
        out_h: int = 64,
        augment: bool | None = None,
    ) -> None:
        self.root = pathlib.Path(root)
        self.out_w = int(out_w)
        self.out_h = int(out_h)
        self.train = bool(train)
        self.augment = self.train if augment is None else bool(augment)
        self.rng = random.Random(0xFACE if train else 0xFACF)
        identities = sorted([p for p in self.root.iterdir() if p.is_dir()])
        if not identities:
            raise RuntimeError(f"no identity folders under {self.root}")
        self.classes = [p.name for p in identities]
        self.class_to_idx = {name: i for i, name in enumerate(self.classes)}
        self.samples: list[tuple[pathlib.Path, int]] = []
        for identity in identities:
            files = sorted(
                p for p in identity.iterdir() if p.suffix.lower() in IMAGE_EXTS
            )
            if not files:
                continue
            if self.train:
                keep = files[: max(1, int(round(len(files) * 0.9)))]
            else:
                keep = files[max(1, int(round(len(files) * 0.9))) :]
                if not keep:
                    keep = files[-1:]
            idx = self.class_to_idx[identity.name]
            self.samples.extend((p, idx) for p in keep)
        if not self.samples:
            raise RuntimeError(f"no face images under {self.root}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        path, label = self.samples[index]
        with Image.open(path) as img:
            img = img.convert("RGB")
            if self.augment and self.rng.random() < 0.5:
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
            img = img.resize((self.out_w, self.out_h), Image.BILINEAR)
            image = _to_tensor(img)
            if self.augment:
                image = torch.clamp(image * self.rng.uniform(0.9, 1.1), 0.0, 1.0)
        return image, label


__all__ = ["CUBBirdDataset", "WFLWLand5Dataset", "WebFaceDataset"]
