#!/usr/bin/env python3
"""
train_people_skeleton.py -- Production People 10-point skeleton trainer (0x1F slot).

Unified canonical 10-class schema (matching qdata_animal.bin 30ch = 2*(5+10) heads)
shared across BOTH COCO-Keypoints 2017 and CelebA:
    0: left_eye        3: left_ear         6: right_shoulder   9: head_box
    1: right_eye       4: right_ear        7: left_elbow
    2: nose            5: left_shoulder    8: right_elbow

Designed specifically for Z8 tree-trunk peeking + 20 fps fast head sway:
* Multi-person COCO grouping (all people in an image encoded together + ~15%
  hard non-person COCO background negatives).
* Aggressive vertical bark-strip occlusion forcing one eye ``vis=0`` while
  keeping opposite eye + nose + shoulders ``vis=1``.
* Horizontal flip with left/right pair swap + random scale/crop + distant
  small-subject shrink + linear motion blur + defocus + ISO noise + backlight
  + YUV 4:2:0 -> BGR [0, 1].

Smoke test (2 CUDA steps):
    python training/skeleton_npu/scripts/train_people_skeleton.py --smoke --steps 2

Full RTX 5070 Ti training (auto-picks COCO 2017 once extracted on E:):
    python training/skeleton_npu/scripts/train_people_skeleton.py --dataset auto --epochs 25 --qat-epochs 6 --batch-size 32 --amp
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as C                            # noqa: E402
from yuv420_augment import (                   # noqa: E402
    augment_sample,
    bark_strip_occlusion,
    random_horizontal_flip,
    random_scale_crop_shift,
    to_np2k_input,
)

# COCO-17 -> our 9 anatomical keypoints (classes 0..8); class 9 = head_box
# COCO-17: 0=nose, 1=l_eye, 2=r_eye, 3=l_ear, 4=r_ear, 5=l_sho, 6=r_sho, 7=l_elb, 8=r_elb
COCO_TO_CANON = (1, 2, 0, 3, 4, 5, 6, 7, 8)


def _derive_head_box(kps9: np.ndarray, vis9: np.ndarray,
                     person_bbox: Optional[Tuple[float, float, float, float]] = None
                     ) -> Tuple[float, float, float, float]:
    """Synthesize a clean ``[x, y, w, h]`` head box from face keypoints (0..4)
    or fallback to the upper 28% of the person bounding box."""
    face_pts = [kps9[j] for j in range(5) if vis9[j] > 0.5]
    if len(face_pts) >= 2:
        arr = np.asarray(face_pts, dtype=np.float64)
        xmin, ymin = float(arr[:, 0].min()), float(arr[:, 1].min())
        xmax, ymax = float(arr[:, 0].max()), float(arr[:, 1].max())
        cx, cy = (xmin + xmax) * 0.5, (ymin + ymax) * 0.5
        span = max(xmax - xmin, ymax - ymin)
        if vis9[0] > 0.5 and vis9[1] > 0.5:
            eye_d = float(np.linalg.norm(kps9[1] - kps9[0]))
            span = max(span, eye_d * 2.4)
        side = max(span * 1.45, 16.0)
        return (cx - side * 0.5, cy - side * 0.5, side, side)
    if len(face_pts) == 1 and person_bbox is not None:
        px, py, pw, ph = person_bbox
        side = max(min(pw, ph * 0.30), 16.0)
        cx, cy = float(face_pts[0][0]), float(face_pts[0][1])
        return (cx - side * 0.5, cy - side * 0.5, side, side)
    if person_bbox is not None:
        px, py, pw, ph = person_bbox
        side = max(min(pw * 0.65, ph * 0.28), 14.0)
        cx = px + pw * 0.5
        cy = py + side * 0.55
        return (cx - side * 0.5, cy - side * 0.5, side, side)
    return (0.0, 0.0, 0.0, 0.0)


def _encode_people_instances(
    kps_m: np.ndarray,
    vis_m: np.ndarray,
    hboxes: np.ndarray,
    spec: C.p2q.VariantSpec,
    W: int,
    H: int,
    soft: float = 1.0,
) -> Dict[str, torch.Tensor]:
    """Encode N people (each with 9 keypoints + 1 head_box) into stock grids."""
    items: List[Tuple[int, float, float, float, float, float]] = []
    n_inst = kps_m.shape[0]
    for inst in range(n_inst):
        hb_w, hb_h = float(hboxes[inst, 2]), float(hboxes[inst, 3])
        scale = float(np.clip(math.sqrt(max(hb_w * hb_h, 196.0)) / 52.0, 0.55, 1.45)) if (hb_w > 4 and hb_h > 4) else 1.0
        for j in range(9):
            if vis_m[inst, j] > 0.5:
                sz = float(np.clip(C.PEOPLE_KP_SIZES[j] * scale, 7.0, 64.0))
                items.append((j, float(kps_m[inst, j, 0]), float(kps_m[inst, j, 1]), sz, sz, soft))
        if hb_w >= 8.0 and hb_h >= 8.0:
            items.append((9, float(hboxes[inst, 0] + hb_w * 0.5),
                          float(hboxes[inst, 1] + hb_h * 0.5), hb_w, hb_h, soft))
    return C.build_box_targets(items, spec, img_w=W, img_h=H)


# --------------------------------------------------------------------------
# COCO-Keypoints 2017 (grouped by image_id, multi-person + hard negatives)
# --------------------------------------------------------------------------
class COCOPeopleDataset(torch.utils.data.Dataset):
    """Multi-person COCO-Keypoints 2017 dataset with hard non-person negatives."""

    def __init__(self, root: Path = C.COCO_DIR, split: str = "train",
                 spec: Optional[object] = None,
                 size: Tuple[int, int] = (384, 256),
                 augment: bool = True, max_samples: Optional[int] = None,
                 neg_prob: float = 0.15, seed: int = 0):
        self.root = Path(root)
        self.split = split
        self.spec = spec or C.p2q.VARIANTS["people_0x1f"]
        self.size = size
        self.augment = augment
        self.seed = seed
        self.epoch = 0

        ann = self.root / "annotations" / f"person_keypoints_{split}2017.json"
        img_dir = self.root / "images" / f"{split}2017"
        if not ann.exists():
            raise FileNotFoundError(ann)
        if not img_dir.is_dir():
            raise FileNotFoundError(img_dir)

        with open(ann, "r", encoding="utf-8") as f:
            data = json.load(f)
        images = {im["id"]: im for im in data["images"]}
        by_img: Dict[int, List[dict]] = defaultdict(list)
        for a in data["annotations"]:
            if a.get("iscrowd", 0):
                continue
            if a.get("num_keypoints", 0) < 3:
                continue
            by_img[a["image_id"]].append(a)

        self.items: List[Tuple[Path, int, int, np.ndarray, np.ndarray, np.ndarray]] = []
        self.neg_paths: List[Path] = []
        for im_id in sorted(images):
            im = images[im_id]
            p = img_dir / im["file_name"]
            if not p.exists():
                continue
            anns = by_img.get(im_id)
            if not anns:
                if split == "train":
                    self.neg_paths.append(p)
                continue
            kps_list = []
            vis_list = []
            hb_list = []
            for a in anns:
                kp17 = np.asarray(a["keypoints"], dtype=np.float64).reshape(17, 3)
                sel = kp17[list(COCO_TO_CANON)]
                k9 = sel[:, :2].copy()
                v9 = (sel[:, 2] > 0).astype(np.float64)
                # Keep only people who have at least 2 upper-body/face points
                if v9.sum() < 2:
                    continue
                pb = tuple(float(v) for v in a.get("bbox", (0, 0, 0, 0)))
                hb = _derive_head_box(k9, v9, pb if pb[2] > 2 and pb[3] > 2 else None)
                kps_list.append(k9)
                vis_list.append(v9)
                hb_list.append(hb)
            if kps_list:
                self.items.append((
                    p, int(im.get("width", 640)), int(im.get("height", 480)),
                    np.stack(kps_list, axis=0),
                    np.stack(vis_list, axis=0),
                    np.asarray(hb_list, dtype=np.float64),
                ))
        if max_samples is not None:
            if split != "train" and len(self.items) > max_samples:
                stride = max(1, len(self.items) // max_samples)
                self.items = self.items[::stride][:max_samples]
            else:
                self.items = self.items[:max_samples]
        self.neg_prob = neg_prob if (split == "train" and self.neg_paths) else 0.0
        if not self.items:
            raise RuntimeError(f"no COCO {split} keypoint samples under {self.root}")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        from PIL import Image
        rng = np.random.default_rng(self.seed * 100057 + self.epoch * 999979 + idx)
        W, H = self.size
        use_neg = bool(self.neg_paths) and rng.random() < self.neg_prob
        if use_neg:
            p = self.neg_paths[int(rng.integers(0, len(self.neg_paths)))]
            with Image.open(p) as im:
                img = np.asarray(im.convert("RGB").resize((W, H), Image.BILINEAR), dtype=np.uint8)
            kps_m = np.zeros((0, 9, 2), dtype=np.float64)
            vis_m = np.zeros((0, 9), dtype=np.float64)
            hboxes = np.zeros((0, 4), dtype=np.float64)
            if self.augment:
                img, _, _, _ = augment_sample(img, np.zeros((1, 2)), np.zeros(1), rng=rng, enable_bark=False)
        else:
            path, ow, oh, kps0, vis0, hb0 = self.items[idx]
            with Image.open(path) as im:
                im = im.convert("RGB")
                ow, oh = im.size
                if not self.augment:
                    im = im.resize((W, H), Image.BILINEAR)
                img = np.asarray(im, dtype=np.uint8)
            kps_m = kps0.copy()
            vis_m = vis0.copy()
            hboxes = hb0.copy()
            if self.augment:
                img, kps_m, vis_m, hboxes, _ = random_scale_crop_shift(
                    img, kps_m, vis_m, hboxes, out_size=(W, H),
                    scale_range=(0.75, 1.25), distant_prob=0.25,
                    distant_scale=(0.35, 0.72), rng=rng)
                img, kps_m, vis_m, hboxes, _ = random_horizontal_flip(
                    img, kps_m, vis_m, hboxes, flip_pairs=C.PEOPLE_FLIP_PAIRS, rng=rng, p=0.5)
                force = (0 if rng.random() < 0.5 else 1) if rng.random() < 0.55 else None
                img, kps_m, vis_m, _ = augment_sample(
                    img, kps_m, vis_m, rng=rng, enable_bark=True, bark_prob=0.65,
                    protect=(2, 5, 6), force_occlude=force)
            else:
                sx, sy = W / max(float(ow), 1.0), H / max(float(oh), 1.0)
                kps_m[..., 0] *= sx
                kps_m[..., 1] *= sy
                hboxes[:, 0] *= sx
                hboxes[:, 1] *= sy
                hboxes[:, 2] *= sx
                hboxes[:, 3] *= sy

        x = to_np2k_input(img)
        t = _encode_people_instances(kps_m, vis_m, hboxes, self.spec, W, H, soft=1.0)
        paf1 = C.build_paf_multi(kps_m, vis_m, C.PEOPLE_LIMBS, 10, 16, 24, 16.0)
        paf2 = C.build_paf_multi(kps_m, vis_m, C.PEOPLE_LIMBS, 10, 8, 12, 32.0)

        # Primary instance (largest head box) for scalar validation metrics
        k_eval = np.zeros((9, 2), dtype=np.float32)
        v_eval = np.zeros(9, dtype=np.float32)
        hb_eval = np.zeros(4, dtype=np.float32)
        if kps_m.shape[0] > 0:
            best_i = int(np.argmax(hboxes[:, 2] * hboxes[:, 3]))
            k_eval = kps_m[best_i].astype(np.float32)
            v_eval = vis_m[best_i].astype(np.float32)
            hb_eval = hboxes[best_i].astype(np.float32)

        return {
            "image": torch.from_numpy(x),
            "t1": t["t1"], "t2": t["t2"],
            "paf1": paf1, "paf2": paf2,
            "kps": torch.from_numpy(k_eval),
            "vis": torch.from_numpy(v_eval),
            "head_box": torch.from_numpy(hb_eval),
        }


# --------------------------------------------------------------------------
# CelebA (mapped to exact same 10-class schema: 0..6 + 9:head_box, 7..8 vis=0)
# --------------------------------------------------------------------------
def _read_celeba_lists(root: Path):
    bbox: Dict[str, tuple] = {}
    with open(root / "annotations" / "list_bbox_celeba.txt", "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i < 2:
                continue
            t = line.split()
            if len(t) >= 5:
                try:
                    bbox[t[0]] = tuple(int(v) for v in t[1:5])
                except ValueError:
                    pass
    part: Dict[str, int] = {}
    with open(root / "annotations" / "list_eval_partition.txt", "r", encoding="utf-8") as f:
        for line in f:
            t = line.split()
            if len(t) >= 2:
                try:
                    part[t[0]] = int(t[1])
                except ValueError:
                    pass
    landmarks: List[Tuple[str, List[float]]] = []
    with open(root / "annotations" / "list_landmarks_celeba.txt", "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i < 2:
                continue
            t = line.split()
            if len(t) >= 11:
                try:
                    landmarks.append((t[0], [float(v) for v in t[1:11]]))
                except ValueError:
                    pass
    return bbox, part, landmarks


def _celeba_to_canonical(lm: Sequence[float], bbox: Optional[tuple]):
    le = np.array(lm[0:2], dtype=np.float64)
    re = np.array(lm[2:4], dtype=np.float64)
    no = np.array(lm[4:6], dtype=np.float64)
    if bbox is not None:
        bx, by, bw, bh = [float(v) for v in bbox]
        lear = np.array([bx, no[1]])
        rear = np.array([bx + bw, no[1]])
        lsh = np.array([bx + 0.15 * bw, by + bh + 0.35 * bh])
        rsh = np.array([bx + 0.85 * bw, by + bh + 0.35 * bh])
        hb = np.array([bx, by, bw, bh], dtype=np.float64)
    else:
        w = float(np.linalg.norm(re - le)) + 1.0
        lear = le + np.array([-0.8 * w, 0.0])
        rear = re + np.array([0.8 * w, 0.0])
        lsh = no + np.array([-2.2 * w, 3.8 * w])
        rsh = no + np.array([2.2 * w, 3.8 * w])
        hb = np.array([no[0] - 1.5 * w, no[1] - 1.5 * w, 3.0 * w, 3.2 * w], dtype=np.float64)
    zero = np.zeros(2, dtype=np.float64)
    k9 = np.stack([le, re, no, lear, rear, lsh, rsh, zero, zero], axis=0)
    v9 = np.array([1, 1, 1, 1, 1, 1, 1, 0, 0], dtype=np.float64)
    return k9, v9, hb


class CelebAPeopleDataset(torch.utils.data.Dataset):
    """CelebA mapped to the canonical 10-class People Skeleton schema."""

    def __init__(self, root: Path = C.CELEBA_DIR, split: str = "train",
                 spec: Optional[object] = None,
                 size: Tuple[int, int] = (384, 256),
                 augment: bool = True, max_samples: Optional[int] = None,
                 seed: int = 0):
        self.root = Path(root)
        self.spec = spec or C.p2q.VARIANTS["people_0x1f"]
        self.size = size
        self.augment = augment
        self.seed = seed
        self.epoch = 0
        bbox, part, landmarks = _read_celeba_lists(self.root)
        want_parts = {0} if split == "train" else {1, 2}
        self.items = []
        for name, lm in landmarks:
            if max_samples is not None and len(self.items) >= max_samples:
                break
            if part.get(name, 0) not in want_parts:
                continue
            p = None
            for s in (("train", "val", "test") if split == "train" else ("val", "test", "train")):
                q = self.root / "original" / s / name
                if q.exists():
                    p = q
                    break
            if p is None:
                continue
            k9, v9, hb = _celeba_to_canonical(lm, bbox.get(name))
            self.items.append((name, p, k9, v9, hb))
        if not self.items:
            raise RuntimeError(f"no CelebA {split} samples under {self.root}")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        from PIL import Image
        rng = np.random.default_rng(self.seed * 100019 + self.epoch * 999961 + idx)
        W, H = self.size
        _, path, k9, v9, hb0 = self.items[idx]
        with Image.open(path) as im:
            im = im.convert("RGB")
            ow, oh = im.size
            if not self.augment:
                im = im.resize((W, H), Image.BILINEAR)
            img = np.asarray(im, dtype=np.uint8)
        kps_m = k9[None, ...].copy()
        vis_m = v9[None, ...].copy()
        hboxes = hb0[None, ...].copy()

        if self.augment:
            img, kps_m, vis_m, hboxes, _ = random_scale_crop_shift(
                img, kps_m, vis_m, hboxes, out_size=(W, H),
                scale_range=(0.75, 1.25), distant_prob=0.25,
                distant_scale=(0.35, 0.70), rng=rng)
            img, kps_m, vis_m, hboxes, _ = random_horizontal_flip(
                img, kps_m, vis_m, hboxes, flip_pairs=C.PEOPLE_FLIP_PAIRS, rng=rng, p=0.5)
            force = (0 if rng.random() < 0.5 else 1) if rng.random() < 0.55 else None
            img, kps_m, vis_m, _ = augment_sample(
                img, kps_m, vis_m, rng=rng, enable_bark=True, bark_prob=0.65,
                protect=(2, 5, 6), force_occlude=force)
        else:
            sx, sy = W / max(float(ow), 1.0), H / max(float(oh), 1.0)
            kps_m[..., 0] *= sx
            kps_m[..., 1] *= sy
            hboxes[:, 0] *= sx
            hboxes[:, 1] *= sy
            hboxes[:, 2] *= sx
            hboxes[:, 3] *= sy

        x = to_np2k_input(img)
        t = _encode_people_instances(kps_m, vis_m, hboxes, self.spec, W, H, soft=1.0)
        paf1 = C.build_paf_multi(kps_m, vis_m, C.PEOPLE_LIMBS, 10, 16, 24, 16.0)
        paf2 = C.build_paf_multi(kps_m, vis_m, C.PEOPLE_LIMBS, 10, 8, 12, 32.0)
        return {
            "image": torch.from_numpy(x),
            "t1": t["t1"], "t2": t["t2"],
            "paf1": paf1, "paf2": paf2,
            "kps": torch.from_numpy(kps_m[0].astype(np.float32)),
            "vis": torch.from_numpy(vis_m[0].astype(np.float32)),
            "head_box": torch.from_numpy(hboxes[0].astype(np.float32)),
        }


def build_people_datasets(args, smoke: bool):
    maxn_tr = 6 if smoke else args.max_samples
    maxn_va = 4 if smoke else args.val_samples
    coco_root = C.WORKSPACE / "datasets" / "coco2017"
    if not (coco_root / "annotations" / "person_keypoints_train2017.json").exists():
        coco_root = C.COCO_DIR
    coco_ready = ((coco_root / "annotations" / "person_keypoints_train2017.json").exists() and
                  (coco_root / "images" / "train2017").is_dir() and
                  any((coco_root / "images" / "train2017").glob("*.jpg")))

    mode = args.dataset
    if mode == "auto":
        mode = "coco" if (coco_ready and not smoke) else "celeba"

    if mode == "coco":
        tr = COCOPeopleDataset(root=coco_root, split="train", augment=True,
                               max_samples=maxn_tr, seed=args.seed)
        va = COCOPeopleDataset(root=coco_root, split="val", augment=False,
                               max_samples=maxn_va, seed=args.seed)
        print(f"[data] COCO train={len(tr)} hard_neg={len(tr.neg_paths)} val={len(va)}", flush=True)
        return tr, va
    if mode == "joint" and coco_ready:
        tr_coco = COCOPeopleDataset(root=coco_root, split="train", augment=True,
                                    max_samples=maxn_tr, seed=args.seed)
        tr_cel = CelebAPeopleDataset(split="train", augment=True,
                                     max_samples=(len(tr_coco) // 4), seed=args.seed)
        tr = torch.utils.data.ConcatDataset([tr_coco, tr_cel])
        va = COCOPeopleDataset(root=coco_root, split="val", augment=False,
                               max_samples=maxn_va, seed=args.seed)
        print(f"[data] JOINT COCO={len(tr_coco)} + CelebA={len(tr_cel)} val(COCO)={len(va)}", flush=True)
        return tr, va

    tr = CelebAPeopleDataset(split="train", augment=True, max_samples=maxn_tr, seed=args.seed)
    va = CelebAPeopleDataset(split="val", augment=False, max_samples=maxn_va, seed=args.seed)
    print(f"[data] CelebA train={len(tr)} val={len(va)}", flush=True)
    return tr, va


# --------------------------------------------------------------------------
# validation
# --------------------------------------------------------------------------
@torch.no_grad()
def evaluate_people(model: torch.nn.Module, val_loader, device: torch.device,
                    conf_thr: float = 0.25) -> Dict[str, Any]:
    model.eval()
    spec = C.p2q.VARIANTS["people_0x1f"]
    n_total = 0
    val_loss = 0.0
    n_batches = 0
    kp_hits = np.zeros(9, dtype=np.int64)
    kp_vis = np.zeros(9, dtype=np.int64)
    eye_errs: List[float] = []
    eye_hits = 0
    eye_total = 0
    head_hits = 0
    head_total = 0
    head_ious: List[float] = []

    for batch in val_loader:
        imgs = batch["image"].to(device, non_blocking=True)
        out = model(imgs)
        t_dev = {k: batch[k].to(device, non_blocking=True) for k in ("t1", "t2", "paf1", "paf2")}
        loss, _ = C.compute_loss(out, t_dev, spec.n_classes, paf_weight=0.5)
        val_loss += float(loss.item())
        n_batches += 1

        h1_np = out["head1"].float().cpu().numpy()
        h2_np = out["head2"].float().cpu().numpy()
        kps_np = batch["kps"].numpy()
        vis_np = batch["vis"].numpy()
        hb_np = batch["head_box"].numpy()

        for b in range(imgs.shape[0]):
            n_total += 1
            dets = C.decode_skeleton_boxes(h1_np[b], h2_np[b], spec, conf_thr=conf_thr)
            for j in range(9):
                if vis_np[b, j] > 0.5:
                    kp_vis[j] += 1
                    gx, gy = float(kps_np[b, j, 0]), float(kps_np[b, j, 1])
                    if dets[j]:
                        best = min(math.hypot(d[1] - gx, d[2] - gy) for d in dets[j][:3])
                        if best < 15.0:
                            kp_hits[j] += 1
            vis_eyes = [(float(kps_np[b, j, 0]), float(kps_np[b, j, 1]))
                        for j in (0, 1) if vis_np[b, j] > 0.5]
            if vis_eyes:
                eye_total += 1
                eye_dets = sorted(dets[0] + dets[1], key=lambda x: x[0], reverse=True)
                if eye_dets:
                    best_err = min(math.hypot(d[1] - ex, d[2] - ey)
                                   for d in eye_dets[:2] for ex, ey in vis_eyes)
                    if best_err < 15.0:
                        eye_hits += 1
                        eye_errs.append(best_err)
            hx, hy, hw, hh = [float(v) for v in hb_np[b]]
            if hw > 4.0 and hh > 4.0:
                head_total += 1
                gt = (hx + hw * 0.5, hy + hh * 0.5, hw, hh)
                best_iou = max((C.box_iou_cxcywh(d[1:], gt) for d in dets[9][:3]), default=0.0)
                head_ious.append(best_iou)
                if best_iou >= 0.50:
                    head_hits += 1

    kp_rec = {C.PEOPLE_CLASSES[j]: round(float(kp_hits[j]) / max(int(kp_vis[j]), 1), 4)
              for j in range(9)}
    mean_kp_rec = float(kp_hits.sum()) / max(int(kp_vis.sum()), 1)
    eye_rec = float(eye_hits) / max(eye_total, 1)
    head_rec = float(head_hits) / max(head_total, 1)
    eye_med = float(np.median(eye_errs)) if eye_errs else 999.0
    score = 0.50 * eye_rec + 0.25 * head_rec + 0.25 * mean_kp_rec
    return {
        "n": n_total,
        "val_loss": round(val_loss / max(n_batches, 1), 5),
        "eye_recall_15px": round(eye_rec, 4),
        "eye_med_px": round(eye_med, 2),
        "head_recall_iou50": round(head_rec, 4),
        "head_mean_iou": round(float(np.mean(head_ious)) if head_ious else 0.0, 4),
        "kp_recall_15px": round(mean_kp_rec, 4),
        "per_kp": kp_rec,
        "score": round(score, 4),
    }


def _set_ds_epoch(ds, ep: int) -> None:
    if hasattr(ds, "epoch"):
        ds.epoch = ep
    if hasattr(ds, "datasets"):
        for sub in ds.datasets:
            _set_ds_epoch(sub, ep)


def _run_epoch(model, loader, opt, device, paf_weight: float, use_amp: bool,
               max_steps: Optional[int] = None) -> Tuple[float, Dict[str, float]]:
    model.train()
    amp_dtype = torch.bfloat16 if (use_amp and device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    use_scaler = use_amp and device.type == "cuda" and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    tot_loss = 0.0
    n_steps = 0
    last_parts: Dict[str, float] = {}
    for batch in loader:
        imgs = batch["image"].to(device, non_blocking=True)
        tgts = {k: batch[k].to(device, non_blocking=True) for k in ("t1", "t2", "paf1", "paf2")}
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=(use_amp and device.type == "cuda"), dtype=amp_dtype):
            out = model(imgs)
            loss, parts = C.compute_loss(out, tgts, model.spec.n_classes, paf_weight=paf_weight)
        if use_scaler:
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        tot_loss += float(loss.detach())
        last_parts = parts
        n_steps += 1
        if max_steps is not None and n_steps >= max_steps:
            break
    return tot_loss / max(n_steps, 1), last_parts


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--qat-epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--val-samples", type=int, default=300)
    ap.add_argument("--dataset", choices=("auto", "coco", "celeba", "joint"), default="auto")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--no-init-backbone", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    C.set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    if args.smoke and device.type != "cuda":
        raise SystemExit("smoke test requires CUDA (RTX 5070 Ti)")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        print(f"[cuda] {torch.cuda.get_device_name(0)} cap={torch.cuda.get_device_capability(0)} torch={torch.__version__}", flush=True)

    train_ds, val_ds = build_people_datasets(args, args.smoke)
    bs = 2 if args.smoke else args.batch_size
    nw = 0 if args.smoke else args.num_workers
    train_loader = C.make_loader(train_ds, batch_size=bs, shuffle=True, num_workers=nw, drop_last=(not args.smoke))
    val_loader = C.make_loader(val_ds, batch_size=bs, shuffle=False, num_workers=0, drop_last=False)

    model = C.p2q.Z8SkeletonNet("people_0x1f", use_paf_aux=True)
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(ck["model"], strict=False)
        print(f"[resume] loaded {args.resume}", flush=True)
    elif not args.no_init_backbone:
        bi = C.init_backbone_from_stock(model, "people_0x1f")
        print(f"[init] loaded {bi['n_trunk']} stock trunk layers from {bi['stock_path']}", flush=True)
    model = model.to(device)
    print(f"[model] people_0x1f params={model.n_parameters():,} exportable={model.exportable_parameters():,}", flush=True)

    C.RUN_DIR.mkdir(parents=True, exist_ok=True)
    best_fp32_path = C.RUN_DIR / ("people_smoke.pt" if args.smoke else "people_best.pt")
    best_qat_path = C.RUN_DIR / ("people_smoke_qat.pt" if args.smoke else "people_qat_best.pt")

    t_start = time.time()
    best_metrics: Dict[str, Any] = {}

    if args.smoke:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        n1 = max(1, args.steps - 1)
        n2 = max(1, args.steps - n1)
        loss1, p1 = _run_epoch(model, train_loader, opt, device, 0.5, False, max_steps=n1)
        print(f"  [stage1] loss={loss1:.5f} parts={ {k: round(v, 4) for k, v in p1.items()} }", flush=True)
        n_conv = C.convert_to_qat(model)
        opt_qat = torch.optim.AdamW(model.parameters(), lr=args.lr * 0.25, weight_decay=1e-4)
        loss2, p2 = _run_epoch(model, train_loader, opt_qat, device, 0.5, False, max_steps=n2)
        print(f"  [stage2-qat({n_conv})] loss={loss2:.5f} parts={ {k: round(v, 4) for k, v in p2.items()} }", flush=True)
        best_metrics = evaluate_people(model, val_loader, device, conf_thr=0.20)
        torch.save({"model": model.state_dict(), "variant": "people_0x1f", "metrics": best_metrics}, best_qat_path)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs), eta_min=args.lr * 0.02)
        best_score = -1.0
        print(f"[stage1] FP32 + PAF aux, {args.epochs} epochs, bs={bs}, amp={args.amp}", flush=True)
        for ep in range(1, args.epochs + 1):
            _set_ds_epoch(train_ds, ep)
            if ep <= 2:
                for pg in opt.param_groups:
                    pg["lr"] = args.lr * (ep / 2.0)
            t0 = time.time()
            loss_ep, parts = _run_epoch(model, train_loader, opt, device, 0.5, args.amp)
            if ep >= 2:
                sched.step()
            cur_lr = opt.param_groups[0]["lr"]
            print(f"  [s1 ep {ep:02d}/{args.epochs}] loss={loss_ep:.4f} lr={cur_lr:.2e} "
                  f"h1={parts.get('head1_obj',0):.3f}/{parts.get('head1_cls',0):.3f}/{parts.get('head1_box',0):.3f} "
                  f"({time.time()-t0:.1f}s)", flush=True)
            if ep % args.eval_every == 0 or ep == args.epochs:
                vm = evaluate_people(model, val_loader, device, conf_thr=0.25)
                print(f"    [val] score={vm['score']:.4f} eye={vm['eye_recall_15px']*100:.1f}% "
                      f"(med={vm['eye_med_px']:.2f}px) head@0.5={vm['head_recall_iou50']*100:.1f}% "
                      f"(mIoU={vm['head_mean_iou']:.3f}) kp={vm['kp_recall_15px']*100:.1f}%", flush=True)
                if vm["score"] >= best_score:
                    best_score = vm["score"]
                    best_metrics = vm
                    torch.save({"model": model.state_dict(), "variant": "people_0x1f",
                                "epoch": ep, "metrics": vm}, best_fp32_path)
                    print(f"    [save] new best FP32 -> {best_fp32_path} (score={best_score:.4f})", flush=True)

        if best_fp32_path.exists():
            ck = torch.load(best_fp32_path, map_location=device)
            model.load_state_dict(ck["model"])
            print(f"[stage2] loaded best FP32 checkpoint (score={best_score:.4f})", flush=True)

        n_conv = C.convert_to_qat(model)
        qat_lr = args.lr * 0.2
        opt_qat = torch.optim.AdamW(model.parameters(), lr=qat_lr, weight_decay=1e-4)
        sched_qat = torch.optim.lr_scheduler.CosineAnnealingLR(opt_qat, T_max=max(1, args.qat_epochs), eta_min=qat_lr * 0.05)
        best_qat_score = -1.0
        print(f"[stage2] INT16 QAT ({n_conv} convs), {args.qat_epochs} epochs, lr={qat_lr:.2e}", flush=True)
        for ep in range(1, args.qat_epochs + 1):
            _set_ds_epoch(train_ds, args.epochs + ep)
            t0 = time.time()
            loss_ep, parts = _run_epoch(model, train_loader, opt_qat, device, 0.3, False)
            sched_qat.step()
            print(f"  [qat ep {ep:02d}/{args.qat_epochs}] loss={loss_ep:.4f} lr={opt_qat.param_groups[0]['lr']:.2e} "
                  f"({time.time()-t0:.1f}s)", flush=True)
            if ep % max(1, min(args.eval_every, 2)) == 0 or ep == args.qat_epochs:
                vm = evaluate_people(model, val_loader, device, conf_thr=0.25)
                print(f"    [val-qat] score={vm['score']:.4f} eye={vm['eye_recall_15px']*100:.1f}% "
                      f"(med={vm['eye_med_px']:.2f}px) head@0.5={vm['head_recall_iou50']*100:.1f}% "
                      f"(mIoU={vm['head_mean_iou']:.3f}) kp={vm['kp_recall_15px']*100:.1f}%", flush=True)
                if vm["score"] >= best_qat_score:
                    best_qat_score = vm["score"]
                    best_metrics = vm
                    torch.save({"model": model.state_dict(), "variant": "people_0x1f",
                                "epoch": ep, "metrics": vm}, best_qat_path)
                    print(f"    [save] new best QAT -> {best_qat_path} (score={best_qat_score:.4f})", flush=True)
        if best_qat_path.exists():
            ck = torch.load(best_qat_path, map_location=device)
            model.load_state_dict(ck["model"])

    n_cal = 2 if args.smoke else min(16, len(val_ds))
    calib = torch.stack([val_ds[i]["image"] for i in range(n_cal)], dim=0)

    out = Path(args.out) if args.out else (
        C.SMOKE_EXPORT_DIR / "people_skeleton_0x1f.bin" if args.smoke
        else C.EXPORT_DIR / "people_skeleton_0x1f.bin")
    info = C.export_and_verify(model, "people_0x1f", out, [calib], metrics=best_metrics)
    print(f"[done] elapsed={time.time()-t_start:.1f}s export={info['path']} "
          f"size={info['size']:,} B checks={info['checks']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
