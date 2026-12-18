#!/usr/bin/env python3
"""
train_people_skeleton_v2.py -- People 10-point skeleton trainer v2 (0x1F slot).

Differences vs train_people_skeleton.py (v1 is NOT modified; all outputs are v2-named):
* Leak-free pure non-person hard negatives: COCO images with NO person annotation in
  instances_*.json (so people with 0 labeled keypoints never become negatives) plus
  held-out-disjoint CUB background (nature/trees) images.
* Back-view / profile people kept (no num_keypoints filter) with synthesized head_box
  and 2x oversampling of hard-pose images.
* compute_loss_v2: balanced focal objectness, joint ELF3 score (obj*cls) hard-negative
  suppression with top-K OHEM, background cls floor, GIoU box loss, range regularizer.
* FP-aware validation / model selection (positives + COCO negatives + tree negatives).

Smoke test:
    python training/skeleton_npu/scripts/train_people_skeleton_v2.py --smoke --steps 2
Full:
    python training/skeleton_npu/scripts/train_people_skeleton_v2.py --epochs 20 --qat-epochs 6 --batch-size 32 --amp
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as C                            # noqa: E402
from yuv420_augment import (                   # noqa: E402
    augment_sample,
    bark_strip_occlusion,
    random_horizontal_flip,
    random_scale_crop_shift,
    to_np2k_input,
)
from yuv420_augment import BT601                # noqa: E402

BT601_F32 = BT601.astype(np.float32)
BT601_INV_F32 = np.linalg.inv(BT601).astype(np.float32)


def _fast_to_np2k_input(rgb: np.ndarray) -> np.ndarray:
    """Vectorized float32 equivalent of ``to_np2k_input`` (BT.601 limited, 4:2:0)."""
    if rgb.dtype != np.uint8:
        return to_np2k_input(rgb)
    h, w, _ = rgb.shape
    a = rgb.astype(np.float32) * np.float32(1.0 / 255.0)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    m = BT601_F32
    y = m[0, 0] * r + m[0, 1] * g + m[0, 2] * b
    u = m[1, 0] * r + m[1, 1] * g + m[1, 2] * b + np.float32(0.5)
    v = m[2, 0] * r + m[2, 1] * g + m[2, 2] * b + np.float32(0.5)

    def down(p: np.ndarray) -> np.ndarray:
        ph, pw = h % 2, w % 2
        if ph or pw:
            p = np.pad(p, ((0, ph), (0, pw)), mode="edge")
        hh, ww = p.shape
        return p.reshape(hh // 2, 2, ww // 2, 2).mean(axis=(1, 3), dtype=np.float32)

    def q(p: np.ndarray, scale: float) -> np.ndarray:
        p = np.float32(16.0) + np.float32(scale) * np.clip(p, 0.0, 1.0)
        return np.clip(np.rint(p), 0, 255)

    yq = q(y, 219.0)
    uq = q(down(u), 224.0)
    vq = q(down(v), 224.0)
    yf = (yq - np.float32(16.0)) / np.float32(219.0)
    uf = np.repeat(np.repeat((uq - np.float32(16.0)) / np.float32(224.0) - np.float32(0.5), 2, 0), 2, 1)[:h, :w]
    vf = np.repeat(np.repeat((vq - np.float32(16.0)) / np.float32(224.0) - np.float32(0.5), 2, 0), 2, 1)[:h, :w]
    inv = BT601_INV_F32
    out = np.empty((3, h, w), dtype=np.float32)
    for o, c in ((0, 2), (1, 1), (2, 0)):   # BGR order
        out[o] = inv[c, 0] * yf + inv[c, 1] * uf + inv[c, 2] * vf
    np.clip(out, 0.0, 1.0, out=out)
    return out

# COCO-17 -> our 9 anatomical keypoints (classes 0..8); class 9 = head_box
COCO_TO_CANON = (1, 2, 0, 3, 4, 5, 6, 7, 8)
DEFAULT_COCO_ROOT = C.WORKSPACE / "datasets" / "coco2017"
N_CUB_VAL = 300


# --------------------------------------------------------------------------
# head box synthesis
# --------------------------------------------------------------------------
def _derive_head_box(kps9: np.ndarray, vis9: np.ndarray,
                     person_bbox: Optional[Tuple[float, float, float, float]] = None,
                     img_w: Optional[float] = None,
                     img_h: Optional[float] = None,
                     ) -> Tuple[float, float, float, float]:
    """Synthesize ``[x, y, w, h]`` head box from face keypoints (0..4), from
    shoulders + person bbox on pure back-view people, or from the person bbox."""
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
    if len(face_pts) == 0 and vis9[5] > 0.5 and vis9[6] > 0.5:
        # pure back-view: upper-head synthesis from both shoulders (+ person bbox)
        sx5, sy5 = float(kps9[5][0]), float(kps9[5][1])
        sx6, sy6 = float(kps9[6][0]), float(kps9[6][1])
        if person_bbox is not None:
            _, _, pw, ph = person_bbox
            bbox_side = min(pw * 0.60, ph * 0.26)
        else:
            bbox_side = 0.0
        cx = (sx5 + sx6) * 0.5
        side = max(0.75 * abs(sx5 - sx6), bbox_side, 14.0)
        cy = min(sy5, sy6) - 0.42 * side
        x0, y0 = cx - side * 0.5, cy - side * 0.5
        if img_w is not None and img_h is not None:
            side = min(side, float(img_w), float(img_h))
            x0 = float(np.clip(x0, 0.0, max(float(img_w) - side, 0.0)))
            y0 = float(np.clip(y0, 0.0, max(float(img_h) - side, 0.0)))
        return (x0, y0, side, side)
    if person_bbox is not None:
        px, py, pw, ph = person_bbox
        side = max(min(pw * 0.65, ph * 0.28), 14.0)
        cx = px + pw * 0.5
        cy = py + side * 0.55
        return (cx - side * 0.5, cy - side * 0.5, side, side)
    return (0.0, 0.0, 0.0, 0.0)


def _is_hard_person(v9: np.ndarray) -> bool:
    """Back-view (0 visible eyes) or profile (1 visible eye) with visible shoulders/head."""
    n_eyes = int(v9[0] > 0.5) + int(v9[1] > 0.5)
    has_shoulder = bool(v9[5] > 0.5 or v9[6] > 0.5)
    has_head = bool(v9[2:5].sum() > 0.5)
    return n_eyes <= 1 and (has_shoulder or has_head)


def _encode_people_instances(
    kps_m: np.ndarray, vis_m: np.ndarray, hboxes: np.ndarray,
    spec: C.p2q.VariantSpec, W: int, H: int, soft: float = 1.0,
) -> Dict[str, torch.Tensor]:
    """Encode N people (each with 9 keypoints + 1 head_box) into stock grids."""
    items: List[Tuple[int, float, float, float, float, float]] = []
    for inst in range(kps_m.shape[0]):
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


def _even_subset(seq: Sequence[Any], n: int) -> List[Any]:
    """Deterministic evenly spaced subset of ``n`` items."""
    seq = list(seq)
    if n <= 0:
        return []
    if len(seq) <= n:
        return seq
    return [seq[int(i * len(seq) / n)] for i in range(n)]


# --------------------------------------------------------------------------
# datasets (top-level classes -> Windows spawn safe for num_workers > 0)
# --------------------------------------------------------------------------
class NegImageDataset(torch.utils.data.Dataset):
    """Plain (non-augmented) image list for FP evaluation / calibration."""

    def __init__(self, paths: Sequence[Path], size: Tuple[int, int] = (384, 256)):
        self.paths = [Path(p) for p in paths]
        self.size = size

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> Dict[str, Any]:
        from PIL import Image
        W, H = self.size
        with Image.open(self.paths[i]) as im:
            img = np.asarray(im.convert("RGB").resize((W, H), Image.BILINEAR), dtype=np.uint8)
        return {"image": torch.from_numpy(_fast_to_np2k_input(img))}


def _load_rgb(path: Path) -> np.ndarray:
    from PIL import Image
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


class COCOPeopleV2Dataset(torch.utils.data.Dataset):
    """Multi-person COCO dataset with back/profile people and pure non-person negatives."""

    def __init__(self, root: Path = DEFAULT_COCO_ROOT, split: str = "train",
                 spec: Optional[object] = None,
                 size: Tuple[int, int] = (384, 256),
                 augment: bool = True, max_samples: Optional[int] = None,
                 neg_coco_prob: float = 0.22, neg_tree_prob: float = 0.08,
                 seed: int = 0):
        self.root = Path(root)
        self.split = split
        self.spec = spec or C.p2q.VARIANTS["people_0x1f"]
        self.size = size
        self.augment = augment
        self.seed = seed
        self.epoch = 0

        ann_dir = self.root / "annotations"
        kp_json = ann_dir / f"person_keypoints_{split}2017.json"
        inst_json = ann_dir / f"instances_{split}2017.json"
        img_dir = self.root / "images" / f"{split}2017"
        for p in (kp_json, inst_json):
            if not p.exists():
                raise FileNotFoundError(p)
        if not img_dir.is_dir():
            raise FileNotFoundError(img_dir)
        existing = set(os.listdir(img_dir))

        # ---- instances: pure non-person image set (category 1 == person) ----
        with open(inst_json, "r", encoding="utf-8") as f:
            inst = json.load(f)
        person_img_ids = {a["image_id"] for a in inst["annotations"] if a["category_id"] == 1}
        inst_images = sorted(inst["images"], key=lambda im: im["id"])
        self.neg_coco_paths: List[Path] = [
            img_dir / im["file_name"] for im in inst_images
            if im["id"] not in person_img_ids and im["file_name"] in existing]
        del inst

        # ---- CUB background: deterministic disjoint train / val split ----
        cub_bg_all = C.image_paths(C.NEG_DIR / "cub_bg")
        self.cub_bg_val: List[Path] = list(cub_bg_all[-N_CUB_VAL:])
        self.cub_bg_train: List[Path] = list(cub_bg_all[:-N_CUB_VAL])
        assert not (set(self.cub_bg_train) & set(self.cub_bg_val)), "cub_bg train/val overlap"
        self.cub_bg_paths: List[Path] = self.cub_bg_train if split == "train" else self.cub_bg_val

        # ---- keypoints: keep back-view / profile / low-keypoint people ----
        with open(kp_json, "r", encoding="utf-8") as f:
            data = json.load(f)
        images = {im["id"]: im for im in data["images"]}
        by_img: Dict[int, List[dict]] = defaultdict(list)
        for a in data["annotations"]:
            if a.get("iscrowd", 0):
                continue
            by_img[a["image_id"]].append(a)

        self.items: List[Tuple[Path, int, int, np.ndarray, np.ndarray, np.ndarray]] = []
        self.hard: List[bool] = []
        for im_id in sorted(images):
            im = images[im_id]
            if im["file_name"] not in existing:
                continue
            anns = by_img.get(im_id)
            if not anns:
                continue
            iw, ih = int(im.get("width", 640)), int(im.get("height", 480))
            kps_list, vis_list, hb_list = [], [], []
            is_hard = False
            for a in anns:
                kp17 = np.asarray(a["keypoints"], dtype=np.float64).reshape(17, 3)
                sel = kp17[list(COCO_TO_CANON)]
                k9 = sel[:, :2].copy()
                v9 = (sel[:, 2] > 0).astype(np.float64)
                pb = tuple(float(v) for v in a.get("bbox", (0, 0, 0, 0)))
                if not (v9.sum() >= 1 or (pb[2] >= 18.0 and pb[3] >= 24.0)):
                    continue
                hb = _derive_head_box(k9, v9, pb if pb[2] > 2 and pb[3] > 2 else None, iw, ih)
                kps_list.append(k9)
                vis_list.append(v9)
                hb_list.append(hb)
                if _is_hard_person(v9):
                    is_hard = True
            if kps_list:
                self.items.append((
                    img_dir / im["file_name"], iw, ih,
                    np.stack(kps_list, axis=0),
                    np.stack(vis_list, axis=0),
                    np.asarray(hb_list, dtype=np.float64),
                ))
                self.hard.append(is_hard)
        del data, by_img
        if max_samples is not None:
            if split != "train" and len(self.items) > max_samples:
                stride = max(1, len(self.items) // max_samples)
                sel_idx = list(range(0, len(self.items), stride))[:max_samples]
            else:
                sel_idx = list(range(min(max_samples, len(self.items))))
            self.items = [self.items[i] for i in sel_idx]
            self.hard = [self.hard[i] for i in sel_idx]
        if not self.items:
            raise RuntimeError(f"no COCO {split} keypoint samples under {self.root}")

        # index list: hard-pose images duplicated once on train (2x oversampling)
        self.index: List[int] = list(range(len(self.items)))
        if split == "train" and augment:
            self.index += [i for i, h in enumerate(self.hard) if h]
        train_aug = (split == "train" and augment)
        self.neg_coco_prob = neg_coco_prob if (train_aug and self.neg_coco_paths) else 0.0
        self.neg_tree_prob = neg_tree_prob if (train_aug and self.cub_bg_paths) else 0.0
        print(f"[data:{split}] people_imgs={len(self.items)} hard_pose={sum(self.hard)} "
              f"index={len(self.index)} neg_coco={len(self.neg_coco_paths)} "
              f"cub_bg(train/val)={len(self.cub_bg_train)}/{len(self.cub_bg_val)}", flush=True)

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rng = np.random.default_rng(self.seed * 100057 + self.epoch * 999979 + idx)
        W, H = self.size
        r = float(rng.random())
        neg_path: Optional[Path] = None
        if r < self.neg_coco_prob:
            neg_path = self.neg_coco_paths[int(rng.integers(0, len(self.neg_coco_paths)))]
        elif r < self.neg_coco_prob + self.neg_tree_prob:
            neg_path = self.cub_bg_paths[int(rng.integers(0, len(self.cub_bg_paths)))]
        use_neg = neg_path is not None

        if use_neg:
            img = _load_rgb(neg_path)
            kps_m = np.zeros((0, 9, 2), dtype=np.float64)
            vis_m = np.zeros((0, 9), dtype=np.float64)
            hboxes = np.zeros((0, 4), dtype=np.float64)
            img, kps_m, vis_m, hboxes, _ = random_scale_crop_shift(
                img, kps_m, vis_m, hboxes, out_size=(W, H),
                scale_range=(0.6, 1.2), distant_prob=0.0, rng=rng)
            img, kps_m, vis_m, hboxes, _ = random_horizontal_flip(
                img, kps_m, vis_m, hboxes, flip_pairs=C.PEOPLE_FLIP_PAIRS, rng=rng, p=0.5)
            img, kps_m, vis_m, _ = augment_sample(
                img, kps_m, vis_m, rng=rng, enable_bark=False)
        else:
            path, ow, oh, kps0, vis0, hb0 = self.items[self.index[idx]]
            img = _load_rgb(path)
            oh, ow = img.shape[:2]
            kps_m = kps0.copy()
            vis_m = vis0.copy()
            hboxes = hb0.copy()
            if self.augment:
                img, kps_m, vis_m, hboxes, _ = random_scale_crop_shift(
                    img, kps_m, vis_m, hboxes, out_size=(W, H),
                    scale_range=(0.70, 1.30), distant_prob=0.22,
                    distant_scale=(0.35, 0.72), rng=rng)
                img, kps_m, vis_m, hboxes, _ = random_horizontal_flip(
                    img, kps_m, vis_m, hboxes, flip_pairs=C.PEOPLE_FLIP_PAIRS, rng=rng, p=0.5)
                force = (0 if rng.random() < 0.5 else 1) if rng.random() < 0.55 else None
                if force is not None and rng.random() < 0.45:
                    # narrow single strip: never swallows both eyes of a normal-size face
                    img, kps_m, vis_m, _ = bark_strip_occlusion(
                        img, kps_m, vis_m, rng=rng, n_strips=1,
                        width_range=(0.06, 0.15), protect=(2, 5, 6),
                        force_occlude=force)
                    img, kps_m, vis_m, _ = augment_sample(
                        img, kps_m, vis_m, rng=rng, enable_bark=False)
                else:
                    img, kps_m, vis_m, _ = augment_sample(
                        img, kps_m, vis_m, rng=rng, enable_bark=(force is None),
                        bark_prob=0.45, protect=(2, 5, 6), force_occlude=None)
            else:
                from PIL import Image
                img = np.asarray(Image.fromarray(img).resize((W, H), Image.BILINEAR), dtype=np.uint8)
                sx, sy = W / max(float(ow), 1.0), H / max(float(oh), 1.0)
                kps_m[..., 0] *= sx
                kps_m[..., 1] *= sy
                hboxes[:, 0] *= sx
                hboxes[:, 1] *= sy
                hboxes[:, 2] *= sx
                hboxes[:, 3] *= sy

        x = _fast_to_np2k_input(img)
        t = _encode_people_instances(kps_m, vis_m, hboxes, self.spec, W, H, soft=1.0)
        paf1 = C.build_paf_multi(kps_m, vis_m, C.PEOPLE_LIMBS, 10, 16, 24, 16.0)
        paf2 = C.build_paf_multi(kps_m, vis_m, C.PEOPLE_LIMBS, 10, 8, 12, 32.0)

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
            "is_neg": torch.tensor(1.0 if use_neg else 0.0, dtype=torch.float32),
        }


# --------------------------------------------------------------------------
# loss v2
# --------------------------------------------------------------------------
def _giou_cxcywh(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Elementwise GIoU of ``(N, 4)`` cx,cy,w,h boxes."""
    ax1, ay1 = a[:, 0] - a[:, 2] * 0.5, a[:, 1] - a[:, 3] * 0.5
    ax2, ay2 = a[:, 0] + a[:, 2] * 0.5, a[:, 1] + a[:, 3] * 0.5
    bx1, by1 = b[:, 0] - b[:, 2] * 0.5, b[:, 1] - b[:, 3] * 0.5
    bx2, by2 = b[:, 0] + b[:, 2] * 0.5, b[:, 1] + b[:, 3] * 0.5
    iw = (torch.minimum(ax2, bx2) - torch.maximum(ax1, bx1)).clamp(min=0.0)
    ih = (torch.minimum(ay2, by2) - torch.maximum(ay1, by1)).clamp(min=0.0)
    inter = iw * ih
    union = (a[:, 2] * a[:, 3] + b[:, 2] * b[:, 3] - inter).clamp(min=1e-9)
    iou = inter / union
    cw = torch.maximum(ax2, bx2) - torch.minimum(ax1, bx1)
    ch = torch.maximum(ay2, by2) - torch.minimum(ay1, by1)
    carea = (cw * ch).clamp(min=1e-9)
    return iou - (carea - union) / carea


def compute_loss_v2(out: Dict[str, Any], targets: Dict[str, torch.Tensor],
                    n_classes: int, spec: Optional[Any] = None,
                    paf_weight: float = 0.5, range_reg: float = 1e-4,
                    ) -> Tuple[torch.Tensor, Dict[str, float]]:
    spec = spec or C.p2q.VARIANTS["people_0x1f"]
    K = n_classes
    total = out["head1"].new_zeros(())
    parts: Dict[str, float] = {}
    B = out["head1"].shape[0]
    is_neg_img = targets["is_neg"].float().view(B, 1, 1, 1)
    dev = out["head1"].device
    cls_w = torch.ones(K, device=dev)
    for j in (0, 1, 9):
        if j < K:
            cls_w[j] = 1.3

    for head, tkey, stride, a_off in (("head1", "t1", 16.0, 0), ("head2", "t2", 32.0, 2)):
        pred = C.split_head(out[head].float(), K)
        tgt = targets[tkey].float()
        if tgt.dim() == 4:
            tgt = tgt.view(tgt.shape[0], 2, 5 + K, tgt.shape[2], tgt.shape[3])

        obj_logit = pred[:, :, 4]                    # (B,2,H,W)
        cls_logit = pred[:, :, 5:]                   # (B,2,K,H,W)
        obj_t = tgt[:, :, 4]
        pos = obj_t > 0.1
        neg = ~pos
        n_pos = float(pos.sum().item())

        # ---- A. balanced focal objectness ----
        p_obj = torch.sigmoid(obj_logit)
        bce_obj = F.binary_cross_entropy_with_logits(obj_logit, obj_t, reduction="none")
        pt = torch.where(pos, p_obj, 1.0 - p_obj)
        alpha = torch.where(pos, obj_logit.new_full((), 0.68), obj_logit.new_full((), 0.32))
        focal = alpha * (1.0 - pt).pow(2.0) * bce_obj
        img_neg_w = 1.0 + 1.0 * is_neg_img
        pos_term = (focal * pos.float()).sum() / max(n_pos, B * 2.0)
        neg_term = (focal * neg.float() * img_neg_w).sum() / max(n_pos, B * 4.0)
        l_obj = pos_term + neg_term

        # ---- B. joint ELF3 score hard-negative suppression ----
        p_cls = torch.sigmoid(cls_logit)
        p_joint = (p_obj.unsqueeze(2) * p_cls).clamp(1e-6, 1.0 - 1e-6)     # (B,2,K,H,W)
        joint_neg_mask = (tgt[:, :, 4:5] <= 0.1) | (tgt[:, :, 5:] < 0.5)
        jn_loss = p_joint.pow(2.0) * (-torch.log1p(-p_joint)) * joint_neg_mask.float()
        jn_w = jn_loss * (1.0 + 1.0 * is_neg_img.unsqueeze(2))
        flat = jn_w.reshape(B, -1)
        l_ohem = flat.topk(min(16, flat.shape[1]), dim=1).values.mean()
        l_joint_all = jn_w.sum() / max(B * 32.0, 1.0)

        neg_cls = cls_logit.permute(0, 1, 3, 4, 2)[neg]
        if neg_cls.numel() > 0:
            l_bg_cls = 0.01 * F.binary_cross_entropy_with_logits(neg_cls, torch.zeros_like(neg_cls))
        else:
            l_bg_cls = obj_logit.new_zeros(())

        # ---- C. positive cls BCE + ELF3 box + GIoU ----
        if n_pos > 0:
            idx = pos.nonzero(as_tuple=False)                      # (N,4): b,a,y,x
            pc = pred[idx[:, 0], idx[:, 1], :, idx[:, 2], idx[:, 3]]   # (N,5+K)
            tc = tgt[idx[:, 0], idx[:, 1], :, idx[:, 2], idx[:, 3]]

            pos_label_w = torch.where(tc[:, 5:] > 0.5, tc.new_full((), 2.5), tc.new_full((), 1.0))
            l_cls = (F.binary_cross_entropy_with_logits(pc[:, 5:], tc[:, 5:], reduction="none") * cls_w * pos_label_w).mean()
            l_xy = F.binary_cross_entropy_with_logits(pc[:, 0:2], tc[:, 0:2])
            l_wh = F.smooth_l1_loss(pc[:, 2:4], tc[:, 2:4], beta=0.25)
            l_box = l_xy + 0.5 * l_wh

            anc = torch.tensor([spec.anchors[a_off + a] for a in range(2)],
                               dtype=torch.float32, device=dev)
            aw = anc[idx[:, 1], 0]
            ah = anc[idx[:, 1], 1]
            gx = idx[:, 3].float()
            gy = idx[:, 2].float()
            pbox = torch.stack([
                (gx + torch.sigmoid(pc[:, 0])) * stride,
                (gy + torch.sigmoid(pc[:, 1])) * stride,
                torch.exp(pc[:, 2].clamp(-4.0, 4.0)) * aw,
                torch.exp(pc[:, 3].clamp(-4.0, 4.0)) * ah], dim=1)
            tbox = torch.stack([
                (gx + tc[:, 0]) * stride,
                (gy + tc[:, 1]) * stride,
                torch.exp(tc[:, 2].clamp(-4.0, 4.0)) * aw,
                torch.exp(tc[:, 3].clamp(-4.0, 4.0)) * ah], dim=1)
            giou = _giou_cxcywh(pbox, tbox)
            cls_id = tc[:, 5:].argmax(dim=1)
            gw = torch.where(cls_id == 9, torch.full_like(giou, 1.5), torch.full_like(giou, 0.5))
            l_giou = (gw * (1.0 - giou)).mean()
        else:
            l_cls = obj_logit.new_zeros(())
            l_box = obj_logit.new_zeros(())
            l_giou = obj_logit.new_zeros(())

        # ---- D. range regularizer ----
        l_reg = range_reg * F.relu(pred.abs() - 10.0).pow(2).mean()

        total = total + (2.0 * l_obj + 1.4 * l_cls + 2.0 * l_box + 1.5 * l_giou
                         + 1.5 * l_ohem + 0.35 * l_joint_all + l_bg_cls + l_reg)
        parts[f"{head}_obj"] = float(l_obj.detach())
        parts[f"{head}_cls"] = float(l_cls.detach())
        parts[f"{head}_box"] = float(l_box.detach())
        parts[f"{head}_giou"] = float(l_giou.detach())
        parts[f"{head}_ohem"] = float(l_ohem.detach())

    if paf_weight > 0 and "paf" in out and "paf1" in targets:
        l_paf = (F.l1_loss(out["paf"][0].float(), targets["paf1"].float()) +
                 F.l1_loss(out["paf"][1].float(), targets["paf2"].float()))
        total = total + paf_weight * l_paf
        parts["paf"] = float(l_paf.detach())
    return total, parts


# --------------------------------------------------------------------------
# FP-aware validation
# --------------------------------------------------------------------------
@torch.no_grad()
def _neg_fp_stats(model: torch.nn.Module, loader, device: torch.device,
                  spec, conf_thr: float) -> Dict[str, float]:
    n = 0
    any_fp = eye_fp = head_fp = 0
    boxes = 0
    for batch in loader:
        out = model(batch["image"].to(device, non_blocking=True))
        h1 = out["head1"].float().cpu().numpy()
        h2 = out["head2"].float().cpu().numpy()
        for b in range(h1.shape[0]):
            dets = C.decode_skeleton_boxes(h1[b], h2[b], spec, conf_thr=conf_thr)
            n += 1
            nb = sum(len(v) for v in dets.values())
            boxes += nb
            any_fp += int(nb > 0)
            eye_fp += int(len(dets[0]) + len(dets[1]) > 0)
            head_fp += int(len(dets[9]) > 0)
    d = max(n, 1)
    return {"n": n, "any_fp": any_fp / d, "eye_fp": eye_fp / d,
            "head_fp": head_fp / d, "boxes_per_img": boxes / d}


@torch.no_grad()
def evaluate_people_v2(model: torch.nn.Module, val_pos_loader, neg_coco_loader,
                       neg_tree_loader, device: torch.device,
                       conf_thr: float = 0.25) -> Dict[str, Any]:
    model.eval()
    spec = C.p2q.VARIANTS["people_0x1f"]
    n_total = 0
    val_loss = 0.0
    n_batches = 0
    kp_hits = np.zeros(9, dtype=np.int64)
    kp_vis = np.zeros(9, dtype=np.int64)
    eye_errs: List[float] = []
    eye_hits = eye_total = 0
    head_hits = head_total = 0
    head_ious: List[float] = []
    back_hits = back_total = 0

    for batch in val_pos_loader:
        imgs = batch["image"].to(device, non_blocking=True)
        out = model(imgs)
        t_dev = {k: batch[k].to(device, non_blocking=True)
                 for k in ("t1", "t2", "paf1", "paf2", "is_neg")}
        loss, _ = compute_loss_v2(out, t_dev, spec.n_classes, spec, paf_weight=0.5)
        val_loss += float(loss.item())
        n_batches += 1

        h1 = out["head1"].float().cpu().numpy()
        h2 = out["head2"].float().cpu().numpy()
        kps_np = batch["kps"].numpy()
        vis_np = batch["vis"].numpy()
        hb_np = batch["head_box"].numpy()
        for b in range(imgs.shape[0]):
            n_total += 1
            dets = C.decode_skeleton_boxes(h1[b], h2[b], spec, conf_thr=conf_thr)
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
                if vis_np[b, 0] < 0.5 and vis_np[b, 1] < 0.5:
                    back_total += 1
                    if best_iou >= 0.50:
                        back_hits += 1

    eye_rec = eye_hits / max(eye_total, 1)
    head_rec = head_hits / max(head_total, 1)
    back_rec = back_hits / max(back_total, 1)
    kp_rec = float(kp_hits.sum()) / max(int(kp_vis.sum()), 1)

    zero = {"n": 0, "any_fp": 0.0, "eye_fp": 0.0, "head_fp": 0.0, "boxes_per_img": 0.0}
    nc = _neg_fp_stats(model, neg_coco_loader, device, spec, conf_thr) if neg_coco_loader is not None else zero
    nt = _neg_fp_stats(model, neg_tree_loader, device, spec, conf_thr) if neg_tree_loader is not None else zero

    score = (0.35 * eye_rec + 0.25 * head_rec + 0.15 * back_rec + 0.15 * kp_rec
             - 0.55 * nc["any_fp"] - 0.35 * nt["any_fp"])
    return {
        "n": int(n_total),
        "val_loss": round(val_loss / max(n_batches, 1), 5),
        "eye_recall_15px": round(float(eye_rec), 4),
        "eye_med_px": round(float(np.median(eye_errs)) if eye_errs else 999.0, 2),
        "head_recall_iou50": round(float(head_rec), 4),
        "head_mean_iou": round(float(np.mean(head_ious)) if head_ious else 0.0, 4),
        "kp_recall_15px": round(float(kp_rec), 4),
        "back_head_recall_iou50": round(float(back_rec), 4),
        "n_back": int(back_total),
        "per_kp": {C.PEOPLE_CLASSES[j]: round(float(kp_hits[j]) / max(int(kp_vis[j]), 1), 4)
                   for j in range(9)},
        "neg_coco_n": int(nc["n"]),
        "neg_coco_any_fp": round(float(nc["any_fp"]), 4),
        "neg_coco_eye_fp": round(float(nc["eye_fp"]), 4),
        "neg_coco_head_fp": round(float(nc["head_fp"]), 4),
        "neg_coco_boxes_per_img": round(float(nc["boxes_per_img"]), 4),
        "neg_tree_n": int(nt["n"]),
        "neg_tree_any_fp": round(float(nt["any_fp"]), 4),
        "neg_tree_boxes_per_img": round(float(nt["boxes_per_img"]), 4),
        "score": round(float(score), 4),
    }


def _fmt_val(vm: Dict[str, Any]) -> str:
    return (f"score={vm['score']:.4f} loss={vm['val_loss']:.3f} | "
            f"eye={vm['eye_recall_15px']*100:.1f}% (med={vm['eye_med_px']:.2f}px) "
            f"head@.5={vm['head_recall_iou50']*100:.1f}% (mIoU={vm['head_mean_iou']:.3f}) "
            f"back_head={vm['back_head_recall_iou50']*100:.1f}% (n={vm['n_back']}) "
            f"kp={vm['kp_recall_15px']*100:.1f}% | "
            f"negCOCO any/eye/head={vm['neg_coco_any_fp']*100:.1f}/{vm['neg_coco_eye_fp']*100:.1f}/"
            f"{vm['neg_coco_head_fp']*100:.1f}% bpi={vm['neg_coco_boxes_per_img']:.2f} | "
            f"negTree any={vm['neg_tree_any_fp']*100:.1f}% bpi={vm['neg_tree_boxes_per_img']:.2f}")


# --------------------------------------------------------------------------
# training loop
# --------------------------------------------------------------------------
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
        tgts = {k: batch[k].to(device, non_blocking=True)
                for k in ("t1", "t2", "paf1", "paf2", "is_neg")}
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=(use_amp and device.type == "cuda"), dtype=amp_dtype):
            out = model(imgs)
            loss, parts = compute_loss_v2(out, tgts, model.spec.n_classes, model.spec,
                                          paf_weight=paf_weight)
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


def _make_train_loader(ds, batch_size: int, num_workers: int, drop_last: bool,
                       epoch_samples: int = 0):
    """Non-persistent workers so ``ds.epoch`` updates reach the workers each epoch."""
    from torch.utils.data import DataLoader
    kw: Dict[str, Any] = {}
    if epoch_samples > 0 and epoch_samples < len(ds):
        kw["sampler"] = torch.utils.data.RandomSampler(
            ds, replacement=False, num_samples=int(epoch_samples))
        kw["shuffle"] = False
    else:
        kw["shuffle"] = True
    if int(num_workers) > 0:
        kw["prefetch_factor"] = 2
    return DataLoader(ds, batch_size=batch_size,
                      num_workers=int(num_workers), drop_last=drop_last,
                      pin_memory=torch.cuda.is_available(), persistent_workers=False, **kw)


def _load_ckpt_into(model, path: Path, device="cpu") -> None:
    ck = torch.load(str(path), map_location=device, weights_only=False)
    model.load_state_dict(ck["model"], strict=False)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--qat-epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=8e-4)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=2)
    ap.add_argument("--val-samples", type=int, default=400)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--no-init-backbone", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--epoch-samples", type=int, default=24000,
                    help="samples per epoch (0 = full dataset)")
    args = ap.parse_args(argv)

    C.set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.smoke and device.type != "cuda":
        raise SystemExit("smoke test requires CUDA")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        print(f"[cuda] {torch.cuda.get_device_name(0)} cap={torch.cuda.get_device_capability(0)} torch={torch.__version__}", flush=True)

    smoke = args.smoke
    bs = 2 if smoke else args.batch_size
    nw = 0 if smoke else args.num_workers
    tr_max = (args.max_samples if args.max_samples is not None else (16 if smoke else None))
    val_max = 8 if smoke else args.val_samples

    train_ds = COCOPeopleV2Dataset(split="train", augment=True, max_samples=tr_max, seed=args.seed)
    val_ds = COCOPeopleV2Dataset(split="val", augment=False, max_samples=val_max, seed=args.seed)
    train_loader = _make_train_loader(train_ds, bs, nw, drop_last=(not smoke),
                                      epoch_samples=(0 if smoke else args.epoch_samples))
    val_loader = C.make_loader(val_ds, batch_size=bs, shuffle=False, num_workers=0)

    neg_coco_paths = _even_subset(val_ds.neg_coco_paths, 4 if smoke else 300)
    neg_tree_paths = _even_subset(val_ds.cub_bg_paths, 4 if smoke else 200)
    assert not (set(neg_tree_paths) & set(train_ds.cub_bg_train)), "val tree negatives leak into train"
    neg_coco_ds = NegImageDataset(neg_coco_paths)
    neg_tree_ds = NegImageDataset(neg_tree_paths)
    neg_coco_loader = C.make_loader(neg_coco_ds, batch_size=bs, shuffle=False, num_workers=0) if len(neg_coco_ds) else None
    neg_tree_loader = C.make_loader(neg_tree_ds, batch_size=bs, shuffle=False, num_workers=0) if len(neg_tree_ds) else None

    def _eval(m) -> Dict[str, Any]:
        return evaluate_people_v2(m, val_loader, neg_coco_loader, neg_tree_loader, device, conf_thr=0.25)

    model = C.p2q.Z8SkeletonNet("people_0x1f", use_paf_aux=True)
    v1_best = C.RUN_DIR / "people_best.pt"
    if args.resume:
        _load_ckpt_into(model, Path(args.resume))
        print(f"[resume] loaded {args.resume}", flush=True)
    elif not args.no_init_backbone:
        if v1_best.exists():
            _load_ckpt_into(model, v1_best)
            print(f"[warm-start] loaded {v1_best} (strict=False)", flush=True)
        else:
            bi = C.init_backbone_from_stock(model, "people_0x1f")
            print(f"[init] loaded {bi['n_trunk']} stock trunk layers from {bi['stock_path']}", flush=True)
    model = model.to(device)
    print(f"[model] people_0x1f params={model.n_parameters():,} exportable={model.exportable_parameters():,}", flush=True)

    C.RUN_DIR.mkdir(parents=True, exist_ok=True)
    best_fp32_path = C.RUN_DIR / ("people_v2_smoke.pt" if smoke else "people_v2_best.pt")
    best_qat_path = C.RUN_DIR / ("people_v2_smoke_qat.pt" if smoke else "people_v2_qat_best.pt")

    out = Path(args.out) if args.out else (
        C.SMOKE_EXPORT_DIR / "people_skeleton_0x1f_v2.bin" if smoke
        else C.EXPORT_DIR / "people_skeleton_0x1f_v2.bin")
    if out.name == "people_skeleton_0x1f.bin":
        raise SystemExit(f"refusing to write v1 export name: {out}")

    t_start = time.time()
    best_metrics: Dict[str, Any] = {}

    if smoke:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        n1 = max(1, args.steps - 1)
        n2 = max(1, args.steps - n1)
        loss1, p1 = _run_epoch(model, train_loader, opt, device, 0.5, False, max_steps=n1)
        print(f"  [stage1] loss={loss1:.5f} parts={ {k: round(v, 4) for k, v in p1.items()} }", flush=True)
        torch.save({"model": model.state_dict(), "variant": "people_0x1f"}, best_fp32_path)
        n_conv = C.convert_to_qat(model)
        opt_qat = torch.optim.AdamW(model.parameters(), lr=args.lr * 0.25, weight_decay=1e-4)
        loss2, p2 = _run_epoch(model, train_loader, opt_qat, device, 0.3, False, max_steps=n2)
        print(f"  [stage2-qat({n_conv})] loss={loss2:.5f} parts={ {k: round(v, 4) for k, v in p2.items()} }", flush=True)
        best_metrics = _eval(model)
        print(f"    [val] {_fmt_val(best_metrics)}", flush=True)
        torch.save({"model": model.state_dict(), "variant": "people_0x1f", "metrics": best_metrics}, best_qat_path)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs), eta_min=args.lr * 0.02)
        best_score = -1e9
        print(f"[stage1] FP32 + PAF aux, {args.epochs} epochs, bs={bs}, amp={args.amp}", flush=True)
        for ep in range(1, args.epochs + 1):
            train_ds.epoch = ep
            if ep <= 2:
                for pg in opt.param_groups:
                    pg["lr"] = args.lr * (ep / 2.0)
            t0 = time.time()
            loss_ep, parts = _run_epoch(model, train_loader, opt, device, 0.5, args.amp)
            if ep >= 2:
                sched.step()
            print(f"  [s1 ep {ep:02d}/{args.epochs}] loss={loss_ep:.4f} lr={opt.param_groups[0]['lr']:.2e} "
                  f"h1 obj/cls/box/giou/ohem={parts.get('head1_obj',0):.3f}/{parts.get('head1_cls',0):.3f}/"
                  f"{parts.get('head1_box',0):.3f}/{parts.get('head1_giou',0):.3f}/{parts.get('head1_ohem',0):.4f} "
                  f"({time.time()-t0:.1f}s)", flush=True)
            if ep % args.eval_every == 0 or ep == args.epochs:
                vm = _eval(model)
                print(f"    [val] {_fmt_val(vm)}", flush=True)
                if vm["score"] >= best_score:
                    best_score = vm["score"]
                    best_metrics = vm
                    torch.save({"model": model.state_dict(), "variant": "people_0x1f",
                                "epoch": ep, "metrics": vm}, best_fp32_path)
                    print(f"    [save] new best FP32 -> {best_fp32_path} (score={best_score:.4f})", flush=True)

        if best_fp32_path.exists():
            _load_ckpt_into(model, best_fp32_path, device)
            print(f"[stage2] loaded best FP32 checkpoint (score={best_score:.4f})", flush=True)

        n_conv = C.convert_to_qat(model)
        qat_lr = args.lr * 0.2
        opt_qat = torch.optim.AdamW(model.parameters(), lr=qat_lr, weight_decay=1e-4)
        sched_qat = torch.optim.lr_scheduler.CosineAnnealingLR(opt_qat, T_max=max(1, args.qat_epochs), eta_min=qat_lr * 0.05)
        best_qat_score = -1e9
        print(f"[stage2] INT16 QAT ({n_conv} convs), {args.qat_epochs} epochs, lr={qat_lr:.2e}", flush=True)
        for ep in range(1, args.qat_epochs + 1):
            train_ds.epoch = args.epochs + ep
            t0 = time.time()
            loss_ep, parts = _run_epoch(model, train_loader, opt_qat, device, 0.3, False)
            sched_qat.step()
            print(f"  [qat ep {ep:02d}/{args.qat_epochs}] loss={loss_ep:.4f} lr={opt_qat.param_groups[0]['lr']:.2e} "
                  f"({time.time()-t0:.1f}s)", flush=True)
            if ep % max(1, min(args.eval_every, 2)) == 0 or ep == args.qat_epochs:
                vm = _eval(model)
                print(f"    [val-qat] {_fmt_val(vm)}", flush=True)
                if vm["score"] >= best_qat_score:
                    best_qat_score = vm["score"]
                    best_metrics = vm
                    torch.save({"model": model.state_dict(), "variant": "people_0x1f",
                                "epoch": ep, "metrics": vm}, best_qat_path)
                    print(f"    [save] new best QAT -> {best_qat_path} (score={best_qat_score:.4f})", flush=True)
        if best_qat_path.exists():
            _load_ckpt_into(model, best_qat_path, device)

    # calibration batch: 12 val people + 4 val non-person (2 total in smoke)
    n_pos_cal = 1 if smoke else min(12, len(val_ds))
    n_neg_cal = 1 if smoke else 4
    pos_idx = [int(i * len(val_ds) / n_pos_cal) for i in range(n_pos_cal)]
    cal_imgs = [val_ds[i]["image"] for i in pos_idx]
    neg_cal = _even_subset(neg_coco_paths, n_neg_cal)
    if neg_cal:
        neg_cal_ds = NegImageDataset(neg_cal)
        cal_imgs += [neg_cal_ds[i]["image"] for i in range(len(neg_cal_ds))]
    calib = torch.stack(cal_imgs, dim=0)

    out.parent.mkdir(parents=True, exist_ok=True)
    info = C.export_and_verify(model, "people_0x1f", out, [calib], metrics=best_metrics)
    print(f"[done] elapsed={time.time()-t_start:.1f}s export={info['path']} "
          f"size={info['size']:,} B checks={info['checks']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
