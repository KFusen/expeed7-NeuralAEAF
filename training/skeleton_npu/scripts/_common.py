#!/usr/bin/env python3
"""
_common.py -- shared production training & evaluation utilities for NeuPro-S skeleton models.

Implements:
* Canonical Bird (8-class: 7 keypoints + bird_body) and People (10-class:
  9 anatomical COCO/CelebA keypoints + head_box) schemas.
* Anchor-aware multi-instance Keypoint-as-Box target encoding matching the
  exact Nikon ELF3 YOLO decode contract (``sigmoid(tx), sigmoid(ty),
  exp(tw)*aw, exp(th)*ah, sigmoid(obj)*sigmoid(cls)``).
* Focal-balanced objectness loss + positive-cell-only class BCE +
  ELF3-exact box regression + mild head-logit range regularization (keeping
  head logits well inside stock INT16 dynamic range).
* Exact ELF3 box decoder + class-wise NMS (``decode_skeleton_boxes``).
* Stock Expeed 7 backbone warm-start (``init_backbone_from_stock``).
* INT16 QAT convolution + silicon-verified ``export_and_verify``.
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# --------------------------------------------------------------------------
# paths -- configurable via env vars, defaulting to repo-relative layout
# --------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[3]
NP2K_DIR = Path(os.environ.get("Z8_NP2K_DIR", str(REPO_ROOT / "npu_compiler")))
DATASETS = Path(os.environ.get("Z8_DATASETS", str(REPO_ROOT / "datasets")))
WORKSPACE = Path(os.environ.get("Z8_TRAIN_ROOT", str(REPO_ROOT / "training" / "skeleton_npu")))
CUB_DIR = DATASETS / "cub"
NEG_DIR = DATASETS / "bird_negatives"
CELEBA_DIR = DATASETS / "celeba"

_E_COCO = WORKSPACE / "datasets" / "coco2017"
_C_COCO = DATASETS / "coco2017"
COCO_DIR = _E_COCO if (_E_COCO / "annotations" / "person_keypoints_train2017.json").exists() else (
    _E_COCO if _E_COCO.exists() else _C_COCO)

EXPORT_DIR = WORKSPACE / "exports"
RUN_DIR = WORKSPACE / "runs"
SMOKE_EXPORT_DIR = EXPORT_DIR / "_smoke"

if str(NP2K_DIR) not in sys.path:
    sys.path.insert(0, str(NP2K_DIR))
if str(WORKSPACE / "scripts") not in sys.path:
    sys.path.insert(0, str(WORKSPACE / "scripts"))

import qdata_codec as qc                    # noqa: E402
import pytorch_to_qdata as p2q              # noqa: E402

# --------------------------------------------------------------------------
# canonical schemas (shared by training, evaluation, and future Z8 consumer)
# --------------------------------------------------------------------------
BIRD_CLASSES: Tuple[str, ...] = (
    "left_eye", "right_eye", "beak", "crown",
    "left_wing", "right_wing", "tail", "bird_body",
)
BIRD_FLIP_PAIRS: Tuple[Tuple[int, int], ...] = ((0, 1), (4, 5))
BIRD_KP_SIZES: Tuple[float, ...] = (12.0, 12.0, 14.0, 18.0, 42.0, 42.0, 48.0)
BIRD_LIMBS: Tuple[Tuple[int, int], ...] = (
    (0, 1), (0, 2), (1, 2), (0, 3), (1, 3), (4, 6), (5, 6),
)

PEOPLE_CLASSES: Tuple[str, ...] = (
    "left_eye", "right_eye", "nose", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "head_box",
)
PEOPLE_FLIP_PAIRS: Tuple[Tuple[int, int], ...] = (
    (0, 1), (3, 4), (5, 6), (7, 8),
)
PEOPLE_KP_SIZES: Tuple[float, ...] = (
    10.0, 10.0, 12.0, 16.0, 16.0, 48.0, 48.0, 36.0, 36.0,
)
PEOPLE_LIMBS: Tuple[Tuple[int, int], ...] = (
    (0, 1), (0, 2), (1, 2), (0, 3), (1, 4),
    (5, 6), (2, 5), (2, 6), (5, 7), (6, 8),
)

__all__ = [
    "NP2K_DIR", "CUB_DIR", "NEG_DIR", "CELEBA_DIR", "COCO_DIR",
    "WORKSPACE", "EXPORT_DIR", "RUN_DIR", "SMOKE_EXPORT_DIR",
    "BIRD_CLASSES", "BIRD_FLIP_PAIRS", "BIRD_KP_SIZES", "BIRD_LIMBS",
    "PEOPLE_CLASSES", "PEOPLE_FLIP_PAIRS", "PEOPLE_KP_SIZES", "PEOPLE_LIMBS",
    "set_seed", "split_head", "build_box_targets", "build_targets",
    "build_paf", "build_paf_multi", "compute_loss", "decode_skeleton_boxes",
    "box_iou_cxcywh", "QATConv2d", "convert_to_qat", "snap_weights_to_int16",
    "init_backbone_from_stock", "save_schema_json", "export_and_verify",
    "make_loader", "image_paths",
]

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def set_seed(seed: int = 0) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def image_paths(root: Path, limit: Optional[int] = None) -> List[Path]:
    if not root.exists():
        return []
    out: List[Path] = []
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            out.append(p)
            if limit is not None and len(out) >= limit:
                break
    return out


def make_loader(dataset, batch_size: int, shuffle: bool = True,
                num_workers: int = 0, drop_last: bool = False):
    from torch.utils.data import DataLoader
    kw: Dict[str, Any] = {
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": int(num_workers),
        "drop_last": drop_last,
        "pin_memory": torch.cuda.is_available(),
    }
    if num_workers > 0:
        kw["persistent_workers"] = True
    return DataLoader(dataset, **kw)


# --------------------------------------------------------------------------
# anchor-aware multi-instance Keypoint-as-Box targets
# --------------------------------------------------------------------------
def split_head(t: torch.Tensor, n_classes: int) -> torch.Tensor:
    """(B, 2*(5+K), H, W) -> (B, 2, 5+K, H, W)."""
    b, c, h, w = t.shape
    if c != 2 * (5 + n_classes):
        raise ValueError(f"head channels {c} != 2*(5+{n_classes})")
    return t.view(b, 2, 5 + n_classes, h, w)


def _anchor_preference(bw: float, bh: float, spec: p2q.VariantSpec) -> List[Tuple[int, int]]:
    """Rank all 4 ``(head_idx, local_anchor)`` slots by log-scale size match."""
    bw_c = max(bw, 4.0)
    bh_c = max(bh, 4.0)
    scored = []
    for g_idx, (aw, ah) in enumerate(spec.anchors):
        h_idx = 0 if g_idx < 2 else 1
        a_loc = g_idx % 2
        dist = abs(math.log(bw_c / float(aw))) + abs(math.log(bh_c / float(ah)))
        # Mild preference for fine 24x16 grid on small keypoints (<= 28 px)
        if max(bw_c, bh_c) <= 28.0 and h_idx == 1:
            dist += 1.5
        # Mild preference for coarse 12x8 grid on large boxes (>= 72 px)
        if min(bw_c, bh_c) >= 72.0 and h_idx == 0:
            dist += 1.0
        scored.append((dist, h_idx, a_loc))
    scored.sort(key=lambda x: x[0])
    return [(h_idx, a_loc) for _, h_idx, a_loc in scored]


def build_box_targets(
    boxes: Sequence[Tuple[int, float, float, float, float, float]],
    spec: p2q.VariantSpec,
    img_w: int = 384,
    img_h: int = 256,
) -> Dict[str, torch.Tensor]:
    """Encode arbitrary multi-instance ``(cls, cx, cy, bw, bh, obj_weight)`` boxes
    onto the stock ``24x16`` (head1) and ``12x8`` (head2) grids using both
    anchors per grid cell cleanly with collision fallback."""
    K = spec.n_classes
    c = 2 * (5 + K)
    t1 = np.zeros((c, 16, 24), dtype=np.float32)
    t2 = np.zeros((c, 8, 12), dtype=np.float32)
    occ1 = np.zeros((2, 16, 24), dtype=bool)
    occ2 = np.zeros((2, 8, 12), dtype=bool)

    grids = [
        (t1, occ1, 16, 24, 16.0, 0),
        (t2, occ2, 8, 12, 32.0, 2),
    ]

    for cls_id, cx, cy, bw, bh, weight in boxes:
        if weight <= 0.0 or cls_id < 0 or cls_id >= K:
            continue
        if not (0.0 <= cx < img_w and 0.0 <= cy < img_h):
            continue
        bw = max(float(bw), 4.0)
        bh = max(float(bh), 4.0)
        prefs = _anchor_preference(bw, bh, spec)

        chosen = None
        for h_idx, a_loc in prefs:
            t, occ, gh, gw, stride, a_off = grids[h_idx]
            gx = int(np.clip(int(cx / stride), 0, gw - 1))
            gy = int(np.clip(int(cy / stride), 0, gh - 1))
            if not occ[a_loc, gy, gx]:
                chosen = (h_idx, a_loc, gx, gy)
                break
        if chosen is None:
            # All 4 slots occupied: share the top-preferred cell (multi-label cls)
            h_idx, a_loc = prefs[0]
            t, occ, gh, gw, stride, a_off = grids[h_idx]
            gx = int(np.clip(int(cx / stride), 0, gw - 1))
            gy = int(np.clip(int(cy / stride), 0, gh - 1))
            base = a_loc * (5 + K)
            t[base + 5 + cls_id, gy, gx] = 1.0
            continue

        h_idx, a_loc, gx, gy = chosen
        t, occ, gh, gw, stride, a_off = grids[h_idx]
        occ[a_loc, gy, gx] = True
        aw, ah = spec.anchors[a_off + a_loc]
        base = a_loc * (5 + K)
        t[base + 0, gy, gx] = float(np.clip(cx / stride - gx, 1e-4, 1.0 - 1e-4))
        t[base + 1, gy, gx] = float(np.clip(cy / stride - gy, 1e-4, 1.0 - 1e-4))
        t[base + 2, gy, gx] = float(np.clip(math.log(bw / float(aw)), -3.0, 3.0))
        t[base + 3, gy, gx] = float(np.clip(math.log(bh / float(ah)), -3.0, 3.0))
        t[base + 4, gy, gx] = float(np.clip(weight, 0.0, 1.0))
        t[base + 5 + cls_id, gy, gx] = 1.0

    return {"t1": torch.from_numpy(t1), "t2": torch.from_numpy(t2)}


def build_targets(keypoints: np.ndarray, visibility: np.ndarray,
                  spec: p2q.VariantSpec,
                  img_w: int = 384, img_h: int = 256,
                  kp_sizes: Optional[Sequence[float]] = None,
                  head1_count: Optional[int] = None,
                  extra_boxes: Sequence[Tuple[int, float, float, float, float, float]] = (),
                  soft: float = 1.0,
                  ) -> Dict[str, torch.Tensor]:
    """Single-instance convenience wrapper around :func:`build_box_targets`."""
    kps = np.asarray(keypoints, dtype=np.float64).reshape(-1, 2)
    vis = np.asarray(visibility, dtype=np.float64).reshape(-1)
    n_kp = len(kps)
    if kp_sizes is None:
        kp_sizes = [12.0] * n_kp
    items: List[Tuple[int, float, float, float, float, float]] = []
    for j in range(n_kp):
        if j < len(vis) and vis[j] > 0.0:
            sz = float(kp_sizes[min(j, len(kp_sizes) - 1)])
            items.append((j, float(kps[j, 0]), float(kps[j, 1]), sz, sz, float(soft)))
    items.extend(extra_boxes)
    return build_box_targets(items, spec, img_w=img_w, img_h=img_h)


def build_paf(keypoints: np.ndarray, visibility: np.ndarray,
              limbs: Sequence[Tuple[int, int]], n_kp: int,
              H: int = 16, W: int = 24, stride: float = 16.0,
              ) -> torch.Tensor:
    """Limb offset field ``(2*n_kp, H, W)`` for the training-only PAF head."""
    return build_paf_multi([keypoints], [visibility], limbs, n_kp, H, W, stride)


def build_paf_multi(keypoints_list: Sequence[np.ndarray],
                    visibility_list: Sequence[np.ndarray],
                    limbs: Sequence[Tuple[int, int]], n_kp: int,
                    H: int = 16, W: int = 24, stride: float = 16.0,
                    ) -> torch.Tensor:
    """Multi-instance limb offset field ``(2*n_kp, H, W)``."""
    paf = np.zeros((2 * n_kp, H, W), dtype=np.float32)
    cnt = np.zeros((n_kp, H, W), dtype=np.float32)
    for kps_raw, vis_raw in zip(keypoints_list, visibility_list):
        kps = np.asarray(kps_raw, dtype=np.float64).reshape(-1, 2)
        vis = np.asarray(vis_raw, dtype=np.float64).reshape(-1)
        for li, (a, b) in enumerate(limbs[:n_kp]):
            if a >= len(kps) or b >= len(kps) or a >= len(vis) or b >= len(vis):
                continue
            if vis[a] <= 0 or vis[b] <= 0:
                continue
            x1, y1 = kps[a]
            x2, y2 = kps[b]
            dx, dy = x2 - x1, y2 - y1
            norm = math.hypot(dx, dy)
            if norm < 1e-6:
                continue
            dx, dy = dx / norm, dy / norm
            for t in np.linspace(0.15, 0.85, 5):
                gx = int(np.clip(int((x1 + t * (x2 - x1)) / stride), 0, W - 1))
                gy = int(np.clip(int((y1 + t * (y2 - y1)) / stride), 0, H - 1))
                paf[2 * li, gy, gx] += dx
                paf[2 * li + 1, gy, gx] += dy
                cnt[li, gy, gx] += 1.0
    nz = cnt > 0
    for li in range(min(len(limbs), n_kp)):
        m = nz[li]
        if m.any():
            paf[2 * li, m] /= cnt[li, m]
            paf[2 * li + 1, m] /= cnt[li, m]
    return torch.from_numpy(paf)


# --------------------------------------------------------------------------
# ELF3-exact balanced loss
# --------------------------------------------------------------------------
def compute_loss(out: Dict[str, Any], targets: Dict[str, torch.Tensor],
                 n_classes: int, paf_weight: float = 0.5,
                 range_reg: float = 1e-4,
                 ) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Focal-balanced objectness + positive-only class BCE + ELF3-exact
    sigmoid(tx/ty) / smooth-L1(tw/th) box loss + head-logit range regularizer."""
    total = out["head1"].new_zeros(())
    parts: Dict[str, float] = {}

    for head, tkey in (("head1", "t1"), ("head2", "t2")):
        pred = split_head(out[head].float(), n_classes)
        tgt = targets[tkey].float()
        if tgt.dim() == 4:
            tgt = tgt.view(tgt.shape[0], 2, 5 + n_classes,
                           tgt.shape[2], tgt.shape[3])

        obj_logit = pred[:, :, 4]
        cls_logit = pred[:, :, 5:]
        obj_t = tgt[:, :, 4]
        cls_t = tgt[:, :, 5:]
        pos = obj_t > 0.1
        n_pos = float(pos.sum().item())
        denom = max(n_pos, float(pred.shape[0]) * 2.0)

        # Focal-balanced objectness BCE (prevents 99% background collapse)
        p_obj = torch.sigmoid(obj_logit)
        bce_obj = F.binary_cross_entropy_with_logits(obj_logit, obj_t, reduction="none")
        pt = torch.where(pos, p_obj, 1.0 - p_obj)
        alpha = torch.where(pos, obj_logit.new_full((), 0.75), obj_logit.new_full((), 0.25))
        l_obj = (alpha * (1.0 - pt).pow(2.0) * bce_obj).sum() / denom

        if n_pos > 0:
            # Positive-cell-only class BCE
            p_cls = cls_logit.permute(0, 1, 3, 4, 2)[pos]
            t_cls = cls_t.permute(0, 1, 3, 4, 2)[pos]
            l_cls = F.binary_cross_entropy_with_logits(p_cls, t_cls)

            # ELF3-exact box loss: BCEWithLogits on (tx, ty) matching sigmoid decode,
            # smooth-L1 on (tw, th) matching exp(tw)*aw decode.
            p_xy = pred[:, :, :2].permute(0, 1, 3, 4, 2)[pos]
            t_xy = tgt[:, :, :2].permute(0, 1, 3, 4, 2)[pos]
            l_xy = F.binary_cross_entropy_with_logits(p_xy, t_xy)

            p_wh = pred[:, :, 2:4].permute(0, 1, 3, 4, 2)[pos]
            t_wh = tgt[:, :, 2:4].permute(0, 1, 3, 4, 2)[pos]
            l_wh = F.smooth_l1_loss(p_wh, t_wh, beta=0.25)
            l_box = l_xy + 0.5 * l_wh
        else:
            l_cls = out["head1"].new_zeros(())
            l_box = out["head1"].new_zeros(())

        # Mild range regularizer keeping head logits inside stock INT16 headroom
        l_reg = range_reg * F.relu(pred.abs() - 10.0).pow(2).mean()

        total = total + 2.0 * l_obj + 1.0 * l_cls + 2.0 * l_box + l_reg
        parts[f"{head}_obj"] = float(l_obj.detach())
        parts[f"{head}_cls"] = float(l_cls.detach())
        parts[f"{head}_box"] = float(l_box.detach())

    if paf_weight > 0 and "paf" in out and "paf1" in targets:
        l_paf = (F.l1_loss(out["paf"][0].float(), targets["paf1"].float()) +
                 F.l1_loss(out["paf"][1].float(), targets["paf2"].float()))
        total = total + paf_weight * l_paf
        parts["paf"] = float(l_paf.detach())

    return total, parts


# --------------------------------------------------------------------------
# ELF3-exact box decode + NMS
# --------------------------------------------------------------------------
def box_iou_cxcywh(a: Tuple[float, float, float, float],
                   b: Tuple[float, float, float, float]) -> float:
    ax1, ay1 = a[0] - a[2] * 0.5, a[1] - a[3] * 0.5
    ax2, ay2 = a[0] + a[2] * 0.5, a[1] + a[3] * 0.5
    bx1, by1 = b[0] - b[2] * 0.5, b[1] - b[3] * 0.5
    bx2, by2 = b[0] + b[2] * 0.5, b[1] + b[3] * 0.5
    ix = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    iy = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = ix * iy
    union = max(a[2] * a[3] + b[2] * b[3] - inter, 1e-9)
    return inter / union


def decode_skeleton_boxes(
    head1_logits: np.ndarray,
    head2_logits: np.ndarray,
    spec: p2q.VariantSpec,
    conf_thr: float = 0.20,
    nms_iou: float = 0.45,
    max_per_cls: int = 8,
) -> Dict[int, List[Tuple[float, float, float, float, float]]]:
    """Decode single-image ``head1 (C,16,24)`` and ``head2 (C,8,12)`` logits
    using the exact Nikon ELF3 sigmoid/exp/anchor math.

    Returns ``{cls_id: [(score, cx, cy, w, h), ...]}`` sorted descending by score.
    """
    K = spec.n_classes
    raw_by_cls: Dict[int, List[Tuple[float, float, float, float, float]]] = {
        c: [] for c in range(K)
    }
    for logits, stride, a_off in ((head1_logits, 16.0, 0), (head2_logits, 32.0, 2)):
        for a in range(2):
            base = a * (5 + K)
            aw, ah = spec.anchors[a_off + a]
            obj = 1.0 / (1.0 + np.exp(-np.clip(logits[base + 4], -30.0, 30.0)))
            cls_p = 1.0 / (1.0 + np.exp(-np.clip(logits[base + 5:base + 5 + K], -30.0, 30.0)))
            scores = obj[None, :, :] * cls_p
            hits = np.argwhere(scores >= conf_thr)
            for cl, gy, gx in hits:
                sc = float(scores[cl, gy, gx])
                tx = 1.0 / (1.0 + math.exp(-float(np.clip(logits[base + 0, gy, gx], -30.0, 30.0))))
                ty = 1.0 / (1.0 + math.exp(-float(np.clip(logits[base + 1, gy, gx], -30.0, 30.0))))
                tw = math.exp(float(np.clip(logits[base + 2, gy, gx], -4.0, 4.0))) * float(aw)
                th = math.exp(float(np.clip(logits[base + 3, gy, gx], -4.0, 4.0))) * float(ah)
                cx = (float(gx) + tx) * stride
                cy = (float(gy) + ty) * stride
                raw_by_cls[int(cl)].append((sc, cx, cy, tw, th))

    out: Dict[int, List[Tuple[float, float, float, float, float]]] = {}
    for cl, dets in raw_by_cls.items():
        dets.sort(key=lambda x: x[0], reverse=True)
        kept: List[Tuple[float, float, float, float, float]] = []
        for d in dets:
            if all(box_iou_cxcywh(d[1:], k[1:]) < nms_iou for k in kept):
                kept.append(d)
                if len(kept) >= max_per_cls:
                    break
        out[cl] = kept
    return out


# --------------------------------------------------------------------------
# INT16 QAT
# --------------------------------------------------------------------------
class QATConv2d(nn.Conv2d):
    """Conv2d with symmetric INT16 fake-quant on weights and activations."""

    @classmethod
    def from_conv(cls, conv: nn.Conv2d) -> "QATConv2d":
        new = cls(conv.in_channels, conv.out_channels, conv.kernel_size,
                  conv.stride, conv.padding, conv.dilation, conv.groups,
                  bias=conv.bias is not None,
                  padding_mode=conv.padding_mode)
        new = new.to(device=conv.weight.device, dtype=conv.weight.dtype)
        with torch.no_grad():
            new.weight.copy_(conv.weight)
            if conv.bias is not None:
                new.bias.copy_(conv.bias)
        return new

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight
        amax = w.detach().abs().reshape(w.shape[0], -1).amax(dim=1).clamp_min(1e-8)
        sw = amax / 32767.0
        wq = torch.clamp(torch.round(w / sw[:, None, None, None]),
                         -32767, 32767) * sw[:, None, None, None]
        wq = w + (wq - w).detach()
        sx = x.detach().abs().amax().clamp_min(1e-8) / 32767.0
        xq = torch.clamp(torch.round(x / sx), -32767, 32767) * sx
        xq = x + (xq - x).detach()
        return F.conv2d(xq, wq, self.bias, self.stride, self.padding,
                        self.dilation, self.groups)


def convert_to_qat(model: nn.Module) -> int:
    """Replace every nn.Conv2d (including the PAF aux) with QATConv2d."""
    n = 0
    for _, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, nn.Conv2d) and not isinstance(child, QATConv2d):
                setattr(module, child_name, QATConv2d.from_conv(child))
                n += 1
    return n


@torch.no_grad()
def snap_weights_to_int16(model: nn.Module) -> int:
    """Clamp every conv weight onto the exact per-channel INT16 grid."""
    n = 0
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            w = m.weight
            amax = w.abs().reshape(w.shape[0], -1).amax(dim=1).clamp_min(1e-8)
            sw = amax / 32767.0
            q = torch.clamp(torch.round(w / sw[:, None, None, None]),
                            -32767, 32767)
            w.copy_(q * sw[:, None, None, None])
            n += 1
    return n


# --------------------------------------------------------------------------
# stock backbone initialization
# --------------------------------------------------------------------------
@torch.no_grad()
def init_backbone_from_stock(model: p2q.Z8SkeletonNet, variant: str,
                             stock_path: Optional[Path] = None,
                             obj_prior_bias: float = -2.5) -> Dict[str, Any]:
    """Load stock silicon-calibrated trunk weights into ``model`` and cleanly
    re-initialize the 2 detection 1x1 heads (+ optional PAF aux head)."""
    stock_model, info = p2q.load_stock_into_model(
        variant, stock_path=stock_path, use_paf_aux=False)
    spec = p2q.VARIANTS[variant]
    loaded_trunk: List[str] = []
    for s in spec.layers:
        if not s.trunk:
            continue
        key = f"layer{s.num}"
        model.trunk[key].load_state_dict(stock_model.trunk[key].state_dict())
        loaded_trunk.append(s.name)

    reinit_heads: List[str] = []
    K = spec.n_classes
    for hnum in (spec.head1, spec.head2):
        hconv = model.heads[f"layer{hnum}"]
        nn.init.normal_(hconv.weight, mean=0.0, std=0.02)
        if hconv.bias is not None:
            nn.init.zeros_(hconv.bias)
            for a in range(2):
                hconv.bias[a * (5 + K) + 4] = float(obj_prior_bias)
        reinit_heads.append(f"layer{hnum}-conv")

    if getattr(model, "paf_aux", None) is not None:
        nn.init.zeros_(model.paf_aux.out_fine.weight)
        nn.init.zeros_(model.paf_aux.out_fine.bias)
        nn.init.zeros_(model.paf_aux.out_coarse.weight)
        nn.init.zeros_(model.paf_aux.out_coarse.bias)

    return {
        "stock_path": info["path"],
        "loaded_trunk": loaded_trunk,
        "n_trunk": len(loaded_trunk),
        "reinit_heads": reinit_heads,
    }


def save_schema_json(bin_path: Path, variant: str,
                     metrics: Optional[Dict[str, Any]] = None) -> Path:
    """Write ``<stem>_schema.json`` alongside an exported ``.bin``."""
    spec = p2q.VARIANTS[variant]
    classes = list(BIRD_CLASSES if variant == "bird_0x20" else PEOPLE_CLASSES)
    payload = {
        "variant": variant,
        "slot": spec.slot,
        "binary": str(bin_path),
        "bytes": int(bin_path.stat().st_size) if bin_path.exists() else spec.template_size,
        "input_size_wh": [384, 256],
        "input_format": "BGR_[0,1]_via_YUV420_subsampling",
        "data_input_scale": qc.DATA_INPUT_SCALE,
        "anchors": [list(a) for a in spec.anchors],
        "grids": {"head1": [24, 16], "head2": [12, 8]},
        "classes": {str(i): name for i, name in enumerate(classes)},
        "metrics": metrics or {},
    }
    out = bin_path.with_name(f"{bin_path.stem}_schema.json")
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


# --------------------------------------------------------------------------
# export + verify
# --------------------------------------------------------------------------
def export_and_verify(model: nn.Module, variant: str, out_path: Path,
                      calib_batches: Sequence[torch.Tensor],
                      metrics: Optional[Dict[str, Any]] = None,
                      verbose: bool = True) -> Dict[str, Any]:
    """Snap to INT16, compile to qdata, parse back, simulate silicon parity."""
    model.eval()
    n_snap = snap_weights_to_int16(model)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    batches = list(calib_batches)
    rep = p2q.export_pytorch_to_qdata(
        model, variant, out_path=out_path,
        calib_batches=batches, verbose=verbose)
    raw = out_path.read_bytes()
    parsed = qc.parse_qdata(raw)
    spec = p2q.VARIANTS[variant]
    par = p2q.simulate_int16_parity(model, raw, batches)
    checks = {
        "size_ok": len(raw) == spec.template_size,
        "conv_count_ok": len(parsed.convs) == spec.n_conv,
        "meta_diff": rep["meta_diff"],
        "block_desc_diff": rep["block_desc_diff"],
        "sh_bi_au_a2_diff": rep["sh_bi_au_a2_diff"],
        "metadata_identical": rep["metadata_identical"],
        "tileblock_identical": rep["tileblock_identical"],
        "pad_errors": rep["pad_errors"],
        "wraps": par["wrap_arounds"],
        "cos_min": round(float(par["cos_min"]), 6),
        "structurally_valid": rep["structurally_valid"],
        "snapped_convs": n_snap,
    }
    if verbose:
        print(f"[export] {variant} -> {out_path}")
        print(f"         {len(raw):,} B  convs={len(parsed.convs)}  "
              f"sha256={rep['sha256'][:16]}...")
        print(f"         meta_diff={checks['meta_diff']} "
              f"block_desc_diff={checks['block_desc_diff']} "
              f"sh_bi_au_a2_diff={checks['sh_bi_au_a2_diff']} "
              f"pad_errors={checks['pad_errors']} "
              f"wraps={checks['wraps']} cos_min={checks['cos_min']:.6f}")
    assert checks["size_ok"] and checks["conv_count_ok"], checks
    assert checks["meta_diff"] == 0 and checks["block_desc_diff"] == 0, checks
    assert checks["sh_bi_au_a2_diff"] == 0 and checks["pad_errors"] == 0, checks
    assert checks["structurally_valid"], checks
    assert checks["wraps"] == 0 and par["cos_min"] > 0.995, checks
    schema_path = save_schema_json(out_path, variant, {**(metrics or {}), "export_checks": checks, "sha256": rep["sha256"]})
    return {"report": rep, "parity": par, "parsed": parsed, "checks": checks,
            "path": str(out_path), "schema_path": str(schema_path), "size": len(raw)}
