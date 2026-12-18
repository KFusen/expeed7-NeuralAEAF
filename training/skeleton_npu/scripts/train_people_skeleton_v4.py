#!/usr/bin/env python3
"""
train_people_skeleton_v4.py -- People 0x1F v4: 10-class spinal-centerline schema.

v4 ConvNeXt-Small-FPN teacher -> 5-branch ACB-RepVGG student (stock backbone, KD, EMA,
training-only AuxPeopleV4Head, joint-cell ranking, bark + tilt augmentation, 2 mining
rounds) -> fold -> INT16 range alignment -> QAT -> export.

Classes: eye, nose, ear, head_box, neck_base, chest_mid, pelvis_mid, shoulder, elbow,
body_box.

Data = the v3 sources (COCO + the cached CrowdHuman / WiderFace YOLO11x-pose JSONs).
COCO hips and limbs come from person_keypoints annotations; the cached JSONs store only
9 upper-body keypoints, so chest / pelvis are "unlabelled" (ignored) on them.

Smoke:  python train_people_skeleton_v4.py --smoke --steps 2
Full:   python train_people_skeleton_v4.py
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("TORCH_HOME", os.path.join(os.environ.get("Z8_TRAIN_ROOT", "."), "cache", "torch"))
os.environ.setdefault("CUDA_CACHE_PATH", os.path.join(os.environ.get("Z8_TRAIN_ROOT", "."), "cache", "cuda"))
os.environ.setdefault("TEMP", os.path.join(os.environ.get("Z8_TRAIN_ROOT", "."), "cache", "tmp"))
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"          # inherited by loader workers
sys.dont_write_bytecode = True
os.makedirs(os.environ["TEMP"], exist_ok=True)

import argparse                                                  # noqa: E402
import json                                                      # noqa: E402
import math                                                      # noqa: E402
import time                                                      # noqa: E402
from collections import defaultdict                              # noqa: E402
from functools import partial                                    # noqa: E402
from pathlib import Path                                         # noqa: E402
from typing import Any, Dict, List, Optional                     # noqa: E402

import numpy as np                                               # noqa: E402
import torch                                                     # noqa: E402
import torch.nn as nn                                            # noqa: E402
import torch.nn.functional as F                                  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as C                                              # noqa: E402
import repvgg_kd as R                                            # noqa: E402
import train_people_skeleton_v2 as V2                            # noqa: E402
import train_people_skeleton_v3 as V3                            # noqa: E402
import train_bird_skeleton_v4 as T                               # noqa: E402
from yuv420_augment import (                                     # noqa: E402
    augment_sample, bark_strip_occlusion, random_horizontal_flip, random_scale_crop_shift,
)

VARIANT = "people_0x1f"
CLASSES = ("eye", "nose", "ear", "head_box", "neck_base", "chest_mid", "pelvis_mid",
           "shoulder", "elbow", "body_box")
CLS_WEIGHTS = (1.35, 1.20, 1.15, 1.35, 1.30, 1.20, 1.25, 1.20, 1.15, 1.45)
W, H = 384, 256
GRIDS = ((16, 24, 16.0), (8, 12, 32.0))
NEG_FRACTION = 0.25

# points: 0..8 = v3 order (l/r eye, nose, l/r ear, l/r shoulder, l/r elbow),
# 9..16 = COCO wrists, hips, knees, ankles; 17..19 = spinal centerline
COCO_PERM = (1, 2, 0, 3, 4) + tuple(range(5, 17))
NECK, CHEST, PELVIS = 17, 18, 19
N_PTS = 20
FLIP_PAIRS = ((0, 1), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16))
# class -> (point indices, box side in 384x256 px)
CLASS_POINTS = {0: ((0, 1), 10.0), 1: ((2,), 12.0), 2: ((3, 4), 16.0), 4: ((NECK,), 40.0),
                5: ((CHEST,), 40.0), 6: ((PELVIS,), 40.0), 7: ((5, 6), 48.0), 8: ((7, 8), 36.0)}
FACE_CLASSES, TORSO_CLASSES = (0, 1, 2), (4, 5, 6, 7, 8, 9)
RANK_CLASSES = (0, 4, 5, 6)
AUX_PAIRS = ((9, 10), (11, 12), (13, 14), (15, 16))          # wrist, hip, knee, ankle
FORBIDDEN_EXPORTS = ("people_skeleton_0x1f.bin", "people_skeleton_0x1f_v2.bin",
                     "people_skeleton_0x1f_v3.bin")


# --------------------------------------------------------------------------
# 17-point annotations
# --------------------------------------------------------------------------
def load_coco_persons(split: str) -> Dict[str, List[dict]]:
    path = C.COCO_DIR / "annotations" / f"person_keypoints_{split}2017.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    names = {im["id"]: im["file_name"] for im in data["images"]}
    out: Dict[str, List[dict]] = defaultdict(list)
    for a in data["annotations"]:
        if not a.get("iscrowd", 0) and a.get("num_keypoints", 0) > 0:
            out[names[a["image_id"]]].append(a)
    return dict(out)


def add_spine(pts: np.ndarray, vis: np.ndarray) -> None:
    """Fill the centerline slots of ``(20,2)`` / ``(20,)`` in place."""
    for slot, (a, b) in ((NECK, (5, 6)), (PELVIS, (11, 12))):
        if vis[a] > 0.5 and vis[b] > 0.5:
            pts[slot], vis[slot] = (pts[a] + pts[b]) / 2, 1.0
    if vis[NECK] > 0.5 and vis[PELVIS] > 0.5:
        pts[CHEST], vis[CHEST] = 0.65 * pts[NECK] + 0.35 * pts[PELVIS], 1.0


def match_coco(kps9: np.ndarray, vis9: np.ndarray, anns: List[dict]):
    """Attach each v2/v3 instance to its COCO annotation by keypoint coordinates.

    Returns ``(pts (N,20,2), vis (N,20), body (N,4), matched (N,))``.
    """
    n = len(kps9)
    pts, vis = np.zeros((n, N_PTS, 2)), np.zeros((n, N_PTS))
    body, matched = np.zeros((n, 4)), np.zeros(n, bool)
    cands = [np.asarray(a["keypoints"], np.float64).reshape(17, 3)[list(COCO_PERM)] for a in anns]
    used: set = set()
    for i in range(n):
        pts[i, :9], vis[i, :9] = kps9[i], vis9[i]
        seen = vis9[i] > 0.5
        best, err = None, 2.0
        for k, c in enumerate(cands):
            if k in used or not seen.any():
                continue
            e = float(np.linalg.norm(c[:9][seen, :2] - kps9[i][seen], axis=1).mean())
            if e < err:
                best, err = k, e
        if best is not None:
            used.add(best)
            c = cands[best]
            pts[i, 9:17], vis[i, 9:17] = c[9:, :2], (c[9:, 2] > 0).astype(np.float64)
            body[i], matched[i] = anns[best]["bbox"], True
        add_spine(pts[i], vis[i])
    return pts, vis, body, matched


# --------------------------------------------------------------------------
# training data
# --------------------------------------------------------------------------
class PeopleV4Dataset(V3.COCOPeopleV3Dataset):
    """v3 index, oversampling and negatives, re-labelled for the v4 schema."""

    def __init__(self, extra_json=(), extra_limit=None, **kwargs: Any):
        self.vboxes: Dict[int, np.ndarray] = {}
        super().__init__(extra_json=extra_json, extra_limit=extra_limit, **kwargs)
        self.base_neg_tree: List[Path] = list(self.cub_bg_paths)
        scale = NEG_FRACTION / max(self.neg_coco_prob + self.neg_tree_prob, 1e-9)
        self.neg_coco_prob *= scale
        self.neg_tree_prob *= scale
        anns = load_coco_persons("train")
        self.full: Dict[int, tuple] = {}
        n_inst = n_hit = 0
        for i in range(self.n_complete):
            path, _, _, kps9, vis9, _ = self.items[i]
            self.full[i] = match_coco(kps9, vis9, anns.get(Path(path).name, []))
            has_kp = (vis9 > 0.5).any(axis=1)
            n_inst += int(has_kp.sum())
            n_hit += int((self.full[i][3] & has_kp).sum())
        self.match_rate = n_hit / max(n_inst, 1)
        print(f"[data] coco 17pt match {n_hit}/{n_inst} = {self.match_rate:.4f}", flush=True)

    def _add_extra(self, json_path: Path, factor: float, limit: Optional[int]) -> None:
        start = len(self.items)
        super()._add_extra(json_path, factor, limit)
        data = json.loads(Path(json_path).read_text(encoding="utf-8"))
        for i, rec in enumerate(data["images"][:limit]):
            self.vboxes[start + i] = np.asarray(
                [p.get("vbox", (0, 0, 0, 0)) for p in rec["persons"]], np.float64).reshape(-1, 4)

    def add_hard_negatives(self, paths: List[Path], weight: int = 4) -> None:
        super().add_hard_negatives(paths, weight)                      # COCO pool
        self.cub_bg_paths = self.base_neg_tree + [
            p for p in self.base_neg_tree if p in self.hard_negs] * (weight - 1)

    def _record(self, i: int):
        """``(pts, vis, head, body, region, unknown (N,10))`` in source pixels."""
        _, iw, ih, kps9, vis9, hbox = self.items[i]
        kps9, vis9 = kps9.reshape(-1, 9, 2), vis9.reshape(-1, 9)
        hbox = np.asarray(hbox, np.float64).reshape(-1, 4)
        n = len(hbox)
        unknown = np.zeros((n, len(CLASSES)), bool)
        if i < self.n_complete:
            pts, vis, body, matched = (a.copy() for a in self.full[i])
            region = np.where(matched[:, None], body, V3._person_from_head(hbox, iw, ih))
            for k in range(n):
                one_shoulder = (vis[k, 5] > 0.5) != (vis[k, 6] > 0.5)
                one_hip = (vis[k, 11] > 0.5) != (vis[k, 12] > 0.5)
                unknown[k, [4, 5, 6]] = one_shoulder, one_shoulder or one_hip, one_hip
                if not matched[k]:
                    unknown[k, [4, 5, 6, 9]] = True
            aux_ok = bool(matched.all())
        else:
            pts, vis = np.zeros((n, N_PTS, 2)), np.zeros((n, N_PTS))
            pts[:, :9], vis[:, :9] = kps9, vis9
            body = self.vboxes[i].copy()
            region = self.person_boxes[i].copy()
            for k in range(n):
                add_spine(pts[k], vis[k])
                for cls, (idx, _) in CLASS_POINTS.items():
                    unknown[k, cls] = bool((vis[k, list(idx)] < 0.5).any())
                unknown[k, [5, 6]] = True
                unknown[k, 9] = body[k, 2] < 2 or body[k, 3] < 2
            aux_ok = False
        lo = np.clip(region[:, :2], 0, [iw, ih])
        hi = np.clip(region[:, :2] + region[:, 2:], 0, [iw, ih])
        region = np.concatenate([lo, np.maximum(hi - lo, 0)], axis=1)
        return pts, vis, np.array(hbox, np.float64), body, region, unknown, aux_ok

    def __getitem__(self, key) -> Dict[str, Any]:
        epoch, idx = key if isinstance(key, tuple) else (self.epoch, key)
        rng = np.random.default_rng(self.seed * 100057 + epoch * 999979 + idx)
        r = float(rng.random())
        neg_path: Optional[Path] = None
        if r < self.neg_coco_prob:
            neg_path = self.neg_coco_paths[int(rng.integers(len(self.neg_coco_paths)))]
        elif r < self.neg_coco_prob + self.neg_tree_prob:
            neg_path = self.cub_bg_paths[int(rng.integers(len(self.cub_bg_paths)))]
        use_neg = neg_path is not None
        if use_neg:
            img = V2._load_rgb(neg_path)
            kps, vis = np.zeros((0, N_PTS, 2)), np.zeros((0, N_PTS))
            head = body = region = np.zeros((0, 4))
            unknown, aux_ok = np.zeros((0, len(CLASSES)), bool), True
        else:
            item_i = self.index[idx]
            img = V2._load_rgb(self.items[item_i][0])
            kps, vis, head, body, region, unknown, aux_ok = self._record(item_i)
        n = len(head)

        img, kps, vis, boxes, _ = random_scale_crop_shift(
            img, kps, vis, np.concatenate([head, body, region]), out_size=(W, H),
            scale_range=(0.6, 1.2) if use_neg else (0.70, 1.30),
            distant_prob=0.0 if use_neg else 0.22, distant_scale=(0.35, 0.72), rng=rng)
        if rng.random() < 0.20:
            img, kps, vis, boxes = T.rotate_fit(img, kps, vis, boxes,
                                                float(rng.uniform(-35, 35)))
        img, kps, vis, boxes, _ = random_horizontal_flip(
            img, kps, vis, boxes, flip_pairs=FLIP_PAIRS, rng=rng, p=0.5)
        assert len(boxes) == 3 * n, "augmentation changed box count"
        head, body, region = boxes[:n], boxes[n:2 * n], boxes[2 * n:]
        body = T.grow_boxes(body, kps, vis)

        spine = (NECK, CHEST, PELVIS)                   # stays labelled behind occluders
        eyes = [j for j in (0, 1) if (vis[:, j] > 0.5).any()]
        if not use_neg and eyes and rng.random() < 0.35:
            force = int(eyes[int(rng.integers(len(eyes)))])
            img, kps, vis, strips = bark_strip_occlusion(
                img, kps, vis, rng=rng, n_strips=1, width_range=(0.08, 0.20),
                protect=(1 - force, 2, 5, 6) + spine, force_occlude=force)
            if rng.random() < 0.7:
                img = V3._paint_pillar(img, strips, rng)
            img, kps, vis, _ = augment_sample(img, kps, vis, rng=rng, enable_bark=False)
        else:
            img, kps, vis, _ = augment_sample(
                img, kps, vis, rng=rng, enable_bark=not use_neg, bark_prob=0.25,
                protect=(2, 5, 6) + spine)

        t = encode_people_v4(kps, vis, head, body, region, unknown, self.spec)
        return {"image": torch.from_numpy(V2._fast_to_np2k_input(img)), **t,
                "auxv": torch.full((len(AUX_PAIRS),), float(aux_ok)),
                "is_neg": torch.tensor(float(use_neg), dtype=torch.float32)}


def encode_people_v4(kps, vis, head, body, region, unknown, spec) -> Dict[str, torch.Tensor]:
    items = []
    for i in range(len(head)):
        for cls, (idx, side) in CLASS_POINTS.items():
            for j in idx:
                if vis[i, j] > 0.5:
                    items.append((cls, float(kps[i, j, 0]), float(kps[i, j, 1]), side, side, 1.0))
        for cls, (x, y, w, h) in ((3, head[i]), (9, body[i])):
            if w >= 4 and h >= 4:
                items.append((cls, x + w / 2, y + h / 2, w, h, 1.0))
    t = C.build_box_targets(items, spec, img_w=W, img_h=H)
    order = sorted(range(len(head)), key=lambda i: -body[i, 2] * body[i, 3])
    for n, (gh, gw, stride) in enumerate(GRIDS, start=1):
        t[f"paf{n}"] = C.build_paf_multi(kps[:, :9], vis[:, :9], C.PEOPLE_LIMBS, 10,
                                         gh, gw, stride)
        px = (np.arange(gw)[None, :] + 0.5) * stride * np.ones((gh, 1))
        py = (np.arange(gh)[:, None] + 0.5) * stride * np.ones((1, gw))

        def cell(p):
            return (int(np.clip(p[1] / stride, 0, gh - 1)), int(np.clip(p[0] / stride, 0, gw - 1)))

        ig = np.zeros((len(CLASSES), gh, gw), np.float32)
        off = np.zeros((2, gh, gw), np.float32)
        offw = np.zeros((gh, gw), np.float32)
        heat = np.zeros((len(AUX_PAIRS), gh, gw), np.float32)
        for i in range(len(head)):
            for classes, box, grow in ((FACE_CLASSES, head[i], 0.075),
                                       (TORSO_CLASSES, region[i], 0.0)):
                x, y, w, h = box
                if w < 2 or h < 2:
                    continue
                x1, x2 = max(x - grow * w, 0), min(x + (1 + grow) * w, W)
                y1, y2 = max(y - grow * h, 0), min(y + (1 + grow) * h, H)
                if x2 <= x1 or y2 <= y1:
                    continue
                for c in classes:
                    if unknown[i, c]:
                        ig[c, int(y1 // stride):int(math.ceil(y2 / stride)),
                           int(x1 // stride):int(math.ceil(x2 / stride))] = 1.0
        for i in order:                                    # small people overwrite large
            eyes = kps[i, :2][vis[i, :2] > 0.5]
            hx, hy, hw, hh = head[i]
            if len(eyes):
                target = eyes.mean(0)
            elif hw >= 4 and hh >= 4:
                target = np.array([hx + hw / 2, hy + hh / 2])
            else:
                target = None
            if target is not None:
                x, y, w, h = body[i] if body[i, 2] >= 8 and body[i, 3] >= 8 else region[i]
                on = ((px >= x) & (px <= x + w) & (py >= y) & (py <= y + h)
                      if w >= 8 and h >= 8 else np.zeros((gh, gw), bool))
                for j in range(5, N_PTS):
                    if vis[i, j] > 0.5:
                        on[cell(kps[i, j])] = True
                off[0][on] = ((target[0] - px) / 64.0)[on]
                off[1][on] = ((target[1] - py) / 64.0)[on]
                offw[on] = 1.0
            for c, pair in enumerate(AUX_PAIRS):
                for j in pair:
                    if vis[i, j] > 0.5:
                        d2 = (px - kps[i, j, 0]) ** 2 + (py - kps[i, j, 1]) ** 2
                        heat[c] = np.maximum(heat[c], np.exp(-d2 / (2 * (0.75 * stride) ** 2)))
                        heat[c][cell(kps[i, j])] = 1.0
        t[f"ig{n}"] = torch.from_numpy(ig)
        t[f"off{n}"] = torch.from_numpy(off)
        t[f"offw{n}"] = torch.from_numpy(offw)
        t[f"aux{n}"] = torch.from_numpy(heat)
    return t


# --------------------------------------------------------------------------
# training-only auxiliary head and losses
# --------------------------------------------------------------------------
class AuxPeopleV4Head(nn.Module):
    """Body-to-head offset (2 ch) + wrist/hip/knee/ankle heatmaps (4 ch); never deployed."""

    def __init__(self, fine_c: int, coarse_c: int, hidden: int = 64):
        super().__init__()

        def branch(c_in):
            net = nn.Sequential(nn.Conv2d(c_in, hidden, 3, 1, 1), nn.SiLU(),
                                nn.Conv2d(hidden, 2 + len(AUX_PAIRS), 1))
            nn.init.normal_(net[2].weight, 0.0, 0.01)
            nn.init.zeros_(net[2].bias)
            with torch.no_grad():
                net[2].bias[2:] = -4.0
            return net

        self.fine = branch(fine_c)
        self.coarse = branch(coarse_c)

    def forward(self, f1: torch.Tensor, f2: torch.Tensor):
        return self.fine(f1), self.coarse(f2)


class RepPeopleV4Net(R.RepZ8SkeletonNet):
    """``to_deploy_z8net()`` copies only trunk/heads/PAF, so ``aux`` is dropped."""

    def __init__(self, variant: str = VARIANT, kd_dim: int = 256):
        super().__init__(variant, use_paf_aux=True, kd_dim=kd_dim)
        self.aux = AuxPeopleV4Head(self.spec.layer(12).c_out,
                                   self.spec.layer(self.coarse_num).c_out)

    def forward(self, x: torch.Tensor) -> Dict[str, Any]:
        out = super().forward(x)
        out["aux1"], out["aux2"] = self.aux(out["feat1"], out["feat2"])
        return out


def joint_rank_loss(out, targets, n_classes: int, margin: float = 0.25) -> torch.Tensor:
    """Each true eye / spine cell must outscore its 8 neighbours, on the grid that owns it."""
    total = out["head1"].new_zeros(()).float()
    count = 0
    for head, tkey in (("head1", "t1"), ("head2", "t2")):
        pred = C.split_head(out[head].float(), n_classes)
        tgt = targets[tkey].float().view(pred.shape)
        obj = torch.sigmoid(pred[:, :, 4])
        for c in RANK_CLASSES:
            p = (obj * torch.sigmoid(pred[:, :, 5 + c])).amax(1)
            true = ((tgt[:, :, 4] > 0.5) & (tgt[:, :, 5 + c] > 0.5)).any(1)
            # true cells (incl. the centre) are zeroed, so max-pool = best wrong neighbour
            nbr = F.max_pool2d((p * (~true).float())[:, None], 3, 1, 1)[:, 0]
            total = total + (F.relu(nbr - p + margin) * true.float()).sum()
            count += int(true.sum())
    return total / max(count, 1)


def make_loss(spec, paf_weight: float, rank_weight: float):
    base = partial(R.compute_loss_v3, n_classes=spec.n_classes, spec=spec, box_cls_id=9,
                   cls_weights=CLS_WEIGHTS, paf_weight=paf_weight)

    def loss_fn(out, targets):
        total, parts = base(out, targets)
        if rank_weight > 0:
            rank = joint_rank_loss(out, targets, spec.n_classes)
            total = total + rank_weight * rank
            parts["rank"] = float(rank.detach())
        if "aux1" in out:                                             # RepVGG student only
            l_off, l_heat = T.aux_losses(out, targets)
            total = total + 1.0 * l_off + 0.35 * l_heat
            parts["aux_off"], parts["aux_heat"] = float(l_off.detach()), float(l_heat.detach())
        return total, parts

    return loss_fn


# --------------------------------------------------------------------------
# validation (v2 val split and preprocessing)
# --------------------------------------------------------------------------
def _fit_axes(src: np.ndarray, dst: np.ndarray):
    """Per-axis ``dst = s * src + t`` and its worst residual."""
    s, t = np.zeros(2), np.zeros(2)
    for a in range(2):
        s[a], t[a] = np.polyfit(src[:, a], dst[:, a], 1)
    return s, t, float(np.abs(src * s + t - dst).max())


class PeopleEvalSet(torch.utils.data.Dataset):
    """``val_ds`` images with 20-point GT for the instance ``val_ds`` reports.

    The source-to-384x256 transform is recovered from the returned labels, so this
    stays exact whatever preprocessing the v2 dataset applies.
    """

    def __init__(self, val_ds, anns: Dict[str, List[dict]]):
        self.val_ds, self.anns = val_ds, anns

    def __len__(self) -> int:
        return len(self.val_ds)

    def __getitem__(self, i: int) -> Dict[str, Any]:
        return {"image": self.val_ds[i]["image"], "i": i}

    def gt(self, i: int) -> Dict[str, Any]:
        item = self.val_ds[i]
        kps9, vis9 = item["kps"].numpy().astype(np.float64), item["vis"].numpy()
        head = item["head_box"].numpy().astype(np.float64)
        path, iw, ih, k0, v0, hb0 = self.val_ds.items[
            self.val_ds.index[i] if hasattr(self.val_ds, "index") else i]
        stretch = np.array([W / iw, H / ih])
        best = None                       # ((-n_points, residual), instance, scale, shift)
        for k in range(len(hb0)):
            seen = (vis9 > 0.5) & (v0[k] > 0.5)
            src, dst = k0[k][seen], kps9[seen]
            if head[2] > 4 and hb0[k][2] > 4:
                src = np.concatenate([src, [hb0[k][:2], hb0[k][:2] + hb0[k][2:]]])
                dst = np.concatenate([dst, [head[:2], head[:2] + head[2:]]])
            if not len(src):
                continue
            # plain resize first; otherwise fit, but only with enough points to be falsifiable
            s, t = stretch, np.zeros(2)
            res = float(np.abs(np.clip(src * s, 0, (W, H)) - dst).max())
            if res >= 3.0 and len(src) >= 3 and (np.ptp(src, axis=0) > 1).all():
                s, t, res = _fit_axes(src, dst)
            key = (-len(src), res)
            if res < 3.0 and (s > 0).all() and (best is None or key < best[0]):
                best = (key, k, s, t)
        pts, vis, body = np.zeros((N_PTS, 2)), np.zeros(N_PTS), np.zeros(4)
        pts[:9], vis[:9] = kps9, vis9
        fitted = False
        if best is not None:
            _, k, s, t = best
            full = match_coco(k0[k:k + 1], v0[k:k + 1], self.anns.get(Path(path).name, []))
            pts = full[0][0] * s + t
            inside = (pts >= 0).all(1) & (pts < (W, H)).all(1)
            vis = full[1][0] * inside
            pts[:9], vis[:9] = kps9, vis9
            add_spine(pts, vis)
            if full[3][0]:
                fitted = True
                x, y, w, h = full[2][0]
                lo = np.clip(s * (x, y) + t, 0, (W, H))
                hi = np.clip(s * (x + w, y + h) + t, 0, (W, H))
                body = np.concatenate([lo, hi - lo])
        return {"pts": pts, "vis": vis, "head": head, "body": body, "fitted": fitted}


def box_hit(dets, box: np.ndarray, top: int = 3) -> Optional[float]:
    """Best IoU of the ``top`` detections against an xywh GT box (None without GT)."""
    x, y, w, h = (float(v) for v in box)
    if not (w > 4 and h > 4):
        return None
    gt = (x + w / 2, y + h / 2, w, h)
    return max((C.box_iou_cxcywh(d[1:], gt) for d in dets[:top]), default=0.0)


@torch.no_grad()
def bark_stress(model, ds: PeopleEvalSet, device, spec, n: int = 50) -> Dict[str, float]:
    """Seed-2026 protocol of the v2 evaluator (FP32 model, merged eye class)."""
    model.eval()
    rng = np.random.default_rng(2026)
    ok = total = occ_fp = occ_total = 0
    for i in range(min(len(ds), n)):
        item = ds.val_ds[i]
        v9 = item["vis"].numpy().astype(np.float64)
        if v9[0] < 0.5 or v9[1] < 0.5:
            continue
        bgr = item["image"].numpy().transpose(1, 2, 0)
        rgb = np.clip(np.rint(bgr[:, :, ::-1] * 255.0), 0, 255).astype(np.uint8)
        img, k_occ, v_occ, strips = bark_strip_occlusion(
            rgb, item["kps"].numpy().astype(np.float64), v9, rng=rng, n_strips=1,
            force_occlude=0, protect=(1, 2, 5, 6))
        out = model(torch.from_numpy(V2._fast_to_np2k_input(img)).unsqueeze(0).to(device))
        eye = C.decode_skeleton_boxes(out["head1"][0].float().cpu().numpy(),
                                      out["head2"][0].float().cpu().numpy(), spec,
                                      conf_thr=0.25)[0]
        total += 1
        ok += int(any(math.hypot(d[1] - k_occ[1, 0], d[2] - k_occ[1, 1]) < 15.0 for d in eye))
        if v_occ[0] < 0.5 and strips:
            occ_total += 1
            a, b = strips[0]
            occ_fp += int(any(a <= d[1] < b for d in eye))
    return {"bark_eye_recall": ok / max(total, 1), "bark_occ_eye_fp": occ_fp / max(occ_total, 1)}


def evaluate_v4(model, val_loader, neg_coco_loader, neg_tree_loader, device) -> Dict[str, Any]:
    spec = C.p2q.VARIANTS[VARIANT]
    ds: PeopleEvalSet = val_loader.dataset
    stat: Dict[str, List[int]] = defaultdict(lambda: [0, 0])

    def count(key, ok):
        stat[key][0] += int(ok)
        stat[key][1] += 1

    for i, dets in T._decode_batches(model, val_loader, device, spec, 0.25):
        g = ds.gt(i)
        pts, vis = g["pts"], g["vis"]
        for cls, (idx, _) in CLASS_POINTS.items():
            key = "spine" if cls in (4, 5, 6) else "kp"
            for j in idx:
                if vis[j] > 0.5:
                    hit = any(math.hypot(d[1] - pts[j, 0], d[2] - pts[j, 1]) < 15
                              for d in dets[cls][:6])
                    count("eye" if cls == 0 else key, hit)
        for key, cls, box in (("head", 3, g["head"]), ("body", 9, g["body"])):
            iou = box_hit(dets[cls], box)
            if iou is not None:
                count(key, iou >= 0.5)
    m = {k: stat[k][0] / max(stat[k][1], 1) for k in ("eye", "kp", "spine", "head", "body")}
    fp = []
    for loader in (neg_coco_loader, neg_tree_loader):
        flags = [any(d.values()) for _, d in T._decode_batches(model, loader, device, spec, 0.25)]
        fp.append(float(np.mean(flags)) if flags else 0.0)
    m.update(bark_stress(model, ds, device, spec))
    score = (0.28 * m["eye"] + 0.15 * m["head"] + 0.18 * m["spine"] + 0.10 * m["kp"]
             + 0.10 * m["body"] + 0.10 * m["bark_eye_recall"] - 0.05 * m["bark_occ_eye_fp"]
             - 0.18 * fp[0] - 0.12 * fp[1])
    return {"score": round(score, 4), **{k: round(v, 4) for k, v in m.items()},
            "neg_coco_fp": round(fp[0], 4), "neg_tree_fp": round(fp[1], 4)}


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--skip-teacher", action="store_true", help="reuse the teacher if present")
    ap.add_argument("--resume-student", action="store_true", help="continue from student_last")
    ap.add_argument("--teacher-epochs", type=int, default=25)
    ap.add_argument("--epochs", type=int, default=45)
    ap.add_argument("--qat-epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--teacher-batch-size", type=int, default=32)
    ap.add_argument("--teacher-epoch-samples", type=int, default=45000, help="0 = full dataset")
    ap.add_argument("--epoch-samples", type=int, default=40000, help="0 = full dataset")
    ap.add_argument("--mine-epochs", default="15,30")
    ap.add_argument("--rank-weight", type=float, default=2.0)
    ap.add_argument("--teacher-lr", type=float, default=2e-4)
    ap.add_argument("--lr", type=float, default=8e-4)
    ap.add_argument("--final-lr", type=float, default=1e-5)
    ap.add_argument("--qat-lr", type=float, default=1.0e-4)
    ap.add_argument("--num-workers", type=int, default=6)
    ap.add_argument("--eval-every", type=int, default=2)
    ap.add_argument("--val-samples", type=int, default=400)
    ap.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    C.set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    smoke = args.smoke
    if smoke and device.type != "cuda":
        raise SystemExit("smoke test requires CUDA")
    torch.backends.cudnn.benchmark = True
    bs = 2 if smoke else args.batch_size
    teacher_bs = 2 if smoke else args.teacher_batch_size
    nw = 0 if smoke else args.num_workers
    max_steps = args.steps if smoke else None
    t_epochs = 1 if smoke else args.teacher_epochs
    s_epochs = 2 if smoke else args.epochs
    q_epochs = 1 if smoke else args.qat_epochs
    mine_epochs = [1, 2] if smoke else R.parse_epochs(args.mine_epochs)
    spec = C.p2q.VARIANTS[VARIANT]
    C.RUN_DIR.mkdir(parents=True, exist_ok=True)
    tag = "_smoke" if smoke else ""
    teacher_path = C.RUN_DIR / f"people_v4_teacher{tag}_best.pt"
    rep_path = C.RUN_DIR / f"people_v4_rep{tag}_best.pt"
    qat_path = C.RUN_DIR / f"people_v4_qat{tag}_best.pt"
    last_path = C.RUN_DIR / f"people_v4_student{tag}_last.pt"
    out = Path(args.out) if args.out else (
        (C.SMOKE_EXPORT_DIR if smoke else C.EXPORT_DIR) / "people_skeleton_0x1f_v4.bin")
    if out.name.lower() in FORBIDDEN_EXPORTS:
        raise SystemExit(f"refusing to overwrite an earlier export: {out}")
    if not out.resolve().is_relative_to(C.WORKSPACE.resolve()):
        raise SystemExit(f"--out must be inside {C.WORKSPACE}: {out}")
    if args.resume_student and not last_path.is_file():
        raise SystemExit(f"--resume-student: {last_path} not found")
    t_start = time.time()

    # ---- data ----
    train_ds = PeopleV4Dataset(extra_json=V3.resolve_extra_sets(smoke),
                               extra_limit=(16 if smoke else None), split="train",
                               augment=True, max_samples=(16 if smoke else None),
                               seed=args.seed)
    if not smoke and train_ds.match_rate < 0.90:
        raise SystemExit(f"COCO 17pt match rate {train_ds.match_rate:.3f} < 0.90")
    val_ds = V2.COCOPeopleV2Dataset(split="val", augment=False,
                                    max_samples=(8 if smoke else args.val_samples), seed=args.seed)
    val_set = PeopleEvalSet(val_ds, load_coco_persons("val"))
    val_loader = C.make_loader(val_set, batch_size=bs, shuffle=False)
    n_check = min(len(val_set), 8 if smoke else 50)
    fit_rate = sum(val_set.gt(i)["fitted"] for i in range(n_check)) / max(n_check, 1)
    print(f"[data] val 17pt GT recovered on {fit_rate:.2f} of {n_check}", flush=True)
    if not smoke and fit_rate < 0.80:
        raise SystemExit("val 17pt GT recovery failed; check PeopleEvalSet against the v2 dataset")
    neg_coco = V2._even_subset(val_ds.neg_coco_paths, 4 if smoke else 300)
    neg_tree = V2._even_subset(val_ds.cub_bg_paths, 4 if smoke else 200)
    assert not (set(neg_tree) & set(train_ds.cub_bg_train)), "val tree negatives leak into train"
    neg_coco_loader = C.make_loader(V2.NegImageDataset(neg_coco), batch_size=bs, shuffle=False)
    neg_tree_loader = C.make_loader(V2.NegImageDataset(neg_tree), batch_size=bs, shuffle=False)

    def make_loader(batch: int, epoch_samples: int):
        return R.make_epoch_loader(train_ds, batch, nw, drop_last=not smoke,
                                   epoch_samples=(0 if smoke else epoch_samples), seed=args.seed)

    def eval_fn(model):
        return evaluate_v4(model, val_loader, neg_coco_loader, neg_tree_loader, device)

    R.TARGET_KEYS = R.TARGET_KEYS + ("off1", "off2", "offw1", "offw2", "aux1", "aux2", "auxv")

    # ---- stage 0: teacher ----
    if args.skip_teacher and teacher_path.is_file():
        teacher = R.FPNTeacherNet(VARIANT, backbone="convnext_small", pretrained=False)
        R.load_model_ckpt(teacher, teacher_path)
        teacher.to(device).eval().requires_grad_(False)
        print(f"[teacher] loaded {teacher_path}", flush=True)
    else:
        teacher = R.FPNTeacherNet(VARIANT, backbone="convnext_small")
        t_loader = make_loader(teacher_bs, args.teacher_epoch_samples)
        R.train_teacher(teacher, t_loader, make_loss(spec, 0.5, 0.0), eval_fn, device,
                        epochs=t_epochs, lr=args.teacher_lr, use_amp=args.amp,
                        best_path=teacher_path, eval_every=args.eval_every,
                        max_steps=max_steps, auto_resume=not smoke)
        del t_loader

    # ---- stage 1: RepVGG student from the stock backbone ----
    student = RepPeopleV4Net(VARIANT, kd_dim=teacher.fpn_dim)
    base = C.p2q.Z8SkeletonNet(VARIANT, use_paf_aux=True)
    C.init_backbone_from_stock(base, VARIANT)
    student.load_from_z8net_state(base.state_dict())
    print("[init] stock backbone", flush=True)

    def after_epoch(ep: int, ema: R.ModelEMA):
        if ep not in mine_epochs:
            return None
        hard: List[Path] = []
        quantiles = {}
        for name, pool, scan, top in (("coco", train_ds.base_neg_coco, 6000, 1000),
                                      ("tree", train_ds.base_neg_tree, 2000, 300)):
            found, quantiles[name] = R.mine_hard_negatives(
                ema.module, pool, device, max_scan=16 if smoke else scan,
                top_k=8 if smoke else top, batch_size=bs, num_workers=nw, seed=args.seed + ep)
            hard += found
        train_ds.add_hard_negatives(hard, weight=4)
        (C.RUN_DIR / f"people_v4_hard_neg{tag}_ep{ep}.json").write_text(
            json.dumps({"quantiles": quantiles, "paths": [str(p) for p in hard]}),
            encoding="utf-8")
        return make_loader(bs, args.epoch_samples)      # fresh workers see the new pools

    loss_fn = make_loss(spec, 0.5, args.rank_weight)
    qat_loss_fn = make_loss(spec, 0.3, args.rank_weight)
    cosine = R._warm_cosine
    R._warm_cosine = partial(cosine, floor=args.final_lr / args.lr)
    loader = R.train_student(student, teacher, make_loader(bs, args.epoch_samples), loss_fn,
                             eval_fn, device, epochs=s_epochs, lr=args.lr, use_amp=args.amp,
                             best_path=rep_path, eval_every=args.eval_every,
                             max_steps=max_steps, warmup=3, after_epoch=after_epoch,
                             last_path=last_path,
                             resume_path=last_path if args.resume_student else None,
                             hnm_ds=train_ds)
    R._warm_cosine = cosine

    # ---- stage 2: fold + align + QAT + export ----
    R.load_model_ckpt(student, rep_path)
    deploy = student.to_deploy_z8net(verify_tol=1e-4)
    R.align_int16_dynamic_range(deploy, loader, device, n_batches=2 if smoke else 16)
    metrics = R.train_qat(deploy, teacher, loader, qat_loss_fn, eval_fn, device, epochs=q_epochs,
                          lr=args.qat_lr, best_path=qat_path, epoch_offset=s_epochs,
                          max_steps=max_steps)
    n_pos = 1 if smoke else min(12, len(val_ds))
    cal = [val_ds[int(i * len(val_ds) / n_pos)]["image"] for i in range(n_pos)]
    neg_cal = V2.NegImageDataset(V2._even_subset(neg_coco, 1 if smoke else 4))
    cal += [neg_cal[i]["image"] for i in range(len(neg_cal))]
    info = C.export_and_verify(deploy, VARIANT, out, [torch.stack(cal)], metrics=metrics)
    # the shared schema writer knows only the v3 names
    schema_path = Path(info["schema_path"])
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    schema["classes"] = {str(i): n for i, n in enumerate(CLASSES)}
    schema["schema_version"] = "people_v4"
    schema_path.write_text(json.dumps(schema, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[done] elapsed={time.time() - t_start:.1f}s export={info['path']} "
          f"size={info['size']:,} B checks={info['checks']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
