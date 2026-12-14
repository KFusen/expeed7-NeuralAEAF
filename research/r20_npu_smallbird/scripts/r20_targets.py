#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Stage R20 head-space targets, dual-teacher loss and audit rendering.

The pcnnp_744 head is a CenterNet-style grid:
  fine   2 anchors x 11 fields on 16x24 cells (stride 16 px)
  coarse 3 anchors x 11 fields on  8x12 cells (stride 32 px)
fields: 0..3 box (x, y, w, h), 4 objectness, 5..10 classes 0..5.
Consumer semantics used here (published wide_reference.c + Stage-S1 audit):
  slots 0/1 = head, 2/3 = eye, 4/5 = body.
"""
from __future__ import annotations

import math
import pathlib
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.dont_write_bytecode = True

HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
import r20_common as C  # noqa: E402

W, H = C.CANVAS_W, C.CANVAS_H
FINE_STRIDE, COARSE_STRIDE = 16.0, 32.0
FINE_SHAPE = (16, 24)
COARSE_SHAPE = (8, 12)
CLS_PAIR = {0: 1, 1: 0, 2: 3, 3: 2, 4: 5, 5: 4}
EPS = 1e-4


def _box_iou(a, b):
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def _pt_in_box(pt, box, pad=0.0):
    w, h = box[2] - box[0], box[3] - box[1]
    return (box[0] - pad * w <= pt[0] <= box[2] + pad * w and
            box[1] - pad * h <= pt[1] <= box[3] + pad * h)


def filter_sony_to_gt(items, labels, pad=0.15, iou_min=0.20, eye_radius=20.0):
    """Strictly keep Sony detections anchored to the CUB GT bird.

    This is the anti-leakage guard for the shared Sony Animal/Bird model: a
    pasted CUB bird on a COCO background can make Sony fire on a bear, zebra,
    human or foliage.  Only boxes whose centre lies in the padded GT bird body
    (or that overlap it by IoU >= 0.20) and eyes inside that ROI / within
    20 px of a GT eye are allowed into the student targets.
    """
    body = (labels or {}).get("body")
    if not body or body[2] <= body[0] or body[3] <= body[1]:
        return [], len(items)
    gt_eyes = (labels or {}).get("eyes") or []
    keep, dropped = [], 0
    for it in items:
        if it.get("kind") in ("body", "head"):
            b = it.get("box")
            if not b or b[2] <= b[0] or b[3] <= b[1]:
                dropped += 1
                continue
            c = [(b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0]
            if _pt_in_box(c, body, pad) or _box_iou(b, body) >= iou_min:
                keep.append(it)
            else:
                dropped += 1
        elif it.get("kind") == "eye":
            p = it.get("xy")
            if not p:
                dropped += 1
                continue
            near_gt = any(((p[0] - g[0]) ** 2 + (p[1] - g[1]) ** 2) ** 0.5
                          <= eye_radius for g in gt_eyes)
            if _pt_in_box(p, body, pad) or near_gt:
                keep.append(it)
            else:
                dropped += 1
        else:
            dropped += 1
    return keep, dropped


def _logit(p):
    p = min(max(float(p), 1e-4), 1.0 - 1e-4)
    return math.log(p / (1.0 - p))


def choose_anchor(box, cls):
    x0, y0, x1, y1 = box
    w = max(1.0, x1 - x0)
    h = max(1.0, y1 - y0)
    if cls in (2, 3):
        return 0, 0
    if max(w, h) <= 64.0:
        return 0, 1 if max(w, h) > 12.0 else 0
    best = None
    for a, (aw, ah) in enumerate(C.COARSE_ANCHORS):
        cost = abs(math.log(max(w, 1.0) / aw)) + abs(math.log(max(h, 1.0) / ah))
        if best is None or cost < best[0]:
            best = (cost, a)
    return 1, int(best[1])


def _anchor_candidates(box, cls):
    x0, y0, x1, y1 = box
    w = max(1.0, x1 - x0)
    h = max(1.0, y1 - y0)
    cands = []
    for stage in (0, 1):
        anchors = C.FINE_ANCHORS if stage == 0 else C.COARSE_ANCHORS
        for a, (aw, ah) in enumerate(anchors):
            cost = abs(math.log(w / aw)) + abs(math.log(h / ah))
            if cls in (2, 3):
                cost += 0.0 if (stage == 0 and a == 0) else 1.8
            elif max(w, h) <= 64.0:
                cost += 0.0 if stage == 0 else 0.8
            else:
                cost += 0.0 if stage == 1 else 0.8
            # prefer anchor 1 over anchor 0 for non-eye objects
            if cls not in (2, 3) and stage == 0 and a == 0:
                cost += 0.3
            cands.append((cost, stage, a))
    cands.sort()
    return cands


def build_targets(objects):
    """objects: list of dict(cls 0..5, box xyxy, conf).  Returns dict of arrays."""
    ft = {
        "obj": np.zeros((2,) + FINE_SHAPE, np.float32),
        "cls": np.zeros((2, 6) + FINE_SHAPE, np.float32),
        "box": np.zeros((2, 4) + FINE_SHAPE, np.float32),
        "mask": np.zeros((2,) + FINE_SHAPE, np.float32),
        "score": np.zeros((2,) + FINE_SHAPE, np.float32),
    }
    ct = {
        "obj": np.zeros((3,) + COARSE_SHAPE, np.float32),
        "cls": np.zeros((3, 6) + COARSE_SHAPE, np.float32),
        "box": np.zeros((3, 4) + COARSE_SHAPE, np.float32),
        "mask": np.zeros((3,) + COARSE_SHAPE, np.float32),
        "score": np.zeros((3,) + COARSE_SHAPE, np.float32),
    }
    occupied = {}
    # body/head first (large objects), then eyes, then soft Sony extras
    order = sorted(range(len(objects)),
                   key=lambda i: (objects[i]["cls"] in (2, 3),
                                  -(objects[i]["box"][2] - objects[i]["box"][0]) *
                                  (objects[i]["box"][3] - objects[i]["box"][1])))
    for oi in order:
        ob = objects[oi]
        cls = int(ob["cls"])
        x0, y0, x1, y1 = [float(v) for v in ob["box"]]
        if x1 <= x0 or y1 <= y0:
            continue
        cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
        bw, bh = x1 - x0, y1 - y0
        conf = float(min(max(ob.get("conf", 0.9), 0.02), 1.0))
        chosen = None
        for cost, stage, anchor in _anchor_candidates([x0, y0, x1, y1], cls):
            if stage == 0:
                rows, cols = FINE_SHAPE
                stride = FINE_STRIDE
                t = ft
                anchor_wh = C.FINE_ANCHORS[anchor]
            else:
                rows, cols = COARSE_SHAPE
                stride = COARSE_STRIDE
                t = ct
                anchor_wh = C.COARSE_ANCHORS[anchor]
            col = min(cols - 1, max(0, int(cx // stride)))
            row = min(rows - 1, max(0, int(cy // stride)))
            key = (stage, anchor, row, col)
            if key in occupied:
                continue
            if t["mask"][anchor, row, col] >= 1.0:
                continue
            chosen = (stage, anchor, row, col, t, anchor_wh, stride)
            break
        if chosen is None:
            continue
        stage, anchor, row, col, t, anchor_wh, stride = chosen
        occupied[(stage, anchor, row, col)] = cls
        u = min(max(cx / stride - col, 0.02), 0.98)
        v = min(max(cy / stride - row, 0.02), 0.98)
        g0 = _logit(u)
        g1 = _logit(v)
        g2 = min(max(math.log(max(bw, 1.0) / anchor_wh[0]), -3.0), 3.0)
        g3 = min(max(math.log(max(bh, 1.0) / anchor_wh[1]), -3.0), 3.0)
        t["box"][anchor, :, row, col] = [g0, g1, g2, g3]
        t["mask"][anchor, row, col] = 1.0
        t["score"][anchor, row, col] = conf
        t["obj"][anchor, row, col] = max(t["obj"][anchor, row, col], conf)
        t["cls"][anchor, cls, row, col] = max(t["cls"][anchor, cls, row, col], conf)
        aux = CLS_PAIR.get(cls)
        if aux is not None:
            t["cls"][anchor, aux, row, col] = max(
                t["cls"][anchor, aux, row, col], conf * 0.55)
    return {"fine": ft, "coarse": ct}


def to_torch(targets, device):
    out = {}
    for stage in ("fine", "coarse"):
        out[stage] = {k: torch.from_numpy(v).to(device)
                      for k, v in targets[stage].items()}
    return out


def split_head(fine, coarse):
    """(B,22,16,24)/(B,33,8,12) -> per-anchor obj/cls/box views."""
    b = fine.shape[0]
    f = fine.reshape(b, 2, 11, *FINE_SHAPE)
    c = coarse.reshape(b, 3, 11, *COARSE_SHAPE)
    return {
        "fine": {"box": f[:, :, 0:4], "obj": f[:, :, 4],
                 "cls": f[:, :, 5:11]},
        "coarse": {"box": c[:, :, 0:4], "obj": c[:, :, 4],
                   "cls": c[:, :, 5:11]},
    }


def dual_teacher_loss(fine, coarse, targets, v2_fine, v2_coarse,
                      anchor_weight=0.35, obj_weight=4.0, cls_weight=4.0,
                      box_weight=2.0, v2_weight=0.05, v2_mask_negatives=True,
                      sample_w=None, anchor_mult=None, is_neg=None,
                      neg_obj_weight=0.0, neg_obj_margin=0.25,
                      anchor_mask_mode="v2"):
    """GT/teacher hard targets + V2 anchor preservation in head space.

    The V2 anchor is masked so it preserves the low-confidence landscape and
    GT-positive cells, but does NOT fight the GT loss on V2 false positives
    (a cell where V2 objectness is high and the GT objectness is 0 is left to
    the hard negative loss).

    ``sample_w``      per-image weight for the GT terms (kind balancing).
    ``anchor_mult``   per-image multiplier for the V2 anchor (retention-critical
                      images such as negatives / clean / lowlight / blur).
    ``is_neg``        1.0 for pure COCO negative images.
    ``neg_obj_weight`` explicit margin penalty on negative-image objectness:
                      relu(sigmoid(obj) - margin)^2 summed per image.  Counters
                      the objectness inflation that raises 10_nonbird_neg FP.
    """
    split = split_head(fine, coarse)
    t = targets
    b = fine.shape[0]
    losses = {}
    obj_l = fine.new_zeros(())
    cls_l = fine.new_zeros(())
    box_l = fine.new_zeros(())
    for stage in ("fine", "coarse"):
        p = split[stage]
        tt = t[stage]
        obj_e = F.binary_cross_entropy_with_logits(
            p["obj"], tt["obj"], pos_weight=obj_l.new_tensor(obj_weight),
            reduction="none")
        cls_e = F.binary_cross_entropy_with_logits(
            p["cls"], tt["cls"], pos_weight=cls_l.new_tensor(cls_weight),
            reduction="none")
        if sample_w is None:
            obj_l = obj_l + obj_e.mean()
            cls_l = cls_l + cls_e.mean()
        else:
            obj_l = obj_l + (obj_e.flatten(1).mean(1) * sample_w).sum() / \
                sample_w.sum().clamp_min(1e-6)
            cls_l = cls_l + (cls_e.flatten(1).mean(1) * sample_w).sum() / \
                sample_w.sum().clamp_min(1e-6)
        m = tt["mask"] > 0.5
        if m.any():
            if sample_w is None:
                pred = p["box"].permute(0, 1, 3, 4, 2)[m]  # (N,4)
                tgt = tt["box"].permute(0, 1, 3, 4, 2)[m]
                box_l = box_l + F.smooth_l1_loss(pred, tgt, beta=0.5)
            else:
                box_all = F.smooth_l1_loss(
                    p["box"].permute(0, 1, 3, 4, 2),
                    tt["box"].permute(0, 1, 3, 4, 2),
                    beta=0.5, reduction="none").mean(-1)  # (B,A,H,W)
                mm = m.to(box_all.dtype)
                per = (box_all * mm).flatten(1).sum(1) / \
                    mm.flatten(1).sum(1).clamp_min(1.0)
                box_l = box_l + (per * sample_w).sum() / sample_w.sum().clamp_min(1e-6)
    losses["obj"] = obj_l
    losses["cls"] = cls_l
    losses["box"] = box_l * box_weight
    # V2 anchor on the raw 22/33 head tensors
    if v2_fine is not None:
        v2_l = fine.new_zeros(())
        v2_split = split_head(v2_fine, v2_coarse)
        for stage, pred, ref, n_anchor, shp in (
                ("fine", fine, v2_fine, 2, FINE_SHAPE),
                ("coarse", coarse, v2_coarse, 3, COARSE_SHAPE)):
            pm = pred.reshape(b, n_anchor, 11, *shp)
            rm = ref.reshape(b, n_anchor, 11, *shp)
            if anchor_mask_mode == "not_gt":
                # retention anchor never fights a GT-positive cell
                mask = (t[stage]["obj"] <= 0.5).to(pred.dtype)
            elif v2_mask_negatives:
                vo = v2_split[stage]["obj"].sigmoid()
                go = t[stage]["obj"]
                mask = ((vo < 0.5) | (go > 0.5)).to(pred.dtype)
            else:
                mask = pred.new_ones((b, n_anchor, *shp))
            elem = ((pm - rm) ** 2) * mask[:, :, None]
            per = elem.flatten(1).sum(1) / (mask.flatten(1).sum(1).clamp_min(1.0) * 11.0)
            if anchor_mult is None:
                v2_l = v2_l + per.mean()
            else:
                v2_l = v2_l + (per * anchor_mult).sum() / \
                    anchor_mult.sum().clamp_min(1e-6)
        losses["v2"] = v2_l * (v2_weight * anchor_weight)
    else:
        losses["v2"] = fine.new_zeros(())
    if is_neg is not None and neg_obj_weight > 0:
        pen = fine.new_zeros(())
        for stage in ("fine", "coarse"):
            prob = split[stage]["obj"].sigmoid()
            pen = pen + F.relu(prob - neg_obj_margin).pow(2).flatten(1).sum(1)
        losses["neg"] = ((pen * is_neg).sum() /
                         is_neg.sum().clamp_min(1.0)) * neg_obj_weight
    else:
        losses["neg"] = fine.new_zeros(())
    losses["total"] = (losses["obj"] + losses["cls"] + losses["box"] +
                       losses["v2"] + losses["neg"])
    return losses


# ---------------------------------------------------------------------------
# Audit rendering
# ---------------------------------------------------------------------------
def draw_audit_panel(canvas, labels, sony, v2_records, title):
    from PIL import Image, ImageDraw, ImageFont
    im = Image.fromarray(canvas, "RGB").copy()
    d = ImageDraw.Draw(im)
    font = ImageFont.truetype(r"C:\Windows\Fonts\segoeui.ttf", 11)
    # GT: body green, head orange, eyes magenta
    for k, col in (("body", (0, 255, 60)), ("head", (255, 190, 0))):
        b = labels.get(k)
        if b and b[2] > b[0] and b[3] > b[1]:
            d.rectangle(b, outline=col, width=2)
    for p in labels.get("eyes", []):
        d.ellipse([p[0] - 4, p[1] - 4, p[0] + 4, p[1] + 4],
                  outline=(255, 0, 220), width=2)
    # Sony: dashed cyan body/head, lime eye crosses
    for it in sony:
        kind = it["kind"]
        if kind in ("body", "head"):
            x0, y0, x1, y1 = it["xyxy"]
            col = (0, 230, 230) if kind == "body" else (255, 240, 80)
            for t in np.linspace(0, 1, 12, endpoint=False):
                xa = x0 + (x1 - x0) * t
                xb = x0 + (x1 - x0) * min(1.0, t + 0.045)
                d.line([xa, y0, xb, y0], fill=col, width=1)
                d.line([xa, y1, xb, y1], fill=col, width=1)
                ya = y0 + (y1 - y0) * t
                yb = y0 + (y1 - y0) * min(1.0, t + 0.045)
                d.line([x0, ya, x0, yb], fill=col, width=1)
                d.line([x1, ya, x1, yb], fill=col, width=1)
        elif kind == "eye":
            ex, ey = it["xy"]
            d.line([ex - 5, ey, ex + 5, ey], fill=(160, 255, 60), width=1)
            d.line([ex, ey - 5, ex, ey + 5], fill=(160, 255, 60), width=1)
    # V2 anchor boxes (decoded records), thin blue
    for r in v2_records[:8]:
        cx, cy, bw, bh, score, slot = r
        if score < 300:
            continue
        d.rectangle([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2],
                    outline=(80, 160, 255), width=1)
    d.rectangle([0, 0, W - 1, 15], fill=(0, 0, 0))
    d.text((3, 1), title, fill=(240, 240, 240), font=font)
    return im


def render_audit(panels, out_path, cols=6):
    from PIL import Image
    n = len(panels)
    rows = (n + cols - 1) // cols
    sheet = Image.new("RGB", (cols * W, rows * (H + 18)), (24, 24, 24))
    for i, (im, title) in enumerate(panels):
        x = (i % cols) * W
        y = (i // cols) * (H + 18)
        sheet.paste(im, (x, y))
        from PIL import ImageDraw, ImageFont
        d = ImageDraw.Draw(sheet)
        font = ImageFont.truetype(r"C:\Windows\Fonts\segoeui.ttf", 11)
        d.text((x + 3, y + H + 2), title, fill=(220, 220, 220), font=font)
    pathlib.Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)
    return sheet.size

