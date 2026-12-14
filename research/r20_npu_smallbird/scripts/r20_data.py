#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Stage R20 distant-small-bird dataset builder.

Goal: teach the pcnnp_744 head to fire body/head/eye cells for birds that
occupy 1%--6% of the 384x256 NPU canvas (the 7_small_gull / 9_ferry_scene
regime), including flying birds, flocks, branch occlusion and a canvas-shrink
(resample-loss) mode, while retaining normal-scale clean/lowlight/blur/backlit
behaviour and hard-negative background suppression.

Sources (all read-only):
  * CUB-200 official TRAIN rows for train, official VAL rows for val
    (never the official TEST split; the builder asserts id disjointness);
  * COCO val2017 images with no bird annotation, minus every one of the 105
    deployed 645-benchmark negatives (by COCO id *and* by file name);
  * the 645 benchmark frames, the backlit parrot photo and CUB test images are
    NEVER opened by this builder.

Everything is written below ``selftrain/stage_r20_npu_smallbird/cache/``.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

sys.dont_write_bytecode = True

HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
import r20_common as C  # noqa: E402

NATIVE_W, NATIVE_H = 960, 640
SX = NATIVE_W / C.CANVAS_W  # 2.5
SY = NATIVE_H / C.CANVAS_H  # 2.5
MODES = ("distant_perch", "distant_flight", "flock", "distant_branch",
         "distant_shrink", "clean", "lowlight", "blur", "backlit", "negative")

# flying-seabird CUB classes get extra weight in the flight sampler
FLIGHT_TAGS = ("albatross", "tern", "frigate", "gull", "booby", "pelican",
               "cormorant", "grebe", "eagle", "hawk", "kite", "osprey",
               "vulture", "falcon", "caracara")


def _rng(seed):
    return np.random.default_rng(int(seed))


def _load_rgb(path):
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def _crop_xyxy(im: Image.Image, box):
    x0, y0, x1, y1 = box
    return im.crop((int(round(x0)), int(round(y0)),
                    int(round(x1)), int(round(y1))))


def _feather_alpha(h, w, frac=0.12):
    a = np.ones((h, w), np.float32)
    fh = max(2, int(round(h * frac)))
    fw = max(2, int(round(w * frac)))
    ry = np.linspace(0.0, 1.0, fh, dtype=np.float32)
    rx = np.linspace(0.0, 1.0, fw, dtype=np.float32)
    a[:fh, :] *= ry[:, None]
    a[-fh:, :] *= ry[::-1, None]
    a[:, :fw] *= rx[None, :]
    a[:, -fw:] *= rx[::-1][None, :]
    return a


def _box_xyxy(b):
    return [float(b[0]), float(b[1]), float(b[0]) + float(b[2]),
            float(b[1]) + float(b[3])]


def _row_parts(row):
    bb = row.get("bird_box")
    if not bb or float(bb[2]) <= 1 or float(bb[3]) <= 1:
        return None
    body = _box_xyxy(bb)
    head = row.get("head_box")
    head = [float(v) for v in head] if head else None
    eyes = []
    for v in (row.get("eyes") or {}).values():
        if v is not None:
            eyes.append([float(v[0]), float(v[1])])
    return {"body": body, "head": head, "eyes": eyes}


def _map_box(box, crop_box, paste_xy, target_size):
    x0, y0, x1, y1 = box
    cx0, cy0, cx1, cy1 = crop_box
    tw, th = target_size
    sx = tw / max(1e-6, cx1 - cx0)
    sy = th / max(1e-6, cy1 - cy0)
    px, py = paste_xy
    return [px + (x0 - cx0) * sx, py + (y0 - cy0) * sy,
            px + (x1 - cx0) * sx, py + (y1 - cy0) * sy]


def _map_point(pt, crop_box, paste_xy, target_size):
    cx0, cy0, cx1, cy1 = crop_box
    tw, th = target_size
    sx = tw / max(1e-6, cx1 - cx0)
    sy = th / max(1e-6, cy1 - cy0)
    return [paste_xy[0] + (pt[0] - cx0) * sx, paste_xy[1] + (pt[1] - cy0) * sy]


def _background(path, rng, w=NATIVE_W, h=NATIVE_H):
    im = _load_rgb(path)
    iw, ih = im.size
    target_ar = w / h
    ar = iw / ih
    if ar > target_ar:
        nw = int(round(ih * target_ar))
        x0 = int(rng.integers(0, max(1, iw - nw)))
        box = (x0, 0, x0 + nw, ih)
    else:
        nh = int(round(iw / target_ar))
        y0 = int(rng.integers(0, max(1, ih - nh)))
        box = (0, y0, iw, y0 + nh)
    return im.crop(box).resize((w, h), Image.Resampling.LANCZOS)


def _bg_stats(im: Image.Image):
    a = np.asarray(im.resize((48, 32), Image.Resampling.BILINEAR), np.float32)
    top = a[:12]
    mean = a.reshape(-1, 3).mean(0)
    tmean = top.reshape(-1, 3).mean(0)
    return {"mean": mean, "top": tmean}


def _classify_bg(stats):
    r, g, b = stats["top"]
    br = float(stats["mean"].mean())
    if b > r + 10 and b > g - 2 and br > 70:
        return "sky"
    if g > r + 8 and g > b + 4:
        return "foliage"
    if b > r + 6 and br > 45:
        return "water"
    return "other"


def _rotate_patch(img: Image.Image, angle_deg: float):
    """Rotate a patch about its centre with expansion; return image + mapper.

    Forward map of a point p in the *input* patch:
        x' = cxo + c*(x-cx) + s*(y-cy)
        y' = cyo - s*(x-cx) + c*(y-cy)
    """
    if abs(angle_deg) < 0.25:
        return img, (lambda p: [float(p[0]), float(p[1])]), img.size
    w, h = img.size
    th = math.radians(angle_deg)
    c, s = math.cos(th), math.sin(th)
    ow = int(math.ceil(abs(w * c) + abs(h * s)))
    oh = int(math.ceil(abs(w * s) + abs(h * c)))
    cx, cy = w / 2.0, h / 2.0
    cxo, cyo = ow / 2.0, oh / 2.0
    # output->input matrix for PIL transform()
    a, b = c, -s
    d, e = s, c
    cc = cx - c * cxo + s * cyo
    ff = cy - s * cxo - c * cyo
    out = img.transform((ow, oh), Image.Transform.AFFINE, (a, b, cc, d, e, ff),
                        resample=Image.Resampling.BILINEAR)

    def fwd(p):
        x, y = float(p[0]), float(p[1])
        return [cxo + c * (x - cx) + s * (y - cy),
                cyo - s * (x - cx) + c * (y - cy)]

    return out, fwd, (ow, oh)


def _paste_patch(canvas, patch, crop_box, parts, paste_xy, alpha_frac=0.12,
                 flip=False, angle=0.0, mask="rect"):
    """Paste ``patch`` and return GT objects mapped into canvas coordinates.

    ``mask='rect'`` keeps a feathered rectangular patch (the compositing style
    of the deployed 7_small_gull frames).  ``mask='ellipse'`` fades the patch
    out radially so the CUB background around the bird does not read as a
    rectangular cue.
    """
    tw, th = patch.size
    if flip:
        patch = patch.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

        def flip_pt(p, w=tw):
            return [w - 1.0 - float(p[0]), float(p[1])]
    else:
        def flip_pt(p):
            return [float(p[0]), float(p[1])]

    patch, rot, _osz = _rotate_patch(patch, angle)
    ow, oh = patch.size
    if mask == "ellipse":
        # superellipse (n=6): rounded patch, corners faded, edge midpoints
        # opaque so wing tips near the body-box border survive
        yy, xx = np.mgrid[0:oh, 0:ow].astype(np.float32)
        rx, ry = 0.60 * ow, 0.60 * oh
        s = (np.abs(xx - (ow - 1) / 2.0) / rx) ** 6 + \
            (np.abs(yy - (oh - 1) / 2.0) / ry) ** 6
        alpha = np.clip((1.0 - s) / 0.22, 0.0, 1.0)[..., None]
    else:
        alpha = _feather_alpha(oh, ow, alpha_frac)[..., None]
    arr = np.asarray(patch, np.float32)
    px, py = int(paste_xy[0]), int(paste_xy[1])
    px = min(max(0, px), max(0, NATIVE_W - ow))
    py = min(max(0, py), max(0, NATIVE_H - oh))
    base = np.asarray(canvas, np.float32)
    # the rotated patch can be larger than the canvas: paste only the visible
    # intersection, but keep the full-patch (px,py) origin for GT mapping
    x0, y0 = px, py
    x1, y1 = min(NATIVE_W, px + ow), min(NATIVE_H, py + oh)
    if x1 <= x0 or y1 <= y0:
        return canvas, []
    ax0, ay0 = x0 - px, y0 - py
    roi = base[y0:y1, x0:x1]
    sub = arr[ay0:ay0 + (y1 - y0), ax0:ax0 + (x1 - x0)]
    al = alpha[ay0:ay0 + (y1 - y0), ax0:ax0 + (x1 - x0)]
    if mask != "rect":
        border = np.concatenate([sub[0], sub[-1], sub[:, 0], sub[:, -1]], 0)
        off = 0.7 * (roi.reshape(-1, 3).mean(0) - border.mean(0))
        sub = np.clip(sub + off[None, None, :], 0, 255)
    base[y0:y1, x0:x1] = sub * al + roi * (1.0 - al)
    canvas = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))

    def patch_pt(p):
        q = _map_point(p, crop_box, (0.0, 0.0), (tw, th))
        q = flip_pt(q)
        q = rot(q)
        return [q[0] + px, q[1] + py]

    def patch_box(b):
        pts = [patch_pt([b[0], b[1]]), patch_pt([b[2], b[1]]),
               patch_pt([b[2], b[3]]), patch_pt([b[0], b[3]])]
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        return [min(xs), min(ys), max(xs), max(ys)]

    objs = []
    body = patch_box(parts["body"])
    if body[2] > body[0] and body[3] > body[1]:
        objs.append({"cls": 4, "box": body, "conf": 0.95})
    if parts["head"]:
        hb = patch_box(parts["head"])
        if hb[2] > hb[0] and hb[3] > hb[1]:
            objs.append({"cls": 1, "box": hb, "conf": 0.95})
    for eye in parts["eyes"]:
        p = patch_pt(eye)
        hw = max(8.0, (parts["head"][2] - parts["head"][0]) if parts["head"] else 20.0)
        er = max(4.0, min(10.0, 0.12 * hw * (ow / max(1.0, tw))))
        if 0 <= p[0] < NATIVE_W and 0 <= p[1] < NATIVE_H:
            objs.append({"cls": 3, "box": [p[0] - er, p[1] - er, p[0] + er, p[1] + er],
                         "conf": 0.95})
    return canvas, objs


def _bird_patch(row, area_frac, rng, max_side=430.0):
    """CUB bird crop resized so the body box covers ``area_frac`` of the canvas."""
    parts = _row_parts(row)
    if parts is None:
        return None
    path = C.PROJ / row["image_path"]
    if not path.is_file():
        return None
    im = _load_rgb(path)
    W, H = im.size
    bx0, by0, bx1, by1 = parts["body"]
    bw = max(2.0, bx1 - bx0)
    bh = max(2.0, by1 - by0)
    # native body size that gives the requested canvas area fraction
    area_native = area_frac * NATIVE_W * NATIVE_H
    tw_body = math.sqrt(area_native * bw / bh)
    th_body = tw_body * bh / bw
    sc = min(1.0, max_side / tw_body, max_side / th_body)
    tw_body *= sc
    th_body *= sc
    m = float(rng.uniform(0.04, 0.13))
    cx0 = max(0.0, bx0 - m * bw)
    cy0 = max(0.0, by0 - m * bh)
    cx1 = min(float(W), bx1 + m * bw)
    cy1 = min(float(H), by1 + m * bh)
    crop = im.crop((int(round(cx0)), int(round(cy0)),
                    int(round(cx1)), int(round(cy1))))
    cw, ch = crop.size
    tw = max(8, int(round(tw_body * cw / max(1e-6, bx1 - bx0))))
    th = max(8, int(round(th_body * ch / max(1e-6, by1 - by0))))
    tw = min(tw, int(NATIVE_W * 0.86))
    th = min(th, int(NATIVE_H * 0.86))
    crop = crop.resize((tw, th), Image.Resampling.LANCZOS)
    return crop, (cx0, cy0, cx0 + cw, cy0 + ch), parts


def _draw_branches(im, body_canvas, rng, n_main=2, n_twigs=7):
    d = ImageDraw.Draw(im, "RGBA")
    x0, y0, x1, y1 = body_canvas
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    span = max(10.0, x1 - x0, y1 - y0)
    for i in range(int(n_main)):
        ang = rng.uniform(-0.7, 0.7) + (0.0 if i % 2 == 0 else math.pi / 2)
        length = span * rng.uniform(1.2, 2.6)
        dx, dy = math.cos(ang) * length / 2, math.sin(ang) * length / 2
        offx = rng.uniform(-0.30, 0.30) * span
        offy = rng.uniform(-0.30, 0.30) * span
        col = (int(rng.integers(18, 58)), int(rng.integers(14, 46)),
               int(rng.integers(6, 30)), 240)
        w = max(1, int(round(span * rng.uniform(0.035, 0.10))))
        d.line([cx + offx - dx, cy + offy - dy, cx + offx + dx, cy + offy + dy],
               fill=col, width=w)
        for j in range(max(1, n_twigs // max(1, n_main))):
            t = rng.uniform(0.15, 0.85)
            px = cx + offx - dx + t * 2 * dx
            py = cy + offy - dy + t * 2 * dy
            ta = ang + rng.uniform(-1.1, 1.1)
            tl = span * rng.uniform(0.15, 0.55)
            d.line([px, py, px + math.cos(ta) * tl, py + math.sin(ta) * tl],
                   fill=col, width=max(1, w // 2))
    return im


def _draw_foliage(im, body_canvas, rng, scale=1.0):
    d = ImageDraw.Draw(im, "RGBA")
    x0, y0, x1, y1 = body_canvas
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    span = max(10.0, x1 - x0, y1 - y0) * scale
    for i in range(int(rng.integers(6, 16))):
        px = cx + rng.uniform(-0.9, 0.9) * span
        py = cy + rng.uniform(-0.8, 1.0) * span
        rx = rng.uniform(0.04, 0.14) * span
        ry = rx * rng.uniform(0.35, 1.2)
        ang = rng.uniform(0, math.pi)
        col = (int(rng.integers(18, 90)), int(rng.integers(55, 150)),
               int(rng.integers(12, 70)), int(rng.integers(120, 220)))
        pts = []
        for t in np.linspace(0, 2 * np.pi, 14, endpoint=False):
            ex, ey = rx * math.cos(t), ry * math.sin(t)
            pts.append((px + ex * math.cos(ang) - ey * math.sin(ang),
                        py + ex * math.sin(ang) + ey * math.cos(ang)))
        d.polygon(pts, fill=col)
    return im


def _glow(canvas, body, strength=0.35):
    yy, xx = np.mgrid[0:NATIVE_H, 0:NATIVE_W]
    cx = (body[0] + body[2]) / 2
    cy = (body[1] + body[3]) / 2
    sig = max(body[2] - body[0], body[3] - body[1]) * 2.2
    glow = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sig * sig))
    a = np.asarray(canvas, np.float32)
    a = a * (1.0 - strength * glow[..., None]) + 255.0 * 0.75 * glow[..., None]
    a = (np.clip(a, 0, 255) - 128.0) * 0.62 + 128.0
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def _student_from_native(im: Image.Image):
    return np.asarray(im.convert("RGB").resize(
        (C.CANVAS_W, C.CANVAS_H), Image.Resampling.BILINEAR), np.uint8).copy()


def _scale_labels(objs):
    sx = C.CANVAS_W / NATIVE_W
    sy = C.CANVAS_H / NATIVE_H
    out = []
    for o in objs:
        b = [o["box"][0] * sx, o["box"][1] * sy,
             o["box"][2] * sx, o["box"][3] * sy]
        out.append({"cls": int(o["cls"]), "box": b, "conf": float(o["conf"])})
    head = next((o["box"] for o in out if o["cls"] == 1), None)
    body = next((o["box"] for o in out if o["cls"] == 4), None)
    hw = (head[2] - head[0]) if head else (
        0.45 * (body[2] - body[0]) if body else 12.0)
    er = max(3.0, min(9.0, 0.15 * hw))
    for o in out:
        if o["cls"] != 3:
            continue
        cx = (o["box"][0] + o["box"][2]) / 2.0
        cy = (o["box"][1] + o["box"][3]) / 2.0
        o["box"] = [cx - er, cy - er, cx + er, cy + er]
    return out


def _labels_dict(objs_canvas):
    """Legacy GT view used by the training targets (body/head/eyes)."""
    body = head = None
    eyes = []
    for o in objs_canvas:
        if o["cls"] == 4 and body is None:
            body = o["box"]
        elif o["cls"] == 1 and head is None:
            head = o["box"]
        elif o["cls"] == 3:
            eyes.append([(o["box"][0] + o["box"][2]) / 2,
                         (o["box"][1] + o["box"][3]) / 2])
    return {"body": body, "head": head, "eyes": eyes}


def compose_distant(row, seed, mode, bg_path, rng=None):
    rng = rng or _rng(seed)
    parts = _row_parts(row)
    if parts is None:
        return None
    bg = _background(bg_path, _rng(seed ^ 0x5BD1E995))
    canvas = bg
    all_objs = []
    if mode == "flock":
        n = int(rng.integers(2, 5))
        cells = [(0, 0), (1, 0), (0, 1), (1, 1)]
        _rng(seed ^ 0x9E3779B9).shuffle(cells)
        for k in range(n):
            area = float(rng.uniform(0.012, 0.045))
            bp = _bird_patch(row, area, _rng(seed + 101 * k),
                             max_side=260.0)
            if bp is None:
                continue
            patch, crop_box, p = bp
            cw, ch = patch.size
            gx, gy = cells[k]
            px = int((gx + rng.uniform(0.10, 0.90)) * NATIVE_W - cw / 2)
            py = int((gy + rng.uniform(0.10, 0.90)) * NATIVE_H - ch / 2)
            ang = float(rng.uniform(-28, 28))
            msk = "ellipse" if rng.random() < 0.70 else "rect"
            canvas, objs = _paste_patch(canvas, patch, crop_box, p, (px, py),
                                        alpha_frac=0.10, flip=bool(rng.integers(0, 2)),
                                        angle=ang, mask=msk)
            all_objs.extend(objs)
    else:
        if mode == "distant_flight":
            area = float(rng.uniform(0.012, 0.058))
        elif mode == "distant_branch":
            area = float(rng.uniform(0.010, 0.050))
        elif mode == "distant_shrink":
            area = float(rng.uniform(0.040, 0.070))
        elif mode in ("lowlight", "blur", "backlit"):
            area = float(rng.uniform(0.040, 0.180))
        else:
            area = float(rng.uniform(0.010, 0.060))
        bp = _bird_patch(row, area, _rng(seed ^ 0x9E3779B9))
        if bp is None:
            return None
        patch, crop_box, p = bp
        cw, ch = patch.size
        # keep the whole body box inside the canvas
        bw = max(1.0, p["body"][2] - p["body"][0])
        bh = max(1.0, p["body"][3] - p["body"][1])
        sc = cw / max(1e-6, crop_box[2] - crop_box[0])
        body_w, body_h = bw * sc, bh * sc
        px = int(rng.uniform(6, max(7, NATIVE_W - body_w - 6)) - 4)
        py = int(rng.uniform(6, max(7, NATIVE_H - body_h - 6)) - 4)
        px = min(max(0, px), max(0, NATIVE_W - cw))
        py = min(max(0, py), max(0, NATIVE_H - ch))
        if mode == "distant_flight":
            ang = float(rng.uniform(-28, 28))
            flip = bool(rng.integers(0, 2))
        else:
            ang = float(rng.uniform(-10, 10))
            flip = bool(rng.integers(0, 2))
        if mode == "backlit":
            # glow is applied after paste, using the canvas-space body
            pass
        if mode in ("lowlight", "blur", "backlit"):
            msk = "rect"
        else:
            msk = "ellipse" if rng.random() < 0.70 else "rect"
        canvas, objs = _paste_patch(canvas, patch, crop_box, p, (px, py),
                                    alpha_frac=0.12, flip=flip, angle=ang, mask=msk)
        all_objs.extend(objs)
        body_canvas = None
        for o in objs:
            if o["cls"] == 4:
                body_canvas = o["box"]
                break
        if body_canvas is not None and mode == "distant_branch":
            if rng.random() < 0.75:
                canvas = _draw_branches(canvas, body_canvas,
                                        _rng(seed ^ 0xB5297A4D),
                                        n_main=int(rng.integers(1, 4)))
            if rng.random() < 0.55:
                canvas = _draw_foliage(canvas, body_canvas,
                                       _rng(seed ^ 0x68E31DA4), scale=1.0)
        if body_canvas is not None and mode == "distant_shrink":
            canvas = _shrink_wrap(canvas, _rng(seed ^ 0x1B56C4E9))
    if mode == "lowlight":
        gain = float(rng.uniform(0.24, 0.46))
        noise = float(rng.uniform(3.0, 7.0))
        a = np.asarray(canvas, np.float32) * gain
        a = a + _rng(seed ^ 0x1B56C4E9).normal(0.0, noise, a.shape).astype(np.float32)
        canvas = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    if mode == "blur":
        canvas = canvas.filter(ImageFilter.GaussianBlur(
            radius=float(rng.uniform(1.0, 2.4))))
    if mode == "backlit":
        body = next((o["box"] for o in all_objs if o["cls"] == 4), None)
        if body is not None:
            canvas = _glow(canvas, body, 0.35)
            a = np.asarray(canvas, np.float32)
            yy0, yy1 = max(0, int(body[1])), min(NATIVE_H, int(body[3]))
            xx0, xx1 = max(0, int(body[0])), min(NATIVE_W, int(body[2]))
            a[yy0:yy1, xx0:xx1] *= 0.72
            canvas = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    if mode == "distant_flight" and rng.random() < 0.55:
        canvas = canvas.filter(ImageFilter.GaussianBlur(
            radius=float(rng.uniform(0.4, 1.2))))
    if not all_objs:
        return None
    return canvas, all_objs


def _shrink_wrap(canvas, rng):
    """Render the composition at 62% resolution, then upsample it back.

    Geometry is unchanged in normalised coordinates (uniform scale about the
    origin), so the GT stays valid; only the resample loss is new.
    """
    w2 = max(8, int(round(NATIVE_W * 0.62)))
    h2 = max(8, int(round(NATIVE_H * 0.62)))
    small = canvas.resize((w2, h2), Image.Resampling.LANCZOS)
    return small.resize((NATIVE_W, NATIVE_H), Image.Resampling.BILINEAR)


def compose_clean(row, seed):
    parts = _row_parts(row)
    if parts is None:
        return None
    im = _load_rgb(C.PROJ / row["image_path"])
    W, H = im.size
    native = im.resize((NATIVE_W, NATIVE_H), Image.Resampling.LANCZOS)
    sx = NATIVE_W / W
    sy = NATIVE_H / H
    objs = []
    if parts["body"]:
        b = parts["body"]
        objs.append({"cls": 4, "box": [b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy],
                     "conf": 0.95})
    if parts["head"]:
        hb = parts["head"]
        objs.append({"cls": 1, "box": [hb[0] * sx, hb[1] * sy, hb[2] * sx, hb[3] * sy],
                     "conf": 0.95})
    hw = max(8.0, (parts["head"][2] - parts["head"][0]) if parts["head"] else 20.0)
    er = max(4.0, min(10.0, 0.12 * hw)) * sx
    for e in parts["eyes"]:
        p = [e[0] * sx, e[1] * sy]
        objs.append({"cls": 3, "box": [p[0] - er, p[1] - er, p[0] + er, p[1] + er],
                     "conf": 0.95})
    return native, objs


def make_negative(bg_path, seed, rng, draw_hard=True):
    im = _background(bg_path, _rng(seed ^ 0x5BD1E995))
    if draw_hard and rng.random() < 0.55:
        r = _rng(seed ^ 0xB5297A4D)
        # branch textures anywhere on the frame, no bird
        d = ImageDraw.Draw(im, "RGBA")
        for i in range(int(r.integers(2, 6))):
            x0 = int(r.uniform(0, NATIVE_W))
            y0 = int(r.uniform(0, NATIVE_H))
            length = int(r.uniform(120, 520))
            ang = float(r.uniform(-0.6, 0.6)) + (0.0 if i % 2 == 0 else math.pi / 2)
            x1 = x0 + math.cos(ang) * length
            y1 = y0 + math.sin(ang) * length
            col = (int(r.integers(15, 60)), int(r.integers(12, 48)),
                   int(r.integers(6, 32)), 235)
            d.line([x0, y0, x1, y1], fill=col, width=int(r.integers(2, 13)))
            for j in range(int(r.integers(2, 7))):
                t = r.uniform(0.2, 0.8)
                px = x0 + (x1 - x0) * t
                py = y0 + (y1 - y0) * t
                ta = ang + r.uniform(-1.1, 1.1)
                tl = r.uniform(20, 140)
                d.line([px, py, px + math.cos(ta) * tl, py + math.sin(ta) * tl],
                       fill=col, width=max(1, int(r.integers(1, 4))))
    return im, []


def _coco_index():
    d = json.loads(C.BENCH_JSON.read_text(encoding="utf-8"))
    excl_ids = {int(r.get("coco_id") or 0) for r in d["dataset"]["negative_files"]}
    excl_ids.discard(0)
    excl_names = {pathlib.Path(r["path"]).name for r in d["dataset"]["negative_files"]}
    inst = json.loads((C.COCO_ANN / "annotations/instances_val2017.json").read_text())
    bird_cat = None
    for c in inst["categories"]:
        if c["name"] == "bird":
            bird_cat = int(c["id"])
    bird_ids = set()
    for a in inst["annotations"]:
        if int(a["category_id"]) == bird_cat:
            bird_ids.add(int(a["image_id"]))
    rows = []
    for im in inst["images"]:
        iid = int(im["id"])
        name = im["file_name"]
        if iid in excl_ids or name in excl_names or iid in bird_ids:
            continue
        p = C.COCO_ROOT / name
        if p.is_file():
            rows.append((iid, str(p), name))
    rows.sort()
    return rows, {"excluded_ids": len(excl_ids), "excluded_names": len(excl_names),
                  "bird_image_ids": len(bird_ids), "available_negatives": len(rows)}


def build(args):
    cub_train = C.read_jsonl(C.BIRD_HEAD_ROOT / "bird_head_train.jsonl")
    cub_val = C.read_jsonl(C.BIRD_HEAD_ROOT / "bird_head_val.jsonl")
    cub_test = C.read_jsonl(C.BIRD_HEAD_ROOT / "bird_head_test.jsonl")
    tr_ids = {int(r["image_id"]) for r in cub_train}
    va_ids = {int(r["image_id"]) for r in cub_val}
    te_ids = {int(r["image_id"]) for r in cub_test}
    if (tr_ids & te_ids) or (va_ids & te_ids) or (tr_ids & va_ids):
        raise RuntimeError("CUB split overlap")
    print(f"[cub] train={len(cub_train)} val={len(cub_val)} test={len(cub_test)} "
          f"ids train/val/test={len(tr_ids)}/{len(va_ids)}/{len(te_ids)} disjoint")
    neg_rows, coco_info = _coco_index()
    print(f"[coco] non-bird negatives available={len(neg_rows)} "
          f"(excluded {coco_info['excluded_ids']} bench ids / "
          f"{coco_info['excluded_names']} bench names)")
    if not neg_rows:
        raise RuntimeError("no COCO backgrounds")

    tr = list(_rng(20261212).permutation(len(cub_train)))
    va = list(_rng(20261213).permutation(len(cub_val)))
    te = list(_rng(20261214).permutation(len(cub_test)))
    nb = list(_rng(20261215).permutation(len(neg_rows)))

    # classify backgrounds once (sky / water / foliage / other)
    bg_stats = []
    for k, (_iid, p, _name) in enumerate(neg_rows):
        try:
            st = _bg_stats(_load_rgb(p))
            bg_stats.append(_classify_bg(st))
        except Exception:
            bg_stats.append("other")
    by_class = {}
    for k, c in enumerate(bg_stats):
        by_class.setdefault(c, []).append(k)
    print(f"[bg] classes={ {k: len(v) for k, v in by_class.items()} }")
    pools = {k: list(v) for k, v in by_class.items()}

    def bg_for(kind, rng):
        if kind in ("distant_flight", "flock"):
            pref = ["sky", "water", "other"]
        elif kind in ("distant_branch", "distant_perch"):
            pref = ["foliage", "water", "other", "sky"]
        else:
            pref = ["other", "foliage", "water", "sky"]
        for c in pref:
            if pools.get(c):
                return neg_rows[pools[c][int(rng.integers(0, len(pools[c]))) ]][1]
        return neg_rows[int(rng.integers(0, len(neg_rows)))][1]

    def flight_rows():
        out = [r for r in cub_train if any(t in r["class_name"].lower()
                                           for t in FLIGHT_TAGS)]
        return out or cub_train

    counts = {"distant_perch": args.n_perch, "distant_flight": args.n_flight,
              "flock": args.n_flock, "distant_branch": args.n_branch,
              "distant_shrink": args.n_shrink, "clean": args.n_clean,
              "lowlight": args.n_lowlight, "blur": args.n_blur,
              "backlit": args.n_backlit}
    entries = []
    train_imgs = []
    idx = 0
    fly = flight_rows()
    # deterministic round-robin so every batch sees a mix of all modes
    mode_plan = []
    done = {m: 0 for m in counts}
    while len(mode_plan) < sum(counts.values()):
        for mode, n in counts.items():
            if done[mode] < n:
                mode_plan.append(mode)
                done[mode] += 1
    for k, mode in enumerate(mode_plan):
        if mode == "clean":
            row = cub_train[tr[k % len(tr)]]
            got = compose_clean(row, 20261220 + k)
            if got is None:
                continue
            native, objs = got
        else:
            if mode == "distant_flight":
                row = fly[k % len(fly)]
            elif mode == "flock":
                row = fly[(k * 3 + 1) % len(fly)]
            else:
                row = cub_train[tr[(k * 7 + 3) % len(tr)]]
            bg = bg_for(mode, _rng(20261221 + k))
            got = compose_distant(row, 20261220 + 1013 * k, mode, bg,
                                  _rng(20261222 + 37 * k))
            if got is None:
                continue
            native, objs = got
        canvas = _student_from_native(native)
        train_imgs.append(canvas)
        objs_c = _scale_labels(objs)
        labels = _labels_dict(objs_c)
        entries.append({
            "index": idx, "split": "train", "kind": mode,
            "sample_id": f"r20_{mode}_{idx:05d}",
            "cub_image_id": int(row["image_id"]),
            "cub_path": str(row["image_path"]),
            "bg_path": None if mode == "clean" else str(bg),
            "labels": labels,
            "objects": objs_c,
            "native_size": [NATIVE_W, NATIVE_H],
            "student_shape": [C.CANVAS_H, C.CANVAS_W, 3],
        })
        if len(entries) % 500 == 0:
            print(f"[train] {len(entries)} composed", flush=True)
        idx += 1
    # negatives
    for k in range(args.n_neg):
        rng = _rng(20261230 + 1013 * k)
        p = bg_for("negative", rng)
        im, _ = make_negative(p, 20261230 + 1013 * k, rng)
        train_imgs.append(_student_from_native(im))
        entries.append({
            "index": idx, "split": "train", "kind": "negative",
            "sample_id": f"r20_negative_{k:05d}",
            "cub_image_id": -1, "bg_path": str(p),
            "labels": {"body": None, "head": None, "eyes": []},
            "objects": [], "native_size": [NATIVE_W, NATIVE_H],
            "student_shape": [C.CANVAS_H, C.CANVAS_W, 3],
        })
        idx += 1

    # -------- validation split (CUB official val rows only) -------------------
    val_plan = (["distant_perch"] * 90 + ["distant_flight"] * 50 +
                ["distant_branch"] * 40 + ["clean"] * 30 +
                ["lowlight"] * 20 + ["blur"] * 20)
    vals = []
    val_imgs = []
    for k, mode in enumerate(val_plan):
        if mode == "clean":
            row = cub_val[va[k % len(va)]]
            got = compose_clean(row, 20270101 + k)
        else:
            row = cub_val[va[(k * 7 + 5) % len(va)]]
            bg = bg_for(mode, _rng(20270102 + k))
            got = compose_distant(row, 20270101 + 1013 * k, mode, bg,
                                  _rng(20270103 + 37 * k))
        if got is None:
            continue
        native, objs = got
        val_imgs.append(_student_from_native(native))
        objs_c = _scale_labels(objs)
        vals.append({"index": len(vals), "split": "val", "kind": mode,
                     "sample_id": f"r20v_{mode}_{len(vals):05d}",
                     "cub_image_id": int(row["image_id"]),
                     "labels": _labels_dict(objs_c), "objects": objs_c,
                     "native_size": [NATIVE_W, NATIVE_H],
                     "student_shape": [C.CANVAS_H, C.CANVAS_W, 3]})
    for k in range(args.n_neg_val):
        rng = _rng(20270200 + 1013 * k)
        p = bg_for("negative", rng)
        im, _ = make_negative(p, 20270200 + 1013 * k, rng)
        val_imgs.append(_student_from_native(im))
        vals.append({"index": len(vals), "split": "val", "kind": "negative",
                     "sample_id": f"r20v_negative_{k:05d}",
                     "cub_image_id": -1, "bg_path": str(p),
                     "labels": {"body": None, "head": None, "eyes": []},
                     "objects": [], "native_size": [NATIVE_W, NATIVE_H],
                     "student_shape": [C.CANVAS_H, C.CANVAS_W, 3]})

    _write_split(entries, train_imgs, "train")
    _write_split(vals, val_imgs, "val")
    manifest = {
        "schema": "stage-r20/dataset-v1",
        "seed": 20261220,
        "target_domain": "birds at 1%-6% of the 384x256 canvas; flying/flock/"
                           "branch-occluded/canvas-shrink + retention modes",
        "cub": {"train_rows": len(cub_train), "val_rows": len(cub_val),
                "test_rows": len(cub_test),
                "train_ids": len(tr_ids), "val_ids": len(va_ids),
                "test_ids": len(te_ids), "test_ids_used_in_training": 0},
        "coco": coco_info,
        "counts": {k: sum(1 for e in entries if e["kind"] == k) for k in MODES},
        "val_counts": {k: sum(1 for e in vals if e["kind"] == k) for k in MODES},
        "train_total": len(entries), "val_total": len(vals),
        "flight_classes": FLIGHT_TAGS,
        "leakage_guard": (
            "CUB train/val only. The CUB official test split, the 645 benchmark "
            "frames and the backlit parrot photo are never opened by this builder. "
            "COCO backgrounds exclude every deployed 105-negative benchmark image "
            "by id and by file name."),
    }
    C.write_json(C.CACHE / "dataset_manifest.json", manifest)
    print(json.dumps(manifest["counts"], indent=2))
    print(json.dumps({"val": manifest["val_counts"], "total": len(entries)}))
    return 0


def _write_split(entries, images, name):
    out = C.CACHE / name
    out.mkdir(parents=True, exist_ok=True)
    n = len(entries)
    if len(images) != n:
        raise RuntimeError(f"{name}: {len(images)} images != {n} entries")
    imgs = np.lib.format.open_memmap(out / "images_u8.npy", mode="w+",
                                     dtype=np.uint8,
                                     shape=(n, C.CANVAS_H, C.CANVAS_W, 3))
    for i in range(n):
        imgs[i] = images[i]
    imgs.flush()
    del imgs
    (out / "meta.json").write_text(json.dumps(entries, indent=1) + "\n",
                                   encoding="utf-8")
    print(f"[{name}] wrote {n} samples -> {out} "
          f"({n * C.CANVAS_H * C.CANVAS_W * 3 / 1e6:.1f} MB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-perch", type=int, default=1100)
    ap.add_argument("--n-flight", type=int, default=900)
    ap.add_argument("--n-flock", type=int, default=400)
    ap.add_argument("--n-branch", type=int, default=500)
    ap.add_argument("--n-shrink", type=int, default=200)
    ap.add_argument("--n-clean", type=int, default=300)
    ap.add_argument("--n-lowlight", type=int, default=250)
    ap.add_argument("--n-blur", type=int, default=250)
    ap.add_argument("--n-backlit", type=int, default=150)
    ap.add_argument("--n-neg", type=int, default=550)
    ap.add_argument("--n-neg-val", type=int, default=50)
    args = ap.parse_args()
    return build(args)


if __name__ == "__main__":
    raise SystemExit(main())
