#!/usr/bin/env python3
"""4-rotation (0/90/180/270 deg) Bird v4 Teacher pseudo-labeler for real
acrobatic / upside-down / hanging / climbing / diving bird photos.

Why 4-rotation consensus?
When a bird hangs completely upside down (e.g. White-eye dipping beak into a
flower), a 0-deg-only pass can confuse the upturned tail/rump with an upright
head_box.  Running the 99.5% Bird v4 Teacher at 0, 90, 180, and 270 degrees,
selecting the rotation with the highest anatomically consistent head cluster
(eye + beak/crown + head_box all agreeing inside the body box), and rotating
those exact coordinates BACK into the original image orientation yields clean,
non-inverted ground truth for upside-down birds.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("TORCH_HOME", os.path.join(os.environ.get("Z8_TRAIN_ROOT", "."), "cache", "torch"))
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as C
import train_bird_skeleton_v4 as T
from train_people_skeleton_v2 import _fast_to_np2k_input

R = T.R
ROOT = Path(os.environ.get("Z8_TRAIN_ROOT", ".")) / "datasets" / "acrobatic_birds"
META = ROOT / "raw_meta.json"
OUT_JSON = ROOT / "manifest_v4_4rot.json"
TEACHER_CKPT = Path(os.environ.get("Z8_TRAIN_ROOT", ".")) / "runs" / "bird_v4_teacher_best.pt"

W, H = T.W, T.H  # 384, 256


def rot_img_pil(im: Image.Image, k90: int) -> Image.Image:
    """Counter-clockwise rotation by k90 * 90 degrees."""
    if k90 == 0:
        return im
    return im.rotate(k90 * 90, expand=True)


def inv_rot_pt(x: float, y: float, rw: int, rh: int, k90: int) -> Tuple[float, float]:
    """Map point (x, y) from image rotated CCW by k90*90 deg back to original."""
    # Original has size (ow, oh). After CCW rot by 90: rw=oh, rh=ow,
    # x_rot = y_orig, y_rot = ow - 1 - x_orig  =>  x_orig = rh - 1 - y_rot, y_orig = x_rot
    if k90 == 0:
        return x, y
    if k90 == 1:  # 90 CCW
        return rh - 1.0 - y, x
    if k90 == 2:  # 180
        return rw - 1.0 - x, rh - 1.0 - y
    # 270 CCW (90 CW): x_rot = oh - 1 - y_orig, y_rot = x_orig => x_orig = y_rot, y_orig = rw - 1 - x_rot
    return y, rw - 1.0 - x


def inv_rot_box(cx: float, cy: float, bw: float, bh: float, rw: int, rh: int, k90: int) -> Tuple[float, float, float, float]:
    """Return (x1, y1, w, h) in original image coordinates."""
    ox, oy = inv_rot_pt(cx, cy, rw, rh, k90)
    if k90 in (1, 3):
        bw, bh = bh, bw
    return ox - bw / 2.0, oy - bh / 2.0, bw, bh


def score_head_cluster(dets: Dict[int, List[tuple]]) -> Tuple[float, Optional[dict]]:
    """Score best anatomically consistent bird in 384x256 space."""
    bodies = [d for d in dets[7] if d[0] >= 0.45]
    if not bodies:
        return -1.0, None
    best_sc = -1.0
    best_pack = None
    for b in bodies[:2]:
        bs, bcx, bcy, bw, bh = b
        bx1, by1, bx2, by2 = bcx - 0.62 * bw, bcy - 0.62 * bh, bcx + 0.62 * bw, bcy + 0.62 * bh

        def inside(d):
            return bx1 <= d[1] <= bx2 and by1 <= d[2] <= by2

        eyes = [d for d in dets[0] if d[0] >= 0.40 and inside(d)]
        heads = [d for d in dets[1] if d[0] >= 0.35 and inside(d)]
        beaks = [d for d in dets[2] if d[0] >= 0.35 and inside(d)]
        crowns = [d for d in dets[3] if d[0] >= 0.35 and inside(d)]
        wings = [d for d in dets[4] if d[0] >= 0.35 and inside(d)]
        legs = [d for d in dets[5] if d[0] >= 0.35 and inside(d)]
        tails = [d for d in dets[6] if d[0] >= 0.35 and inside(d)]

        if not eyes:
            continue
        for e in eyes[:2]:
            es, ex, ey = e[0], e[1], e[2]
            b_ok = [d for d in beaks if math.hypot(d[1] - ex, d[2] - ey) <= 42.0]
            c_ok = [d for d in crowns if math.hypot(d[1] - ex, d[2] - ey) <= 36.0]
            h_ok = [d for d in heads if abs(ex - d[1]) <= 0.60 * d[3] and abs(ey - d[2]) <= 0.60 * d[4]]
            if not (b_ok or c_ok or h_ok):
                continue
            sc = (
                bs
                + 1.6 * es
                + (0.9 * h_ok[0][0] if h_ok else 0.0)
                + (0.8 * b_ok[0][0] if b_ok else 0.0)
                + (0.8 * c_ok[0][0] if c_ok else 0.0)
                + (0.3 * wings[0][0] if wings else 0.0)
                + (0.3 * legs[0][0] if legs else 0.0)
                + (0.25 * tails[0][0] if tails else 0.0)
            )
            if sc > best_sc:
                best_sc = sc
                best_pack = {
                    "body": b,
                    "eye": e,
                    "head": h_ok[0] if h_ok else None,
                    "beak": b_ok[0] if b_ok else None,
                    "crown": c_ok[0] if c_ok else None,
                    "wings": wings[:2],
                    "legs": legs[:2],
                    "tail": tails[0] if tails else None,
                }
    return best_sc, best_pack


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta = json.loads(META.read_text(encoding="utf-8"))
    items = meta["items"]
    spec = C.p2q.VARIANTS[T.VARIANT]

    teacher = R.FPNTeacherNet(T.VARIANT, backbone="convnext_small", pretrained=False)
    R.load_model_ckpt(teacher, TEACHER_CKPT)
    teacher.to(device).eval().requires_grad_(False)
    print(f"[label-4rot] device={device} items={len(items)} ckpt={TEACHER_CKPT.name}", flush=True)

    labelled = []
    rot_hist = {0: 0, 1: 0, 2: 0, 3: 0}
    inverted_cnt = 0

    for idx, rec in enumerate(items, 1):
        img_path = ROOT / rec["image"]
        if not img_path.is_file():
            continue
        with Image.open(img_path) as im0:
            im0 = im0.convert("RGB")
            ow, oh = im0.size
            tensors = []
            r_sizes = []
            for k90 in range(4):
                rim = rot_img_pil(im0, k90)
                r_sizes.append(rim.size)
                arr = np.asarray(rim.resize((W, H), Image.BILINEAR), dtype=np.uint8)
                tensors.append(torch.from_numpy(_fast_to_np2k_input(arr)))
            batch = torch.stack(tensors, dim=0).to(device)
            with torch.no_grad():
                out = teacher(batch)
                h1 = out["head1"].float().cpu().numpy()
                h2 = out["head2"].float().cpu().numpy()

        best_k, best_sc, best_pack = -1, -1.0, None
        for k90 in range(4):
            dets = C.decode_skeleton_boxes(h1[k90], h2[k90], spec, conf_thr=0.30, max_per_cls=16)
            sc, pack = score_head_cluster(dets)
            if sc > best_sc:
                best_sc, best_k, best_pack = sc, k90, pack

        if best_pack is None or best_sc < 2.2:
            continue
        rot_hist[best_k] += 1
        rw, rh = r_sizes[best_k]
        sx, sy = rw / float(W), rh / float(H)

        def map_pt(det):
            px, py = det[1] * sx, det[2] * sy
            return inv_rot_pt(px, py, rw, rh, best_k)

        pts = [[0.0, 0.0] for _ in range(T.N_PTS)]
        vis = [0.0 for _ in range(T.N_PTS)]

        ex, ey = map_pt(best_pack["eye"])
        pts[T.L_EYE], vis[T.L_EYE] = [ex, ey], 1.0
        if best_pack["beak"] is not None:
            pts[T.BEAK], vis[T.BEAK] = list(map_pt(best_pack["beak"])), 1.0
        if best_pack["crown"] is not None:
            pts[T.CROWN], vis[T.CROWN] = list(map_pt(best_pack["crown"])), 1.0
        for wi, wdet in enumerate(best_pack["wings"][:2]):
            slot = T.WINGS[wi]
            pts[slot], vis[slot] = list(map_pt(wdet)), 1.0
        for li, ldet in enumerate(best_pack["legs"][:2]):
            slot = T.LEGS[li]
            pts[slot], vis[slot] = list(map_pt(ldet)), 1.0
        if best_pack["tail"] is not None:
            pts[T.TAIL], vis[T.TAIL] = list(map_pt(best_pack["tail"])), 1.0

        b = best_pack["body"]
        bx, by, bw, bh = inv_rot_box(b[1] * sx, b[2] * sy, b[3] * sx, b[4] * sy, rw, rh, best_k)
        bx = max(0.0, min(ow - 2.0, bx))
        by = max(0.0, min(oh - 2.0, by))
        bw = max(2.0, min(ow - bx, bw))
        bh = max(2.0, min(oh - by, bh))

        if best_pack["head"] is not None:
            hb = best_pack["head"]
            hx, hy, hw, hh = inv_rot_box(hb[1] * sx, hb[2] * sy, hb[3] * sx, hb[4] * sy, rw, rh, best_k)
            hx = max(0.0, min(ow - 2.0, hx))
            hy = max(0.0, min(oh - 2.0, hy))
            hw = max(2.0, min(ow - hx, hw))
            hh = max(2.0, min(oh - hy, hh))
            # Anatomical QC guard: head_box MUST enclose the verified eye, and
            # must NOT sit closer to tail than to eye (prevents upside-down tail flips!)
            hcx, hcy = hx + hw / 2.0, hy + hh / 2.0
            eye_in_head = (abs(ex - hcx) <= 0.65 * hw and abs(ey - hcy) <= 0.65 * hh)
            tail_closer = False
            if vis[T.TAIL] > 0.5:
                tx, ty = pts[T.TAIL]
                if math.hypot(tx - hcx, ty - hcy) < math.hypot(ex - hcx, ey - hcy):
                    tail_closer = True
            if not eye_in_head or tail_closer:
                hx, hy, hw, hh = 0.0, 0.0, 0.0, 0.0
        else:
            hx, hy, hw, hh = 0.0, 0.0, 0.0, 0.0

        is_inverted = (best_k != 0) or (ey > by + 0.55 * bh)
        if is_inverted:
            inverted_cnt += 1

        labelled.append({
            "path": str(img_path),
            "group": rec["group"],
            "best_k90": best_k,
            "score": round(best_sc, 3),
            "inverted": bool(is_inverted),
            "pts": [pts],
            "vis": [vis],
            "boxes": [[bx, by, bw, bh]],
            "hboxes": [[hx, hy, hw, hh]],
        })
        if idx % 100 == 0 or idx == len(items):
            print(f"  [{idx}/{len(items)}] labelled={len(labelled)} inverted={inverted_cnt} rot_hist={rot_hist}", flush=True)

    OUT_JSON.write_text(json.dumps({
        "count": len(labelled),
        "inverted_count": inverted_cnt,
        "rot_hist": rot_hist,
        "samples": labelled,
    }, indent=2), encoding="utf-8")
    print(f"[done] saved {len(labelled)} 4-rot verified samples ({inverted_cnt} non-upright/inverted) -> {OUT_JSON}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
