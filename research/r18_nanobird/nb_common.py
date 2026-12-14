#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Shared geometry / C-engine / 645-rubric helpers for stage_r18_nanobird.

The geometry and rubric are exact ports of the published Stage-S2b helpers
(``sony_research/stage_s2b_npu_distill/scripts/s2b_common.py``), re-declared
here so that importing this stage never creates or writes a directory outside
``selftrain/stage_r18_nanobird/``.  All source trees are read-only.
"""

from __future__ import annotations

import ctypes as C
import hashlib
import json
import pathlib
import sys

import numpy as np
from PIL import Image

HERE = pathlib.Path(__file__).resolve().parent
PROJ = HERE.parents[1]
if str(PROJ) not in sys.path:
    sys.path.insert(0, str(PROJ))

# ---- read-only inputs -------------------------------------------------------
CUB_ROOT = PROJ / "selftrain/datasets/cub"
BIRD_HEAD_ROOT = PROJ / "selftrain/datasets/bird_head_zoom"
ARTIFACTS = PROJ / "selftrain/artifacts"
OLD_Z8AI = ARTIFACTS / "bird_refine_headzoom_slim.z8ai"
OLD_SHA = "d992d1759a59573ef30444f12adcc4a2d58fe8d9db27534e216967d3f4b963cd"
VETO_Z8AI = PROJ / "selftrain/z8_probe/stage6f_vetonet/bird_veto_64.z8ai"
VETO_SHA = "8a9b060dc662f3ed388e92dd9205949e58f6b9de61b9fe2be3b8e3c28fd4eeae"
DLL_C = PROJ / "selftrain/z8_probe/stage6h_vetohead/build/z8ai_infer.dll"
BENCH_645 = PROJ / "selftrain/sony_research/stage_s2b_npu_distill/eval/s2b_bench_645.json"
BENCH_FRAMES = PROJ / "selftrain/sony_research/stage_s1_bench/frames"
PARROT = pathlib.Path(
    r"C:\Users\chyfa\.gemini\antigravity\brain"
    r"\e83fa39a-f437-45a1-82e2-a1cdff079139"
    r"\.user_uploaded\media_1796853446310_81669182.jpg"
)
E7RUN_FRAMES = pathlib.Path(r"C:\Users\chyfa\AppData\Local\Temp\e7run\frames")
NATIVE_ENVS = {
    "1_clean_gull": "gull",
    "8_flying_eagle": "eagle",
    "9_ferry_scene": "ferry",
}

# ---- geometry ---------------------------------------------------------------
CANVAS_W, CANVAS_H = 384, 256
PREV_W, PREV_H = 1024, 680
FULL_W, FULL_H = 8280, 5520
SX_CANVAS = PREV_W / CANVAS_W
SY_CANVAS = PREV_H / CANVAS_H
BOX_SCALE = 2.0
MIN_SIDE = 24.0
MAX_SIDE = float(PREV_H)
OUT_W, OUT_H = 96, 64
NB_W, NB_H = 64, 48
SLIM_BIRD_THR = 4000
SLIM_VIS_THR = 0
CAM_THR = (800, 800, 801, 801, 800, 800)
HEAD_SLOTS = (0, 1)
EYE_SLOTS = (2, 3)
BODY_SLOTS = (4, 5)
NEG_ENV = "10_nonbird_neg"
ENVS = [
    "1_clean_gull",
    "2_lowlight_gull",
    "3_extremedark_gull",
    "4_blur_gull",
    "5_branch_gull",
    "6_backlit_gull",
    "7_small_gull",
    "8_flying_eagle",
    "9_ferry_scene",
]
ALL_ENVS = ENVS + [NEG_ENV]
Q12 = 4096.0


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with pathlib.Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))


def write_json(path, payload) -> None:
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def box_to_preview(cx, cy, w, h):
    return (
        float(cx) * SX_CANVAS,
        float(cy) * SY_CANVAS,
        float(w) * SX_CANVAS,
        float(h) * SY_CANVAS,
    )


def roi_geom(cx, cy, w, h, k=BOX_SCALE, min_side=MIN_SIDE, max_side=MAX_SIDE):
    bx, by, bw, bh = box_to_preview(cx, cy, w, h)
    side = min(max(float(k) * max(bw, bh), float(min_side)), float(max_side))
    side_i = max(8, int(round(side)))
    side_i += side_i & 1
    half = side_i // 2
    x0 = min(max(int(round(bx)) - half, 0), PREV_W - side_i)
    y0 = min(max(int(round(by)) - half, 0), PREV_H - side_i)
    return int(x0 - (x0 & 1)), int(y0 - (y0 & 1)), int(side_i)


def _tent_taps(src: int, dst: int):
    scale = float(src) / float(dst)
    support = max(1.0, scale)
    radius = int(np.ceil(support))
    max_taps = 2 * radius + 1
    idx = np.zeros((dst, max_taps), np.int32)
    wq = np.zeros((dst, max_taps), np.int64)
    count = np.zeros(dst, np.int32)
    for i in range(dst):
        centre = (i + 0.5) * scale
        lo = int(np.floor(centre - support))
        hi = int(np.ceil(centre + support))
        taps, weight = [], []
        for p in range(lo, hi + 1):
            d = abs((p + 0.5) - centre)
            if d < support - 1e-12:
                taps.append(min(max(p, 0), src - 1))
                weight.append(1.0 - d / support)
        if not taps:
            taps = [min(max(int(centre), 0), src - 1)]
            weight = [1.0]
        weight = np.asarray(weight, np.float64)
        weight /= weight.sum()
        q = np.floor(weight * 65536.0).astype(np.int64)
        q[int(np.argmax(q))] += 65536 - int(q.sum())
        idx[i, : len(taps)] = taps
        wq[i, : len(taps)] = q
        count[i] = len(taps)
    return idx, wq, count


def resize_u8_fixed(src2d: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    src2d = np.ascontiguousarray(src2d, np.uint8)
    h, w = src2d.shape
    if (h, w) == (out_h, out_w):
        return src2d.copy()
    xidx, xwq, _ = _tent_taps(w, out_w)
    yidx, ywq, _ = _tent_taps(h, out_h)
    tmp = np.zeros((h, out_w), np.int64)
    plane = src2d.astype(np.int64)
    for t in range(xidx.shape[1]):
        tmp += plane[:, xidx[:, t]] * xwq[:, t][None, :]
    tmp = (tmp + 32768) >> 16
    out = np.zeros((out_h, out_w), np.int64)
    for t in range(yidx.shape[1]):
        out += tmp[yidx[:, t], :] * ywq[:, t][:, None]
    out = (out + 32768) >> 16
    return np.clip(out, 0, 255).astype(np.uint8)


def nv12_to_rgb_exact(y: np.ndarray, uv: np.ndarray) -> np.ndarray:
    h, w = y.shape
    yy = y.astype(np.int32) - 16
    np.maximum(yy, 0, out=yy)
    uu = uv[:, 0::2].astype(np.int32).repeat(2, axis=0).repeat(2, axis=1)[:h, :w] - 128
    vv = uv[:, 1::2].astype(np.int32).repeat(2, axis=0).repeat(2, axis=1)[:h, :w] - 128
    r = (298 * yy + 409 * vv + 128) >> 8
    g = (298 * yy - 100 * uu - 208 * vv + 128) >> 8
    b = (298 * yy + 516 * uu + 128) >> 8
    out = np.empty((h, w, 3), np.uint8)
    out[..., 0] = np.clip(r, 0, 255)
    out[..., 1] = np.clip(g, 0, 255)
    out[..., 2] = np.clip(b, 0, 255)
    return out


def uv_roi_resize(uv, x0, y0, side, out=64):
    half = side // 2
    cuv = uv[y0 // 2 : y0 // 2 + half, x0 : x0 + side]
    ru = resize_u8_fixed(np.ascontiguousarray(cuv[:, 0::2]), out // 2, out // 2)
    rv = resize_u8_fixed(np.ascontiguousarray(cuv[:, 1::2]), out // 2, out // 2)
    out_uv = np.empty((out // 2, out), np.uint8)
    out_uv[:, 0::2] = ru
    out_uv[:, 1::2] = rv
    return out_uv


def nv12_roi_rgb(y, uv, x0, y0, side, out=64):
    side = int(side)
    if side % 2 or x0 % 2 or y0 % 2:
        raise ValueError(f"NV12 ROI must be even: {x0},{y0},{side}")
    cy = y[y0 : y0 + side, x0 : x0 + side]
    if cy.shape != (side, side):
        raise ValueError("ROI outside the preview")
    ruv = uv_roi_resize(uv, x0, y0, side, out)
    ry = resize_u8_fixed(cy, out, out)
    return nv12_to_rgb_exact(ry, ruv)


def rgb_to_nv12_bt601(rgb: np.ndarray):
    a = rgb.astype(np.int32)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    y = ((66 * r + 129 * g + 25 * b + 128) >> 8) + 16
    u = ((-38 * r - 74 * g + 112 * b + 128) >> 8) + 128
    v = ((112 * r - 94 * g - 18 * b + 128) >> 8) + 128
    y = np.clip(y, 0, 255).astype(np.uint8)
    h, w = y.shape
    u = u.reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))
    v = v.reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))
    uv = np.empty((h // 2, w), np.uint8)
    uv[:, 0::2] = np.clip(np.rint(u), 0, 255).astype(np.uint8)
    uv[:, 1::2] = np.clip(np.rint(v), 0, 255).astype(np.uint8)
    return y, uv


def preview_nv12(canvas: np.ndarray):
    rgb = np.asarray(
        Image.fromarray(canvas, "RGB").resize((PREV_W, PREV_H), Image.Resampling.BILINEAR),
        dtype=np.uint8,
    )
    return rgb_to_nv12_bt601(rgb)


def crop_geom_96(src_w, src_h, bx, by, bw, bh):
    if src_w < 96 or src_h < 64 or bw == 0 or bh == 0:
        return None
    vx = (int(bx) * src_w + 4140) // 8280
    vy = (int(by) * src_h + 2760) // 5520
    px = min(max(vx, 48), src_w - 48)
    py = min(max(vy, 32), src_h - 32)
    return px, py, (px - 48) & ~1, (py - 32) & ~1


def crop96_point(px, py):
    cx = int(round(px))
    cy = int(round(py))
    cx = min(max(cx, 48), PREV_W - 48)
    cy = min(max(cy, 32), PREV_H - 32)
    return cx, cy, (cx - 48) & ~1, (cy - 32) & ~1


def crop96_rgb(y, uv, x0, y0):
    cy = y[y0 : y0 + 64, x0 : x0 + 96]
    cuv = uv[y0 // 2 : y0 // 2 + 32, x0 : x0 + 96]
    return nv12_to_rgb_exact(cy, cuv)


def full_box(cx, cy, w, h):
    return (
        int(round(cx * FULL_W / CANVAS_W)),
        int(round(cy * FULL_H / CANVAS_H)),
        int(round(w * FULL_W / CANVAS_W)),
        int(round(h * FULL_H / CANVAS_H)),
    )


def resize_rgb_to_nano(rgb: np.ndarray) -> np.ndarray:
    """96x64 (or any) RGB uint8 -> 64x48 RGB uint8, deterministic LANCZOS."""
    if rgb.shape[:2] == (NB_H, NB_W):
        return np.ascontiguousarray(rgb, np.uint8)
    image = Image.fromarray(np.ascontiguousarray(rgb, np.uint8), "RGB")
    return np.asarray(image.resize((NB_W, NB_H), Image.Resampling.LANCZOS), np.uint8)


def sigmoid_q12(values: np.ndarray) -> np.ndarray:
    z = np.asarray(values, np.float64) / Q12
    return 1.0 / (1.0 + np.exp(-z))


def decode_simcc(out_q12: np.ndarray) -> dict:
    """Decode the unchanged 82-output Z8AI v1 contract.

    ``out[0]`` = quality/bird logit, ``out[1]`` = visibility logit,
    ``out[2:50]`` = 48 x-bins, ``out[50:82]`` = 32 y-bins.  Returns normalised
    eye coordinates in [0,1] so models with different input sizes compare
    directly.
    """
    from selftrain.train.simcc import decode_int

    out = np.asarray(out_q12, dtype=np.int64).reshape(-1)
    eye = decode_int(out[2:50], out[50:82])[0]
    return {
        "bird_q12": int(out[0]),
        "vis_q12": int(out[1]),
        "eye_x_norm": float(eye[0]),
        "eye_y_norm": float(eye[1]),
        "p_bird": float(sigmoid_q12(np.asarray([out[0]]))[0]),
        "p_vis": float(sigmoid_q12(np.asarray([out[1]]))[0]),
    }


# ---------------------------------------------------------------------------
# C engine wrapper
# ---------------------------------------------------------------------------
class EngineInfo(C.Structure):
    _fields_ = [
        ("version", C.c_uint16),
        ("model_kind", C.c_uint16),
        ("in_w", C.c_uint16),
        ("in_h", C.c_uint16),
        ("in_c", C.c_uint16),
        ("out_dim", C.c_uint16),
        ("head1_dim", C.c_uint16),
        ("head2_dim", C.c_uint16),
        ("num_layers", C.c_uint32),
        ("scratch_bytes", C.c_uint32),
        ("max_tensor_bytes", C.c_uint32),
        ("payload_bytes", C.c_uint32),
    ]


class LayerTrace(C.Structure):
    _fields_ = [
        ("op", C.c_uint32),
        ("out_bytes", C.c_uint32),
        ("checksum", C.c_uint32),
    ]


class Trace(C.Structure):
    _fields_ = [
        ("num_layers", C.c_uint32),
        ("out_bytes", C.c_uint32),
        ("output_checksum", C.c_uint32),
        ("layers", LayerTrace * 64),
    ]


class Z8Engine:
    def __init__(self, model_path, dll_path=DLL_C, expect=None):
        self.model_path = pathlib.Path(model_path)
        self.model = self.model_path.read_bytes()
        self.sha = sha256_bytes(self.model)
        self.lib = C.CDLL(str(dll_path))
        self.lib.z8ai_validate.argtypes = [C.c_char_p, C.c_size_t, C.POINTER(EngineInfo)]
        self.lib.z8ai_validate.restype = C.c_int
        self.lib.z8ai_infer.argtypes = [
            C.c_char_p,
            C.c_size_t,
            C.c_char_p,
            C.POINTER(C.c_int32),
            C.c_char_p,
            C.c_size_t,
            C.c_void_p,
        ]
        self.lib.z8ai_infer.restype = C.c_int
        self.info = EngineInfo()
        self.rc = self.lib.z8ai_validate(self.model, len(self.model), C.byref(self.info))
        if self.rc != 0:
            raise RuntimeError(f"z8ai_validate rc={self.rc} for {self.model_path}")
        shape = (self.info.in_w, self.info.in_h, self.info.in_c, self.info.out_dim)
        if expect is not None and shape != tuple(expect):
            raise RuntimeError(f"unexpected model shape {shape} != {expect}")
        self._scratch = C.create_string_buffer(int(self.info.scratch_bytes) + 64)
        self._out = (C.c_int32 * int(self.info.out_dim))()
        self._trace = Trace()

    def infer(self, rgb: np.ndarray) -> list:
        a = np.ascontiguousarray(rgb, dtype=np.uint8)
        want = (self.info.in_h, self.info.in_w, self.info.in_c)
        if a.shape != want:
            raise ValueError(f"need {want}, got {a.shape}")
        rc = self.lib.z8ai_infer(
            self.model,
            len(self.model),
            a.tobytes(),
            self._out,
            self._scratch,
            len(self._scratch),
            C.byref(self._trace),
        )
        if rc != 0:
            raise RuntimeError(f"z8ai_infer rc={rc}")
        return list(self._out)


# ---------------------------------------------------------------------------
# 645-frame deployed rubric (exact port)
# ---------------------------------------------------------------------------
def key_of(r):
    return (
        r["env"],
        r["model"],
        int(r["frame"]),
        int(r["slot"]),
        int(r["cx"]),
        int(r["cy"]),
        int(r["w"]),
        int(r["h"]),
        int(r["score"]),
    )


def is_cam(r):
    return int(r["score"]) >= CAM_THR[int(r["slot"])]


def slim_ok(r, key, bird_thr=SLIM_BIRD_THR, vis_thr=SLIM_VIS_THR):
    p = r.get(key)
    return (
        isinstance(p, dict)
        and p.get("bird") is not None
        and p.get("vis") is not None
        and int(p["bird"]) >= bird_thr
        and int(p["vis"]) >= vis_thr
    )


def is_small_body(r):
    return (r["w"] * 8280.0 / 384.0 <= 700.0) and (r["h"] * 5520.0 / 256.0 <= 470.0)


def box_vetoed(r, veto_margin, T=-2207, T_v2=850):
    if T is None:
        return False
    m = veto_margin
    if m is None or m >= T:
        return False
    return T_v2 is None or int(r["score"]) < T_v2


def eval_frame(rows, veto_margins, env, fi, *, bird_thr=SLIM_BIRD_THR,
               vis_thr=SLIM_VIS_THR, use_stage3_body=False):
    fb = [r for r in rows if int(r["score"]) >= 200]
    kept = [
        r
        for r in fb
        if is_cam(r) and not box_vetoed(r, veto_margins.get(key_of(r)))
    ]
    slots = {int(r["slot"]) for r in kept}
    has_eye = any(s in EYE_SLOTS for s in slots)
    has_head = any(s in HEAD_SLOTS for s in slots)
    has_body = any(s in BODY_SLOTS for s in slots)
    locked = has_eye
    path = "stage1_eye" if has_eye else None
    if not locked:
        for r in kept:
            if int(r["slot"]) in HEAD_SLOTS and slim_ok(r, "head_path", bird_thr, vis_thr):
                locked, path = True, "head_to_eye"
                break
        if not locked:
            for r in kept:
                if int(r["slot"]) in BODY_SLOTS and is_small_body(r) and slim_ok(
                    r, "head_path", bird_thr, vis_thr
                ):
                    locked, path = True, "body_to_eye"
                    break
        if not locked and use_stage3_body:
            for r in kept:
                if int(r["slot"]) in BODY_SLOTS and is_small_body(r) and slim_ok(
                    r, "stage3", bird_thr, vis_thr
                ):
                    locked, path = True, "body_stage3"
                    break
    if locked:
        verdict, pts = "eye", 1.00
    elif has_head:
        verdict, pts = "head", 0.80
    elif has_body:
        verdict, pts = "body", 0.55
    else:
        verdict, pts = "miss", 0.00
    return {
        "env": env,
        "frame": fi,
        "verdict": verdict,
        "points": pts,
        "lock_path": path,
        "n_boxes_200": len(fb),
        "n_kept": len(kept),
        "neg_fp": bool(kept) if env == NEG_ENV else None,
    }


def score_rubric(rows, frames, veto_margins, *, bird_thr=SLIM_BIRD_THR,
                 vis_thr=SLIM_VIS_THR, use_stage3_body=False, model="v2"):
    by = {}
    for r in rows:
        if r["model"] != model:
            continue
        by.setdefault((r["env"], int(r["frame"])), []).append(r)
    per_env, all_frames = {}, []
    for env in ALL_ENVS:
        n = int(frames[env])
        recs = [
            eval_frame(
                by.get((env, fi), []),
                veto_margins,
                env,
                fi,
                bird_thr=bird_thr,
                vis_thr=vis_thr,
                use_stage3_body=use_stage3_body,
            )
            for fi in range(n)
        ]
        all_frames.extend(recs)
        if env == NEG_ENV:
            fp = sum(1 for r in recs if r["neg_fp"])
            per_env[env] = {
                "frames": n,
                "neg_fp_frames": fp,
                "neg_fp_rate": round(100.0 * fp / n, 3),
                "neg_fp_boxes": sum(r["n_kept"] for r in recs),
            }
        else:
            c = {"frames": n}
            for v in ("eye", "head", "body", "miss"):
                c[v] = sum(1 for r in recs if r["verdict"] == v)
            c["pos_pts"] = round(sum(r["points"] for r in recs), 4)
            c["pos_avg"] = round(100.0 * c["pos_pts"] / n, 3)
            c["eye_pct"] = round(100.0 * c["eye"] / n, 3)
            c["any_pct"] = round(100.0 * (n - c["miss"]) / n, 3)
            c["head_to_eye"] = sum(1 for r in recs if r["lock_path"] == "head_to_eye")
            c["body_to_eye"] = sum(1 for r in recs if r["lock_path"] == "body_to_eye")
            c["body_stage3"] = sum(1 for r in recs if r["lock_path"] == "body_stage3")
            per_env[env] = c
    n_pos = sum(per_env[e]["frames"] for e in ENVS)
    eye = sum(per_env[e]["eye"] for e in ENVS)
    head = sum(per_env[e]["head"] for e in ENVS)
    body = sum(per_env[e]["body"] for e in ENVS)
    miss = sum(per_env[e]["miss"] for e in ENVS)
    pos_pts = sum(per_env[e]["pos_pts"] for e in ENVS)
    pos_avg = 100.0 * pos_pts / n_pos
    n_neg = per_env[NEG_ENV]["frames"]
    neg_fp = per_env[NEG_ENV]["neg_fp_frames"]
    neg_rate = 100.0 * neg_fp / n_neg
    return {
        "score": round(pos_avg - 0.40 * neg_rate, 4),
        "pos_avg": round(pos_avg, 4),
        "eye": eye,
        "head": head,
        "body": body,
        "miss": miss,
        "eye_pct": round(100.0 * eye / n_pos, 3),
        "head_pct": round(100.0 * head / n_pos, 3),
        "body_pct": round(100.0 * body / n_pos, 3),
        "any_pct": round(100.0 * (n_pos - miss) / n_pos, 3),
        "neg_fp_frames": neg_fp,
        "neg_fp_rate": round(neg_rate, 3),
        "neg_fp_boxes": per_env[NEG_ENV]["neg_fp_boxes"],
        "n_pos": n_pos,
        "n_neg": n_neg,
        "head_to_eye": sum(per_env[e]["head_to_eye"] for e in ENVS),
        "body_to_eye": sum(per_env[e]["body_to_eye"] for e in ENVS),
        "body_stage3": sum(per_env[e]["body_stage3"] for e in ENVS),
        "per_env": per_env,
        "frames": all_frames,
    }


def auroc(labels, scores):
    labels = np.asarray(labels, np.float64)
    scores = np.asarray(scores, np.float64)
    n_pos = float((labels > 0.5).sum())
    n_neg = float(labels.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(scores.size, np.float64)
    ss = scores[order]
    i = 0
    while i < scores.size:
        j = i
        while j + 1 < scores.size and ss[j + 1] == ss[i]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return float(
        (ranks[labels > 0.5].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    )
