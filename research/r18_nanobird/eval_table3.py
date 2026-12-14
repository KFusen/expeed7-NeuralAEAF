#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Table 3: 2-window high-resolution local-search simulation.

The Stage-1 NPU boxes, CAM scores and VetoNet-64 margins are the shipped S2B
records (same as Table 2).  This script adds two CPU1 NanoBird paths:

  1. coarse body-box -> high-resolution crop -> eye recovery.
     Native 1270x720 / 1280x720 frames are used for 1_clean_gull,
     8_flying_eagle and 9_ferry_scene.  For 2_lowlight / 4_blur / 5_branch /
     7_small / 10_nonbird the only available source is the 384x256 canvas, so
     that is declared explicitly and no resolution gain is claimed.
  2. when the NPU has no kept box at all, a 2-window local search:
     previous-bird-centre window (temporal ReID prediction) + frame-centre
     window.  Two NanoBird windows.

Two readings are reported:

* ``raw``   : the deployed 645 rubric, where any kept/locked eye is 1.0 point.
              It has no per-frame eye GT, so a confident wrong lock still scores.
* ``guarded``: same rubric, but an added lock must also be geometrically
              plausible (eye inside the coarse box +50%; temporal window eye
              within the previous box +100%) and the 2-window path uses a
              stricter p_bird >= 0.5 gate.  This is the conservative number.

New confident locks on the 105 negative frames are counted separately from the
deployed box-level negFP.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
from PIL import Image

HERE = pathlib.Path(__file__).resolve().parent
PROJ = HERE.parents[1]
if str(PROJ) not in sys.path:
    sys.path.insert(0, str(PROJ))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from nb_common import (  # noqa: E402
    BENCH_645,
    BENCH_FRAMES,
    BODY_SLOTS,
    CAM_THR,
    CANVAS_H,
    CANVAS_W,
    ENVS,
    EYE_SLOTS,
    NEG_ENV,
    Q12,
    Z8Engine,
    box_vetoed,
    decode_simcc,
    key_of,
    read_json,
    score_rubric,
)
from nb_data import make_val_dataset  # noqa: E402

NATIVE = {
    "1_clean_gull": ("gull", 1270, 720),
    "8_flying_eagle": ("eagle", 1280, 720),
    "9_ferry_scene": ("ferry", 1280, 720),
}
SEARCH_GATE = 0.50


def load_val_threshold(dll: pathlib.Path, model: pathlib.Path) -> float:
    engine = Z8Engine(model, dll, expect=(64, 48, 3, 82))
    ds = make_val_dataset()
    ps = []
    for i in range(len(ds)):
        sample = ds[i]
        if int(sample["target"][0]) == 0 or int(sample["target"][1]) == 0:
            continue
        img = sample["image"].numpy()
        rgb = np.clip(np.rint(img.transpose(1, 2, 0) * 255.0), 0, 255).astype(np.uint8)
        out = engine.infer(rgb)
        ps.append(1.0 / (1.0 + np.exp(-out[0] / Q12)))
    return float(np.quantile(np.asarray(ps), 0.20))


def crop_window(image: Image.Image, cx: float, cy: float, w: float, h: float):
    """Edge-padded crop -> 64x48.  Returns (array, x0, y0, w, h)."""
    src_w, src_h = image.size
    w = float(min(max(w, 24.0), src_w))
    h = float(min(max(h, 18.0), src_h))
    x0 = int(round(cx - w / 2.0))
    y0 = int(round(cy - h / 2.0))
    arr = np.asarray(image.convert("RGB"), np.uint8)
    pad_l = max(0, -x0)
    pad_t = max(0, -y0)
    pad_r = max(0, x0 + int(round(w)) - src_w)
    pad_b = max(0, y0 + int(round(h)) - src_h)
    if pad_l or pad_t or pad_r or pad_b:
        arr = np.pad(arr, ((pad_t, pad_b), (pad_l, pad_r), (0, 0)), mode="edge")
        x0 += pad_l
        y0 += pad_t
    crop = arr[y0 : y0 + int(round(h)), x0 : x0 + int(round(w))]
    if crop.size == 0:
        return None
    out = np.asarray(
        Image.fromarray(crop, "RGB").resize((64, 48), Image.Resampling.LANCZOS),
        np.uint8,
    )
    return out, float(x0), float(y0), w, h


def source_for(env: str, frame: int):
    if env in NATIVE:
        name, nw, nh = NATIVE[env]
        path = pathlib.Path(r"C:\Users\chyfa\AppData\Local\Temp\e7run\frames") / name / f"f{frame:04d}.png"
        with Image.open(path) as handle:
            return handle.convert("RGB"), nw, nh, "native"
    path = BENCH_FRAMES / env / f"f{frame:04d}.png"
    with Image.open(path) as handle:
        return handle.convert("RGB"), CANVAS_W, CANVAS_H, "canvas384"


def kept(rows, margins):
    return [
        r
        for r in rows
        if int(r["score"]) >= CAM_THR[int(r["slot"])]
        and not box_vetoed(r, margins.get(key_of(r)))
    ]


def coarse_box(kept_rows):
    for slots in (BODY_SLOTS, (0, 1), EYE_SLOTS):
        cand = [r for r in kept_rows if int(r["slot"]) in slots]
        if cand:
            return max(cand, key=lambda x: int(x["score"]))
    return None


def inside(pt, cx, cy, w, h, grow):
    return (
        abs(pt[0] - cx) <= (0.5 + grow) * w
        and abs(pt[1] - cy) <= (0.5 + grow) * h
    )


def points_of(verdict):
    return 1.0 if verdict == "eye" else (0.8 if verdict == "head" else (0.55 if verdict == "body" else 0.0))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(HERE / "z8_nanobird.z8ai"))
    ap.add_argument("--out", default=str(HERE / "eval/table3.json"))
    args = ap.parse_args(argv)
    dll = HERE / "build/z8ai_infer_nanobird.dll"
    model_path = pathlib.Path(args.model)
    engine = Z8Engine(model_path, dll, expect=(64, 48, 3, 82))
    t_lock = load_val_threshold(dll, model_path)
    print(f"[gate] raw p_bird>={t_lock:.4f}; 2-window p_bird>={max(t_lock, SEARCH_GATE):.4f}; p_vis>=0.5")

    bench = read_json(BENCH_645)
    frames = bench["frames"]
    rows = bench["rows"]["s2b"]
    margins = {key_of(r): int(r.get("veto_margin", 0)) for r in rows}
    base = score_rubric(rows, frames, margins, model="s2b")

    by = {}
    for r in rows:
        by.setdefault((r["env"], int(r["frame"])), []).append(r)
    base_verdict = {(rec["env"], rec["frame"]): rec for rec in base["frames"]}

    out = {}
    prev_center = {}
    prev_box = {}
    prev_kept = {}
    for env in ENVS + [NEG_ENV]:
        n = int(frames[env])
        env_rows = []
        for fi in range(n):
            rec = base_verdict.get((env, fi))
            if rec is None:
                continue
            krows = kept(by.get((env, fi), []), margins)
            box = coarse_box(krows)
            verdict = rec["verdict"]
            base_points = points_of(verdict)
            image, src_w, src_h, src_kind = source_for(env, fi)
            sx, sy = src_w / CANVAS_W, src_h / CANVAS_H
            raw_eye = None
            raw_path = None
            raw_gate = 0.0
            guard_ok = False
            geo_ok = False

            # --- path 1: coarse body box -> high-res crop -------------------
            if verdict != "eye" and box is not None:
                cx, cy = float(box["cx"]), float(box["cy"])
                bw, bh = float(box["w"]), float(box["h"])
                side = max(bw * sx, bh * sy) * 2.0
                w = max(48.0, side)
                h = w * 0.75
                crop = crop_window(image, cx * sx, cy * sy, w, h)
                if crop is not None:
                    rgb, x0, y0, cw, ch = crop
                    dec = decode_simcc(engine.infer(rgb))
                    g = dec["p_bird"] if dec["p_vis"] >= 0.5 else 0.0
                    eye = ((x0 + dec["eye_x_norm"] * cw) / sx, (y0 + dec["eye_y_norm"] * ch) / sy)
                    geo_ok = inside(eye, cx, cy, bw, bh, 0.50)
                    if g >= t_lock:
                        raw_eye, raw_path, raw_gate = eye, "highres_body", g
                        guard_ok = geo_ok

            # --- path 2: NPU drop -> 2-window local search ------------------
            if verdict != "eye" and raw_eye is None and rec["n_kept"] == 0:
                side = 0.60 * min(src_w, src_h)
                w = max(64.0, side)
                h = w * 0.75
                centres = []
                pc = prev_center.get(env)
                pb = prev_box.get(env)
                if pc is not None and prev_kept.get(env):
                    centres.append(("highres_prev", float(pc[0]) * sx, float(pc[1]) * sy, pb))
                centres.append(("highres_center", src_w / 2.0, src_h / 2.0, None))
                best = None
                for name, cx, cy, pbox in centres:
                    crop = crop_window(image, cx, cy, w, h)
                    if crop is None:
                        continue
                    rgb, x0, y0, cw, ch = crop
                    dec = decode_simcc(engine.infer(rgb))
                    g = dec["p_bird"] if dec["p_vis"] >= 0.5 else 0.0
                    eye = ((x0 + dec["eye_x_norm"] * cw) / sx, (y0 + dec["eye_y_norm"] * ch) / sy)
                    plausible = True
                    if pbox is not None:
                        plausible = inside(eye, pbox[0], pbox[1], pbox[2], pbox[3], 1.0)
                    if best is None or g > best[0]:
                        best = (g, name, eye, plausible)
                if best is not None and best[0] >= t_lock:
                    g, name, eye, plausible = best
                    raw_eye, raw_path, raw_gate = eye, name, g
                    guard_ok = bool(plausible and g >= max(t_lock, SEARCH_GATE))

            raw_verdict = "eye" if raw_eye is not None else verdict
            guard_verdict = "eye" if (raw_eye is not None and guard_ok) else verdict
            env_rows.append(
                {
                    "frame": fi,
                    "base_verdict": rec["verdict"],
                    "base_points": base_points,
                    "raw_verdict": raw_verdict,
                    "raw_points": points_of(raw_verdict),
                    "guard_verdict": guard_verdict,
                    "guard_points": points_of(guard_verdict),
                    "raw_path": raw_path,
                    "guarded": bool(raw_eye is not None and guard_ok),
                    "geo_ok": bool(geo_ok),
                    "raw_eye": None if raw_eye is None else [round(raw_eye[0], 3), round(raw_eye[1], 3)],
                    "gate": round(float(raw_gate), 5),
                    "n_kept": rec["n_kept"],
                    "src": src_kind,
                    "base_neg_fp": bool(rec["neg_fp"]) if env == NEG_ENV else None,
                }
            )

            # temporal prediction for the next frame
            if raw_eye is not None and guard_ok:
                prev_center[env] = raw_eye
            elif box is not None:
                prev_center[env] = (float(box["cx"]), float(box["cy"]))
            else:
                prev_center[env] = (CANVAS_W / 2.0, CANVAS_H / 2.0)
            prev_box[env] = (
                (float(box["cx"]), float(box["cy"]), float(box["w"]), float(box["h"]))
                if box is not None
                else None
            )
            prev_kept[env] = bool(krows)

        if env == NEG_ENV:
            base_fp = sum(1 for r in env_rows if r["base_neg_fp"])
            raw_new = sum(1 for r in env_rows if r["raw_path"] is not None)
            guard_new = sum(1 for r in env_rows if r["guarded"])
            out[env] = {
                "frames": n,
                "base_neg_fp": base_fp,
                "raw_new_false_locks": raw_new,
                "guarded_new_false_locks": guard_new,
                "raw_final_neg_fp": sum(1 for r in env_rows if r["base_neg_fp"] or r["raw_path"] is not None),
                "guarded_final_neg_fp": sum(1 for r in env_rows if r["base_neg_fp"] or r["guarded"]),
                "raw_paths": {
                    p: sum(1 for r in env_rows if r["raw_path"] == p)
                    for p in ("highres_body", "highres_prev", "highres_center")
                },
            }
        else:
            base_eye = sum(1 for r in env_rows if r["base_verdict"] == "eye")
            raw_eye_n = sum(1 for r in env_rows if r["raw_verdict"] == "eye")
            guard_eye_n = sum(1 for r in env_rows if r["guard_verdict"] == "eye")
            out[env] = {
                "frames": n,
                "src": "native" if env in NATIVE else "canvas384",
                "base_eye": base_eye,
                "base_eye_pct": round(100.0 * base_eye / n, 3),
                "raw_eye": raw_eye_n,
                "raw_eye_pct": round(100.0 * raw_eye_n / n, 3),
                "guarded_eye": guard_eye_n,
                "guarded_eye_pct": round(100.0 * guard_eye_n / n, 3),
                "raw_rescues": raw_eye_n - base_eye,
                "guarded_rescues": guard_eye_n - base_eye,
                "base_pos_avg": round(100.0 * sum(r["base_points"] for r in env_rows) / n, 3),
                "raw_pos_avg": round(100.0 * sum(r["raw_points"] for r in env_rows) / n, 3),
                "guarded_pos_avg": round(100.0 * sum(r["guard_points"] for r in env_rows) / n, 3),
                "raw_paths": {
                    p: sum(1 for r in env_rows if r["raw_path"] == p)
                    for p in ("highres_body", "highres_prev", "highres_center")
                },
                "base_verdicts": {
                    v: sum(1 for r in env_rows if r["base_verdict"] == v)
                    for v in ("eye", "head", "body", "miss")
                },
            }

    n_pos = sum(out[e]["frames"] for e in ENVS)
    base_neg = out[NEG_ENV]["base_neg_fp"]

    def score_of(key):
        pos_avg = sum(out[e][f"{key}_pos_avg"] * out[e]["frames"] for e in ENVS) / n_pos
        neg = out[NEG_ENV][f"{key}_final_neg_fp"] if key != "base" else base_neg
        return pos_avg - 0.40 * (100.0 * neg / 105), pos_avg, neg

    base_score, base_pos, _ = score_of("base")
    raw_score, raw_pos, raw_neg = score_of("raw")
    guard_score, guard_pos, guard_neg = score_of("guarded")

    report = {
        "schema": "stage-r18/table3-v1",
        "gate": {
            "raw_p_bird": round(t_lock, 5),
            "search_p_bird": round(max(t_lock, SEARCH_GATE), 5),
            "p_vis": 0.5,
            "geometry": "coarse lock inside box +50%; temporal lock inside previous box +100%",
        },
        "sources": {
            "native": ["1_clean_gull (1270x720)", "8_flying_eagle (1280x720)", "9_ferry_scene (1280x720)"],
            "canvas384": ["2_lowlight_gull", "4_blur_gull", "5_branch_gull", "7_small_gull", "10_nonbird_neg"],
            "note": "2_lowlight/4_blur/5_branch/7_small/10_nonbird have no native source; no resolution gain is claimed there.",
        },
        "gt_caveat": "the 645 rubric has no per-frame eye GT; Table 1 is the GT-validated eye number for this model",
        "baseline": {
            "score": base["score"],
            "pos_avg": base["pos_avg"],
            "eye_pct": base["eye_pct"],
            "neg_fp": base_neg,
        },
        "augmented_raw": {
            "score": round(raw_score, 4),
            "pos_avg": round(raw_pos, 4),
            "eye_pct": round(100.0 * sum(out[e]["raw_eye"] for e in ENVS) / n_pos, 3),
            "neg_fp": raw_neg,
            "new_false_locks": out[NEG_ENV]["raw_new_false_locks"],
            "delta_score": round(raw_score - base["score"], 4),
            "total_rescues": sum(out[e]["raw_rescues"] for e in ENVS),
            "per_env": out,
        },
        "augmented_guarded": {
            "score": round(guard_score, 4),
            "pos_avg": round(guard_pos, 4),
            "eye_pct": round(100.0 * sum(out[e]["guarded_eye"] for e in ENVS) / n_pos, 3),
            "neg_fp": guard_neg,
            "new_false_locks": out[NEG_ENV]["guarded_new_false_locks"],
            "delta_score": round(guard_score - base["score"], 4),
            "total_rescues": sum(out[e]["guarded_rescues"] for e in ENVS),
            "per_env": out,
        },
        "deltas_guarded": {
            e: {
                "eye_pct": round(out[e]["guarded_eye_pct"] - out[e]["base_eye_pct"], 3),
                "pos_avg": round(out[e]["guarded_pos_avg"] - out[e]["base_pos_avg"], 3),
                "rescues": out[e]["guarded_rescues"],
            }
            for e in ("5_branch_gull", "7_small_gull", "8_flying_eagle", "9_ferry_scene")
        },
        "deltas_raw": {
            e: {
                "eye_pct": round(out[e]["raw_eye_pct"] - out[e]["base_eye_pct"], 3),
                "pos_avg": round(out[e]["raw_pos_avg"] - out[e]["base_pos_avg"], 3),
                "rescues": out[e]["raw_rescues"],
            }
            for e in ("5_branch_gull", "7_small_gull", "8_flying_eagle", "9_ferry_scene")
        },
    }
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("baseline",)}, indent=2))
    print(json.dumps({k: v for k, v in report["augmented_raw"].items() if k != "per_env"}, indent=2))
    print(json.dumps({k: v for k, v in report["augmented_guarded"].items() if k != "per_env"}, indent=2))
    print(json.dumps(report["deltas_guarded"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
