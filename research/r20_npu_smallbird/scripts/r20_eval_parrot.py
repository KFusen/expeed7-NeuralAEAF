#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Backlit green-parrot photo: Stock vs V2 vs S2b Stage-1 + full cascade.

Two preview paths are reported:
  * ``canvas`` -- 384x256 NPU canvas -> 1024x680 preview (the 645 benchmark path)
  * ``native`` -- the full 1024x682 photo -> 1024x680 preview (more detail)
Both use the exact same Stage-1 boxes and the deployed VetoHead+Slim engines.
"""
from __future__ import annotations

import json
import pathlib
import sys
import time

import numpy as np
from PIL import Image

sys.dont_write_bytecode = True

HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))

import r20_common as C  # noqa: E402
import r20_exact as X  # noqa: E402

TRUE_EYE_SOURCE = (526.0, 292.0)
EYE_TOL = 24.0


def to_preview(cx, cy):
    return [cx * C.PREV_W / C.CANVAS_W, cy * C.PREV_H / C.CANVAS_H]


def final_eye(rows):
    kept = [r for r in rows if r["score"] >= C.CAM_THR[r["slot"]]
            and not C.box_vetoed(r, r["veto_margin"])]
    for r in kept:
        if r["slot"] in C.EYE_SLOTS:
            return [r["cx"] * C.PREV_W / C.CANVAS_W,
                    r["cy"] * C.PREV_H / C.CANVAS_H], "stage1_eye", r
    for r in kept:
        if r["slot"] in C.HEAD_SLOTS and C.slim_ok(r, "head_path"):
            hp = r["head_path"]
            return [hp["eye_px"], hp["eye_py"]], "head_to_eye", r
    for r in kept:
        if r["slot"] in C.BODY_SLOTS and C.is_small_body(r) and C.slim_ok(r, "head_path"):
            hp = r["head_path"]
            return [hp["eye_px"], hp["eye_py"]], "body_to_eye", r
    for r in kept:
        if r["slot"] in C.BODY_SLOTS and C.is_small_body(r) and C.slim_ok(r, "stage3"):
            hp = r["stage3"]
            return [hp["eye_px"], hp["eye_py"]], "body_stage3", r
    return None, None, None


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="stock,v2,s2b")
    ap.add_argument("--s2b-body", default=str(C.S2B_BIN))
    ap.add_argument("--extra-body", action="append", default=[], metavar="NAME=PATH")
    ap.add_argument("--out", default=str(C.EVAL / "r20_parrot.json"))
    args = ap.parse_args()
    if not C.PARROT.is_file():
        raise SystemExit(f"missing {C.PARROT}")
    with Image.open(C.PARROT) as im:
        photo = np.asarray(im.convert("RGB"), np.uint8)
    canvas = np.asarray(Image.fromarray(photo, "RGB").resize(
        (C.CANVAS_W, C.CANVAS_H), Image.Resampling.BILINEAR), np.uint8).copy()
    y_canvas, uv_canvas = C.preview_nv12(canvas)
    y_native, uv_native = C.rgb_to_nv12_bt601(np.asarray(
        Image.fromarray(photo, "RGB").resize((C.PREV_W, C.PREV_H),
                                             Image.Resampling.BILINEAR), np.uint8))
    ex = TRUE_EYE_SOURCE[0] * C.PREV_W / photo.shape[1]
    ey = TRUE_EYE_SOURCE[1] * C.PREV_H / photo.shape[0]
    log = lambda m: print(m, flush=True)
    log(f"[parrot] {photo.shape[1]}x{photo.shape[0]} true eye preview=({ex:.2f},{ey:.2f})")

    names = [m.strip() for m in args.models.split(",") if m.strip()]
    bodies = {"stock": X.load_body("stock"), "v2": X.load_body("v2")}
    for spec in args.extra_body:
        nm, p = spec.split("=", 1)
        nm = nm.strip()
        bodies[nm] = pathlib.Path(p).read_bytes()
        if nm not in names:
            names.append(nm)
    if "s2b" in names:
        bodies["s2b"] = pathlib.Path(args.s2b_body).read_bytes()
    veto = C.Z8Engine(C.VETO_Z8AI, C.DLL_C, expect=(64, 64, 3, C.VETO_OUT_DIM))
    slim = C.Z8Engine(C.OLD_Z8AI, C.DLL_C, expect=(96, 64, 3, 82))
    if veto.sha != C.VETO_SHA or slim.sha != C.OLD_SHA:
        raise RuntimeError("Stage-2 engine SHA mismatch")
    out = {"schema": "stage-r20/parrot-v1",
           "photo": str(C.PARROT), "photo_sha256": C.sha256_file(C.PARROT),
           "photo_size": [int(photo.shape[1]), int(photo.shape[0])],
           "engines": {"veto": {"sha256": veto.sha, "bytes": len(veto.model)},
                       "slim": {"sha256": slim.sha, "bytes": len(slim.model)}},
           "true_eye_source": list(TRUE_EYE_SOURCE),
           "true_eye_preview": [round(ex, 3), round(ey, 3)],
           "eye_tolerance_px": EYE_TOL,
           "models": {}}
    t0 = time.perf_counter()
    for nm in names:
        runner = X.ExactRunner(bodies[nm], batch=1)
        f, c, recs = runner.heads([canvas], batch=1)
        recs = [[int(v) for v in r[:6]] for r in recs[0]]
        runs = {"canvas": {}, "native": {}}
        rows_all = []
        for tag, (yy, uu) in (("canvas", (y_canvas, uv_canvas)),
                              ("native", (y_native, uv_native))):
            rows = []
            for rec in recs:
                cx, cy, w, h, score, slot = rec
                if score < 200:
                    continue
                res = C.run_cascade_box_452(veto, slim, yy, uu, cx, cy, w, h)
                rows.append({"slot": slot, "cx": cx, "cy": cy, "w": w, "h": h,
                             "score": score, **res})
            eye, path, row = final_eye(rows)
            err = None
            if eye is not None:
                err = ((eye[0] - ex) ** 2 + (eye[1] - ey) ** 2) ** 0.5
            # diagnostic: every Slim eye prediction, even when the 04.52.b6
            # rubric will not use it (e.g. a large body box that is not small)
            diag = []
            for r in rows:
                for key in ("head_path", "stage3"):
                    p = r[key]
                    if p.get("eye_px") is None:
                        continue
                    de = ((p["eye_px"] - ex) ** 2 + (p["eye_py"] - ey) ** 2) ** 0.5
                    diag.append({"slot": r["slot"], "path": key,
                                 "bird": p["bird"], "vis": p["vis"],
                                 "eye_preview": [p["eye_px"], p["eye_py"]],
                                 "err_px": round(de, 3),
                                 "gate": bool(p["bird"] >= 4000 and p["vis"] >= 0),
                                 "small_body": bool(r["slot"] in C.BODY_SLOTS
                                                    and C.is_small_body(r))})
            best = min((d["err_px"] for d in diag), default=None)
            runs[tag] = {
                "final_path": path,
                "final_eye_preview": None if eye is None else [round(eye[0], 2), round(eye[1], 2)],
                "eye_err_px": None if err is None else round(err, 3),
                "correct_within_24px": bool(err is not None and err <= EYE_TOL),
                "n_boxes": len(rows),
                "all_paths": diag,
                "best_path_eye_err_px": best,
                "best_path_within_24px": bool(best is not None and best <= EYE_TOL),
                "rows": rows,
            }
        out["models"][nm] = {
            "body_sha256": C.sha256_bytes(bodies[nm]),
            "records": recs,
            "runs": runs,
        }
        log(f"[{nm}] canvas path={runs['canvas']['final_path']} "
            f"err={runs['canvas']['eye_err_px']} | native path={runs['native']['final_path']} "
            f"err={runs['native']['eye_err_px']}")
    out["wall_s"] = round(time.perf_counter() - t0, 2)
    C.write_json(args.out, out)
    log(f"[saved] {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

