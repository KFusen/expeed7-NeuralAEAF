#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Held-out CUB wild-bird test split: Stock vs V2 vs S2b, raw NPU + cascade.

1,200 CUB official test images (never trained on).  GT = CUB body box, visible
head-point envelope, and visible left/right eye part locations.  The 384x256
student canvas is the same stretch the NPU sees at runtime.
"""
from __future__ import annotations

import json
import pathlib
import sys
import time

import numpy as np

sys.dont_write_bytecode = True

HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))

import r20_common as C  # noqa: E402
import r20_exact as X  # noqa: E402


def _dist(a, b):
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


def _iou(a, b):
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def _center(b):
    return [(b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0]


def _inside(pt, box, pad=0.0):
    w, h = box[2] - box[0], box[3] - box[1]
    return (box[0] - pad * w <= pt[0] <= box[2] + pad * w and
            box[1] - pad * h <= pt[1] <= box[3] + pad * h)


def raw_eval(meta, records):
    n = len(meta)
    body = head = eye12 = eye24 = eye_pres = any_hit = 0
    eye_errs = []
    body_ious = []
    head_ious = []
    for i, e in enumerate(meta):
        gt = e["labels"]
        gb, gh = gt.get("body"), gt.get("head")
        ge = gt.get("eyes") or []
        recs = records[i]
        b_ok = h_ok = e12 = e24 = ep = False
        best_eye = None
        for r in recs:
            cx, cy, bw, bh, score, slot = r
            # Deployment-relevant gate: only boxes the NPU would actually fire.
            if score < C.CAM_THR[slot]:
                continue
            if slot in (4, 5) and gb:
                box = [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2]
                body_ious.append(_iou(box, gb))
                if _inside([cx, cy], gb, 0.12) or _iou(box, gb) >= 0.30:
                    b_ok = True
            if slot in (0, 1) and gh:
                box = [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2]
                head_ious.append(_iou(box, gh))
                if _inside([cx, cy], gh, 0.50) or _iou(box, gh) >= 0.30:
                    h_ok = True
            if slot in (2, 3):
                ep = True
                if ge:
                    d = min(_dist([cx, cy], p) for p in ge)
                    best_eye = d if best_eye is None else min(best_eye, d)
        if best_eye is not None:
            eye_errs.append(best_eye)
            e12 = best_eye <= 12
            e24 = best_eye <= 24
        body += int(b_ok)
        head += int(h_ok)
        eye12 += int(e12)
        eye24 += int(e24)
        eye_pres += int(ep)
        any_hit += int(b_ok or h_ok or e12)
    return {
        "n": n,
        "cam_thresholds": list(C.CAM_THR),
        "body_recall_pct": round(100.0 * body / n, 3),
        "head_recall_pct": round(100.0 * head / n, 3),
        "eye_presence_pct": round(100.0 * eye_pres / n, 3),
        "eye_hit12_pct": round(100.0 * eye12 / n, 3),
        "eye_hit24_pct": round(100.0 * eye24 / n, 3),
        "any_recall_pct": round(100.0 * any_hit / n, 3),
        "eye_err_median_px": round(float(np.median(eye_errs)), 3) if eye_errs else None,
        "eye_err_p90_px": round(float(np.percentile(eye_errs, 90)), 3) if eye_errs else None,
        "eye_images_scored": len(eye_errs),
        "body_iou_median": round(float(np.median(body_ious)), 3) if body_ious else None,
        "head_iou_median": round(float(np.median(head_ious)), 3) if head_ious else None,
    }


def cascade_eval(meta, rows_by_image, names):
    out = {}
    n_eye = sum(1 for e in meta if (e["labels"].get("eyes") or []))
    for n in names:
        path_counts = {}
        e12 = e24 = locked = 0
        errs = []
        per_image = []
        for i, e in enumerate(meta):
            gt = e["labels"]
            ge = gt.get("eyes") or []
            if not ge:
                continue
            rows = [r for r in rows_by_image[n][i]
                    if r["score"] >= C.CAM_THR[r["slot"]] and
                    not C.box_vetoed(r, r["veto_margin"])]
            final = None
            path = None
            used = None
            for r in rows:
                if r["slot"] in C.EYE_SLOTS:
                    final = [r["cx"], r["cy"]]
                    path = "stage1_eye"
                    used = r
                    break
            if final is None:
                for r in rows:
                    if r["slot"] in C.HEAD_SLOTS and C.slim_ok(
                            r, "head_path", C.SLIM_BIRD_THR, C.SLIM_VIS_THR):
                        hp = r["head_path"]
                        final = [hp["eye_px"] * C.CANVAS_W / C.PREV_W,
                                 hp["eye_py"] * C.CANVAS_H / C.PREV_H]
                        path = "head_to_eye"
                        used = r
                        break
            if final is None:
                for r in rows:
                    if r["slot"] in C.BODY_SLOTS and C.is_small_body(r) and C.slim_ok(
                            r, "head_path", C.SLIM_BIRD_THR, C.SLIM_VIS_THR):
                        hp = r["head_path"]
                        final = [hp["eye_px"] * C.CANVAS_W / C.PREV_W,
                                 hp["eye_py"] * C.CANVAS_H / C.PREV_H]
                        path = "body_to_eye"
                        used = r
                        break
            if final is None:
                # run_cascade_box_452 sets stage3 == head_path, so a second
                # stage-3 attempt after body_to_eye cannot succeed; the deployed
                # 04.52.b6 rubric has no stage-3 body path.
                path_counts["miss"] = path_counts.get("miss", 0) + 1
                per_image.append({"index": i, "path": "miss", "eye": None,
                                  "err": None, "box": None, "slot": None,
                                  "score": None, "gt_eyes": ge,
                                  "gt_body": gt.get("body"), "gt_head": gt.get("head")})
                continue
            locked += 1
            path_counts[path] = path_counts.get(path, 0) + 1
            d = min(_dist(final, p) for p in ge)
            errs.append(d)
            if d <= 12:
                e12 += 1
            if d <= 24:
                e24 += 1
            per_image.append({
                "index": i, "path": path,
                "eye": [round(final[0], 3), round(final[1], 3)],
                "err": round(d, 3),
                "box": [used["cx"], used["cy"], used["w"], used["h"]],
                "slot": used["slot"], "score": used["score"],
                "gt_eyes": ge, "gt_body": gt.get("body"), "gt_head": gt.get("head"),
            })
        out[n] = {
            "n_eye": n_eye,
            "n_no_gt_eye": len(meta) - n_eye,
            "eye_lock_pct": round(100.0 * locked / max(1, n_eye), 3),
            "cascade_eye_hit12_pct": round(100.0 * e12 / max(1, n_eye), 3),
            "cascade_eye_hit24_pct": round(100.0 * e24 / max(1, n_eye), 3),
            "cascade_eye_err_median_px": round(float(np.median(errs)), 3) if errs else None,
            "path_counts": path_counts,
            "per_image": per_image,
        }
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="stock,v2,s2b")
    ap.add_argument("--s2b-body", default=str(C.S2B_BIN))
    ap.add_argument("--limit", type=int, default=1200)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--no-cascade", action="store_true")
    ap.add_argument("--extra-body", action="append", default=[], metavar="NAME=PATH")
    ap.add_argument("--test-root", default=str(C.S2B_CACHE / "test"),
                    help="read-only CUB official-test canvas cache (built by S2b)")
    ap.add_argument("--out", default=str(C.EVAL / "r20_cub_test.json"))
    args = ap.parse_args()
    t0 = time.perf_counter()
    test_root = pathlib.Path(args.test_root)
    meta = json.loads((test_root / "meta.json").read_text(encoding="utf-8"))
    imgs = np.load(test_root / "images_u8.npy", mmap_mode="r")
    n = min(args.limit, len(meta))
    meta = meta[:n]
    canvases = [np.asarray(imgs[i], np.uint8) for i in range(n)]
    log = lambda m: print(m, flush=True)
    log(f"[cub] {n} held-out test images")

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
    records = {}
    raw = {}
    for nm in names:
        t = time.perf_counter()
        runner = X.ExactRunner(bodies[nm], batch=args.batch)
        f, c, recs = runner.heads(canvases, batch=args.batch)
        records[nm] = recs
        raw[nm] = raw_eval(meta, recs)
        raw[nm]["body_sha256"] = C.sha256_bytes(bodies[nm])
        log(f"[{nm}] raw {json.dumps(raw[nm])} ({time.perf_counter()-t:.1f}s)")

    rows_by_image = {nm: [[] for _ in range(n)] for nm in names}
    engines = {}
    if not args.no_cascade:
        veto = C.Z8Engine(C.VETO_Z8AI, C.DLL_C, expect=(64, 64, 3, C.VETO_OUT_DIM))
        slim = C.Z8Engine(C.OLD_Z8AI, C.DLL_C, expect=(96, 64, 3, 82))
        if veto.sha != C.VETO_SHA or slim.sha != C.OLD_SHA:
            raise RuntimeError("Stage-2 engine SHA mismatch")
        engines = {"veto": {"sha256": veto.sha, "bytes": len(veto.model)},
                   "slim": {"sha256": slim.sha, "bytes": len(slim.model)}}
        t = time.perf_counter()
        for i, canvas in enumerate(canvases):
            y, uv = C.preview_nv12(canvas)
            for nm in names:
                for rec in records[nm][i]:
                    cx, cy, w, h, score, slot = [int(v) for v in rec[:6]]
                    if score < 200:
                        continue
                    res = C.run_cascade_box_452(veto, slim, y, uv, cx, cy, w, h)
                    row = {"slot": slot, "cx": cx, "cy": cy, "w": w, "h": h,
                           "score": score, **res}
                    rows_by_image[nm][i].append(row)
            if (i + 1) % 100 == 0:
                log(f"[cascade] {i+1}/{n} ({time.perf_counter()-t:.1f}s)")
        cas = cascade_eval(meta, rows_by_image, names)
        for nm in names:
            raw[nm]["cascade"] = cas[nm]
            log(f"[{nm}] cascade {json.dumps(cas[nm])}")

    out = {
        "schema": "stage-r20/cub-test-v1",
        "n": n,
        "split": "CUB official test split (held out)",
        "models": {nm: {"body_sha256": C.sha256_bytes(bodies[nm]),
                        "body_bytes": len(bodies[nm])} for nm in names},
        "engines": engines,
        "raw": raw,
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    C.write_json(args.out, out)
    log(f"[saved] {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

