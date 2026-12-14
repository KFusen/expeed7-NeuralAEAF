#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Stage R20 add-on: LARGE flying / perched CUB birds (18%--40% frame area).

The first full run fixed the 1%--6% distant domain but cost the 8_flying_eagle
regime (a bird that fills ~36% of the canvas).  This builder adds large flying
seabird poses on sky/water plus large perched retention, using exactly the same
zero-leak sources and composition code as ``r20_data.py``.  It never reads the
645 frames, the parrot or the CUB test split.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

sys.dont_write_bytecode = True
HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
import r20_common as C  # noqa: E402
import r20_data as D  # noqa: E402


def compose_large(row, seed, mode, bg_path, rng):
    if mode == "large_flight":
        area = float(rng.uniform(0.16, 0.40))
    else:
        area = float(rng.uniform(0.12, 0.34))
    bp = D._bird_patch(row, area, D._rng(seed ^ 0x9E3779B9), max_side=700.0)
    if bp is None:
        return None
    patch, crop_box, parts = bp
    bg = D._background(bg_path, D._rng(seed ^ 0x5BD1E995))
    cw, ch = patch.size
    px = int(rng.uniform(4, max(5, D.NATIVE_W - cw - 4)))
    py = int(rng.uniform(4, max(5, D.NATIVE_H - ch - 4)))
    ang = float(rng.uniform(-22, 22)) if mode == "large_flight" else float(rng.uniform(-6, 6))
    flip = bool(rng.integers(0, 2))
    msk = "ellipse" if rng.random() < 0.6 else "rect"
    canvas, objs = D._paste_patch(bg, patch, crop_box, parts, (px, py),
                                  alpha_frac=0.10, flip=flip, angle=ang, mask=msk)
    if not objs:
        return None
    if mode == "large_flight" and rng.random() < 0.45:
        from PIL import ImageFilter
        canvas = canvas.filter(ImageFilter.GaussianBlur(
            radius=float(rng.uniform(0.5, 1.5))))
    if mode == "large_perch" and rng.random() < 0.30:
        body = next((o["box"] for o in objs if o["cls"] == 4), None)
        if body is not None:
            canvas = D._draw_branches(canvas, body, D._rng(seed ^ 0xB5297A4D),
                                      n_main=2, n_twigs=6)
    return canvas, objs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-flight", type=int, default=650)
    ap.add_argument("--n-perch", type=int, default=350)
    ap.add_argument("--n-val-flight", type=int, default=80)
    ap.add_argument("--n-val-perch", type=int, default=40)
    ap.add_argument("--n-val-neg", type=int, default=30)
    args = ap.parse_args()
    tr = C.read_jsonl(C.BIRD_HEAD_ROOT / "bird_head_train.jsonl")
    va = C.read_jsonl(C.BIRD_HEAD_ROOT / "bird_head_val.jsonl")
    neg, _ = D._coco_index()
    tr_ids = {int(r["image_id"]) for r in tr}
    va_ids = {int(r["image_id"]) for r in va}
    te = C.read_jsonl(C.BIRD_HEAD_ROOT / "bird_head_test.jsonl")
    te_ids = {int(r["image_id"]) for r in te}
    if (tr_ids & te_ids) or (va_ids & te_ids):
        raise SystemExit("CUB split overlap")
    fly = [r for r in tr if any(t in r["class_name"].lower() for t in D.FLIGHT_TAGS)]
    flyv = [r for r in va if any(t in r["class_name"].lower() for t in D.FLIGHT_TAGS)]
    bg_stats = []
    for (_iid, p, _n) in neg:
        try:
            bg_stats.append(D._classify_bg(D._bg_stats(D._load_rgb(p))))
        except Exception:
            bg_stats.append("other")
    pools = {}
    for k, c in enumerate(bg_stats):
        pools.setdefault(c, []).append(k)
    sky = pools.get("sky", []) + pools.get("water", []) + pools.get("other", [])
    anyb = list(range(len(neg)))

    entries, imgs = [], []
    idx = 0
    plan = ["large_flight"] * args.n_flight + ["large_perch"] * args.n_perch
    rng0 = np.random.default_rng(20261225)
    rng0.shuffle(plan)
    for k, mode in enumerate(plan):
        rng = D._rng(20261226 + 1013 * k)
        row = fly[k % len(fly)] if mode == "large_flight" else tr[(k * 7 + 1) % len(tr)]
        pool = sky if mode == "large_flight" else anyb
        bg = neg[pool[int(rng.integers(0, len(pool)))]][1]
        got = compose_large(row, 20261226 + 1013 * k, mode, bg, rng)
        if got is None:
            continue
        native, objs = got
        canvas = D._student_from_native(native)
        objs_c = D._scale_labels(objs)
        entries.append({"index": idx, "split": "large_train", "kind": mode,
                        "sample_id": f"r20L_{mode}_{idx:05d}",
                        "cub_image_id": int(row["image_id"]),
                        "cub_path": str(row["image_path"]), "bg_path": str(bg),
                        "labels": D._labels_dict(objs_c), "objects": objs_c,
                        "native_size": [D.NATIVE_W, D.NATIVE_H],
                        "student_shape": [C.CANVAS_H, C.CANVAS_W, 3]})
        imgs.append(canvas)
        idx += 1
    D._write_split(entries, imgs, "large_train")

    vplan = ["large_flight"] * args.n_val_flight + ["large_perch"] * args.n_val_perch
    nv = len(vplan)
    np.random.default_rng(20261227).shuffle(vplan)
    vents, vimgs = [], []
    for k, mode in enumerate(vplan):
        rng = D._rng(20261301 + 1013 * k)
        row = flyv[k % len(flyv)] if mode == "large_flight" else va[(k * 3 + 1) % len(va)]
        pool = sky if mode == "large_flight" else anyb
        bg = neg[pool[int(rng.integers(0, len(pool)))]][1]
        got = compose_large(row, 20261301 + 1013 * k, mode, bg, rng)
        if got is None:
            continue
        native, objs = got
        vimgs.append(D._student_from_native(native))
        objs_c = D._scale_labels(objs)
        vents.append({"index": len(vents), "split": "large_val", "kind": mode,
                      "sample_id": f"r20Lv_{mode}_{len(vents):05d}",
                      "cub_image_id": int(row["image_id"]),
                      "labels": D._labels_dict(objs_c), "objects": objs_c,
                      "native_size": [D.NATIVE_W, D.NATIVE_H],
                      "student_shape": [C.CANVAS_H, C.CANVAS_W, 3]})
    for k in range(args.n_val_neg):
        rng = D._rng(20261350 + 1013 * k)
        bg = neg[int(rng.integers(0, len(neg)))][1]
        im, _ = D.make_negative(bg, 20261350 + 1013 * k, rng)
        vimgs.append(D._student_from_native(im))
        vents.append({"index": len(vents), "split": "large_val", "kind": "negative",
                      "sample_id": f"r20Lv_negative_{k:05d}", "cub_image_id": -1,
                      "labels": {"body": None, "head": None, "eyes": []},
                      "objects": [], "native_size": [D.NATIVE_W, D.NATIVE_H],
                      "student_shape": [C.CANVAS_H, C.CANVAS_W, 3]})
    D._write_split(vents, vimgs, "large_val")
    manifest = {"schema": "stage-r20/large-v1",
                "note": "large flying/perched CUB birds, 12%-40% canvas area",
                "counts": {k: sum(1 for e in entries if e["kind"] == k)
                           for k in ("large_flight", "large_perch")},
                "val_counts": {k: sum(1 for e in vents if e["kind"] == k)
                               for k in ("large_flight", "large_perch", "negative")},
                "cub_test_ids_used": 0}
    C.write_json(C.CACHE / "large_manifest.json", manifest)
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
