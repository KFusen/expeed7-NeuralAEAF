#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Exact 645-frame evaluation: Stock vs V2 vs S2b.

Raw NPU rubric + full 04.52.b6 3-core cascade (VetoNet-64 + deployed 2.52M
Slim) on the published 645 frames.  The frames are the SHA-verified Stage-S1
rebuild (read-only); this script never trains on them.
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

FRAMES_ROOT = C.PROJ / "selftrain/sony_research/stage_s1_bench/frames"


def load_frames(envs=None):
    bench = C.read_json(C.BENCH_JSON)
    out = {}
    for env in (envs or C.ALL_ENVS):
        files = sorted((FRAMES_ROOT / env).glob("*.png"))
        arrs = []
        for f in files:
            with Image.open(f) as im:
                arrs.append(np.asarray(im.convert("RGB"), np.uint8).copy())
        blob = b"".join(a.tobytes() for a in arrs)
        got = C.sha256_bytes(blob)
        want = bench["environments"][env]["sequence_sha256"]
        if got != want:
            raise RuntimeError(f"{env} frame SHA mismatch {got} != {want}")
        out[env] = arrs
    return out


def raw_metrics(records, envs, counts):
    per_env = {}
    pts = 0.0
    n_pos = 0
    neg_fp = 0
    body_hit = head_hit = eye_hit = miss = 0
    for env in envs:
        c = {"frames": counts[env]}
        if env == C.NEG_ENV:
            fp = 0
            for recs in records[env]:
                if any(int(r[4]) >= C.CAM_THR[int(r[5])] for r in recs):
                    fp += 1
            c["neg_fp_frames"] = fp
            c["neg_fp_rate"] = round(100.0 * fp / counts[env], 3)
            per_env[env] = c
            neg_fp += fp
            continue
        e = h = b = m = 0
        for recs in records[env]:
            slots = {int(r[5]) for r in recs
                     if int(r[4]) >= C.CAM_THR[int(r[5])]}
            has_e = any(s in C.EYE_SLOTS for s in slots)
            has_h = any(s in C.HEAD_SLOTS for s in slots)
            has_b = any(s in C.BODY_SLOTS for s in slots)
            if has_e:
                e += 1
            elif has_h:
                h += 1
            elif has_b:
                b += 1
            else:
                m += 1
        pts += e + 0.8 * h + 0.55 * b
        n_pos += counts[env]
        body_hit += b
        head_hit += h
        eye_hit += e
        miss += m
        c.update({"eye": e, "head": h, "body": b, "miss": m,
                  "eye_pct": round(100.0 * e / counts[env], 3),
                  "any_pct": round(100.0 * (counts[env] - m) / counts[env], 3),
                  "pos_avg": round(100.0 * (e + 0.8 * h + 0.55 * b) / counts[env], 3)})
        per_env[env] = c
    n_neg = counts.get(C.NEG_ENV, 0)
    neg_rate = 100.0 * neg_fp / n_neg if n_neg else 0.0
    pos_avg = 100.0 * pts / n_pos
    return {
        "score": round(pos_avg - 0.40 * neg_rate, 4),
        "pos_avg": round(pos_avg, 4),
        "eye": eye_hit, "head": head_hit, "body": body_hit, "miss": miss,
        "eye_pct": round(100.0 * eye_hit / n_pos, 3),
        "head_pct": round(100.0 * head_hit / n_pos, 3),
        "body_pct": round(100.0 * body_hit / n_pos, 3),
        "any_pct": round(100.0 * (n_pos - miss) / n_pos, 3),
        "neg_fp_frames": neg_fp, "neg_fp_rate": round(neg_rate, 3),
        "n_pos": n_pos, "n_neg": n_neg, "per_env": per_env,
    }


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="v2,s2b,stock")
    ap.add_argument("--s2b-body", default=str(C.S2B_BIN))
    ap.add_argument("--only", default="")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--raw-only", action="store_true",
                    help="skip the deployed 3-core cascade (fast checkpoint screening)")
    ap.add_argument("--extra-body", action="append", default=[], metavar="NAME=PATH",
                    help="additional named body to evaluate (repeatable); the name "
                         "must also appear in --models")
    ap.add_argument("--out", default=str(C.EVAL / "r20_bench_645.json"))
    args = ap.parse_args()
    envs = args.only.split(",") if args.only else C.ALL_ENVS
    t0 = time.perf_counter()
    frames = load_frames(envs)
    counts = {e: len(frames[e]) for e in envs}
    log = lambda m: print(m, flush=True)
    log(f"[frames] {sum(counts.values())} frames SHA-verified: {counts}")

    names = [m.strip() for m in args.models.split(",") if m.strip()]
    bodies = {"stock": X.load_body("stock"), "v2": X.load_body("v2")}
    extra_meta = {}
    for spec in args.extra_body:
        nm, p = spec.split("=", 1)
        nm = nm.strip()
        bodies[nm] = pathlib.Path(p).read_bytes()
        extra_meta[nm] = str(p)
        if nm not in names:
            names.append(nm)
    if "s2b" in names:
        bodies["s2b"] = pathlib.Path(args.s2b_body).read_bytes()
    runners = {n: X.ExactRunner(bodies[n], batch=args.batch) for n in names}
    uniforms = {n: C.sha256_bytes(bodies[n]) for n in names}
    log(f"[models] {uniforms}")

    # exact raw records
    records = {}
    heads = {}
    for n in names:
        t = time.perf_counter()
        records[n] = {}
        for env in envs:
            f, c, r = runners[n].heads(frames[env], batch=args.batch)
            records[n][env] = r
            heads.setdefault(n, {})[env] = (f, c)
        log(f"[npu] {n} done in {time.perf_counter()-t:.1f}s")

    raw = {n: raw_metrics(records[n], envs, counts) for n in names}
    for n in names:
        log(f"[raw {n}] score={raw[n]['score']} eye%={raw[n]['eye_pct']} "
            f"negFP={raw[n]['neg_fp_frames']}")

    # full cascade
    rows = {n: [] for n in names}
    veto_margins = {n: {} for n in names}
    cascade = {}
    if not args.raw_only:
        veto = C.Z8Engine(C.VETO_Z8AI, C.DLL_C, expect=(64, 64, 3, C.VETO_OUT_DIM))
        slim = C.Z8Engine(C.OLD_Z8AI, C.DLL_C, expect=(96, 64, 3, 82))
        if veto.sha != C.VETO_SHA or slim.sha != C.OLD_SHA:
            raise RuntimeError("Stage-2 engine SHA mismatch")
        t = time.perf_counter()
        for env in envs:
            for fi, canvas in enumerate(frames[env]):
                y, uv = C.preview_nv12(canvas)
                for n in names:
                    for rec in records[n][env][fi]:
                        cx, cy, w, h, score, slot = [int(v) for v in rec[:6]]
                        if score < 200:
                            continue
                        res = C.run_cascade_box_452(veto, slim, y, uv, cx, cy, w, h)
                        row = {"env": env, "model": n, "frame": fi, "slot": slot,
                               "cx": cx, "cy": cy, "w": w, "h": h, "score": score,
                               **res}
                        rows[n].append(row)
                        veto_margins[n][C.key_of(row)] = int(res["veto_margin"])
            log(f"[cascade] {env} frames={len(frames[env])} boxes="
                f"{ {n: sum(1 for r in rows[n] if r['env']==env) for n in names} }")
        log(f"[cascade] done in {time.perf_counter()-t:.1f}s")
        cascade = {n: C.score_rubric(rows[n], counts, veto_margins[n], model=n)
                   for n in names}
        for n in names:
            log(f"[cascade {n}] score={cascade[n]['score']} eye%={cascade[n]['eye_pct']} "
                f"head2eye={cascade[n]['head_to_eye']} negFP={cascade[n]['neg_fp_frames']}")

    # rescues / losses vs V2 (eye verdict only), for every candidate
    rescue_map = {}
    if cascade and "v2" in names:
        bf = {(r["env"], r["frame"]): r for r in cascade["v2"]["frames"]}
        for nm in names:
            if nm == "v2":
                continue
            nf = {(r["env"], r["frame"]): r for r in cascade[nm]["frames"]}
            resc, loss = [], []
            for k in sorted(bf):
                b, n = bf[k], nf[k]
                if b["verdict"] != "eye" and n["verdict"] == "eye":
                    resc.append({"env": k[0], "frame": k[1],
                                 "base": b["verdict"], "s2b": n["verdict"],
                                 "path": n["lock_path"]})
                if b["verdict"] == "eye" and n["verdict"] != "eye":
                    loss.append({"env": k[0], "frame": k[1],
                                 "base": b["verdict"], "s2b": n["verdict"]})
            rescue_map[nm] = {"rescues": len(resc), "losses": len(loss),
                              "rescue_keys": resc, "loss_keys": loss}
    cmp_name = "s2b" if "s2b" in rescue_map else (next(iter(rescue_map), None))
    rescues = rescue_map.get(cmp_name, {}).get("rescue_keys", [])
    losses = rescue_map.get(cmp_name, {}).get("loss_keys", [])

    out = {
        "schema": "stage-r20/bench-645-v1",
        "frames": counts,
        "frames_root": str(FRAMES_ROOT),
        "models": {n: {"body_sha256": uniforms[n],
                       "body_bytes": len(bodies[n])} for n in names},
        "extra_bodies": extra_meta,
        "raw": {n: {k: v for k, v in raw[n].items() if k != "frames"} for n in names},
        "cascade": ({n: {k: v for k, v in cascade[n].items() if k != "frames"}
                     for n in names} if cascade else {}),
        "raw_only": bool(args.raw_only),
        "rescues_vs_v2": len(rescues),
        "losses_vs_v2": len(losses),
        "rescue_keys": rescues,
        "loss_keys": losses,
        "rescue_loss_vs_v2": rescue_map,
        "per_env_compare": {
            env: {n: {"raw": raw[n]["per_env"].get(env),
                      "cascade": (cascade[n]["per_env"].get(env)
                                  if cascade else None)} for n in names}
            for env in envs
        },
        "rows": rows,
        # compact per-frame verdicts (kept so the figure/report can be checked
        # against the rubric output without re-deriving it)
        "frame_verdicts": ({n: cascade[n]["frames"] for n in names}
                           if cascade else {}),
        "veto": ({"sha256": veto.sha, "bytes": len(veto.model)}
                 if cascade else None),
        "slim": ({"sha256": slim.sha, "bytes": len(slim.model)}
                 if cascade else None),
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    C.write_json(args.out, out)
    log(f"[saved] {args.out} ({pathlib.Path(args.out).stat().st_size/1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

