#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""R20 guarded evaluation: deployed 3-core cascade + R19/R20 highres paths.

This is the Stage-R18 ``eval_table3.py`` simulation, run on the rows produced by
``r20_eval_645.py`` for each R20 candidate, so the number matches the firmware
feature set the R20 body will ship into:

  * ``highres_body``: the kept coarse body/head box -> native-resolution
    (or canvas when no native source exists) 64x48 NanoBird crop -> eye;
  * ``highres_prev`` / ``highres_center``: two-window local search when the NPU
    dropped every box on a frame (temporal + frame centre).

Raw and guarded readings are both reported.  Guarded requires the eye to be
geometrically plausible, and the search path must clear p_bird >= 0.50.
New false locks on the 105 negative frames are counted separately.

The NanoBird model, its C engine and the p_bird gate are the published Stage-R18
assets (read-only); this script only re-runs them on new Stage-1 rows.
"""
from __future__ import annotations

import argparse
import ctypes as C
import json
import pathlib
import sys

import numpy as np
from PIL import Image

sys.dont_write_bytecode = True
HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
import r20_common as K  # noqa: E402

BENCH_645 = HERE / "eval/r20_bench_645.json"
BENCH_FRAMES = K.PROJ / "selftrain/sony_research/stage_s1_bench/frames"
NANOBIRD_DIR = K.PROJ / "selftrain/stage_r18_nanobird"
GATE_JSON = NANOBIRD_DIR / "eval/table3.json"
NATIVE = {
    "1_clean_gull": ("gull", 1270, 720),
    "8_flying_eagle": ("eagle", 1280, 720),
    "9_ferry_scene": ("ferry", 1280, 720),
}
SEARCH_GATE = 0.50
NB_EXPECT = (64, 48, 3, 82)


class EngineInfo(C.Structure):
    _fields_ = [
        ("version", C.c_uint16), ("model_kind", C.c_uint16),
        ("in_w", C.c_uint16), ("in_h", C.c_uint16), ("in_c", C.c_uint16),
        ("out_dim", C.c_uint16), ("head1_dim", C.c_uint16),
        ("head2_dim", C.c_uint16), ("num_layers", C.c_uint32),
        ("scratch_bytes", C.c_uint32), ("max_tensor_bytes", C.c_uint32),
        ("payload_bytes", C.c_uint32),
    ]


class Trace(C.Structure):
    _fields_ = [("num_layers", C.c_uint32), ("out_bytes", C.c_uint32),
                ("output_checksum", C.c_uint32), ("layers", C.c_uint8 * 4096)]


class NanoBird:
    def __init__(self, model_path, dll_path):
        self.model = pathlib.Path(model_path).read_bytes()
        self.sha = K.sha256_bytes(self.model)
        self.lib = C.CDLL(str(dll_path))
        self.lib.z8ai_validate.argtypes = [C.c_char_p, C.c_size_t,
                                           C.POINTER(EngineInfo)]
        self.lib.z8ai_validate.restype = C.c_int
        self.lib.z8ai_infer.argtypes = [C.c_char_p, C.c_size_t, C.c_char_p,
                                        C.POINTER(C.c_int32), C.c_char_p,
                                        C.c_size_t, C.c_void_p]
        self.lib.z8ai_infer.restype = C.c_int
        self.info = EngineInfo()
        rc = self.lib.z8ai_validate(self.model, len(self.model), C.byref(self.info))
        if rc != 0:
            raise RuntimeError(f"z8ai_validate rc={rc}")
        shape = (self.info.in_w, self.info.in_h, self.info.in_c,
                 self.info.out_dim)
        if shape != NB_EXPECT:
            raise RuntimeError(f"unexpected NanoBird shape {shape}")
        self._scratch = C.create_string_buffer(int(self.info.scratch_bytes) + 64)
        self._out = (C.c_int32 * int(self.info.out_dim))()

    def infer(self, rgb):
        a = np.ascontiguousarray(rgb, dtype=np.uint8)
        want = (self.info.in_h, self.info.in_w, self.info.in_c)
        if a.shape != want:
            raise ValueError((a.shape, want))
        rc = self.lib.z8ai_infer(self.model, len(self.model), a.tobytes(),
                                 self._out, self._scratch, len(self._scratch),
                                 None)
        if rc != 0:
            raise RuntimeError(f"z8ai_infer rc={rc}")
        return np.asarray(list(self._out), np.int64)


def _sig(x):
    return 1.0 / (1.0 + np.exp(-float(x) / 4096.0))


def decode_simcc(out):
    from selftrain.train.simcc import decode_int
    out = np.asarray(out, np.int64).reshape(-1)
    eye = decode_int(out[2:50], out[50:82])[0]
    return {"bird_q12": int(out[0]), "vis_q12": int(out[1]),
            "eye_x_norm": float(eye[0]), "eye_y_norm": float(eye[1]),
            "p_bird": _sig(out[0]), "p_vis": _sig(out[1])}


def crop_window(image: Image.Image, cx, cy, w, h):
    sw, sh = image.size
    w = float(min(max(w, 24.0), sw))
    h = float(min(max(h, 18.0), sh))
    x0 = int(round(cx - w / 2.0))
    y0 = int(round(cy - h / 2.0))
    arr = np.asarray(image.convert("RGB"), np.uint8)
    pl = max(0, -x0)
    pt = max(0, -y0)
    pr = max(0, x0 + int(round(w)) - sw)
    pb = max(0, y0 + int(round(h)) - sh)
    if pl or pt or pr or pb:
        arr = np.pad(arr, ((pt, pb), (pl, pr), (0, 0)), mode="edge")
        x0 += pl
        y0 += pt
    crop = arr[y0:y0 + int(round(h)), x0:x0 + int(round(w))]
    if crop.size == 0:
        return None
    out = np.asarray(Image.fromarray(crop, "RGB").resize(
        (NB_EXPECT[0], NB_EXPECT[1]), Image.Resampling.LANCZOS), np.uint8)
    return out, float(x0), float(y0), w, h


def source_for(env, frame):
    if env in NATIVE:
        name, nw, nh = NATIVE[env]
        p = pathlib.Path(r"C:\Users\chyfa\AppData\Local\Temp\e7run\frames") / name / f"f{frame:04d}.png"
        with Image.open(p) as im:
            return im.convert("RGB"), nw, nh, "native"
    p = BENCH_FRAMES / env / f"f{frame:04d}.png"
    with Image.open(p) as im:
        return im.convert("RGB"), K.CANVAS_W, K.CANVAS_H, "canvas384"


def kept(rows, margins):
    return [r for r in rows
            if int(r["score"]) >= K.CAM_THR[int(r["slot"])]
            and not K.box_vetoed(r, margins.get(K.key_of(r)))]


def coarse_box(kept_rows):
    for slots in (K.BODY_SLOTS, K.HEAD_SLOTS, K.EYE_SLOTS):
        cand = [r for r in kept_rows if int(r["slot"]) in slots]
        if cand:
            return max(cand, key=lambda x: int(x["score"]))
    return None


def inside(pt, cx, cy, w, h, grow):
    return (abs(pt[0] - cx) <= (0.5 + grow) * w and
            abs(pt[1] - cy) <= (0.5 + grow) * h)


def points_of(v):
    return 1.0 if v == "eye" else 0.8 if v == "head" else 0.55 if v == "body" else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows-json", default=str(BENCH_645))
    ap.add_argument("--models", default="s2b,r20")
    ap.add_argument("--gate-json", default=str(GATE_JSON))
    ap.add_argument("--out", default=str(HERE / "eval/r20_highres.json"))
    args = ap.parse_args()
    gate_doc = json.loads(pathlib.Path(args.gate_json).read_text(encoding="utf-8"))
    t_lock = float(gate_doc["gate"]["raw_p_bird"])
    search_gate = max(t_lock, SEARCH_GATE)
    doc = json.loads(pathlib.Path(args.rows_json).read_text(encoding="utf-8"))
    frames = doc["frames"]
    engine = NanoBird(K.NANOBIRD_Z8AI, K.NANOBIRD_DLL)
    print(f"[nanobird] {engine.sha[:16]} gate p_bird>={t_lock:.5f} "
          f"search>={search_gate:.5f} p_vis>=0.5", flush=True)

    names = [m.strip() for m in args.models.split(",") if m.strip()]
    out = {"schema": "stage-r20/highres-v1",
           "source_rows": str(args.rows_json),
           "nanobird": {"sha256": engine.sha, "shape": list(NB_EXPECT),
                        "source": str(K.NANOBIRD_Z8AI)},
           "gate": {"raw_p_bird": round(t_lock, 5),
                    "search_p_bird": round(search_gate, 5), "p_vis": 0.5,
                    "geometry": "coarse lock inside box +50%; temporal lock inside previous box +100%",
                    "provenance": str(args.gate_json)},
           "sources": {
               "native": ["1_clean_gull (1270x720)", "8_flying_eagle (1280x720)",
                          "9_ferry_scene (1280x720)"],
               "canvas384": ["2_lowlight_gull", "4_blur_gull", "5_branch_gull",
                             "7_small_gull", "10_nonbird_neg"],
               "note": "same source policy as R18 Table 3; no resolution gain is claimed for canvas-only envs"},
           "models": {}}
    for nm in names:
        rows = [r for r in doc["rows"][nm]]
        margins = {K.key_of(r): int(r.get("veto_margin", 0)) for r in rows}
        base = K.score_rubric(rows, frames, margins, model=nm)
        by = {}
        for r in rows:
            by.setdefault((r["env"], int(r["frame"])), []).append(r)
        base_v = {(rec["env"], rec["frame"]): rec for rec in base["frames"]}
        res = {}
        prev_center, prev_box, prev_kept = {}, {}, {}
        for env in K.ALL_ENVS:
            n = int(frames[env])
            env_rows = []
            for fi in range(n):
                rec = base_v.get((env, fi))
                if rec is None:
                    continue
                krows = kept(by.get((env, fi), []), margins)
                box = coarse_box(krows)
                verdict = rec["verdict"]
                image, sw, sh, src_kind = source_for(env, fi)
                sx, sy = sw / K.CANVAS_W, sh / K.CANVAS_H
                raw_eye = raw_path = None
                raw_gate = 0.0
                guard_ok = geo_ok = False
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
                        eye = ((x0 + dec["eye_x_norm"] * cw) / sx,
                               (y0 + dec["eye_y_norm"] * ch) / sy)
                        geo_ok = inside(eye, cx, cy, bw, bh, 0.50)
                        if g >= t_lock:
                            raw_eye, raw_path, raw_gate = eye, "highres_body", g
                            guard_ok = geo_ok
                if verdict != "eye" and raw_eye is None and rec["n_kept"] == 0:
                    side = 0.60 * min(sw, sh)
                    w = max(64.0, side)
                    h = w * 0.75
                    centres = []
                    pc = prev_center.get(env)
                    pb = prev_box.get(env)
                    if pc is not None and prev_kept.get(env):
                        centres.append(("highres_prev", float(pc[0]) * sx,
                                        float(pc[1]) * sy, pb))
                    centres.append(("highres_center", sw / 2.0, sh / 2.0, None))
                    best = None
                    for name, cx, cy, pbox in centres:
                        crop = crop_window(image, cx, cy, w, h)
                        if crop is None:
                            continue
                        rgb, x0, y0, cw, ch = crop
                        dec = decode_simcc(engine.infer(rgb))
                        g = dec["p_bird"] if dec["p_vis"] >= 0.5 else 0.0
                        eye = ((x0 + dec["eye_x_norm"] * cw) / sx,
                               (y0 + dec["eye_y_norm"] * ch) / sy)
                        plausible = True
                        if pbox is not None:
                            plausible = inside(eye, pbox[0], pbox[1],
                                               pbox[2], pbox[3], 1.0)
                        if best is None or g > best[0]:
                            best = (g, name, eye, plausible)
                    if best is not None and best[0] >= t_lock:
                        g, name, eye, plausible = best
                        raw_eye, raw_path, raw_gate = eye, name, g
                        guard_ok = bool(plausible and g >= search_gate)
                raw_v = "eye" if raw_eye is not None else verdict
                guard_v = "eye" if (raw_eye is not None and guard_ok) else verdict
                env_rows.append({"frame": fi, "base_verdict": verdict,
                                 "raw_verdict": raw_v, "guard_verdict": guard_v,
                                 "raw_path": raw_path,
                                 "guarded": bool(raw_eye is not None and guard_ok),
                                 "geo_ok": bool(geo_ok),
                                 "gate": round(float(raw_gate), 5),
                                 "n_kept": rec["n_kept"],
                                 "src": src_kind,
                                 "base_neg_fp": bool(rec["neg_fp"]) if env == K.NEG_ENV else None})
                if raw_eye is not None and guard_ok:
                    prev_center[env] = raw_eye
                elif box is not None:
                    prev_center[env] = (float(box["cx"]), float(box["cy"]))
                else:
                    prev_center[env] = (K.CANVAS_W / 2.0, K.CANVAS_H / 2.0)
                prev_box[env] = ((float(box["cx"]), float(box["cy"]),
                                  float(box["w"]), float(box["h"]))
                                 if box is not None else None)
                prev_kept[env] = bool(krows)
            if env == K.NEG_ENV:
                base_fp = sum(1 for r in env_rows if r["base_neg_fp"])
                raw_new = sum(1 for r in env_rows if r["raw_path"] is not None)
                guard_new = sum(1 for r in env_rows if r["guarded"])
                res[env] = {"frames": n, "base_neg_fp": base_fp,
                            "raw_new_false_locks": raw_new,
                            "guarded_new_false_locks": guard_new,
                            "raw_final_neg_fp": sum(1 for r in env_rows if r["base_neg_fp"] or r["raw_path"] is not None),
                            "guarded_final_neg_fp": sum(1 for r in env_rows if r["base_neg_fp"] or r["guarded"]),
                            "raw_paths": {p: sum(1 for r in env_rows if r["raw_path"] == p)
                                          for p in ("highres_body", "highres_prev", "highres_center")}}
            else:
                be = sum(1 for r in env_rows if r["base_verdict"] == "eye")
                re_ = sum(1 for r in env_rows if r["raw_verdict"] == "eye")
                ge = sum(1 for r in env_rows if r["guard_verdict"] == "eye")
                res[env] = {"frames": n,
                            "src": "native" if env in NATIVE else "canvas384",
                            "base_eye": be, "base_eye_pct": round(100.0 * be / n, 3),
                            "raw_eye": re_, "raw_eye_pct": round(100.0 * re_ / n, 3),
                            "guarded_eye": ge, "guarded_eye_pct": round(100.0 * ge / n, 3),
                            "raw_rescues": re_ - be, "guarded_rescues": ge - be,
                            "base_pos_avg": round(100.0 * sum(points_of(r["base_verdict"]) for r in env_rows) / n, 3),
                            "raw_pos_avg": round(100.0 * sum(points_of(r["raw_verdict"]) for r in env_rows) / n, 3),
                            "guarded_pos_avg": round(100.0 * sum(points_of(r["guard_verdict"]) for r in env_rows) / n, 3),
                            "raw_paths": {p: sum(1 for r in env_rows if r["raw_path"] == p)
                                          for p in ("highres_body", "highres_prev", "highres_center")},
                            "base_verdicts": {v: sum(1 for r in env_rows if r["base_verdict"] == v)
                                              for v in ("eye", "head", "body", "miss")}}
        n_pos = sum(res[e]["frames"] for e in K.ENVS)
        base_neg = res[K.NEG_ENV]["base_neg_fp"]

        def score_of(key):
            pos = sum(res[e][f"{key}_pos_avg"] * res[e]["frames"] for e in K.ENVS) / n_pos
            neg = res[K.NEG_ENV][f"{key}_final_neg_fp"] if key != "base" else base_neg
            return pos - 0.40 * (100.0 * neg / 105), pos, neg

        bsc, bpos, _ = score_of("base")
        rsc, rpos, rneg = score_of("raw")
        gsc, gpos, gneg = score_of("guarded")
        model_out = {
            "base": {"score": round(bsc, 4), "pos_avg": round(bpos, 4),
                     "eye_pct": round(100.0 * sum(res[e]["base_eye"] for e in K.ENVS) / n_pos, 3),
                     "neg_fp": base_neg},
            "raw": {"score": round(rsc, 4), "pos_avg": round(rpos, 4),
                    "eye_pct": round(100.0 * sum(res[e]["raw_eye"] for e in K.ENVS) / n_pos, 3),
                    "neg_fp": rneg,
                    "delta_score": round(rsc - bsc, 4),
                    "new_false_locks": res[K.NEG_ENV]["raw_new_false_locks"],
                    "total_rescues": sum(res[e]["raw_rescues"] for e in K.ENVS),
                    "per_env": res},
            "guarded": {"score": round(gsc, 4), "pos_avg": round(gpos, 4),
                        "eye_pct": round(100.0 * sum(res[e]["guarded_eye"] for e in K.ENVS) / n_pos, 3),
                        "neg_fp": gneg,
                        "delta_score": round(gsc - bsc, 4),
                        "new_false_locks": res[K.NEG_ENV]["guarded_new_false_locks"],
                        "total_rescues": sum(res[e]["guarded_rescues"] for e in K.ENVS),
                        "per_env": res},
            "deltas_guarded": {e: {"eye_pct": round(res[e]["guarded_eye_pct"] - res[e]["base_eye_pct"], 3),
                                   "pos_avg": round(res[e]["guarded_pos_avg"] - res[e]["base_pos_avg"], 3),
                                   "rescues": res[e]["guarded_rescues"]}
                               for e in ("5_branch_gull", "7_small_gull",
                                         "8_flying_eagle", "9_ferry_scene")},
        }
        out["models"][nm] = model_out
        print(f"[{nm}] base(={bsc:.3f}) raw_highres={rsc:.3f} "
              f"guarded={gsc:.3f} gpos={gpos:.3f} geye={model_out['guarded']['eye_pct']:.2f} "
              f"gneg={gneg}", flush=True)
        print(f"     guarded deltas {json.dumps(model_out['deltas_guarded'])}", flush=True)
    out["wall"] = None
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.out).write_text(json.dumps(out, indent=2) + "\n",
                                      encoding="utf-8")
    print(f"[saved] {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
