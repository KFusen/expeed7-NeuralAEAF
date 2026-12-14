#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Backlit green parrot: 2.52M Slim vs Z8-NanoBird on the exact S2B crops.

Uses the shipped S2B Stage-1 rows and veto margins for the parrot
(``eval/s2b_parrot.json``).  Both refiners see the same firmware 96x64 crop;
NanoBird consumes the 64x48 downsample.  True eye is the published
(526.0, 291.144) preview coordinate, tolerance 24 px.
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
PROJ = HERE.parents[1]
if str(PROJ) not in sys.path:
    sys.path.insert(0, str(PROJ))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from nb_common import (  # noqa: E402
    CAM_THR,
    OLD_Z8AI,
    PARROT,
    PREV_H,
    PREV_W,
    Q12,
    Z8Engine,
    box_vetoed,
    crop96_rgb,
    decode_simcc,
    key_of,
    preview_nv12,
    read_json,
    resize_rgb_to_nano,
)

TRUE_EYE = (526.0, 291.144)
TOL = 24.0


def dist(a, b):
    return float(((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5)


def main() -> int:
    from PIL import Image

    bench = read_json(
        PROJ / "selftrain/sony_research/stage_s2b_npu_distill/eval/s2b_parrot.json"
    )
    rows = bench["models"]["s2b"]["runs"]["canvas"]["rows"]
    with Image.open(PARROT) as handle:
        photo = handle.convert("RGB").resize((PREV_W, PREV_H), Image.Resampling.BILINEAR)
    y, uv = preview_nv12(np.asarray(photo, np.uint8))
    dll = HERE / "build/z8ai_infer_nanobird.dll"
    slim = Z8Engine(OLD_Z8AI, dll, expect=(96, 64, 3, 82))
    nano = Z8Engine(HERE / "z8_nanobird.z8ai", dll, expect=(64, 48, 3, 82))
    cal = read_json(HERE / "eval/table2.json")["calibration_val"]
    t_lock = float(cal["lock_threshold_p_bird"])
    t_lock_q12 = float(np.log(t_lock / (1.0 - t_lock)) * Q12)
    t_veto = float(cal["veto_threshold_p_bird_x_vis"])
    margins = {key_of(r): int(r.get("veto_margin", 0)) for r in rows}

    records = []
    slim_final = None
    nano_final = None
    nano_qfl_final = None
    for r in rows:
        hp = r.get("head_path") or {}
        if not hp.get("crop96"):
            continue
        x0, y0 = int(hp["crop96"][0]), int(hp["crop96"][1])
        rgb96 = crop96_rgb(y, uv, x0, y0)
        s = decode_simcc(slim.infer(rgb96))
        n = decode_simcc(nano.infer(resize_rgb_to_nano(rgb96)))
        s_eye = (x0 + s["eye_x_norm"] * 96.0, y0 + s["eye_y_norm"] * 64.0)
        n_eye = (x0 + n["eye_x_norm"] * 96.0, y0 + n["eye_y_norm"] * 64.0)
        rec = {
            "slot": int(r["slot"]),
            "score": int(r["score"]),
            "veto_margin": int(r["veto_margin"]),
            "slim_bird": s["bird_q12"],
            "slim_vis": s["vis_q12"],
            "slim_eye": [round(s_eye[0], 3), round(s_eye[1], 3)],
            "slim_err": round(dist(s_eye, TRUE_EYE), 3),
            "nano_bird": n["bird_q12"],
            "nano_vis": n["vis_q12"],
            "nano_p_bird": round(n["p_bird"], 5),
            "nano_p_vis": round(n["p_vis"], 5),
            "nano_eye": [round(n_eye[0], 3), round(n_eye[1], 3)],
            "nano_err": round(dist(n_eye, TRUE_EYE), 3),
        }
        records.append(rec)

        # deployed 04.52.b6 gate: CAM + VetoNet-64 + Slim bird>=4000/vis>=0
        gate = (
            int(r["score"]) >= CAM_THR[int(r["slot"])]
            and not box_vetoed(r, int(r["veto_margin"]))
        )
        if (
            slim_final is None
            and gate
            and int(r["slot"]) in (0, 1)
            and s["bird_q12"] >= 4000
            and s["vis_q12"] >= 0
        ):
            slim_final = rec
        if (
            nano_final is None
            and gate
            and int(r["slot"]) in (0, 1)
            and n["bird_q12"] >= t_lock_q12
            and n["vis_q12"] >= 0
        ):
            nano_final = rec
        if (
            nano_qfl_final is None
            and int(r["score"]) >= CAM_THR[int(r["slot"])]
            and n["p_bird"] * n["p_vis"] >= t_veto
            and int(r["slot"]) in (0, 1)
            and n["bird_q12"] >= t_lock_q12
            and n["vis_q12"] >= 0
        ):
            nano_qfl_final = rec

    best = min(records, key=lambda r: r["nano_err"])
    report = {
        "schema": "stage-r18/parrot-v1",
        "true_eye": list(TRUE_EYE),
        "tolerance_px": TOL,
        "gate": {"nanobird_p_bird": round(t_lock, 5), "qfl_veto": round(t_veto, 5)},
        "rows": records,
        "slim_final": slim_final,
        "nanobird_final": nano_final,
        "nanobird_qfl_only_final": nano_qfl_final,
        "slim_pass": bool(slim_final is not None and slim_final["slim_err"] <= TOL),
        "nanobird_pass": bool(nano_final is not None and nano_final["nano_err"] <= TOL),
        "nanobird_qfl_only_pass": bool(
            nano_qfl_final is not None and nano_qfl_final["nano_err"] <= TOL
        ),
        "best_nanobird_crop_err": best["nano_err"],
    }
    (HERE / "eval/parrot.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "slim_final": slim_final,
                "nanobird_final": nano_final,
                "nanobird_qfl_only_final": nano_qfl_final,
                "pass": [report["slim_pass"], report["nanobird_pass"], report["nanobird_qfl_only_pass"]],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
