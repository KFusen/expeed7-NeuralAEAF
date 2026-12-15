#!/usr/bin/env python3
"""Apples-to-apples evaluation of Nikon Stock SAD vs Z8-NPDNet-v4 against
100% pure physical lens-encoder ground truth (NPD1 v2 held-out files only).

Unlike ``eval_report.json``'s ``suite6`` (which also includes the 32-frame
NPD1 v1 ``v135_b2`` set without encoder telemetry and substitutes Nikon's
``disparity_q8`` on ``D < 3`` windows for native-GT sources), this script:
  1. Excludes ``v135_b2`` (no physical encoder) and evaluates strictly on the
     21 ``NPD1 v2`` physical-encoder held-out datasets (1,328 frames / 20,417
     non-empty windows).
  2. Uses strictly ``gt = fr["gt_disp"]`` (converted from live lens encoder
     ``0xA037D1F20``) for BOTH Nikon Stock SAD and Z8-NPDNet-v4 — zero Nikon
     disparity values enter the ground truth.
  3. Reports complete, non-overlapping bins covering the full defocus range
     including ``[40, 58)`` and ``[58, 80)`` where the true valley exceeds the
     hardware 65-lag (``-32..+32 px``) correlation window.
"""
from __future__ import annotations

import json
import os
import pathlib
import sys
from typing import Any

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]

# Allow pointing to an external training workspace containing the raw captures
DATA_SCRIPT_DIR = pathlib.Path(os.environ.get("Z8_NPD_SCRIPT_DIR", str(HERE)))
if str(DATA_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(DATA_SCRIPT_DIR))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import dataset_z8npd as D  # noqa: E402
import model_z8npd as M  # noqa: E402
import v135_encoder_pools as vp  # noqa: E402

BINS = [
    (0.0, 4.0, "[0,4)"),
    (4.0, 12.0, "[4,12)"),
    (12.0, 25.0, "[12,25)"),
    (25.0, 40.0, "[25,40)"),
    (40.0, 58.0, "[40,58)"),
    (58.0, 80.0, "[58,80)"),
    (80.0, 1e9, "[80,inf)"),
]


def _err_stats(lst: list[tuple], idx: int) -> dict[str, Any]:
    if not lst:
        return {"n": 0, "median_ae_px": None, "mae_px": None, "sign_acc": None}
    errs = [abs(r[idx] - r[1]) for r in lst]
    sgn = [
        (np.sign(r[idx]) == np.sign(r[1])) if abs(r[1]) > 1e-9 else (abs(r[idx]) < 0.5)
        for r in lst
    ]
    return {
        "n": len(lst),
        "median_ae_px": round(float(np.median(errs)), 4),
        "mae_px": round(float(np.mean(errs)), 4),
        "sign_acc": round(float(np.mean(sgn)), 4),
    }


def main() -> int:
    ckpt = pathlib.Path(
        os.environ.get(
            "Z8_NPD_QAT_PT",
            str(REPO_ROOT / "models" / "neural_pdaf" / "v4_c525_c528" / "z8_npd_qat_state.pt"),
        )
    )
    out_json = pathlib.Path(
        os.environ.get(
            "Z8_PURE_ENC_OUT",
            str(REPO_ROOT / "docs" / "benchmarks" / "npdnet_v4_vs_stock_pure_encoder_eval.json"),
        )
    )

    model = M.Z8NPDNet16()
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    model.eval()
    exp = model.export_int8()

    frames = []
    sources_used = []
    for s in vp.SOURCES:
        if s["name"] == "v135_b2":
            continue
        f = vp.load_frames(s["dir"], s["name"], s["held"], s["gt_fn"], "heldout", s["skip_zero"])
        frames += f
        sources_used.append({"name": s["name"], "n_frames": len(f), "held_files": len(s["held"])})

    w_rows = []  # (abs_gt, gt, stock_ok, stock_disp, nn_hc, nn_disp, src)
    f_rows = []  # (abs_gt, gt, stock_has_valid, stock_med, nn_has_hc, nn_med)

    for fr in frames:
        gt = fr["gt_disp"]
        if gt is None:
            continue
        feats = vp._frame_feats(fr["windows"], D, False)
        out = M.infer_frame_int8(feats, exp)
        st_vals = []
        nn_vals = []
        for i, w in enumerate(fr["windows"]):
            if w["empty"]:
                continue
            stock_ok = vp._valid_label(w)
            stock_disp = (w["disparity_q8"] / 256.0) if stock_ok else float("nan")
            nn_disp = float(out["disp_fused_q8"][i]) / 256.0
            nn_hc = int(out["quality"][i]) >= 128 and int(out["valid"][i]) >= 128
            w_rows.append((abs(gt), gt, stock_ok, stock_disp, nn_hc, nn_disp, fr["source"]))
            if stock_ok:
                st_vals.append(stock_disp)
            if nn_hc:
                nn_vals.append(nn_disp)
        f_rows.append(
            (
                abs(gt),
                gt,
                len(st_vals) > 0,
                float(np.median(st_vals)) if st_vals else float("nan"),
                len(nn_vals) > 0,
                float(np.median(nn_vals)) if nn_vals else float("nan"),
            )
        )

    win_bins = {}
    frm_bins = {}
    for lo, hi, lbl in BINS:
        wsub = [r for r in w_rows if lo <= r[0] < hi]
        st_ok = [r for r in wsub if r[2]]
        nn_hc = [r for r in wsub if r[4]]
        d3_all = [r for r in wsub if not r[2]]
        d3_hc = [r for r in wsub if (not r[2]) and r[4]]
        win_bins[lbl] = {
            "n": len(wsub),
            "stock_valid_pct": round(100.0 * len(st_ok) / len(wsub), 2) if wsub else 0.0,
            "stock_on_d_lt3": _err_stats(st_ok, 3),
            "nn_v4_hc_pct": round(100.0 * len(nn_hc) / len(wsub), 2) if wsub else 0.0,
            "nn_v4_on_same_d_lt3": _err_stats(st_ok, 5),
            "nn_v4_on_hc": _err_stats(nn_hc, 5),
            "nn_v4_on_all": _err_stats(wsub, 5),
            "n_stock_d3": len(d3_all),
            "nn_v4_d3_hc_rescue": _err_stats(d3_hc, 5),
        }

        fsub = [r for r in f_rows if lo <= r[0] < hi]
        fst = [r for r in fsub if r[2]]
        fnn = [r for r in fsub if r[4]]
        frb_all = [r for r in fsub if not r[2]]
        frb_resc = [r for r in fsub if (not r[2]) and r[4]]
        frm_bins[lbl] = {
            "n_frames": len(fsub),
            "stock_valid_frame_pct": round(100.0 * len(fst) / len(fsub), 2) if fsub else 0.0,
            "stock_frame_median": _err_stats(fst, 3),
            "nn_v4_hc_frame_pct": round(100.0 * len(fnn) / len(fsub), 2) if fsub else 0.0,
            "nn_v4_frame_median": _err_stats(fnn, 5),
            "n_stock_redbox_frames": len(frb_all),
            "nn_v4_redbox_rescue": _err_stats(frb_resc, 5),
        }

    report = {
        "model": "Z8-NPDNet-v4",
        "checkpoint": "models/neural_pdaf/v4_c525_c528/z8_npd_qat_state.pt",
        "ground_truth": "100% pure physical lens encoder (0xA037D1F20); 0% Nikon stock disparity used in GT",
        "diff_vs_eval_report_suite6": (
            "Excludes v135_b2 (32 frames / 215 windows, NPD1 v1 without physical encoder) "
            "and never substitutes Nikon stock disparity_q8 on D<3 windows."
        ),
        "n_sources": len(sources_used),
        "n_frames": len(f_rows),
        "n_windows": len(w_rows),
        "sum_window_bins": sum(v["n"] for v in win_bins.values()),
        "sum_frame_bins": sum(v["n_frames"] for v in frm_bins.values()),
        "sources": sources_used,
        "window_level": win_bins,
        "frame_level_median": frm_bins,
    }

    assert report["sum_window_bins"] == report["n_windows"]
    assert report["sum_frame_bins"] == report["n_frames"]

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_json} (frames={report['n_frames']}, windows={report['n_windows']})")
    for lbl, wb in win_bins.items():
        fb = frm_bins[lbl]
        print(
            f"WIN {lbl:9s}: N={wb['n']:5d} | Stk {wb['stock_valid_pct']:5.1f}% "
            f"(n={wb['stock_on_d_lt3']['n']:4d} {wb['stock_on_d_lt3']['median_ae_px']}/{wb['stock_on_d_lt3']['mae_px']}) | "
            f"v4@D<3 ({wb['nn_v4_on_same_d_lt3']['median_ae_px']}/{wb['nn_v4_on_same_d_lt3']['mae_px']}) | "
            f"v4 HC {wb['nn_v4_hc_pct']:5.1f}% | v4@ALL ({wb['nn_v4_on_all']['median_ae_px']}/{wb['nn_v4_on_all']['mae_px']}/sgn={wb['nn_v4_on_all']['sign_acc']}) | "
            f"D3_HC n={wb['nn_v4_d3_hc_rescue']['n']:4d} ({wb['nn_v4_d3_hc_rescue']['median_ae_px']}/{wb['nn_v4_d3_hc_rescue']['mae_px']}/sgn={wb['nn_v4_d3_hc_rescue']['sign_acc']})"
        )
    print()
    for lbl, fb in frm_bins.items():
        print(
            f"FRM {lbl:9s}: Fr={fb['n_frames']:4d} | Stk {fb['stock_valid_frame_pct']:5.1f}% "
            f"(n={fb['stock_frame_median']['n']:3d} {fb['stock_frame_median']['median_ae_px']}/{fb['stock_frame_median']['mae_px']}) | "
            f"v4 {fb['nn_v4_hc_frame_pct']:5.1f}% ({fb['nn_v4_frame_median']['median_ae_px']}/{fb['nn_v4_frame_median']['mae_px']}) | "
            f"RB {fb['nn_v4_redbox_rescue']['n']}/{fb['n_stock_redbox_frames']} ({fb['nn_v4_redbox_rescue']['median_ae_px']}/{fb['nn_v4_redbox_rescue']['mae_px']}/sgn={fb['nn_v4_redbox_rescue']['sign_acc']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
