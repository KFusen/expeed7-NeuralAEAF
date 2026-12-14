#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Assemble nanobird_eval.json from the measured stage artifacts + verdict."""

from __future__ import annotations

import hashlib
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
PROJ = HERE.parents[1]
if str(PROJ) not in sys.path:
    sys.path.insert(0, str(PROJ))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))


def load(path, default=None):
    p = pathlib.Path(path)
    if not p.exists():
        return default
    return json.loads(p.read_text(encoding="utf-8"))


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    export = load(HERE / "z8_nanobird.json")
    parity = load(HERE / "eval/parity.json")
    insn_nano = load(HERE / "eval/insn_nano.json")
    insn_slim = load(HERE / "eval/insn_slim.json")
    t1 = load(HERE / "eval/table1.json")
    t2 = load(HERE / "eval/table2.json")
    t3 = load(HERE / "eval/table3.json")
    leak = load(HERE / "eval/leakage.json")
    parrot = load(HERE / "eval/parrot.json")
    train = load(HERE / "logs/train_summary_base.json")

    nano_neon = insn_nano["neon"]["per_inference"]
    slim_neon = insn_slim["neon"]["per_inference"]
    speedup = slim_neon / nano_neon
    qemu_nano_ms = 1.744
    qemu_slim_ms = 3.864
    anchor_lo, anchor_hi = 3.0, 3.8
    proj_lo = anchor_lo / speedup
    proj_hi = anchor_hi / speedup

    layers = export["layers"]
    arch = {
        "bytes": export["bytes"],
        "bytes_limit": export["size_max_bytes"],
        "macs": export["macs"],
        "mac_range": export["mac_range"],
        "params": export["params"],
        "layers": export["num_layers"],
        "scratch_bytes": export["scratch_bytes"],
        "in_w": export["in_w"],
        "in_h": export["in_h"],
        "out_dim": export["out_dim"],
        "max_out_c": max(int(l["out_c"]) for l in layers),
        "ops": sorted({str(l["op"]) for l in layers}),
    }
    allowed_ops = {"CONV2D", "DWCONV2D", "LINEAR"}
    layer_ok = True
    for i, l in enumerate(layers):
        op = str(l["op"])
        oc = int(l["out_c"])
        kh, kw = int(l["kh"]), int(l["kw"])
        if op not in allowed_ops:
            layer_ok = False
        if op == "CONV2D":
            if l["out_q12"]:
                continue
            if oc > 80 or oc % 4 != 0:
                layer_ok = False
            if (kh, kw) == (3, 3):
                if int(l["in_c"]) != 3 or oc > 16:
                    layer_ok = False
            elif (kh, kw) != (1, 1):
                layer_ok = False
        elif op == "DWCONV2D":
            if oc > 80 or oc % 8 != 0 or kh * kw > 96:
                layer_ok = False
        elif op == "LINEAR":
            if oc != 82 or not l["out_q12"]:
                layer_ok = False
    arch["neon_fast_path_layers_ok"] = bool(layer_ok)
    arch["in_budget"] = bool(
        arch["mac_range"][0] <= arch["macs"] <= arch["mac_range"][1]
        and arch["bytes"] <= arch["bytes_limit"]
    )

    t1s = t1["models"]["slim_2.52M"] if t1 else None
    t1n = t1["models"]["nanobird_0.712M"] if t1 else None
    cub_delta12 = t1["gap_vs_slim"]["hit12_delta_pp"] if t1 else None
    cub_med_ratio = t1["gap_vs_slim"]["median_err_ratio"] if t1 else None
    cub_auc_delta = t1["gap_vs_slim"]["auroc_delta"] if t1 else None

    t2a = t2["variant_a_baseline"] if t2 else None
    t2b = t2["variant_b_nanobird_vetonet"] if t2 else None
    t2c = t2["variant_c_nanobird_only"] if t2 else None
    t2cj = t2.get("variant_c_youden") if t2 else None
    t3r = t3["augmented_raw"] if t3 else None
    t3g = t3["augmented_guarded"] if t3 else None

    gates = {
        "architecture_format_int8_qat": bool(arch["in_budget"] and arch["neon_fast_path_layers_ok"]),
        "bit_exact_parity_python_x86_neon": bool(parity and parity["pass"]),
        "neon_speedup_vs_slim_ge_1_5x_instructions": bool(speedup >= 1.5),
        "cub1200_eye12_within_1pp_of_slim": bool(cub_delta12 is not None and cub_delta12 >= -1.0),
        "cub1200_median_err_within_25pct_of_slim": bool(cub_med_ratio is not None and cub_med_ratio <= 1.25),
        "cub1200_auroc_within_0_01_of_slim": bool(cub_auc_delta is not None and cub_auc_delta >= -0.01),
        "cascade_dropin_not_worse": bool(t2b is not None and t2b["score"] >= t2a["score"] - 0.2 and t2b["neg_fp_frames"] <= t2a["neg_fp_frames"] + 1),
        "qfl_only_can_retire_vetonet": bool(t2c is not None and t2c["score"] >= t2a["score"] - 1.0 and t2c["neg_fp_frames"] <= t2a["neg_fp_frames"] + 1),
        "two_window_search_guarded_gain_ge_1": bool(t3g is not None and t3g["delta_score"] >= 1.0 and t3g["new_false_locks"] <= 2),
        "zero_data_leakage": bool(leak and leak["pass"]),
    }
    dropin_go = all(
        gates[k]
        for k in (
            "architecture_format_int8_qat",
            "bit_exact_parity_python_x86_neon",
            "neon_speedup_vs_slim_ge_1_5x_instructions",
            "cub1200_eye12_within_1pp_of_slim",
            "cub1200_median_err_within_25pct_of_slim",
            "cub1200_auroc_within_0_01_of_slim",
            "cascade_dropin_not_worse",
            "zero_data_leakage",
        )
    )
    search_go = bool(
        gates["two_window_search_guarded_gain_ge_1"] and gates["bit_exact_parity_python_x86_neon"] and gates["zero_data_leakage"]
    )
    verdict = {
        "dropin_slim_replacement": "GO" if dropin_go else "NO-GO",
        "retire_vetonet64": "GO" if gates["qfl_only_can_retire_vetonet"] else "NO-GO",
        "two_window_highres_search_stage_r19": "CONDITIONAL GO" if search_go else "NO-GO",
        "overall_r18": "NO-GO for the drop-in eye-refiner + built-in veto claim; GO for the R19 high-res 2-window search stage (GT validation required)",
        "rationale": [
            f"CUB-1200 eye<=12px: Slim {t1s['eye']['hit12_pct']}% vs NanoBird {t1n['eye']['hit12_pct']}% ({cub_delta12:+.3f} pp); median {t1s['eye']['median_px']} vs {t1n['eye']['median_px']} px ({cub_med_ratio:.2f}x); AUROC {t1s['auroc_bird']:.4f} vs {t1n['auroc_bird']:.4f}.",
            f"645 drop-in (b): {t2b['score']} vs baseline {t2a['score']} ({t2b['score']-t2a['score']:+.4f}), negFP {t2b['neg_fp_frames']} vs {t2a['neg_fp_frames']}.",
            f"645 QFL-only (c): {t2c['score']} ({t2c['score']-t2a['score']:+.4f}), eye {t2c['eye_pct']}% vs {t2a['eye_pct']}%, negFP {t2c['neg_fp_frames']} vs {t2a['neg_fp_frames']} -> VetoNet-64 cannot be retired.",
            f"2-window guarded: {t3g['delta_score']:+.4f} score, {t3g['total_rescues']} rescues, {t3g['new_false_locks']} new negative FP (raw: {t3r['delta_score']:+.4f}, {t3r['new_false_locks']} new FP).",
            f"NEON instructions {nano_neon:,} vs Slim {slim_neon:,} ({speedup:.3f}x fewer); projected CPU1 {proj_lo:.2f}-{proj_hi:.2f} ms/window (2 windows {2*proj_lo:.2f}-{2*proj_hi:.2f} ms).",
            f"Blob {arch['bytes']} B vs 41,096 B; {arch['macs']/1e6:.4f} MMACs vs 2.5197 MMACs.",
        ],
    }

    payload = {
        "schema": "stage-r18/nanobird-eval-v1",
        "model": {
            "name": "Z8-NanoBird",
            "file": str(HERE / "z8_nanobird.z8ai"),
            "sha256": sha(HERE / "z8_nanobird.z8ai"),
            **arch,
            "format": "Z8AI v1 (kind=1 BIRD_REFINE, in 64x48x3 NHWC int8, out 82 Q12)",
            "training": {
                "fp32_epochs": 22,
                "qat_epochs": 8,
                "qfl": "binary QFL, q=exp(-eye_err_px/8), q=0 on hard negatives, q=0.5 on no-eye positives",
                "simcc": "48 x-bins + 32 y-bins Gaussian soft targets + expectation Smooth-L1",
                "best_epoch": train["best"]["epoch"] if train else None,
                "best_qat_epoch": train.get("best_qat", {}).get("epoch") if train else None,
                "best_val": train["best"]["metrics"] if train else None,
            },
        },
        "speed": {
            "method": "qemu-aarch64 -d nochain,in_asm,exec, reps1-reps0; ARMv8.0 integer NEON twin vs scalar c_engine",
            "nanobird_neon_instructions": nano_neon,
            "nanobird_scalar_instructions": insn_nano["scalar"]["per_inference"],
            "nanobird_neon_over_scalar_speedup": insn_nano["speedup_instructions_scalar_over_neon"],
            "slim_neon_instructions": slim_neon,
            "slim_scalar_instructions": insn_slim["scalar"]["per_inference"],
            "slim_neon_over_scalar_speedup": insn_slim["speedup_instructions_scalar_over_neon"],
            "nanobird_vs_slim_neon_speedup": round(speedup, 4),
            "qemu_wall_ms_nanobird_neon": qemu_nano_ms,
            "qemu_wall_ms_slim_neon": qemu_slim_ms,
            "qemu_wall_speedup": round(qemu_slim_ms / qemu_nano_ms, 4),
            "cpu1_anchor_ms_slim": [anchor_lo, anchor_hi],
            "projected_cpu1_ms_per_window": [round(proj_lo, 3), round(proj_hi, 3)],
            "projected_cpu1_ms_two_windows": [round(2 * proj_lo, 3), round(2 * proj_hi, 3)],
        },
        "parity": parity,
        "table1_cub1200": t1,
        "table2_cascade645": t2,
        "table3_highres_search": t3,
        "parrot": parrot,
        "leakage": leak,
        "gates": gates,
        "verdict": verdict,
    }
    pathlib.Path(HERE / "nanobird_eval.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"gates": gates, "verdict": verdict}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
