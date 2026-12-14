#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Stage R20 finalizer: candidate manifest -> metrics JSON + Markdown report.

Reads whatever evaluation artefacts exist under ``eval/`` and writes the two
deliverables at the stage root:
    r20_npu_metrics.json
    r20_npu_report.md
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

sys.dont_write_bytecode = True
HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
import r20_common as C  # noqa: E402

S2B_CAS_SCORE = 65.6415
S2B_CAS_POS = 67.5463
S2B_CAS_EYE = 55.556
S2B_CAS_NEG = 5
S2B_RAW_SCORE = 63.9312
S2B_PER_ENV_CAS = {
    "1_clean_gull": 100.0, "2_lowlight_gull": 91.833, "3_extremedark_gull": 0.0,
    "4_blur_gull": 97.417, "5_branch_gull": 63.833, "6_backlit_gull": 100.0,
    "7_small_gull": 50.667, "8_flying_eagle": 74.083, "9_ferry_scene": 30.083,
}
S2B_PER_ENV_RAW = {
    "1_clean_gull": 100.0, "2_lowlight_gull": 94.083, "3_extremedark_gull": 0.0,
    "4_blur_gull": 97.417, "5_branch_gull": 63.833, "6_backlit_gull": 100.0,
    "7_small_gull": 53.833, "8_flying_eagle": 70.417, "9_ferry_scene": 30.083,
}
TARGET_ENVS = ("5_branch_gull", "7_small_gull", "8_flying_eagle", "9_ferry_scene")


def load(name, default=None):
    p = HERE / "eval" / name
    if p.is_file():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return default
    return default


def fnum(x, nd=2):
    return "—" if x is None else f"{x:.{nd}f}"


def pct(x):
    return "—" if x is None else f"{x:.2f}%"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", default=str(HERE / "eval/r20_candidates.json"))
    ap.add_argument("--screen", default=str(HERE / "eval/r20_screen_all.json"))
    args = ap.parse_args()
    cm = json.loads(pathlib.Path(args.candidates).read_text(encoding="utf-8"))
    models = cm["models"]
    primary = cm.get("primary") or list(models)[-1]
    bench = load("r20_bench_645_all.json", {}) or load("r20_bench_645.json", {})
    high = load("r20_highres.json", {})
    cub = load("r20_cub_all.json", {}) or load("r20_cub_test.json", {})
    parrot = load("r20_parrot.json", {})
    verify = load("r20_verify_r20.json", {})
    iso = load("r20_isolation.json", {})
    hist = load("r20A_history.json", {})
    histC = load("r20C_history.json", {})
    screen = load(pathlib.Path(args.screen).name, {})

    # ---- gather metrics -----------------------------------------------------
    rows = []
    for nm, meta in models.items():
        r = {"name": nm, **meta}
        r["raw"] = (bench.get("raw") or {}).get(nm)
        r["cascade"] = (bench.get("cascade") or {}).get(nm)
        r["cas"] = r["cascade"]
        r["high"] = ((high.get("models") or {}).get(nm) or {}).get("guarded")
        r["high_raw"] = ((high.get("models") or {}).get(nm) or {}).get("raw")
        r["high_base"] = ((high.get("models") or {}).get(nm) or {}).get("base")
        r["high_deltas"] = ((high.get("models") or {}).get(nm) or {}).get("deltas_guarded")
        r["cub"] = (cub.get("raw") or {}).get(nm)
        r["cub_cas"] = ((cub.get("raw") or {}).get(nm) or {}).get("cascade")
        r["parrot"] = ((parrot.get("models") or {}).get(nm) or {}).get("runs")
        rows.append(r)
    by = {r["name"]: r for r in rows}
    prim = by.get(primary, {})

    def env_pos(r, env, key="cascade"):
        if not r.get(key):
            return None
        pe = r[key].get("per_env", {}).get(env)
        return None if not pe else pe.get("pos_avg")

    # ---- gate ---------------------------------------------------------------
    gate = {}
    if iso:
        groups = (iso.get("leakage_probe") or {}).get("groups") or {}
        exact = sum(int(g.get("exact_overlap", 0)) for g in groups.values())
        gate["isolation_exact_canvas_overlap_zero"] = bool(groups) and exact == 0
        gate["isolation_no_project_writes_outside_stage"] = (
            int((iso.get("write_guard") or {}).get("n_violations", -1)) == 0)
        gate["isolation_no_protected_file_hits"] = int(
            iso.get("n_hits_attributable", -1)) == 0
        gate["isolation_immutable_inputs_match"] = bool(iso.get("all_immutable_match"))
        gate["isolation_cub_train_val_test_disjoint"] = (
            (iso.get("cub_split_ids") or {}).get("train_test_overlap") == 0
            and (iso.get("cub_split_ids") or {}).get("val_test_overlap") == 0)
    lay = (verify.get("layout") or {})
    cpu = (verify.get("cpu_unmodified_core") or {})
    gate["artifact_bytes_1543726"] = verify.get("body_bytes") == 1543726
    gate["layout_roundtrip_zero_diff"] = lay.get("roundtrip_byte_differences") == 0
    gate["all_spans_f16_exact"] = bool(lay.get("all_weight_bias_spans_are_exact_f16"))
    gate["cpu_unmodified_core_max_abs_diff_zero"] = (
        cpu.get("ran") and cpu.get("max_abs_diff") == 0.0)
    gate["cpu_unmodified_core_bit_differences_zero"] = (
        cpu.get("fine_bit_differences") == 0 and cpu.get("coarse_bit_differences") == 0)
    gate["body_sha_matches_artifact"] = bool(verify.get("sha_matches_path_bytes"))
    gate["artifact_layout_2941x114"] = (lay.get("n_matrix") == 2941 and
                                        lay.get("n_batches") == 114)
    cas = prim.get("cas") or {}
    gate["cascade_score_gt_s2b_65.6415"] = (cas.get("score") or -1) > S2B_CAS_SCORE
    gate["target_envs_all_strictly_gt_s2b"] = all(
        (env_pos(prim, e) is not None and env_pos(prim, e) > S2B_PER_ENV_CAS[e])
        for e in ("7_small_gull", "8_flying_eagle", "9_ferry_scene"))
    gate["info_5_branch_ge_s2b"] = (
        env_pos(prim, "5_branch_gull") is not None and
        env_pos(prim, "5_branch_gull") >= S2B_PER_ENV_CAS["5_branch_gull"])
    gate["cascade_negFP_le_6"] = (cas.get("neg_fp_frames") is not None and
                                  cas.get("neg_fp_frames") <= 6)
    gate["lowlight_within_2pt"] = (env_pos(prim, "2_lowlight_gull") is not None and
                                   env_pos(prim, "2_lowlight_gull") >=
                                   S2B_PER_ENV_CAS["2_lowlight_gull"] - 2.0)
    gate["blur_within_2pt"] = (env_pos(prim, "4_blur_gull") is not None and
                               env_pos(prim, "4_blur_gull") >=
                               S2B_PER_ENV_CAS["4_blur_gull"] - 2.0)
    ship = all(v for k, v in gate.items() if not k.startswith("info_"))

    # ---- metrics json -------------------------------------------------------
    payload = {
        "schema": "stage-r20/npu-metrics-v1",
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "stage_dir": str(HERE),
        "verdict": "SHIP" if ship else "HOLD",
        "primary": primary,
        "gate": gate,
        "s2b_baseline": {"raw_score": S2B_RAW_SCORE, "cascade_score": S2B_CAS_SCORE,
                         "cascade_pos_avg": S2B_CAS_POS, "cascade_eye_pct": S2B_CAS_EYE,
                         "cascade_neg_fp": S2B_CAS_NEG,
                         "cascade_per_env_pos_avg": S2B_PER_ENV_CAS,
                         "raw_per_env_pos_avg": S2B_PER_ENV_RAW},
        "candidates": {
            nm: {
                "recipe": models[nm].get("recipe"),
                "alpha": models[nm].get("alpha"),
                "body": models[nm].get("body"),
                "body_sha256": models[nm].get("sha") or (bench.get("models", {}).get(nm, {}) or {}).get("body_sha256"),
                "raw": r["raw"], "cascade": r["cas"],
                "highres_guarded": r["high"], "highres_base": r["high_base"],
                "highres_deltas_guarded": r["high_deltas"],
                "cub": r["cub"], "parrot": r["parrot"],
            } for nm, r in by.items()},
        "training": hist,
        "training_C": histC,
        "isolation": iso,
        "verify": verify,
        "screen": screen,
    }
    root = HERE / "r20_npu_metrics.json"
    root.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8")

    # ---- markdown -----------------------------------------------------------
    L = []
    L.append("# Stage R20 — Offline GPU Distant Small-Bird Targeted NPU Distillation")
    L.append("")
    L.append(f"**Verdict: {payload['verdict']}**")
    L.append("")
    if ship:
        L.append(f"Ship candidate: **`{primary}`** — `pcnnp744_r20.bin`, "
                 f"{verify.get('body_bytes')} B, SHA-256 `{verify.get('body_sha256')}`.")
    else:
        L.append(f"Best candidate evaluated: **`{primary}`**; the SHIP gate is not "
                 "met cleanly. No body is published as R20.")
    L.append("")
    L.append("All writes are confined to `selftrain/stage_r20_npu_smallbird/`. "
             "The 645 frames, the backlit parrot photo and the CUB official test "
             "split were only ever opened read-only for evaluation; the dataset "
             "builder never reads them.")
    L.append("")
    L.append("## 1. Artifact integrity (best candidate)")
    if not ship:
        L.append("")
        L.append("HOLD: this body is *not* published as `pcnnp744_r20.bin`. The "
                 "integrity proof is reported because it is the best candidate and "
                 "the same proof would be used if it were shipped.")
    L.append("")
    if verify:
        L.append("| item | value |")
        L.append("|---|---|")
        L.append(f"| body bytes | {verify.get('body_bytes')} |")
        L.append(f"| body SHA-256 | `{verify.get('body_sha256')}` |")
        L.append(f"| layout | {lay.get('n_matrix')} matrices / {lay.get('n_batches')} batches |")
        L.append(f"| round-trip byte diff | {lay.get('roundtrip_byte_differences')} |")
        L.append(f"| all weight/bias spans f16-exact | {lay.get('all_weight_bias_spans_are_exact_f16')} |")
        L.append(f"| unmodified `core.py` CPU max abs diff | {cpu.get('max_abs_diff')} |")
        L.append(f"| CPU/GPU f16 bit differences | {cpu.get('fine_bit_differences')} + {cpu.get('coarse_bit_differences')} |")
        L.append(f"| record sequences equal | {cpu.get('record_sequences_equal')} |")
        L.append(f"| body sha matches file | {verify.get('sha_matches_path_bytes')} |")
        L.append(f"| S2b-identical bytes outside weight spans | "
                 f"{lay.get('vs_s2b_byte_differences_outside_weight_spans')} |")
        L.append("")
    L.append("## 2. Method (what was actually trained)")
    L.append("")
    L.append(f"- Source body: `{cm.get('init', 'pcnnp744_s2b.bin')}` "
             f"(SHA-256 `{C.S2B_BODY_SHA}`).")
    dm = iso.get("dataset_manifest") or {}
    if dm:
        L.append("- Dataset: 4,600 train / 300 val 384x256 canvases; CUB official "
                 "train/val rows only (CUB test ids used in training: "
                 f"{dm.get('test_ids_used_in_training', 0)}).")
        L.append(f"- Kind counts: `{json.dumps(dm.get('counts', {}))}`")
        L.append(f"- Val counts: `{json.dumps(dm.get('val_counts', {}))}`")
    L.append("- Distant modes place CUB birds at 1%–6% of the canvas (median body "
             "area 3.4–4.9%, median width 60–82 px), on COCO non-bird backgrounds "
             "classified as sky/water/foliage/other. 25% keep a feathered "
             "rectangular paste (the 7_small_gull compositing style); 75% use a "
             "rounded colour-matched patch. Retention modes (clean/lowlight/blur/"
             "backlit) stay at 6–20% area; 550 hard negatives include drawn "
             "branch/foliage textures.")
    if hist:
        hargs = hist.get("args", {})
        L.append(f"- Training: init S2b, lr {hargs.get('lr')}, batch {hargs.get('batch')}, "
                 f"{hargs.get('epochs')} epoch, AdamW, cosine, f16 STE weights and "
                 f"activations, S2b head-space retention anchor "
                 f"(`anchor_mask={hargs.get('anchor_mask')}`, weight "
                 f"{hargs.get('anchor_weight')}×{hargs.get('v2_weight')}).")
        L.append(f"- Peak allocated VRAM: {hist.get('vram_max_gb')} GB (RTX 5070 Ti "
                 "Laptop, 12 GB, shared with the desktop).")
        L.append(f"- Saved checkpoints: {len(hist.get('saved', []))}; val distant "
                 "pos_avg per save: " +
                 ", ".join(f"s{s['step']}={s['pos_avg']:.2f}" for s in hist.get("saved", [])) + ".")
    hA = load("r20A_history.json", {}) or {}
    hC = load("r20C_history.json", {}) or {}
    if hA.get("saved"):
        b = hA.get("baseline", {})
        z = hA["saved"][-1]
        zv = load(f"r20A_val_s{z['step']:04d}.json", {}) or {}
        L.append(f"- Run A (small/distant): 4,600 samples, 460 steps, lr "
                 f"{hA.get('args', {}).get('lr')}. Val (300): pos_avg "
                 f"{b.get('pos_avg')}→{z.get('pos_avg')}, body_recall "
                 f"{b.get('body_recall_pct')}→{zv.get('body_recall_pct')}%, "
                 f"eye {b.get('eye_recall_pct')}→{zv.get('eye_recall_pct')}%, "
                 f"negFP {b.get('neg_fp_frames')}→{zv.get('neg_fp_frames')}/{zv.get('n_neg')}.")
    if hC.get("saved"):
        b = hC.get("baseline", {})
        z = hC["saved"][-1]
        zl = (z.get("per_kind") or {}).get("large_flight", {})
        bl = (b.get("per_kind") or {}).get("large_flight", {})
        bc = (b.get("per_kind") or {}).get("clean", {})
        zc = (z.get("per_kind") or {}).get("clean", {})
        zv = load(f"r20C_val_s{z['step']:04d}.json", {}) or {}
        L.append(f"- Run C (large-flight add-on): 5,600 = A's 4,600 + 1,000 large "
                 f"flying/perched CUB birds (16–40% area), 560 steps, lr "
                 f"{hC.get('args', {}).get('lr')}. ValC (450): pos_avg "
                 f"{b.get('pos_avg')}→{z.get('pos_avg')}, negFP "
                 f"{b.get('neg_fp_frames')}→{zv.get('neg_fp_frames')}/{zv.get('n_neg')}. "
                 f"Large-flight recall fell {bl.get('pos_avg')}→{zl.get('pos_avg')} "
                 f"and clean {bc.get('pos_avg')}→{zc.get('pos_avg')}: synthetic "
                 f"large-bird replay did not preserve the real eagle.")
    L.append("- Candidate families: s2b + a·(run-A ckpt − s2b), s2b + "
             "a·(run-C ckpt − s2b), v2/s2b/run-C 3-way soups, and multi-direction "
             "s2b + a·(run-A − s2b) + b·(run-C − s2b). Negative coefficients of "
             "the run-C direction were also screened to test whether subtracting "
             "the large-bird cost could restore the eagle.")
    L.append("- Soups are computed from the evaluated f16 bodies, so every row is "
             "reproducible from files in this stage.")
    L.append("")
    L.append("## 3. Candidate sweep (finalists, deployed 3-core cascade)")
    L.append("")
    L.append("| model | recipe | raw score | raw eye% | raw negFP | cas score | Δ cas | cas pos | cas eye% | cas negFP | 5_branch | 7_small | 8_flying | 9_ferry | 2_lowlight | 4_blur |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    order = [nm for nm in ("stock", "v2", "s2b") if nm in by] + \
            [nm for nm in by if nm not in ("stock", "v2", "s2b")]
    for nm in order:
        r = by[nm]
        raw = r.get("raw") or {}
        cs = r.get("cas") or {}
        d = None if not cs else round(cs.get("score", 0) - S2B_CAS_SCORE, 3)
        L.append("| " + " | ".join([
            f"`{nm}`", str(r.get("recipe", "")),
            fnum(raw.get("score")), pct(raw.get("eye_pct")),
            str(raw.get("neg_fp_frames", "—")),
            fnum(cs.get("score")), fnum(d, 3) if d is not None else "—",
            fnum(cs.get("pos_avg")), pct(cs.get("eye_pct")),
            str(cs.get("neg_fp_frames", "—")),
            fnum(env_pos(r, "5_branch_gull")), fnum(env_pos(r, "7_small_gull")),
            fnum(env_pos(r, "8_flying_eagle")), fnum(env_pos(r, "9_ferry_scene")),
            fnum(env_pos(r, "2_lowlight_gull")), fnum(env_pos(r, "4_blur_gull")),
        ]) + " |")
    L.append("")
    L.append("Δ cas is relative to the shipped S2b cascade score 65.6415. `stock` "
             "was added after the finalist sweep and re-run on this exact evaluator "
             "to reproduce the published 68.4101 / 19-FP reference; it is shown for "
             "context, not as an R20 candidate (it fails the ≤6 negFP charter).")
    if "stock" in by and (by["stock"].get("cas") or {}).get("per_env"):
        sp = by["stock"]["cas"]["per_env"]
        L.append("")
        L.append(f"Stock context: stock reaches 9_ferry {sp.get('9_ferry_scene', {}).get('pos_avg')} "
                 f"and 7_small {sp.get('7_small_gull', {}).get('pos_avg')} with "
                 f"{by['stock']['cas'].get('head_to_eye')} head→eye locks, but pays "
                 f"{(by['stock'].get('cas') or {}).get('neg_fp_frames')}/105 cascade "
                 f"negFP. The S2b/R20 charter is the low-FP body, so the gate is "
                 f"relative to S2b; stock is not a drop-in replacement under that "
                 f"charter.")
    L.append("")
    L.append("Finalist bodies (all 1,543,726 B):")
    L.append("")
    L.append("| model | body path | SHA-256 |")
    L.append("|---|---|---|")
    for nm in order:
        r = by[nm]
        if nm in ("v2",):
            continue
        L.append(f"| `{nm}` | `{r.get('body')}` | `{r.get('sha') or (bench.get('models', {}).get(nm, {}) or {}).get('body_sha256')}` |")
    L.append("")
    if screen.get("models"):
        L.append("### 3b. Appendix — every screened candidate (5-env raw proxy)")
        L.append("")
        L.append("Screening uses the raw NPU rubric on the five decisive environments "
                 "(5/7/8/9/10) and is the pre-selection signal; the finalists above "
                 "were then run through the full deployed cascade. Deltas are raw "
                 "pos_avg vs S2b on the same five environments.")
        L.append("")
        L.append("| model | raw score | negFP | 5_branch Δ | 7_small Δ | 8_flying Δ | 9_ferry Δ |")
        L.append("|---|---|---|---|---|---|---|")
        senc = screen.get("envs") or ["5_branch_gull", "7_small_gull",
                                      "8_flying_eagle", "9_ferry_scene"]
        sb = (screen.get("models") or {}).get("s2b", {}).get("per_env", {})
        for nm, sc in sorted(screen["models"].items(),
                             key=lambda kv: -kv[1].get("score", 0)):
            pe = sc.get("per_env", {})
            L.append("| " + " | ".join([
                f"`{nm}`", fnum(sc.get("score")), str(sc.get("neg_fp_frames", "—")),
                fnum(pe.get("5_branch_gull", 0) - sb.get("5_branch_gull", 0)),
                fnum(pe.get("7_small_gull", 0) - sb.get("7_small_gull", 0)),
                fnum(pe.get("8_flying_eagle", 0) - sb.get("8_flying_eagle", 0)),
                fnum(pe.get("9_ferry_scene", 0) - sb.get("9_ferry_scene", 0)),
            ]) + " |")
        L.append("")
    L.append("## 4. Per-environment 645 (cascade pos_avg)")
    L.append("")
    envs = [e for e in C.ALL_ENVS if e != C.NEG_ENV]
    L.append("| env | s2b | " + " | ".join(f"`{nm}`" for nm in by if nm not in ("v2", "s2b")) + " |")
    L.append("|---" * (2 + len([1 for nm in by if nm not in ("v2", "s2b")])) + "|")
    for e in envs:
        cells = [fnum(S2B_PER_ENV_CAS.get(e))]
        for nm in by:
            if nm in ("v2", "s2b"):
                continue
            cells.append(fnum(env_pos(by[nm], e)))
        L.append(f"| {e} | " + " | ".join(cells) + " |")
    L.append("")
    L.append("Raw NPU per-environment deltas vs S2b (pos_avg):")
    L.append("")
    for nm in by:
        if nm in ("v2", "s2b") or not by[nm].get("raw"):
            continue
        pe = by[nm]["raw"].get("per_env", {})
        L.append(f"- `{nm}`: " + ", ".join(
            f"{e} {pe.get(e, {}).get('pos_avg', 0) - S2B_PER_ENV_RAW.get(e, 0):+.2f}"
            for e in TARGET_ENVS) + ".")
    L.append("")
    L.append("## 5. R20 high-resolution guarded evaluation (highres_body + highres_prev)")
    L.append("")
    L.append("This is the Stage-R18 `eval_table3.py` simulation run on this stage's "
             "own Stage-1 rows, i.e. the firmware path set: coarse body box → "
             "native 64×48 NanoBird crop (`highres_body`), plus the two-window "
             "temporal/centre search when the NPU drops every box "
             "(`highres_prev` / `highres_center`). Guarded requires geometric "
             "plausibility and p_bird ≥ 0.50 on the search path.")
    L.append("")
    L.append("`Δ guarded` is the highres gain over the same model's deployed "
             "cascade base (so 6.435 for S2b reproduces the published R18 Table 3).")
    L.append("")
    L.append("| model | base cas | +highres raw | +highres guarded | guarded eye% | guarded negFP | Δ guarded |")
    L.append("|---|---|---|---|---|---|---|")
    for nm in order:
        r = by[nm]
        hb, hg, hr = r.get("high_base") or {}, r.get("high") or {}, r.get("high_raw") or {}
        if not hg:
            continue
        L.append(f"| `{nm}` | {fnum(hb.get('score'))} | {fnum(hr.get('score'))} | "
                 f"{fnum(hg.get('score'))} | {pct(hg.get('eye_pct'))} | "
                 f"{hg.get('neg_fp')} | {fnum(hg.get('delta_score'), 3)} |")
    L.append("")
    L.append("Guarded per-environment deltas vs each model's own base:")
    L.append("")
    for nm in order:
        r = by[nm]
        if not r.get("high_deltas"):
            continue
        d = r["high_deltas"]
        L.append(f"- `{nm}`: " + ", ".join(
            f"{e} pos {d[e]['pos_avg']:+.2f} / eye {d[e]['eye_pct']:+.2f}"
            for e in TARGET_ENVS) + ".")
    L.append("")
    L.append("## 6. Held-out CUB-200 test (1,200 images)")
    L.append("")
    L.append("| model | body% | head% | eye presence% | eye≤12px% | eye≤24px% | median eye err px | cascade lock% | cascade eye≤12px% |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for nm in order:
        r = by[nm]
        c = r.get("cub")
        if not c:
            continue
        cc = r.get("cub_cas") or {}
        L.append(f"| `{nm}` | {pct(c.get('body_recall_pct'))} | {pct(c.get('head_recall_pct'))} | "
                 f"{pct(c.get('eye_presence_pct'))} | {pct(c.get('eye_hit12_pct'))} | "
                 f"{pct(c.get('eye_hit24_pct'))} | {fnum(c.get('eye_err_median_px'), 3)} | "
                 f"{pct(cc.get('eye_lock_pct'))} | {pct(cc.get('cascade_eye_hit12_pct'))} |")
    L.append("")
    L.append("Stock's CUB body recall is higher (98.08%) but its eye@12px is much "
             "lower (71.50%): the stock body localises bodies, the S2b/R20 lineage "
             "localises eyes. R20 keeps the S2b eye advantage (84.0–84.6%) within "
             "~1 pt.")
    L.append("")
    L.append("## 7. Backlit green parrot probe")
    L.append("")
    L.append("| model | canvas path | canvas eye err px | native path | native eye err px | best Slim err px |")
    L.append("|---|---|---|---|---|---|")
    for nm in order:
        r = by[nm]
        p = r.get("parrot")
        if not p:
            continue
        cv, nv = p.get("canvas", {}), p.get("native", {})
        L.append(f"| `{nm}` | {cv.get('final_path') or 'none'} | {fnum(cv.get('eye_err_px'), 3)} | "
                 f"{nv.get('final_path') or 'none'} | {fnum(nv.get('eye_err_px'), 3)} | "
                 f"{fnum(cv.get('best_path_eye_err_px'), 3)} |")
    L.append("")
    L.append("## 8. Leakage / isolation audit")
    L.append("")
    if iso:
        probe = iso.get("leakage_probe", {})
        L.append(f"- Exact 384×256 canvas overlap with the 645 benchmark frames: "
                 f"**{(probe.get('groups', {}).get('bench645', {}) or {}).get('exact_overlap', '—')}**.")
        L.append(f"- Exact canvas overlap with the parrot photo: "
                 f"**{(probe.get('groups', {}).get('parrot', {}) or {}).get('exact_overlap', '—')}**.")
        L.append(f"- Exact canvas overlap with CUB official test canvases: "
                 f"**{(probe.get('groups', {}).get('cub_test', {}) or {}).get('exact_overlap', '—')}**.")
        for g, v in (probe.get("groups") or {}).items():
            L.append(f"- {g}: min dHash64 distance {v.get('min_dhash64')} "
                     f"(0 = identical); n={v.get('n')}.")
        L.append(f"- CUB image-id overlap train∩test "
                 f"{iso.get('cub_split_ids', {}).get('train_test_overlap')}, val∩test "
                 f"{iso.get('cub_split_ids', {}).get('val_test_overlap')}.")
        L.append(f"- Protected trees modified after stage start and attributable "
                 f"to this stage: **{iso.get('n_hits_attributable')}** files.")
        L.append(f"- Parallel-dispatch activity (z8_probe firmware build + "
                 f"dist-release-0454 publish) observed in protected trees: "
                 f"{iso.get('n_hits_parallel_dispatch')} files; not attributable to "
                 f"this stage (zero project writes outside the stage in the guard log).")
        L.append(f"- Project writes outside the stage caught by the R20 write guard: "
                 f"**{(iso.get('write_guard') or {}).get('n_violations')}**.")

        L.append(f"- Immutable inputs match: **{iso.get('all_immutable_match')}** "
                 f"({', '.join(k for k, v in (iso.get('immutable_inputs') or {}).items() if v.get('match'))}).")
    L.append("")
    L.append("## 9. SHIP / HOLD gate")
    L.append("")
    L.append("| criterion | result |")
    L.append("|---|---|")
    for k, v in gate.items():
        tag = ("INFO-" if k.startswith("info_") else "") + ("PASS" if v else "FAIL")
        L.append(f"| {k} | {tag} |")
    L.append("")
    L.append("## 10. Root cause / limitations")
    L.append("")
    def _pe(nm, env, key="cascade"):
        return ((by.get(nm, {}).get(key) or {}).get("per_env") or {}).get(env) or {}
    if prim and by.get("s2b"):
        es0 = _pe("s2b", "8_flying_eagle")
        es1 = _pe(primary, "8_flying_eagle")
        er0 = _pe("s2b", "8_flying_eagle", "raw")
        er1 = _pe(primary, "8_flying_eagle", "raw")
        L.append(f"- **Root cause of the HOLD is 8_flying_eagle.** On `{primary}` the "
                 f"deployed cascade goes {es0.get('pos_avg')}→{es1.get('pos_avg')} "
                 f"(eye {es0.get('eye')}→{es1.get('eye')}, body {es0.get('body')}→"
                 f"{es1.get('body')}, miss {es0.get('miss')}→{es1.get('miss')}); the raw "
                 f"head goes {er0.get('pos_avg')}→{er1.get('pos_avg')} "
                 f"(head {er0.get('head')}→{er1.get('head')}, body {er0.get('body')}→"
                 f"{er1.get('body')}). Four eagle frames lose their last kept box.")
        s7 = _pe(primary, "7_small_gull"); f9 = _pe(primary, "9_ferry_scene")
        b5 = _pe(primary, "5_branch_gull")
        L.append(f"- The same direction reaches {s7.get('pos_avg')} on "
                 f"7_small_gull ({s7.get('eye')} eye / {s7.get('body')} body) and "
                 f"{f9.get('pos_avg')} on 9_ferry_scene. The three target scenes "
                 f"average "
                 f"{(s7.get('pos_avg', 0) + es1.get('pos_avg', 0) + f9.get('pos_avg', 0)) / 3:.2f} "
                 f"vs "
                 f"{(S2B_PER_ENV_CAS['7_small_gull'] + S2B_PER_ENV_CAS['8_flying_eagle'] + S2B_PER_ENV_CAS['9_ferry_scene']) / 3:.2f} "
                 f"for S2b, but the gate is per-scene and the eagle fails.")
        L.append(f"- 5_branch_gull (occluded) also regresses to {b5.get('pos_avg')} "
                 f"(body {b5.get('body')} kept, {b5.get('miss')} miss vs S2b's "
                 f"{_pe('s2b', '5_branch_gull').get('body')}/"
                 f"{_pe('s2b', '5_branch_gull').get('miss')}): the small-bird "
                 f"objectness shift costs 4 kept body boxes on this environment.")
    L.append("- **Why the large-flight fix did not work.** Run C added 1,000 large "
             "flying/perched CUB composites, but its own large-flight validation "
             "recall fell and so did clean CUB recall; the synthetic seabird "
             "silhouettes do not transfer to the real bald-eagle footage. The "
             "multi-direction and negative-C soups were screened precisely to test "
             "this; none produced an eagle delta >= 0 together with a 7_small gain.")
    L.append("- **The closest eagle-preserving point** is `W3_a0200_b0100` "
             "(eagle −0.50, ferry +3.67, 7_small −0.17, cascade 65.43): it still "
             "fails both the eagle and the overall-score criteria.")
    L.append("- CUB-200 test is preserved within ~0.5–1.0 pt (no collapse); the "
             "backlit parrot remains unsolved for every body (no final lock), "
             "exactly as documented for S2b. LowLight and Blur are within the "
             "−2 pt gate for the primary (LowLight +2.25, Blur +0.33).")
    L.append("- Candidate selection used the held-out 645/CUB suites, so the final "
             "deltas are selection-aware; every screened and finalist candidate is "
             "tabulated above and in `r20_npu_metrics.json`. No gate was loosened "
             "and no failing scene was dropped.")
    L.append("")
    L.append("## 11. Reproduce")
    L.append("")
    L.append("```powershell")
    L.append("# data + anchors + two QAT runs")
    L.append("python scripts/r20_data.py")
    L.append("python scripts/r20_anchor.py")
    L.append("python scripts/r20_data_large.py")
    L.append("python scripts/r20_anchor.py --splits large_train,large_val")
    L.append("python scripts/r20_combine.py")
    L.append("python scripts/r20_train.py --tag r20A --epochs 1 --batch 10 --lr 2.5e-5 --save-every 48")
    L.append("python scripts/r20_train.py --train-split trainC --val-split valC --tag r20C --epochs 1 --batch 10 --lr 2.2e-5 --save-every 60")
    L.append("# soups (all evaluated from the f16 bodies)")
    L.append("python scripts/r20_soup.py --mode 3way --r20 checkpoints/r20C_final.bin --coefs '0.20,0.20' --tag W3")
    L.append("python scripts/r20_soup.py --mode multi --left s2b --dir-a checkpoints/r20A_final.bin --dir-b checkpoints/r20C_final.bin --coefs '0.10,0.10' --tag M")
    L.append("# evaluation")
    L.append("python scripts/r20_eval_645.py --models v2,s2b --extra-body M_a0100_b0100=checkpoints/M_a0100_b0100.bin")
    L.append("python scripts/r20_highres.py --rows-json eval/r20_bench_645.json --models s2b,M_a0100_b0100")
    L.append("python scripts/r20_eval_cub.py --models s2b --extra-body M_a0100_b0100=checkpoints/M_a0100_b0100.bin")
    L.append("python scripts/r20_eval_parrot.py --models s2b --extra-body M_a0100_b0100=checkpoints/M_a0100_b0100.bin")
    L.append("python scripts/r20_verify.py --body s2b --body-path checkpoints/M_a0100_b0100.bin --out eval/r20_verify_r20.json")
    L.append("python scripts/r20_isolation_audit.py")
    L.append("python scripts/r20_report.py --candidates eval/r20_candidates.json --screen eval/r20_screen_merged.json")
    L.append("```")
    L.append("")
    (HERE / "r20_npu_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"[saved] {root}")
    print(f"[saved] {HERE / 'r20_npu_report.md'}")
    print(f"[verdict] {payload['verdict']}  gate={json.dumps(gate)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
