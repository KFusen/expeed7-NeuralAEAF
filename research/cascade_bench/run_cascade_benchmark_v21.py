#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Step 1C-v2.1: production-safe cascade re-benchmark.

Headline policy: Safe Refine + Head-to-Eye Recovery
  Rule 1: NEVER veto a PCNNP744 slot3>=801 eye.  Refine with BIRD_REFINE v2.1
          only when p_bird >= 0.35 AND the integer SimCC peak gate passes;
          otherwise retain the raw 744 eye center (0 recall regression).
  Rule 2: when no slot3>=801, recover from slot1>=800 / soft eye 100..800
          only when p_bird >= 0.65 AND the peak gate passes.

Secondary diagnostics:
  * refinement activation on Backlit/Blur (v2.1 vs v2.0)
  * legacy hard veto tau=0.35 (v2.1 vs v2.0)
  * confidence-gated marginal veto (801<=score<850, p_bird<0.15)

All outputs are confined to selftrain/cascade_bench/.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import logging
import math
import pathlib
import sys
import time
from collections import Counter, defaultdict

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

BASE_PATH = ROOT / "selftrain" / "cascade_bench" / "run_cascade_benchmark.py"
spec = importlib.util.spec_from_file_location("cascade_base", BASE_PATH)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)

B = base.B
CASCADE = base.CASCADE
BUILD = base.BUILD
ARTIFACTS = base.ARTIFACTS
BIRD_V21 = base.BIRD_MODEL
BIRD_V20 = ARTIFACTS / "bird_refine_headzoom_v2.0.z8ai"
OUT_JSON = CASCADE / "cascade_benchmark.json"
OUT_MD = CASCADE / "cascade_report.md"
OUT_CHART = CASCADE / "cascade_chart.png"
OUT_SAMPLES = CASCADE / "cascade_samples.png"
BASELINE_JSON = base.BASELINE_JSON

SHA_V21 = "db2a2024e26ee625bafa8df1fe633252b3c7a8fcbacf8e0ff7b7d00a183119c7"
SHA_V20 = "ccd58271322e275d4fa6306d0e0ab20029285355f0c01c7d612569830ec47b22"
TAU_REFINE = 0.35
TAU_RECOVER = 0.65
TAU_MARGINAL = 0.15
MARGINAL_SCORE_MAX = 850
MODES = ("isp_fullres", "ipu_384x256")
MODELS = ("v2", "v3")
TAG_V21 = "v21"
TAG_V20 = "v20"


def log(msg: str) -> None:
    print(f"[cascade-v21] {msg}", flush=True)


def sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _result(crop: dict, tag: str) -> dict:
    return crop[tag]


def _item_result(item: dict, tag: str) -> dict:
    return base.CROPS_CACHE[item["crop_id"]][tag]


def _project_item(item: dict, tag: str) -> tuple[float, float]:
    return tuple(_item_result(item, tag)["eye_384"])


def _raw_eye(state: dict):
    return state["raw_eye"]


# ---------------------------------------------------------------------------
# Decisions
# ---------------------------------------------------------------------------


def safe_frame(state: dict, tag: str) -> dict:
    """Rule 1 + Rule 2; never destroys a baseline eye lock."""
    eyes = state["eye_crops"]
    baseline = bool(eyes)
    raw = _raw_eye(state)
    refined = False
    refine_item = None
    p_refine = None
    gate_refine = None
    eye = raw
    if eyes:
        primary = eyes[0]  # sorted by 744 score
        result = _item_result(primary, tag)
        p_refine = float(result["p_bird"])
        gate_refine = bool(result["gate_ok"])
        if p_refine >= TAU_REFINE and gate_refine:
            refined = True
            refine_item = primary
            eye = result["eye_384"]
        else:
            eye = raw
    recovered = False
    recover_item = None
    p_recover = None
    if not baseline:
        best = None
        for item in state["recover_crops"]:
            result = _item_result(item, tag)
            if result["p_bird"] >= TAU_RECOVER and result["gate_ok"]:
                if best is None or result["p_bird"] > best[0]:
                    best = (float(result["p_bird"]), item, result)
        if best is not None:
            recovered = True
            recover_item = best[1]
            p_recover = best[0]
            eye = best[2]["eye_384"]
    lock = baseline or recovered
    return {
        "baseline": baseline,
        "lock": lock,
        "eye": eye,
        "raw_eye": raw,
        "refined": refined,
        "refine_item": refine_item,
        "p_refine": p_refine,
        "gate_refine": gate_refine,
        "recovered": recovered,
        "recover_item": recover_item,
        "p_recover": p_recover,
        "baseline_eye_fps": len(eyes),
    }


def legacy_frame(state: dict, tag: str, tau_veto: float = 0.35) -> dict:
    """Old hard-veto policy for v2.0 -> v2.1 closure diagnostics."""
    eyes = state["eye_crops"]
    baseline = bool(eyes)
    confirmed = []
    for item in eyes:
        result = _item_result(item, tag)
        if result["p_bird"] >= tau_veto:
            confirmed.append((float(result["p_bird"]), item, result))
    confirmed.sort(key=lambda x: -x[0])
    if confirmed:
        p, item, result = confirmed[0]
        return {
            "baseline": baseline,
            "lock": True,
            "eye": result["eye_384"],
            "refined": True,
            "recovered": False,
            "vetoed_tp": False,
            "p": p,
        }
    if baseline:
        return {
            "baseline": True,
            "lock": False,
            "eye": None,
            "refined": False,
            "recovered": False,
            "vetoed_tp": True,
            "p": _item_result(eyes[0], tag)["p_bird"],
        }
    best = None
    for item in state["recover_crops"]:
        result = _item_result(item, tag)
        if result["p_bird"] >= TAU_RECOVER and result["gate_ok"]:
            if best is None or result["p_bird"] > best[0]:
                best = (float(result["p_bird"]), item, result)
    if best is not None:
        return {
            "baseline": False,
            "lock": True,
            "eye": best[2]["eye_384"],
            "refined": True,
            "recovered": True,
            "vetoed_tp": False,
            "p": best[0],
        }
    return {
        "baseline": False,
        "lock": False,
        "eye": None,
        "refined": False,
        "recovered": False,
        "vetoed_tp": False,
        "p": None,
    }


def marginal_frame(state: dict, tag: str) -> dict:
    """Veto only marginal 801<=score<850 eyes with p_bird < 0.15."""
    eyes = state["eye_crops"]
    baseline = bool(eyes)
    kept = []
    pruned = []
    for item in eyes:
        result = _item_result(item, tag)
        score = int(item.get("score", 0))
        if 801 <= score < MARGINAL_SCORE_MAX and result["p_bird"] < TAU_MARGINAL:
            pruned.append(item)
        else:
            kept.append(item)
    if not kept:
        return {
            "baseline": baseline,
            "lock": False,
            "eye": None,
            "pruned": len(pruned),
            "kept": 0,
            "lost": baseline,
            "refined": False,
            "p": None,
        }
    # choose the highest-744-score retained eye
    kept.sort(key=lambda item: -int(item.get("score", 0)))
    primary = kept[0]
    result = _item_result(primary, tag)
    refined = bool(result["p_bird"] >= TAU_REFINE and result["gate_ok"])
    eye = result["eye_384"] if refined else tuple(primary["eye_box_384"][:2])
    return {
        "baseline": baseline,
        "lock": True,
        "eye": eye,
        "pruned": len(pruned),
        "kept": len(kept),
        "lost": False,
        "refined": refined,
        "p": float(result["p_bird"]),
    }


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


def aggregate_safe(states: dict, tag: str) -> dict:
    out = {model: {mode: {} for mode in MODES} for model in MODELS}
    for model in MODELS:
        for mode in MODES:
            positive = {}
            negative = {}
            decisions = {}
            for spec in B.ENV_SPECS:
                key = spec["key"]
                seq = []
                for global_index in sorted(states[model][mode]):
                    state = states[model][mode][global_index]
                    if state["env"] != key:
                        continue
                    seq.append((global_index, state, safe_frame(state, tag)))
                decisions[key] = seq
                if spec["kind"] == "positive":
                    baseline = sum(1 for _, _, d in seq if d["baseline"])
                    locks = sum(1 for _, _, d in seq if d["lock"])
                    refined = sum(1 for _, _, d in seq if d["refined"])
                    recovered = sum(1 for _, _, d in seq if d["recovered"])
                    positive[key] = {
                        "frames": len(seq),
                        "baseline_locks": baseline,
                        "baseline_eye_pct": base.pct(baseline, len(seq)),
                        "safe_locks": locks,
                        "safe_eye_pct": base.pct(locks, len(seq)),
                        "refined_active": refined,
                        "refined_active_pct": base.pct(refined, len(seq)),
                        "refine_rate_on_locked_pct": base.pct(refined, baseline),
                        "raw_kept": baseline - refined,
                        "recovered": recovered,
                        "recovered_pct": base.pct(recovered, len(seq)),
                        "recall_delta_pp": round(100.0 * (locks - baseline) / len(seq), 3),
                    }
                else:
                    baseline_eye_frames = 0
                    baseline_eye_boxes = 0
                    safe_eye_frames = 0
                    safe_eye_boxes = 0
                    recovered_fp = 0
                    recovered_list = []
                    baseline_list = []
                    camera_fp = 0
                    camera_list = []
                    clean_frames = 0
                    for global_index, state, d in seq:
                        cameras = state["camera_boxes"]
                        camera_fp += len(cameras)
                        for camera in cameras:
                            camera_list.append(
                                {
                                    "env": key,
                                    "frame": state["frame"],
                                    "model": model,
                                    "mode": mode,
                                    "slot": camera["slot"],
                                    "score": camera["score"],
                                    "box_384": camera["box"],
                                }
                            )
                        if d["baseline"]:
                            baseline_eye_frames += 1
                            baseline_eye_boxes += len(state["eye_crops"])
                            for item in state["eye_crops"]:
                                result = _item_result(item, tag)
                                baseline_list.append(
                                    {
                                        "env": key,
                                        "frame": state["frame"],
                                        "model": model,
                                        "mode": mode,
                                        "score": item.get("score", 0),
                                        "p_bird_v21": round(result["p_bird"], 6),
                                        "refined": bool(
                                            d["refined"] and item is d["refine_item"]
                                        ),
                                        "action": "retained_raw_or_refined",
                                        "eye_box_384": item["eye_box_384"],
                                    }
                                )
                        eye_boxes = len(state["eye_crops"])
                        if d["recovered"]:
                            recovered_fp += 1
                            item = d["recover_item"]
                            result = _item_result(item, tag)
                            recovered_list.append(
                                {
                                    "env": key,
                                    "frame": state["frame"],
                                    "model": model,
                                    "mode": mode,
                                    "score": item.get("score", 0),
                                    "p_bird": round(result["p_bird"], 6),
                                    "box_384": item["box_384"],
                                }
                            )
                            eye_boxes += 1
                        if eye_boxes > 0:
                            safe_eye_frames += 1
                            safe_eye_boxes += eye_boxes
                        else:
                            clean_frames += 1
                    negative[key] = {
                        "frames": len(seq),
                        "baseline_eye_fp_frames": baseline_eye_frames,
                        "baseline_eye_fp_boxes": baseline_eye_boxes,
                        "safe_eye_fp_frames": safe_eye_frames,
                        "safe_eye_fp_boxes": safe_eye_boxes,
                        "safe_eye_clean_frames": clean_frames,
                        "safe_eye_clean_pct": base.pct(clean_frames, len(seq)),
                        "recovered_new_fp": recovered_fp,
                        "baseline_eye_fp_list": baseline_list,
                        "recovered_new_fp_list": recovered_list,
                        "camera_fp_boxes": camera_fp,
                        "camera_fp_list": camera_list,
                    }
            pos_frames = sum(item["frames"] for item in positive.values())
            neg_frames = sum(item["frames"] for item in negative.values())
            pos_baseline = sum(item["baseline_locks"] for item in positive.values())
            pos_safe = sum(item["safe_locks"] for item in positive.values())
            pos_refined = sum(item["refined_active"] for item in positive.values())
            pos_recovered = sum(item["recovered"] for item in positive.values())
            neg_baseline_eye = sum(item["baseline_eye_fp_frames"] for item in negative.values())
            neg_safe_eye = sum(item["safe_eye_fp_frames"] for item in negative.values())
            neg_recovered = sum(item["recovered_new_fp"] for item in negative.values())
            neg_clean = sum(item["safe_eye_clean_frames"] for item in negative.values())
            out[model][mode] = {
                "positive_per_env": positive,
                "positive_pooled": {
                    "frames": pos_frames,
                    "baseline_locks": pos_baseline,
                    "baseline_eye_pct": base.pct(pos_baseline, pos_frames),
                    "safe_locks": pos_safe,
                    "safe_eye_pct": base.pct(pos_safe, pos_frames),
                    "refined_active": pos_refined,
                    "refine_rate_on_locked_pct": base.pct(pos_refined, pos_baseline),
                    "raw_kept": pos_baseline - pos_refined,
                    "recovered": pos_recovered,
                    "recall_delta_pp": round(100.0 * (pos_safe - pos_baseline) / pos_frames, 3),
                },
                "negative_per_env": negative,
                "negative_pooled": {
                    "frames": neg_frames,
                    "baseline_eye_fp_frames": neg_baseline_eye,
                    "baseline_eye_clean_pct": base.pct(neg_frames - neg_baseline_eye, neg_frames),
                    "safe_eye_fp_frames": neg_safe_eye,
                    "safe_eye_fp_boxes": sum(item["safe_eye_fp_boxes"] for item in negative.values()),
                    "safe_eye_clean_frames": neg_clean,
                    "safe_eye_clean_pct": base.pct(neg_clean, neg_frames),
                    "recovered_new_fp": neg_recovered,
                },
                "decisions": decisions,
            }
    return out


def aggregate_legacy(states: dict, tag: str, tau: float = 0.35) -> dict:
    out = {}
    for model in MODELS:
        out[model] = {}
        for mode in MODES:
            positive = {}
            negative = {}
            for spec in B.ENV_SPECS:
                key = spec["key"]
                seq = []
                for global_index in sorted(states[model][mode]):
                    state = states[model][mode][global_index]
                    if state["env"] == key:
                        seq.append((state, legacy_frame(state, tag, tau_veto=tau)))
                if spec["kind"] == "positive":
                    baseline = sum(1 for _, d in seq if d["baseline"])
                    locks = sum(1 for _, d in seq if d["lock"])
                    vetoed = sum(1 for _, d in seq if d["vetoed_tp"])
                    recovered = sum(1 for _, d in seq if d["recovered"])
                    positive[key] = {
                        "frames": len(seq),
                        "baseline_locks": baseline,
                        "legacy_locks": locks,
                        "legacy_eye_pct": base.pct(locks, len(seq)),
                        "vetoed_true_positives": vetoed,
                        "recovered": recovered,
                    }
                else:
                    vetoed_eye = 0
                    survived_eye = 0
                    recovered_fp = 0
                    baseline_eye = 0
                    for state, d in seq:
                        baseline_eye += len(state["eye_crops"])
                        for item in state["eye_crops"]:
                            p = _item_result(item, tag)["p_bird"]
                            if p >= tau:
                                survived_eye += 1
                            else:
                                vetoed_eye += 1
                        if d["recovered"]:
                            recovered_fp += 1
                    negative[key] = {
                        "frames": len(seq),
                        "baseline_slot3_fp_boxes": baseline_eye,
                        "slot3_vetoed": vetoed_eye,
                        "slot3_survived": survived_eye,
                        "recovered_new_fp": recovered_fp,
                        "eye_fp_boxes": survived_eye + recovered_fp,
                    }
            out[model][mode] = {"positive_per_env": positive, "negative_per_env": negative}
    return out


def aggregate_marginal(states: dict, tag: str) -> dict:
    out = {}
    for model in MODELS:
        out[model] = {}
        for mode in MODES:
            positive = {}
            negative = {}
            for spec in B.ENV_SPECS:
                key = spec["key"]
                seq = []
                for global_index in sorted(states[model][mode]):
                    state = states[model][mode][global_index]
                    if state["env"] == key:
                        seq.append((state, marginal_frame(state, tag)))
                if spec["kind"] == "positive":
                    baseline = sum(1 for _, d in seq if d["baseline"])
                    locks = sum(1 for _, d in seq if d["lock"])
                    lost = sum(1 for _, d in seq if d["lost"])
                    positive[key] = {
                        "frames": len(seq),
                        "baseline_locks": baseline,
                        "locks": locks,
                        "lost_true_positives": lost,
                    }
                else:
                    baseline_eye = 0
                    kept = 0
                    pruned = 0
                    for state, d in seq:
                        baseline_eye += len(state["eye_crops"])
                        kept += d["kept"]
                        pruned += d["pruned"]
                    negative[key] = {
                        "frames": len(seq),
                        "baseline_slot3_fp_boxes": baseline_eye,
                        "kept_slot3_fp_boxes": kept,
                        "pruned_slot3_fp_boxes": pruned,
                        "eye_fp_frames": sum(1 for _, d in seq if d["lock"]),
                    }
            out[model][mode] = {"positive_per_env": positive, "negative_per_env": negative}
    return out


# ---------------------------------------------------------------------------
# Temporal jitter
# ---------------------------------------------------------------------------


def temporal(states: dict, tag: str) -> dict:
    env_keys = ("1_clean_gull", "2_lowlight_gull", "8_flying_eagle", "9_ferry_scene")
    out = {}
    for model in MODELS:
        out[model] = {}
        for mode in MODES:
            per_env = {}
            for key in env_keys:
                seq = []
                for global_index in sorted(states[model][mode]):
                    state = states[model][mode][global_index]
                    if state["env"] == key:
                        seq.append((state["frame"], safe_frame(state, tag)))
                refined_centers = {
                    frame: tuple(d["eye"])
                    for frame, d in seq
                    if d["refined"] and d["eye"] is not None
                }
                raw_centers = {
                    frame: tuple(d["raw_eye"])
                    for frame, d in seq
                    if d["baseline"] and d["raw_eye"] is not None
                }
                pairs = [
                    (frame, frame + 1)
                    for frame in sorted(refined_centers)
                    if frame + 1 in refined_centers
                ]
                raw = [
                    math.hypot(
                        raw_centers[a][0] - raw_centers[b][0],
                        raw_centers[a][1] - raw_centers[b][1],
                    )
                    for a, b in pairs
                    if a in raw_centers and b in raw_centers
                ]
                refined = [
                    math.hypot(
                        refined_centers[a][0] - refined_centers[b][0],
                        refined_centers[a][1] - refined_centers[b][1],
                    )
                    for a, b in pairs
                ]
                all_safe = {
                    frame: tuple(d["eye"])
                    for frame, d in seq
                    if d["lock"] and d["eye"] is not None
                }
                all_pairs = [
                    (frame, frame + 1)
                    for frame in sorted(all_safe)
                    if frame + 1 in all_safe
                ]
                all_jump = [
                    math.hypot(
                        all_safe[a][0] - all_safe[b][0],
                        all_safe[a][1] - all_safe[b][1],
                    )
                    for a, b in all_pairs
                ]
                per_env[key] = {
                    "refined_pairs": len(pairs),
                    "raw_refined_median_px": base.median(raw) if raw else None,
                    "refined_median_px": base.median(refined) if refined else None,
                    "raw_refined_p90_px": base.p90(raw) if raw else None,
                    "refined_p90_px": base.p90(refined) if refined else None,
                    "all_locked_pairs": len(all_pairs),
                    "all_locked_median_px": base.median(all_jump) if all_jump else None,
                    "all_locked_p90_px": base.p90(all_jump) if all_jump else None,
                }
            out[model][mode] = per_env
    return out


# ---------------------------------------------------------------------------
# Chart / samples
# ---------------------------------------------------------------------------


def make_chart(baseline_obs: dict, safe: dict, path: pathlib.Path) -> None:
    envs = B.POSITIVE_ENVS
    labels = [spec["short"] for spec in envs] + ["HardNeg\n(eye-clean)"]
    labels = [
        {"Clean": "Clean", "Low light": "Low", "Extreme": "Dark", "Blur": "Blur",
         "Branch": "Branch", "Backlit": "Backlit", "Small": "Small", "Eagle": "Eagle",
         "Ferry": "Ferry"}.get(label, label)
        for label in labels
    ]
    series = ("v2", "v2_safe", "v3", "v3_safe")
    colors = {
        "v2": (107, 114, 128),
        "v2_safe": (245, 158, 11),
        "v3": (59, 130, 246),
        "v3_safe": (6, 182, 212),
    }
    values = {key: [0.0] * len(labels) for key in series}
    for i, spec in enumerate(envs):
        key = spec["key"]
        for model in MODELS:
            values[model][i] = baseline_obs[model]["positive_per_env"][key]["baseline_eye_pct"]
            values[f"{model}_safe"][i] = safe[model]["isp_fullres"]["positive_per_env"][key]["safe_eye_pct"]
    for model in MODELS:
        values[model][-1] = baseline_obs[model]["negative"]["eye_clean_pct"]
        values[f"{model}_safe"][-1] = safe[model]["isp_fullres"]["negative_pooled"]["safe_eye_clean_pct"]

    width, height = 1800, 1000
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    title_font = base._font(24)
    label_font = base._font(13)
    small = base._font(11)
    draw.text((40, 22), "PCNNP744 + BIRD_REFINE v2.1 — production-safe cascade (Step 1C-v2.1)",
              fill=(20, 20, 20), font=title_font)
    draw.text((40, 58), "Positive bars: eye-lock % (isp_fullres, Safe Refine+Recover). "
                        "HardNeg: eye-lock clean % (no baseline or recovered eye).",
              fill=(80, 80, 80), font=small)
    left, top, right, bottom = 90, 120, 1740, 830
    draw.line([left, top, left, bottom], fill=(40, 40, 40), width=2)
    draw.line([left, bottom, right, bottom], fill=(40, 40, 40), width=2)
    for y in range(0, 101, 10):
        yy = bottom - (bottom - top) * y / 100.0
        draw.line([left, yy, right, yy], fill=(225, 225, 225), width=1)
        draw.text((left - 40, yy - 7), str(y), fill=(60, 60, 60), font=small)
    group_w = (right - left) / len(labels)
    bar_w = group_w * 0.17
    for g, label in enumerate(labels):
        gx = left + group_w * g + group_w * 0.12
        for si, key in enumerate(series):
            value = max(0.0, min(100.0, float(values[key][g])))
            x = gx + si * bar_w * 1.08
            y0 = bottom - (bottom - top) * value / 100.0
            draw.rectangle([x, y0, x + bar_w, bottom], fill=colors[key])
            draw.text((x - 2, y0 - 16), f"{value:.0f}", fill=(40, 40, 40), font=small)
        draw.multiline_text((gx - 4, bottom + 10), label, fill=(40, 40, 40), font=label_font, spacing=2)
    legend = (("V2 alone", "v2"), ("V2 Safe", "v2_safe"), ("V3 alone", "v3"), ("V3 Safe", "v3_safe"))
    for i, (text, key) in enumerate(legend):
        x = 900 + i * 190
        draw.rectangle([x, 84, x + 18, 100], fill=colors[key])
        draw.text((x + 24, 84), text, fill=(40, 40, 40), font=small)
    draw.text((20, top - 30), "%", fill=(40, 40, 40), font=label_font)
    draw.text((40, height - 45), "No hard veto: raw 744 eye is retained whenever BIRD_REFINE v2.1 does not confirm "
                                 "with p_bird>=0.35 + integer peak gate. Recovery only when no slot3>=801.",
              fill=(90, 90, 90), font=small)
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path, format="PNG", optimize=True)


def _center_to_xyxy(box):
    cx, cy, w, h = (float(v) for v in box)
    return cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2


def draw_cross(draw, x, y, color, radius=8, width=3):
    draw.line((x - radius, y, x + radius, y), fill="white", width=width + 3)
    draw.line((x, y - radius, x, y + radius), fill="white", width=width + 3)
    draw.line((x - radius, y, x + radius, y), fill=color, width=width)
    draw.line((x, y - radius, x, y + radius), fill=color, width=width)


def draw_box(draw, box, color, width=3):
    draw.rectangle([box[0], box[1], box[2], box[3]], outline=color, width=width)


def make_samples(states: dict, safe: dict, crops: list[dict], env_images: dict, path: pathlib.Path) -> dict:
    pools = {"active": [], "refined": [], "recovered": [], "audit": []}
    for model in MODELS:
        for mode in MODES:
            for env_key, seq in safe[model][mode]["decisions"].items():
                spec = B.ENV_BY_KEY[env_key]
                for global_index, state, decision in seq:
                    entry = (state, decision, model, mode)
                    if spec["kind"] == "positive":
                        if decision["refined"] and decision["baseline"]:
                            if env_key in ("6_backlit_gull", "4_blur_gull"):
                                pools["active"].append(entry)
                            elif env_key in ("1_clean_gull", "2_lowlight_gull", "5_branch_gull"):
                                pools["refined"].append(entry)
                        if decision["recovered"]:
                            pools["recovered"].append(entry)
                    else:
                        if decision["baseline"] or decision["recovered"]:
                            pools["audit"].append(entry)

    def dedupe(entries):
        seen = set()
        out = []
        for entry in entries:
            key = (entry[0]["env"], entry[0]["frame"])
            if key in seen:
                continue
            seen.add(key)
            out.append(entry)
        return out

    def pick_balanced(entries, wanted, per_env):
        entries = dedupe(entries)
        out = []
        for env in wanted:
            matched = [entry for entry in entries if entry[0]["env"] == env]
            out.extend(matched[:per_env])
        if len(out) < 4:
            for entry in entries:
                if entry not in out:
                    out.append(entry)
                if len(out) >= 4:
                    break
        return out[:4]

    selected = {
        "active": pick_balanced(
            pools["active"], ("6_backlit_gull", "4_blur_gull"), 2
        ),
        "refined": pick_balanced(
            pools["refined"], ("1_clean_gull", "2_lowlight_gull", "5_branch_gull"), 1
        ),
        "recovered": pick_balanced(
            pools["recovered"], ("2_lowlight_gull", "7_small_gull", "8_flying_eagle"), 1
        ),
        "audit": dedupe(pools["audit"])[:4],
    }

    width, height = 1720, 1560
    canvas = Image.new("RGB", (width, height), (248, 249, 251))
    draw = ImageDraw.Draw(canvas)
    title = base._font(24)
    body = base._font(12)
    small = base._font(11)
    row_font = base._font(15)
    draw.text((24, 28), "Step 1C-v2.1 — BIRD_REFINE v2.1 Safe Refine + Head-to-Eye Recovery", fill=(20, 20, 20), font=title)
    draw.text((24, 68), "Real Host C INT8; pure-integer parabolic SimCC. Row 1 active Backlit/Blur refine; "
                        "Row 2 Clean/Low/Branch refine; Row 3 recovery; Row 4 hard-negative audit.",
              fill=(80, 80, 80), font=small)
    rows = [
        ("ACTIVE REFINE — Backlit & Blur (p_bird>=0.35 + integer peak gate)", (14, 116, 144)),
        ("SUB-PIXEL REFINE — Clean / Lowlight / Branch (744 orange center -> cyan SimCC)", (22, 163, 74)),
        ("HEAD-TO-EYE RECOVERY — Lowlight / Small / Eagle", (202, 138, 4)),
        ("HARD-NEGATIVE AUDIT — retained baseline FP / recovered FP / edge", (239, 68, 68)),
    ]
    keys = ("active", "refined", "recovered", "audit")
    col_w, row_h, img_w, img_h = 420, 345, 384, 256
    for r, (row_title, color) in enumerate(rows):
        y = 116 + r * row_h
        draw.rectangle([16, y, width - 16, y + 24], fill=color)
        draw.text((24, y + 4), row_title, fill="white", font=row_font)
        entries = selected[keys[r]]
        for c in range(4):
            x = 18 + c * col_w
            py = y + 34
            canvas.paste(Image.new("RGB", (img_w, img_h), (235, 235, 235)), (x, py))
            if c >= len(entries):
                draw.text((x + 14, py + 14), "— no case —", fill=(120, 120, 120), font=body)
                continue
            state, decision, model, mode = entries[c]
            frame = Image.fromarray(env_images[state["env"]][state["frame"]], "RGB").copy()
            fd = ImageDraw.Draw(frame)
            item = decision["refine_item"] if r < 2 else decision["recover_item"]
            if r in (0, 1):
                if item is not None:
                    res = _item_result(item, TAG_V21)
                    draw_box(fd, _center_to_xyxy(item["eye_box_384"]), (245, 158, 11), 2)
                    ex, ey = res["eye_384"]
                    draw_cross(fd, ex, ey, (6, 182, 212), radius=8, width=3)
                    crop = crops[item["crop_id"]]
                    inset = Image.fromarray(crop["image"], "RGB").resize((176, 117), Image.Resampling.LANCZOS)
                    ix, iy = img_w - 180, img_h - 121
                    frame.paste(inset, (ix, iy))
                    fd.rectangle([ix - 1, iy - 1, ix + 176, iy + 117], outline=(6, 182, 212), width=2)
                    fd.rectangle([0, 0, img_w, 50], fill=(0, 0, 0))
                    fd.text((8, 6), f"REFINE p={res['p_bird']:.3f}", fill="white", font=small)
                    fd.text((8, 26), f"{state['env']} #{state['frame']} {model.upper()} {mode}", fill="white", font=small)
                else:
                    fd.rectangle([0, 0, img_w, 50], fill=(0, 0, 0))
                    fd.text((8, 26), f"{state['env']} #{state['frame']} {model.upper()} {mode}", fill="white", font=small)
            elif r == 2:
                if item is not None:
                    res = _item_result(item, TAG_V21)
                    draw_box(fd, _center_to_xyxy(item["box_384"]), (22, 163, 74), 3)
                    ex, ey = res["eye_384"]
                    draw_cross(fd, ex, ey, (6, 182, 212), radius=8, width=3)
                    crop = crops[item["crop_id"]]
                    inset = Image.fromarray(crop["image"], "RGB").resize((176, 117), Image.Resampling.LANCZOS)
                    ix, iy = img_w - 180, img_h - 121
                    frame.paste(inset, (ix, iy))
                    fd.rectangle([ix - 1, iy - 1, ix + 176, iy + 117], outline=(22, 163, 74), width=2)
                    fd.rectangle([0, 0, img_w, 50], fill=(0, 0, 0))
                    fd.text((8, 6), f"RECOVER p={res['p_bird']:.3f}", fill="white", font=small)
                    fd.text((8, 26), f"{state['env']} #{state['frame']} {model.upper()} {mode}", fill="white", font=small)
                else:
                    fd.rectangle([0, 0, img_w, 50], fill=(0, 0, 0))
                    fd.text((8, 26), f"{state['env']} #{state['frame']} {model.upper()} {mode}", fill="white", font=small)
            else:
                # audit: baseline slot3 FPs are retained; recovered FPs are new
                action = "FP RETAINED"
                box = None
                p = None
                item0 = None
                if decision["baseline"] and decision["baseline_eye_fps"]:
                    item0 = state["eye_crops"][0]
                    box = _center_to_xyxy(item0["eye_box_384"])
                    p = _item_result(item0, TAG_V21)["p_bird"]
                    action = "FP RETAINED"
                elif decision["recovered"]:
                    item0 = decision["recover_item"]
                    box = _center_to_xyxy(item0["box_384"])
                    p = _item_result(item0, TAG_V21)["p_bird"]
                    action = "FP RECOVERED"
                if box is not None:
                    draw_box(fd, box, "white", 6)
                    draw_box(fd, box, (239, 68, 68), 4)
                fd.rectangle([0, 0, img_w, 50], fill=(0, 0, 0))
                fd.text((8, 6), f"{action} p={p:.3f}" if p is not None else action,
                        fill=(255, 220, 220), font=small)
                fd.text((8, 26), f"{state['env']} #{state['frame']} {model.upper()} {mode}",
                        fill="white", font=small)
                if item0 is not None:
                    crop = crops[item0["crop_id"]]
                    inset = Image.fromarray(crop["image"], "RGB").resize((160, 107), Image.Resampling.LANCZOS)
                    ix, iy = img_w - 164, img_h - 111
                    frame.paste(inset, (ix, iy))
                    fd.rectangle([ix - 1, iy - 1, ix + 160, iy + 107], outline=(239, 68, 68), width=2)
            canvas.paste(frame, (x, py))
            draw.rectangle([x, py, x + img_w, py + img_h], outline=(180, 180, 180), width=1)
            draw.text((x, py + img_h + 5), f"{model.upper()} · {state['env']} · frame #{state['frame']}",
                      fill=(35, 35, 35), font=body)
    draw.text((20, height - 24), "Safe policy never vetoes a slot3>=801 lock; recovery only when no lock. "
                                 "No per-environment tuning.", fill=(100, 100, 100), font=small)
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path, format="PNG", optimize=True)
    return {
        "path": str(path),
        "counts": {key: len(value) for key, value in selected.items()},
        "active_envs": [entry[0]["env"] for entry in selected["active"]],
        "refined_envs": [entry[0]["env"] for entry in selected["refined"]],
        "recovered_envs": [entry[0]["env"] for entry in selected["recovered"]],
        "audit_envs": [entry[0]["env"] for entry in selected["audit"]],
    }


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def write_report(payload: dict, path: pathlib.Path) -> None:
    def f3(v):
        return "n/a" if v is None else f"{float(v):.3f}"

    lines = []
    add = lines.append
    add("# Step 1C-v2.1 — Production-Safe Cascade Re-Benchmark")
    add("")
    add("Headline: **Safe Refine + Head-to-Eye Recovery** with `bird_refine_headzoom.z8ai` v2.1 "
        f"(`{SHA_V21[:12]}…`, 84,472 B). No hard veto of a 744 `slot3>=801` lock.")
    add("")
    add("## Baseline parity")
    add("")
    add("| model | eye_cam | hard-neg clean | FP |")
    add("|---|---:|---:|---:|")
    for model in MODELS:
        pos = payload["baseline_verification"]["observed"][model]["positive"]
        neg = payload["baseline_verification"]["observed"][model]["negative"]
        add(f"| {model.upper()} | {pos['eye_cam_pct']}% | {neg['clean_frame_pct']}% | {neg['fp_total_boxes']} |")
    add("")
    add("## Headline safe policy — positive eye lock (isp_fullres)")
    add("")
    add("| model | baseline | Safe lock | Refined active | Recovered | Raw retained | recall delta |")
    add("|---|---:|---:|---:|---:|---:|---:|")
    for model in MODELS:
        p = payload["safe"][model]["isp_fullres"]["positive_pooled"]
        add(f"| {model.upper()} | {p['baseline_eye_pct']}% | {p['safe_eye_pct']}% | "
            f"{p['refined_active']} | {p['recovered']} | {p['raw_kept']} | +{p['recall_delta_pp']} pp |")
    add("")
    add("## Hard-negative audit (105 frames, isp_fullres)")
    add("")
    add("| model | baseline eye FP frames | safe eye FP frames | safe eye-clean | recovered new FP |")
    add("|---|---:|---:|---:|---:|")
    for model in MODELS:
        n = payload["safe"][model]["isp_fullres"]["negative_pooled"]
        add(f"| {model.upper()} | {n['baseline_eye_fp_frames']} | {n['safe_eye_fp_frames']} | "
            f"{n['safe_eye_clean_pct']}% | {n['recovered_new_fp']} |")
    add("")
    add("## Per-environment eye lock — isp_fullres and ipu_384x256")
    add("")
    for mode in MODES:
        add(f"### {mode}")
        add("")
        add("| env | V2 alone | V2 Safe | V3 alone | V3 Safe |")
        add("|---|---:|---:|---:|---:|")
        for spec in B.POSITIVE_ENVS:
            key = spec["key"]
            cells = []
            for model in MODELS:
                p = payload["safe"][model][mode]["positive_per_env"][key]
                cells.extend([f"{p['baseline_eye_pct']}%", f"{p['safe_eye_pct']}%"])
            add(f"| {spec['short']} | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} |")
        cells = []
        for model in MODELS:
            n = payload["safe"][model][mode]["negative_per_env"]["10_nonbird_neg"]
            baseline_clean = 100.0 * (n["frames"] - n["baseline_eye_fp_frames"]) / n["frames"]
            cells.extend([f"{baseline_clean:.3f}%", f"{n['safe_eye_clean_pct']}%"])
        add(f"| 10_nonbird_neg (eye-clean) | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} |")
        add("")
    add("## Exact hard-negative eye FP inventory (isp_fullres)")
    add("")
    for model in MODELS:
        n = payload["safe"][model]["isp_fullres"]["negative_per_env"]["10_nonbird_neg"]
        add(f"### {model.upper()}")
        add("")
        add(f"- baseline slot3 FP boxes: {n['baseline_eye_fp_boxes']} in {n['baseline_eye_fp_frames']} frames")
        if n["baseline_eye_fp_list"]:
            add("- baseline FPs: " + "; ".join(
                f"frame {x['frame']} score={x['score']} p21={x['p_bird_v21']:.3f} "
                f"({'refined' if x['refined'] else 'raw_retained'})"
                for x in n["baseline_eye_fp_list"]
            ))
        else:
            add("- baseline FPs: none")
        if n["recovered_new_fp_list"]:
            add("- recovery NEW FPs: " + "; ".join(
                f"frame {x['frame']} score={x['score']} p21={x['p_bird']:.3f}"
                for x in n["recovered_new_fp_list"]
            ))
        else:
            add("- recovery NEW FPs: none")
        add("")
    add("## Refinement activation on Backlit / Blur")
    add("")
    add("| model | env | baseline locks | v2.0 active | v2.0 rate | v2.1 active | v2.1 rate |")
    add("|---|---|---:|---:|---:|---:|---:|")
    for model in MODELS:
        for env_key in ("6_backlit_gull", "4_blur_gull"):
            v20 = payload["refinement_activation"][model][env_key]["v2.0"]
            v21 = payload["refinement_activation"][model][env_key]["v2.1"]
            add(f"| {model.upper()} | {env_key} | {v20['baseline_locks']} | "
                f"{v20['active']} | {v20['rate_pct']}% | {v21['active']} | {v21['rate_pct']}% |")
    add("")
    add("## Legacy hard veto tau=0.35 — v2.0 vs v2.1 (diagnostic)")
    add("")
    add("| model | env | v2.0 locks | v2.0 vetoed TP | v2.1 locks | v2.1 vetoed TP |")
    add("|---|---|---:|---:|---:|---:|")
    for model in MODELS:
        for env_key in ("6_backlit_gull", "4_blur_gull"):
            a = payload["legacy_hard_veto"][model]["isp_fullres"]["v2.0"]["positive_per_env"][env_key]
            b = payload["legacy_hard_veto"][model]["isp_fullres"]["v2.1"]["positive_per_env"][env_key]
            add(f"| {model.upper()} | {env_key} | {a['legacy_eye_pct']}% | {a['vetoed_true_positives']} | "
                f"{b['legacy_eye_pct']}% | {b['vetoed_true_positives']} |")
    add("")
    add("| model | hard-neg v2.0 slot3 vetoed / survived | v2.1 slot3 vetoed / survived | v2.0 eye FP | v2.1 eye FP |")
    add("|---|---:|---:|---:|---:|")
    for model in MODELS:
        a = payload["legacy_hard_veto"][model]["isp_fullres"]["v2.0"]["negative_per_env"]["10_nonbird_neg"]
        b = payload["legacy_hard_veto"][model]["isp_fullres"]["v2.1"]["negative_per_env"]["10_nonbird_neg"]
        add(f"| {model.upper()} | {a['slot3_vetoed']} / {a['slot3_survived']} | "
            f"{b['slot3_vetoed']} / {b['slot3_survived']} | {a['eye_fp_boxes']} | {b['eye_fp_boxes']} |")
    add("")
    add("## Confidence-gated marginal veto (v2.1)")
    add("")
    add("Only `801 <= slot3 < 850` with `p_bird < 0.15` may be vetoed; all other locks are retained.")
    add("")
    add("| model | mode | positive baseline | after marginal veto | lost TP | hard-neg baseline slot3 FP | kept | pruned |")
    add("|---|---|---:|---:|---:|---:|---:|---:|")
    for model in MODELS:
        for mode in MODES:
            pos = payload["marginal_veto"][model][mode]["positive_per_env"]
            neg = payload["marginal_veto"][model][mode]["negative_per_env"]["10_nonbird_neg"]
            base = sum(v["baseline_locks"] for v in pos.values())
            after = sum(v["locks"] for v in pos.values())
            lost = sum(v["lost_true_positives"] for v in pos.values())
            add(f"| {model.upper()} | {mode} | {base} | {after} | {lost} | "
                f"{neg['baseline_slot3_fp_boxes']} | {neg['kept_slot3_fp_boxes']} | {neg['pruned_slot3_fp_boxes']} |")
    add("")
    add("## Temporal jitter (384x256 px, consecutive active-refine pairs)")
    add("")
    add("| model | mode | env | pairs | raw median | refined median | raw p90 | refined p90 |")
    add("|---|---|---|---:|---:|---:|---:|---:|")
    for model in MODELS:
        for mode in MODES:
            for env_key, item in payload["temporal_jitter"][model][mode].items():
                add(f"| {model.upper()} | {mode} | {env_key} | {item['refined_pairs']} | "
                    f"{f3(item['raw_refined_median_px'])} | {f3(item['refined_median_px'])} | "
                    f"{f3(item['raw_refined_p90_px'])} | {f3(item['refined_p90_px'])} |")
    add("")
    add("## Runtime")
    add("")
    add("| item | value |")
    add("|---|---:|")
    add(f"| Host C v2.1 ms/crop | {payload['runtime']['host_c_v21']['bench_ms_per_frame']:.4f} |")
    add(f"| Host C v2.0 ms/crop | {payload['runtime']['host_c_v20']['bench_ms_per_frame']:.4f} |")
    for model in MODELS:
        for mode in MODES:
            r = payload["runtime"]["models"][model][mode]
            add(f"| {model.upper()} {mode} crops/frame mean / p95 | {r['crops_per_frame_mean']:.3f} / {r['crops_per_frame_p95']:.3f} |")
            add(f"| {model.upper()} {mode} added Host C v2.1 ms/frame | {r['added_ms_per_frame']:.4f} |")
    add("")
    add("## Integrity")
    add("")
    add(f"- v2.1 SHA256: `{payload['models']['v2.1']['sha256']}`")
    add(f"- v2.0 SHA256: `{payload['models']['v2.0']['sha256']}`")
    add(f"- 645 frames = 540 positive + 105 hard-negative; baseline parity checks all `{payload['baseline_verification']['passed']}`.")
    add("- Real Host C INT8, pure-integer 3-tap parabolic SimCC decoding; no FP32 substitution.")
    add("")
    add("## Caveats")
    add("")
    add("- Camera frames have no ground-truth eye coordinate; eye-lock rate and temporal jitter are the established proxies.")
    add("- Safe refine cannot reduce recall; it can retain a raw eye when BIRD_REFINE is uncertain. Recovery may add new hard-negative FPs; they are enumerated.")
    add("- `isp_fullres` motion-blur full-res frames use the native-size upscale of the exact 384x256 9 px-blurred frame; other environments are rebuilt at native resolution (backlit uses a resolution-scaled bench formula).")
    add("- Marginal veto is a diagnostic, not the headline; it only acts on score 801..849 and p_bird<0.15.")
    add("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    CASCADE.mkdir(parents=True, exist_ok=True)
    BUILD.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="[bench] %(message)s")
    logger = logging.getLogger("cascade-v21")
    start = time.perf_counter()

    for path, expected in ((BIRD_V21, SHA_V21), (BIRD_V20, SHA_V20)):
        if not path.is_file() or path.stat().st_size != 84472:
            raise RuntimeError(f"bad model {path}")
        actual = sha256(path)
        if actual != expected:
            raise RuntimeError(f"model SHA mismatch {path}: {actual} != {expected}")
    log("v2.1 / v2.0 model SHAs verified")

    baseline = json.loads(BASELINE_JSON.read_text(encoding="utf-8"))
    models, consumer, body_shas = base.load_detection_models(logger)
    source_info = B.inspect_source_directory(logger)
    negative_data = B.build_negative_dataset(logger)
    overlay = B.make_branch_overlay()
    env_cache = {}
    for spec in B.ENV_SPECS:
        env_cache[spec["key"]] = B.build_environment_images(spec, negative_data, overlay, logger)
    for spec in B.ENV_SPECS:
        key = spec["key"]
        if env_cache[key]["sequence_sha256"] != baseline["environments"][key]["sequence_sha256"]:
            raise RuntimeError(f"environment hash mismatch {key}")
    frames = sum(len(env_cache[spec["key"]]["images"]) for spec in B.ENV_SPECS)
    positive_frames = sum(len(env_cache[s["key"]]["images"]) for s in B.ENV_SPECS if s["kind"] == "positive")
    negative_frames = frames - positive_frames
    if (frames, positive_frames, negative_frames) != (645, 540, 105):
        raise RuntimeError(f"frame count {frames}/{positive_frames}/{negative_frames}")
    records_by_env = {}
    for spec in B.ENV_SPECS:
        key = spec["key"]
        records, _timing = B.run_environment_benchmark(models, consumer, env_cache[key]["images"], key, logger)
        records_by_env[key] = records
    baseline_check = base.baseline_verify(records_by_env, baseline)
    log("baseline parity exact")

    base.B_ENV_CACHE = env_cache
    crops, states, build_info, _ = base.build_frame_state(
        records_by_env,
        {key: env_cache[key]["images"] for key in env_cache},
        negative_data,
        overlay,
    )
    log(f"ROIs built: {len(crops)} crops")

    binary = base.build_host_batch()

    def run_model(model_path: pathlib.Path, tag: str):
        raw = CASCADE / f"_tmp_cascade_{tag}.raw"
        csv = CASCADE / f"_tmp_cascade_{tag}.csv"
        try:
            with raw.open("wb") as handle:
                for crop in crops:
                    handle.write(np.ascontiguousarray(crop["image"]).tobytes())
            command = (
                f"cd {base.verify.q(base.verify.to_wsl(BUILD))} && "
                f"{base.verify.q(base.verify.to_wsl(binary))} "
                f"{base.verify.q(base.verify.to_wsl(model_path))} "
                f"{base.verify.q(base.verify.to_wsl(raw))} {len(crops)} "
                f"{base.verify.q(base.verify.to_wsl(csv))} 300"
            )
            result = base.verify.wsl(command, timeout=1800)
            if result.returncode != 0:
                raise RuntimeError(result.stderr)
            if "AddressSanitizer" in result.stderr or "runtime error:" in result.stderr:
                raise RuntimeError(result.stderr)
            data = np.loadtxt(csv, delimiter=",", skiprows=1)
            if data.shape != (len(crops), 83):
                raise RuntimeError(f"bad CSV shape {data.shape}")
            outputs = data[:, 1:].astype(np.int32)
            timing = {}
            for line in result.stdout.splitlines():
                fields = dict(token.split("=", 1) for token in line.split() if "=" in token)
                if line.startswith("frames="):
                    timing.update({"frames": int(fields["frames"]), "inference_ms": float(fields["inference_ms"]),
                                   "ms_per_frame": float(fields["ms_per_frame"])})
                if line.startswith("bench_frames="):
                    timing.update({"bench_frames": int(fields["bench_frames"]),
                                   "bench_ms_per_frame": float(fields["bench_ms_per_frame"])})
            return outputs, timing
        finally:
            raw.unlink(missing_ok=True)
            csv.unlink(missing_ok=True)

    outputs21, timing21 = run_model(BIRD_V21, TAG_V21)
    outputs20, timing20 = run_model(BIRD_V20, TAG_V20)
    log(f"Host C v2.1 {timing21['bench_ms_per_frame']:.4f} ms/crop; v2.0 {timing20['bench_ms_per_frame']:.4f} ms/crop")

    def attach(outputs, tag):
        for crop in crops:
            row = outputs[crop["crop_id"]]
            p = float(base.sigmoid(row[0] / 4096.0))
            coords = base.decode_int(
                row[2 : 2 + base.BINS_X],
                row[2 + base.BINS_X : 2 + base.BINS_X + base.BINS_Y],
            )[0]
            gate, stats = base.peak_gate(row)
            full, eye384 = base.project_eye(
                (float(coords[0]), float(coords[1])),
                tuple(crop["box_mode"]),
                crop["mode"],
                tuple(crop["native_size"]),
            )
            crop[tag] = {
                "p_bird": p,
                "eye_norm": [float(coords[0]), float(coords[1])],
                "eye_full": [float(full[0]), float(full[1])],
                "eye_384": [float(eye384[0]), float(eye384[1])],
                "gate_ok": bool(gate),
                "peak": stats,
            }

    attach(outputs21, TAG_V21)
    attach(outputs20, TAG_V20)
    base.CROPS_CACHE = crops

    safe = aggregate_safe(states, TAG_V21)
    safe_v20 = aggregate_safe(states, TAG_V20)
    legacy = {
        model: {
            "isp_fullres": {
                "v2.0": aggregate_legacy(states, TAG_V20)[model]["isp_fullres"],
                "v2.1": aggregate_legacy(states, TAG_V21)[model]["isp_fullres"],
            },
            "ipu_384x256": {
                "v2.0": aggregate_legacy(states, TAG_V20)[model]["ipu_384x256"],
                "v2.1": aggregate_legacy(states, TAG_V21)[model]["ipu_384x256"],
            },
        }
        for model in MODELS
    }
    marginal = aggregate_marginal(states, TAG_V21)
    jitter = temporal(states, TAG_V21)

    refinement_activation = {}
    for model in MODELS:
        refinement_activation[model] = {}
        for env_key in ("6_backlit_gull", "4_blur_gull"):
            v20 = safe_v20[model]["isp_fullres"]["positive_per_env"][env_key]
            v21 = safe[model]["isp_fullres"]["positive_per_env"][env_key]
            refinement_activation[model][env_key] = {
                "v2.0": {
                    "baseline_locks": v20["baseline_locks"],
                    "active": v20["refined_active"],
                    "rate_pct": v20["refine_rate_on_locked_pct"],
                },
                "v2.1": {
                    "baseline_locks": v21["baseline_locks"],
                    "active": v21["refined_active"],
                    "rate_pct": v21["refine_rate_on_locked_pct"],
                },
            }

    # Baseline eye-clean for the chart.
    baseline_obs = {}
    for model in MODELS:
        pos = {}
        for spec in B.POSITIVE_ENVS:
            key = spec["key"]
            pos[key] = {
                "baseline_eye_pct": B.positive_metrics([records_by_env[key][model]])["eye_cam_pct"],
            }
        neg = B.negative_metrics([records_by_env["10_nonbird_neg"][model]])
        eye_fp_frames = sum(
            1
            for recs in records_by_env["10_nonbird_neg"][model]
            if any(int(r[5]) == 3 and int(r[4]) >= B.EYE_CAM_THR for r in recs)
        )
        baseline_obs[model] = {
            "positive_per_env": pos,
            "negative": {
                **neg,
                "eye_clean_pct": base.pct(neg["frames"] - eye_fp_frames, neg["frames"]),
            },
        }

    runtime = {"host_c_v21": timing21, "host_c_v20": timing20, "models": {}}
    for model in MODELS:
        runtime["models"][model] = {}
        for mode in MODES:
            counts = [
                len(state["eye_crops"]) + len(state["recover_crops"])
                for state in states[model][mode].values()
            ]
            arr = np.asarray(counts, dtype=np.float64)
            runtime["models"][model][mode] = {
                "frames": int(arr.size),
                "crops_total": int(arr.sum()),
                "crops_per_frame_mean": float(arr.mean()),
                "crops_per_frame_p95": float(np.percentile(arr, 95)),
                "added_ms_per_frame": float(arr.mean()) * float(timing21.get("bench_ms_per_frame", 0.0)),
            }

    make_chart(baseline_obs, safe, OUT_CHART)
    samples = make_samples(states, safe, crops, {key: env_cache[key]["images"] for key in env_cache}, OUT_SAMPLES)

    payload = {
        "meta": {
            "stage": "Step 1C-v2.1",
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "frames": frames,
            "positive_frames": positive_frames,
            "negative_frames": negative_frames,
            "headline_policy": "Safe Refine + Head-to-Eye Recovery",
            "tau_refine": TAU_REFINE,
            "tau_recover": TAU_RECOVER,
            "peak_gate": {"min_curvature_q12": base.PEAK_CURVATURE_Q12, "min_margin_q12": base.PEAK_MARGIN_Q12},
            "marginal_veto": {"score_range": [801, MARGINAL_SCORE_MAX], "p_bird_lt": TAU_MARGINAL},
        },
        "baseline_verification": {"passed": True, **baseline_check},
        "environment_verification": {
            key: {
                "frames": len(env_cache[key]["images"]),
                "sequence_sha256": env_cache[key]["sequence_sha256"],
                "kind": next(s["kind"] for s in B.ENV_SPECS if s["key"] == key),
            }
            for key in env_cache
        },
        "models": {
            "v2.1": {"path": str(BIRD_V21), "bytes": 84472, "sha256": SHA_V21},
            "v2.0": {"path": str(BIRD_V20), "bytes": 84472, "sha256": SHA_V20},
        },
        "model_body_sha256": body_shas,
        "safe": safe,
        "safe_v20": safe_v20,
        "legacy_hard_veto": legacy,
        "marginal_veto": marginal,
        "refinement_activation": refinement_activation,
        "temporal_jitter": jitter,
        "runtime": runtime,
        "roi_build": build_info,
        "samples": samples,
        "artifacts": {
            "json": str(OUT_JSON),
            "report": str(OUT_MD),
            "chart": str(OUT_CHART),
            "samples": str(OUT_SAMPLES),
        },
        "eval_wall_s": time.perf_counter() - start,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_report(payload, OUT_MD)
    log(f"wrote {OUT_JSON}, {OUT_MD}, {OUT_CHART}, {OUT_SAMPLES}")
    log(f"complete in {payload['eval_wall_s']:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
