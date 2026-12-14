#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Table 2: 645-frame deployed cascade with Z8-NanoBird.

(a) S2B + 2.52M Slim + VetoNet-64       (replayed from the shipped stage-s2b
    per-frame records; must reproduce 65.64 / negFP 5)
(b) S2B + Z8-NanoBird + VetoNet-64      (drop-in refiner replacement)
(c) S2B + Z8-NanoBird ONLY              (QFL quality/visibility as the veto,
    VetoNet-64 retired)

The Stage-1 NPU boxes, their CAM scores and the VetoNet-64 margins are the
shipped S2B records.  Only the 96x64 refiner crop is re-scored, using the exact
firmware crop geometry and the NanoBird 64x48 downsample of that crop.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
from PIL import Image

HERE = pathlib.Path(__file__).resolve().parent
PROJ = HERE.parents[1]
if str(PROJ) not in sys.path:
    sys.path.insert(0, str(PROJ))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from nb_common import (  # noqa: E402
    BENCH_645,
    BENCH_FRAMES,
    CAM_THR,
    ENVS,
    NEG_ENV,
    PREV_H,
    PREV_W,
    Q12,
    Z8Engine,
    crop96_rgb,
    key_of,
    preview_nv12,
    read_json,
    resize_rgb_to_nano,
    score_rubric,
)
from nb_data import make_val_dataset  # noqa: E402

LOCK_THR_TPR = 0.80      # head->eye lock keeps 80% of visible val positives
VETO_TPR = 0.95          # QFL veto keeps 95% of val positives


def val_scores(dll: pathlib.Path, model: pathlib.Path) -> dict:
    engine = Z8Engine(model, dll, expect=(64, 48, 3, 82))
    ds = make_val_dataset()
    p_bird, p_vis, labels = [], [], []
    for i in range(len(ds)):
        sample = ds[i]
        img = sample["image"].numpy()
        rgb = np.clip(np.rint(img.transpose(1, 2, 0) * 255.0), 0, 255).astype(np.uint8)
        out = engine.infer(rgb)
        p_bird.append(1.0 / (1.0 + np.exp(-out[0] / Q12)))
        p_vis.append(1.0 / (1.0 + np.exp(-out[1] / Q12)))
        labels.append(1.0 if int(sample["target"][0]) else 0.0)
        if (i + 1) % 400 == 0:
            print(f"[val] {i + 1}/{len(ds)}", flush=True)
    p_bird = np.asarray(p_bird)
    p_vis = np.asarray(p_vis)
    labels = np.asarray(labels)
    visible = np.asarray([1.0 if int(ds[i]["target"][1]) else 0.0 for i in range(len(ds))])
    return {"p_bird": p_bird, "p_vis": p_vis, "labels": labels, "visible": visible}


def calibrate(scores: dict) -> dict:
    pos = (scores["labels"] > 0.5) & (scores["visible"] > 0.5)
    neg = scores["labels"] <= 0.5
    q = scores["p_bird"][pos]
    t_lock = float(np.quantile(q, 1.0 - LOCK_THR_TPR))
    # Youden-J on quality * visibility for the built-in veto.
    combined = scores["p_bird"] * scores["p_vis"]
    thresholds = np.unique(np.round(np.concatenate([combined[pos], combined[neg]]), 4))
    best = {"t": 0.5, "j": -2.0, "tpr": 0.0, "fpr": 1.0}
    for t in thresholds:
        tpr = float((combined[pos] >= t).mean())
        fpr = float((combined[neg] >= t).mean())
        j = tpr - fpr
        if j > best["j"]:
            best = {"t": float(t), "j": j, "tpr": tpr, "fpr": fpr}
    # veto operating point that keeps ~95% of positives and minimises FPR
    keep = np.quantile(combined[pos], 1.0 - VETO_TPR)
    veto_t = float(keep)
    veto_tpr = float((combined[pos] >= veto_t).mean())
    veto_fpr = float((combined[neg] >= veto_t).mean())
    return {
        "lock_threshold_p_bird": round(t_lock, 5),
        "lock_tpr": LOCK_THR_TPR,
        "lock_q12": int(round(np.log(t_lock / (1.0 - t_lock)) * Q12)),
        "veto_threshold_p_bird_x_vis": round(veto_t, 5),
        "veto_tpr": round(veto_tpr, 5),
        "veto_fpr": round(veto_fpr, 5),
        "youden_threshold": round(best["t"], 5),
        "youden_j": round(best["j"], 5),
        "youden_tpr": round(best["tpr"], 5),
        "youden_fpr": round(best["fpr"], 5),
        "auroc_quality": float(
            (np.mean(combined[pos][:, None] > combined[neg][None, :]))
        ),
    }


def nano_scores(rows, model_path, dll, cache_path: pathlib.Path):
    if cache_path.exists():
        data = np.load(cache_path)
        return data["scores"], data["valid"]
    engine = Z8Engine(model_path, dll, expect=(64, 48, 3, 82))
    scores = np.zeros((len(rows), 4), np.float64)
    valid = np.zeros(len(rows), np.int8)
    by_frame: dict[tuple[str, int], list[int]] = {}
    for i, r in enumerate(rows):
        by_frame.setdefault((r["env"], int(r["frame"])), []).append(i)
    done = 0
    for (env, frame), indices in by_frame.items():
        path = BENCH_FRAMES / env / f"f{frame:04d}.png"
        with Image.open(path) as handle:
            canvas = np.asarray(handle.convert("RGB"), np.uint8)
        y, uv = preview_nv12(canvas)
        for i in indices:
            hp = rows[i].get("head_path") or {}
            c96 = hp.get("crop96")
            if not c96:
                continue
            x0, y0 = int(c96[0]), int(c96[1])
            rgb96 = crop96_rgb(y, uv, x0, y0)
            out = engine.infer(resize_rgb_to_nano(rgb96))
            from nb_common import decode_simcc

            dec = decode_simcc(out)
            scores[i] = [out[0], out[1], dec["eye_x_norm"], dec["eye_y_norm"]]
            valid[i] = 1
        done += 1
        if done % 100 == 0:
            print(f"[645] {done}/{len(by_frame)} frames", flush=True)
    np.savez_compressed(cache_path, scores=scores, valid=valid)
    return scores, valid


def make_nano_rows(rows, scores, valid):
    out = []
    for i, r in enumerate(rows):
        if not valid[i]:
            continue
        hp = r["head_path"]
        x0, y0 = int(hp["crop96"][0]), int(hp["crop96"][1])
        new = dict(r)
        new["model"] = "nanobird"
        new["head_path"] = {
            "crop96": [x0, y0],
            "bird": int(round(scores[i, 0])),
            "vis": int(round(scores[i, 1])),
            "eye_px": round(x0 + float(scores[i, 2]) * 96.0, 3),
            "eye_py": round(y0 + float(scores[i, 3]) * 64.0, 3),
        }
        new["stage3"] = dict(new["head_path"])
        out.append(new)
    return out


def margins_for(rows):
    return {key_of(r): int(r.get("veto_margin", 0)) for r in rows}


def run_variant(rows, frames, margins, *, bird_thr, vis_thr, qfl_veto_t=None,
                quality_of=None, model="nanobird"):
    use = rows
    if qfl_veto_t is not None:
        use = [r for r in rows if quality_of[id(r)] >= qfl_veto_t]
        margins = {}
    return score_rubric(
        use,
        frames,
        margins,
        bird_thr=bird_thr,
        vis_thr=vis_thr,
        model=model,
    )


def compact(result):
    keys = (
        "score",
        "pos_avg",
        "eye_pct",
        "head_pct",
        "body_pct",
        "any_pct",
        "neg_fp_frames",
        "neg_fp_rate",
        "head_to_eye",
        "body_to_eye",
        "eye",
        "head",
        "body",
        "miss",
    )
    return {k: result[k] for k in keys}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(HERE / "z8_nanobird.z8ai"))
    ap.add_argument("--out", default=str(HERE / "eval/table2.json"))
    args = ap.parse_args(argv)
    dll = HERE / "build/z8ai_infer_nanobird.dll"
    model_path = pathlib.Path(args.model)

    bench = read_json(BENCH_645)
    frames = bench["frames"]
    rows = bench["rows"]["s2b"]
    print(f"[645] rows={len(rows)} frames={sum(frames.values())}")

    margins = {key_of(r): int(r.get("veto_margin", 0)) for r in rows}
    base = score_rubric(rows, frames, margins, model="s2b")
    print(f"[a] baseline {compact(base)}")

    vs = val_scores(dll, model_path)
    cal = calibrate(vs)
    print(f"[cal] {json.dumps(cal)}")
    bird_thr = cal["lock_q12"]

    scores, valid = nano_scores(rows, model_path, dll, HERE / "eval/bench645_nano.npz")
    nano_rows = make_nano_rows(rows, scores, valid)
    nano_margins = margins_for(nano_rows)
    quality = {
        id(r): float(
            (1.0 / (1.0 + np.exp(-r["head_path"]["bird"] / Q12)))
            * (1.0 / (1.0 + np.exp(-r["head_path"]["vis"] / Q12)))
        )
        for r in nano_rows
    }

    b = run_variant(
        nano_rows, frames, nano_margins,
        bird_thr=bird_thr, vis_thr=0, model="nanobird",
    )
    c = run_variant(
        nano_rows, frames, nano_margins,
        bird_thr=bird_thr, vis_thr=0,
        qfl_veto_t=cal["veto_threshold_p_bird_x_vis"],
        quality_of=quality, model="nanobird",
    )
    print(f"[b] {compact(b)}")
    print(f"[c] {compact(c)}")
    c_youden = run_variant(
        nano_rows, frames, nano_margins,
        bird_thr=bird_thr, vis_thr=0,
        qfl_veto_t=cal["youden_threshold"],
        quality_of=quality, model="nanobird",
    )
    print(f"[c-J] {compact(c_youden)}")

    # threshold sensitivity (reported, not used for the headline)
    sweep = []
    for t in (0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60):
        q12 = int(round(np.log(t / (1.0 - t)) * Q12))
        rb = run_variant(nano_rows, frames, nano_margins, bird_thr=q12, vis_thr=0,
                         model="nanobird")
        rc = run_variant(nano_rows, frames, nano_margins, bird_thr=q12, vis_thr=0,
                         qfl_veto_t=t, quality_of=quality, model="nanobird")
        sweep.append({
            "p_thr": t,
            "b_score": rb["score"], "b_eye_pct": rb["eye_pct"],
            "b_neg_fp": rb["neg_fp_frames"],
            "c_score": rc["score"], "c_eye_pct": rc["eye_pct"],
            "c_neg_fp": rc["neg_fp_frames"],
        })

    report = {
        "schema": "stage-r18/table2-v1",
        "frames": frames,
        "baseline_s2b_body_sha256": bench["models"]["s2b"]["body_sha256"],
        "vetonet_sha256": bench["veto"]["sha256"],
        "slim_sha256": bench["slim"]["sha256"],
        "nanobird": {
            "path": str(model_path),
            "sha256": read_json(HERE / "z8_nanobird.json")["sha256"],
            "bytes": pathlib.Path(model_path).stat().st_size,
        },
        "variant_a_baseline": compact(base),
        "variant_b_nanobird_vetonet": compact(b),
        "variant_c_nanobird_only": compact(c),
        "variant_c_youden": compact(c_youden),
        "delta_b_vs_a": {
            "score": round(b["score"] - base["score"], 4),
            "eye_pct": round(b["eye_pct"] - base["eye_pct"], 3),
            "neg_fp": b["neg_fp_frames"] - base["neg_fp_frames"],
            "head_to_eye": b["head_to_eye"] - base["head_to_eye"],
        },
        "delta_c_vs_a": {
            "score": round(c["score"] - base["score"], 4),
            "eye_pct": round(c["eye_pct"] - base["eye_pct"], 3),
            "neg_fp": c["neg_fp_frames"] - base["neg_fp_frames"],
            "head_to_eye": c["head_to_eye"] - base["head_to_eye"],
            "cave_bytes_reclaimed": 23488,
        },
        "delta_c_youden_vs_a": {
            "score": round(c_youden["score"] - base["score"], 4),
            "eye_pct": round(c_youden["eye_pct"] - base["eye_pct"], 3),
            "neg_fp": c_youden["neg_fp_frames"] - base["neg_fp_frames"],
            "head_to_eye": c_youden["head_to_eye"] - base["head_to_eye"],
            "cave_bytes_reclaimed": 23488,
        },
        "per_env_a": base["per_env"],
        "per_env_b": b["per_env"],
        "per_env_c": c["per_env"],
        "per_env_c_youden": c_youden["per_env"],
        "calibration_val": cal,
        "threshold_sweep": sweep,
        "baseline_reproduced_6564": abs(base["score"] - 65.64) < 0.02,
    }
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "a": report["variant_a_baseline"],
                "b": report["variant_b_nanobird_vetonet"],
                "c": report["variant_c_nanobird_only"],
                "delta_b": report["delta_b_vs_a"],
                "delta_c": report["delta_c_vs_a"],
                "c_youden": report["variant_c_youden"],
                "delta_c_youden": report["delta_c_youden_vs_a"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
