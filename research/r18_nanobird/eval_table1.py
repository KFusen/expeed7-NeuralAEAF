#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Table 1: 1,200 held-out CUB wild birds, 2.52M Slim vs Z8-NanoBird.

Both models run through the same Z8AI v1 C engine on the *same* deterministic
96x64 eval crop; NanoBird consumes the 64x48 downsample of that exact crop.
Eye error is measured in the canonical 96x64 crop frame for both models.
Bird AUROC uses the 1,200 CUB positives vs 1,549 held-out hard negatives from
the official test manifests (never trained on).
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
    OLD_Z8AI,
    Q12,
    Z8Engine,
    auroc,
    decode_simcc,
    read_json,
    resize_rgb_to_nano,
)
from nb_data import load_cub1200, load_neg_test  # noqa: E402


def load_rgb(path) -> np.ndarray:
    with Image.open(path) as handle:
        return np.asarray(handle.convert("RGB"), np.uint8)


def eye_metrics(pred: np.ndarray, gt: np.ndarray, err: np.ndarray) -> dict:
    return {
        "n": int(err.size),
        "median_px": round(float(np.median(err)), 4),
        "mean_px": round(float(err.mean()), 4),
        "p90_px": round(float(np.percentile(err, 90)), 4),
        "hit5_pct": round(100.0 * float((err <= 5).mean()), 3),
        "hit12_pct": round(100.0 * float((err <= 12).mean()), 3),
        "hit24_pct": round(100.0 * float((err <= 24).mean()), 3),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(HERE / "z8_nanobird.z8ai"))
    ap.add_argument("--out", default=str(HERE / "eval/table1.json"))
    args = ap.parse_args(argv)

    cub = load_cub1200()
    neg = load_neg_test()
    n_pos = len(cub["sample_ids"])
    n_neg = len(neg["rows"])
    print(f"[data] CUB={n_pos} negatives={n_neg}")

    dll = HERE / "build/z8ai_infer_nanobird.dll"
    slim = Z8Engine(OLD_Z8AI, dll, expect=(96, 64, 3, 82))
    nano_path = pathlib.Path(args.model)
    nano = Z8Engine(nano_path, dll, expect=(64, 48, 3, 82))
    print(f"[engines] slim={slim.sha[:16]} nano={nano.sha[:16]}")

    slim_out = np.empty((n_pos + n_neg, 82), np.int32)
    nano_out = np.empty((n_pos + n_neg, 82), np.int32)
    for i in range(n_pos):
        rgb96 = load_rgb(cub["crop_paths"][i])
        slim_out[i] = slim.infer(rgb96)
        nano_out[i] = nano.infer(resize_rgb_to_nano(rgb96))
    for i in range(n_neg):
        rgb96 = load_rgb(PROJ / neg["rows"][i]["image_path"])
        slim_out[n_pos + i] = slim.infer(rgb96)
        nano_out[n_pos + i] = nano.infer(resize_rgb_to_nano(rgb96))
        if (i + 1) % 400 == 0:
            print(f"[neg] {i + 1}/{n_neg}", flush=True)

    labels = np.concatenate([np.ones(n_pos), np.zeros(n_neg)]).astype(np.int64)
    results = {}
    for name, out in (("slim_2.52M", slim_out), ("nanobird_0.712M", nano_out)):
        p_bird = 1.0 / (1.0 + np.exp(-out[:, 0].astype(np.float64) / Q12))
        p_vis = 1.0 / (1.0 + np.exp(-out[:, 1].astype(np.float64) / Q12))
        dec = [decode_simcc(out[i]) for i in range(out.shape[0])]
        pred = np.asarray([[d["eye_x_norm"], d["eye_y_norm"]] for d in dec], np.float64)
        vis = cub["visible"] > 0.5
        err = np.linalg.norm(
            (pred[:n_pos][vis] - cub["eyes"][vis]) * np.asarray([96.0, 64.0]), axis=1
        )
        p_bird_pos = p_bird[:n_pos]
        p_vis_pos = p_vis[:n_pos]
        q_actual = np.exp(-err / 8.0)
        q_pred = p_bird_pos[vis]
        metrics = {
            "model": name,
            "eye": eye_metrics(pred[:n_pos], cub["eyes"], err),
            "auroc_bird": round(float(auroc(labels, p_bird)), 5),
            "auroc_bird_x_vis": round(float(auroc(labels, p_bird * p_vis)), 5),
            "auroc_vis": round(float(auroc(labels, p_vis)), 5),
            "quality": {
                "corr_p_bird_vs_q": round(float(np.corrcoef(q_pred, q_actual)[0, 1]), 5),
                "q_mae": round(float(np.abs(q_pred - q_actual).mean()), 5),
                "p_bird_pos_mean": round(float(p_bird_pos.mean()), 5),
                "p_bird_neg_mean": round(float(p_bird[n_pos:].mean()), 5),
            },
            "p_bird": p_bird,
            "p_vis": p_vis,
            "pred": pred,
        }
        results[name] = metrics

    report = {
        "schema": "stage-r18/table1-v1",
        "n_pos": n_pos,
        "n_neg": n_neg,
        "n_visible_eye": int((cub["visible"] > 0.5).sum()),
        "cub_ids_unique": len(set(cub["cub_ids"])),
        "slim": {
            "bytes": len(slim.model),
            "sha256": slim.sha,
            "macs": 2519712,
        },
        "nanobird": {
            "bytes": len(nano.model),
            "sha256": nano.sha,
            "macs": read_json(HERE / "z8_nanobird.json")["macs"],
        },
        "models": {
            k: {kk: vv for kk, vv in v.items() if kk not in ("p_bird", "p_vis", "pred")}
            for k, v in results.items()
        },
        "gap_vs_slim": {
            "hit12_delta_pp": round(
                results["nanobird_0.712M"]["eye"]["hit12_pct"]
                - results["slim_2.52M"]["eye"]["hit12_pct"],
                3,
            ),
            "median_err_ratio": round(
                results["nanobird_0.712M"]["eye"]["median_px"]
                / max(1e-9, results["slim_2.52M"]["eye"]["median_px"]),
                4,
            ),
            "auroc_delta": round(
                results["nanobird_0.712M"]["auroc_bird"]
                - results["slim_2.52M"]["auroc_bird"],
                5,
            ),
        },
    }
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(
        HERE / "eval/table1_arrays.npz",
        labels=labels,
        slim_out=slim_out,
        nano_out=nano_out,
        eyes=cub["eyes"],
        visible=cub["visible"],
    )
    print(json.dumps(report["models"], indent=2))
    print(json.dumps(report["gap_vs_slim"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
