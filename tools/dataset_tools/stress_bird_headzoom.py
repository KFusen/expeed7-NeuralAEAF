#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Domain-gap stress check for BIRD_REFINE v2.1.

Runs real Host C INT8 on all 596 visible held-out ``val`` birds under:
  * clean (reference)
  * severe backlit haze / overexposure matching bench_v2_v3
  * 7 px directional motion blur

Compares v2.1 with the retained v2.0 artifact and merges the result into
``bird_refine_headzoom_eval.json`` if it exists.
"""

from __future__ import annotations

import json
import math
import pathlib
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import importlib.util  # noqa: E402

EVAL_SPEC = importlib.util.spec_from_file_location(
    "bird_eval", ROOT / "selftrain" / "tools" / "eval_bird_headzoom.py"
)
E = importlib.util.module_from_spec(EVAL_SPEC)
EVAL_SPEC.loader.exec_module(E)

from selftrain.train.bird_head_dataset import BirdHeadZoomDataset  # noqa: E402
from selftrain.train.bird_metrics import sigmoid  # noqa: E402
from selftrain.train.simcc import BINS_X, BINS_Y, decode_int  # noqa: E402

ARTIFACTS = ROOT / "selftrain" / "artifacts"
MODEL = ARTIFACTS / "bird_refine_headzoom.z8ai"
V20_MODEL = ARTIFACTS / "bird_refine_headzoom_v2.0.z8ai"
OUT = ARTIFACTS / "bird_refine_headzoom_stress.json"
EVAL_JSON = ARTIFACTS / "bird_refine_headzoom_eval.json"


def sha256_file(path: pathlib.Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _to_u8(x: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(x * 255.0), 0, 255).astype(np.uint8)


def backlit_stress(array: np.ndarray) -> np.ndarray:
    """Bench_v2_v3 backlit formula scaled from 384x256 to the 96x64 crop."""
    h, w = array.shape[:2]
    x = array.astype(np.float32) / 255.0
    lum = 0.2126 * x[..., 0] + 0.7152 * x[..., 1] + 0.0722 * x[..., 2]
    glow = np.asarray(
        Image.fromarray(np.clip(lum * 255.0, 0, 255).astype(np.uint8)).filter(
            ImageFilter.GaussianBlur(18.0 * w / 384.0)
        ),
        dtype=np.float32,
    ) / 255.0
    bloom = np.clip((glow - 0.45) / 0.55, 0.0, 1.0)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    sun_x, sun_y = w * 0.78, h * 0.15
    sun_sigma = 55.0 * w / 384.0
    sun = np.exp(-((xx - sun_x) ** 2 + (yy - sun_y) ** 2) / (2.0 * sun_sigma ** 2)) * 0.45
    out = 0.52 + (x - 0.5) * 0.50
    veil = np.array([0.90, 0.92, 0.92], dtype=np.float32) * 0.20
    out = out * 0.80 + veil
    out = out + bloom[..., None] * 0.30 + sun[..., None]
    return _to_u8(out)


def motion_stress(array: np.ndarray, length: float = 7.0, angle_deg: float = 15.0) -> np.ndarray:
    image = torch.from_numpy(array.astype(np.float32) / 255.0).permute(2, 0, 1)
    size = 15
    radius = size // 2
    coords = torch.arange(size, dtype=torch.float32) - radius
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    theta = math.radians(angle_deg)
    along = xx * math.cos(theta) + yy * math.sin(theta)
    perp = -xx * math.sin(theta) + yy * math.cos(theta)
    kernel = torch.exp(-(perp ** 2) / (2.0 * 0.6 ** 2))
    kernel = kernel * (along.abs() <= length / 2.0).float()
    kernel = kernel / kernel.sum().clamp_min(1e-8)
    kernel = kernel.reshape(1, 1, size, size).expand(3, 1, size, size)
    with torch.inference_mode():
        padded = F.pad(image[None], (radius, radius, radius, radius), mode="replicate")
        out = F.conv2d(padded, kernel, groups=3)[0]
    return _to_u8(out.clamp(0.0, 1.0).permute(1, 2, 0).numpy())


def build_corpora() -> tuple[list[np.ndarray], np.ndarray, list[int]]:
    dataset = BirdHeadZoomDataset("val", augment=False)
    indices = [
        index
        for index, row in enumerate(dataset.rows)
        if int(row.get("label", 1)) == 1 and int(row.get("eye_visible", 1)) == 1
    ]
    arrays = []
    targets = []
    for index in indices:
        item = dataset[index]
        image = item["image"].permute(1, 2, 0).numpy()
        arrays.append(np.clip(np.rint(image * 255.0), 0, 255).astype(np.uint8))
        targets.append(item["target"].numpy())
    targets = np.asarray(targets, dtype=np.float64)
    if len(arrays) != 596:
        raise RuntimeError(f"expected 596 visible val birds, found {len(arrays)}")
    return arrays, targets, indices


def summarize(outputs: np.ndarray, targets: np.ndarray) -> dict:
    outputs = np.asarray(outputs, dtype=np.int64)
    targets = np.asarray(targets, dtype=np.float64)
    p = np.asarray([sigmoid(float(value) / 4096.0) for value in outputs[:, 0]])
    coords = decode_int(
        outputs[:, 2 : 2 + BINS_X],
        outputs[:, 2 + BINS_X : 2 + BINS_X + BINS_Y],
    )
    errors = np.linalg.norm(
        (coords - targets[:, 2:4]) * np.asarray([96.0, 64.0], dtype=np.float64),
        axis=1,
    )
    return {
        "count": int(len(p)),
        "pass_p_bird_ge_0_35": float(np.mean(p >= 0.35)),
        "pass_p_bird_ge_0_50": float(np.mean(p >= 0.50)),
        "p_bird_median": float(np.median(p)),
        "p_bird_p10": float(np.percentile(p, 10)),
        "eye_median_px": float(np.median(errors)),
        "eye_mean_px": float(np.mean(errors)),
        "eye_p90_px": float(np.percentile(errors, 90)),
        "hit_2px": float(np.mean(errors <= 2.0)),
        "hit_3px": float(np.mean(errors <= 3.0)),
        "hit_5px": float(np.mean(errors <= 5.0)),
    }


def run_model(
    binary: pathlib.Path,
    model_path: pathlib.Path,
    name: str,
    corpora: dict[str, list[np.ndarray]],
    targets: np.ndarray,
) -> dict:
    result = {}
    for stress, arrays in corpora.items():
        raw = ARTIFACTS / f"_stress_{name}_{stress}.raw"
        csv = ARTIFACTS / f"_stress_{name}_{stress}.csv"
        try:
            with raw.open("wb") as handle:
                for array in arrays:
                    handle.write(np.ascontiguousarray(array).tobytes())
            outputs, timing = E._run_batch_evaluator(
                binary,
                model_path,
                raw,
                len(arrays),
                csv,
                out_dim=82,
                bench_frames=200,
            )
            result[stress] = summarize(outputs, targets)
            result[stress]["timing"] = timing
            print(
                f"[stress] {name} {stress}: pass35={result[stress]['pass_p_bird_ge_0_35']:.4f} "
                f"med={result[stress]['eye_median_px']:.3f}px"
            )
        finally:
            raw.unlink(missing_ok=True)
            csv.unlink(missing_ok=True)
    return result


def main() -> int:
    arrays, targets, indices = build_corpora()
    corpora = {
        "clean": arrays,
        "backlit": [backlit_stress(array) for array in arrays],
        "motion_7px": [motion_stress(array) for array in arrays],
    }
    binary = E._build_batch_evaluator()
    payload = {
        "val_visible": len(arrays),
        "val_indices": indices,
        "stress_definitions": {
            "backlit": "bench_v2_v3 exact low-contrast/haze/bloom/sun formula scaled from 384x256 to 96x64; no extra randomness",
            "motion_7px": "7.0 px directional line PSF, angle 15 deg, Gaussian cross-section sigma=0.6 px",
            "pass_threshold": 0.35,
        },
        "models": {
            "v2.1": {
                "path": str(MODEL),
                "bytes": MODEL.stat().st_size,
                "sha256": sha256_file(MODEL),
                "metrics": run_model(binary, MODEL, "v21", corpora, targets),
            },
            "v2.0": {
                "path": str(V20_MODEL),
                "bytes": V20_MODEL.stat().st_size,
                "sha256": sha256_file(V20_MODEL),
                "metrics": run_model(binary, V20_MODEL, "v20", corpora, targets),
            },
        },
    }
    v21 = payload["models"]["v2.1"]["metrics"]
    v20 = payload["models"]["v2.0"]["metrics"]
    payload["delta_v21_minus_v20"] = {
        stress: {
            key: round(v21[stress][key] - v20[stress][key], 6)
            for key in (
                "pass_p_bird_ge_0_35",
                "eye_median_px",
                "eye_mean_px",
                "eye_p90_px",
                "hit_2px",
                "hit_5px",
            )
        }
        for stress in ("clean", "backlit", "motion_7px")
    }
    OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if EVAL_JSON.is_file():
        evaluation = json.loads(EVAL_JSON.read_text(encoding="utf-8"))
        evaluation["stress_check"] = payload
        evaluation["version_transition"] = {
            "from": "v2.0",
            "to": "v2.1",
            "v2_0_sha256": payload["models"]["v2.0"]["sha256"],
            "v2_1_sha256": payload["models"]["v2.1"]["sha256"],
            "v2_0_test_eye_median_px": 1.5111916448790712,
            "v2_0_test_auroc": 0.9774125294490871,
            "changes": [
                "backlit haze/overexposure augmentation p=0.18 on positives and negatives",
                "directional motion blur 2.0-7.5 px p=0.18 on positives and negatives",
            ],
        }
        EVAL_JSON.write_text(
            json.dumps(evaluation, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"[stress] merged into {EVAL_JSON}")
    print(f"[stress] wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
