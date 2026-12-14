#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Step-1C end-to-end cascade benchmark.

PCNNP744_V2 / V3 (exact bench_v2_v3 environments + detections)
        + real Host C INT8 bird_refine_headzoom.z8ai
        + pure-integer parabolic SimCC decoding.

Two ROI modes:
  isp_fullres   : candidate box mapped to the native full-resolution frame
  ipu_384x256   : crop directly from the exact 384x256 IPU environment image

Two policies:
  Veto + Refine                         (slot3 >= 801 confirmed by BIRD_REFINE)
  Veto + Refine + Head-to-Eye Recovery  (head / soft eye when slot3 misses)

All scripts, binaries, raw corpora and outputs are confined to
``selftrain/cascade_bench/``.  The protected benchmark/dataset/artifact trees
are read-only inputs.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import logging
import math
import os
import pathlib
import random
import shutil
import sys
import time
from collections import Counter, defaultdict
from typing import Sequence

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = pathlib.Path(__file__).resolve().parents[2]
SELFTRAIN = ROOT / "selftrain"
BENCH = ROOT / "bench_v2_v3"
CASCADE = SELFTRAIN / "cascade_bench"
BUILD = CASCADE / "build"
ARTIFACTS = SELFTRAIN / "artifacts"
ENGINE = SELFTRAIN / "c_engine"
BIRD_MODEL = ARTIFACTS / "bird_refine_headzoom.z8ai"
BASELINE_JSON = BENCH / "v2_vs_v3_benchmark.json"
OUT_JSON = CASCADE / "cascade_benchmark.json"
OUT_MD = CASCADE / "cascade_report.md"
OUT_CHART = CASCADE / "cascade_chart.png"
OUT_SAMPLES = CASCADE / "cascade_samples.png"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(BENCH) not in sys.path:
    sys.path.insert(0, str(BENCH))

import run_benchmark as B  # noqa: E402
import selftrain.run_verify as verify  # noqa: E402
from selftrain.train.bird_head_dataset import crop_resize  # noqa: E402
from selftrain.train.bird_metrics import sigmoid  # noqa: E402
from selftrain.train.simcc import BINS_X, BINS_Y, decode_int  # noqa: E402

try:
    from consumer import Consumer
except Exception as exc:  # pragma: no cover
    raise RuntimeError(f"cannot import Nikon consumer: {exc}")

W, H = 384, 256
HEAD_FILL = 0.58
SLOT3_EXPAND = 4.0
TAU_VETO = 0.35
TAU_VETO_GRID = (0.20, 0.35, 0.50)
TAU_RECOVER = 0.65
TAU_RECOVER_GRID = (0.50, 0.65)
PEAK_MARGIN_Q12 = 256
PEAK_CURVATURE_Q12 = 256
MODES = ("isp_fullres", "ipu_384x256")
MODELS = ("v2", "v3")
SOURCE_ORDER = ("v2_fp_mine", "cub_nonhead_body_branch", "coco_nonbird")


def log(message: str) -> None:
    print(f"[cascade] {message}", flush=True)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pct(n: int, d: int) -> float:
    return round(100.0 * n / d, 3) if d else float("nan")


def median(values: Sequence[float]) -> float | None:
    return float(np.median(values)) if values else None


def p90(values: Sequence[float]) -> float | None:
    return float(np.percentile(values, 90)) if values else None


def _font(size: int):
    for candidate in (
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "segoeui.ttf",
        "arial.ttf",
    ):
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _box_from_record(r) -> tuple[float, float, float, float]:
    return float(r[0]), float(r[1]), float(r[2]), float(r[3])


def _box_center(r) -> tuple[float, float]:
    return float(r[0]), float(r[1])


def _box_xyxy(r) -> tuple[float, float, float, float]:
    cx, cy, w, h = _box_from_record(r)
    return cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0


# ---------------------------------------------------------------------------
# Full-resolution environment construction
# ---------------------------------------------------------------------------


def load_native(path: str | pathlib.Path) -> Image.Image:
    with Image.open(path) as handle:
        return handle.convert("RGB")


def apply_backlit_full(base: np.ndarray) -> np.ndarray:
    h, w = base.shape[:2]
    scale = math.sqrt((w / float(W)) * (h / float(H)))
    x = base.astype(np.float32) / 255.0
    lum = 0.2126 * x[..., 0] + 0.7152 * x[..., 1] + 0.0722 * x[..., 2]
    glow = np.asarray(
        Image.fromarray(np.clip(lum * 255.0, 0, 255).astype(np.uint8)).filter(
            ImageFilter.GaussianBlur(18.0 * scale)
        ),
        dtype=np.float32,
    ) / 255.0
    bloom = np.clip((glow - 0.45) / 0.55, 0.0, 1.0)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    sx, sy, sg = w * 0.78, h * 0.15, 55.0 * scale
    sun = np.exp(-((xx - sx) ** 2 + (yy - sy) ** 2) / (2.0 * sg ** 2)) * 0.45
    out = 0.52 + (x - 0.5) * 0.50
    veil = np.array([0.90, 0.92, 0.92], dtype=np.float32) * 0.20
    out = out * 0.80 + veil
    out = out + bloom[..., None] * 0.30 + sun[..., None]
    return B._to_u8(out)


def make_small_full(
    base: Image.Image, idx: int, background: Image.Image
) -> np.ndarray:
    w, h = base.size
    scale_x, scale_y = w / float(W), h / float(H)
    tw, th = int(round(w * 0.48)), int(round(h * 0.48))
    fg = base.resize((tw, th), Image.Resampling.BILINEAR)
    bg = background.resize((w, h), Image.Resampling.BILINEAR).copy()
    dx = int(round(3.0 * math.sin(2.0 * math.pi * idx / 60.0) * scale_x))
    dy = int(round(2.0 * math.sin(2.0 * math.pi * idx / 47.0) * scale_y))
    x0, y0 = (w - tw) // 2 + dx, (h - th) // 2 + dy
    mask = Image.new("L", (tw, th), 0)
    md = ImageDraw.Draw(mask)
    mx = max(1, int(round(7 * scale_x)))
    my = max(1, int(round(7 * scale_y)))
    md.rectangle([mx, my, tw - 1 - mx, th - 1 - my], fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(8.0 * math.sqrt(scale_x * scale_y)))
    bg.paste(fg, (x0, y0), mask)
    return np.asarray(bg, dtype=np.uint8)


def build_fullres(
    spec: dict,
    env_data: dict,
    negative_data: dict,
    branch_overlay: Image.Image,
) -> list[np.ndarray]:
    """Native-resolution version of the exact environment."""
    if spec["kind"] == "negative":
        return [np.asarray(load_native(path), dtype=np.uint8) for path in env_data["source_files"]]
    natives = [load_native(path) for path in env_data["source_files"]]
    transform = spec["transform"]
    kind = transform["type"]
    if kind == "none":
        return [np.asarray(image, dtype=np.uint8) for image in natives]
    if kind == "lowlight":
        return [
            B.apply_lowlight(
                np.asarray(image),
                transform["ev"],
                transform["shot_k"],
                transform["read_sigma"],
                transform["seed"] + 1009 * i,
            )
            for i, image in enumerate(natives)
        ]
    if kind == "motion_blur":
        # The 9 px 384x256 PSF removes the native high-frequency content;
        # upscaling the exact hardware frame is the faithful full-res source.
        return [
            np.asarray(
                Image.fromarray(env_data["images"][i]).resize(
                    natives[i].size, Image.Resampling.LANCZOS
                ),
                dtype=np.uint8,
            )
            for i in range(len(natives))
        ]
    if kind == "branches":
        out = []
        for image in natives:
            base = image.convert("RGBA")
            overlay = branch_overlay.resize(base.size, Image.Resampling.LANCZOS)
            out.append(
                np.asarray(
                    Image.alpha_composite(base, overlay).convert("RGB"),
                    dtype=np.uint8,
                )
            )
        return out
    if kind == "backlit":
        return [apply_backlit_full(np.asarray(image)) for image in natives]
    if kind == "small_paste":
        background = load_native(negative_data["background"]["path"])
        return [
            make_small_full(image, i, background) for i, image in enumerate(natives)
        ]
    raise ValueError(f"unsupported transform {kind!r}")


# ---------------------------------------------------------------------------
# ROI construction / projection
# ---------------------------------------------------------------------------


def map_center_size(
    record,
    mode: str,
    native_size: tuple[int, int],
) -> tuple[float, float, float, float]:
    cx, cy, w, h = _box_from_record(record)
    if mode == "isp_fullres":
        nw, nh = native_size
        sx, sy = nw / float(W), nh / float(H)
        return cx * sx, cy * sy, w * sx, h * sy
    return cx, cy, w, h


def make_roi_box(
    cx: float,
    cy: float,
    bw: float,
    bh: float,
    *,
    from_eye: bool,
    image_size: tuple[int, int],
) -> tuple[int, int, int, int]:
    if from_eye:
        head_w, head_h = bw * SLOT3_EXPAND, bh * SLOT3_EXPAND
    else:
        head_w, head_h = bw, bh
    crop_w = max(head_w, 1.5 * head_h) / HEAD_FILL
    crop_h = crop_w / 1.5
    cw = max(8, int(round(crop_w)))
    ch = max(6, int(round(crop_h)))
    iw, ih = image_size
    x0 = int(round(cx - cw / 2.0))
    y0 = int(round(cy - ch / 2.0))
    if cw <= iw:
        x0 = max(0, min(x0, iw - cw))
    else:
        x0 = int(round((iw - cw) / 2.0))
    if ch <= ih:
        y0 = max(0, min(y0, ih - ch))
    else:
        y0 = int(round((ih - ch) / 2.0))
    return x0, y0, x0 + cw, y0 + ch


def project_eye(
    eye_norm: tuple[float, float],
    box: tuple[int, int, int, int],
    mode: str,
    native_size: tuple[int, int],
) -> tuple[tuple[float, float], tuple[float, float]]:
    x0, y0, x1, y1 = box
    x = x0 + float(eye_norm[0]) * (x1 - x0)
    y = y0 + float(eye_norm[1]) * (y1 - y0)
    nw, nh = native_size
    if mode == "isp_fullres":
        return (x, y), (x * W / nw, y * H / nh)
    return (x * nw / W, y * nh / H), (x, y)


def box_384(
    box: tuple[int, int, int, int], mode: str, native_size: tuple[int, int]
) -> tuple[float, float, float, float]:
    x0, y0, x1, y1 = box
    nw, nh = native_size
    if mode == "isp_fullres":
        return (
            x0 * W / nw,
            y0 * H / nh,
            x1 * W / nw,
            y1 * H / nh,
        )
    return float(x0), float(y0), float(x1), float(y1)


# ---------------------------------------------------------------------------
# SimCC integer peak gate
# ---------------------------------------------------------------------------


def peak_stats(row: np.ndarray) -> tuple[int, int]:
    """Return (min curvature, min margin) in Q12 integer units over x/y."""
    values = []
    for start, bins in ((2, BINS_X), (2 + BINS_X, BINS_Y)):
        v = np.asarray(row[start : start + bins], dtype=np.int64)
        ix = int(np.argmax(v))
        top = int(v[ix])
        neighbours = []
        if ix > 0:
            neighbours.append(int(v[ix - 1]))
        if ix + 1 < bins:
            neighbours.append(int(v[ix + 1]))
        curvature = top - max(neighbours) if neighbours else top
        second = max(
            (int(v[j]) for j in range(bins) if abs(j - ix) > 1),
            default=top,
        )
        values.append((curvature, top - second))
    return min(value[0] for value in values), min(value[1] for value in values)


def peak_gate(row: np.ndarray) -> tuple[bool, dict]:
    curvature, margin = peak_stats(row)
    return (
        curvature >= PEAK_CURVATURE_Q12 and margin >= PEAK_MARGIN_Q12,
        {"curvature_q12": int(curvature), "margin_q12": int(margin)},
    )


# ---------------------------------------------------------------------------
# Host C batch inference
# ---------------------------------------------------------------------------


def build_host_batch() -> pathlib.Path:
    BUILD.mkdir(parents=True, exist_ok=True)
    binary = BUILD / "headzoom_batch"
    command = (
        f"cd {verify.q(verify.to_wsl(ENGINE))} && "
        f"{verify.q(verify.CLANG)} -std=c11 -O3 -Wall -Wextra -Werror "
        f"-I. test_batch.c z8ai_infer.c -o {verify.q(verify.to_wsl(binary))}"
    )
    result = verify.wsl(command)
    verify.require_ok(result, "cascade test_batch compile")
    if "warning:" in result.stderr.lower():
        raise RuntimeError(f"cascade test_batch warnings: {result.stderr}")
    log(f"Host C batch tool: {binary}")
    return binary


def run_host_batch(
    binary: pathlib.Path,
    crops: list[dict],
    *,
    bench_frames: int = 300,
) -> tuple[np.ndarray, dict]:
    raw = CASCADE / "_tmp_cascade_crops.raw"
    csv = CASCADE / "_tmp_cascade_crops.csv"
    raw.parent.mkdir(parents=True, exist_ok=True)
    with raw.open("wb") as handle:
        for crop in crops:
            handle.write(crop["image"].tobytes())
    command = (
        f"cd {verify.q(verify.to_wsl(BUILD))} && "
        f"{verify.q(verify.to_wsl(binary))} "
        f"{verify.q(verify.to_wsl(BIRD_MODEL))} "
        f"{verify.q(verify.to_wsl(raw))} {len(crops)} "
        f"{verify.q(verify.to_wsl(csv))} {bench_frames}"
    )
    result = verify.wsl(command, timeout=1800)
    try:
        if result.returncode != 0:
            raise RuntimeError(
                f"Host C batch failed rc={result.returncode}\n"
                f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
            )
        if "AddressSanitizer" in result.stderr or "runtime error:" in result.stderr:
            raise RuntimeError(f"Host C sanitizer output: {result.stderr}")
        data = np.loadtxt(csv, delimiter=",", skiprows=1)
        if data.ndim != 2 or data.shape != (len(crops), 1 + 82):
            raise RuntimeError(f"unexpected Host C CSV shape {data.shape}")
        outputs = data[:, 1:].astype(np.int32)
        timing = {}
        for line in result.stdout.splitlines():
            fields = {}
            for token in line.split():
                if "=" in token:
                    key, value = token.split("=", 1)
                    fields[key] = value
            if line.startswith("frames="):
                timing.update(
                    {
                        "frames": int(fields["frames"]),
                        "inference_ms": float(fields["inference_ms"]),
                        "ms_per_frame": float(fields["ms_per_frame"]),
                    }
                )
            elif line.startswith("bench_frames="):
                timing.update(
                    {
                        "bench_frames": int(fields["bench_frames"]),
                        "bench_ms_per_frame": float(fields["bench_ms_per_frame"]),
                    }
                )
        return outputs, timing
    finally:
        raw.unlink(missing_ok=True)
        csv.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Baseline detection verification
# ---------------------------------------------------------------------------


def load_detection_models(logger: logging.Logger):
    lib = ctypes.CDLL(str(BENCH / "_work" / "physcuda.dll"))
    lib.phys_matrix_accum.restype = ctypes.c_int
    lib.phys_matrix_accum.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 16 + [ctypes.c_void_p] * 3
    bodies = {}
    for key in B.MODELS:
        spec = B.MODEL_SPECS[key]
        body = B.load_reference_body(pathlib.Path(spec["path"]), spec["body_offset"])
        actual = B.sha256_bytes(body)
        if actual != spec["expected_body_sha256"]:
            raise RuntimeError(f"{key} body SHA mismatch")
        bodies[key] = body
    models = {key: B.CudaPhysicalStream(bodies[key], lib) for key in B.MODELS}
    consumer = Consumer()
    return models, consumer, {key: B.sha256_bytes(bodies[key]) for key in B.MODELS}


def baseline_verify(
    records: dict[str, dict[str, list]],
    baseline: dict,
) -> dict:
    positive_keys = [spec["key"] for spec in B.POSITIVE_ENVS]
    negative_key = next(spec["key"] for spec in B.ENV_SPECS if spec["kind"] == "negative")
    checks = []
    observed = {}
    for model in MODELS:
        positive = B.positive_metrics([records[key][model] for key in positive_keys])
        negative = B.negative_metrics([records[negative_key][model]])
        expected_pos = baseline["aggregate_positive"]["models"][model]
        expected_neg = baseline["aggregate_negative"]["metrics"][model]
        observed[model] = {"positive": positive, "negative": negative}
        for name, actual, expected in (
            ("eye_cam_pct", positive["eye_cam_pct"], expected_pos["eye_cam_pct"]),
            ("eye_raw_pct", positive["eye_raw_pct"], expected_pos["eye_raw_pct"]),
            ("clean_frame_pct", negative["clean_frame_pct"], expected_neg["clean_frame_pct"]),
            ("fp_total_boxes", negative["fp_total_boxes"], expected_neg["fp_total_boxes"]),
        ):
            ok = abs(float(actual) - float(expected)) <= 0.001
            checks.append(
                {
                    "model": model,
                    "metric": name,
                    "expected": expected,
                    "observed": actual,
                    "ok": bool(ok),
                }
            )
    if not all(check["ok"] for check in checks):
        raise RuntimeError(
            "baseline V2/V3 metrics do not match bench_v2_v3 JSON:\n"
            + json.dumps(checks, indent=2)
        )
    log(
        "baseline verified: "
        + " | ".join(
            f"{m} eye={observed[m]['positive']['eye_cam_pct']}% "
            f"clean={observed[m]['negative']['clean_frame_pct']}% "
            f"fp={observed[m]['negative']['fp_total_boxes']}"
            for m in MODELS
        )
    )
    return {"checks": checks, "observed": observed}


# ---------------------------------------------------------------------------
# Frame decisions
# ---------------------------------------------------------------------------


def _eye_records(records: Sequence) -> list:
    eyes = [
        r
        for r in records
        if int(r[5]) == 3 and int(r[4]) >= B.EYE_CAM_THR
    ]
    eyes.sort(key=lambda r: (-int(r[4]), -int(r[2]) * int(r[3]), int(r[0]), int(r[1])))
    return eyes


def _soft_eye(records: Sequence):
    soft = [
        r
        for r in records
        if int(r[5]) == 3 and 100 <= int(r[4]) < B.EYE_CAM_THR
    ]
    if not soft:
        return None
    return max(soft, key=lambda r: (int(r[4]), int(r[2]) * int(r[3]), -int(r[0]), -int(r[1])))


def _head(records: Sequence):
    heads = [r for r in records if int(r[5]) == 1 and int(r[4]) >= B.CAM_THR[1]]
    if not heads:
        return None
    return max(heads, key=lambda r: (int(r[4]), int(r[2]) * int(r[3]), -int(r[0]), -int(r[1])))


def _camera_records(records: Sequence) -> list:
    return [r for r in records if int(r[4]) >= B.CAM_THR[int(r[5])]]


def build_frame_state(
    records_by_env: dict[str, dict[str, list]],
    env_images_384: dict[str, list[np.ndarray]],
    negative_data: dict,
    branch_overlay: Image.Image,
    *,
    max_env: int | None = None,
) -> tuple[list[dict], dict, dict, dict]:
    """Build all unique BR ROIs and per-frame candidate decisions."""
    crops: list[dict] = []
    crop_index: dict[tuple, int] = {}
    states: dict[str, dict[str, dict[int, dict]]] = {
        model: {mode: {} for mode in MODES} for model in MODELS
    }
    envs = list(B.ENV_SPECS)
    if max_env is not None:
        envs = envs[:max_env]
    roi_seconds = 0.0
    global_frame = 0
    for spec in envs:
        key = spec["key"]
        env384 = [Image.fromarray(image, "RGB") for image in env_images_384[key]]
        fullres = build_fullres(spec, B_ENV_CACHE[key], negative_data, branch_overlay)
        for frame_index in range(len(env384)):
            records = {
                model: records_by_env[key][model][frame_index] for model in MODELS
            }
            for model in MODELS:
                recs = records[model]
                eyes = _eye_records(recs)
                head = _head(recs)
                soft = _soft_eye(recs)
                camera_records = _camera_records(recs)
                for mode in MODES:
                    image = env384[frame_index] if mode == "ipu_384x256" else Image.fromarray(fullres[frame_index], "RGB")
                    native_size = (image.width, image.height)
                    frame_state = {
                        "env": key,
                        "frame": frame_index,
                        "state_index": global_frame,
                        "model": model,
                        "mode": mode,
                        "baseline_eye": bool(eyes),
                        "raw_eye": _box_center(eyes[0]) if eyes else None,
                        "eye_crops": [],
                        "recover_crops": [],
                        "head_box_384": list(_box_from_record(head)) if head else None,
                        "soft_box_384": list(_box_from_record(soft)) if soft else None,
                        "camera_boxes": [
                            {
                                "slot": int(r[5]),
                                "score": int(r[4]),
                                "box": list(_box_from_record(r)),
                            }
                            for r in camera_records
                        ],
                    }

                    def add_crop(source_record, *, role: str, from_eye: bool, source_box=None):
                        nonlocal roi_seconds
                        t0 = time.perf_counter()
                        cx, cy, bw, bh = map_center_size(source_record, mode, native_size)
                        box = make_roi_box(
                            cx, cy, bw, bh,
                            from_eye=from_eye,
                            image_size=(image.width, image.height),
                        )
                        key_crop = (model, mode, key, frame_index, role, tuple(box))
                        if key_crop in crop_index:
                            return crop_index[key_crop]
                        crop_image, _padded = crop_resize(image, box, 96, 64)
                        array = np.asarray(crop_image, dtype=np.uint8)
                        _, eye384 = project_eye((0.5, 0.5), box, mode, native_size)
                        item = {
                            "crop_id": len(crops),
                            "image": array,
                            "model": model,
                            "mode": mode,
                            "env": key,
                            "frame": frame_index,
                            "role": role,
                            "from_eye": bool(from_eye),
                            "box_mode": [int(v) for v in box],
                            "box_384": list(box_384(box, mode, native_size)),
                            "native_size": list(native_size),
                            "source_box": list(_box_from_record(source_record)),
                            "eye_center_384": list(eye384),
                        }
                        crop_index[key_crop] = len(crops)
                        crops.append(item)
                        roi_seconds += time.perf_counter() - t0
                        return len(crops) - 1

                    for eye_record in eyes:
                        use_head = head is not None and B._linked(head, eye_record)
                        crop_id = add_crop(
                            head if use_head else eye_record,
                            role="eye",
                            from_eye=not use_head,
                            source_box=_box_from_record(eye_record),
                        )
                        frame_state["eye_crops"].append(
                            {
                                "crop_id": crop_id,
                                "eye_box_384": list(_box_from_record(eye_record)),
                                "head_box_384": list(_box_from_record(head)) if use_head else None,
                                "score": int(eye_record[4]),
                            }
                        )
                    if not eyes:
                        if head is not None:
                            crop_id = add_crop(head, role="recover_head", from_eye=False)
                            frame_state["recover_crops"].append(
                                {"crop_id": crop_id, "kind": "head", "box_384": list(_box_from_record(head)), "score": int(head[4])}
                            )
                        if soft is not None:
                            crop_id = add_crop(soft, role="recover_soft", from_eye=True)
                            frame_state["recover_crops"].append(
                                {"crop_id": crop_id, "kind": "soft", "box_384": list(_box_from_record(soft)), "score": int(soft[4])}
                            )
                    states[model][mode][global_frame] = frame_state
            global_frame += 1
        log(f"ROI built {key}: frames={len(env384)} crops_total={len(crops)}")
    return crops, states, {"roi_build_seconds": roi_seconds}, B_ENV_CACHE


# ---------------------------------------------------------------------------
# Policy evaluation
# ---------------------------------------------------------------------------


def crop_metrics(outputs: np.ndarray, crop_id: int) -> dict:
    row = outputs[crop_id]
    p_bird = float(sigmoid(row[0] / 4096.0))
    coords = decode_int(row[2 : 2 + BINS_X], row[2 + BINS_X : 2 + BINS_X + BINS_Y])[0]
    gate_ok, gate = peak_gate(row)
    return {
        "p_bird": p_bird,
        "eye_norm": [float(coords[0]), float(coords[1])],
        "peak_gate": bool(gate_ok),
        "peak": gate,
    }


def frame_policy(
    state: dict,
    outputs: np.ndarray,
    *,
    tau_veto: float,
    tau_recover: float,
) -> dict:
    eye_results = []
    for item in state["eye_crops"]:
        result = crop_metrics(outputs, item["crop_id"])
        result.update(item)
        eye_results.append(result)
    eye_results.sort(key=lambda item: (-item["p_bird"], item["crop_id"]))
    confirmed = [item for item in eye_results if item["p_bird"] >= tau_veto]
    primary = eye_results[0] if eye_results else None
    confirmed_primary = confirmed[0] if confirmed else None
    recover_results = []
    for item in state["recover_crops"]:
        result = crop_metrics(outputs, item["crop_id"])
        result.update(item)
        recover_results.append(result)
    recover_results.sort(key=lambda item: (-item["p_bird"], item["crop_id"]))
    recover_ok = [
        item
        for item in recover_results
        if item["p_bird"] >= tau_recover and item["peak_gate"]
    ]
    recover_primary = recover_ok[0] if recover_ok else None
    policy1 = confirmed_primary is not None
    policy2 = policy1 or recover_primary is not None
    vetoed_tp = bool(state["baseline_eye"] and not policy1)
    recovered = bool(not state["baseline_eye"] and policy2)
    return {
        "baseline_eye": bool(state["baseline_eye"]),
        "raw_eye": state["raw_eye"],
        "policy1": policy1,
        "policy2": policy2,
        "vetoed_tp": vetoed_tp,
        "recovered": recovered,
        "primary": primary,
        "confirmed_primary": confirmed_primary,
        "recover_primary": recover_primary,
        "eye_results": eye_results,
        "recover_results": recover_results,
    }


def aggregate_policy(
    states: dict[str, dict[str, dict[int, dict]]],
    outputs: np.ndarray,
    *,
    tau_veto: float,
    tau_recover: float,
) -> dict:
    result: dict[str, dict] = {}
    for model in MODELS:
        result[model] = {}
        for mode in MODES:
            positive = {}
            negative = {}
            all_decisions = {}
            for spec in B.ENV_SPECS:
                key = spec["key"]
                seq = []
                for frame_index in sorted(states[model][mode]):
                    if states[model][mode][frame_index]["env"] != key:
                        continue
                    decision = frame_policy(
                        states[model][mode][frame_index],
                        outputs,
                        tau_veto=tau_veto,
                        tau_recover=tau_recover,
                    )
                    seq.append((frame_index, decision))
                all_decisions[key] = seq
                if spec["kind"] == "positive":
                    baseline = sum(1 for _, d in seq if d["baseline_eye"])
                    p1 = sum(1 for _, d in seq if d["policy1"])
                    p2 = sum(1 for _, d in seq if d["policy2"])
                    vetoed = sum(1 for _, d in seq if d["vetoed_tp"])
                    recovered = sum(1 for _, d in seq if d["recovered"])
                    vetoed_list = []
                    recovered_list = []
                    for frame_index, decision in seq:
                        state = states[model][mode][frame_index]
                        if decision["vetoed_tp"]:
                            item = decision["primary"]
                            vetoed_list.append(
                                {
                                    "env": key,
                                    "frame": state["frame"],
                                    "model": model,
                                    "mode": mode,
                                    "p_bird": round(item["p_bird"], 6) if item else None,
                                    "eye_box_384": item["eye_box_384"] if item else None,
                                }
                            )
                        if decision["recovered"]:
                            item = decision["recover_primary"]
                            recovered_list.append(
                                {
                                    "env": key,
                                    "frame": state["frame"],
                                    "model": model,
                                    "mode": mode,
                                    "p_bird": round(item["p_bird"], 6) if item else None,
                                    "box_384": item["box_384"] if item else None,
                                }
                            )
                    positive[key] = {
                        "frames": len(seq),
                        "baseline_locks": baseline,
                        "baseline_eye_pct": pct(baseline, len(seq)),
                        "policy1_locks": p1,
                        "policy1_eye_pct": pct(p1, len(seq)),
                        "policy2_locks": p2,
                        "policy2_eye_pct": pct(p2, len(seq)),
                        "vetoed_true_positives": vetoed,
                        "recovered_eyes": recovered,
                        "recall_cost_pct": pct(vetoed, baseline),
                        "vetoed_list": vetoed_list,
                        "recovered_list": recovered_list,
                    }
                else:
                    baseline_clean = 0
                    baseline_fp = 0
                    baseline_eye_fp = 0
                    baseline_eye_fp_frames = 0
                    vetoed_eye = 0
                    survived_eye = 0
                    recovered_fp = 0
                    residual_camera_fp = 0
                    cascade_any_clean = 0
                    cascade_eye_clean = 0
                    eye_fp_list = []
                    camera_fp_list = []
                    slot3_fp_list = []
                    vetoed_fp_list = []
                    survived_fp_list = []
                    recovered_fp_list = []
                    # Recompute negative metrics from the stored state directly.
                    for frame_index in sorted(states[model][mode]):
                        state = states[model][mode][frame_index]
                        if state["env"] != key:
                            continue
                        decision = frame_policy(
                            state, outputs, tau_veto=tau_veto, tau_recover=tau_recover
                        )
                        camera = state["camera_boxes"]
                        baseline_fp += len(camera)
                        if camera:
                            baseline_any = False
                        else:
                            baseline_any = True
                        if baseline_any:
                            baseline_clean += 1
                        if state["baseline_eye"]:
                            baseline_eye_fp += len(decision["eye_results"])
                            baseline_eye_fp_frames += 1
                        vetoed_here = sum(
                            1 for item in decision["eye_results"] if item["p_bird"] < tau_veto
                        )
                        survived_here = sum(
                            1 for item in decision["eye_results"] if item["p_bird"] >= tau_veto
                        )
                        vetoed_eye += vetoed_here
                        survived_eye += survived_here
                        if decision["recovered"]:
                            recovered_fp += 1
                        residual = len(camera) - vetoed_here
                        residual_camera_fp += residual
                        if residual == 0:
                            cascade_any_clean += 1
                        eye_fp = survived_here + (1 if decision["recovered"] else 0)
                        if eye_fp == 0:
                            cascade_eye_clean += 1
                        else:
                            for item in decision["eye_results"]:
                                if item["p_bird"] >= tau_veto:
                                    eye_fp_list.append(
                                        {
                                            "env": key,
                                            "frame": state["frame"],
                                            "model": model,
                                            "mode": mode,
                                            "type": "survived_slot3",
                                            "p_bird": round(item["p_bird"], 6),
                                            "box_384": item["eye_box_384"],
                                        }
                                    )
                            if decision["recovered"]:
                                item = decision["recover_primary"]
                                eye_fp_list.append(
                                    {
                                        "env": key,
                                        "frame": state["frame"],
                                        "model": model,
                                        "mode": mode,
                                        "type": "recovered_new_fp",
                                        "p_bird": round(item["p_bird"], 6),
                                        "box_384": item["box_384"],
                                    }
                                )
                        # Exact FP inventory: every camera-threshold box, with
                        # BIRD_REFINE p/action for each slot3 eye FP.
                        for camera_entry in camera:
                            slot = int(camera_entry["slot"])
                            score = int(camera_entry["score"])
                            box = [float(v) for v in camera_entry["box"]]
                            fp_entry = {
                                "env": key,
                                "frame": state["frame"],
                                "model": model,
                                "mode": mode,
                                "slot": slot,
                                "score": score,
                                "box_384": box,
                                "action": "not_acted",
                                "p_bird": None,
                            }
                            if slot == 3 and score >= B.EYE_CAM_THR:
                                match = next(
                                    (
                                        item
                                        for item in decision["eye_results"]
                                        if abs(item["eye_box_384"][0] - box[0]) < 1e-6
                                        and abs(item["eye_box_384"][1] - box[1]) < 1e-6
                                        and abs(item["eye_box_384"][2] - box[2]) < 1e-6
                                    ),
                                    None,
                                )
                                if match is not None:
                                    fp_entry["p_bird"] = round(match["p_bird"], 6)
                                    fp_entry["action"] = (
                                        "vetoed"
                                        if match["p_bird"] < tau_veto
                                        else "survived"
                                    )
                                    slot3_fp_list.append(dict(fp_entry))
                                    if fp_entry["action"] == "vetoed":
                                        vetoed_fp_list.append(dict(fp_entry))
                                    else:
                                        survived_fp_list.append(dict(fp_entry))
                            camera_fp_list.append(fp_entry)
                        if decision["recovered"]:
                            item = decision["recover_primary"]
                            recovered_fp_list.append(
                                {
                                    "env": key,
                                    "frame": state["frame"],
                                    "model": model,
                                    "mode": mode,
                                    "slot": "recovered_eye",
                                    "score": None,
                                    "box_384": item["box_384"],
                                    "action": "recovered",
                                    "p_bird": round(item["p_bird"], 6),
                                }
                            )
                    negative[key] = {
                        "frames": len(seq),
                        "baseline_clean_frames": baseline_clean,
                        "baseline_clean_frame_pct": pct(baseline_clean, len(seq)),
                        "baseline_fp_boxes": baseline_fp,
                        "baseline_fp_per_img": round(baseline_fp / max(1, len(seq)), 4),
                        "baseline_slot3_fp_boxes": baseline_eye_fp,
                        "baseline_eye_fp_frames": baseline_eye_fp_frames,
                        "baseline_eye_clean_frames": len(seq) - baseline_eye_fp_frames,
                        "baseline_eye_clean_pct": pct(len(seq) - baseline_eye_fp_frames, len(seq)),
                        "slot3_vetoed": vetoed_eye,
                        "slot3_survived": survived_eye,
                        "recovered_new_fp": recovered_fp,
                        "residual_camera_fp_boxes": residual_camera_fp,
                        "residual_camera_fp_per_img": round(residual_camera_fp / max(1, len(seq)), 4),
                        "cascade_any_camera_clean_frames": cascade_any_clean,
                        "cascade_any_camera_clean_pct": pct(cascade_any_clean, len(seq)),
                        "cascade_eye_clean_frames": cascade_eye_clean,
                        "cascade_eye_clean_pct": pct(cascade_eye_clean, len(seq)),
                        "cascade_eye_fp_boxes": survived_eye + recovered_fp,
                        "cascade_eye_fp_per_img": round((survived_eye + recovered_fp) / max(1, len(seq)), 4),
                        "fp_list": eye_fp_list,
                        "camera_fp_list": camera_fp_list,
                        "slot3_fp_list": slot3_fp_list,
                        "vetoed_fp_list": vetoed_fp_list,
                        "survived_fp_list": survived_fp_list,
                        "recovered_fp_list": recovered_fp_list,
                    }
            pos_frames = sum(item["frames"] for item in positive.values())
            pos_baseline = sum(item["baseline_locks"] for item in positive.values())
            pos_p1 = sum(item["policy1_locks"] for item in positive.values())
            pos_p2 = sum(item["policy2_locks"] for item in positive.values())
            pos_veto = sum(item["vetoed_true_positives"] for item in positive.values())
            pos_rec = sum(item["recovered_eyes"] for item in positive.values())
            neg_frames = sum(item["frames"] for item in negative.values())
            neg_baseline_clean = sum(item["baseline_clean_frames"] for item in negative.values())
            neg_baseline_fp = sum(item["baseline_fp_boxes"] for item in negative.values())
            neg_baseline_slot3_fp = sum(item["baseline_slot3_fp_boxes"] for item in negative.values())
            neg_baseline_eye_fp_frames = sum(item["baseline_eye_fp_frames"] for item in negative.values())
            neg_any_clean = sum(item["cascade_any_camera_clean_frames"] for item in negative.values())
            neg_eye_clean = sum(item["cascade_eye_clean_frames"] for item in negative.values())
            neg_vetoed = sum(item["slot3_vetoed"] for item in negative.values())
            neg_survived = sum(item["slot3_survived"] for item in negative.values())
            neg_recovered_fp = sum(item["recovered_new_fp"] for item in negative.values())
            neg_residual = sum(item["residual_camera_fp_boxes"] for item in negative.values())
            pooled_positive = {
                "frames": pos_frames,
                "baseline_locks": pos_baseline,
                "baseline_eye_pct": pct(pos_baseline, pos_frames),
                "policy1_locks": pos_p1,
                "policy1_eye_pct": pct(pos_p1, pos_frames),
                "policy2_locks": pos_p2,
                "policy2_eye_pct": pct(pos_p2, pos_frames),
                "vetoed_true_positives": pos_veto,
                "recovered_eyes": pos_rec,
                "recall_cost_pct": pct(pos_veto, pos_baseline),
            }
            pooled_negative = {
                "frames": neg_frames,
                "baseline_clean_frames": neg_baseline_clean,
                "baseline_clean_frame_pct": pct(neg_baseline_clean, neg_frames),
                "baseline_fp_boxes": neg_baseline_fp,
                "baseline_fp_per_img": round(neg_baseline_fp / max(1, neg_frames), 4),
                "baseline_slot3_fp_boxes": neg_baseline_slot3_fp,
                "baseline_eye_fp_frames": neg_baseline_eye_fp_frames,
                "baseline_eye_clean_frames": neg_frames - neg_baseline_eye_fp_frames,
                "baseline_eye_clean_pct": pct(neg_frames - neg_baseline_eye_fp_frames, neg_frames),
                "slot3_vetoed": neg_vetoed,
                "slot3_survived": neg_survived,
                "recovered_new_fp": neg_recovered_fp,
                "residual_camera_fp_boxes": neg_residual,
                "residual_camera_fp_per_img": round(neg_residual / max(1, neg_frames), 4),
                "cascade_any_camera_clean_frames": neg_any_clean,
                "cascade_any_camera_clean_pct": pct(neg_any_clean, neg_frames),
                "cascade_eye_clean_frames": neg_eye_clean,
                "cascade_eye_clean_pct": pct(neg_eye_clean, neg_frames),
                "cascade_eye_fp_boxes": neg_survived + neg_recovered_fp,
                "cascade_eye_fp_per_img": round((neg_survived + neg_recovered_fp) / max(1, neg_frames), 4),
            }
            result[model][mode] = {
                "tau_veto": tau_veto,
                "tau_recover": tau_recover,
                "positive_per_env": positive,
                "positive_pooled": pooled_positive,
                "negative_per_env": negative,
                "negative_pooled": pooled_negative,
                "decisions": all_decisions,
            }
    return result


# ---------------------------------------------------------------------------
# Temporal jitter
# ---------------------------------------------------------------------------


def temporal_jitter(
    states: dict[str, dict[str, dict[int, dict]]],
    outputs: np.ndarray,
    *,
    tau_veto: float,
    tau_recover: float,
) -> dict:
    env_keys = ("1_clean_gull", "2_lowlight_gull", "8_flying_eagle", "9_ferry_scene")
    out = {}
    for model in MODELS:
        out[model] = {}
        for mode in MODES:
            by_env = {}
            for key in env_keys:
                seq = [
                    (index, states[model][mode][index])
                    for index in sorted(states[model][mode])
                    if states[model][mode][index]["env"] == key
                ]
                decisions = {
                    index: frame_policy(
                        state, outputs, tau_veto=tau_veto, tau_recover=tau_recover
                    )
                    for index, state in seq
                }
                baseline_centers = {
                    index: state["raw_eye"]
                    for index, state in seq
                    if state["baseline_eye"] and state["raw_eye"] is not None
                }
                p1_centers = {}
                p2_centers = {}
                for index, decision in decisions.items():
                    if decision["policy1"] and decision["confirmed_primary"] is not None:
                        item = decision["confirmed_primary"]
                        p1_centers[index] = _project_item(item)
                    if decision["policy2"]:
                        if decision["confirmed_primary"] is not None:
                            item = decision["confirmed_primary"]
                        else:
                            item = decision["recover_primary"]
                        if item is not None:
                            p2_centers[index] = _project_item(item)
                for label, centers in (("policy1", p1_centers), ("policy2", p2_centers)):
                    pairs = [
                        (index, index + 1)
                        for index in sorted(centers)
                        if index + 1 in centers
                    ]
                    jumps = [
                        math.hypot(centers[a][0] - centers[b][0], centers[a][1] - centers[b][1])
                        for a, b in pairs
                    ]
                    matched_pairs = [
                        (a, b)
                        for a, b in pairs
                        if a in baseline_centers and b in baseline_centers
                    ]
                    raw_jumps = [
                        math.hypot(
                            baseline_centers[a][0] - baseline_centers[b][0],
                            baseline_centers[a][1] - baseline_centers[b][1],
                        )
                        for a, b in matched_pairs
                    ]
                    refined_matched = [
                        math.hypot(centers[a][0] - centers[b][0], centers[a][1] - centers[b][1])
                        for a, b in matched_pairs
                    ]
                    by_env.setdefault(key, {})[label] = {
                        "pairs": len(pairs),
                        "median_px": median(jumps),
                        "p90_px": p90(jumps),
                        "matched_pairs": len(matched_pairs),
                        "raw_matched_median_px": median(raw_jumps),
                        "raw_matched_p90_px": p90(raw_jumps),
                        "refined_matched_median_px": median(refined_matched),
                        "refined_matched_p90_px": p90(refined_matched),
                    }
            out[model][mode] = by_env
    return out


def _project_item(item: dict) -> tuple[float, float]:
    # The crop item stores the eye center of the ROI itself; the true decoded
    # eye is added later by _attach_outputs.  This helper is replaced after
    # outputs are attached.
    return tuple(item.get("eye_384", (0.5, 0.5)))


# ---------------------------------------------------------------------------
# Chart / samples
# ---------------------------------------------------------------------------


def draw_cross(draw, x, y, color, radius=7, width=2):
    draw.line((x - radius, y, x + radius, y), fill="white", width=width + 3)
    draw.line((x, y - radius, x, y + radius), fill="white", width=width + 3)
    draw.line((x - radius, y, x + radius, y), fill=color, width=width)
    draw.line((x, y - radius, x, y + radius), fill=color, width=width)


def draw_box(draw, box, color, width=2, dashed=False):
    x0, y0, x1, y1 = box
    if not dashed:
        draw.rectangle([x0, y0, x1, y1], outline=color, width=width)
    else:
        # simple dashed rectangle
        def dash_line(a, b):
            (xa, ya), (xb, yb) = a, b
            length = math.hypot(xb - xa, yb - ya)
            n = max(1, int(length // 10))
            for i in range(n):
                t0 = i / n
                t1 = min(1.0, t0 + 0.55 / n)
                draw.line(
                    [
                        (xa + (xb - xa) * t0, ya + (yb - ya) * t0),
                        (xa + (xb - xa) * t1, ya + (yb - ya) * t1),
                    ],
                    fill=color,
                    width=width,
                )
        dash_line((x0, y0), (x1, y0))
        dash_line((x1, y0), (x1, y1))
        dash_line((x1, y1), (x0, y1))
        dash_line((x0, y1), (x0, y0))


def make_chart(baseline_obs: dict, policy: dict, path: pathlib.Path) -> None:
    envs = B.POSITIVE_ENVS
    labels = [spec["short"] for spec in envs] + ["HardNeg"]
    short = {
        "Clean": "Clean",
        "Low light": "Low",
        "Extreme": "Dark",
        "Blur": "Blur",
        "Branch": "Branch",
        "Backlit": "Backlit",
        "Small": "Small",
        "Eagle": "Eagle",
        "Ferry": "Ferry",
    }
    labels = [short.get(label, label) for label in labels]
    values = {model: [0.0] * len(labels) for model in ("v2", "v2_refine", "v3", "v3_refine")}
    for index, spec in enumerate(envs):
        key = spec["key"]
        values["v2"][index] = baseline_obs["v2"]["positive_per_env"][key]["eye_cam_pct"]
        values["v3"][index] = baseline_obs["v3"]["positive_per_env"][key]["eye_cam_pct"]
        values["v2_refine"][index] = policy["v2"]["isp_fullres"]["headline"]["positive_per_env"][key]["policy1_eye_pct"]
        values["v3_refine"][index] = policy["v3"]["isp_fullres"]["headline"]["positive_per_env"][key]["policy1_eye_pct"]
    # Hard-negative clean: any-camera clean after slot3 veto (comparison to baseline).
    values["v2"][-1] = baseline_obs["v2"]["negative"]["clean_frame_pct"]
    values["v3"][-1] = baseline_obs["v3"]["negative"]["clean_frame_pct"]
    values["v2_refine"][-1] = policy["v2"]["isp_fullres"]["headline"]["negative_pooled"]["cascade_any_camera_clean_pct"]
    values["v3_refine"][-1] = policy["v3"]["isp_fullres"]["headline"]["negative_pooled"]["cascade_any_camera_clean_pct"]

    width, height = 1800, 980
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    title_font = _font(24)
    label_font = _font(13)
    small_font = _font(11)
    draw.text((40, 20), "PCNNP744 V2/V3 + BIRD_REFINE headzoom cascade — Step 1C", fill=(20, 20, 20), font=title_font)
    draw.text(
        (40, 52),
        "Positive bars: eye-lock % (isp_fullres, tau_veto=0.35). HardNeg bar: any-camera clean frame % after slot3 veto (not eye-only).",
        fill=(80, 80, 80),
        font=small_font,
    )
    left, top, right, bottom = 90, 110, 1740, 820
    draw.line([left, top, left, bottom], fill=(40, 40, 40), width=2)
    draw.line([left, bottom, right, bottom], fill=(40, 40, 40), width=2)
    for y in range(0, 101, 10):
        yy = bottom - (bottom - top) * y / 100.0
        draw.line([left, yy, right, yy], fill=(225, 225, 225), width=1)
        draw.text((left - 40, yy - 7), str(y), fill=(60, 60, 60), font=small_font)
    group_w = (right - left) / len(labels)
    colors = {
        "v2": (107, 114, 128),
        "v2_refine": (245, 158, 11),
        "v3": (59, 130, 246),
        "v3_refine": (6, 182, 212),
    }
    bar_w = group_w * 0.17
    series = ("v2", "v2_refine", "v3", "v3_refine")
    for group_index, label in enumerate(labels):
        gx = left + group_w * group_index + group_w * 0.12
        for series_index, key in enumerate(series):
            value = max(0.0, min(100.0, float(values[key][group_index])))
            x = gx + series_index * bar_w * 1.08
            y0 = bottom - (bottom - top) * value / 100.0
            draw.rectangle([x, y0, x + bar_w, bottom], fill=colors[key])
            draw.text((x - 2, y0 - 16), f"{value:.0f}", fill=(40, 40, 40), font=small_font)
        draw.text((gx - 4, bottom + 10), label, fill=(40, 40, 40), font=label_font)
    draw.text((left, bottom + 40), "Environment / KPI", fill=(40, 40, 40), font=label_font)
    draw.text((20, top - 30), "%", fill=(40, 40, 40), font=label_font)
    legend_x = 960
    for index, key in enumerate(series):
        x = legend_x + index * 200
        draw.rectangle([x, 74, x + 18, 90], fill=colors[key])
        label = {"v2": "V2 alone", "v2_refine": "V2 + Refine", "v3": "V3 alone", "v3_refine": "V3 + Refine"}[key]
        draw.text((x + 24, 74), label, fill=(40, 40, 40), font=small_font)
    draw.text(
        (40, height - 50),
        "BIRD_REFINE = real Host C INT8 bird_refine_headzoom.z8ai + pure-integer parabolic SimCC decode. "
        "No FP32 substitution.",
        fill=(90, 90, 90),
        font=small_font,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path, format="PNG", optimize=True)


def _center_to_xyxy(box: Sequence[float]) -> tuple[float, float, float, float]:
    if len(box) == 4:
        cx, cy, w, h = (float(v) for v in box)
        return cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0
    return tuple(float(v) for v in box)


def _short_env(env_key: str) -> str:
    return {
        "1_clean_gull": "Clean gull",
        "2_lowlight_gull": "Low light",
        "3_extremedark_gull": "Extreme dark",
        "4_blur_gull": "Motion blur",
        "5_branch_gull": "Branches",
        "6_backlit_gull": "Backlit",
        "7_small_gull": "Small bird",
        "8_flying_eagle": "Flying eagle",
        "9_ferry_scene": "Ferry",
        "10_nonbird_neg": "Hard negative",
    }.get(env_key, env_key)


def make_samples(
    states: dict,
    headline: dict,
    crops: list[dict],
    outputs: np.ndarray,
    env_images_384: dict,
    path: pathlib.Path,
) -> dict:
    """Render the four-row honesty audit contact sheet."""
    selected = {"vetoed_fp": [], "refined": [], "recovered": [], "failures": []}

    def add_slot(row: str, state: dict, decision: dict, model: str, mode: str, item=None):
        env_key = state["env"]
        if len(selected[row]) >= 4:
            return
        image = Image.fromarray(env_images_384[env_key][state["frame"]], "RGB").copy()
        selected[row].append(
            {
                "image": image,
                "env": env_key,
                "frame": state["frame"],
                "model": model,
                "mode": mode,
                "decision": decision,
                "item": item,
            }
        )

    failure_candidates = []
    for model in MODELS:
        for env_key, seq in headline[model]["isp_fullres"]["decisions"].items():
            spec = B.ENV_BY_KEY[env_key]
            for global_index, decision in seq:
                state = states[model]["isp_fullres"][global_index]
                if spec["kind"] == "negative":
                    for item in decision["eye_results"]:
                        add_slot("vetoed_fp", state, decision, model, "isp_fullres", item)
                    if decision["recovered"]:
                        failure_candidates.append(
                            (3, env_key, state["frame"], state, decision, model, decision["recover_primary"])
                        )
                    for item in decision["eye_results"]:
                        if item["p_bird"] >= TAU_VETO:
                            failure_candidates.append(
                                (4, env_key, state["frame"], state, decision, model, item)
                            )
                else:
                    if decision["vetoed_tp"]:
                        priority = 0 if env_key == "6_backlit_gull" else 1 if env_key == "4_blur_gull" else 2
                        failure_candidates.append(
                            (priority, env_key, state["frame"], state, decision, model, decision["primary"])
                        )
                    if decision["policy1"] and len(selected["refined"]) < 4:
                        # favour different environments / both models
                        if not any(
                            existing["env"] == env_key
                            for existing in selected["refined"]
                        ):
                            add_slot("refined", state, decision, model, "isp_fullres", decision["confirmed_primary"])
                    if decision["recovered"]:
                        add_slot("recovered", state, decision, model, "isp_fullres", decision["recover_primary"])

    failure_candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    for _, _env, _frame, state, decision, model, item in failure_candidates:
        if len(selected["failures"]) >= 4:
            break
        add_slot("failures", state, decision, model, "isp_fullres", item)

    # The primary fullres mode has no vetoed hard-neg slot3 FP at tau=0.35;
    # expose the one V2 ipu-mode veto so row 1 still contains a real VETO case.
    for global_index, decision in headline["v2"]["ipu_384x256"]["decisions"].get("10_nonbird_neg", []):
        if not decision["baseline_eye"]:
            continue
        vetoed_item = next(
            (item for item in decision["eye_results"] if item["p_bird"] < TAU_VETO),
            None,
        )
        if vetoed_item is None:
            continue
        state = states["v2"]["ipu_384x256"][global_index]
        selected["vetoed_fp"].insert(
            0,
            {
                "image": Image.fromarray(env_images_384[state["env"]][state["frame"]], "RGB").copy(),
                "env": state["env"],
                "frame": state["frame"],
                "model": "v2",
                "mode": "ipu_384x256",
                "decision": decision,
                "item": vetoed_item,
            },
        )
        break

    # Fill refined with different model if one model supplied all.
    if len(selected["refined"]) < 4:
        for model in MODELS:
            for env_key, seq in headline[model]["isp_fullres"]["decisions"].items():
                if B.ENV_BY_KEY[env_key]["kind"] != "positive":
                    continue
                for global_index, decision in seq:
                    if decision["policy1"]:
                        add_slot("refined", states[model]["isp_fullres"][global_index], decision, model, "isp_fullres", decision["confirmed_primary"])

    # Edge cases if failures are fewer than four.
    if len(selected["failures"]) < 4:
        edge_candidates = []
        for model in MODELS:
            for env_key, seq in headline[model]["isp_fullres"]["decisions"].items():
                spec = B.ENV_BY_KEY[env_key]
                for global_index, decision in seq:
                    state = states[model]["isp_fullres"][global_index]
                    if spec["kind"] == "positive" and decision["baseline_eye"]:
                        item = decision["primary"]
                        if item is not None and abs(item["p_bird"] - TAU_VETO) < 0.08:
                            edge_candidates.append((abs(item["p_bird"] - TAU_VETO), state, decision, model, item))
                    if spec["kind"] == "negative" and decision["baseline_eye"]:
                        for item in decision["eye_results"]:
                            if abs(item["p_bird"] - TAU_VETO) < 0.08:
                                edge_candidates.append((abs(item["p_bird"] - TAU_VETO), state, decision, model, item))
        edge_candidates.sort(key=lambda item: item[0])
        for _, state, decision, model, item in edge_candidates:
            if len(selected["failures"]) >= 4:
                break
            add_slot("failures", state, decision, model, "isp_fullres", item)

    width, height = 1720, 1510
    canvas = Image.new("RGB", (width, height), (248, 249, 251))
    draw = ImageDraw.Draw(canvas)
    title_font = _font(24)
    body_font = _font(12)
    small = _font(11)
    row_font = _font(15)
    draw.text((24, 18), "Step 1C cascade honesty audit — PCNNP744 + BIRD_REFINE INT8", fill=(20, 20, 20), font=title_font)
    draw.text(
        (24, 50),
        "Host C INT8 bird_refine_headzoom.z8ai + pure-integer parabolic SimCC. "
        "Row 1 hard-neg FP audit (fullres: 0 vetoed/2 survived; left panel is V2 ipu vetoed); "
        "Row 2 refined; Row 3 recovered; Row 4 failures.",
        fill=(80, 80, 80),
        font=small,
    )
    row_titles = [
        ("HARD-NEGATIVE FP AUDIT — vetoed / survived (tau_veto=0.35)", (239, 68, 68)),
        ("SUB-PIXEL REFINED EYES — 744 orange center vs BIRD_REFINE cyan cross", (14, 116, 144)),
        ("HEAD-TO-EYE RECOVERED — 744 head/soft box vs recovered SimCC eye", (22, 163, 74)),
        ("FAILURES / EDGE CASES — false-negative veto or surviving hard-neg FP", (202, 138, 4)),
    ]
    col_w, row_h = 420, 335
    img_w, img_h = 384, 256
    for row_index, (row_title, color) in enumerate(row_titles):
        y = 92 + row_index * row_h
        draw.rectangle([16, y, width - 16, y + 24], fill=color)
        draw.text((24, y + 4), row_title, fill="white", font=row_font)
        entries = selected[
            ("vetoed_fp", "refined", "recovered", "failures")[row_index]
        ]
        for col in range(4):
            x = 18 + col * col_w
            panel_y = y + 32
            canvas.paste(Image.new("RGB", (img_w, img_h), (235, 235, 235)), (x, panel_y))
            if col >= len(entries):
                draw.text((x + 12, panel_y + 12), "— no case —", fill=(120, 120, 120), font=body_font)
                continue
            entry = entries[col]
            frame = entry["image"].resize((img_w, img_h), Image.Resampling.LANCZOS)
            frame_draw = ImageDraw.Draw(frame)
            decision = entry["decision"]
            item = entry["item"]
            env_key = entry["env"]
            model = entry["model"]
            if row_index == 0:
                if item is not None:
                    box = _center_to_xyxy(item["eye_box_384"])
                    vetoed = item["p_bird"] < TAU_VETO
                    draw_box(frame_draw, box, (239, 68, 68) if vetoed else (245, 158, 11), width=3)
                    draw.text(
                        (6, 6),
                        f"{'VETO' if vetoed else 'SURVIVED'}  p={item['p_bird']:.3f}",
                        fill=(255, 255, 255),
                        font=small,
                    )
                    crop = crops[item["crop_id"]]
                    inset = Image.fromarray(crop["image"], "RGB").resize((160, 107), Image.Resampling.LANCZOS)
                    ix, iy = img_w - 164, img_h - 111
                    frame.paste(inset, (ix, iy))
                    frame_draw.rectangle([ix - 1, iy - 1, ix + 160, iy + 107], outline=(239, 68, 68) if vetoed else (245, 158, 11), width=2)
                draw.text((6, 28), f"{_short_env(env_key)}  #{entry['frame']}  {model.upper()} [{entry['mode']}]", fill=(255, 255, 255), font=small)
                draw.text((6, 46), "744 slot3 red box / BR crop", fill=(255, 220, 220), font=small)
            elif row_index == 1:
                if item is not None:
                    box = _center_to_xyxy(item["eye_box_384"])
                    draw_box(frame_draw, box, (245, 158, 11), width=2)
                    cx, cy = item["eye_box_384"][0], item["eye_box_384"][1]
                    frame_draw.ellipse([cx - 3, cy - 3, cx + 3, cy + 3], fill=(245, 158, 11))
                    ex, ey = item["eye_384"]
                    draw_cross(frame_draw, ex, ey, (6, 182, 212), radius=8, width=3)
                    # ROI inset
                    crop = crops[item["crop_id"]]
                    inset = Image.fromarray(crop["image"], "RGB").resize((192, 128), Image.Resampling.LANCZOS)
                    ix, iy = img_w - 196, img_h - 132
                    frame.paste(inset, (ix, iy))
                    frame_draw.rectangle([ix - 1, iy - 1, ix + 192, iy + 128], outline=(6, 182, 212), width=2)
                    draw.text((6, 6), f"REFINED p={item['p_bird']:.3f}  sharp={item['peak']['margin_q12']}", fill=(255, 255, 255), font=small)
                draw.text((6, 28), f"{_short_env(env_key)}  #{entry['frame']}  {model.upper()}", fill=(255, 255, 255), font=small)
            elif row_index == 2:
                if item is not None:
                    box = _center_to_xyxy(item["box_384"])
                    draw_box(frame_draw, box, (22, 163, 74), width=3)
                    ex, ey = item["eye_384"]
                    draw_cross(frame_draw, ex, ey, (6, 182, 212), radius=8, width=3)
                    crop = crops[item["crop_id"]]
                    inset = Image.fromarray(crop["image"], "RGB").resize((160, 107), Image.Resampling.LANCZOS)
                    ix, iy = img_w - 164, img_h - 111
                    frame.paste(inset, (ix, iy))
                    frame_draw.rectangle([ix - 1, iy - 1, ix + 160, iy + 107], outline=(22, 163, 74), width=2)
                    draw.text((6, 6), f"RECOVER p={item['p_bird']:.3f}", fill=(255, 255, 255), font=small)
                draw.text((6, 28), f"{_short_env(env_key)}  #{entry['frame']}  {model.upper()}", fill=(255, 255, 255), font=small)
            else:
                action = "EDGE"
                box = None
                if item is not None:
                    if "eye_box_384" in item:
                        box = item["eye_box_384"]
                    elif "box_384" in item:
                        box = item["box_384"]
                if decision["vetoed_tp"]:
                    action = "FN VETO"
                elif decision["recovered"]:
                    action = "FP RECOVER"
                elif decision["baseline_eye"] and not decision["policy1"]:
                    action = "VETO"
                elif any(x["p_bird"] >= TAU_VETO for x in decision["eye_results"]):
                    action = "FP SURVIVED"
                if box is not None:
                    draw_box(frame_draw, _center_to_xyxy(box), (239, 68, 68), width=3)
                if item is not None and "crop_id" in item:
                    crop = crops[item["crop_id"]]
                    inset = Image.fromarray(crop["image"], "RGB").resize((160, 107), Image.Resampling.LANCZOS)
                    ix, iy = img_w - 164, img_h - 111
                    frame.paste(inset, (ix, iy))
                    frame_draw.rectangle([ix - 1, iy - 1, ix + 160, iy + 107], outline=(239, 68, 68), width=2)
                draw.text((6, 6), f"{action}  p={item['p_bird']:.3f}" if item else action, fill=(255, 255, 255), font=small)
                draw.text((6, 28), f"{_short_env(env_key)}  #{entry['frame']}  {model.upper()}", fill=(255, 255, 255), font=small)
            canvas.paste(frame, (x, panel_y))
            draw.rectangle([x, panel_y, x + img_w, panel_y + img_h], outline=(180, 180, 180), width=1)
            label = f"{model.upper()} · {_short_env(env_key)} · frame #{entry['frame']}"
            draw.text((x, panel_y + img_h + 4), label, fill=(35, 35, 35), font=body_font)
            if item is not None:
                draw.text(
                    (x, panel_y + img_h + 20),
                    f"p_bird={item['p_bird']:.3f}  eye=({item['eye_384'][0]:.1f},{item['eye_384'][1]:.1f})",
                    fill=(80, 80, 80),
                    font=small,
                )
    draw.text(
        (20, height - 24),
        "Hard-negative vetoes use fixed tau_veto=0.35; recovery uses tau_recover=0.65 + fixed integer peak gate. "
        "No per-environment tuning.",
        fill=(100, 100, 100),
        font=small,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path, format="PNG", optimize=True)
    return {
        "path": str(path),
        "counts": {key: len(value) for key, value in selected.items()},
        "vetoed_hardneg": [
            {"env": e["env"], "frame": e["frame"], "model": e["model"], "p_bird": e["item"]["p_bird"] if e["item"] else None}
            for e in selected["vetoed_fp"]
        ],
        "hardneg_fp_audit": [
            {
                "env": e["env"],
                "frame": e["frame"],
                "model": e["model"],
                "mode": e["mode"],
                "p_bird": e["item"]["p_bird"] if e["item"] else None,
                "action": (
                    "vetoed"
                    if e["item"] is not None and e["item"]["p_bird"] < TAU_VETO
                    else "survived"
                ),
            }
            for e in selected["vetoed_fp"]
        ],
        "recovered": [
            {"env": e["env"], "frame": e["frame"], "model": e["model"], "p_bird": e["item"]["p_bird"] if e["item"] else None}
            for e in selected["recovered"]
        ],
        "refined": [
            {"env": e["env"], "frame": e["frame"], "model": e["model"], "p_bird": e["item"]["p_bird"] if e["item"] else None}
            for e in selected["refined"]
        ],
    }


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def write_report(payload: dict, path: pathlib.Path) -> None:
    def f3(value) -> str:
        return "n/a" if value is None else f"{float(value):.3f}"

    lines = []
    add = lines.append
    add("# Step 1C — End-to-End PCNNP744 V2/V3 + BIRD_REFINE Head-Zoom Cascade")
    add("")
    add("## Headline (isp_fullres, Veto+Refine, tau_veto=0.35)")
    add("")
    add("| model | baseline eye | +Refine eye | +Recover eye | vetoed TP | recovered |")
    add("|---|---:|---:|---:|---:|---:|")
    for model in MODELS:
        p = payload["policies"][model]["isp_fullres"]["headline"]["positive_pooled"]
        add(
            f"| {model.upper()} | {p['baseline_eye_pct']}% | {p['policy1_eye_pct']}% | "
            f"{p['policy2_eye_pct']}% | {p['vetoed_true_positives']} | {p['recovered_eyes']} |"
        )
    add("")
    add("## Hard negatives (105 frames)")
    add("")
    add("| model | mode | baseline any-cam clean | slot3 vetoed | slot3 survived | recovered FP | cascade eye-clean | cascade any-cam clean | eye FP/img |")
    add("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for model in MODELS:
        for mode in MODES:
            n = payload["policies"][model][mode]["headline"]["negative_pooled"]
            add(
                f"| {model.upper()} | {mode} | {n['baseline_clean_frame_pct']}% | "
                f"{n['slot3_vetoed']} | {n['slot3_survived']} | {n['recovered_new_fp']} | "
                f"{n['cascade_eye_clean_pct']}% | {n['cascade_any_camera_clean_pct']}% | "
                f"{n['cascade_eye_fp_per_img']} |"
            )
    add("")
    add("## Per-environment eye lock (headline V2/V3, isp_fullres; ipu in JSON)")
    add("")
    add("| env | V2 alone | V2 Refine | V2 Recover | V3 alone | V3 Refine | V3 Recover |")
    add("|---|---:|---:|---:|---:|---:|---:|")
    for spec in B.POSITIVE_ENVS:
        key = spec["key"]
        row = []
        for model in MODELS:
            b = payload["policies"][model]["isp_fullres"]["headline"]["positive_per_env"][key]
            row.append((b["baseline_eye_pct"], b["policy1_eye_pct"], b["policy2_eye_pct"]))
        add(
            f"| {spec['short']} | {row[0][0]}% | {row[0][1]}% | {row[0][2]}% | "
            f"{row[1][0]}% | {row[1][1]}% | {row[1][2]}% |"
        )
    add("")
    add("## Recall cost by environment (headline V2/V3, isp_fullres)")
    add("")
    add("| env | V2 baseline | V2 Refine | V2 vetoed TP | V2 recovered | V3 baseline | V3 Refine | V3 vetoed TP | V3 recovered |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for spec in B.POSITIVE_ENVS:
        key = spec["key"]
        row = []
        for model in MODELS:
            p = payload["policies"][model]["isp_fullres"]["headline"]["positive_per_env"][key]
            row.append(p)
        add(
            f"| {spec['short']} | {row[0]['baseline_eye_pct']}% | {row[0]['policy1_eye_pct']}% | "
            f"{row[0]['vetoed_true_positives']} | {row[0]['recovered_eyes']} | "
            f"{row[1]['baseline_eye_pct']}% | {row[1]['policy1_eye_pct']}% | "
            f"{row[1]['vetoed_true_positives']} | {row[1]['recovered_eyes']} |"
        )
    add("")
    add("## Hard-negative exact FP inventory (headline isp_fullres)")
    add("")
    for model in MODELS:
        n = payload["policies"][model]["isp_fullres"]["headline"]["negative_per_env"]["10_nonbird_neg"]
        add(f"### {model.upper()}")
        add("")
        add(f"- baseline camera FP boxes: {n['baseline_fp_boxes']} ({n['baseline_fp_per_img']}/img)")
        add(f"- baseline eye-clean frames: {n['baseline_eye_clean_pct']}% (slot3 FP frames {n['baseline_eye_fp_frames']})")
        add(f"- slot3 eye FP boxes: {n['baseline_slot3_fp_boxes']}; vetoed {n['slot3_vetoed']}; survived {n['slot3_survived']}")
        add(f"- recovery new FPs: {n['recovered_new_fp']}")
        add(f"- cascade eye-clean frames: {n['cascade_eye_clean_pct']}%")
        add(f"- cascade eye FP boxes: {n['cascade_eye_fp_boxes']}; residual camera boxes: {n['residual_camera_fp_boxes']} ({n['residual_camera_fp_per_img']}/img)")
        if n.get("vetoed_fp_list"):
            add("- vetoed slot3 FPs: " + "; ".join(
                f"frame {x['frame']} p={x['p_bird']:.3f}" for x in n["vetoed_fp_list"]
            ))
        else:
            add("- vetoed slot3 FPs: **none at tau_veto=0.35**")
        if n.get("survived_fp_list"):
            add("- survived slot3 FPs: " + "; ".join(
                f"frame {x['frame']} p={x['p_bird']:.3f}" for x in n["survived_fp_list"]
            ))
        else:
            add("- survived slot3 FPs: none")
        if n.get("recovered_fp_list"):
            add("- recovery new FPs: " + "; ".join(
                f"frame {x['frame']} p={x['p_bird']:.3f}" for x in n["recovered_fp_list"]
            ))
        else:
            add("- recovery new FPs: none")
        add("")
    add("## Key finding")
    add("")
    add(
        "The BIRD_REFINE binary head classifier is a strong standalone head detector, but a **hard veto** on PCNNP744 eye detections is not safe on this suite: "
        "**backlit** loses 60/60 V2 eye locks and **motion-blur** loses 25/57, while recovery recovers only 20 and 0 respectively. "
        "On the primary isp_fullres mode, no V2/V3 hard-negative slot3 FP is vetoed at tau=0.35 (the V2 ipu mode vetoes one), so the veto hurt recall without improving primary hard-negative precision. "
        "This is a real domain-gap finding, not a threshold-only artifact: tau=0.20 still loses 66/281 V2 eye locks and still vetoes 0 hard-neg slot3 FPs on the primary fullres mode."
    )
    add("")
    add("## Temporal eye jitter (384x256 px, consecutive locked frames)")
    add("")
    add("`matched_pairs` are frames where both the raw PCNNP eye and the BIRD_REFINE-refined eye are locked; the raw/refined columns use that same pair set.")
    add("")
    add("| model | mode | env | pairs | raw median | refined median | raw p90 | refined p90 |")
    add("|---|---|---|---:|---:|---:|---:|---:|")
    for model in MODELS:
        for mode in MODES:
            for env_key, item in payload["temporal_jitter"][model][mode].items():
                p = item["policy1"]
                add(
                    f"| {model.upper()} | {mode} | {env_key} | {p['matched_pairs']} | "
                    f"{f3(p['raw_matched_median_px'])} | {f3(p['refined_matched_median_px'])} | "
                    f"{f3(p['raw_matched_p90_px'])} | {f3(p['refined_matched_p90_px'])} |"
                )
    add("")
    add("## Runtime")
    add("")
    add("| item | value |")
    add("|---|---:|")
    add(f"| Host C BR per-crop ms | {payload['runtime']['host_c']['bench_ms_per_frame']:.4f} |")
    for model in MODELS:
        for mode in MODES:
            r = payload["runtime"]["models"][model][mode]
            add(f"| {model.upper()} {mode} ROI crops/frame mean / p95 | {r['crops_per_frame_mean']:.3f} / {r['crops_per_frame_p95']:.3f} |")
            add(f"| {model.upper()} {mode} added Host C ms/frame | {r['added_ms_per_frame']:.4f} |")
    add("")
    add("## Integrity / baseline parity")
    add("")
    add(f"- Baseline V2/V3 verification: **{payload['baseline_verification']['passed']}**")
    add(f"- V2 eye_cam: {payload['baseline_verification']['checks'][0]['observed']} (expected {payload['baseline_verification']['checks'][0]['expected']})")
    add(f"- V2 clean: {payload['baseline_verification']['checks'][2]['observed']} (expected {payload['baseline_verification']['checks'][2]['expected']})")
    add(f"- Four-engine parity inherited from Gate 1B; this benchmark uses the real Host C INT8 model.")
    add("")
    add("## Caveats")
    add("")
    add("- Camera frames have no ground-truth eye coordinate; eye-lock rate is the established benchmark proxy, and the visual sheet is the honesty audit.")
    add("- The `isp_fullres` motion-blur environment uses the native-size upscale of the exact 384x256 9 px-blurred frame: the PSF removes native detail, so this is the faithful full-res source.")
    add("- Low-light, branch, backlit, small-paste and negative full-res frames are rebuilt at native resolution; backlit uses a resolution-scaled implementation of the benchmark's exact haze/bloom/sun formula. The 384x256 IPU mode uses the benchmark frame byte-for-byte.")
    add("- The camera slot-1 box is used directly as the head box; when it is not linked to a slot-3 eye, a 4x slot-3 expansion is used. A body-like slot-1 box can therefore make a valid eye crop harder.")
    add("- Thresholds are fixed (tau_veto=0.35, tau_recover=0.65) and swept; no per-environment tuning.")
    add("- Hard-negative 'any-camera clean' is the benchmark-comparable metric; 'eye-clean' is the cascade output KPI.")
    add("- **Gate 1C conclusion:** the veto policy is not production-safe on backlit/motion-blur without a BIRD_REFINE domain adaptation or a scene-quality-aware abstention rule. The recovery policy adds real eyes but does not offset the veto recall cost.")
    add("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--max-env", type=int, default=None)
    args = parser.parse_args(argv)
    CASCADE.mkdir(parents=True, exist_ok=True)
    BUILD.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="[bench] %(message)s")
    logger = logging.getLogger("cascade")
    start_all = time.perf_counter()

    if not BIRD_MODEL.is_file():
        raise FileNotFoundError(BIRD_MODEL)
    bird_bytes = BIRD_MODEL.stat().st_size
    bird_sha = sha256_file(BIRD_MODEL)
    if bird_bytes != 84472:
        raise RuntimeError(f"unexpected BIRD_REFINE size {bird_bytes}")
    baseline = json.loads(BASELINE_JSON.read_text(encoding="utf-8"))

    models, consumer, body_shas = load_detection_models(logger)
    source_info = B.inspect_source_directory(logger)
    negative_data = B.build_negative_dataset(logger)
    branch_overlay = B.make_branch_overlay()
    env_cache = {}
    for spec in B.ENV_SPECS:
        env_cache[spec["key"]] = B.build_environment_images(
            spec, negative_data, branch_overlay, logger
        )
    for spec in B.ENV_SPECS:
        key = spec["key"]
        expected = baseline["environments"][key]["sequence_sha256"]
        actual = env_cache[key]["sequence_sha256"]
        if expected != actual:
            raise RuntimeError(f"environment sequence hash mismatch {key}: {actual} != {expected}")
    frames = sum(len(env_cache[spec["key"]]["images"]) for spec in B.ENV_SPECS)
    positive_frames = sum(
        len(env_cache[spec["key"]]["images"]) for spec in B.ENV_SPECS if spec["kind"] == "positive"
    )
    negative_frames = frames - positive_frames
    if (positive_frames, negative_frames, frames) != (540, 105, 645):
        raise RuntimeError(f"unexpected frame counts {positive_frames}/{negative_frames}/{frames}")
    log(f"environments verified: {frames} frames = {positive_frames} positive + {negative_frames} negative")

    records_by_env = {}
    detection_timing = {}
    for spec in B.ENV_SPECS:
        key = spec["key"]
        records, timing = B.run_environment_benchmark(
            models, consumer, env_cache[key]["images"], key, logger
        )
        records_by_env[key] = records
        detection_timing[key] = timing
    baseline_check = baseline_verify(records_by_env, baseline)
    if args.baseline_only:
        payload = {
            "baseline_verification": {"passed": True, **baseline_check},
            "frames": frames,
            "positive_frames": positive_frames,
            "negative_frames": negative_frames,
            "detection_timing": detection_timing,
            "model_body_sha256": body_shas,
            "bird_model_sha256": bird_sha,
            "bird_model_bytes": bird_bytes,
        }
        OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        log(f"baseline-only wrote {OUT_JSON}")
        return 0

    global B_ENV_CACHE
    B_ENV_CACHE = env_cache
    env_images_384 = {key: env_cache[key]["images"] for key in env_cache}
    crops, states, build_info, _ = build_frame_state(
        records_by_env,
        env_images_384,
        negative_data,
        branch_overlay,
        max_env=args.max_env,
    )
    host_binary = build_host_batch()
    outputs, host_timing = run_host_batch(host_binary, crops)
    log(f"Host C batch: {len(crops)} crops, {host_timing}")

    # Attach decoded sub-pixel eyes and peak metrics to every crop.
    for crop in crops:
        row = outputs[crop["crop_id"]]
        p = float(sigmoid(row[0] / 4096.0))
        coords = decode_int(
            row[2 : 2 + BINS_X],
            row[2 + BINS_X : 2 + BINS_X + BINS_Y],
        )[0]
        gate_ok, gate = peak_gate(row)
        eye_full, eye_384 = project_eye(
            (float(coords[0]), float(coords[1])),
            tuple(crop["box_mode"]),
            crop["mode"],
            tuple(crop["native_size"]),
        )
        crop.update(
            {
                "p_bird": p,
                "eye_norm": [float(coords[0]), float(coords[1])],
                "eye_full": [float(eye_full[0]), float(eye_full[1])],
                "eye_384": [float(eye_384[0]), float(eye_384[1])],
                "peak_gate": bool(gate_ok),
                "peak": gate,
            }
        )
    for model in MODELS:
        for mode in MODES:
            for frame_state in states[model][mode].values():
                for item in frame_state["eye_crops"] + frame_state["recover_crops"]:
                    crop = crops[item["crop_id"]]
                    item["eye_384"] = crop["eye_384"]
                    item["p_bird"] = crop["p_bird"]
                    item["peak"] = crop["peak"]
                    item["peak_gate"] = crop["peak_gate"]

    policies = {}
    for model in MODELS:
        policies[model] = {}
        for mode in MODES:
            sweep = {}
            headline = None
            for tau_veto in TAU_VETO_GRID:
                for tau_recover in TAU_RECOVER_GRID:
                    agg = aggregate_policy(
                        states, outputs, tau_veto=tau_veto, tau_recover=tau_recover
                    )
                    item = agg[model][mode]
                    key = f"{tau_veto:.2f}/{tau_recover:.2f}"
                    sweep[key] = {
                        "tau_veto": tau_veto,
                        "tau_recover": tau_recover,
                        "positive_pooled": item["positive_pooled"],
                        "negative_pooled": item["negative_pooled"],
                    }
                    if abs(tau_veto - TAU_VETO) < 1e-9 and abs(tau_recover - TAU_RECOVER) < 1e-9:
                        headline = item
            if headline is None:
                raise RuntimeError("headline policy missing")
            policies[model][mode] = {"headline": headline, "sweep": sweep}

    # Build a headline aggregate with decisions for jitter/samples.
    headline_agg = aggregate_policy(
        states, outputs, tau_veto=TAU_VETO, tau_recover=TAU_RECOVER
    )
    jitter = _temporal_jitter_fixed(
        states, outputs, tau_veto=TAU_VETO, tau_recover=TAU_RECOVER
    )

    # Runtime / crop counts.
    runtime = {"host_c": host_timing, "models": {}}
    for model in MODELS:
        runtime["models"][model] = {}
        for mode in MODES:
            per_frame = []
            for frame_state in states[model][mode].values():
                per_frame.append(len(frame_state["eye_crops"]) + len(frame_state["recover_crops"]))
            arr = np.asarray(per_frame, dtype=np.float64)
            runtime["models"][model][mode] = {
                "frames": int(arr.size),
                "crops_total": int(arr.sum()),
                "crops_per_frame_mean": float(arr.mean()),
                "crops_per_frame_p95": float(np.percentile(arr, 95)),
                "eye_crops": int(sum(len(s["eye_crops"]) for s in states[model][mode].values())),
                "recover_crops": int(sum(len(s["recover_crops"]) for s in states[model][mode].values())),
                "added_ms_per_frame": float(arr.mean()) * float(host_timing.get("bench_ms_per_frame", 0.0)),
            }

    # Failure lists for the headline policies.
    failures = []
    for model in MODELS:
        for env_key, seq in headline_agg[model]["isp_fullres"]["decisions"].items():
            spec = B.ENV_BY_KEY[env_key]
            for frame_index, decision in seq:
                state = states[model]["isp_fullres"][frame_index]
                if spec["kind"] == "positive" and decision["vetoed_tp"]:
                    item = decision["primary"]
                    failures.append(
                        {
                            "type": "false_negative_veto",
                            "env": env_key,
                            "frame": state["frame"],
                            "global_index": frame_index,
                            "model": model,
                            "mode": "isp_fullres",
                            "p_bird": round(item["p_bird"], 6) if item else None,
                            "eye_box_384": item["eye_box_384"] if item else None,
                        }
                    )
                if spec["kind"] == "negative":
                    if decision["recovered"]:
                        item = decision["recover_primary"]
                        failures.append(
                            {
                                "type": "recovered_new_fp",
                                "env": env_key,
                                "frame": state["frame"],
                                "global_index": frame_index,
                                "model": model,
                                "mode": "isp_fullres",
                                "p_bird": round(item["p_bird"], 6) if item else None,
                                "box_384": item["box_384"] if item else None,
                            }
                        )
                    for item in decision["eye_results"]:
                        if item["p_bird"] >= TAU_VETO:
                            failures.append(
                                {
                                    "type": "survived_hardneg_fp",
                                    "env": env_key,
                                    "frame": state["frame"],
                                    "global_index": frame_index,
                                    "model": model,
                                    "mode": "isp_fullres",
                                    "p_bird": round(item["p_bird"], 6),
                                    "box_384": item["eye_box_384"],
                                }
                            )

    chart = OUT_CHART
    make_chart(
        {
            "v2": {
                "positive_per_env": {
                    spec["key"]: {
                        "eye_cam_pct": B.positive_metrics([records_by_env[spec["key"]]["v2"]])["eye_cam_pct"]
                    }
                    for spec in B.POSITIVE_ENVS
                },
                "negative": B.negative_metrics([records_by_env["10_nonbird_neg"]["v2"]]),
            },
            "v3": {
                "positive_per_env": {
                    spec["key"]: {
                        "eye_cam_pct": B.positive_metrics([records_by_env[spec["key"]]["v3"]])["eye_cam_pct"]
                    }
                    for spec in B.POSITIVE_ENVS
                },
                "negative": B.negative_metrics([records_by_env["10_nonbird_neg"]["v3"]]),
            },
        },
        policies,
        chart,
    )
    samples = make_samples(
        states,
        headline_agg,
        crops,
        outputs,
        env_images_384,
        OUT_SAMPLES,
    )

    payload = {
        "meta": {
            "stage": "Step 1C",
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "frames": frames,
            "positive_frames": positive_frames,
            "negative_frames": negative_frames,
            "modes": list(MODES),
            "models": list(MODELS),
            "tau_veto_grid": list(TAU_VETO_GRID),
            "tau_veto_headline": TAU_VETO,
            "tau_recover_grid": list(TAU_RECOVER_GRID),
            "tau_recover_headline": TAU_RECOVER,
            "head_fill": HEAD_FILL,
            "slot3_expand": SLOT3_EXPAND,
            "peak_gate": {
                "min_curvature_q12": PEAK_CURVATURE_Q12,
                "min_margin_q12": PEAK_MARGIN_Q12,
            },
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
        "detection_timing": detection_timing,
        "model_body_sha256": body_shas,
        "bird_model": {
            "path": str(BIRD_MODEL),
            "bytes": bird_bytes,
            "sha256": bird_sha,
            "out_dim": 82,
            "decode": "pure-integer 3-tap parabolic SimCC",
        },
        "roi_build": build_info,
        "policies": policies,
        "temporal_jitter": jitter,
        "runtime": runtime,
        "failures": failures,
        "samples": samples,
        "artifacts": {
            "json": str(OUT_JSON),
            "report": str(OUT_MD),
            "chart": str(OUT_CHART),
            "samples": str(OUT_SAMPLES),
        },
        "eval_wall_s": time.perf_counter() - start_all,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_report(payload, OUT_MD)
    log(f"wrote {OUT_JSON}, {OUT_MD}, {OUT_CHART}, {OUT_SAMPLES}")
    log(f"stage 1C complete in {payload['eval_wall_s']:.1f}s")
    return 0


def _temporal_jitter_fixed(
    states: dict, outputs: np.ndarray, *, tau_veto: float, tau_recover: float
) -> dict:
    env_keys = ("1_clean_gull", "2_lowlight_gull", "8_flying_eagle", "9_ferry_scene")
    out = {}
    for model in MODELS:
        out[model] = {}
        for mode in MODES:
            by_env = {}
            for key in env_keys:
                seq = [
                    (index, states[model][mode][index])
                    for index in sorted(states[model][mode])
                    if states[model][mode][index]["env"] == key
                ]
                decisions = {
                    index: frame_policy(
                        state, outputs, tau_veto=tau_veto, tau_recover=tau_recover
                    )
                    for index, state in seq
                }
                baseline = {index: state["raw_eye"] for index, state in seq if state["baseline_eye"] and state["raw_eye"] is not None}
                p1 = {}
                p2 = {}
                for index, decision in decisions.items():
                    if decision["policy1"] and decision["confirmed_primary"] is not None:
                        item = decision["confirmed_primary"]
                        p1[index] = tuple(item["eye_384"])
                    if decision["policy2"]:
                        item = decision["confirmed_primary"] or decision["recover_primary"]
                        if item is not None:
                            p2[index] = tuple(item["eye_384"])
                for label, centers in (("policy1", p1), ("policy2", p2)):
                    pairs = [(a, a + 1) for a in sorted(centers) if a + 1 in centers]
                    jumps = [math.hypot(centers[a][0] - centers[b][0], centers[a][1] - centers[b][1]) for a, b in pairs]
                    matched = [(a, b) for a, b in pairs if a in baseline and b in baseline]
                    raw = [math.hypot(baseline[a][0] - baseline[b][0], baseline[a][1] - baseline[b][1]) for a, b in matched]
                    refined = [math.hypot(centers[a][0] - centers[b][0], centers[a][1] - centers[b][1]) for a, b in matched]
                    by_env.setdefault(key, {})[label] = {
                        "pairs": len(pairs),
                        "median_px": median(jumps),
                        "p90_px": p90(jumps),
                        "matched_pairs": len(matched),
                        "raw_matched_median_px": median(raw),
                        "raw_matched_p90_px": p90(raw),
                        "refined_matched_median_px": median(refined),
                        "refined_matched_p90_px": p90(refined),
                    }
            out[model][mode] = by_env
    return out


def _crop_for_item(states, model, mode, env_key, frame_index, crop_id):
    # Crops are attached to the global list; this lookup is only for held
    # samples and is replaced by a direct index in the final payload builder.
    return {"eye_384": (0.5, 0.5)}


def _make_samples(*args, **kwargs):
    return {}


# B_ENV_CACHE is populated in main for the frame-state builder.
B_ENV_CACHE: dict = {}


if __name__ == "__main__":
    raise SystemExit(main())
