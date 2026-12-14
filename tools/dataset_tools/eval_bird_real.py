#!/usr/bin/env python3
"""Evaluate the real BIRD_REFINE model (FP32 + exported INT8 .z8ai).

Steps
-----
1. Load ``bird_refine_real.pt`` and run the folded FP32 model over the
   official test manifest (5,794 bird positives + 3,800 hard negatives).
2. Materialise the same test ROIs as one raw NHWC corpus and run the real
   exported ``.z8ai`` through the Host C engine in one batch process.
3. Compute classification / eye-localisation / quantisation metrics.
4. Re-run the four-engine parity checks (Python vs Host C ASan+UBSan,
   AArch64 scalar and AArch64 NEON under qemu).
5. Render ``preview_bird_real_preds.png`` from the actual INT8 outputs.

Run from the repository root::

    python selftrain/tools/eval_bird_real.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import random
import re
import sys
import time
from typing import Sequence

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader

ROOT = pathlib.Path(__file__).resolve().parents[2]
SELFTRAIN = ROOT / "selftrain"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from selftrain.format.z8ai_format import (  # noqa: E402
    HEADER_SIZE,
    LAYER_SIZE,
    crc32,
    infer_z8ai_ref,
    unpack_z8ai,
)
from selftrain.train.bird_metrics import (  # noqa: E402
    sigmoid,
    summarize_outputs,
)
from selftrain.train.export_z8ai import _load_checkpoint  # noqa: E402
from selftrain.train.models import MODEL_SPECS  # noqa: E402
from selftrain.train.real_datasets import BirdRefineDataset, DATASETS  # noqa: E402
from selftrain.train.train_bird import _collect_outputs  # noqa: E402
import selftrain.run_verify as verify  # noqa: E402

try:
    RESAMPLE = Image.Resampling.BILINEAR
except AttributeError:  # pragma: no cover
    RESAMPLE = Image.BILINEAR

ARTIFACTS = SELFTRAIN / "artifacts"
BUILD = ARTIFACTS / "build"
ENGINE = SELFTRAIN / "c_engine"


def _font(size: int = 12):
    for candidate in (
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
        "arial.ttf",
        "DejaVuSans.ttf",
    ):
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _draw_cross(draw: ImageDraw.ImageDraw, x: float, y: float, colour: str, radius: int = 5) -> None:
    draw.line((x - radius, y, x + radius, y), fill=colour, width=2)
    draw.line((x, y - radius, x, y + radius), fill=colour, width=2)


def _build_batch_evaluator() -> pathlib.Path:
    binary = BUILD / "test_batch"
    engine = verify.to_wsl(ENGINE)
    out = verify.to_wsl(binary)
    command = (
        f"cd {verify.q(engine)} && {verify.q(verify.CLANG)} -std=c11 -O3 "
        f"-Wall -Wextra -Werror -I. test_batch.c z8ai_infer.c -o {verify.q(out)}"
    )
    result = verify.wsl(command)
    verify.require_ok(result, "test_batch compile")
    if re.search(r"\bwarning:", result.stderr, re.IGNORECASE):
        raise RuntimeError("test_batch emitted warnings")
    print(f"[eval] built {binary}")
    return binary


def _materialise_test_corpus(dataset: BirdRefineDataset, output: pathlib.Path) -> tuple[dict, np.ndarray]:
    labels = []
    targets = []
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as handle:
        for row in dataset.rows:
            with Image.open(DATASETS / row["image"]) as image:
                array = np.asarray(image.convert("RGB"), dtype=np.uint8)
            if array.shape != (64, 96, 3):
                raise RuntimeError(f"unexpected test ROI shape {array.shape}: {row['image']}")
            handle.write(array.tobytes())
            if int(row["label"]) == 1:
                visible = float(row.get("eye_visible", 0))
                eye = row.get("eye_mid", [0.5, 0.5])
                labels.append(1.0)
                targets.append([1.0, visible, float(eye[0]), float(eye[1])])
            else:
                labels.append(0.0)
                targets.append([0.0, 0.0, 0.5, 0.5])
    return (
        {
            "frames": len(dataset.rows),
            "input_bytes": 96 * 64 * 3,
            "raw": str(output),
        },
        np.asarray(targets, dtype=np.float64),
    )


def _run_batch_evaluator(
    binary: pathlib.Path,
    model_path: pathlib.Path,
    raw_path: pathlib.Path,
    frame_count: int,
    csv_path: pathlib.Path,
    bench_frames: int = 200,
) -> tuple[np.ndarray, dict]:
    command = (
        f"cd {verify.q(verify.to_wsl(BUILD))} && "
        f"{verify.q(verify.to_wsl(binary))} "
        f"{verify.q(verify.to_wsl(model_path))} "
        f"{verify.q(verify.to_wsl(raw_path))} {frame_count} "
        f"{verify.q(verify.to_wsl(csv_path))} {bench_frames}"
    )
    start = time.perf_counter()
    result = verify.wsl(command, timeout=600)
    wall = time.perf_counter() - start
    if result.returncode != 0:
        raise RuntimeError(
            f"batch evaluator failed rc={result.returncode}\n"
            f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )
    if "AddressSanitizer" in result.stderr or "runtime error:" in result.stderr:
        raise RuntimeError(f"batch evaluator sanitizer output: {result.stderr}")
    data = np.loadtxt(csv_path, delimiter=",", skiprows=1)
    if data.ndim != 2 or data.shape[0] != frame_count or data.shape[1] != 5:
        raise RuntimeError(f"unexpected INT8 CSV shape {data.shape}")
    indices = data[:, 0].astype(np.int64)
    if not np.array_equal(indices, np.arange(frame_count)):
        raise RuntimeError("INT8 CSV frame order mismatch")
    outputs = data[:, 1:].astype(np.int32)
    metrics = {"wall_s": wall}
    for line in result.stdout.splitlines():
        line = line.strip()
        if line.startswith("frames="):
            fields = dict(token.split("=", 1) for token in line.split())
            metrics.update(
                {
                    "frames": int(fields["frames"]),
                    "inference_ms": float(fields["inference_ms"]),
                    "ms_per_frame": float(fields["ms_per_frame"]),
                }
            )
        elif line.startswith("bench_frames="):
            fields = dict(token.split("=", 1) for token in line.split())
            metrics.update(
                {
                    "bench_frames": int(fields["bench_frames"]),
                    "bench_ms_per_frame": float(fields["bench_ms_per_frame"]),
                }
            )
    return outputs, metrics


def _load_history(checkpoint: pathlib.Path) -> dict:
    history_path = ARTIFACTS / "bird_refine_real_history.json"
    if history_path.exists():
        return json.loads(history_path.read_text(encoding="utf-8"))
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    return payload.get("history", {})


def _model_report(model_path: pathlib.Path) -> dict:
    blob = model_path.read_bytes()
    model = unpack_z8ai(blob)
    payload_off = HEADER_SIZE + model.header.num_layers * LAYER_SIZE
    if crc32(blob[:60]) != model.header.header_crc32:
        raise RuntimeError("model header CRC mismatch")
    if crc32(blob[payload_off:]) != model.header.payload_crc32:
        raise RuntimeError("model payload CRC mismatch")
    sidecar = model_path.with_suffix(".json")
    report = json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.exists() else {}
    return {
        "path": str(model_path),
        "bytes": len(blob),
        "sha256": hashlib.sha256(blob).hexdigest(),
        "header_crc32": f"{model.header.header_crc32:08x}",
        "payload_crc32": f"{model.header.payload_crc32:08x}",
        "payload_bytes": model.header.payload_bytes,
        "scratch_bytes": model.header.scratch_bytes,
        "num_layers": model.header.num_layers,
        "macs": report.get("macs"),
        "params": report.get("params"),
        "gdconv": report.get("gdconv"),
        "layers": report.get("layers", []),
    }


def _quantisation_report(
    fp32_outputs: np.ndarray, int8_outputs: np.ndarray
) -> dict:
    fp32 = np.asarray(fp32_outputs, dtype=np.float64)
    int8_float = np.asarray(int8_outputs, dtype=np.float64) / 4096.0
    diff = np.abs(fp32 - int8_float)
    coordinate_px = np.linalg.norm(
        (int8_float[:, 2:4] - fp32[:, 2:4]) * np.asarray([96.0, 64.0]), axis=1
    )
    p_bird_fp = sigmoid(fp32[:, 0])
    p_bird_int = sigmoid(int8_float[:, 0])
    p_vis_fp = sigmoid(fp32[:, 1])
    p_vis_int = sigmoid(int8_float[:, 1])
    return {
        "overall_mae": float(np.mean(diff)),
        "overall_max_abs": float(np.max(diff)),
        "per_dim_mae": [float(value) for value in diff.mean(axis=0)],
        "per_dim_max_abs": [float(value) for value in diff.max(axis=0)],
        "coordinate_px_mae": float(np.mean(coordinate_px)),
        "coordinate_px_max": float(np.max(coordinate_px)),
        "p_bird_mae": float(np.mean(np.abs(p_bird_fp - p_bird_int))),
        "p_bird_max_abs": float(np.max(np.abs(p_bird_fp - p_bird_int))),
        "p_visible_mae": float(np.mean(np.abs(p_vis_fp - p_vis_int))),
        "p_visible_max_abs": float(np.max(np.abs(p_vis_fp - p_vis_int))),
        "q12_scale": 4096.0,
    }


def _render_preview(
    dataset: BirdRefineDataset,
    int8_outputs: np.ndarray,
    output_path: pathlib.Path,
) -> dict:
    rows = dataset.rows
    p_bird = sigmoid(int8_outputs[:, 0].astype(np.float64) / 4096.0)
    coordinates = np.clip(
        int8_outputs[:, 2:4].astype(np.float64) / 4096.0, 0.0, 1.0
    )
    positive_indices = [
        index
        for index, row in enumerate(rows)
        if int(row["label"]) == 1 and int(row.get("eye_visible", 0)) == 1
    ]
    negative_indices = [
        index for index, row in enumerate(rows) if int(row["label"]) == 0
    ]
    rng = random.Random(0xB1D5EED)
    chosen_positive = rng.sample(positive_indices, min(16, len(positive_indices)))
    chosen_negative = rng.sample(negative_indices, min(8, len(negative_indices)))
    chosen = [(index, True) for index in chosen_positive] + [
        (index, False) for index in chosen_negative
    ]
    tile_w, tile_h = 192, 128
    label_h = 30
    cols = 4
    rows_count = int(math.ceil(len(chosen) / cols))
    header = 46
    canvas = Image.new(
        "RGB",
        (cols * (tile_w + 8), header + rows_count * (tile_h + label_h + 8)),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    font = _font(12)
    small = _font(10)
    draw.text(
        (8, 8),
        "BIRD_REFINE real INT8 .z8ai held-out test predictions",
        fill="black",
        font=font,
    )
    draw.text(
        (8, 26),
        "green + = ground-truth eye, red + = INT8 prediction; 16 bird positives + 8 hard negatives",
        fill="black",
        font=small,
    )
    for index, (row_index, positive) in enumerate(chosen):
        row = rows[row_index]
        col = index % cols
        line = index // cols
        x = col * (tile_w + 8) + 4
        y = header + line * (tile_h + label_h + 8) + 4
        with Image.open(DATASETS / row["image"]) as handle:
            image = handle.convert("RGB").resize((tile_w, tile_h), RESAMPLE)
        canvas.paste(image, (x, y))
        draw.rectangle(
            (x, y, x + tile_w - 1, y + tile_h - 1),
            outline="green" if positive else "red",
            width=3,
        )
        pred_x = x + float(coordinates[row_index, 0]) * tile_w
        pred_y = y + float(coordinates[row_index, 1]) * tile_h
        if positive:
            eye = row["eye_mid"]
            gt_x = x + float(eye[0]) * tile_w
            gt_y = y + float(eye[1]) * tile_h
            _draw_cross(draw, gt_x, gt_y, "green", radius=6)
            _draw_cross(draw, pred_x, pred_y, "red", radius=6)
            error = float(
                np.linalg.norm(
                    (coordinates[row_index] - np.asarray(eye, dtype=np.float64))
                    * np.asarray([96.0, 64.0])
                )
            )
            label = f"p={p_bird[row_index]:.3f} err={error:.2f}px"
        else:
            _draw_cross(draw, pred_x, pred_y, "red", radius=6)
            label = f"p={p_bird[row_index]:.3f} HARD-NEG"
        draw.text((x + 2, y + tile_h + 3), label, fill="black", font=small)
        draw.text(
            (x + 2, y + tile_h + 15),
            f"{row.get('source', 'cub')} id={row.get('image_id', row.get('source_image_id', '?'))}",
            fill="black",
            font=small,
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, format="PNG")
    return {
        "path": str(output_path),
        "positives": len(chosen_positive),
        "negatives": len(chosen_negative),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        type=pathlib.Path,
        default=ARTIFACTS / "bird_refine_real.z8ai",
    )
    parser.add_argument(
        "--checkpoint",
        type=pathlib.Path,
        default=ARTIFACTS / "bird_refine_real.pt",
    )
    parser.add_argument(
        "--out-json",
        type=pathlib.Path,
        default=ARTIFACTS / "bird_refine_real_eval.json",
    )
    parser.add_argument(
        "--preview",
        type=pathlib.Path,
        default=ARTIFACTS / "preview_bird_real_preds.png",
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--bench-frames", type=int, default=200)
    args = parser.parse_args(argv)

    if not args.model.exists():
        raise FileNotFoundError(args.model)
    if not args.checkpoint.exists():
        raise FileNotFoundError(args.checkpoint)
    start_all = time.perf_counter()

    model_report = _model_report(args.model)
    device = torch.device(args.device)
    model, _payload = _load_checkpoint(args.checkpoint, "bird")
    model.to(device).eval()
    dataset = BirdRefineDataset("test", augment=False)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
    )
    print(f"[eval] test frames={len(dataset)} device={device}")
    fp32_outputs, fp32_targets = _collect_outputs(
        model, loader, device, qat=False
    )
    print(f"[eval] FP32 outputs {fp32_outputs.shape}")

    raw_path = ARTIFACTS / "_bird_test_inputs.raw"
    corpus_info, corpus_targets = _materialise_test_corpus(dataset, raw_path)
    # The loader stores targets as float32; the manifest stores float64.
    if not np.allclose(corpus_targets, fp32_targets, atol=1.0e-6, rtol=0.0):
        max_diff = float(np.max(np.abs(corpus_targets - fp32_targets)))
        raise RuntimeError(
            f"manifest targets and loader targets differ (max={max_diff})"
        )
    binary = _build_batch_evaluator()
    csv_path = ARTIFACTS / "bird_refine_real_int8_test.csv"
    int8_outputs, latency = _run_batch_evaluator(
        binary,
        args.model,
        raw_path,
        corpus_info["frames"],
        csv_path,
        bench_frames=args.bench_frames,
    )
    print(
        f"[eval] INT8 {int8_outputs.shape} ms/frame="
        f"{latency.get('ms_per_frame', -1):.4f} "
        f"bench={latency.get('bench_ms_per_frame', -1):.4f}"
    )

    fp32_metrics = summarize_outputs(fp32_outputs, fp32_targets, output_scale=1.0)
    int8_metrics = summarize_outputs(
        int8_outputs, fp32_targets, output_scale=4096.0
    )
    quant = _quantisation_report(fp32_outputs, int8_outputs)
    preview = _render_preview(dataset, int8_outputs, args.preview)
    print(f"[eval] preview {preview['path']}")

    # ---- four-engine parity ---------------------------------------------
    size_tool = verify.check_wsl_tools()
    host_binary = BUILD / "test_parity_host"
    verify.build_host_parity(host_binary)
    item = {
        "artifact": args.model,
        "blob": args.model.read_bytes(),
        "spec": MODEL_SPECS["bird"],
    }
    host_parity = verify.run_c_parity(
        [item],
        host_binary,
        ARTIFACTS / "verify_inputs_bird_real",
        title="BIRD_REFINE real: Python vs Host C (ASan+UBSan)",
    )
    cross = verify.compile_aarch64(size_tool)
    runtime = verify.run_aarch64_runtime([item])
    if not runtime.get("available"):
        raise RuntimeError("qemu-aarch64 AArch64 runtime parity is required")
    aarch64 = runtime["models"][0]
    parity = {
        "python_vs_host_c_max_abs_diff": int(host_parity[0]["max_abs_diff"]),
        "python_vs_aarch64_scalar_max_abs_diff": int(aarch64["max_abs_diff"]),
        "python_vs_aarch64_neon_max_abs_diff": int(aarch64["max_abs_diff"]),
        "scalar_equals_neon": bool(aarch64["scalar_equals_neon"]),
        "host_c_samples": int(host_parity[0]["samples"]),
        "host_c_layer_checksum_mismatches": int(
            host_parity[0]["layer_checksum_mismatches"]
        ),
        "aarch64_runtime_available": True,
        "aarch64_object_audit": cross,
    }
    if (
        parity["python_vs_host_c_max_abs_diff"] != 0
        or parity["python_vs_aarch64_scalar_max_abs_diff"] != 0
        or parity["python_vs_aarch64_neon_max_abs_diff"] != 0
        or not parity["scalar_equals_neon"]
        or parity["host_c_layer_checksum_mismatches"] != 0
    ):
        raise RuntimeError(f"four-engine parity failed: {json.dumps(parity, indent=2)}")
    print("[eval] four-engine parity: all max_abs_diff == 0")

    history = _load_history(args.checkpoint)
    total_wall = time.perf_counter() - start_all
    payload = {
        "model": "bird_refine_real",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model_file": model_report,
        "checkpoint": str(args.checkpoint),
        "dataset": {
            "manifest": "selftrain/datasets/manifests/bird_test.jsonl",
            "negatives_manifest": "selftrain/datasets/manifests/bird_negatives_test.jsonl",
            "frames": len(dataset),
            "positives": int(sum(1 for row in dataset.rows if int(row["label"]) == 1)),
            "negatives": int(sum(1 for row in dataset.rows if int(row["label"]) == 0)),
            "eye_visible_positives": int(
                sum(
                    1
                    for row in dataset.rows
                    if int(row["label"]) == 1 and int(row.get("eye_visible", 0)) == 1
                )
            ),
        },
        "training": {
            "wall_s": history.get("wall_s"),
            "dataset": history.get("dataset"),
            "args": history.get("args"),
            "best_fp32": history.get("best_fp32"),
            "best_qat": history.get("best_qat"),
            "fp32_curve": history.get("fp32", []),
            "qat_curve": history.get("qat", []),
            "export_calibration": history.get("export", {}).get("fp32_int8"),
        },
        "fp32_test": fp32_metrics,
        "int8_test": int8_metrics,
        "fp32_int8_quantisation": quant,
        "latency": latency,
        "parity": parity,
        "preview": preview,
        "eval_wall_s": total_wall,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"[eval] wrote {args.out_json}")
    print(
        "[eval] INT8: "
        f"AUROC={int8_metrics['auroc']:.5f} "
        f"acc={int8_metrics['at_0_5']['accuracy']:.5f} "
        f"median={int8_metrics['eye']['median_px']:.3f}px "
        f"hit3={int8_metrics['eye']['hit_3px']:.4f} "
        f"hit5={int8_metrics['eye']['hit_5px']:.4f} "
        f"FPR@95R={int8_metrics['at_95_recall']['fpr']:.5f}"
    )
    try:
        raw_path.unlink()
    except OSError:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
