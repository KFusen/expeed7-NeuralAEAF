#!/usr/bin/env python3
"""Evaluate the real LAND5 model (FP32 + exported INT8 .z8ai).

* 19,962 official CelebA test crops (48x48) are run through the folded FP32
  model and through the real Host C ``.z8ai`` engine.
* Reports NME_iod (mean/median), FR@10%/FR@8%, 48x48 pixel errors, per-eye
  errors, FP32-vs-INT8 quantisation and four-engine bit-exact parity.
* Renders ``preview_land5_real_preds.png`` from the actual INT8 outputs.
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
    unpack_z8ai,
)
from selftrain.train.export_z8ai import _load_checkpoint  # noqa: E402
from selftrain.train.land5_metrics import (  # noqa: E402
    quantisation_report,
    summarize_land5,
)
from selftrain.train.models import MODEL_SPECS  # noqa: E402
from selftrain.train.real_datasets import DATASETS, Land5Dataset  # noqa: E402
import selftrain.run_verify as verify  # noqa: E402

try:
    RESAMPLE = Image.Resampling.BILINEAR
except AttributeError:  # pragma: no cover
    RESAMPLE = Image.BILINEAR

ARTIFACTS = SELFTRAIN / "artifacts"
BUILD = ARTIFACTS / "build"
ENGINE = SELFTRAIN / "c_engine"
POINT_COLOURS = ("red", "lime", "blue", "orange", "magenta")
POINT_NAMES = ("L-eye", "R-eye", "nose", "L-mouth", "R-mouth")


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


def _run_batch_evaluator(
    binary: pathlib.Path,
    model_path: pathlib.Path,
    raw_path: pathlib.Path,
    frame_count: int,
    csv_path: pathlib.Path,
    out_dim: int,
    bench_frames: int = 500,
) -> tuple[np.ndarray, dict]:
    command = (
        f"cd {verify.q(verify.to_wsl(BUILD))} && "
        f"{verify.q(verify.to_wsl(binary))} "
        f"{verify.q(verify.to_wsl(model_path))} "
        f"{verify.q(verify.to_wsl(raw_path))} {frame_count} "
        f"{verify.q(verify.to_wsl(csv_path))} {bench_frames}"
    )
    start = time.perf_counter()
    result = verify.wsl(command, timeout=900)
    wall = time.perf_counter() - start
    if result.returncode != 0:
        raise RuntimeError(
            f"batch evaluator failed rc={result.returncode}\n"
            f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )
    if "AddressSanitizer" in result.stderr or "runtime error:" in result.stderr:
        raise RuntimeError(f"batch evaluator sanitizer output: {result.stderr}")
    data = np.loadtxt(csv_path, delimiter=",", skiprows=1)
    if (
        data.ndim != 2
        or data.shape[0] != frame_count
        or data.shape[1] != out_dim + 1
    ):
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
    history_path = ARTIFACTS / "land5_real_history.json"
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


def _materialise_and_fp32(
    model,
    dataset: Land5Dataset,
    device: torch.device,
    batch_size: int,
    workers: int,
    raw_path: pathlib.Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        persistent_workers=workers > 0,
    )
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    outputs: list[torch.Tensor] = []
    targets: list[np.ndarray] = []
    model.eval()
    model.set_qat(False)
    with raw_path.open("wb") as handle, torch.no_grad():
        for images, coords in loader:
            outputs.append(model(images.to(device, non_blocking=True)).detach().float().cpu())
            targets.append(coords.numpy().astype(np.float64))
            uint8 = (
                (images.clamp(0.0, 1.0) * 255.0)
                .round()
                .to(torch.uint8)
                .permute(0, 2, 3, 1)
                .contiguous()
                .numpy()
            )
            handle.write(uint8.tobytes())
    return (
        torch.cat(outputs).numpy(),
        np.concatenate(targets),
        np.empty((0,), dtype=np.uint8),
        {"frames": len(dataset), "raw": str(raw_path)},
    )


def _render_preview(
    dataset: Land5Dataset,
    int8_outputs_q12: np.ndarray,
    targets: np.ndarray,
    output_path: pathlib.Path,
) -> dict:
    count = len(dataset)
    predictions = np.clip(
        np.asarray(int8_outputs_q12, dtype=np.float64).reshape(count, 10) / 4096.0,
        0.0,
        1.0,
    ).reshape(-1, 5, 2)
    ground_truth = np.asarray(targets, dtype=np.float64).reshape(-1, 5, 2)
    scale = np.asarray([48.0, 48.0])
    point_error = np.linalg.norm(
        (predictions - ground_truth) * scale, axis=2
    )
    iod = np.linalg.norm(
        (ground_truth[:, 0] - ground_truth[:, 1]) * scale, axis=1
    )
    nme = point_error.mean(axis=1) / np.maximum(iod, 1.0e-6)
    rng = random.Random(0x1A5D5EED)
    chosen = rng.sample(range(count), min(20, count))
    tile = 192
    label_h = 32
    cols = 4
    rows = int(math.ceil(len(chosen) / cols))
    header = 50
    canvas = Image.new(
        "RGB",
        (cols * (tile + 8), header + rows * (tile + label_h + 8) + 18),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    font = _font(12)
    small = _font(10)
    draw.text(
        (8, 8),
        "LAND5 real INT8 .z8ai held-out CelebA test predictions (48x48 -> 4x)",
        fill="black",
        font=font,
    )
    legend_x = 8
    draw.text((legend_x, 30), "GT: hollow circle + cross", fill="black", font=small)
    legend_x += 190
    draw.text((legend_x, 30), "Pred: solid dot", fill="black", font=small)
    legend_x += 110
    for name, colour in zip(POINT_NAMES, POINT_COLOURS):
        draw.text((legend_x, 30), name, fill=colour, font=small)
        legend_x += 78
    for index, row_index in enumerate(chosen):
        col = index % cols
        line = index // cols
        x = col * (tile + 8) + 4
        y = header + line * (tile + label_h + 8) + 4
        tensor, _ = dataset[row_index]
        array = (
            (tensor.clamp(0.0, 1.0) * 255.0)
            .round()
            .to(torch.uint8)
            .permute(1, 2, 0)
            .numpy()
        )
        image = Image.fromarray(array, mode="RGB").resize((tile, tile), RESAMPLE)
        canvas.paste(image, (x, y))
        draw.rectangle((x, y, x + tile - 1, y + tile - 1), outline="black", width=1)
        for point_index, colour in enumerate(POINT_COLOURS):
            gt_x = x + float(ground_truth[row_index, point_index, 0]) * tile
            gt_y = y + float(ground_truth[row_index, point_index, 1]) * tile
            pr_x = x + float(predictions[row_index, point_index, 0]) * tile
            pr_y = y + float(predictions[row_index, point_index, 1]) * tile
            draw.ellipse(
                (gt_x - 7, gt_y - 7, gt_x + 7, gt_y + 7),
                outline="white",
                width=3,
            )
            draw.ellipse(
                (gt_x - 5, gt_y - 5, gt_x + 5, gt_y + 5),
                outline=colour,
                width=3,
            )
            draw.line((gt_x - 3, gt_y, gt_x + 3, gt_y), fill=colour, width=2)
            draw.line((gt_x, gt_y - 3, gt_x, gt_y + 3), fill=colour, width=2)
            draw.ellipse(
                (pr_x - 4, pr_y - 4, pr_x + 4, pr_y + 4),
                fill=colour,
                outline="black",
            )
        draw.text(
            (x + 2, y + tile + 3),
            f"NME_iod={float(nme[row_index]) * 100.0:.2f}% "
            f"px={float(point_error[row_index].mean()):.2f}",
            fill="black",
            font=small,
        )
        draw.text(
            (x + 2, y + tile + 15),
            f"image={row_index}",
            fill="black",
            font=small,
        )
    footer_y = header + rows * (tile + label_h + 8) + 2
    draw.text(
        (8, footer_y),
        "Preview labels clamp predictions to the ROI for drawing; "
        "the aggregate NME/FR metrics use raw model outputs.",
        fill="black",
        font=small,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, format="PNG")
    return {
        "path": str(output_path),
        "images": len(chosen),
        "points": 5,
        "nme_iod_percent_mean_sampled": float(np.mean(nme[chosen]) * 100.0),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", type=pathlib.Path, default=ARTIFACTS / "land5_real.z8ai"
    )
    parser.add_argument(
        "--checkpoint", type=pathlib.Path, default=ARTIFACTS / "land5_real.pt"
    )
    parser.add_argument(
        "--cache-dir",
        type=pathlib.Path,
        default=DATASETS / "land5_cache",
    )
    parser.add_argument(
        "--out-json",
        type=pathlib.Path,
        default=ARTIFACTS / "land5_real_eval.json",
    )
    parser.add_argument(
        "--preview",
        type=pathlib.Path,
        default=ARTIFACTS / "preview_land5_real_preds.png",
    )
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--bench-frames", type=int, default=500)
    args = parser.parse_args(argv)

    if not args.model.exists():
        raise FileNotFoundError(args.model)
    if not args.checkpoint.exists():
        raise FileNotFoundError(args.checkpoint)
    start_all = time.perf_counter()
    model_report = _model_report(args.model)
    device = torch.device(args.device)
    model, _payload = _load_checkpoint(args.checkpoint, "land5")
    model.to(device).eval()
    dataset = Land5Dataset("test", augment=False, cache_dir=args.cache_dir)
    raw_path = ARTIFACTS / "_land5_test_inputs.raw"
    fp32_outputs, targets, _unused, corpus_info = _materialise_and_fp32(
        model,
        dataset,
        device,
        args.batch_size,
        args.workers,
        raw_path,
    )
    print(f"[eval] test frames={len(dataset)} FP32 {fp32_outputs.shape}")
    binary = _build_batch_evaluator()
    csv_path = ARTIFACTS / "land5_real_int8_test.csv"
    int8_outputs, latency = _run_batch_evaluator(
        binary,
        args.model,
        raw_path,
        corpus_info["frames"],
        csv_path,
        out_dim=10,
        bench_frames=args.bench_frames,
    )
    print(
        f"[eval] INT8 {int8_outputs.shape} ms/frame="
        f"{latency.get('ms_per_frame', -1):.4f} "
        f"bench={latency.get('bench_ms_per_frame', -1):.4f}"
    )
    fp32_metrics = summarize_land5(fp32_outputs, targets)
    int8_normalised = int8_outputs.astype(np.float64) / 4096.0
    int8_metrics = summarize_land5(int8_normalised, targets)
    quant = quantisation_report(fp32_outputs, int8_outputs, targets)
    preview = _render_preview(dataset, int8_outputs, targets, args.preview)
    print(f"[eval] preview {preview['path']}")

    # ---- four-engine parity ---------------------------------------------
    size_tool = verify.check_wsl_tools()
    host_binary = BUILD / "test_parity_host"
    verify.build_host_parity(host_binary)
    item = {
        "artifact": args.model,
        "blob": args.model.read_bytes(),
        "spec": MODEL_SPECS["land5"],
    }
    host_parity = verify.run_c_parity(
        [item],
        host_binary,
        ARTIFACTS / "verify_inputs_land5_real",
        title="LAND5 real: Python vs Host C (ASan+UBSan)",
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
        "model": "land5_real",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model_file": model_report,
        "checkpoint": str(args.checkpoint),
        "dataset": {
            "manifest": "selftrain/datasets/manifests/land5_test.jsonl",
            "cache": str(args.cache_dir),
            "frames": len(dataset),
            "test": "official CelebA test partition (list_eval_partition == 2)",
        },
        "training": {
            "wall_s": history.get("wall_s"),
            "dataset": history.get("dataset"),
            "args": history.get("args"),
            "flip_selftest": history.get("flip_selftest"),
            "affine_selftest": history.get("affine_selftest"),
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
        "metric_notes": {
            "nme_iod": "per-sample mean 5-point Euclidean pixel error divided by the ground-truth inter-ocular distance (L-eye to R-eye); reported as %",
            "fr_at_10": "fraction of test faces with NME_iod > 10%",
            "fr_at_8": "fraction of test faces with NME_iod > 8%",
            "pixel_units": "48x48 ROI pixels; predicted coordinates are used as-is, not clipped",
            "fp32_int8_quantisation": "10-D normalised landmark outputs; pixel columns multiply by 48",
        },
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"[eval] wrote {args.out_json}")
    print(
        "[eval] INT8: "
        f"NME mean/med={int8_metrics['nme_iod_percent_mean']:.3f}/"
        f"{int8_metrics['nme_iod_percent_median']:.3f}% "
        f"FR10={int8_metrics['failure_rate_10_percent']:.4f} "
        f"FR8={int8_metrics['failure_rate_8_percent']:.4f} "
        f"eye_med={int8_metrics['eye_median_px']:.3f}px"
    )
    try:
        raw_path.unlink()
    except OSError:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
