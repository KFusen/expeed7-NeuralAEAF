#!/usr/bin/env python3
"""Evaluate the real FACE_VIP_DUAL model (FP32 + exported INT8 .z8ai).

The exported 138-D output is ``[128-D embedding | 10-D 5-point landmarks]``.

* LFW official 10-fold protocol on two input protocols:
  - ``land5``: LFW centre crop -> INT8 LAND5 5 points -> similarity warp to
    the CelebA-aligned 64x64 canonical layout;
  - ``center``: simple ``[56:194,56:194]`` centre crop.
  Each protocol is evaluated with a single forward + horizontal-flip TTA.
* CelebA official test partition (19,962 images): INT8 head2 5-point NME and
  FP32/INT8 embedding + landmark fidelity.
* Four-engine parity and Host C single-frame latency.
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
from selftrain.train.bird_metrics import auroc  # noqa: E402
from selftrain.train.export_z8ai import _load_checkpoint  # noqa: E402
from selftrain.train.land5_metrics import summarize_land5  # noqa: E402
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
MODEL = ARTIFACTS / "face_vip_dual_real.z8ai"
CHECKPOINT = ARTIFACTS / "face_vip_dual_real.pt"
OUT_JSON = ARTIFACTS / "face_vip_dual_real_eval.json"
PREVIEW = ARTIFACTS / "preview_face_vip_real_preds.png"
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


def _read_jsonl(path: pathlib.Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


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


def _run_batch(
    binary: pathlib.Path,
    model_path: pathlib.Path,
    raw_path: pathlib.Path,
    frame_count: int,
    csv_path: pathlib.Path,
    out_dim: int,
    bench_frames: int = 0,
) -> tuple[np.ndarray, dict]:
    command = (
        f"cd {verify.q(verify.to_wsl(BUILD))} && "
        f"{verify.q(verify.to_wsl(binary))} "
        f"{verify.q(verify.to_wsl(model_path))} "
        f"{verify.q(verify.to_wsl(raw_path))} {frame_count} "
        f"{verify.q(verify.to_wsl(csv_path))} {bench_frames}"
    )
    start = time.perf_counter()
    result = verify.wsl(command, timeout=1200)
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
    if not np.array_equal(data[:, 0].astype(np.int64), np.arange(frame_count)):
        raise RuntimeError("INT8 CSV frame order mismatch")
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
    return data[:, 1:].astype(np.int32), metrics


def _fp32_from_raw(
    model,
    raw_path: pathlib.Path,
    frames: int,
    device: torch.device,
    batch_size: int = 512,
) -> np.ndarray:
    data = np.memmap(raw_path, dtype=np.uint8, mode="r", shape=(frames, 64, 64, 3))
    outputs = []
    model.eval()
    model.set_qat(False)
    with torch.no_grad():
        for start in range(0, frames, batch_size):
            batch = np.array(data[start : start + batch_size], copy=True)
            tensor = (
                torch.from_numpy(batch)
                .permute(0, 3, 1, 2)
                .float()
                .div(255.0)
                .to(device)
            )
            outputs.append(model(tensor).detach().float().cpu())
    return torch.cat(outputs).numpy()


def _best_accuracy_threshold(
    scores: np.ndarray, labels: np.ndarray
) -> tuple[float, float]:
    labels = labels.astype(bool)
    thresholds = np.unique(scores)
    best_accuracy = float(np.mean(~labels))
    best_threshold = float("inf")
    for threshold in thresholds:
        accuracy = float(np.mean((scores >= threshold) == labels))
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_threshold = float(threshold)
    return best_threshold, best_accuracy


def _far_threshold(
    scores: np.ndarray, labels: np.ndarray, target_far: float
) -> float:
    labels = labels.astype(bool)
    negatives = np.sort(scores[~labels])[::-1]
    if negatives.size == 0:
        return float("inf")
    count = int(np.floor(float(target_far) * negatives.size))
    count = max(0, min(count, negatives.size - 1))
    return float(negatives[count] + 1.0e-9)


def _lfw_metrics(
    scores: np.ndarray, labels: np.ndarray, folds: np.ndarray
) -> dict:
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    folds = np.asarray(folds, dtype=np.int64)
    accuracies = []
    tar_1 = []
    tar_01 = []
    far_1 = []
    far_01 = []
    fold_thresholds: dict[str, float] = {}
    for fold in sorted(set(int(value) for value in folds)):
        train_mask = folds != fold
        test_mask = folds == fold
        threshold, _ = _best_accuracy_threshold(
            scores[train_mask], labels[train_mask]
        )
        fold_thresholds[str(fold)] = threshold
        predictions = scores[test_mask] >= threshold
        accuracies.append(float(np.mean(predictions == labels[test_mask].astype(bool))))
        for target, tar_list, far_list in (
            (0.01, tar_1, far_1),
            (0.001, tar_01, far_01),
        ):
            threshold_far = _far_threshold(
                scores[train_mask], labels[train_mask], target
            )
            positive = labels[test_mask] > 0.5
            tar_list.append(float(np.mean(scores[test_mask][positive] >= threshold_far)))
            far_list.append(
                float(np.mean(scores[test_mask][~positive] >= threshold_far))
            )
    global_auroc = float(auroc(labels, scores))
    global_metrics = {}
    for name, target in (("1pct", 0.01), ("0.1pct", 0.001)):
        threshold = _far_threshold(scores, labels, target)
        positive = labels > 0.5
        global_metrics[name] = {
            "threshold": threshold,
            "tar": float(np.mean(scores[positive] >= threshold)),
            "far": float(np.mean(scores[~positive] >= threshold)),
        }
    return {
        "pairs": int(scores.size),
        "folds": len(accuracies),
        "mean_accuracy_percent": float(np.mean(accuracies) * 100.0),
        "std_accuracy_percent": float(np.std(accuracies) * 100.0),
        "fold_accuracies_percent": [float(value * 100.0) for value in accuracies],
        "auroc": global_auroc,
        "tar_at_far_1pct_mean": float(np.mean(tar_1)),
        "tar_at_far_1pct_std": float(np.std(tar_1)),
        "far_at_far_1pct_mean": float(np.mean(far_1)),
        "tar_at_far_0_1pct_mean": float(np.mean(tar_01)),
        "tar_at_far_0_1pct_std": float(np.std(tar_01)),
        "far_at_far_0_1pct_mean": float(np.mean(far_01)),
        "global_tar_at_far": global_metrics,
        "fold_accuracy_thresholds": fold_thresholds,
    }


def _tta_embeddings(outputs: np.ndarray, output_scale: float) -> np.ndarray:
    embeddings = np.asarray(outputs[:, :128], dtype=np.float64) / float(output_scale)
    embeddings = embeddings.reshape(-1, 2, 128)
    first = embeddings[:, 0]
    second = embeddings[:, 1]
    first /= np.maximum(np.linalg.norm(first, axis=1, keepdims=True), 1.0e-12)
    second /= np.maximum(np.linalg.norm(second, axis=1, keepdims=True), 1.0e-12)
    combined = first + second
    combined /= np.maximum(np.linalg.norm(combined, axis=1, keepdims=True), 1.0e-12)
    return combined


def _build_lfw_raw(
    alignment: dict[str, dict],
    unique_originals: Sequence[str],
    protocol: str,
    raw_path: pathlib.Path,
) -> None:
    with raw_path.open("wb") as handle:
        for original in unique_originals:
            row = alignment[original]
            path = DATASETS / row[protocol]
            with Image.open(path) as image:
                array = np.asarray(image.convert("RGB"), dtype=np.uint8)
            if array.shape != (64, 64, 3):
                raise RuntimeError(f"unexpected aligned LFW shape {array.shape}")
            handle.write(array.tobytes())
            handle.write(np.ascontiguousarray(np.fliplr(array)).tobytes())


def _pair_scores(
    embeddings: np.ndarray,
    pairs: Sequence[dict],
    index: dict[str, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    first = np.asarray([index[row["image1"]] for row in pairs], dtype=np.int64)
    second = np.asarray([index[row["image2"]] for row in pairs], dtype=np.int64)
    labels = np.asarray([1.0 if row["same"] else 0.0 for row in pairs])
    folds = np.asarray([int(row["fold"]) for row in pairs])
    scores = (embeddings[first] * embeddings[second]).sum(axis=1)
    return scores, labels, folds


def _load_history(checkpoint: pathlib.Path) -> dict:
    history_path = ARTIFACTS / "face_vip_dual_real_history.json"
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
    fp32_outputs: np.ndarray, int8_outputs: np.ndarray, targets: np.ndarray
) -> dict:
    fp32 = np.asarray(fp32_outputs, dtype=np.float64)
    int8_float = np.asarray(int8_outputs, dtype=np.float64) / 4096.0
    fp32_embedding = fp32[:, :128]
    int8_embedding = int8_float[:, :128]
    fp32_norm = fp32_embedding / np.maximum(
        np.linalg.norm(fp32_embedding, axis=1, keepdims=True), 1.0e-12
    )
    int8_norm = int8_embedding / np.maximum(
        np.linalg.norm(int8_embedding, axis=1, keepdims=True), 1.0e-12
    )
    cosine = (fp32_norm * int8_norm).sum(axis=1)
    keypoint_difference = np.abs(fp32[:, 128:] - int8_float[:, 128:]) * 64.0
    return {
        "embedding_cosine_mean": float(np.mean(cosine)),
        "embedding_cosine_min": float(np.min(cosine)),
        "embedding_cosine_p01": float(np.percentile(cosine, 1)),
        "keypoint_pixel_mae": float(np.mean(keypoint_difference)),
        "keypoint_pixel_max_abs": float(np.max(keypoint_difference)),
        "keypoint_dim_mae": [float(value) for value in keypoint_difference.mean(axis=0)],
    }


def _render_preview(
    lfw_pairs: Sequence[dict],
    lfw_scores: np.ndarray,
    lfw_folds: np.ndarray,
    lfw_thresholds: dict[str, float],
    lfw_alignment: dict[str, dict],
    celeba_dataset: Land5Dataset,
    celeba_int8: np.ndarray,
    celeba_targets: np.ndarray,
    output_path: pathlib.Path,
) -> dict:
    rng = random.Random(0xFACEB00C)
    same_indices = [i for i, row in enumerate(lfw_pairs) if row["same"]]
    diff_indices = [i for i, row in enumerate(lfw_pairs) if not row["same"]]
    chosen_pairs = rng.sample(same_indices, 4) + rng.sample(diff_indices, 4)
    chosen_faces = rng.sample(range(len(celeba_dataset)), 8)
    pair_tile = 128
    pair_width = pair_tile * 2 + 6
    pair_height = pair_tile + 42
    face_tile = 160
    face_height = face_tile + 32
    top_rows = 4
    bottom_rows = 2
    header = 52
    width = 800
    height = header + top_rows * (pair_height + 8) + 10 + bottom_rows * (face_height + 8) + 20
    canvas = Image.new("RGB", (width, height + 18), "white")
    draw = ImageDraw.Draw(canvas)
    font = _font(12)
    small = _font(9)
    draw.text(
        (8, 8),
        "FACE_VIP_DUAL real INT8 .z8ai: LFW LAND5-aligned pairs (top) + CelebA test head2 5-point (bottom)",
        fill="black",
        font=font,
    )
    draw.text(
        (8, 28),
        "LFW green=Same / red=Diff; bottom GT=hollow circle+cross, Pred=solid dot",
        fill="black",
        font=small,
    )
    sampled_correct: list[bool] = []
    for index, pair_index in enumerate(chosen_pairs):
        row = lfw_pairs[pair_index]
        column = index % 2
        line = index // 2
        x = column * (pair_width + 16) + 8
        y = header + line * (pair_height + 8)
        images = []
        for key in ("image1", "image2"):
            aligned = lfw_alignment[row[key]]["land5"]
            with Image.open(DATASETS / aligned) as image:
                images.append(
                    image.convert("RGB").resize((pair_tile, pair_tile), RESAMPLE)
                )
        canvas.paste(images[0], (x, y))
        canvas.paste(images[1], (x + pair_tile + 6, y))
        colour = "green" if row["same"] else "red"
        threshold = float(lfw_thresholds[str(int(row["fold"]))])
        score = float(lfw_scores[pair_index])
        prediction = "Same" if score >= threshold else "Diff"
        correct = (prediction == "Same") == bool(row["same"])
        sampled_correct.append(bool(correct))
        draw.rectangle(
            (x, y, x + pair_width - 1, y + pair_tile - 1),
            outline=colour,
            width=3,
        )
        draw.text(
            (x + 2, y + pair_tile + 3),
            f"{'Same' if row['same'] else 'Diff'} cos={score:.4f} pred={prediction}",
            fill="black",
            font=small,
        )
        draw.text(
            (x + 2, y + pair_tile + 15),
            f"fold={row['fold']} thr={threshold:.4f} {'OK' if correct else 'WRONG'}",
            fill="green" if correct else "red",
            font=small,
        )
        draw.text(
            (x + 2, y + pair_tile + 27),
            f"{row['name1']} / {row['name2']}",
            fill="black",
            font=small,
        )
    bottom_top = header + top_rows * (pair_height + 8) + 10
    coordinates = np.clip(
        np.asarray(celeba_int8[:, 128:], dtype=np.float64) / 4096.0, 0.0, 1.0
    ).reshape(-1, 5, 2)
    ground_truth = np.asarray(celeba_targets, dtype=np.float64).reshape(-1, 5, 2)
    point_error = np.linalg.norm((coordinates - ground_truth) * 64.0, axis=2)
    iod = np.linalg.norm((ground_truth[:, 0] - ground_truth[:, 1]) * 64.0, axis=1)
    nme = point_error.mean(axis=1) / np.maximum(iod, 1.0e-6)
    for index, face_index in enumerate(chosen_faces):
        column = index % 4
        line = index // 4
        x = column * (face_tile + 8) + 4
        y = bottom_top + line * (face_height + 8)
        tensor, _ = celeba_dataset[face_index]
        array = (
            (tensor.clamp(0.0, 1.0) * 255.0)
            .round()
            .to(torch.uint8)
            .permute(1, 2, 0)
            .numpy()
        )
        image = Image.fromarray(array, mode="RGB").resize((face_tile, face_tile), RESAMPLE)
        canvas.paste(image, (x, y))
        draw.rectangle((x, y, x + face_tile - 1, y + face_tile - 1), outline="black")
        for point_index, colour in enumerate(POINT_COLOURS):
            gt_x = x + float(ground_truth[face_index, point_index, 0]) * face_tile
            gt_y = y + float(ground_truth[face_index, point_index, 1]) * face_tile
            pr_x = x + float(coordinates[face_index, point_index, 0]) * face_tile
            pr_y = y + float(coordinates[face_index, point_index, 1]) * face_tile
            draw.ellipse((gt_x - 6, gt_y - 6, gt_x + 6, gt_y + 6), outline="white", width=2)
            draw.ellipse((gt_x - 5, gt_y - 5, gt_x + 5, gt_y + 5), outline=colour, width=2)
            draw.line((gt_x - 2, gt_y, gt_x + 2, gt_y), fill=colour, width=1)
            draw.line((gt_x, gt_y - 2, gt_x, gt_y + 2), fill=colour, width=1)
            draw.ellipse((pr_x - 3, pr_y - 3, pr_x + 3, pr_y + 3), fill=colour, outline="black")
        draw.text(
            (x + 2, y + face_tile + 3),
            f"NME_iod={float(nme[face_index]) * 100.0:.2f}%",
            fill="black",
            font=small,
        )
        draw.text(
            (x + 2, y + face_tile + 15),
            f"px={float(point_error[face_index].mean()):.2f} idx={face_index}",
            fill="black",
            font=small,
        )
    draw.text(
        (8, height + 2),
        "Fixed-seed sample; full 6,000-pair / 19,962-image metrics are in "
        "face_vip_dual_real_eval.json.",
        fill="black",
        font=small,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, format="PNG")
    return {
        "path": str(output_path),
        "lfw_pairs": len(chosen_pairs),
        "celeba_faces": len(chosen_faces),
        "lfw_sampled_mean_accuracy": float(np.mean(sampled_correct) * 100.0),
        "celeba_sampled_nme_percent_mean": float(np.mean(nme[chosen_faces]) * 100.0),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=pathlib.Path, default=MODEL)
    parser.add_argument("--checkpoint", type=pathlib.Path, default=CHECKPOINT)
    parser.add_argument(
        "--land5-cache",
        type=pathlib.Path,
        default=DATASETS / "land5_cache_64",
    )
    parser.add_argument("--out-json", type=pathlib.Path, default=OUT_JSON)
    parser.add_argument("--preview", type=pathlib.Path, default=PREVIEW)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--workers", type=int, default=6)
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
    model, _payload = _load_checkpoint(args.checkpoint, "face_vip")
    model.to(device).eval()
    history = _load_history(args.checkpoint)
    binary = _build_batch_evaluator()

    # ---- CelebA test: head2 5-point + embedding fidelity ----------------
    celeba = Land5Dataset("test", out_w=64, out_h=64, augment=False, cache_dir=args.land5_cache)
    celeba_targets = np.load(
        args.land5_cache / "test_coords.npy", mmap_mode="r"
    ).copy()
    celeba_raw = ARTIFACTS / "_face_celeba_test.raw"
    celeba_loader = DataLoader(
        celeba,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
    )
    with celeba_raw.open("wb") as handle, torch.no_grad():
        for images, _coords in celeba_loader:
            uint8 = (
                (images.clamp(0.0, 1.0) * 255.0)
                .round()
                .to(torch.uint8)
                .permute(0, 2, 3, 1)
                .contiguous()
                .numpy()
            )
            handle.write(uint8.tobytes())
    celeba_fp32 = _fp32_from_raw(
        model, celeba_raw, len(celeba), device, args.batch_size
    )
    celeba_int8, celeba_latency = _run_batch(
        binary,
        args.model,
        celeba_raw,
        len(celeba),
        ARTIFACTS / "face_vip_dual_real_int8_test.csv",
        out_dim=138,
        bench_frames=args.bench_frames,
    )
    celeba_fp32_metrics = summarize_land5(
        celeba_fp32[:, 128:], celeba_targets, width=64, height=64
    )
    celeba_int8_metrics = summarize_land5(
        np.asarray(celeba_int8[:, 128:], dtype=np.float64) / 4096.0,
        celeba_targets,
        width=64,
        height=64,
    )
    quant = _quantisation_report(celeba_fp32, celeba_int8, celeba_targets)
    print(
        f"[eval] CelebA INT8 NME mean/med={celeba_int8_metrics['nme_iod_percent_mean']:.3f}/"
        f"{celeba_int8_metrics['nme_iod_percent_median']:.3f}% "
        f"eye_med={celeba_int8_metrics['eye_median_px']:.3f}px"
    )

    # ---- LFW: two input protocols x FP32/INT8 ---------------------------
    pairs = _read_jsonl(DATASETS / "manifests" / "lfw_pairs.jsonl")
    alignment_rows = _read_jsonl(DATASETS / "lfw_alignment_rows.jsonl")
    alignment = {row["original"]: row for row in alignment_rows}
    unique_originals = sorted(
        {row["image1"] for row in pairs} | {row["image2"] for row in pairs}
    )
    index = {original: i for i, original in enumerate(unique_originals)}
    lfw_results: dict = {}
    preview_scores = None
    preview_folds = None
    preview_thresholds = None
    for protocol in ("land5", "center"):
        raw_path = ARTIFACTS / f"_face_lfw_{protocol}.raw"
        _build_lfw_raw(alignment, unique_originals, protocol, raw_path)
        frames = len(unique_originals) * 2
        int8_outputs, _lfw_latency = _run_batch(
            binary,
            args.model,
            raw_path,
            frames,
            ARTIFACTS / f"face_vip_dual_real_lfw_{protocol}_int8.csv",
            out_dim=138,
        )
        fp32_outputs = _fp32_from_raw(model, raw_path, frames, device, args.batch_size)
        protocol_results = {}
        for precision, outputs, scale in (
            ("fp32", fp32_outputs, 1.0),
            ("int8", int8_outputs, 4096.0),
        ):
            embeddings = _tta_embeddings(outputs, scale)
            scores, labels, folds = _pair_scores(embeddings, pairs, index)
            metrics = _lfw_metrics(scores, labels, folds)
            protocol_results[precision] = metrics
            print(
                f"[eval] LFW {protocol}/{precision}: "
                f"acc={metrics['mean_accuracy_percent']:.3f}% "
                f"±{metrics['std_accuracy_percent']:.3f} "
                f"auroc={metrics['auroc']:.5f} "
                f"TAR@1%={metrics['tar_at_far_1pct_mean']:.4f} "
                f"TAR@0.1%={metrics['tar_at_far_0_1pct_mean']:.4f}"
            )
            if protocol == "land5" and precision == "int8":
                preview_scores = scores
                preview_folds = folds
                preview_thresholds = metrics["fold_accuracy_thresholds"]
        lfw_results[protocol] = protocol_results
        for path in (raw_path,):
            try:
                path.unlink()
            except OSError:
                pass

    # ---- four-engine parity ---------------------------------------------
    size_tool = verify.check_wsl_tools()
    host_binary = BUILD / "test_parity_host"
    verify.build_host_parity(host_binary)
    item = {
        "artifact": args.model,
        "blob": args.model.read_bytes(),
        "spec": MODEL_SPECS["face_vip"],
    }
    host_parity = verify.run_c_parity(
        [item],
        host_binary,
        ARTIFACTS / "verify_inputs_face_vip_real",
        title="FACE_VIP_DUAL real: Python vs Host C (ASan+UBSan)",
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

    preview = _render_preview(
        pairs,
        preview_scores,
        preview_folds,
        preview_thresholds,
        alignment,
        celeba,
        celeba_int8,
        celeba_targets,
        args.preview,
    )
    total_wall = time.perf_counter() - start_all
    payload = {
        "model": "face_vip_dual_real",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model_file": model_report,
        "checkpoint": str(args.checkpoint),
        "dataset": {
            "identity_train": 50682,
            "identity_train_identities": 1977,
            "identity_val": 5696,
            "identity_val_identities": 220,
            "landmark_test": len(celeba),
            "lfw_pairs": len(pairs),
            "lfw_folds": 10,
            "lfw_protocols": ["land5", "center"],
        },
        "training": {
            "wall_s": history.get("wall_s"),
            "dataset": history.get("dataset"),
            "args": history.get("args"),
            "best_fp32": history.get("best_fp32"),
            "best_qat": history.get("best_qat"),
            "fp32_curve": history.get("fp32", []),
            "qat_curve": history.get("qat", []),
            "flip_selftest": history.get("flip_selftest"),
            "affine_selftest": history.get("affine_selftest"),
            "export_calibration": history.get("export", {}).get("fp32_int8"),
        },
        "celeba_test": {
            "fp32": celeba_fp32_metrics,
            "int8": celeba_int8_metrics,
            "quantisation": quant,
        },
        "lfw": lfw_results,
        "latency": {
            **celeba_latency,
            "bench_note": "full CelebA test batch; each call includes z8ai_validate",
        },
        "parity": parity,
        "preview": preview,
        "eval_wall_s": total_wall,
        "metric_notes": {
            "lfw_thresholds": "each fold's accuracy threshold is selected on the other 9 folds; TAR@FAR thresholds are also selected on the other 9 folds",
            "lfw_tta": "embedding = L2-normalise(normalise(orig) + normalise(horizontal flip)); cosine similarity on the averaged embedding",
            "land5_alignment": "LFW centre [45:205,45:205] -> 48x48 -> INT8 LAND5 -> Umeyama similarity to the median LAND5 layout of 5,000 CelebA-aligned images -> 64x64",
            "center_control": "LFW [56:194,56:194] -> 64x64 without landmark alignment",
            "celeba_landmark": "official CelebA test partition; NME_iod uses the 64x64 inter-ocular distance; predictions are raw (not clipped)",
            "embedding_cosine": "per-image cosine between L2-normalised FP32 and INT8 128-D embeddings",
        },
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"[eval] wrote {args.out_json}")
    try:
        celeba_raw.unlink()
    except OSError:
        pass
    for path in ARTIFACTS.glob("_face_lfw_*.raw"):
        try:
            path.unlink()
        except OSError:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
