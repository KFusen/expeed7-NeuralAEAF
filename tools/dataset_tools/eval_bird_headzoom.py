#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Step-1B evaluation for BIRD_REFINE v2 (bird-head-zoom 96x64).

Runs the folded FP32 checkpoint and the real Host C int8 ``.z8ai`` over all
11,192 held-out test samples, computes classification / hard-negative /
visibility / eye-localisation metrics, runs 32-sample four-engine bit-exact
parity (Python, Host C ASan+UBSan, AArch64 scalar, AArch64 NEON), audits the
AArch64 ELF, and renders the prediction contact sheet.

All temporary raw corpora and parity input dumps are deleted after the run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import random
import re
import shutil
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
from selftrain.train.bird_head_dataset import (  # noqa: E402
    BirdHeadZoomDataset,
    collate_bird_head,
)
from selftrain.train.bird_metrics import (  # noqa: E402
    auroc,
    binary_metrics,
    fpr_at_recall,
    sigmoid,
)
from selftrain.train.export_z8ai import _load_checkpoint  # noqa: E402
from selftrain.train.models import MODEL_SPECS  # noqa: E402
from selftrain.train.simcc import (  # noqa: E402
    BINS_X,
    BINS_Y,
    decode_float,
    decode_int,
    decode_parity_report,
)
import selftrain.run_verify as verify  # noqa: E402

MODEL_KEY = "bird_headzoom"
ARTIFACTS = SELFTRAIN / "artifacts"
BUILD = ARTIFACTS / "build"
ENGINE = SELFTRAIN / "c_engine"
OUT_JSON = ARTIFACTS / "bird_refine_headzoom_eval.json"
PREVIEW = ARTIFACTS / "preview_bird_headzoom_preds.png"
Q12 = 4096.0
SOURCE_ORDER = ("v2_fp_mine", "cub_nonhead_body_branch", "coco_nonbird")


# ---------------------------------------------------------------------------
# Small drawing helpers
# ---------------------------------------------------------------------------


def _font(size: int):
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


def _draw_cross(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    colour: str,
    *,
    radius: int = 7,
    width: int = 2,
    halo: bool = True,
) -> None:
    if halo:
        draw.line((x - radius - 2, y, x + radius + 2, y), fill="white", width=width + 3)
        draw.line((x, y - radius - 2, x, y + radius + 2), fill="white", width=width + 3)
    draw.line((x - radius, y, x + radius, y), fill=colour, width=width)
    draw.line((x, y - radius, x, y + radius), fill=colour, width=width)


def _resolve(path: str | pathlib.Path) -> pathlib.Path:
    value = pathlib.Path(path)
    return value if value.is_absolute() else ROOT / value


# ---------------------------------------------------------------------------
# C / QEMU helpers
# ---------------------------------------------------------------------------


def _build_batch_evaluator() -> pathlib.Path:
    binary = BUILD / "bird_headzoom_batch"
    engine = verify.to_wsl(ENGINE)
    out = verify.to_wsl(binary)
    command = (
        f"cd {verify.q(engine)} && {verify.q(verify.CLANG)} -std=c11 -O3 "
        f"-Wall -Wextra -Werror -I. test_batch.c z8ai_infer.c -o {verify.q(out)}"
    )
    result = verify.wsl(command)
    verify.require_ok(result, "headzoom test_batch compile")
    if re.search(r"\bwarning:", result.stderr, re.IGNORECASE):
        raise RuntimeError("headzoom test_batch emitted warnings")
    print(f"[eval] built {binary}")
    return binary


def _run_batch_evaluator(
    binary: pathlib.Path,
    model_path: pathlib.Path,
    raw_path: pathlib.Path,
    frame_count: int,
    csv_path: pathlib.Path,
    *,
    out_dim: int,
    bench_frames: int = 300,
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
    if data.ndim != 2 or data.shape[0] != frame_count or data.shape[1] != 1 + out_dim:
        raise RuntimeError(
            f"unexpected INT8 CSV shape {data.shape}; expected ({frame_count},{1 + out_dim})"
        )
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


def _parse_multi_output(stdout: str) -> dict[int, dict]:
    samples: dict[int, dict] = {}
    current: dict | None = None
    for line in stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("sample="):
            index = int(line.split("=", 1)[1])
            current = {"layers": []}
            samples[index] = current
            continue
        if current is None:
            continue
        if line.startswith("out="):
            current["out"] = [int(value) for value in line.split("=", 1)[1].split(",")]
        elif line.startswith("out_checksum="):
            current["out_checksum"] = int(line.split("=", 1)[1], 0)
        elif line.startswith("trace_layers="):
            current["trace_layers"] = int(line.split("=", 1)[1])
        elif line.startswith("layer="):
            fields = {}
            for token in line.split():
                key, value = token.split("=", 1)
                fields[key] = int(value, 0)
            current["layers"].append(fields)
        elif line.startswith("error="):
            raise RuntimeError(f"AArch64 harness error: {line}")
    return samples


def _audit_linked_elf(elf: pathlib.Path, size_tool: str) -> dict:
    elf_wsl = verify.q(verify.to_wsl(elf))
    size_run = verify.wsl(f"{verify.q(size_tool)} -A {elf_wsl}")
    verify.require_ok(size_run, f"llvm-size {elf.name}")
    sections: dict[str, int] = {}
    for line in size_run.stdout.splitlines():
        fields = line.split()
        if len(fields) >= 2 and fields[0].startswith("."):
            try:
                sections[fields[0]] = int(fields[1])
            except ValueError:
                pass

    def total(prefix: str) -> int:
        return sum(
            size
            for section, size in sections.items()
            if section == prefix or section.startswith(prefix + ".")
        )

    data = total(".data")
    bss = total(".bss")
    nm_run = verify.wsl(f"{verify.q(verify.LLVM_NM)} -u {elf_wsl}")
    verify.require_ok(nm_run, f"llvm-nm {elf.name}")
    undefined = [line for line in nm_run.stdout.splitlines() if line.strip()]
    dump_run = verify.wsl(f"{verify.q(verify.LLVM_OBJDUMP)} -d --no-show-raw-insn {elf_wsl}")
    verify.require_ok(dump_run, f"llvm-objdump {elf.name}")
    instructions: list[str] = []
    for line in dump_run.stdout.splitlines():
        match = re.match(r"^\s*[0-9a-f]+:\s+(.+)$", line)
        if match:
            instructions.append(match.group(1).strip())
    fp_prefixes = (
        "fadd", "fsub", "fmul", "fdiv", "fsqrt", "fmadd", "fmsub", "fnmadd",
        "fnmsub", "fabs", "fneg", "fcmp", "fcsel", "fcvt", "frint", "fmax",
        "fmin", "scvtf", "ucvtf",
    )
    fp_arithmetic = [
        insn for insn in instructions if insn.split()[0].startswith(fp_prefixes)
    ]
    report = {
        "elf": str(elf),
        "text": total(".text"),
        "rodata": total(".rodata"),
        "data": data,
        "bss": bss,
        "undefined_symbols": undefined,
        "instructions": len(instructions),
        "fp_arithmetic": fp_arithmetic,
        "simd_instructions": sum(
            1 for insn in instructions if re.search(r"\b[vq][0-9]+\b", insn)
        ),
    }
    if data != 0 or bss != 0:
        raise RuntimeError(f"{elf.name}: linked ELF .data={data} .bss={bss} (must be 0)")
    if undefined:
        raise RuntimeError(f"{elf.name}: linked ELF undefined symbols: {undefined}")
    if fp_arithmetic:
        raise RuntimeError(f"{elf.name}: linked ELF FP arithmetic: {fp_arithmetic[:5]}")
    print(
        f"[eval] linked ELF {elf.name}: .data={data} .bss={bss} undefined=0 "
        f"fp_arith=0 neon_insns={report['simd_instructions']}"
    )
    return report


# ---------------------------------------------------------------------------
# Corpus / outputs
# ---------------------------------------------------------------------------


@torch.no_grad()
def _collect_outputs(
    model, loader: DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    model.set_qat(False)
    outputs: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        target = batch["target"].to(device, non_blocking=True)
        outputs.append(model(images).detach().float().cpu())
        targets.append(target.float().cpu())
    if not outputs:
        raise RuntimeError("empty test loader")
    return torch.cat(outputs).numpy(), torch.cat(targets).numpy()


def _materialise_test_corpus(
    dataset: BirdHeadZoomDataset, output: pathlib.Path
) -> tuple[dict, np.ndarray, list[str]]:
    output.parent.mkdir(parents=True, exist_ok=True)
    targets: list[list[float]] = []
    sources: list[str] = []
    with output.open("wb") as handle:
        for index in range(len(dataset)):
            sample = dataset[index]
            image = sample["image"]
            u8 = (
                torch.round(torch.clamp(image, 0.0, 1.0) * 255.0)
                .to(torch.uint8)
                .permute(1, 2, 0)
                .contiguous()
                .numpy()
            )
            if u8.shape != (64, 96, 3):
                raise RuntimeError(f"unexpected test ROI shape {u8.shape} at {index}")
            handle.write(u8.tobytes())
            target = sample["target"].numpy().astype(np.float64)
            targets.append(target.tolist())
            if target[0] > 0.5:
                sources.append("cub")
            else:
                sources.append(str(sample["meta"].get("source", "unknown")))
    target_array = np.asarray(targets, dtype=np.float64)
    info = {
        "frames": len(targets),
        "input_bytes": int(96 * 64 * 3),
        "raw": str(output),
        "positives": int(sum(1 for row in targets if row[0] > 0.5)),
        "negatives": int(sum(1 for row in targets if row[0] <= 0.5)),
        "eye_visible_positives": int(
            sum(1 for row in targets if row[0] > 0.5 and row[1] > 0.5)
        ),
        "eye_occluded_positives": int(
            sum(1 for row in targets if row[0] > 0.5 and row[1] <= 0.5)
        ),
        "negatives_by_source": {
            source: int(sum(1 for value in sources if value == source))
            for source in SOURCE_ORDER
        },
    }
    return info, target_array, sources


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def _optimal_threshold(labels: np.ndarray, scores: np.ndarray) -> tuple[float, dict]:
    labels = np.asarray(labels, dtype=np.float64)
    scores = np.asarray(scores, dtype=np.float64)
    positive = labels > 0.5
    pos_scores = np.sort(scores[positive])
    neg_scores = np.sort(scores[~positive])
    if pos_scores.size == 0 or neg_scores.size == 0:
        return 0.5, binary_metrics(labels, scores, 0.5)
    candidates = np.unique(np.concatenate([pos_scores, neg_scores, np.asarray([0.5])]))
    tpr = (pos_scores.size - np.searchsorted(pos_scores, candidates, side="left")) / pos_scores.size
    tnr = np.searchsorted(neg_scores, candidates, side="left") / neg_scores.size
    balanced = tpr + tnr
    best = np.argmax(balanced)
    threshold = float(candidates[best])
    metrics = binary_metrics(labels, scores, threshold)
    metrics["balanced_accuracy"] = float(0.5 * balanced[best])
    return threshold, metrics


def _fpr_on_mask(prediction: np.ndarray, mask: np.ndarray) -> float:
    if mask.sum() == 0:
        return float("nan")
    return float(np.mean(prediction[mask]))


def classification_report(
    labels: np.ndarray, p_bird: np.ndarray, sources: Sequence[str]
) -> dict:
    labels = np.asarray(labels, dtype=np.float64)
    p_bird = np.asarray(p_bird, dtype=np.float64)
    sources = np.asarray(sources, dtype=object)
    positive = labels > 0.5
    at_default = binary_metrics(labels, p_bird, 0.5)
    false_positive_rate = at_default["fp"] / max(1, at_default["fp"] + at_default["tn"])
    optimal_threshold, optimal = _optimal_threshold(labels, p_bird)
    at_95 = fpr_at_recall(labels, p_bird, 0.95)
    at_95_threshold = float(at_95["threshold"])
    at_95_metrics = binary_metrics(labels, p_bird, at_95_threshold)
    at_95_metrics["balanced_accuracy"] = float(
        0.5 * (at_95_metrics["recall"] + 1.0 - at_95_metrics["fp"] / max(1, at_95_metrics["fp"] + at_95_metrics["tn"]))
    )
    per_source: dict[str, dict] = {}
    negative = ~positive
    for source in SOURCE_ORDER:
        mask = negative & (sources == source)
        count = int(mask.sum())
        if count:
            pass_default = float(np.mean(p_bird[mask] < 0.5))
            pass_95 = float(np.mean(p_bird[mask] < at_95_threshold))
            pass_optimal = float(np.mean(p_bird[mask] < optimal_threshold))
        else:
            pass_default = pass_95 = pass_optimal = float("nan")
        per_source[source] = {
            "count": count,
            "pass_rate_default": pass_default,
            "fpr_default": float(1.0 - pass_default) if count else float("nan"),
            "pass_rate_95_recall": pass_95,
            "fpr_95_recall": float(1.0 - pass_95) if count else float("nan"),
            "pass_rate_optimal": pass_optimal,
            "fpr_optimal": float(1.0 - pass_optimal) if count else float("nan"),
        }
    return {
        "count": int(labels.size),
        "positives": int(positive.sum()),
        "negatives": int(negative.sum()),
        "auroc": float(auroc(labels, p_bird)),
        "accuracy": float(at_default["accuracy"]),
        "positive_recall": float(at_default["recall"]),
        "hard_negative_pass_rate": float(1.0 - false_positive_rate),
        "fpr": float(false_positive_rate),
        "precision": float(at_default["precision"]),
        "f1": float(at_default["f1"]),
        "default": {
            **at_default,
            "logit_threshold": 0.0,
            "hard_negative_pass_rate": float(1.0 - false_positive_rate),
            "fpr": float(false_positive_rate),
        },
        "optimal": {
            **optimal,
            "threshold": optimal_threshold,
            "logit_threshold": float(
                math.log(optimal_threshold / (1.0 - optimal_threshold))
            )
            if 0.0 < optimal_threshold < 1.0
            else float("nan"),
        },
        "at_95_recall": {
            **at_95,
            "threshold": at_95_threshold,
            "logit_threshold": float(
                math.log(at_95_threshold / (1.0 - at_95_threshold))
            )
            if 0.0 < at_95_threshold < 1.0
            else float("nan"),
            "accuracy": float(at_95_metrics["accuracy"]),
            "positive_recall": float(at_95_metrics["recall"]),
            "hard_negative_pass_rate": float(at_95["hard_negative_reject_rate"]),
            "fpr": float(at_95["fpr"]),
            "balanced_accuracy": float(at_95_metrics["balanced_accuracy"]),
        },
        "per_source_negative": per_source,
    }


def _simcc_slices(outputs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    outputs = np.asarray(outputs)
    return (
        outputs[:, 2 : 2 + BINS_X],
        outputs[:, 2 + BINS_X : 2 + BINS_X + BINS_Y],
    )


def _decode_coords(outputs: np.ndarray, *, integer: bool) -> np.ndarray:
    x_logits, y_logits = _simcc_slices(outputs)
    return (
        decode_int(x_logits, y_logits)
        if integer
        else decode_float(x_logits, y_logits)
    )


def eye_report(outputs: np.ndarray, target: np.ndarray, coordinates: np.ndarray) -> dict:
    outputs = np.asarray(outputs, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    coordinates = np.asarray(coordinates, dtype=np.float64)
    positive = target[:, 0] > 0.5
    visible = positive & (target[:, 1] > 0.5)
    vis_labels = target[positive, 1]
    vis_scores = outputs[positive, 1]
    errors = np.linalg.norm(
        (coordinates[visible] - target[visible, 2:4])
        * np.asarray([96.0, 64.0], dtype=np.float64),
        axis=1,
    )
    visibility_accuracy = float(np.mean((vis_scores >= 0.0) == (vis_labels > 0.5)))
    return {
        "visibility": {
            "count": int(vis_labels.size),
            "visible": int((vis_labels > 0.5).sum()),
            "occluded": int((vis_labels <= 0.5).sum()),
            "auroc": float(auroc((vis_labels > 0.5).astype(np.float64), vis_scores)),
            "accuracy_at_0": visibility_accuracy,
        },
        "localisation": {
            "count": int(errors.size),
            "median_px": float(np.median(errors)) if errors.size else float("nan"),
            "mean_px": float(np.mean(errors)) if errors.size else float("nan"),
            "p90_px": float(np.percentile(errors, 90)) if errors.size else float("nan"),
            "hit_2px": float(np.mean(errors <= 2.0)) if errors.size else float("nan"),
            "hit_3px": float(np.mean(errors <= 3.0)) if errors.size else float("nan"),
            "hit_5px": float(np.mean(errors <= 5.0)) if errors.size else float("nan"),
        },
    }


def full_report(
    outputs: np.ndarray,
    target: np.ndarray,
    sources: Sequence[str],
    *,
    integer: bool = False,
    raw_q12: np.ndarray | None = None,
) -> dict:
    outputs = np.asarray(outputs, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    p_bird = sigmoid(outputs[:, 0])
    if integer:
        if raw_q12 is None:
            raise ValueError("integer report requires raw Q12 outputs")
        coordinates = _decode_coords(raw_q12, integer=True)
    else:
        coordinates = _decode_coords(outputs, integer=False)
    return {
        "classification": classification_report(target[:, 0], p_bird, sources),
        "eye": eye_report(outputs, target, coordinates),
    }


def quantisation_report(
    fp32_outputs: np.ndarray, int8_outputs: np.ndarray, target: np.ndarray
) -> dict:
    fp32 = np.asarray(fp32_outputs, dtype=np.float64)
    int8_float = np.asarray(int8_outputs, dtype=np.float64) / Q12
    diff = np.abs(fp32 - int8_float)
    fp32_coords = _decode_coords(fp32, integer=False)
    int8_coords = _decode_coords(int8_outputs, integer=True)
    coordinate_px = np.linalg.norm(
        (int8_coords - fp32_coords) * np.asarray([96.0, 64.0]), axis=1
    )
    visible = (target[:, 0] > 0.5) & (target[:, 1] > 0.5)
    return {
        "raw_output_dim": int(fp32.shape[1]),
        "overall_mae": float(np.mean(diff)),
        "overall_max_abs": float(np.max(diff)),
        "per_dim_mae": [float(value) for value in diff.mean(axis=0)],
        "per_dim_max_abs": [float(value) for value in diff.max(axis=0)],
        "decoded_eye_px_mae": float(np.mean(coordinate_px)),
        "decoded_eye_px_max": float(np.max(coordinate_px)),
        "decoded_eye_px_visible_mae": float(np.mean(coordinate_px[visible])),
        "decoded_eye_px_visible_p90": float(np.percentile(coordinate_px[visible], 90)),
        "p_bird_mae": float(np.mean(np.abs(sigmoid(fp32[:, 0]) - sigmoid(int8_float[:, 0])))),
        "p_bird_max_abs": float(np.max(np.abs(sigmoid(fp32[:, 0]) - sigmoid(int8_float[:, 0])))),
        "p_visible_mae": float(np.mean(np.abs(sigmoid(fp32[:, 1]) - sigmoid(int8_float[:, 1])))),
        "p_visible_max_abs": float(np.max(np.abs(sigmoid(fp32[:, 1]) - sigmoid(int8_float[:, 1])))),
        "q12_scale": Q12,
    }


# ---------------------------------------------------------------------------
# Parity
# ---------------------------------------------------------------------------


def _select_parity_indices(
    target: np.ndarray, sources: Sequence[str], *, seed: int = 0x4B1D
) -> list[tuple[int, str]]:
    rng = random.Random(seed)
    positive_visible = [
        index
        for index in range(len(target))
        if target[index, 0] > 0.5 and target[index, 1] > 0.5
    ]
    groups: list[tuple[int, str]] = []
    groups.extend((index, "bird_visible") for index in rng.sample(positive_visible, 8))
    for source in SOURCE_ORDER:
        pool = [
            index
            for index in range(len(target))
            if target[index, 0] <= 0.5 and sources[index] == source
        ]
        groups.extend((index, source) for index in rng.sample(pool, 8))
    return groups


def _read_sample(raw_path: pathlib.Path, index: int, input_bytes: int) -> bytes:
    with raw_path.open("rb") as handle:
        handle.seek(index * input_bytes)
        data = handle.read(input_bytes)
    if len(data) != input_bytes:
        raise RuntimeError("short read from test corpus")
    return data


def host_parity(
    model_path: pathlib.Path,
    raw_path: pathlib.Path,
    selected: Sequence[tuple[int, str]],
    *,
    input_bytes: int,
) -> dict:
    binary = BUILD / "bird_headzoom_parity_host"
    verify.build_host_parity(binary)
    blob = model_path.read_bytes()
    input_dir = ARTIFACTS / f"verify_inputs_{MODEL_SPECS[MODEL_KEY].name}"
    input_dir.mkdir(parents=True, exist_ok=True)
    max_abs = 0
    layer_mismatches = 0
    samples = 0
    for sample_index, (frame_index, _group) in enumerate(selected):
        rgb = _read_sample(raw_path, frame_index, input_bytes)
        input_path = input_dir / f"sample_{sample_index:03d}.bin"
        input_path.write_bytes(rgb)
        python_result = infer_z8ai_ref(blob, rgb)
        command = (
            f"cd {verify.q(verify.to_wsl(BUILD))} && "
            f"env ASAN_OPTIONS=detect_leaks=1:abort_on_error=1 "
            f"UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 "
            f"{verify.q(verify.to_wsl(binary))} "
            f"{verify.q(verify.to_wsl(model_path))} {verify.q(verify.to_wsl(input_path))}"
        )
        run = verify.wsl(command, timeout=120)
        if run.returncode != 0:
            raise RuntimeError(f"host parity failed for sample {sample_index}: {run.stderr}")
        if "AddressSanitizer" in run.stderr or "runtime error:" in run.stderr:
            raise RuntimeError(f"sanitizer failure in host parity: {run.stderr}")
        values, layers = verify.parse_c_output(run.stdout)
        if values.get("ok") != "1":
            raise RuntimeError(f"host parity missing ok=1: {run.stdout}")
        c_out = [int(value) for value in values["out"].split(",")]
        py_out = python_result.output.astype(np.int64).tolist()
        if c_out != py_out:
            max_abs = max(max_abs, max(abs(a - b) for a, b in zip(c_out, py_out)))
            layer_mismatches += 1
        if int(values["out_checksum"], 0) != python_result.output_checksum:
            layer_mismatches += 1
        if int(values["trace_layers"]) != len(python_result.layers):
            raise RuntimeError("host parity layer count mismatch")
        if int(values["scratch_bytes"]) != python_result.scratch_bytes:
            raise RuntimeError("host parity scratch mismatch")
        if len(layers) != len(python_result.layers):
            raise RuntimeError("host parity layer table mismatch")
        for c_layer, py_layer in zip(layers, python_result.layers):
            if (
                c_layer["op"] != py_layer.op
                or c_layer["out_bytes"] != py_layer.out_bytes
                or c_layer["checksum"] != py_layer.checksum
            ):
                layer_mismatches += 1
        samples += 1
    shutil.rmtree(input_dir, ignore_errors=True)
    print(
        f"[eval] Host C parity: samples={samples} max_abs_diff={max_abs} "
        f"layer_mismatches={layer_mismatches}"
    )
    if max_abs != 0 or layer_mismatches != 0:
        raise RuntimeError(
            f"Host C parity failed: max_abs={max_abs} layer_mismatches={layer_mismatches}"
        )
    return {
        "samples": samples,
        "max_abs_diff": int(max_abs),
        "layer_checksum_mismatches": int(layer_mismatches),
    }


def _compile_aarch64_objects(out_dir: pathlib.Path) -> dict[str, pathlib.Path]:
    engine = verify.to_wsl(ENGINE)
    objects: dict[str, pathlib.Path] = {}
    for variant, extra in (("scalar", "-mgeneral-regs-only"), ("neon", "-DZ8AI_ENABLE_NEON")):
        harness = out_dir / f"harness_{variant}.o"
        engine_obj = out_dir / f"engine_{variant}.o"
        command_harness = (
            f"cd {verify.q(engine)} && {verify.q(verify.CLANG)} --target=aarch64-none-elf "
            f"-std=c11 -O2 -Wall -Wextra -Werror -fno-stack-protector -fno-builtin "
            f"{extra} -I. -c test_aarch64_parity_multi.c -o {verify.q(verify.to_wsl(harness))}"
        )
        command_engine = (
            f"cd {verify.q(engine)} && {verify.q(verify.CLANG)} --target=aarch64-none-elf "
            f"-std=c11 -O2 -Wall -Wextra -Werror -fno-stack-protector -fno-builtin "
            f"{extra} -I. -c z8ai_infer.c -o {verify.q(verify.to_wsl(engine_obj))}"
        )
        for command, what in ((command_harness, f"harness {variant}"), (command_engine, f"engine {variant}")):
            result = verify.wsl(command)
            verify.require_ok(result, f"aarch64 {what} compile")
            if re.search(r"\bwarning:", result.stderr, re.IGNORECASE):
                raise RuntimeError(f"aarch64 {what} emitted warnings")
        objects[variant] = harness
        objects[f"engine_{variant}"] = engine_obj
    return objects


def aarch64_parity(
    model_path: pathlib.Path,
    raw_path: pathlib.Path,
    target: np.ndarray,
    selected: Sequence[tuple[int, str]],
    *,
    input_bytes: int,
) -> dict:
    out_dir = BUILD / "bird_headzoom_aarch64"
    out_dir.mkdir(parents=True, exist_ok=True)
    objects = _compile_aarch64_objects(out_dir)
    engine_wsl = verify.to_wsl(ENGINE)
    blob = model_path.read_bytes()
    python_results = [
        infer_z8ai_ref(blob, _read_sample(raw_path, frame_index, input_bytes))
        for frame_index, _group in selected
    ]

    model_asm = out_dir / "model_data.S"
    model_asm.write_text(
        "\n".join(
            [
                ".section .rodata",
                ".balign 16",
                ".global model_data",
                ".global model_end",
                "model_data:",
                f'.incbin "{verify.to_wsl(model_path)}"',
                "model_end:",
                ".balign 16",
                ".section .note.GNU-stack,\"\",@progbits",
                "",
            ]
        ),
        encoding="utf-8",
    )
    model_obj = out_dir / "model_data.o"
    result = verify.wsl(
        f"cd {verify.q(verify.to_wsl(out_dir))} && {verify.q(verify.CLANG)} "
        f"--target=aarch64-none-elf -std=c11 -c model_data.S -o model_data.o"
    )
    verify.require_ok(result, "aarch64 model_data compile")

    corpus_path = out_dir / "parity_corpus.bin"
    with corpus_path.open("wb") as handle:
        for frame_index, _group in selected:
            handle.write(_read_sample(raw_path, frame_index, input_bytes))
    corpus_asm = out_dir / "corpus_data.S"
    corpus_asm.write_text(
        "\n".join(
            [
                ".section .rodata",
                ".balign 16",
                ".global corpus_data",
                ".global corpus_end",
                "corpus_data:",
                f'.incbin "{verify.to_wsl(corpus_path)}"',
                "corpus_end:",
                ".balign 16",
                ".section .note.GNU-stack,\"\",@progbits",
                "",
            ]
        ),
        encoding="utf-8",
    )
    corpus_obj = out_dir / "corpus_data.o"
    result = verify.wsl(
        f"cd {verify.q(verify.to_wsl(out_dir))} && {verify.q(verify.CLANG)} "
        f"--target=aarch64-none-elf -std=c11 -c corpus_data.S -o corpus_data.o"
    )
    verify.require_ok(result, "aarch64 corpus_data compile")

    reports: dict[str, dict] = {}
    stdouts: dict[str, str] = {}
    for variant in ("scalar", "neon"):
        elf = out_dir / f"headzoom_{variant}.elf"
        link = verify.wsl(
            f"cd {verify.q(verify.to_wsl(out_dir))} && {verify.q(verify.LLD)} "
            f"-o {verify.q(verify.to_wsl(elf))} "
            f"{verify.q(verify.to_wsl(objects[variant]))} "
            f"{verify.q(verify.to_wsl(objects[f'engine_{variant}']))} "
            f"{verify.q(verify.to_wsl(model_obj))} {verify.q(verify.to_wsl(corpus_obj))} "
            f"-e _start"
        )
        verify.require_ok(link, f"aarch64 link {variant}")
        run = verify.wsl(
            f"cd {verify.q(verify.to_wsl(out_dir))} && qemu-aarch64 -cpu max "
            f"{verify.q(verify.to_wsl(elf))}",
            timeout=600,
        )
        if run.returncode != 0:
            raise RuntimeError(f"qemu-aarch64 {variant} failed: {run.stderr}")
        if run.stderr.strip():
            raise RuntimeError(f"qemu-aarch64 {variant} stderr: {run.stderr}")
        samples = _parse_multi_output(run.stdout)
        if len(samples) != len(selected):
            raise RuntimeError(
                f"aarch64 {variant} sample count {len(samples)} != {len(selected)}"
            )
        max_abs = 0
        layer_mismatches = 0
        for sample_index, python_result in enumerate(python_results):
            block = samples.get(sample_index)
            if block is None:
                raise RuntimeError(f"aarch64 {variant} missing sample {sample_index}")
            c_out = block["out"]
            py_out = python_result.output.astype(np.int64).tolist()
            if c_out != py_out:
                max_abs = max(max_abs, max(abs(a - b) for a, b in zip(c_out, py_out)))
                layer_mismatches += 1
            if block["out_checksum"] != python_result.output_checksum:
                layer_mismatches += 1
            if block["trace_layers"] != len(python_result.layers):
                raise RuntimeError(f"aarch64 {variant} layer count mismatch")
            if len(block["layers"]) != len(python_result.layers):
                raise RuntimeError(f"aarch64 {variant} layer table mismatch")
            for c_layer, py_layer in zip(block["layers"], python_result.layers):
                if (
                    c_layer["op"] != py_layer.op
                    or c_layer["out_bytes"] != py_layer.out_bytes
                    or c_layer["checksum"] != py_layer.checksum
                ):
                    layer_mismatches += 1
        if max_abs != 0 or layer_mismatches != 0:
            raise RuntimeError(
                f"aarch64 {variant} parity failed: max_abs={max_abs} "
                f"layer_mismatches={layer_mismatches}"
            )
        stdouts[variant] = run.stdout
        elf_audit = _audit_linked_elf(elf, verify.check_wsl_tools())
        reports[variant] = {
            "samples": len(selected),
            "max_abs_diff": int(max_abs),
            "layer_checksum_mismatches": int(layer_mismatches),
            "elf_audit": elf_audit,
        }
        print(f"[eval] AArch64 {variant}: samples={len(selected)} max_abs_diff=0")
    scalar_equals_neon = stdouts["scalar"] == stdouts["neon"]
    if not scalar_equals_neon:
        raise RuntimeError("AArch64 scalar and NEON stdout differ")
    shutil.rmtree(out_dir, ignore_errors=True)
    return {
        "samples": len(selected),
        "scalar": reports["scalar"],
        "neon": reports["neon"],
        "scalar_equals_neon": bool(scalar_equals_neon),
    }


# ---------------------------------------------------------------------------
# Model / preview
# ---------------------------------------------------------------------------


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
        "in_w": model.header.in_w,
        "in_h": model.header.in_h,
        "in_c": model.header.in_c,
        "out_dim": model.header.out_dim,
        "macs": report.get("macs"),
        "params": report.get("params"),
        "gdconv": report.get("gdconv"),
        "layers": report.get("layers", []),
    }


def _render_preview(
    dataset: BirdHeadZoomDataset,
    int8_outputs: np.ndarray,
    target: np.ndarray,
    sources: Sequence[str],
    output_path: pathlib.Path,
) -> dict:
    logits = np.asarray(int8_outputs, dtype=np.float64) / Q12
    p_bird = sigmoid(logits[:, 0])
    coordinates = decode_int(
        int8_outputs[:, 2 : 2 + BINS_X],
        int8_outputs[:, 2 + BINS_X : 2 + BINS_X + BINS_Y],
    )
    rows = dataset.rows
    rng = random.Random(0xB1D5EED)
    positive_indices = [
        index
        for index in range(len(rows))
        if target[index, 0] > 0.5 and target[index, 1] > 0.5
    ]
    chosen_positive = rng.sample(positive_indices, 16)
    chosen_negative: list[int] = []
    for source in SOURCE_ORDER:
        pool = [
            index
            for index in range(len(rows))
            if target[index, 0] <= 0.5 and sources[index] == source
        ]
        chosen_negative.extend(rng.sample(pool, 4))
    chosen = [(index, True) for index in chosen_positive] + [
        (index, False) for index in chosen_negative
    ]

    tile_w, tile_h = 192, 128
    cell_w, cell_h = 214, 188
    cols = 4
    header = 96
    section = 30
    pos_origin = header + section
    neg_origin = pos_origin + 4 * cell_h + section
    width = cols * cell_w
    height = neg_origin + 3 * cell_h + 48
    canvas = Image.new("RGB", (width, height), (250, 250, 250))
    draw = ImageDraw.Draw(canvas)
    title = _font(20)
    body = _font(10)
    label = _font(11)
    subsection = _font(14)
    draw.text((14, 12), f"BIRD_REFINE {MODEL_SPECS[MODEL_KEY].name} INT8 - held-out test predictions", fill=(20, 20, 20), font=title)
    draw.text(
        (14, 40),
        "Top: 16 test birds (eye_visible=1): green + = GT eye, red + = INT8 prediction. "
        "Bottom: 12 hard negatives (4 each source).",
        fill=(70, 70, 70),
        font=body,
    )
    draw.text(
        (14, 54),
        "p_bird is sigmoid(INT8 bird logit); PASS = p_bird < 0.5 (rejected as non-bird). "
        "All tiles are actual 96x64 test pixels at 2x.",
        fill=(70, 70, 70),
        font=body,
    )
    draw.text((14, 68), "Step 1B only; no cascade benchmark or Z8 .wlm runtime was run.", fill=(70, 70, 70), font=body)

    def draw_tile(data_index: int, tile_index: int, positive: bool) -> None:
        row = rows[data_index]
        col = tile_index % cols
        row_index = tile_index // cols
        x = col * cell_w + 8
        origin = pos_origin if positive else neg_origin
        y = origin + row_index * cell_h + 4
        if positive:
            path = _resolve(row["eval_crop"]["path"])
        else:
            path = _resolve(row["image_path"])
        with Image.open(path) as handle:
            image = handle.convert("RGB").resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        canvas.paste(image, (x, y))
        draw.rectangle(
            [x - 2, y - 2, x + tile_w + 2, y + tile_h + 2],
            outline=(0, 170, 60) if positive else (220, 30, 30),
            width=3,
        )
        if positive:
            gt = target[data_index, 2:4]
            pred = coordinates[data_index]
            gx = x + float(gt[0]) * tile_w
            gy = y + float(gt[1]) * tile_h
            px = x + float(pred[0]) * tile_w
            py = y + float(pred[1]) * tile_h
            _draw_cross(draw, gx, gy, "green", radius=7)
            _draw_cross(draw, px, py, "red", radius=7)
            error = float(
                np.linalg.norm((pred - gt) * np.asarray([96.0, 64.0]))
            )
            draw.text(
                (x, y + tile_h + 6),
                f"p_bird={p_bird[data_index]:.3f}  err={error:.2f}px",
                fill=(20, 20, 20),
                font=label,
            )
            draw.text(
                (x, y + tile_h + 21),
                f"# {int(row['image_id']):05d} {row['split']}",
                fill=(70, 70, 70),
                font=body,
            )
        else:
            source = sources[data_index]
            status = "PASS" if p_bird[data_index] < 0.5 else "FP"
            colour = (0, 120, 40) if status == "PASS" else (190, 20, 20)
            slot = row.get("slot")
            source_line = f"{source}" + (f" slot{slot}" if slot is not None else "")
            draw.text(
                (x, y + tile_h + 6),
                source_line,
                fill=(180, 20, 20),
                font=body,
            )
            draw.text(
                (x, y + tile_h + 21),
                f"p_bird={p_bird[data_index]:.3f}  {status}  {row.get('split', 'test')}",
                fill=colour,
                font=label,
            )

    draw.rectangle([0, header - 4, width, header + section - 8], fill=(226, 244, 232))
    draw.text((14, header + 2), f"POSITIVES - held-out test birds ({len(chosen_positive)})", fill=(0, 110, 40), font=subsection)
    for tile_index, index in enumerate(chosen_positive):
        draw_tile(index, tile_index, True)
    neg_header = pos_origin + 4 * cell_h - 6
    draw.rectangle([0, neg_header - 4, width, neg_header + section - 8], fill=(252, 232, 232))
    draw.text(
        (14, neg_header + 2),
        f"HARD NEGATIVES - held-out test ({len(chosen_negative)})",
        fill=(150, 20, 20),
        font=subsection,
    )
    for tile_index, index in enumerate(chosen_negative):
        draw_tile(index, tile_index, False)
    draw.text(
        (14, height - 30),
        "Green frame = bird positive; red frame = hard negative. Red cross = INT8 eye prediction. "
        "Source tags: v2_fp_mine / cub_nonhead_body_branch / coco_nonbird.",
        fill=(90, 90, 90),
        font=body,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, format="PNG", optimize=True)
    return {
        "path": str(output_path),
        "positives": len(chosen_positive),
        "negatives": len(chosen_negative),
        "negative_sources": {source: 4 for source in SOURCE_ORDER},
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-key", default="bird_headzoom", choices=sorted(MODEL_SPECS))
    parser.add_argument("--model", type=pathlib.Path, default=ARTIFACTS / "bird_refine_headzoom.z8ai")
    parser.add_argument("--checkpoint", type=pathlib.Path, default=ARTIFACTS / "bird_refine_headzoom.pt")
    parser.add_argument("--out-json", type=pathlib.Path, default=OUT_JSON)
    parser.add_argument("--preview", type=pathlib.Path, default=PREVIEW)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--bench-frames", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0xB1D)
    args = parser.parse_args(argv)
    global MODEL_KEY
    MODEL_KEY = args.model_key
    base_name = MODEL_SPECS[MODEL_KEY].name
    if not args.model.exists():
        raise FileNotFoundError(args.model)
    if not args.checkpoint.exists():
        raise FileNotFoundError(args.checkpoint)

    start_all = time.perf_counter()
    model_report = _model_report(args.model)
    device = torch.device(args.device)
    model, payload = _load_checkpoint(args.checkpoint, MODEL_KEY)
    model.to(device).eval()
    history = payload.get("history", {})

    dataset = BirdHeadZoomDataset("test", augment=False)
    sources = [
        "cub" if int(row.get("label", 1)) == 1 else str(row.get("source", "unknown"))
        for row in dataset.rows
    ]
    source_counts = {
        source: int(sum(1 for value in sources if value == source))
        for source in SOURCE_ORDER
    }
    print(
        f"[eval] test rows={len(dataset)} positives="
        f"{sum(1 for row in dataset.rows if int(row.get('label', 1)) == 1)} "
        f"negatives={sum(1 for row in dataset.rows if int(row.get('label', 1)) == 0)} "
        f"sources={source_counts}"
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        collate_fn=collate_bird_head,
    )
    fp32_outputs, fp32_targets = _collect_outputs(model, loader, device)
    print(f"[eval] FP32 outputs {fp32_outputs.shape}")

    raw_path = ARTIFACTS / f"_{MODEL_SPECS[MODEL_KEY].name}_test_inputs.raw"
    corpus_info, corpus_targets, corpus_sources = _materialise_test_corpus(dataset, raw_path)
    if not np.allclose(corpus_targets, fp32_targets, atol=1e-6, rtol=0.0):
        raise RuntimeError("manifest targets and loader targets differ")
    if corpus_sources != sources:
        raise RuntimeError("corpus source order does not match dataset rows")
    print(f"[eval] corpus {corpus_info['frames']} frames, {raw_path.stat().st_size} bytes")

    batch_binary = _build_batch_evaluator()
    csv_path = ARTIFACTS / f"{MODEL_SPECS[MODEL_KEY].name}_int8_test.csv"
    int8_outputs, latency = _run_batch_evaluator(
        batch_binary,
        args.model,
        raw_path,
        corpus_info["frames"],
        csv_path,
        out_dim=int(model_report["out_dim"]),
        bench_frames=args.bench_frames,
    )
    int8_float = int8_outputs.astype(np.float64) / Q12
    decode_parity = decode_parity_report(
        int8_outputs[:, 2 : 2 + BINS_X],
        int8_outputs[:, 2 + BINS_X : 2 + BINS_X + BINS_Y],
    )
    if not decode_parity["passed"]:
        raise RuntimeError(f"integer SimCC decode parity failed: {decode_parity}")
    print(
        f"[eval] INT8 outputs {int8_outputs.shape} ms/frame="
        f"{latency.get('ms_per_frame', -1):.4f} "
        f"bench={latency.get('bench_ms_per_frame', -1):.4f} "
        f"simcc_int_vs_float_max={decode_parity['max_px']:.6f}px"
    )

    fp32_report = full_report(fp32_outputs, corpus_targets, corpus_sources)
    int8_report = full_report(
        int8_float,
        corpus_targets,
        corpus_sources,
        integer=True,
        raw_q12=int8_outputs,
    )
    quant = quantisation_report(fp32_outputs, int8_outputs, corpus_targets)
    quant["simcc_integer_vs_float_decode"] = decode_parity
    preview = _render_preview(dataset, int8_outputs, corpus_targets, corpus_sources, args.preview)
    print(f"[eval] preview {preview['path']}")

    selected = _select_parity_indices(corpus_targets, corpus_sources)
    groups = {
        name: sum(1 for _index, group in selected if group == name)
        for name in ("bird_visible", *SOURCE_ORDER)
    }
    print(f"[eval] parity samples={len(selected)} groups={groups}")
    host = host_parity(
        args.model, raw_path, selected, input_bytes=corpus_info["input_bytes"]
    )
    aarch = aarch64_parity(
        args.model,
        raw_path,
        corpus_targets,
        selected,
        input_bytes=corpus_info["input_bytes"],
    )
    cross = verify.compile_aarch64(verify.check_wsl_tools())
    parity = {
        "samples": len(selected),
        "sample_groups": groups,
        "python_vs_host_c_max_abs_diff": int(host["max_abs_diff"]),
        "python_vs_aarch64_scalar_max_abs_diff": int(aarch["scalar"]["max_abs_diff"]),
        "python_vs_aarch64_neon_max_abs_diff": int(aarch["neon"]["max_abs_diff"]),
        "scalar_equals_neon": bool(aarch["scalar_equals_neon"]),
        "host_c_samples": int(host["samples"]),
        "host_c_layer_checksum_mismatches": int(host["layer_checksum_mismatches"]),
        "aarch64_samples": int(aarch["samples"]),
        "aarch64_scalar_layer_checksum_mismatches": int(
            aarch["scalar"]["layer_checksum_mismatches"]
        ),
        "aarch64_neon_layer_checksum_mismatches": int(
            aarch["neon"]["layer_checksum_mismatches"]
        ),
        "aarch64_object_audit": cross,
        "aarch64_scalar_elf_audit": aarch["scalar"]["elf_audit"],
        "aarch64_neon_elf_audit": aarch["neon"]["elf_audit"],
    }
    if (
        parity["python_vs_host_c_max_abs_diff"] != 0
        or parity["python_vs_aarch64_scalar_max_abs_diff"] != 0
        or parity["python_vs_aarch64_neon_max_abs_diff"] != 0
        or not parity["scalar_equals_neon"]
        or parity["host_c_layer_checksum_mismatches"] != 0
        or parity["aarch64_scalar_layer_checksum_mismatches"] != 0
        or parity["aarch64_neon_layer_checksum_mismatches"] != 0
    ):
        raise RuntimeError(f"four-engine parity failed: {json.dumps(parity, indent=2)}")
    print("[eval] four-engine parity: all max_abs_diff == 0")

    dataset_report = {
        **corpus_info,
        "rows": len(dataset),
        "sources": source_counts,
        "positives": int(corpus_info["positives"]),
        "negatives": int(corpus_info["negatives"]),
        "eye_visible_positives": int(corpus_info["eye_visible_positives"]),
        "eye_occluded_positives": int(corpus_info["eye_occluded_positives"]),
    }
    payload_out = {
        "model": MODEL_SPECS[MODEL_KEY].name,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model_file": model_report,
        "checkpoint": str(args.checkpoint),
        "dataset": dataset_report,
        "training": {
            "best_fp32": history.get("best_fp32"),
            "best_qat": history.get("best_qat"),
            "dataset": history.get("dataset"),
            "args": history.get("args"),
            "wall_s": history.get("wall_s"),
            "calibration": history.get("calibration"),
            "export": history.get("export"),
            "fp32_curve": history.get("fp32", []),
            "qat_curve": history.get("qat", []),
        },
        "fp32_test": fp32_report,
        "int8_test": int8_report,
        "fp32_int8_quantisation": quant,
        "latency": latency,
        "parity": parity,
        "preview": preview,
        "eval_wall_s": time.perf_counter() - start_all,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps(payload_out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"[eval] wrote {args.out_json}")
    print(
        f"[eval] INT8: AUROC={int8_report['classification']['auroc']:.5f} "
        f"acc={int8_report['classification']['accuracy']:.5f} "
        f"recall={int8_report['classification']['positive_recall']:.5f} "
        f"hardpass={int8_report['classification']['hard_negative_pass_rate']:.5f}"
    )
    print(
        f"[eval] INT8 eye: median={int8_report['eye']['localisation']['median_px']:.3f}px "
        f"mean={int8_report['eye']['localisation']['mean_px']:.3f}px "
        f"p90={int8_report['eye']['localisation']['p90_px']:.3f}px "
        f"hit2={int8_report['eye']['localisation']['hit_2px']:.4f} "
        f"vis_auroc={int8_report['eye']['visibility']['auroc']:.5f}"
    )

    # Temporary raw/test and parity input dumps are never kept.
    raw_path.unlink(missing_ok=True)
    for leftover in (
        ARTIFACTS / "verify_inputs_bird_headzoom",
        BUILD / "bird_headzoom_aarch64",
    ):
        shutil.rmtree(leftover, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

