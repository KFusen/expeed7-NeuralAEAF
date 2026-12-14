#!/usr/bin/env python3
"""Align LFW to the CelebA-aligned 64x64 domain using the INT8 LAND5 model.

Protocol
--------
1. Every LFW funneled 250x250 image is centre-cropped to ``[45:205, 45:205]``
   and resized to 48x48.  The exported ``land5_real.z8ai`` runs on this crop
   through the Host C batch engine and predicts the five landmarks.
2. A canonical layout is measured by running the same LAND5 model on a
   deterministic sample of CelebA *aligned* training images resized to 48x48
   (normalised coordinates are identical at 64x64).  The coordinate-wise
   median is the target layout.
3. A least-squares similarity transform (Umeyama) maps the LFW landmarks to
   the canonical 64x64 layout; the full 250x250 image is warped with PIL to a
   64x64 aligned crop.
4. A control set is produced by centre-cropping ``[56:194, 56:194]`` and
   resizing to 64x64.

Outputs
-------
``selftrain/datasets/lfw_aligned/{land5,center}/<name>/<file>.png``
``selftrain/datasets/lfw_alignment.json``
``selftrain/datasets/previews/preview_lfw_alignment.png``
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import random
import subprocess
import sys
from typing import Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from selftrain.train.real_datasets import DATASETS, MANIFESTS  # noqa: E402
import selftrain.run_verify as verify  # noqa: E402

try:
    RESAMPLE = Image.Resampling.BILINEAR
except AttributeError:  # pragma: no cover
    RESAMPLE = Image.BILINEAR

ARTIFACTS = ROOT / "selftrain" / "artifacts"
LFW = DATASETS / "lfw" / "lfw_funneled"
ALIGNED = DATASETS / "lfw_aligned"
PREVIEWS = DATASETS / "previews"
MODEL = ARTIFACTS / "land5_real.z8ai"
CENTER_BOX = (45, 45, 205, 205)
TIGHT_BOX = (56, 56, 194, 194)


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
    binary = verify.BUILD / "test_batch"
    if binary.exists():
        return binary
    engine = verify.to_wsl(verify.ENGINE)
    out = verify.to_wsl(binary)
    command = (
        f"cd {verify.q(engine)} && {verify.q(verify.CLANG)} -std=c11 -O3 "
        f"-Wall -Wextra -Werror -I. test_batch.c z8ai_infer.c -o {verify.q(out)}"
    )
    result = verify.wsl(command)
    verify.require_ok(result, "test_batch compile")
    return binary


def _run_land5(
    binary: pathlib.Path,
    raw_path: pathlib.Path,
    frame_count: int,
    csv_path: pathlib.Path,
) -> np.ndarray:
    command = (
        f"cd {verify.q(verify.to_wsl(verify.BUILD))} && "
        f"{verify.q(verify.to_wsl(binary))} "
        f"{verify.q(verify.to_wsl(MODEL))} "
        f"{verify.q(verify.to_wsl(raw_path))} {frame_count} "
        f"{verify.q(verify.to_wsl(csv_path))} 0"
    )
    result = verify.wsl(command, timeout=900)
    verify.require_ok(result, "LAND5 batch inference")
    data = np.loadtxt(csv_path, delimiter=",", skiprows=1)
    if data.shape != (frame_count, 11):
        raise RuntimeError(f"unexpected LAND5 CSV shape {data.shape}")
    return np.clip(data[:, 1:].astype(np.float64) / 4096.0, 0.0, 1.0)


def _estimate_similarity(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Umeyama least-squares similarity mapping src -> dst."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    n = src.shape[0]
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_centred = src - src_mean
    dst_centred = dst - dst_mean
    covariance = dst_centred.T @ src_centred / float(n)
    u, singular, vt = np.linalg.svd(covariance)
    rotation = u @ vt
    if np.linalg.det(rotation) < 0.0:
        u[:, -1] *= -1.0
        rotation = u @ vt
    variance = float(np.sum(src_centred**2) / float(n))
    scale = float(singular.sum() / max(variance, 1.0e-12))
    translation = dst_mean - scale * (rotation @ src_mean)
    return scale, rotation, translation


def _warp_lfw(source: Image.Image, scale: float, rotation: np.ndarray, translation: np.ndarray) -> Image.Image:
    # PIL AFFINE maps output (x,y) -> input (x_in,y_in).
    inverse_linear = (1.0 / scale) * rotation.T
    inverse_translation = -(1.0 / scale) * (rotation.T @ translation)
    data = (
        float(inverse_linear[0, 0]),
        float(inverse_linear[0, 1]),
        float(inverse_translation[0]),
        float(inverse_linear[1, 0]),
        float(inverse_linear[1, 1]),
        float(inverse_translation[1]),
    )
    return source.transform((64, 64), Image.AFFINE, data=data, resample=RESAMPLE)


def _relative_lfw(path: str) -> pathlib.Path:
    return pathlib.Path(path).relative_to("lfw/lfw_funneled")


def _aligned_path(protocol: str, original: pathlib.Path) -> pathlib.Path:
    return ALIGNED / protocol / original.with_suffix(".png")


def _build_lfw_center_raw(paths: Sequence[pathlib.Path], raw_path: pathlib.Path) -> None:
    with raw_path.open("wb") as handle:
        for path in paths:
            with Image.open(path) as image:
                image = image.convert("RGB")
                if image.size != (250, 250):
                    raise RuntimeError(f"unexpected LFW size {image.size}: {path}")
                crop = image.crop(CENTER_BOX).resize((48, 48), RESAMPLE)
            handle.write(np.asarray(crop, dtype=np.uint8).tobytes())


def _build_celeba_sample_raw(
    sample_rows: Sequence[dict], raw_path: pathlib.Path
) -> None:
    with raw_path.open("wb") as handle:
        for row in sample_rows:
            with Image.open(DATASETS / row["image"]) as image:
                image = image.convert("RGB").resize((48, 48), RESAMPLE)
            handle.write(np.asarray(image, dtype=np.uint8).tobytes())


def _preview_alignment(
    paths: Sequence[pathlib.Path],
    rows: Sequence[dict],
    output_path: pathlib.Path,
) -> None:
    tile = 128
    cols = 3
    chosen = list(paths[:8])
    canvas = Image.new("RGB", (cols * (tile + 8), 8 + len(chosen) * (tile + 26)), "white")
    draw = ImageDraw.Draw(canvas)
    font = _font(11)
    for index, path in enumerate(chosen):
        original = path.relative_to(LFW)
        with Image.open(path) as handle:
            source = handle.convert("RGB")
        center = source.crop(TIGHT_BOX).resize((tile, tile), RESAMPLE)
        aligned = Image.open(_aligned_path("land5", original)).convert("RGB").resize(
            (tile, tile), RESAMPLE
        )
        row = rows[index]
        y = 8 + index * (tile + 26)
        x = 4
        for label, image in (("original", source.resize((tile, tile), RESAMPLE)), ("LAND5 align", aligned), ("center crop", center)):
            canvas.paste(image, (x, y))
            draw.rectangle((x, y, x + tile - 1, y + tile - 1), outline="black")
            draw.text((x + 2, y + tile + 2), label, fill="black", font=font)
            x += tile + 8
        draw.text(
            (x, y + 4),
            f"scale={row['scale']:.3f}\niod={row['iod_px']:.2f}px",
            fill="black",
            font=font,
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, format="PNG")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-celeba", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=0xC0FFEE)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    if not MODEL.exists():
        raise FileNotFoundError(MODEL)
    pairs = _read_jsonl(MANIFESTS / "lfw_pairs.jsonl")
    unique: set[str] = set()
    for row in pairs:
        unique.add(row["image1"])
        unique.add(row["image2"])
    # Keep one deterministic order for the raw frames and the metadata rows.
    rel_paths = sorted(_relative_lfw(path) for path in unique)
    original_paths = [LFW / rel for rel in rel_paths]
    print(f"[align] LFW unique images: {len(original_paths)}")
    ALIGNED.mkdir(parents=True, exist_ok=True)
    if not args.force:
        existing = sum(
            1
            for path in original_paths
            if _aligned_path("land5", path).exists()
            and _aligned_path("center", path).exists()
        )
        if existing == len(original_paths) and (DATASETS / "lfw_alignment.json").exists():
            print("[align] all aligned crops already exist; use --force to rebuild")
            return 0

    binary = _build_batch_evaluator()
    raw_lfw = ARTIFACTS / "_lfw_land5_raw.raw"
    csv_lfw = ARTIFACTS / "_lfw_land5.csv"
    _build_lfw_center_raw(original_paths, raw_lfw)
    lfw_points = _run_land5(binary, raw_lfw, len(original_paths), csv_lfw)

    # Canonical CelebA-aligned layout.
    identity_rows = _read_jsonl(DATASETS / "celeba" / "identity_metadata.jsonl")
    train_rows = [row for row in identity_rows if row.get("split") == "train"]
    rng = random.Random(args.seed)
    sample_rows = rng.sample(train_rows, min(args.sample_celeba, len(train_rows)))
    raw_celeba = ARTIFACTS / "_celeba_aligned_land5_raw.raw"
    csv_celeba = ARTIFACTS / "_celeba_aligned_land5.csv"
    _build_celeba_sample_raw(sample_rows, raw_celeba)
    celeba_points = _run_land5(binary, raw_celeba, len(sample_rows), csv_celeba)
    canonical = np.median(celeba_points.reshape(-1, 5, 2), axis=0)
    canonical = np.clip(canonical, 0.0, 1.0)
    print("[align] canonical 64x64 layout (normalised):")
    print(np.round(canonical, 5))

    rows: list[dict] = []
    fallbacks = 0
    for index, rel in enumerate(rel_paths):
        source_path = LFW / rel
        with Image.open(source_path) as handle:
            source = handle.convert("RGB")
        points = lfw_points[index].reshape(5, 2)
        src_px = np.asarray(CENTER_BOX[:2]) + points * np.asarray(
            [CENTER_BOX[2] - CENTER_BOX[0], CENTER_BOX[3] - CENTER_BOX[1]]
        )
        dst_px = canonical * 64.0
        scale, rotation, translation = _estimate_similarity(src_px, dst_px)
        iod = float(np.linalg.norm(src_px[0] - src_px[1]))
        fallback = False
        if not (0.25 <= scale <= 4.0) or iod < 3.0:
            fallback = True
            fallbacks += 1
            center = source.crop(TIGHT_BOX).resize((64, 64), RESAMPLE)
        else:
            center = None
        aligned = _warp_lfw(source, scale, rotation, translation)
        if fallback:
            aligned = source.crop(TIGHT_BOX).resize((64, 64), RESAMPLE)
        control = source.crop(TIGHT_BOX).resize((64, 64), RESAMPLE)
        out_aligned = _aligned_path("land5", rel)
        out_control = _aligned_path("center", rel)
        out_aligned.parent.mkdir(parents=True, exist_ok=True)
        out_control.parent.mkdir(parents=True, exist_ok=True)
        aligned.save(out_aligned, format="PNG")
        control.save(out_control, format="PNG")
        rows.append(
            {
                "original": f"lfw/lfw_funneled/{rel.as_posix()}",
                "land5": f"lfw_aligned/land5/{rel.with_suffix('.png').as_posix()}",
                "center": f"lfw_aligned/center/{rel.with_suffix('.png').as_posix()}",
                "land5_points_48": [
                    [round(float(x), 6), round(float(y), 6)] for x, y in points
                ],
                "iod_px": round(iod, 4),
                "similarity_scale": round(float(scale), 6),
                "fallback": fallback,
            }
        )
        if (index + 1) % 2000 == 0:
            print(f"[align] {index + 1}/{len(rel_paths)}")
    metadata = {
        "method": "LAND5 INT8 5-point similarity (Umeyama) to median CelebA-aligned LAND5 layout",
        "land5_model": str(MODEL),
        "lfw_source": "lfw/lfw_funneled (250x250)",
        "lfw_center_crop": list(CENTER_BOX),
        "tight_crop": list(TIGHT_BOX),
        "output_size": [64, 64],
        "canonical_mean5_64": [
            [round(float(x), 6), round(float(y), 6)] for x, y in canonical
        ],
        "celeba_sample": len(sample_rows),
        "lfw_images": len(rows),
        "fallbacks": fallbacks,
        "rows": "selftrain/datasets/lfw_alignment_rows.jsonl",
    }
    (DATASETS / "lfw_alignment.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    with (DATASETS / "lfw_alignment_rows.jsonl").open(
        "w", encoding="utf-8", newline="\n"
    ) as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    _preview_alignment(
        original_paths,
        [
            {
                "scale": row["similarity_scale"],
                "iod_px": row["iod_px"],
            }
            for row in rows
        ],
        PREVIEWS / "preview_lfw_alignment.png",
    )
    for path in (raw_lfw, csv_lfw, raw_celeba, csv_celeba):
        try:
            path.unlink()
        except OSError:
            pass
    print(
        f"[align] wrote {len(rows)} LAND5/center crops; fallbacks={fallbacks}; "
        f"canonical={DATASETS / 'lfw_alignment.json'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
