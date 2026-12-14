#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build deterministic Stage-2A test vectors from real held-out samples.

Categories (16 real 96x64 crops):
  4 clean test birds
  4 severe-backlit val birds
  4 7 px-motion val birds
  4 test hard negatives

Also builds four real-frame RGB/NV12 crop vectors and pure-integer safe-policy
vectors.  The expected 82 Q12 outputs come from the verified .z8ai through the
reference C engine, not from the new ROM runtime.
"""

from __future__ import annotations

import json
import pathlib
import struct
import subprocess
import sys

sys.dont_write_bytecode = True

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
MODULE = ROOT / "selftrain" / "z8_fw_module"
VEC = MODULE / "vectors"
BUILD = MODULE / "build"
MODEL = ROOT / "selftrain" / "artifacts" / "bird_refine_headzoom.z8ai"
CLANG = "/root/z8-work/llvm21/bin/clang"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from selftrain.train.bird_head_dataset import BirdHeadZoomDataset  # noqa: E402
from selftrain.tools import stress_bird_headzoom as stress  # noqa: E402
from selftrain.train.simcc import decode_int_q16  # noqa: E402

sys.path.insert(0, str(ROOT / "bench_v2_v3"))
import run_benchmark as B  # noqa: E402

VEC.mkdir(parents=True, exist_ok=True)
BUILD.mkdir(parents=True, exist_ok=True)


def wsl(command: str, timeout: int = 600) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["wsl", "-d", "z8build", "--", "bash", "-lc", command],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
    )


def to_wsl(path: pathlib.Path) -> str:
    text = str(path.resolve())
    return "/mnt/" + text[0].lower() + "/" + text[3:].replace("\\", "/")


def rgb_from_item(item) -> np.ndarray:
    image = item["image"].permute(1, 2, 0).numpy()
    return np.clip(np.rint(image * 255.0), 0, 255).astype(np.uint8)


def collect_samples():
    test = BirdHeadZoomDataset("test", augment=False)
    val = BirdHeadZoomDataset("val", augment=False)
    test_pos = [
        index for index, row in enumerate(test.rows)
        if int(row.get("label", 1)) == 1 and int(row.get("eye_visible", 1)) == 1
    ][:4]
    test_neg = [
        index for index, row in enumerate(test.rows)
        if int(row.get("label", 1)) == 0
    ]
    # deterministic spread across the three hard-negative sources
    neg_by_source = {}
    for index, row in enumerate(test.rows):
        if int(row.get("label", 1)) == 0:
            neg_by_source.setdefault(str(row.get("source")), []).append(index)
    chosen_neg = []
    for source in ("v2_fp_mine", "cub_nonhead_body_branch", "coco_nonbird"):
        pool = neg_by_source[source]
        chosen_neg.extend(pool[:1])
    chosen_neg.extend(test_neg[:1])
    chosen_neg = chosen_neg[:4]
    val_visible = [
        index for index, row in enumerate(val.rows)
        if int(row.get("label", 1)) == 1 and int(row.get("eye_visible", 1)) == 1
    ]
    backlit = [rgb_from_item(val[index]) for index in val_visible[:4]]
    motion = [rgb_from_item(val[index]) for index in val_visible[4:6]]
    lowlight = [
        B.apply_lowlight(rgb_from_item(val[index]), -1.5, 0.006, 0.003, 1234 + i)
        for i, index in enumerate((val_visible[14], val_visible[6]))
    ]
    samples = [rgb_from_item(test[index]) for index in test_pos]
    samples += [stress.backlit_stress(image) for image in backlit]
    samples += [stress.motion_stress(image) for image in motion]
    samples += lowlight
    samples += [rgb_from_item(test[index]) for index in chosen_neg]
    labels = [
        "clean", "clean", "clean", "clean",
        "backlit", "backlit", "backlit", "backlit",
        "motion_7px", "motion_7px",
        "lowlight", "lowlight",
        "hard_negative", "hard_negative", "hard_negative", "hard_negative",
    ]
    assert len(samples) == 16
    return samples, labels


def peak_stats(row: np.ndarray) -> tuple[int, int]:
    values = []
    for start, bins in ((2, 48), (2 + 48, 32)):
        v = np.asarray(row[start:start + bins], dtype=np.int64)
        ix = int(np.argmax(v))
        top = int(v[ix])
        neigh = []
        if ix > 0:
            neigh.append(int(v[ix - 1]))
        if ix + 1 < bins:
            neigh.append(int(v[ix + 1]))
        curvature = top - max(neigh) if neigh else top
        second = max((int(v[j]) for j in range(bins) if abs(j - ix) > 1), default=top)
        values.append((curvature, top - second))
    return min(x[0] for x in values), min(x[1] for x in values)


def project(value_q16: int, origin_q16: int, size_q16: int) -> int:
    return origin_q16 + ((value_q16 * size_q16 + 32768) >> 16)


def build_policy(expected: np.ndarray):
    records = []
    roi = (80 << 16, 50 << 16, 160 << 16, 107 << 16)
    for i in range(16):
        row = expected[i]
        # Simulate a 744 miss on two backlit (4,6) and one lowlight (10)
        # crop to exercise the recovery path on real bird heads, plus the
        # four hard negatives (12..15) which must stay unlocked.
        present = 0 if i in (4, 6, 10, 12, 13, 14, 15) else 1
        score = 900 if present else 0
        raw_x = (100 + i * 3) << 16
        raw_y = (80 + i * 2) << 16
        curvature, margin = peak_stats(row)
        gate = curvature >= 256 and margin >= 256
        logit = int(row[0])
        x_q16, y_q16 = decode_int_q16(row[2:50], row[50:82])[0]
        refined = bool(present and logit >= -2535 and gate)
        recovered = bool((not present) and logit >= 2536 and gate)
        locked = bool(present or recovered)
        if present:
            if refined:
                eye_x = project(int(x_q16), roi[0], roi[2])
                eye_y = project(int(y_q16), roi[1], roi[3])
            else:
                eye_x, eye_y = raw_x, raw_y
        elif recovered:
            eye_x = project(int(x_q16), roi[0], roi[2])
            eye_y = project(int(y_q16), roi[1], roi[3])
        else:
            eye_x = eye_y = 0
        records.append(
            [
                present, score, raw_x, raw_y,
                roi[0], roi[1], roi[2], roi[3],
                int(locked), int(refined), int(recovered), eye_x, eye_y,
            ]
        )
    return np.asarray(records, dtype=np.int32), roi


# --- integer cropper references (mirror runtime) ---------------------------


def sample_rgb(frame, w, h, stride, channel, x_q16, y_q16):
    if x_q16 < 0:
        x_q16 = 0
    if y_q16 < 0:
        y_q16 = 0
    flat = frame.reshape(-1)
    ix = min(int(x_q16 >> 16), w - 1)
    iy = min(int(y_q16 >> 16), h - 1)
    fx = int(x_q16 & 0xFFFF)
    fy = int(y_q16 & 0xFFFF)
    p00 = int(flat[iy * stride + ix * 3 + channel])
    p01 = int(flat[iy * stride + (ix + 1) * 3 + channel]) if ix + 1 < w else p00
    p10 = int(flat[(iy + 1) * stride + ix * 3 + channel]) if iy + 1 < h else p00
    p11 = int(flat[(iy + 1) * stride + (ix + 1) * 3 + channel]) if (iy + 1 < h and ix + 1 < w) else p10
    top = (p00 * (65536 - fx) + p01 * fx + 32768) >> 16
    bottom = (p10 * (65536 - fx) + p11 * fx + 32768) >> 16
    return (top * (65536 - fy) + bottom * fy + 32768) >> 16


def crop_rgb_ref(frame, w, h, box):
    x0, y0, x1, y1 = box
    sw, sh = x1 - x0, y1 - y0
    out = np.empty((64, 96, 3), dtype=np.uint8)
    for oy in range(64):
        sy = y0 + ((2 * oy + 1) * sh) // 128
        for ox in range(96):
            sx = x0 + ((2 * ox + 1) * sw) // 192
            for ch in range(3):
                out[oy, ox, ch] = sample_rgb(frame, w, h, w * 3, ch, sx, sy)
    return out


def sample_plane(plane, w, h, stride, x_q16, y_q16):
    if x_q16 < 0:
        x_q16 = 0
    if y_q16 < 0:
        y_q16 = 0
    flat = plane.reshape(-1)
    ix = min(int(x_q16 >> 16), w - 1)
    iy = min(int(y_q16 >> 16), h - 1)
    fx = int(x_q16 & 0xFFFF)
    fy = int(y_q16 & 0xFFFF)
    p00 = int(flat[iy * stride + ix])
    p01 = int(flat[iy * stride + ix + 1]) if ix + 1 < w else p00
    p10 = int(flat[(iy + 1) * stride + ix]) if iy + 1 < h else p00
    p11 = int(flat[(iy + 1) * stride + ix + 1]) if (iy + 1 < h and ix + 1 < w) else p10
    top = (p00 * (65536 - fx) + p01 * fx + 32768) >> 16
    bottom = (p10 * (65536 - fx) + p11 * fx + 32768) >> 16
    return (top * (65536 - fy) + bottom * fy + 32768) >> 16


def sample_uv(uv, w, h, stride, comp, x_q16, y_q16):
    if x_q16 < 0:
        x_q16 = 0
    if y_q16 < 0:
        y_q16 = 0
    flat = uv.reshape(-1)
    ix = min(int(x_q16 >> 16), w - 1)
    iy = min(int(y_q16 >> 16), h - 1)
    fx = int(x_q16 & 0xFFFF)
    fy = int(y_q16 & 0xFFFF)
    p00 = int(flat[iy * stride + ix * 2 + comp])
    p01 = int(flat[iy * stride + (ix + 1) * 2 + comp]) if ix + 1 < w else p00
    p10 = int(flat[(iy + 1) * stride + ix * 2 + comp]) if iy + 1 < h else p00
    p11 = int(flat[(iy + 1) * stride + (ix + 1) * 2 + comp]) if (iy + 1 < h and ix + 1 < w) else p10
    top = (p00 * (65536 - fx) + p01 * fx + 32768) >> 16
    bottom = (p10 * (65536 - fx) + p11 * fx + 32768) >> 16
    return (top * (65536 - fy) + bottom * fy + 32768) >> 16


def rgb_to_nv12(rgb):
    h, w = rgb.shape[:2]
    y = np.empty((h, w), np.uint8)
    u = np.empty((h // 2, w // 2), np.uint8)
    v = np.empty((h // 2, w // 2), np.uint8)
    for yy in range(h):
        for xx in range(w):
            r, g, b = (int(v) for v in rgb[yy, xx])
            yv = ((77 * r + 150 * g + 29 * b + 128) >> 8) + 16
            y[yy, xx] = min(235, max(16, yv))
    for yy in range(0, h, 2):
        for xx in range(0, w, 2):
            us = []
            vs = []
            for dy in (0, 1):
                for dx in (0, 1):
                    r, g, b = (int(v) for v in rgb[yy + dy, xx + dx])
                    us.append(((-43 * r - 85 * g + 128 * b + 128) >> 8) + 128)
                    vs.append(((128 * r - 107 * g - 21 * b + 128) >> 8) + 128)
            u[yy // 2, xx // 2] = min(240, max(16, (sum(us) + 2) >> 2))
            v[yy // 2, xx // 2] = min(240, max(16, (sum(vs) + 2) >> 2))
    uv = np.empty((h // 2, w // 2, 2), np.uint8)
    uv[:, :, 0] = u
    uv[:, :, 1] = v
    return y, uv


def crop_nv12_ref(y, uv, box):
    h, w = y.shape
    x0, y0, x1, y1 = box
    sw, sh = x1 - x0, y1 - y0
    out = np.empty((64, 96, 3), dtype=np.uint8)
    for oy in range(64):
        sy = y0 + ((2 * oy + 1) * sh) // 128
        for ox in range(96):
            sx = x0 + ((2 * ox + 1) * sw) // 192
            yy = sample_plane(y, w, h, w, sx, sy)
            uu = sample_uv(uv, w // 2, h // 2, w, 0, sx // 2, sy // 2)
            vv = sample_uv(uv, w // 2, h // 2, w, 1, sx // 2, sy // 2)
            c, d, e = yy - 16, uu - 128, vv - 128
            r = (298 * c + 409 * e + 128) >> 8
            g = (298 * c - 100 * d - 208 * e + 128) >> 8
            b = (298 * c + 516 * d + 128) >> 8
            out[oy, ox] = [min(255, max(0, r)), min(255, max(0, g)), min(255, max(0, b))]
    return out


def main() -> int:
    samples, labels = collect_samples()
    sample_bytes = b"".join(np.ascontiguousarray(x).tobytes() for x in samples)
    (VEC / "samples.bin").write_bytes(sample_bytes)

    # Reference .z8ai batch evaluator, compiled from the read-only engine.
    ref_bin = BUILD / "ref_batch"
    cmd = (
        f"cd {to_wsl(ROOT / 'selftrain' / 'c_engine')} && "
        f"{CLANG} -std=c11 -O2 -I. test_batch.c z8ai_infer.c "
        f"-o {to_wsl(ref_bin)}"
    )
    result = wsl(cmd)
    if result.returncode != 0:
        raise RuntimeError(result.stderr)
    raw_wsl = to_wsl(VEC / "samples.bin")
    csv_wsl = to_wsl(VEC / "expected.csv")
    model_wsl = to_wsl(MODEL)
    result = wsl(
        f"cd {to_wsl(BUILD)} && {to_wsl(ref_bin)} {model_wsl} {raw_wsl} 16 {csv_wsl} 100"
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr)
    data = np.loadtxt(VEC / "expected.csv", delimiter=",", skiprows=1)
    expected = data[:, 1:].astype(np.int32)
    assert expected.shape == (16, 82)
    (VEC / "expected.bin").write_bytes(expected.astype("<i4").tobytes())
    crc = np.asarray(
        [__import__("zlib").crc32(row.astype("<i4").tobytes()) & 0xFFFFFFFF for row in expected],
        dtype=np.uint32,
    )
    (VEC / "expected_crc.bin").write_bytes(crc.astype("<u4").tobytes())
    policy, roi = build_policy(expected)
    (VEC / "policy.bin").write_bytes(policy.astype("<i4").tobytes())
    (VEC / "roi.bin").write_bytes(np.asarray(roi, dtype="<i4").tobytes())

    # Real 96x64 frames and integer RGB/NV12 crop references.
    frame_boxes = [
        (0 << 16, 0 << 16, 96 << 16, 64 << 16),
        (8 << 16, 8 << 16, 88 << 16, 56 << 16),
        (12 << 16, 4 << 16, 84 << 16, 60 << 16),
        (4 << 16, 12 << 16, 92 << 16, 52 << 16),
    ]
    frames = [samples[0], samples[4], samples[8], samples[12]]
    boxes = np.asarray(frame_boxes, dtype=np.int32)
    (VEC / "frames.bin").write_bytes(b"".join(np.ascontiguousarray(x).tobytes() for x in frames))
    (VEC / "boxes.bin").write_bytes(boxes.astype("<i4").tobytes())
    expected_rgb = []
    expected_nv12 = []
    nv12_blob = bytearray()
    for frame, box in zip(frames, frame_boxes):
        expected_rgb.append(crop_rgb_ref(frame, 96, 64, box))
        y, uv = rgb_to_nv12(frame)
        nv12_blob.extend(y.tobytes())
        nv12_blob.extend(uv.tobytes())
        expected_nv12.append(crop_nv12_ref(y, uv, box))
    (VEC / "expected_rgb.bin").write_bytes(b"".join(x.tobytes() for x in expected_rgb))
    (VEC / "expected_nv12.bin").write_bytes(b"".join(x.tobytes() for x in expected_nv12))
    (VEC / "nv12.bin").write_bytes(bytes(nv12_blob))

    # --- make_roi reference ---
    box = np.asarray([200 << 16, 120 << 16, 60 << 16, 40 << 16], dtype=np.int32)
    head_w, head_h = int(box[2]), int(box[3])
    span = max(head_w, (head_h * 3) // 2)
    cw = (span * 50) // 29
    ch = (cw * 2) // 3
    x0 = int(box[0]) - cw // 2
    y0 = int(box[1]) - ch // 2
    fw, fh = 384 << 16, 256 << 16
    if cw <= fw:
        x0 = max(0, min(x0, fw - cw))
    else:
        x0, cw = 0, fw
    if ch <= fh:
        y0 = max(0, min(y0, fh - ch))
    else:
        y0, ch = 0, fh
    roi_expected = np.asarray([384, 256, x0, y0, cw, ch], dtype=np.int32)
    (VEC / "roi_case.bin").write_bytes(box.astype("<i4").tobytes())
    (VEC / "roi_expected.bin").write_bytes(roi_expected.astype("<i4").tobytes())

    meta = {
        "samples": 16,
        "labels": labels,
        "model": str(MODEL),
        "expected_sha256": __import__("hashlib").sha256((VEC / "expected.bin").read_bytes()).hexdigest(),
        "policy_records": 16,
        "crop_frames": 4,
        "notes": "Real held-out test/val crops; expected 82 Q12 from reference C engine .z8ai.",
    }
    (VEC / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
