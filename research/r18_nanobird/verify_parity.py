#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Bit-exact parity: Python Z8AI reference vs x86_64 c_engine vs aarch64 NEON.

Inputs are held-out crops (CUB test + hard-negative test), never training data.
The aarch64 harness links the scalar c_engine and the stage-R16 ARMv8.0 NEON
kernel into one binary and reports their own max_abs_diff.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
PROJ = HERE.parents[1]
if str(PROJ) not in sys.path:
    sys.path.insert(0, str(PROJ))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from selftrain.format.z8ai_format import infer_z8ai_ref, unpack_z8ai  # noqa: E402
from nb_common import sha256_file  # noqa: E402
from nb_data import load_cub1200, load_neg_test  # noqa: E402

WSL_DISTRO = "z8build"


def build_inputs(n_pos: int = 24, n_neg: int = 24) -> np.ndarray:
    cub = load_cub1200()
    neg = load_neg_test()
    pos = cub["images"][:n_pos]
    negs = neg["images"][:n_neg]
    return np.concatenate([pos, negs], 0)


def write_input_bin(path: pathlib.Path, images: np.ndarray) -> None:
    n, h, w, c = images.shape
    with path.open("wb") as f:
        f.write(np.asarray([n, w, h, c], "<u4").tobytes())
        f.write(np.ascontiguousarray(images, np.uint8).tobytes())


def python_reference(blob: bytes) -> np.ndarray:
    images = build_inputs()
    outputs = []
    for i, rgb in enumerate(images):
        result = infer_z8ai_ref(blob, np.ascontiguousarray(rgb, np.uint8))
        outputs.append(np.asarray(result.output, np.int32))
        if (i + 1) % 8 == 0:
            print(f"[python-ref] {i + 1}/{len(images)}", flush=True)
    return np.stack(outputs, 0)


def run(cmd: list[str]) -> str:
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"command failed rc={proc.returncode}\n{cmd}\n{proc.stdout}\n{proc.stderr}"
        )
    return proc.stdout


def to_wsl(path: pathlib.Path) -> str:
    p = path.resolve()
    drive = p.drive[0].lower()
    rest = str(p)[2:].replace("\\", "/")
    return f"/mnt/{drive}{rest}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(HERE / "z8_nanobird.z8ai"))
    ap.add_argument("--out", default=str(HERE / "eval/parity.json"))
    args = ap.parse_args(argv)

    model_path = pathlib.Path(args.model)
    blob = model_path.read_bytes()
    parsed = unpack_z8ai(blob)
    print(
        f"[model] {len(blob)} B sha={sha256_file(model_path)[:16]} "
        f"in={parsed.header.in_w}x{parsed.header.in_h}x{parsed.header.in_c} "
        f"out={parsed.header.out_dim} layers={parsed.header.num_layers}"
    )

    images = build_inputs()
    in_bin = HERE / "eval/parity_inputs.bin"
    write_input_bin(in_bin, images)
    ref_path = HERE / "eval/parity_ref.npy"
    if ref_path.exists():
        ref = np.load(ref_path)
        if ref.shape[0] != images.shape[0]:
            ref_path.unlink()
    if not ref_path.exists():
        ref = python_reference(blob)
        np.save(ref_path, ref)
    print(f"[ref] python shape={ref.shape}")

    x86_out = HERE / "eval/parity_out_x86.bin"
    x86_log = run(
        [str(HERE / "build/nb_parity_x86.exe"), str(model_path), str(in_bin), str(x86_out)]
    )
    print("[x86]", x86_log.strip().replace("\n", " | "))
    x86 = np.fromfile(x86_out, dtype=np.int32).reshape(ref.shape)

    a64_out = HERE / "eval/parity_out_aarch64.bin"
    stage_wsl = to_wsl(HERE)
    cmd = (
        f"cd {stage_wsl} && qemu-aarch64 build/nb_parity_aarch64 "
        f"{to_wsl(model_path)} {to_wsl(in_bin)} {to_wsl(a64_out)}"
    )
    a64_log = run(["wsl", "-d", WSL_DISTRO, "-e", "bash", "-lc", cmd])
    print("[aarch64]", a64_log.strip().replace("\n", " | "))
    a64 = np.fromfile(a64_out, dtype=np.int32).reshape(ref.shape)

    d_x86 = int(np.max(np.abs(x86.astype(np.int64) - ref.astype(np.int64))))
    d_a64 = int(np.max(np.abs(a64.astype(np.int64) - ref.astype(np.int64))))
    d_x86_a64 = int(np.max(np.abs(x86.astype(np.int64) - a64.astype(np.int64))))
    report = {
        "model": str(model_path),
        "model_sha256": sha256_file(model_path),
        "model_bytes": len(blob),
        "in_w": int(parsed.header.in_w),
        "in_h": int(parsed.header.in_h),
        "out_dim": int(parsed.header.out_dim),
        "samples": int(ref.shape[0]),
        "python_vs_x86_max_abs_diff": d_x86,
        "python_vs_aarch64_neon_max_abs_diff": d_a64,
        "x86_vs_aarch64_neon_max_abs_diff": d_x86_a64,
        "aarch64_harness": a64_log.strip(),
        "x86_harness": x86_log.strip(),
        "pass": bool(d_x86 == 0 and d_a64 == 0 and d_x86_a64 == 0),
    }
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in report if k.endswith("diff") or k == "pass"}, indent=2))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
