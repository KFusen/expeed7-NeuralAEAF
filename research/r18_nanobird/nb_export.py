#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Export a trained Z8-NanoBird checkpoint to the Z8AI v1 container.

Calibration uses only official-train crops (never val/test/645/parrot).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import torch

HERE = pathlib.Path(__file__).resolve().parent
PROJ = HERE.parents[1]
if str(PROJ) not in sys.path:
    sys.path.insert(0, str(PROJ))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from selftrain.train.export_z8ai import export_model  # noqa: E402
from selftrain.train.bird_head_dataset import BirdHeadZoomDataset  # noqa: E402
from nb_model import build_model, model_stats, spec_for  # noqa: E402


def load_model(checkpoint: pathlib.Path, arch: str = "base", random_init: bool = False):
    model = build_model(arch)
    if not random_init:
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        state = payload.get("model_state", payload)
        missing, unexpected = model.load_state_dict(state, strict=False)
        bad = [k for k in missing if ".bn." not in k]
        if unexpected or bad:
            raise RuntimeError(f"checkpoint mismatch missing={bad} unexpected={unexpected}")
        qat = bool(payload.get("qat", False))
        print(f"[export] loaded {checkpoint} epoch={payload.get('epoch')} qat={qat}")
    model.eval()
    return model


@torch.no_grad()
def calibration_batches(n_pos: int, n_neg: int) -> list[torch.Tensor]:
    ds = BirdHeadZoomDataset(
        "train",
        out_w=64,
        out_h=48,
        negative_fraction=None,
        augment=False,
        seed=0xB12D,
    )
    rows = ds.positive_rows[:n_pos] + ds.negative_rows[:n_neg]
    images = []
    for row in rows:
        label = int(row.get("label", 1))
        ds.rows = [row]
        sample = ds[0]
        images.append(sample["image"])
        if label != int(sample["meta"]["label"]):
            raise RuntimeError("calibration label mismatch")
    tensor = torch.stack(images, 0)
    return [tensor[i : i + 8] for i in range(0, tensor.shape[0], 8)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(HERE / "checkpoints/nanobird_best_qat.pt"))
    ap.add_argument("--out", default=str(HERE / "z8_nanobird.z8ai"))
    ap.add_argument("--calib-pos", type=int, default=192)
    ap.add_argument("--calib-neg", type=int, default=192)
    ap.add_argument("--verify-samples", type=int, default=16)
    ap.add_argument("--random-init", action="store_true")
    ap.add_argument("--arch", choices=("base", "fine"), default="base")
    args = ap.parse_args(argv)

    spec = spec_for(args.arch)
    print(f"[stats] arch={args.arch} {json.dumps(model_stats(args.arch))}")
    model = load_model(pathlib.Path(args.checkpoint), args.arch, args.random_init)
    batches = calibration_batches(args.calib_pos, args.calib_neg)
    print(f"[calib] {sum(int(b.shape[0]) for b in batches)} official-train crops")
    report = export_model(
        model,
        spec,
        batches,
        args.out,
        source=args.checkpoint,
        verify_samples=args.verify_samples,
    )
    (HERE / "eval").mkdir(exist_ok=True)
    (HERE / "eval/export.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(
        "[export] bytes=%d macs=%d layers=%d sha=%s fp32_int8_max=%s"
        % (
            report["bytes"],
            report["macs"],
            report["num_layers"],
            report["sha256"][:16],
            report["fp32_int8"]["max_abs"],
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
