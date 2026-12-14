#!/usr/bin/env python
"""One-shot export-size/MAC probe (random calibration; not a model)."""
from __future__ import annotations

import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
PROJ = HERE.parents[1]
if str(PROJ) not in sys.path:
    sys.path.insert(0, str(PROJ))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import torch

from selftrain.train.export_z8ai import export_model
from nb_model import SPEC, build_nanobird, model_stats


def main() -> int:
    print(model_stats())
    model = build_nanobird()
    gen = torch.Generator().manual_seed(7)
    calib = [torch.rand(4, 3, 48, 64, generator=gen)]
    out = HERE / "_probe_nanobird.z8ai"
    report = export_model(model, SPEC, calib, out, source="size-probe", verify_samples=2)
    print("bytes", report["bytes"], "macs", report["macs"], "layers", report["num_layers"])
    print("scratch", report["scratch_bytes"], "payload", report["payload_bytes"])
    out.unlink(missing_ok=True)
    out.with_suffix(".json").unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
