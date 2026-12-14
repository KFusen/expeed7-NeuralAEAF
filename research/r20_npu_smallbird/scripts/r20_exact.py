#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Exact EXPEED 7 pcnnp_744 execution helpers for Stage R20.

The GPU path is the published bit-exact CUDA port from
``bench_v2_v3/run_benchmark.py`` (imported read-only).  The CPU path is the
*unmodified* public ``repos/e7-bird-network`` module, instantiated with the
stock body and then fed the 2941 weights / 114 biases of any 1,543,726-byte
body through its own ``events`` structure.  That is exactly how the public
emulator has been used for V2/V3 since Stage 1.
"""
from __future__ import annotations

import ctypes as C
import os
import pathlib
import sys

import numpy as np
import torch

sys.dont_write_bytecode = True

HERE = pathlib.Path(__file__).resolve().parents[1]
PROJ = HERE.parents[1]
sys.path.insert(0, str(HERE / "scripts"))
sys.path.insert(0, str(PROJ / "bench_v2_v3"))
sys.path.insert(0, str(PROJ / "repos/e7-bird-network"))

import r20_common as Cm  # noqa: E402


def _load_cuda_lib():
    import run_benchmark as rb
    if not Cm.PHYSCUDA_DLL.is_file():
        raise FileNotFoundError(Cm.PHYSCUDA_DLL)
    lib = C.CDLL(str(Cm.PHYSCUDA_DLL))
    lib.phys_matrix_accum.restype = C.c_int
    lib.phys_matrix_accum.argtypes = [C.c_void_p] * 5 + [C.c_int] * 16 + [C.c_void_p] * 3
    return rb, lib


class ExactRunner:
    """Batched exact CUDA physical stream + Nikon reference decoder."""

    def __init__(self, body: bytes, batch=8):
        self.rb, self.lib = _load_cuda_lib()
        self.body = bytes(body)
        self.sha = Cm.sha256_bytes(self.body)
        self.stream = self.rb.CudaPhysicalStream(self.body, self.lib)
        from consumer import Consumer
        self.consumer = Consumer()
        self.batch = batch

    def heads(self, canvases, batch=None):
        """canvases: list of HxWx3 uint8.  Returns (fine, coarse, records)."""
        batch = batch or self.batch
        out_f, out_c, out_r = [], [], []
        for s in range(0, len(canvases), batch):
            block = canvases[s:s + batch]
            px = self.rb._input_batch(block)
            with torch.inference_mode():
                fine, coarse = self.stream(px)
            for i in range(len(block)):
                out_f.append(fine[i].float().cpu().numpy())
                out_c.append(coarse[i].float().cpu().numpy())
                recs = self.rb.decode_heads(self.consumer, fine[i:i + 1],
                                            coarse[i:i + 1])
                out_r.append([[int(v) for v in r[:6]] for r in recs])
        return np.stack(out_f), np.stack(out_c), out_r


def _input_batch(canvases):
    import run_benchmark as rb
    return rb._input_batch(canvases)


def load_body(name: str) -> bytes:
    specs = {
        "stock": (Cm.STOCK_BIN, 0xB0),
        "v2": (Cm.V2_BIN, 0x40),
        "v3": (Cm.V3_BIN, 0x40),
        "s2b": (Cm.S2B_BIN, 0),
    }
    path, off = specs[name]
    body, _ = Cm.load_container_body(path, off)
    return body


class CpuCoreRunner:
    """Unmodified repos/e7-bird-network CPU core fed an arbitrary body."""

    def __init__(self, body: bytes):
        import core  # unmodified public module
        self.body = bytes(body)
        self.stream = core.PhysicalStream()
        for _, kind, v in self.stream.events:
            if kind != "matrix":
                continue
            b = v["block"]
            off = int(b["data_body_offset"], 16)
            v["weight"] = torch.from_numpy(
                np.frombuffer(self.body, "<f2", 256, off)
                .astype(np.float32).reshape(16, 16).copy())
            boff = b["bias_body_offset"]
            if boff:
                v["bias"] = torch.from_numpy(
                    np.frombuffer(self.body, "<f2", 16, int(boff, 16))
                    .astype(np.float32).copy())
            else:
                v["bias"] = None

    def heads(self, canvas: np.ndarray):
        arr = np.ascontiguousarray(canvas.transpose(2, 0, 1), np.uint8)
        px = torch.from_numpy(arr.astype(np.float32) / 256.0)[None]
        with torch.inference_mode():
            fine, coarse = self.stream(px)
        return fine[0].float().numpy(), coarse[0].float().numpy()


__all__ = ["ExactRunner", "CpuCoreRunner", "load_body", "load_body"]

