#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Stage R20 step 1: pcnnp_744 layout, zero-diff round-trip and parity proof.

Run with ``--body v2`` first (the untouched V2 proof) and with
``--body s2b --body-path ...`` after training.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

sys.dont_write_bytecode = True

import numpy as np
import torch
from PIL import Image, ImageOps

HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))

import r20_common as C  # noqa: E402
import r20_exact as X  # noqa: E402
import r20_mirror as M  # noqa: E402


def cub_train_images(n=9):
    rows = C.read_jsonl(C.BIRD_HEAD_ROOT / "bird_head_train.jsonl")
    out = []
    for r in rows:
        p = C.PROJ / r["image_path"]
        if p.is_file():
            out.append(p)
        if len(out) >= n:
            break
    return out


def load_canvas(path):
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        arr = np.asarray(im.resize((384, 256), Image.Resampling.BILINEAR), np.uint8)
    return arr.copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--body", default="v2", choices=["v2", "stock", "s2b"])
    ap.add_argument("--body-path", default="")
    ap.add_argument("--n-parity", type=int, default=10)
    ap.add_argument("--skip-cpu", action="store_true")
    ap.add_argument("--out", default=str(HERE / "eval/r20_verify.json"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    data = C.load_commands()
    if args.body == "v2":
        body, off = C.load_container_body(C.V2_BIN, 0x40)
    elif args.body == "stock":
        body, off = C.load_container_body(C.STOCK_BIN, 0xB0)
    else:
        raw = pathlib.Path(args.body_path).read_bytes()
        if len(raw) == C.BODY_LEN:
            body, off = raw, 0
        else:
            body, off = C.load_container_body(args.body_path)
    sha = C.sha256_bytes(body)
    assert len(body) == C.BODY_LEN

    ops = C.compile_ops(data["events"], body)
    mats = C.matrix_records(ops)
    coverage = C.body_coverage(ops)
    stock, _ = C.load_container_body(C.STOCK_BIN, 0xB0)
    v2, _ = C.load_container_body(C.V2_BIN, 0x40)

    # --- record layout invariants -------------------------------------------
    headers = [int(o["weight_off"], 16) if isinstance(o["weight_off"], str) else o["weight_off"]
               for o in mats]
    unique_w = len(set(headers))
    bias_offs = [o["bias_off"] for o in mats if o["bias_off"] is not None]
    unique_b = len(set(bias_offs))
    # reference bytes are f16-exact by construction
    w, b, meta = C.unpack_weights(body)
    repacked = C.repack_weights(w, b, body)
    roundtrip_diff = sum(1 for x, y in zip(body, repacked) if x != y)
    roundtrip_sha = C.sha256_bytes(repacked)
    f16_ok = True
    for i, o in enumerate(mats):
        f16_ok &= body[o["weight_off"]:o["weight_off"] + 512] == \
            np.float16(w[i]).tobytes()
        if o["bias_off"] is not None:
            f16_ok &= body[o["bias_off"]:o["bias_off"] + 32] == \
                np.float16(b[o["batch"]]).tobytes()

    # --- artifact vs S2b: every non-weight byte must be identical -------------
    s2b_body, _ = C.load_container_body(C.S2B_BIN, 0)
    covered_mask = np.zeros(C.BODY_LEN, bool)
    for o in mats:
        covered_mask[o["weight_off"]:o["weight_off"] + 512] = True
        if o["bias_off"] is not None:
            covered_mask[o["bias_off"]:o["bias_off"] + 32] = True
    a = np.frombuffer(body, np.uint8)
    b = np.frombuffer(s2b_body, np.uint8)
    outside_diff = int(np.sum((a != b) & (~covered_mask)))
    inside_diff = int(np.sum((a != b) & covered_mask))

    # --- V2 vs stock classification ------------------------------------------
    v2_diff = {}
    if args.body == "v2":
        w2, b2, _ = C.unpack_weights(v2)
        ws, bs, _ = C.unpack_weights(stock)
        covered = np.zeros(C.BODY_LEN, bool)
        for o in mats:
            covered[o["weight_off"]:o["weight_off"] + 512] = True
            if o["bias_off"] is not None:
                covered[o["bias_off"]:o["bias_off"] + 32] = True
        all_diff = np.array([i for i in range(C.BODY_LEN) if v2[i] != stock[i]], np.int64)
        inside = int(covered[all_diff].sum())
        v2_diff = {
            "byte_positions": int(all_diff.size),
            "inside_referenced_spans": inside,
            "outside_referenced_spans": int(all_diff.size - inside),
            "weight_blocks_changed": int(np.sum(np.any(w2 != ws, axis=(1, 2)))),
            "bias_blocks_changed": int(np.sum(np.any(b2 != bs, axis=1))),
            "all_2941_weight_blocks_changed": bool(np.all(np.any(w2 != ws, axis=(1, 2)))),
            "all_114_bias_blocks_changed": bool(np.all(np.any(b2 != bs, axis=1))),
            "max_abs_weight_delta": float(np.abs(w2 - ws).max()),
        }

    # --- import checks and 10-image parity -----------------------------------
    rng = np.random.default_rng(20261210)
    canvases = [load_canvas(p) for p in cub_train_images(args.n_parity - 1)]
    # include the public synthetic fixture as the 10th image (no test frames)
    raw = (C.REF / "fixtures/stripe/input-chw-u8.bin").read_bytes()
    stripe = np.frombuffer(raw, np.uint8).reshape(3, 256, 384).transpose(1, 2, 0).copy()
    canvases.append(stripe)
    assert len(canvases) == args.n_parity

    runner = X.ExactRunner(body)
    gpu_f, gpu_c, gpu_r = runner.heads(canvases)

    cpu_result = {"ran": False, "n": 0, "max_abs_diff": None,
                  "fine_bit_differences": None, "coarse_bit_differences": None}
    if not args.skip_cpu:
        import core  # noqa: F401
        cpu = X.CpuCoreRunner(body)
        cpuf, cpuc = [], []
        for i, canvas in enumerate(canvases):
            f, c = cpu.heads(canvas)
            cpuf.append(f)
            cpuc.append(c)
        cpuf = np.stack(cpuf)
        cpuc = np.stack(cpuc)
        fb = gpu_f.astype(np.float16).view(np.uint16)
        cb = gpu_c.astype(np.float16).view(np.uint16)
        efb = cpuf.astype(np.float16).view(np.uint16)
        ecb = cpuc.astype(np.float16).view(np.uint16)
        cpu_result = {
            "ran": True, "n": len(canvases),
            "max_abs_diff": float(max(np.abs(gpu_f - cpuf).max(),
                                      np.abs(gpu_c - cpuc).max())),
            "fine_bit_differences": int((fb != efb).sum()),
            "coarse_bit_differences": int((cb != ecb).sum()),
            "record_sequences_equal": gpu_r == [
                [[int(v) for v in r[:6]] for r in
                 runner.rb.decode_heads(runner.consumer,
                                        torch.from_numpy(cpuf[i:i + 1]).half(),
                                        torch.from_numpy(cpuc[i:i + 1]).half())]
                for i in range(len(canvases))],
        }

    # --- mirror parity -------------------------------------------------------
    mirror = M.PhysicalMirror(body, device="cuda")
    px = C._input_batch(canvases) if hasattr(C, "_input_batch") else None
    import run_benchmark as rb
    pix = rb._input_batch(canvases)
    with torch.inference_mode():
        mf, mc = mirror(pix, qat=False)
    mf = mf.float().cpu().numpy()
    mc = mc.float().cpu().numpy()
    mirror_max = float(max(np.abs(mf - gpu_f).max(), np.abs(mc - gpu_c).max()))
    mirror_mean = float(max(np.abs(mf - gpu_f).mean(), np.abs(mc - gpu_c).mean()))
    rec_mirror = []
    for i in range(len(canvases)):
        rec_mirror.append(runner.rb.decode_heads(
            runner.consumer, torch.from_numpy(mf[i:i + 1]).half(),
            torch.from_numpy(mc[i:i + 1]).half()))
    rec_mirror = [[[int(v) for v in r[:6]] for r in rr] for rr in rec_mirror]
    # compare the top record (centre/size) and the record-set count
    top_match = 0
    for a, b in zip(gpu_r, rec_mirror):
        if a and b:
            if abs(a[0][0] - b[0][0]) <= 2 and abs(a[0][1] - b[0][1]) <= 2 \
                    and abs(a[0][2] - b[0][2]) <= 2 and abs(a[0][3] - b[0][3]) <= 2:
                top_match += 1
        elif not a and not b:
            top_match += 1

    expected = (C.V2_BODY_SHA if args.body == "v2" else
                C.STOCK_BODY_SHA if args.body == "stock" else None)
    payload = {
        "schema": "stage-r20/verify-v1",
        "body": args.body,
        "body_path": str(args.body_path) if args.body == "s2b" else (
            str(C.V2_BIN) if args.body == "v2" else str(C.STOCK_BIN)),
        "body_offset": off,
        "body_bytes": len(body),
        "body_sha256": sha,
        "expected_sha256": expected,
        "sha_matches_expected": (sha == expected) if expected else None,
        "sha_matches_path_bytes": (
            sha == C.sha256_bytes(pathlib.Path(args.body_path).read_bytes())
            if args.body == "s2b" else None),
        "layout": {
            "n_matrix": len(mats), "n_batches": 114,
            "n_unique_weight_spans": unique_w, "n_unique_bias_spans": unique_b,
            "matrix_bytes": sorted({512}),
            "bias_bytes": sorted({32}),
            "coverage": coverage,
            "first_weight_offset": int(min(headers)),
            "last_weight_end": int(max(headers) + 512),
            "roundtrip_byte_differences": roundtrip_diff,
            "roundtrip_sha256": roundtrip_sha,
            "roundtrip_sha_match": roundtrip_sha == sha,
            "all_weight_bias_spans_are_exact_f16": bool(f16_ok),
            "vs_s2b_byte_differences_outside_weight_spans": outside_diff,
            "vs_s2b_byte_differences_inside_weight_spans": inside_diff,
            "vs_s2b_instruction_layout_identical": outside_diff == 0,
        },
        "v2_vs_stock": v2_diff,
        "cpu_unmodified_core": cpu_result,
        "mirror": {
            "n": len(canvases),
            "max_abs_head_diff_vs_exact": mirror_max,
            "mean_abs_head_diff_vs_exact": mirror_mean,
            "top_record_within_2px": int(top_match),
            "top_record_match_pct": round(100.0 * top_match / len(canvases), 2),
            "record_counts_exact": [len(r) for r in gpu_r],
            "record_counts_mirror": [len(r) for r in rec_mirror],
        },
        "wall_s": round(time.perf_counter() - t0, 2),
        "cuda": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "torch": torch.__version__,
    }
    C.write_json(args.out, payload)
    print(json.dumps(payload, indent=2)[:4000])
    print(f"[saved] {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

