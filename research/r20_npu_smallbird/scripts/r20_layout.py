#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Stage R20: parse the pcnnp_744 command stream / body into a logical graph.

Read-only w.r.t. every directory except stage_s2b_npu_distill/.  The parsed
graph is used to (a) prove the body is a flat array of 16x16 f16 matrices with
fixed offsets and (b) build a differentiable torch mirror.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
from collections import Counter, defaultdict

sys.dont_write_bytecode = True

import numpy as np

HERE = pathlib.Path(__file__).resolve().parents[1]
PROJ = HERE.parents[1]
REF = PROJ / "repos/e7-bird-network"
BODY_LEN = 1543726
STOCK = PROJ / "repos/expeed7-models/e7_weights/ipu/pcnnp_744_bird.bin"
V2 = PROJ / "repos/expeed7-models/optimized_models/ipu/PCNNP744_V2.BIN"


def load_commands():
    return json.loads((REF / "commands.json").read_text(encoding="utf-8"))


def load_body(path, offset):
    raw = pathlib.Path(path).read_bytes()
    body = raw[offset:offset + BODY_LEN]
    assert len(body) == BODY_LEN
    return body


def sha(b):
    return hashlib.sha256(b).hexdigest()


def compile_ops(events, body):
    """Compile the command stream.  Mirrors core.PhysicalStream exactly."""
    def shape(hw, edge):
        h, w, stride = hw
        return ((h + bool(edge & 1) + bool(edge & 4) + stride - 1) // stride,
                (w + bool(edge & 16) + bool(edge & 64) + stride - 1) // stride)

    ops = []
    hw = None
    edge = 0
    for p, kind, v in events:
        if kind == "matrix":
            b = v["block"]
            flags = int(b["flags"], 16)
            address = int(b["address"], 16)
            srcbank = (flags >> 8) & 1
            dstbank = 1 - srcbank
            h, w = shape(hw, edge)
            stride = hw[2]
            sx = (address >> 8 & 255) - bool(edge & 16)
            sy = (address & 255) - bool(edge & 1)
            ox = address >> 24 & 255
            oy = address >> 16 & 255
            off = int(b["data_body_offset"], 16)
            boff = b["bias_body_offset"]
            ops.append({
                "tag": "matrix", "p": p, "weight_off": off,
                "bias_off": int(boff, 16) if boff else None,
                "flags": flags, "src": srcbank, "dst": dstbank,
                "h": h, "w": w, "stride": stride, "sx": sx, "sy": sy,
                "ox": ox, "oy": oy, "in_h": hw[0], "in_w": hw[1],
                "pad_y": int(bool(edge & 1)), "pad_x": int(bool(edge & 16)),
                "batch": v["batch"], "first": bool(flags & 512),
                "final": bool(flags & 1024),
                "kernel_x": b.get("kernel_x"), "kernel_y": b.get("kernel_y"),
            })
            continue
        words = v["words"]
        op = words[0]
        major = op >> 8
        if major == 76:
            hw = (op & 255, words[1] & 4095, 2 if words[1] & 4096 else 1)
        elif major == 112:
            edge = op & 255
        elif major == 68:
            pass
        elif major in (32, 34, 48, 49, 50, 51):
            h, w, _ = hw
            addr = words[1] << 16 | words[2]
            pitch = words[3]
            sx, sy, mask = (words[4] >> 8, words[4] & 255, words[5])
            lane = mask.bit_length() - 1
            if major == 32:
                index = addr + np.arange(h)[:, None] * pitch + np.arange(w)[None, :]
                ops.append({"tag": "input", "index": index, "lane": lane,
                            "sy": sy, "sx": sx, "h": h, "w": w})
            else:
                index = addr // 2 + np.arange(h)[:, None] * (pitch // 2) + \
                    np.arange(w)[None, :]
                if major == 34:
                    ops.append({"tag": "w2b", "index": index, "lane": lane,
                                "sy": sy, "sx": sx, "h": h, "w": w})
                else:
                    ops.append({"tag": "b2h" if major in (48, 49) else "b2w",
                                "bank": major & 1, "lane": lane,
                                "sy": sy, "sx": sx, "h": h, "w": w,
                                "index": index})
        elif major in (104, 105):
            h, w, _ = hw
            sx, sy = (words[1] >> 8, words[1] & 255)
            ox, oy = (words[2] >> 8, words[2] & 255)
            ops.append({"tag": "pool", "bank": major & 1, "sx": sx, "sy": sy,
                        "ox": ox, "oy": oy, "h": h, "w": w})
        elif op in (0, 16512):
            pass
        else:
            raise ValueError((hex(p), hex(op)))
    return ops


def group_batches(ops):
    """Group matrix ops between finalising matrices into 16-channel batches."""
    batches = []
    cur = []
    for o in ops:
        if o["tag"] != "matrix":
            continue
        cur.append(o)
        if o["final"]:
            batches.append(cur)
            cur = []
    assert not cur
    return batches


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "eval/s2b_layout.json"))
    args = ap.parse_args()

    data = load_commands()
    stock = load_body(STOCK, 0xB0)
    v2 = load_body(V2, 0x40)
    assert sha(stock) == data["body_sha256"], sha(stock)
    assert sha(v2) == "de9703fcc8d1711a9121581140cf376c7fe25dbf46fc493ad38da2d95fb0e838"

    ops = compile_ops(data["events"], stock)
    batches = group_batches(ops)
    mats = [o for o in ops if o["tag"] == "matrix"]

    # --- body coverage: which byte ranges are referenced? ---
    spans = []
    for o in mats:
        spans.append((o["weight_off"], o["weight_off"] + 512, "w"))
        if o["bias_off"] is not None:
            spans.append((o["bias_off"], o["bias_off"] + 32, "b"))
    spans.sort()
    covered = np.zeros(BODY_LEN, dtype=bool)
    for a, b, _ in spans:
        covered[a:b] = True
    # referenced gaps
    gap_runs = []
    i = 0
    while i < BODY_LEN:
        if covered[i]:
            i += 1
            continue
        j = i
        while j < BODY_LEN and not covered[j]:
            j += 1
        gap_runs.append((i, j - i))
        i = j
    gap_runs = [g for g in gap_runs if g[1] >= 2]

    # --- diff stock vs v2 in referenced ranges ---
    diff_bytes = 0
    diff_weights = 0
    diff_biases = 0
    diff_outside = 0
    changed_blocks = []
    for bi, o in enumerate(mats):
        a = o["weight_off"]
        if stock[a:a + 512] != v2[a:a + 512]:
            diff_weights += 1
            changed_blocks.append((bi, "w", o["weight_off"]))
        if o["bias_off"] is not None:
            a = o["bias_off"]
            if stock[a:a + 32] != v2[a:a + 32]:
                diff_biases += 1
                changed_blocks.append((bi, "b", o["bias_off"]))
    for a, b, _ in spans:
        diff_bytes += sum(1 for x, y in zip(stock[a:b], v2[a:b]) if x != y)
    covered_idx = np.nonzero(covered)[0]
    outside_diff = sum(1 for i in covered_idx if stock[i] != v2[i])  # sanity
    # full-file diff classified
    all_diff = [i for i in range(BODY_LEN) if stock[i] != v2[i]]
    inside = sum(1 for i in all_diff if covered[i])

    # --- per-batch logical summary ---
    # relative kernel offset of each matrix vs the first matrix's read origin
    batch_rows = []
    total_mac = 0
    for bi, ms in enumerate(batches):
        m0 = ms[0]
        h, w = m0["h"], m0["w"]
        rel = sorted({(o["sy"] - m0["sy"], o["sx"] - m0["sx"]) for o in ms})
        banks = sorted({o["src"] for o in ms})
        bias = [o for o in ms if o["bias_off"] is not None]
        total_mac += len(ms) * h * w * 16 * 16
        batch_rows.append({
            "batch": bi, "event_batch": m0["batch"], "n_mat": len(ms),
            "shape": [h, w], "stride": m0["stride"], "src_banks": banks,
            "dst": m0["dst"], "out_xy": [m0["ox"], m0["oy"]],
            "read_xy": [m0["sx"], m0["sy"]],
            "in_extent": [m0["in_h"], m0["in_w"]],
            "pad": [m0["pad_y"], m0["pad_x"]],
            "rel_offsets": rel, "n_bias": len(bias),
            "act": data["activations"][str(m0["batch"])] if m0["final"] else None,
            "mac": len(ms) * h * w * 256,
            "weight_off_first": m0["weight_off"],
            "weight_off_last": ms[-1]["weight_off"],
        })

    # --- head writes ---
    head_writes = [o for o in ops if o["tag"] == "b2h"]
    head_min = min(int(o["index"].min()) for o in head_writes)
    head_max = max(int(o["index"].max()) for o in head_writes)

    summary = {
        "schema": "s2b/layout-v1",
        "body_len": BODY_LEN,
        "stock_body_sha256": sha(stock),
        "v2_body_sha256": sha(v2),
        "n_events": len(data["events"]),
        "n_matrix": len(mats),
        "n_batches": len(batches),
        "n_bias": sum(1 for o in mats if o["bias_off"] is not None),
        "n_input_loads": sum(1 for o in ops if o["tag"] == "input"),
        "n_pools": sum(1 for o in ops if o["tag"] == "pool"),
        "n_head_writes": len(head_writes),
        "n_work_writes": sum(1 for o in ops if o["tag"] in ("b2w", "w2b")),
        "body_covered_bytes": int(covered.sum()),
        "body_unreferenced_bytes": int((~covered).sum()),
        "coverage_pct": round(100.0 * covered.sum() / BODY_LEN, 4),
        "gap_runs": [[a, n] for a, n in gap_runs],
        "weight_span_first": min(o["weight_off"] for o in mats),
        "weight_span_last": max(o["weight_off"] + 512 for o in mats),
        "bias_span_first": min(o["bias_off"] for o in mats if o["bias_off"]),
        "bias_span_last": max(o["bias_off"] + 32 for o in mats if o["bias_off"]),
        "v2_diff": {
            "v2_minus_stock_byte_positions": len(all_diff),
            "inside_referenced_ranges": inside,
            "outside_referenced_ranges": len(all_diff) - inside,
            "changed_weight_blocks": diff_weights,
            "changed_bias_blocks": diff_biases,
            "changed_bytes_in_spans": diff_bytes,
        },
        "total_mac_per_image": total_mac,
        "total_params_f16": 256 * len(mats) + 16 * sum(1 for o in mats if o["bias_off"]),
        "head_index_range": [head_min, head_max],
        "activation_kinds": {str(k): v for k, v in Counter(
            (x[0], x[1], x[2])
            for lanes in data["activations"].values() for x in lanes).items()},
        "kernel_patterns": {str(k): v for k, v in Counter(
            (len(ms), len({(o["sy"] - ms[0]["sy"], o["sx"] - ms[0]["sx"]) for o in ms}),
             len({o["src"] for o in ms}))
            for ms in batches).items()},
        "batches": batch_rows,
    }
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"body {BODY_LEN} covered {covered.sum()} ({100*covered.sum()/BODY_LEN:.3f}%)")
    print(f"unreferenced {int((~covered).sum())}; gap runs>=2: {len(gap_runs)}")
    print("first gaps:", [(a, n) for a, n in gap_runs[:12]])
    print(f"matrices {len(mats)} batches {len(batches)} biases "
          f"{summary['n_bias']} pools {summary['n_pools']} headwrites {len(head_writes)}")
    print(f"v2 diff: {len(all_diff)} byte positions, inside spans {inside}, "
          f"outside {len(all_diff)-inside}; weight blocks {diff_weights}, "
          f"bias blocks {diff_biases}")
    print(f"MAC/image {total_mac/1e6:.1f}M  params {summary['total_params_f16']/1e6:.3f}M")
    print("batch shape/pattern counts:", summary["kernel_patterns"])
    print(f"saved {out}")


if __name__ == "__main__":
    raise SystemExit(main())

