#!/usr/bin/env python3
"""parse_z8brppl.py -- Nikon Z8 04.62.00 portrait probe parser.

Parses the dedicated 4,096-byte ``Z8BRPPL.BIN`` produced by the
``Z8P_PPL_PROBE_ENABLED`` build (magic ``Z8PPL001``).

Usage:
    python3 parse_z8brppl.py Z8BRPPL.BIN [--json out.json]

The binary schema is also documented in ``FINAL_REPORT.md``.

Header (0x000..0x100), little-endian:
    0x000  char[8]  magic "Z8PPL001"
    0x008  u32      version (1)
    0x00C  u32      header_bytes (0x100)
    0x010  char[8]  fw_tag "04.62.00"
    0x018  u32      cntfrq
    0x01C  u32      mode1_ppl_calls (was reserved; same offset/size)
    0x020  u64      boot_cv
    0x028  u64      write_cv
    0x030  u32      writes
    0x034  u32      people_calls
    0x038  u32      mode0_calls
    0x03C  u32[6]   cls_counts[0..5]
    0x054  u32      p3_anchor_hits
    0x058  u32      p0_anchor_hits
    0x05C  u32      p1_anchor_hits
    0x060  u32      p4_native_hits
    0x064  u32      flag512_hits
    0x068  u32      land5_runs
    0x06C  u32      land5_ok
    0x070  u32      land5_infer_us_min
    0x074  u32      land5_infer_us_max
    0x078  u32      land5_infer_us_sum
    0x07C  u32      tear_rejects
    0x080  u32      crop_fail
    0x084  u32      vis_gate_fail
    0x088  u32      synth_pub
    0x08C  u32      synth_apply
    0x090  u32      refine_pub
    0x094  u32      refine_apply
    0x098  u32      apply_stale_drop
    0x09C  u32      apply_drift_drop
    0x0A0  u32      apply_age_ms_max
    0x0A4  u32      apply_age_ms_sum
    0x0A8  u32      hook7_ppl_splits
    0x0AC  u32      hook7_ppl_overrides
    0x0B0  u32      hook9_calls
    0x0B4  u32      hook9_op3_calls
    0x0B8  u32      hook9_brakes
    0x0BC  u32      hook9_micro_skips
    0x0C0  u32      hook4_holds
    0x0C4  u32      hook4_damps
    0x0C8  u32      cpu1_fast_sleeps
    0x0CC  u32      cpu1_warm_sleeps
    0x0D0  u32      cpu1_idle_sleeps
    0x0D4  u32      rec_count
    0x0D8  u32      ring_seq
    0x0DC  u32[3]   bucket_head[0..2]
    0x0E8  u32      last_people_ms
    0x0EC  u32      last_write_ms
    0x0F0  u32      proof_written
    0x0F4  u32      last_activity_ms
    0x0F8  u32      probe_boot_ms
    0x0FC  u32      pad (0)

Trace ring: 0x100..0xFB0 = 24 slots x 156 B (3 buckets x 8 slots).
Slot:
    0x00 u32 tick_ms      0x04 u32 seq        0x08 u32 cls
    0x0C u32 rec_score    0x10 u32 w8_hdr     0x14 u32 anchor_slot
    0x18 u32 action       0x1C u32 grad_y0    0x20 u32 grad_y1
    0x24 u32 age_ms       0x28 i32 dx         0x2C i32 dy
    0x30 u32 eye_x        0x34 u32 eye_y      0x38 u32 rec.type
    0x3C u32 rec.valid    0x40 u32 anchor_w   0x44 u32 anchor_h
    0x48 u16[4][6] raw P0,P1,P3,P4 {cx,cy,w,h,score,flag}
    0x78 36 B zero pad

Footer: 0xFFC u32 IEEE CRC32 of bytes 0..0xFFC.
"""
from __future__ import annotations

import argparse
import binascii
import json
import pathlib
import struct

SIZE = 4096
MAGIC = b"Z8PPL001"
FW_TAG = b"04.62.00"
HDR = {
    "version": 0x008, "header_bytes": 0x00C, "cntfrq": 0x018,
    "mode1_ppl_calls": 0x01C,
    "writes": 0x030, "people_calls": 0x034, "mode0_calls": 0x038,
    "p3_anchor_hits": 0x054, "p0_anchor_hits": 0x058,
    "p1_anchor_hits": 0x05C, "p4_native_hits": 0x060,
    "flag512_hits": 0x064, "land5_runs": 0x068, "land5_ok": 0x06C,
    "land5_infer_us_min": 0x070, "land5_infer_us_max": 0x074,
    "land5_infer_us_sum": 0x078, "tear_rejects": 0x07C,
    "crop_fail": 0x080, "vis_gate_fail": 0x084, "synth_pub": 0x088,
    "synth_apply": 0x08C, "refine_pub": 0x090, "refine_apply": 0x094,
    "apply_stale_drop": 0x098, "apply_drift_drop": 0x09C,
    "apply_age_ms_max": 0x0A0, "apply_age_ms_sum": 0x0A4,
    "hook7_ppl_splits": 0x0A8, "hook7_ppl_overrides": 0x0AC,
    "hook9_calls": 0x0B0, "hook9_op3_calls": 0x0B4,
    "hook9_brakes": 0x0B8, "hook9_micro_skips": 0x0BC,
    "hook4_holds": 0x0C0, "hook4_damps": 0x0C4,
    "cpu1_fast_sleeps": 0x0C8, "cpu1_warm_sleeps": 0x0CC,
    "cpu1_idle_sleeps": 0x0D0, "rec_count": 0x0D4,
    "ring_seq": 0x0D8, "last_people_ms": 0x0E8,
    "last_write_ms": 0x0EC, "proof_written": 0x0F0,
    "last_activity_ms": 0x0F4, "probe_boot_ms": 0x0F8,
}
U64 = ("boot_cv", "write_cv")
ACTIONS = {
    0: "empty", 1: "P1_tree_peek", 2: "synth_publish", 3: "refine_publish",
    4: "synth_apply", 5: "refine_apply", 6: "vis_gate_fail",
    7: "stale_drop", 8: "drift_drop", 9: "flag512_anchor", 10: "P1_anchor",
    11: "early_gate_fail", 12: "score_low", 13: "target_fail",
    14: "anchor_fail",
}
SLOT_FIELDS = (
    ("tick_ms", "u32"), ("seq", "u32"), ("cls", "u32"),
    ("rec_score", "u32"), ("w8_hdr", "u32"), ("anchor_slot", "u32"),
    ("action", "u32"), ("grad_y0", "u32"), ("grad_y1", "u32"),
    ("age_ms", "u32"), ("dx", "i32"), ("dy", "i32"), ("eye_x", "u32"),
    ("eye_y", "u32"), ("type", "u32"), ("valid", "u32"),
    ("anchor_w", "u32"), ("anchor_h", "u32"),
)
PART_NAMES = ("P0", "P1", "P3", "P4")


def u32(b: bytes, off: int) -> int:
    return struct.unpack_from("<I", b, off)[0]


def i32(b: bytes, off: int) -> int:
    return struct.unpack_from("<i", b, off)[0]


def u64(b: bytes, off: int) -> int:
    return struct.unpack_from("<Q", b, off)[0]


def parse_slot(b: bytes, base: int) -> dict:
    slot: dict = {}
    off = base
    for name, kind in SLOT_FIELDS:
        slot[name] = u32(b, off) if kind == "u32" else i32(b, off)
        off += 4
    boxes = {}
    for i, name in enumerate(PART_NAMES):
        d = base + 0x48 + i * 12
        vals = struct.unpack_from("<6H", b, d)
        boxes[name] = dict(zip(("cx", "cy", "w", "h", "score", "flag"),
                               vals))
    slot["action_name"] = ACTIONS.get(slot["action"], "unknown")
    slot["boxes"] = boxes
    return slot


def parse(data: bytes) -> dict:
    if len(data) != SIZE:
        raise ValueError(f"expected {SIZE} bytes, got {len(data)}")
    if data[:8] != MAGIC:
        raise ValueError(f"bad magic {data[:8]!r}")
    out: dict = {"bytes": len(data), "magic": data[:8].decode("ascii"),
                 "fw_tag": data[0x10:0x18].decode("ascii", "replace")}
    for name, off in HDR.items():
        out[name] = u32(data, off)
    out["boot_cv"] = u64(data, 0x20)
    out["write_cv"] = u64(data, 0x28)
    out["cls_counts"] = [u32(data, 0x3C + 4 * i) for i in range(6)]
    out["bucket_head"] = [u32(data, 0xDC + 4 * i) for i in range(3)]
    ring = []
    for idx in range(24):
        slot = parse_slot(data, 0x100 + idx * 156)
        slot["slot"] = idx
        slot["bucket"] = idx // 8
        if slot["action"] != 0:
            ring.append(slot)
    out["trace"] = ring
    crc_stored = u32(data, 0xFFC)
    crc_calc = binascii.crc32(data[:0xFFC]) & 0xFFFFFFFF
    out["crc32_stored"] = crc_stored
    out["crc32_calc"] = crc_calc
    out["crc32_ok"] = crc_stored == crc_calc
    out["header_ok"] = (out["version"] == 1 and
                        out["header_bytes"] == 0x100 and
                        out["fw_tag"] == FW_TAG.decode())
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("path", type=pathlib.Path)
    ap.add_argument("--json", type=pathlib.Path, default=None)
    args = ap.parse_args()
    data = args.path.read_bytes()
    doc = parse(data)
    if args.json:
        args.json.write_text(json.dumps(doc, indent=2) + "\n")
    print(f"Z8BRPPL {args.path} bytes={doc['bytes']} "
          f"magic={doc['magic']} fw={doc['fw_tag']} "
          f"header_ok={doc['header_ok']} crc32_ok={doc['crc32_ok']}")
    print(f"  writes={doc['writes']} people={doc['people_calls']} "
          f"mode0={doc['mode0_calls']} "
          f"mode1_ppl={doc['mode1_ppl_calls']} runs={doc['land5_runs']} "
          f"ok={doc['land5_ok']}")
    print(f"  cls={doc['cls_counts']} P3/P0/P1/P4="
          f"{doc['p3_anchor_hits']}/{doc['p0_anchor_hits']}/"
          f"{doc['p1_anchor_hits']}/{doc['p4_native_hits']} "
          f"flag512={doc['flag512_hits']}")
    print(f"  synth pub/apply={doc['synth_pub']}/{doc['synth_apply']} "
          f"refine pub/apply={doc['refine_pub']}/{doc['refine_apply']} "
          f"stale/drift={doc['apply_stale_drop']}/{doc['apply_drift_drop']}")
    print(f"  h7 splits/over={doc['hook7_ppl_splits']}/"
          f"{doc['hook7_ppl_overrides']} h9 calls/op3/brake/micro="
          f"{doc['hook9_calls']}/{doc['hook9_op3_calls']}/"
          f"{doc['hook9_brakes']}/{doc['hook9_micro_skips']}")
    print(f"  cpu1 fast/warm/idle={doc['cpu1_fast_sleeps']}/"
          f"{doc['cpu1_warm_sleeps']}/{doc['cpu1_idle_sleeps']} "
          f"trace_slots={len(doc['trace'])}")
    for s in doc["trace"]:
        print(f"    b{s['bucket']} s{s['slot']} {s['action_name']:15s} "
              f"t={s['tick_ms']} cls={s['cls']} type={s['type']} "
              f"valid={s['valid']} anchor={s['anchor_slot']} "
              f"rec={s['rec_score']} eye={s['eye_x']},{s['eye_y']} "
              f"d=({s['dx']},{s['dy']}) P4="
              f"{s['boxes']['P4']['cx']},{s['boxes']['P4']['cy']} "
              f"{s['boxes']['P4']['w']}x{s['boxes']['P4']['h']} "
              f"flag={s['boxes']['P4']['flag']}")
    return 0 if doc["header_ok"] and doc["crc32_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
