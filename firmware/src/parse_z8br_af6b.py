#!/usr/bin/env python3
"""Parse A:\\Z8BR_AF6B.BIN (Stage 6B-1 conservative AF telemetry).

Container layout (little-endian, fixed 0x1C0 bytes):

    0x00  char[8]   "Z8BRAF6B"
    0x08  u32       version (1)
    0x0C  u32       header bytes (0x30)
    0x10  u32       total bytes (0x1C0)
    0x14  u32       write ordinal (1..3)
    0x18  u64       cntvct_el0 at build
    0x20  u32       latest_box_seq
    0x24  u32       trace_head (next slot)
    0x28  u32       trace_count (0..6)
    0x2C  u32       reserved
    0x30  12 x u32  telemetry counters
    0x60  u32       max_shift_px
    0x64  u32       last_infer_us
    0x68  u32       af_file_ok
    0x6C  u32       reserved
    0x70  u64       result_hook_sp
    0x78  u64       result_hook_daif
    0x80  6 x 52B   trace ring (zeroed in R15: legacy ring stores retired)
    0x1B8 u32       IEEE CRC32 of bytes 0x000..0x1B7
    0x1BC..0x1BF   zero padding
"""
from __future__ import annotations

import argparse
import binascii
import json
import pathlib
import struct
import sys

MAGIC = b"Z8BRAF6B"
VERSION = 1
HEADER = 0x30
TOTAL = 0x1C0
TRACE_OFF = 0x80
TRACE_N = 6
TRACE_SIZE = 52
CRC_OFF = 0x1B8
COUNTER_NAMES = (
    "frames_seen", "active_frames", "worker_runs", "worker_ok",
    "applied_frames", "reject_conf", "reject_shift", "reject_stale",
    "reject_continuity", "reject_tear", "pass_through", "tear_retries",
)
TRACE_FMT = struct.Struct("<II14HiiII")


def parse_trace(raw: bytes) -> dict:
    (result_seq, applied, pre_cx, pre_cy, post_cx, post_cy, head_w, head_h,
     d2_x, d2_y, d2_w, d2_h, r_x, r_y, r_w, r_h, bird, vis, infer_us,
     flags) = TRACE_FMT.unpack(raw)
    return {
        "result_seq": result_seq,
        "applied": applied,
        "pre": {"cx": pre_cx, "cy": pre_cy},
        "post": {"cx": post_cx, "cy": post_cy},
        "head": {"w": head_w, "h": head_h},
        "d2": {"x": d2_x, "y": d2_y, "w": d2_w, "h": d2_h},
        "r": {"x": r_x, "y": r_y, "w": r_w, "h": r_h},
        "bird_logit": bird,
        "vis_logit": vis,
        "infer_us": infer_us,
        "flags": f"0x{flags:08X}",
        "shift": {"dx": post_cx - pre_cx, "dy": post_cy - pre_cy},
    }


def parse(path: pathlib.Path) -> dict:
    b = path.read_bytes()
    checks = {
        "size_0x240": len(b) == TOTAL,
        "magic": len(b) >= 8 and b[:8] == MAGIC,
    }
    if len(b) < TOTAL:
        return {"path": str(path), "bytes": len(b), "checks": checks,
                "verdict": "FAIL"}
    (magic, version, header, total, ordinal, cv, box_seq, trace_head,
     trace_count, reserved) = struct.unpack_from("<8sIIIIQIIII", b, 0)
    counters = dict(zip(COUNTER_NAMES,
                        struct.unpack_from("<12I", b, 0x30)))
    max_shift, last_infer, file_ok, r0 = struct.unpack_from("<4I", b, 0x60)
    hook_sp, hook_daif = struct.unpack_from("<2Q", b, 0x70)
    crc_stored = struct.unpack_from("<I", b, CRC_OFF)[0]
    crc_calc = binascii.crc32(b[:CRC_OFF]) & 0xFFFFFFFF
    pad_zero = not any(b[CRC_OFF + 4:])
    checks.update({
        "version": version == VERSION,
        "header_0x30": header == HEADER,
        "total_0x240": total == TOTAL,
        "crc32": crc_stored == crc_calc,
        "pad_zero": pad_zero,
        "trace_head_lt_8": trace_head < TRACE_N,
        "trace_count_le_8": trace_count <= TRACE_N,
    })
    trace = []
    for i in range(TRACE_N):
        off = TRACE_OFF + i * TRACE_SIZE
        rec = parse_trace(b[off:off + TRACE_SIZE])
        rec["slot"] = i
        trace.append(rec)
    # Newest first, only the occupied records.
    ordered = []
    for j in range(trace_count):
        ordered.append(trace[(trace_head - 1 - j) % TRACE_N])
    return {
        "path": str(path),
        "bytes": len(b),
        "magic": magic.decode("ascii", "replace"),
        "version": version,
        "write_ordinal": ordinal,
        "generated_cv": cv,
        "latest_box_seq": box_seq,
        "trace_head": trace_head,
        "trace_count": trace_count,
        "counters": counters,
        "max_shift_px": max_shift,
        "last_infer_us": last_infer,
        "af_file_ok": file_ok,
        "result_hook_sp": f"0x{hook_sp:X}",
        "result_hook_daif": f"0x{hook_daif:X}",
        "crc_stored": f"0x{crc_stored:08X}",
        "crc_calc": f"0x{crc_calc:08X}",
        "checks": checks,
        "trace": ordered,
        "verdict": "PASS" if all(checks.values()) else "FAIL",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("file", type=pathlib.Path)
    ap.add_argument("--json", type=pathlib.Path)
    ap.add_argument("--markdown", type=pathlib.Path)
    args = ap.parse_args()
    report = parse(args.file)
    text = json.dumps(report, indent=2)
    if args.json:
        args.json.write_text(text + "\n", encoding="utf-8")
    if args.markdown:
        c = report.get("counters", {})
        lines = [
            "# Z8BR_AF6B telemetry",
            "",
            f"**Verdict: {report['verdict']}**",
            "",
            f"* frames seen/active: {c.get('frames_seen', 0)}/"
            f"{c.get('active_frames', 0)}",
            f"* worker runs/ok: {c.get('worker_runs', 0)}/"
            f"{c.get('worker_ok', 0)}",
            f"* applied/pass-through: {c.get('applied_frames', 0)}/"
            f"{c.get('pass_through', 0)}",
            f"* reject conf/shift/stale/continuity/tear: "
            f"{c.get('reject_conf', 0)}/{c.get('reject_shift', 0)}/"
            f"{c.get('reject_stale', 0)}/{c.get('reject_continuity', 0)}/"
            f"{c.get('reject_tear', 0)}",
            f"* tear retries: {c.get('tear_retries', 0)}",
            f"* max shift px: {report.get('max_shift_px')}",
            f"* last infer us: {report.get('last_infer_us')}",
            f"* hook SP/DAIF: {report.get('result_hook_sp')}/"
            f"{report.get('result_hook_daif')}",
            f"* trace entries: {report.get('trace_count')}",
            "",
        ]
        args.markdown.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if not args.json and not args.markdown:
        print(text)
    return 0 if report["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
