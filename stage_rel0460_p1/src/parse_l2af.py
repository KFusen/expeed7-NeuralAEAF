#!/usr/bin/env python3
"""Standalone decoder for Z8BR_L2AF.BIN (Phase R8, version 4).

Version 4 keeps the proven table[09] dump and the adaptive PDAF telemetry and
adds the persistent R7 hardware-LUT synchroniser block at 0x7DC: saved stock
ARGB words for entries 2/11, patch/restore counters, the per-unit patched
flags and the Hook #6 full-frame LiveView sampler counters.

Usage:
    python parse_l2af.py Z8BR_L2AF.BIN
    python parse_l2af.py Z8BR_L2AF.BIN --json out.json
    python parse_l2af.py Z8BR_L2AF.BIN --json out.json --quiet

Exit codes: 0 = PASS, 2 = malformed/CRC failure.
"""
from __future__ import annotations

import argparse
import binascii
import json
import pathlib
import struct
import sys

MAGIC = b"Z8BRL2AF"
VERSION = 4
HEADER_BYTES = 0x820
SNAP_BYTES = 0x4D8
MAX_SNAPS = 16
TABLE_ENTRIES = 32
TABLE_STRIDE = 0x38
TABLE_BYTES = TABLE_ENTRIES * TABLE_STRIDE
BIAS_BYTES = 0x20
GEARS = (96, 72, 56)
Z8P_L2_R_GEAR = 0x0200

REASON_BITS = (
    (0x0001, "BOOT"),
    (0x0002, "D2_ACTIVE_EDGE"),
    (0x0004, "AF_AREA_MODE_CHANGE"),
    (0x0008, "BOX_CHANGE"),          # never an L2-T1 trigger source
    (0x0010, "DEADBAND_CHANGE"),
    (0x0020, "A3_FULL_U32_CHANGE"),
    (0x0040, "REC_SEQ_CHANGE"),      # never an L2-T1 trigger source
    (0x0080, "PERIODIC_ACTIVE"),
    (0x0100, "TABLE_IDX_CHANGE"),
    (0x0200, "ADAPTIVE_GEAR_CHANGE"),
)

STATIC_FLAGS = (
    (0x00000001, "table09_patched"),
    (0x00000002, "deadband_12x_hook_active"),
    (0x00000004, "adaptive_gears_active"),
)

TABLE09_INDEX = 9
TABLE_ORIG = {
    "threshold_18": 4992,
    "x1_1c": 96,
    "y1_20": 104,
    "w_24": 2756,
    "h_28": 1836,
    "x2_2c": 96,
    "y2_30": 104,
}
TABLE_GEAR_THR = {96: 4992, 72: 3744, 56: 2912}
# R14: (x, y) -> threshold.  Gear 2 is the proven 56 x 104 (2912); y1/y2 stay
# stock 104 on ALL three gears.
TABLE_GEAR_TUPLES = {(96, 104): 4992, (72, 104): 3744, (56, 104): 2912}
TABLE_TUNED = {
    "threshold_18": 3744,
    "x1_1c": 72,
    "y1_20": 104,
    "w_24": 2756,
    "h_28": 1836,
    "x2_2c": 72,
    "y2_30": 104,
}
# R2-Adapt deliberately selects Gear 0/1/2 (96/72/56 X; 104/104/104 Y).  Every
# snapshot must carry a self-consistent table[09] entry: x1 == x2, y1 == y2,
# (x1,y1) is one of the three live tuples, the coupled threshold matches
# x*y/2, and W/H stay at the inert 2756/1836 extents.
TABLE_INVARIANT = {
    "w_24": 2756,
    "h_28": 1836,
}
# R2-Adapt header extension at 0x798.
AD_HEADER = {
    "cur_gear": 0x798,
    "max_gear": 0x79C,
    "tightens": 0x7A0,
    "rebounds": 0x7A4,
    "defocus_widens": 0x7A8,
    "ff_widens": 0x7AC,
    "guard_fail": 0x7B0,
    "adapt_writes": 0x7B4,
    "mean_y": 0x7B8,
    "grad_x": 0x7BC,
    "cv": 0x7C0,
    "ff_age_ms": 0x7C4,
    "osc": 0x7C8,
    "adapt_version": 0x7CC,
    "table_x": 0x7D0,
    "rb_fail": 0x7D4,
    "table_thr": 0x7D8,
}
# Per-snapshot adapt block at 0x4A8.
AD_SNAP = {
    "cur_gear": 0x4A8,
    "max_gear": 0x4AC,
    "mean_y": 0x4B0,
    "grad_x": 0x4B4,
    "cv": 0x4B8,
    "tightens": 0x4BC,
    "rebounds": 0x4C0,
    "defocus_widens": 0x4C4,
    "guard_fail": 0x4C8,
    "table_x": 0x4CC,
    "table_thr": 0x4D0,
    "ff_age_ms": 0x4D4,
}
GEAR_X = (96, 72, 56)

# Phase R7 hardware-LUT synchroniser block (0x7DC..0x820).  It is persistent
# across z8p_l2_build() card writes; the saved words are the exact stock ARGB
# entries for LUT indices 2 (green) and 11 (red), both banks.
# Phase R8: the 0x7DC..0x820 block is the read-only 5-word defocus capture;
# the LiveView sampler counters live in the last 12 bytes of the same block.
R8_MAGIC = 0x314C3852
R8_MAGIC_OFF = 0x7DC
R8_DEFOCUS = 0x7E0
R8_WORDS = 5
R8_VALID = 0x7F4
R8_READS = 0x7F8
LV_FRAMES = 0x810
LV_LAST = 0x814
LV_MISC = 0x818

PTR_BITS = (
    (0x0001, "ctx_frame == ctx_rec"),
    (0x0002, "A == base + 0x2A4"),
    (0x0004, "B == base + 0x1404"),
    (0x0008, "A non-null"),
    (0x0010, "B non-null"),
    (0x0020, "A valid DDR/4-byte aligned"),
    (0x0040, "B valid DDR/4-byte aligned"),
    (0x0080, "base valid DDR/4-byte aligned"),
    (0x0100, "ctx_frame valid/4-byte aligned"),
    (0x0200, "ctx_rec valid/4-byte aligned"),
    (0x0400, "A == a_from_rec"),
    (0x0800, "B == b_from_rec"),
    (0x1000, "A 4-byte aligned"),
    (0x2000, "B 4-byte aligned"),
)

AUX_BITS = (
    (0x01, "afc_state pointer readable"),
    (0x02, "lens raw readable"),
    (0x04, "A+0xC0/+0xC2 readable"),
    (0x08, "A+0xC8 readable"),
)

SNAP_FIXED = {
    "cntvct": 0x000,
    "reason": 0x008,
    "rec_slot_idx": 0x00C,
    "flags": 0x00E,
    "table_idx": 0x010,
    "ctx_6d5c": 0x014,
    "ctx_6a7c": 0x018,
    "af_enabled_90": 0x01C,
    "d0": 0x020,
    "d2": 0x0E0,
    "block_a": 0x130,
    "block_b": 0x290,
    "rec": 0x358,
    "contaf": 0x3B0,
    "table_entry": 0x450,
    "aux": 0x488,
}


def u8(b, o):
    return b[o]


def u16(b, o):
    return struct.unpack_from("<H", b, o)[0]


def i16(b, o):
    return struct.unpack_from("<h", b, o)[0]


def u32(b, o):
    return struct.unpack_from("<I", b, o)[0]


def i32(b, o):
    return struct.unpack_from("<i", b, o)[0]


def u64(b, o):
    return struct.unpack_from("<Q", b, o)[0]


def hx(v):
    return f"0x{v:X}"


def bits(value, table):
    return [name for mask, name in table if value & mask]


def decode_rect(b, o):
    """D[0] rectangle: i16 x, i16 y, u16 w, u16 h at +0,+2,+4,+6."""
    return {
        "x": i16(b, o + 0),
        "y": i16(b, o + 2),
        "w": u16(b, o + 4),
        "h": u16(b, o + 6),
    }


def decode_subwindow(b, o):
    return {
        "x": i16(b, o + 0),
        "y": i16(b, o + 2),
        "w": u16(b, o + 8),
        "h": u16(b, o + 10),
    }


def decode_table_entry(b, o):
    return {
        "x_factor_plus1": u32(b, o + 0x00),
        "y_factor_plus1": u32(b, o + 0x04),
        "field_08": u32(b, o + 0x08),
        "field_0c": u32(b, o + 0x0C),
        "field_10": u32(b, o + 0x10),
        "field_14": u32(b, o + 0x14),
        "threshold_18": u32(b, o + 0x18),
        "x1_1c": u32(b, o + 0x1C),
        "y1_20": u32(b, o + 0x20),
        "w_24": u32(b, o + 0x24),
        "h_28": u32(b, o + 0x28),
        "x2_2c": u32(b, o + 0x2C),
        "y2_30": u32(b, o + 0x30),
        "field_34": u32(b, o + 0x34),
        # Stage L2-P1 compatibility aliases.
        "field_20": u32(b, o + 0x20),
        "x_size_2c": u32(b, o + 0x2C),
        "y_size_30": u32(b, o + 0x30),
        "raw": b[o:o + TABLE_STRIDE].hex(),
    }


def decode_snapshot(s):
    if len(s) != SNAP_BYTES:
        raise ValueError(f"snapshot size {len(s)} != {SNAP_BYTES}")
    d0 = SNAP_FIXED["d0"]
    d2 = SNAP_FIXED["d2"]
    a = SNAP_FIXED["block_a"]
    bb = SNAP_FIXED["block_b"]
    rec = SNAP_FIXED["rec"]
    con = SNAP_FIXED["contaf"]
    aux = SNAP_FIXED["aux"]
    table = SNAP_FIXED["table_entry"]

    rects = []
    for off in (0x58, 0x6C, 0x80, 0x94, 0xA8):
        rects.append({
            "offset": hx(off),
            **decode_rect(s, d0 + off),
        })

    packed = []
    for off in range(0x126, 0x152, 2):
        packed.append(u16(s, a + off))

    return {
        "cntvct": u64(s, SNAP_FIXED["cntvct"]),
        "snap_reason": u32(s, SNAP_FIXED["reason"]),
        "snap_reason_names": bits(u32(s, SNAP_FIXED["reason"]), REASON_BITS),
        "rec_slot_idx": u16(s, SNAP_FIXED["rec_slot_idx"]),
        "flags": u16(s, SNAP_FIXED["flags"]),
        "table_idx": u32(s, SNAP_FIXED["table_idx"]),
        "ctx_6d5c": u32(s, SNAP_FIXED["ctx_6d5c"]),
        "ctx_6a7c": u32(s, SNAP_FIXED["ctx_6a7c"]),
        "af_enabled_90": u32(s, SNAP_FIXED["af_enabled_90"]),
        "d0": {
            "af_area_mode_04": u32(s, d0 + 0x04),
            "seq_18": u32(s, d0 + 0x18),
            "state_box_26": {
                "x": i16(s, d0 + 0x26),
                "y": i16(s, d0 + 0x28),
                "w": u16(s, d0 + 0x2A),
                "h": u16(s, d0 + 0x2C),
            },
            "rects": rects,
            "subwindow_78": decode_subwindow(s, d0 + 0x78),
            "subwindow_8c": decode_subwindow(s, d0 + 0x8C),
            "raw": s[d0:d0 + 0xC0].hex(),
        },
        "d2": {
            "seq": u32(s, d2 + 0x00),
            "box_0c": {
                "x": u16(s, d2 + 0x0C),
                "y": u16(s, d2 + 0x0E),
                "w": u16(s, d2 + 0x10),
                "h": u16(s, d2 + 0x12),
            },
            "score_14": u32(s, d2 + 0x14),
            "valid_44": u8(s, d2 + 0x44),
            "state_4c": u32(s, d2 + 0x4C),
            "raw": s[d2:d2 + 0x50].hex(),
        },
        "block_a": {
            "box1_40": decode_rect(s, a + 0x40),
            "box2_8a": {
                "x": i16(s, a + 0x8A),
                "y": i16(s, a + 0x8C),
                "w": u16(s, a + 0x8E),
                "h": u16(s, a + 0x90),
            },
            "bias_92": i16(s, a + 0x92),
            "bias_94": i16(s, a + 0x94),
            "count_a6": u16(s, a + 0xA6),
            "deadband_c4": u16(s, a + 0xC4),
            "deadband_c6": u16(s, a + 0xC6),
            "deadband_d0": u16(s, a + 0xD0),
            "packed_126": packed,
            "raw": s[a:a + 0x160].hex(),
        },
        "block_b": {
            "hdr_04": u32(s, bb + 0x04),
            "hdr_08": u32(s, bb + 0x08),
            "stats_ptr_98": u64(s, bb + 0x98),
            "stats_ptr_a0": u64(s, bb + 0xA0),
            "stats_ptr_a8": u64(s, bb + 0xA8),
            "raw": s[bb:bb + 0xC8].hex(),
        },
        "af_record": {
            "rec_158_chosen_stats": u64(s, rec + 0x000),
            "rec_1f0_1f4": u32(s, rec + 0x00C),
            "rec_1fc_table_idx": u32(s, rec + 0x014),
            "rec_904": u32(s, rec + 0x024),
            "rec_908": u32(s, rec + 0x028),
            "rec_918": u32(s, rec + 0x038),
            "slice_1f0": s[rec + 0x008:rec + 0x008 + 0x18].hex(),
            "slice_900": s[rec + 0x020:rec + 0x020 + 0x38].hex(),
        },
        "contaf": {
            "field_18_focus_error_i32": i32(s, con + 0x18),
            "field_20": u64(s, con + 0x20),
            "field_28": u64(s, con + 0x28),
            "field_30": u64(s, con + 0x30),
            "field_6c_frame_counter_120hz": u32(s, con + 0x6C),
            "field_70": u32(s, con + 0x70),
            "field_74": u32(s, con + 0x74),
            "field_78": u32(s, con + 0x78),
            "a3_word_84": u32(s, con + 0x84),
            "a3_byte0": u8(s, con + 0x84),
            "w20_byte1": u8(s, con + 0x85),
            "mode_byte2": u8(s, con + 0x86),
            "mode_byte3": u8(s, con + 0x87),
            # Stage L2-P1 compatibility alias.
            "a3_mode_84": u8(s, con + 0x84),
            "raw": s[con:con + 0xA0].hex(),
        },
        "active_table_entry": decode_table_entry(s, table),
        "adapt": {
            "cur_gear": u32(s, AD_SNAP["cur_gear"]),
            "max_gear": u32(s, AD_SNAP["max_gear"]),
            "mean_y": u32(s, AD_SNAP["mean_y"]),
            "grad_x": u32(s, AD_SNAP["grad_x"]),
            "cv": u32(s, AD_SNAP["cv"]),
            "tightens": u32(s, AD_SNAP["tightens"]),
            "rebounds": u32(s, AD_SNAP["rebounds"]),
            "defocus_widens": u32(s, AD_SNAP["defocus_widens"]),
            "guard_fail": u32(s, AD_SNAP["guard_fail"]),
            "table_x": u32(s, AD_SNAP["table_x"]),
            "table_thr": u32(s, AD_SNAP["table_thr"]),
            "ff_age_ms": u32(s, AD_SNAP["ff_age_ms"]),
            "gear_change": bool(u32(s, SNAP_FIXED["reason"]) &
                                Z8P_L2_R_GEAR),
        },
        "aux": {
            "afc_state_ptr": u64(s, aux + 0x00),
            "state_14c": u32(s, aux + 0x08),
            "lens0_s16": i16(s, aux + 0x0C),
            "lens1_u16": u16(s, aux + 0x0E),
            "a_c0": u16(s, aux + 0x10),
            "a_c2": u16(s, aux + 0x12),
            "a_c8": u16(s, aux + 0x14),
            "state_3a": u8(s, aux + 0x16),
            "state_3b": u8(s, aux + 0x17),
            "aux_flags": u32(s, aux + 0x18),
            "aux_flag_names": bits(u32(s, aux + 0x18), AUX_BITS),
        },
    }


def decode(path: pathlib.Path, allow_unresolved: bool = False) -> dict:
    raw = path.read_bytes()
    out = {
        "file": str(path),
        "bytes": len(raw),
        "schema": "z8brl2af/v1",
        "checks": {},
        "errors": [],
    }
    checks = out["checks"]

    def fail(name, msg):
        checks[name] = False
        out["errors"].append(f"{name}: {msg}")
        return False

    if len(raw) < HEADER_BYTES + 4:
        fail("size", f"{len(raw)} < {HEADER_BYTES + 4}")
        out["verdict"] = "FAIL"
        return out
    checks["magic"] = raw[0:8] == MAGIC
    if not checks["magic"]:
        out["errors"].append(f"bad magic {raw[0:8]!r}")
    version = u32(raw, 0x08)
    header_bytes = u32(raw, 0x0C)
    snap_bytes = u32(raw, 0x10)
    max_snaps = u32(raw, 0x14)
    count = u32(raw, 0x18)
    checks["version"] = version == VERSION
    checks["header_bytes"] = header_bytes == HEADER_BYTES
    checks["snap_bytes"] = snap_bytes == SNAP_BYTES
    checks["max_snaps"] = max_snaps == MAX_SNAPS
    checks["count"] = 1 <= count <= max_snaps
    expect = HEADER_BYTES + count * SNAP_BYTES + 4
    checks["file_bytes"] = len(raw) == expect
    if len(raw) != expect:
        out["errors"].append(f"file size {len(raw)} != {expect} "
                             f"(count={count})")
    crc_stored = u32(raw, len(raw) - 4)
    crc_calc = binascii.crc32(raw[:-4]) & 0xFFFFFFFF
    checks["crc32"] = crc_stored == crc_calc
    if crc_stored != crc_calc:
        out["errors"].append(f"CRC32 {crc_stored:08X} != {crc_calc:08X}")

    ptr_flags = u32(raw, 0x2C)
    out.update({
        "version": version,
        "header_bytes": header_bytes,
        "snap_bytes": snap_bytes,
        "max_snaps": max_snaps,
        "count": count,
        "writes": u32(raw, 0x1C),
        "boot_cntvct": u64(raw, 0x20),
        "smp_diag": u32(raw, 0x28),
        "smp_diag_hex": f"0x{u32(raw, 0x28):08X}",
        "ptr_flags": ptr_flags,
        "ptr_flag_names": bits(ptr_flags, PTR_BITS),
        "base_ptr": u64(raw, 0x30),
        "ctx_frame_ptr": u64(raw, 0x38),
        "ctx_rec_ptr": u64(raw, 0x40),
        "a_from_frame": u64(raw, 0x48),
        "b_from_frame": u64(raw, 0x50),
        "a_from_rec": u64(raw, 0x58),
        "b_from_rec": u64(raw, 0x60),
        "table_idx_active": u32(raw, 0x68),
        "table_valid": u32(raw, 0x6C),
        "bias_valid": u32(raw, 0x70),
        "static_flags": u32(raw, 0x74),
        "static_flags_hex": f"0x{u32(raw, 0x74):08X}",
        "static_flags_names": bits(u32(raw, 0x74), STATIC_FLAGS),
        "table09_patched": bool(u32(raw, 0x74) & 0x1),
        "deadband_12x_hook_active": bool(u32(raw, 0x74) & 0x2),
        "adaptive_gears_active": bool(u32(raw, 0x74) & 0x4),
        "crc32_stored": f"{crc_stored:08X}",
        "crc32_calc": f"{crc_calc:08X}",
    })
    out["adapt"] = {
        "cur_gear": u32(raw, AD_HEADER["cur_gear"]),
        "max_gear": u32(raw, AD_HEADER["max_gear"]),
        "tightens": u32(raw, AD_HEADER["tightens"]),
        "rebounds": u32(raw, AD_HEADER["rebounds"]),
        "defocus_widens": u32(raw, AD_HEADER["defocus_widens"]),
        "ff_widens": u32(raw, AD_HEADER["ff_widens"]),
        "guard_fail": u32(raw, AD_HEADER["guard_fail"]),
        "adapt_writes": u32(raw, AD_HEADER["adapt_writes"]),
        "mean_y": u32(raw, AD_HEADER["mean_y"]),
        "grad_x": u32(raw, AD_HEADER["grad_x"]),
        "cv": u32(raw, AD_HEADER["cv"]),
        "ff_age_ms": u32(raw, AD_HEADER["ff_age_ms"]),
        "osc": u32(raw, AD_HEADER["osc"]),
        "adapt_version": u32(raw, AD_HEADER["adapt_version"]),
        "table_x": u32(raw, AD_HEADER["table_x"]),
        "rb_fail": u32(raw, AD_HEADER["rb_fail"]),
        "table_thr": u32(raw, AD_HEADER["table_thr"]),
    }
    out["adapt"]["cur_gear_x"] = (
        GEAR_X[out["adapt"]["cur_gear"]]
        if out["adapt"]["cur_gear"] < 3 else 0)
    out["adapt"]["max_gear_x"] = (
        GEAR_X[out["adapt"]["max_gear"]]
        if out["adapt"]["max_gear"] < 3 else 0)
    checks["adapt_version_3"] = out["adapt"]["adapt_version"] == VERSION
    checks["adapt_gear_range"] = (out["adapt"]["cur_gear"] < 3 and
                                  out["adapt"]["max_gear"] < 3)
    checks["adapt_table_consistent"] = (
        out["adapt"]["table_x"] in GEARS and
        out["adapt"]["table_thr"] ==
        TABLE_GEAR_THR.get(out["adapt"]["table_x"], -1))
    checks["adapt_cur_equals_table"] = (
        out["adapt"]["cur_gear_x"] == out["adapt"]["table_x"] or
        out["adapt"]["guard_fail"] != 0)

    # Phase R8 five-word defocus capture (0xA029EA0C0, read-only).
    defocus = [i32(raw, R8_DEFOCUS + 4 * i) for i in range(R8_WORDS)]
    r8_valid = u32(raw, R8_VALID)
    out["defocus"] = {
        "magic": f"0x{u32(raw, R8_MAGIC_OFF):08X}",
        "magic_ok": u32(raw, R8_MAGIC_OFF) == R8_MAGIC,
        "words": defocus,
        "nonzero": sum(1 for v in defocus if v != 0),
        "valid": bool(r8_valid),
        "reads": u32(raw, R8_READS),
    }
    out["liveview"] = {
        "frames": u32(raw, LV_FRAMES),
        "last": u32(raw, LV_LAST),
        "misc": u32(raw, LV_MISC),
    }
    checks["r8_defocus_magic"] = u32(raw, R8_MAGIC_OFF) == R8_MAGIC
    checks["r8_defocus_valid_flag"] = r8_valid in (0, 1)
    checks["r8_defocus_words"] = len(defocus) == R8_WORDS

    table = []
    for i in range(TABLE_ENTRIES):
        e = decode_table_entry(raw, 0x78 + i * TABLE_STRIDE)
        e["idx"] = i
        table.append(e)
    out["table_entries"] = table
    out["table_nonzero"] = [
        {"idx": e["idx"], **{k: v for k, v in e.items() if k != "raw"}}
        for e in table
        if any(e[k] for k in ("x_factor_plus1", "y_factor_plus1",
                              "threshold_18", "field_20", "x_size_2c",
                              "y_size_30"))
    ]
    h9 = table[TABLE09_INDEX]
    out["table09_original"] = {k: h9[k] for k in TABLE_ORIG}
    out["table09_original_expected"] = TABLE_ORIG
    out["table09_original_intact"] = all(
        h9[k] == v for k, v in TABLE_ORIG.items())
    checks["table09_original_intact"] = out["table09_original_intact"]
    checks["table09_patched"] = out["table09_patched"]
    checks["deadband_12x_hook_active"] = out["deadband_12x_hook_active"]
    checks["adaptive_gears_active"] = out["adaptive_gears_active"]
    out["bias"] = {
        "signed_bytes": list(struct.unpack_from("<32b", raw, 0x778)),
        "hex": raw[0x778:0x798].hex(),
    }

    snaps = []
    for i in range(count):
        off = HEADER_BYTES + i * SNAP_BYTES
        try:
            s = decode_snapshot(raw[off:off + SNAP_BYTES])
            s["index"] = i
            s["file_offset"] = hx(off)
            snaps.append(s)
        except Exception as exc:  # noqa: BLE001 - report, never crash
            out["errors"].append(f"snapshot[{i}]: {exc}")
            checks["snapshots"] = False
    out["snapshots"] = snaps
    checks.setdefault("snapshots", True)
    checks["pointer_summary"] = bool(ptr_flags & 0x20) and bool(ptr_flags & 0x40)
    out["pointer_summary_resolved"] = checks["pointer_summary"]
    checks["smp_diag"] = (u32(raw, 0x28) & 0xFFFF) != 0
    periodic = [s for s in snaps
                if s["snap_reason"] & 0x0080]
    out["periodic_snapshots"] = len(periodic)
    checks["periodic_cap_6"] = len(periodic) <= 6
    bad_snaps = []
    for s in snaps:
        e = s["active_table_entry"]
        # Phase R19: the production firmware retires the L2AF snapshot
        # serializer, so a container can legitimately carry MAX zero-filled
        # snapshot slots.  Such a slot is "not applicable", never a mismatch.
        if (isinstance(e, dict) and s.get("cntvct") == 0 and
                e.get("x1_1c") == 0 and e.get("threshold_18") == 0 and
                e.get("w_24") == 0 and e.get("h_28") == 0):
            s["active_table_gear_x"] = 0
            s["active_table_gear_y"] = 0
            s["active_table_threshold"] = 0
            s["active_table_entry_is_table09"] = True
            continue
        bad = {k: e.get(k) for k, v in TABLE_INVARIANT.items()
               if e.get(k) != v}
        x1 = e.get("x1_1c")
        x2 = e.get("x2_2c")
        y1 = e.get("y1_20")
        y2 = e.get("y2_30")
        thr = e.get("threshold_18")
        if x1 not in GEARS:
            bad["x1_1c"] = x1
        if x2 != x1:
            bad["x2_2c"] = x2
        if y1 != y2:
            bad["y1_20"] = y1
            bad["y2_30"] = y2
        if thr != TABLE_GEAR_TUPLES.get((x1, y1), -1):
            bad["threshold_18"] = thr
        s["active_table_gear_x"] = x1
        s["active_table_gear_y"] = y1
        s["active_table_threshold"] = thr
        s["active_table_entry_is_table09"] = not bad
        if bad:
            bad_snaps.append({"index": s["index"],
                              "fields": bad})
    out["table09_snapshot_mismatches"] = bad_snaps
    out["table09_snapshot_patched"] = not bad_snaps
    checks["table09_snapshot_patched"] = not bad_snaps
    required = all(v for k, v in checks.items()
                   if not (allow_unresolved and k == "pointer_summary"))
    out["verdict"] = "PASS" if required else "FAIL"
    out["allow_unresolved_pointers"] = allow_unresolved
    return out


def print_summary(doc: dict) -> None:
    print(f"Z8BR_L2AF  file={doc.get('file')}  bytes={doc.get('bytes')}")
    print(f"verdict={doc.get('verdict')}  count={doc.get('count')}/"
          f"{doc.get('max_snaps')}  writes={doc.get('writes')}")
    print(f"CRC32 stored={doc.get('crc32_stored')} calc={doc.get('crc32_calc')} "
          f"boot_cntvct={doc.get('boot_cntvct')} "
          f"smp_diag={doc.get('smp_diag_hex')}")
    print(f"ptr_flags=0x{doc.get('ptr_flags', 0):04X} "
          f"{', '.join(doc.get('ptr_flag_names', []))}")
    print(f"base={hx(doc.get('base_ptr', 0))} "
          f"A={hx(doc.get('a_from_frame', 0))} "
          f"B={hx(doc.get('b_from_frame', 0))} "
          f"ctx_frame={hx(doc.get('ctx_frame_ptr', 0))} "
          f"ctx_rec={hx(doc.get('ctx_rec_ptr', 0))}")
    print(f"table_idx={doc.get('table_idx_active')} "
          f"table_valid={doc.get('table_valid')} "
          f"bias_valid={doc.get('bias_valid')} "
          f"table_nonzero_entries={len(doc.get('table_nonzero', []))}")
    print(f"static_flags={doc.get('static_flags_hex')} "
          f"({', '.join(doc.get('static_flags_names', [])) or '-'}) "
          f"periodic_snapshots={doc.get('periodic_snapshots')}")
    df = doc.get("defocus") or {}
    lv = doc.get("liveview") or {}
    print(f"defocus magic={df.get('magic')} ok={df.get('magic_ok')} "
          f"words={df.get('words')} nonzero={df.get('nonzero')} "
          f"valid={df.get('valid')} reads={df.get('reads')}")
    print(f"liveview frames={lv.get('frames')} last={lv.get('last')} "
          f"misc={lv.get('misc')}")
    t9 = doc.get("table09_original") or {}
    print(f"table[09] ORIGINAL header: thr={t9.get('threshold_18')} "
          f"x1={t9.get('x1_1c')} y1={t9.get('y1_20')} "
          f"W={t9.get('w_24')} H={t9.get('h_28')} "
          f"x2={t9.get('x2_2c')} y2={t9.get('y2_30')} "
          f"intact={doc.get('table09_original_intact')}")
    print(f"table[09] snapshot gears: 96/72/56 X with Y 104/104/104 valid, "
          f"W/H invariant, all_patched="
          f"{doc.get('table09_snapshot_patched')}")
    for e in doc.get("table_nonzero", []):
        print(f"  table[{e['idx']:02d}] X+1={e['x_factor_plus1']} "
              f"Y+1={e['y_factor_plus1']} thr={e['threshold_18']} "
              f"xsize={e['x_size_2c']} ysize={e['y_size_30']}")
    for s in doc.get("snapshots", []):
        d0 = s["d0"]
        d2 = s["d2"]
        a = s["block_a"]
        con = s["contaf"]
        te = s["active_table_entry"]
        print(f"  snap[{s['index']:02d}] cv={s['cntvct']} "
              f"reason=0x{s['snap_reason']:04X} "
              f"({','.join(s['snap_reason_names']) or '-'}) "
              f"slot={s['rec_slot_idx']} table_idx={s['table_idx']} "
              f"static=0x{s['flags']:X} "
              f"a3_word=0x{con['a3_word_84']:08X} "
              f"(byte0={con['a3_byte0']}, w20={con['w20_byte1']}) "
              f"focus_err={con['field_18_focus_error_i32']} "
              f"frame120={con['field_6c_frame_counter_120hz']} "
              f"af_en={s['af_enabled_90']}")
        print(f"    contaf +70/+74/+78="
              f"{con['field_70']}/{con['field_74']}/{con['field_78']} "
              f"table[09] thr={te['threshold_18']} "
              f"x1={te['x1_1c']} y1={te['y1_20']} "
              f"W={te['w_24']} H={te['h_28']} "
              f"x2={te['x2_2c']} y2={te['y2_30']}")
        print(f"    D0 mode=0x{d0['af_area_mode_04']:X} "
              f"rects={[(r['x'], r['y'], r['w'], r['h']) for r in d0['rects']]} "
              f"sub78={d0['subwindow_78']} sub8c={d0['subwindow_8c']}")
        print(f"    D2 seq={d2['seq']} box={d2['box_0c']} "
              f"score={d2['score_14']} valid={d2['valid_44']}")
        print(f"    A box1={a['box1_40']} box2={a['box2_8a']} "
              f"bias=({a['bias_92']},{a['bias_94']}) "
              f"deadband=({a['deadband_c4']},{a['deadband_c6']},"
              f"{a['deadband_d0']})")
        ax = s["aux"]
        print(f"    aux state={hx(ax['afc_state_ptr'])} "
              f"lens=({ax['lens0_s16']},{ax['lens1_u16']}) "
              f"A_c0c2c8=({ax['a_c0']},{ax['a_c2']},{ax['a_c8']}) "
              f"flags=0x{ax['aux_flags']:X}")
    if doc.get("errors"):
        print("errors:")
        for e in doc["errors"]:
            print(f"  - {e}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("file", type=pathlib.Path)
    ap.add_argument("--json", type=pathlib.Path, default=None)
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--strict", action="store_true",
                    help="treat any pointer-summary mismatch as FAIL")
    ap.add_argument("--allow-unresolved", action="store_true",
                    help="diagnostic BOOT snapshot with NULL/unresolved A/B is "
                         "valid (CRC/structure still checked)")
    args = ap.parse_args()
    if not args.file.exists():
        print(f"missing file: {args.file}", file=sys.stderr)
        return 2
    doc = decode(args.file, allow_unresolved=args.allow_unresolved)
    if args.strict:
        pf = doc.get("ptr_flags", 0)
        need = 0x0001 | 0x0002 | 0x0004 | 0x0020 | 0x0040
        if (pf & need) != need:
            doc["checks"]["strict_pointer_summary"] = False
            doc["verdict"] = "FAIL"
            doc["errors"].append(
                f"strict pointer summary 0x{pf:04X} lacks 0x{need:04X}")
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(doc, indent=2) + "\n",
                             encoding="utf-8")
    if not args.quiet:
        print_summary(doc)
    return 0 if doc.get("verdict") == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
