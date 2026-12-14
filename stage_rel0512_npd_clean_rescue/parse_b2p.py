#!/usr/bin/env python3
"""Standalone parser for the Phase R14 A:\\Z8BR_B2P.BIN container.

Verifies the "Z8BRB2P6" magic (version 6), the trailing IEEE CRC32 and the
fixed 0xB30-byte R5/R8/R9/R14 ReID/land5/cand26/GV380T telemetry section,
then prints:
  * the runtime class table at 0xA029D7230 (15 u32) and idle-skip counter;
  * every captured People/Animal rec0 with the R2-Adapt active-part rule
    (w != 0 && h != 0 && flag == 0);
  * every captured live Bird mode-2 record window (rec0 + up to 7 aliases);
  * R4 Sticky Multi-Bird ReID telemetry (lock/swap/eye/coast/reject counters,
    alpha-beta position/velocity, 24-bin histograms, consumer P3 before/after,
    active-coast holds, the 500 ms D[2] drop limit, the saved prototype and
    the locked bird's own proto_hist[24]);
  * the three CPU1 histogram-worker counters (runs / ok / chain_fail);
  * the read-only upstream 26-slot candidate array dump (cand26: exact raw
    caller VA, every-call seen count, active count, up to 8 x 0x50 raw slot
    headers beginning at cand26+0x20 with the live int8_t P0/P1/P3/P4 pool
    indices, state (+0x14) and status (+0x34));
  * the R8 Grade-A pool calibration/rescue telemetry: pool_va, pool_cal_ok,
    denoms at 0xA04851C84+4/+6 and the mapped P3/P0 boxes;
  * R5 Run #16 blind-spot diagnostics: cand26 NULL / bad-pointer / lock-busy /
    no-capture-buffer skip counters, so a future run can distinguish "never
    called" from "seen but skipped" even when cand26 == 0;
  * R5/R6 adaptive AF-box colour state: af_color_rgba (0 stock), the
    theme_total_calls counter (EVERY type-0 GUI colour lookup, bumped by the
    single R6 hook at 0x4032DE68), the theme_calls_active remap counter,
    per-index hits for 50/54/60 and up to four distinct packed (index, x30)
    entries decoded from theme_lr[0..3];
  * the R14 GV380T paint-colour + caller-LR table ("GR14", 0x890..0xB30):
    the 32-byte header and all 20 x 32-byte entries with rgba, R/G/B/A,
    caller_lr, grand_lr, great_lr, hits, g2_hits, c0_mode and four coords;
  * R3 CPU1 land5 shadow records (48x48 real-model inference, 12 % margin).

Usage:
    python3 parse_b2p.py Z8BR_B2P.BIN [--json OUT.json]
"""
from __future__ import annotations

import argparse
import binascii
import json
import pathlib
import struct
import sys

MAGIC = b"Z8BRB2P6"
VERSION = 6
HEADER = 0x100
PEOPLE_MAX = 16
CAND_MAX = 8
PEOPLE_REC = 0x210
CAND_REC = 0x830
PEOPLE_OFF = 0x100
CAND_OFF = PEOPLE_OFF + PEOPLE_MAX * PEOPLE_REC
REID_OFF = CAND_OFF + CAND_MAX * CAND_REC
# R15 grows the ReID section to 0xB80 (28,420 B container).  The parser still
# accepts the R9 27,668 B, R10 27,684 B, R12 27,700 B and R14 28,340 B v6
# containers byte-for-byte.
REID_BYTES = 0xB80
FILE_BYTES = REID_OFF + REID_BYTES + 4
SUPPORTED_FILE_BYTES = {
    27_668: 0x890,
    27_684: 0x8A0,
    27_700: 0x8B0,
    28_340: 0xB30,
    28_420: 0xB80,
}
BIRD_RECORDS = 8
BIRD_REC_BYTES = 0x100

PART_NAMES = ("P0", "P1", "P2", "P3", "P4", "P5")
CAND_HOOK_VA = 0x410F2F38
R4_MAGIC = b"Z8R5REID"
R5_THEME_MAGIC = b"Z8R5THM\x00"
R9_MAGIC = 0x31423852
R9 = {
    "magic": 0x83C, "lv_frames": 0x840, "lv_last": 0x844,
    "mode_overrides": 0x848, "rescues": 0x84C,
    "obj_ok": 0x850, "obj_multi": 0x854, "obj_bad": 0x858,
    "pool_cal_ok": 0x85C,
    "denom_w": 0x860, "denom_h": 0x862, "pool_va": 0x864,
    "p3": 0x86C, "p0": 0x876,
    # Phase R9 zero-blind-spot tail (0x880..0x890).
    "bad_cls": 0x880, "bad_pos": 0x884,
    "bad_sz": 0x888, "last_bad_raw": 0x88C,
}
# Phase R10 AF-box Region-6 recolor telemetry (0x890..0x8A0) in the legacy
# 27,684 B v6 container.
R10 = {
    "commits": 0x890, "recolors": 0x894,
    "last_wh": 0x898, "idx_mask": 0x89C,
    "palette_target": 11,
}
# Phase R12 pure Layer-1 AF-overlay telemetry (0x890..0x8B0) in the 27,700 B
# v6 container.  The eight words REPLACE the R10 Region-6 and R11 all-slot
# blocks in the same 32 bytes.
L1 = {
    "commits": 0x890, "recolors": 0x894,
    "last_wh": 0x898, "idx_mask": 0x89C,
    "buf_ok_fail": 0x8A0, "slot_dirty": 0x8A4,
    "last_xy": 0x8A8, "last_slot_type": 0x8AC,
    "palette_target": 11,
}
# Phase R19 compact telemetry block (0x890..0x990) in the 28,420 B v6
# container.  One 64 x u32 "r19t" record: live + shadow depth vote with the
# live 3x3 grid-consensus evidence, error-coast, visual seqlock, the
# Bird/Animal Slim NEON counters and the post-boot adaptive Gear mirror.
R19T_MAGIC = 0x54393152
R19T = {
    "magic": 0x890, "version": 0x894, "size": 0x898,
    "vote_calls": 0x89C, "vote_n2_calls": 0x8A0,
    "vote_splits": 0x8A4, "vote_overrides": 0x8A8,
    "vote_max_n": 0x8AC, "vote_last_n": 0x8B0,
    "vote_last_t": 0x8B4, "vote_t_max": 0x8B8,
    "vote_prev_pos": 0x8BC, "vote_prev_valid": 0x8C0,
    "vote_last_out": 0x8C4, "vote_max_spread": 0x8C8,
    "vote_last_spread": 0x8CC, "vote_n2_sum": 0x8D0,
    "vote_shadow_splits": 0x8D4, "vote_shadow_overrides": 0x8D8,
    "vote_shadow_last_out": 0x8DC, "vote_spread_hist": 0x8E0,
    "coast_calls": 0x900, "coast_holds": 0x904,
    "coast_releases": 0x908, "coast_run": 0x90C,
    "coast_min_err": 0x910, "coast_max_err": 0x914,
    "coast_last_raw": 0x918, "coast_last_out": 0x91C,
    "coast_last_t": 0x920,
    "vis_gear": 0x924, "vis_db": 0x928,
    "vis_cx": 0x92C, "vis_cy": 0x930,
    "bird_reject_mask": 0x934,
    "animal_mode_calls": 0x938, "animal_class2_calls": 0x93C,
    "animal_gate_pass": 0x940, "animal_worker_runs": 0x944,
    "animal_write_p4": 0x948, "animal_write_p0": 0x94C,
    "neon_runs": 0x950, "neon_last_us": 0x954, "crc_skips": 0x958,
    "animal_p1_runs": 0x95C, "animal_write_p1": 0x960,
    "vote_grid_ok": 0x964, "vote_grid_cells": 0x968,
    "l2_tightens": 0x96C, "l2_widens_writes": 0x970,
    "l2_state_ff": 0x974,
    "reserved": 0x978,
}

# R5/R6 appended theme/cand26 block (0x7E0..0x83C), inside the 0x840 section.
R5 = {
    "magic": 0x7E0,
    "af_color": 0x7E8,
    "theme_calls": 0x7EC,
    "theme_total_calls": 0x7F0,
    "theme_hits": 0x7F4,
    "theme_lr": 0x800,
    "cand26_raw_va": 0x820,
    "cand26_seen": 0x828,
    "cand26_null": 0x82C,
    "cand26_bad_ptr": 0x830,
    "cand26_lock_busy": 0x834,
    "cand26_no_cap": 0x838,
}
LR_IDX_SHIFT = 48
LR_ADDR_MASK = (1 << 48) - 1

# R4 trailing telemetry section offsets (R3 offsets are unchanged).
R3 = {
    "magic": 0x000, "version": 0x008, "bytes": 0x00C,
    "locks": 0x010, "swaps": 0x018, "eye_promotes": 0x020,
    "coast_recoveries": 0x028, "rejects": 0x030, "releases": 0x038,
    "lock_ms": 0x040, "last_k": 0x044, "body_w": 0x048, "body_h": 0x04C,
    "cx": 0x050, "cy": 0x054, "vx": 0x058, "vy": 0x05C,
    "hist_valid": 0x060, "hist_ms": 0x064, "hist_count": 0x068,
    "hist_boxes": 0x06C, "hists": 0x08C, "cost": 0x14C,
    "last_score": 0x154,
    "p3_ptr_before": 0x158, "p3_box_before": 0x160,
    "p3_ptr_after": 0x170, "p3_box_after": 0x178,
    "land5_runs": 0x188, "land5_ok": 0x190,
    "land5_mode0": 0x198, "land5_mode1": 0x19C,
    "land5_count": 0x1A0, "land5_last_seq": 0x1A4,
    "land5_rec": 0x1B0,
    # R4 appended fields.
    "coast_holds": 0x4B0,
    "af_drop_limit_ms": 0x4B8, "af_drop_age_ms": 0x4BC,
    "saved_valid": 0x4C0, "saved_cx": 0x4C4, "saved_cy": 0x4C8,
    "proto_valid": 0x4CC, "proto_hist": 0x4D0,
    "hist_runs": 0x500, "hist_ok": 0x508, "hist_chain_fail": 0x510,
    "cand26_va": 0x518, "cand26_calls": 0x520,
    "cand26_active": 0x524, "cand26_slots": 0x528,
    "cand26_idx": 0x530, "cand26_status": 0x540,
    "cand26_snaps": 0x560,
}
CAND26_MAX = 8
CAND26_SNAP = 0x50
# Grade-A: the 80-byte snapshot starts at the TRUE slot header (cand26+0x20).
# Its first twelve bytes are live int8_t sub-pool indices; +0x14 is state and
# +0x34 is status.  The old +0x30 base / +0x38 "object pointer" was wrong.
SLOT_STATUS_OFF = 0x34
SLOT_STATE_OFF = 0x14
SLOT_P0_IDX = 6
SLOT_P1_IDX = 7
SLOT_P3_IDX = 10
SLOT_P4_IDX = 11
LAND5_REC = 0x60
LAND5_MAX = 8
L5 = {
    "seq": 0x00, "mode": 0x04, "cls": 0x08, "ok": 0x0C, "runs": 0x10,
    "infer_us": 0x14, "face": 0x18, "expanded": 0x20, "pts": 0x30,
}


def u32(b: bytes, o: int) -> int:
    return struct.unpack_from("<I", b, o)[0]


def u64(b: bytes, o: int) -> int:
    return struct.unpack_from("<Q", b, o)[0]


def s32(b: bytes, o: int) -> int:
    return struct.unpack_from("<i", b, o)[0]


def u16(b: bytes, o: int) -> int:
    return struct.unpack_from("<H", b, o)[0]


def s16(b: bytes, o: int) -> int:
    return struct.unpack_from("<h", b, o)[0]


def load(path: pathlib.Path) -> bytes:
    data = path.read_bytes()
    if len(data) < HEADER + 4:
        raise SystemExit(f"short file: {len(data)} B")
    if data[0:8] != MAGIC:
        raise SystemExit(f"bad magic {data[0:8]!r} (want {MAGIC!r})")
    ver = u32(data, 0x008)
    if ver != VERSION:
        raise SystemExit(f"bad version {ver} (want {VERSION})")
    if u32(data, 0x00C) != HEADER:
        raise SystemExit("bad header size")
    hdr_file = u32(data, 0x010)
    if hdr_file != len(data):
        raise SystemExit(f"header file_bytes {hdr_file} != {len(data)}")
    if len(data) not in SUPPORTED_FILE_BYTES:
        raise SystemExit(f"bad file size {len(data)} "
                         f"(want one of {sorted(SUPPORTED_FILE_BYTES)})")
    crc_file = u32(data, len(data) - 4)
    crc_calc = binascii.crc32(data[:-4]) & 0xFFFFFFFF
    if crc_file != crc_calc:
        raise SystemExit(f"CRC32 mismatch file=0x{crc_file:08X} "
                         f"calc=0x{crc_calc:08X}")
    if u32(data, 0x014) != PEOPLE_REC:
        raise SystemExit("bad people record size")
    if u32(data, 0x018) != CAND_REC:
        raise SystemExit("bad cand record size")
    if u32(data, 0x01C) != PEOPLE_MAX or u32(data, 0x020) != CAND_MAX:
        raise SystemExit("bad max slot counts")
    pc = u32(data, 0x024)
    cc = u32(data, 0x028)
    if pc > PEOPLE_MAX or cc > CAND_MAX:
        raise SystemExit(f"count out of range people={pc} cand={cc}")
    return data


def parse_parts(data: bytes, rec: int) -> list:
    parts = []
    for i in range(6):
        p = rec + 0x20 + i * 0x14
        w = u16(data, p + 0x08)
        h = u16(data, p + 0x0A)
        flag = u16(data, p + 0x0E)
        parts.append({
            "name": PART_NAMES[i],
            "desc_id": u16(data, p + 0x00),
            "cx": u16(data, p + 0x04),
            "cy": u16(data, p + 0x06),
            "w": w,
            "h": h,
            "score": u16(data, p + 0x0C),
            "flag": flag,
            "aux": u16(data, p + 0x10),
            "active": bool(w != 0 and h != 0 and flag == 0),
        })
    return parts


def parse_people(data: bytes, idx: int) -> dict:
    base = PEOPLE_OFF + idx * PEOPLE_REC
    meta = {
        "index": idx,
        "tick_ms": u32(data, base + 0x000),
        "mode": u32(data, base + 0x004),
        "seq": u32(data, base + 0x008),
        "part_mask": u32(data, base + 0x00C),
        "af_state_status": u32(data, base + 0x010),
        "af_state_valid": u32(data, base + 0x014),
        "result_va": u64(data, base + 0x018),
        "af_state_va": u64(data, base + 0x020),
        "rec_count": u32(data, base + 0x028),
        "rec_valid": u32(data, base + 0x02C),
        "rec_class": u32(data, base + 0x030),
        "rec_type": u32(data, base + 0x034),
        "rec_score": u32(data, base + 0x038),
        "header_seq": u32(data, base + 0x03C),
    }
    d = base + 0x100
    meta["result_header"] = {
        "mode": u32(data, d + 0x00),
        "seq": u32(data, d + 0x04),
        "flags": data[d + 0x08:d + 0x0C].hex(),
    }
    r = d + 0x10
    rec = {
        "seq": u32(data, r + 0x00),
        "count": u32(data, r + 0x04),
        "flags": u32(data, r + 0x08),
        "subcode": u32(data, r + 0x0C),
        "type": u32(data, r + 0x10),
        "class": u32(data, r + 0x14),
        "valid": u32(data, r + 0x18),
        "score": u32(data, r + 0x1C),
    }
    parts = parse_parts(data, r)
    meta["rec"] = rec
    meta["parts"] = parts
    meta["active_parts"] = sum(1 for p in parts if p["active"])
    meta["idle_bg"] = bool(rec["class"] == 6 and rec["valid"] == 0 and
                           rec["type"] == 7)
    return meta


def parse_cand(data: bytes, idx: int) -> dict:
    base = CAND_OFF + idx * CAND_REC
    meta = {
        "index": idx,
        "tick_ms": u32(data, base + 0x000),
        "alias_count": u32(data, base + 0x004),
        "mode": u32(data, base + 0x008),
        "ctx_seq": u32(data, base + 0x00C),
        "active_count": u32(data, base + 0x010),
        "distinct_count": u32(data, base + 0x014),
        "record_count": u32(data, base + 0x018),
        "primary_idx": s32(data, base + 0x01C),
        "container_va": u64(data, base + 0x020),
        "ctx_va": u64(data, base + 0x028),
    }
    d = base + 0x30
    records = []
    records_n = min(meta["record_count"], BIRD_RECORDS)
    distinct_keys = []
    for i in range(records_n):
        r = d + i * BIRD_REC_BYTES
        rec = {
            "seq": u32(data, r + 0x00),
            "count": u32(data, r + 0x04),
            "flags": u32(data, r + 0x08),
            "subcode": u32(data, r + 0x0C),
            "type": u32(data, r + 0x10),
            "class": u32(data, r + 0x14),
            "valid": u32(data, r + 0x18),
            "score": u32(data, r + 0x1C),
        }
        parts = parse_parts(data, r)
        active = sum(1 for p in parts if p["active"])
        rec["active_parts"] = active
        rec["parts"] = parts
        box = None
        if active:
            p3 = parts[3]
            if p3["active"]:
                box = (p3["cx"], p3["cy"], p3["w"], p3["h"])
            else:
                for p in parts:
                    if p["active"]:
                        box = (p["cx"], p["cy"], p["w"], p["h"])
                        break
        rec["box"] = box
        rec["bird_candidate"] = bool(
            rec["class"] == 1 and rec["valid"] != 0 and
            rec["type"] in (2, 7) and active > 0)
        if rec["bird_candidate"] and box is not None and box not in distinct_keys:
            distinct_keys.append(box)
        records.append(rec)
    meta["records"] = records
    meta["parsed_distinct"] = len(distinct_keys)
    meta["hook_va"] = CAND_HOOK_VA
    return meta


def parse_cand26(data: bytes, base: int) -> dict:
    slots = u32(data, base + R3["cand26_slots"])
    active = u32(data, base + R3["cand26_active"])
    if slots > CAND26_MAX:
        raise SystemExit(f"cand26 snapshot count {slots} > {CAND26_MAX}")
    if active > 26:
        raise SystemExit(f"cand26 active count {active} > 26")
    snaps = []
    for i in range(slots):
        idx = data[base + R3["cand26_idx"] + i]
        status = u32(data, base + R3["cand26_status"] + 4 * i)
        raw = data[base + R3["cand26_snaps"] + i * CAND26_SNAP:
                   base + R3["cand26_snaps"] + (i + 1) * CAND26_SNAP]
        def s8(off: int) -> int:
            v = raw[off]
            return v - 256 if v >= 128 else v

        snaps.append({
            "index": idx,
            "status": status,
            "state": u32(raw, SLOT_STATE_OFF),
            "pool_idx": [s8(off) for off in range(12)],
            "p0_idx": s8(SLOT_P0_IDX),
            "p1_idx": s8(SLOT_P1_IDX),
            "p3_idx": s8(SLOT_P3_IDX),
            "p4_idx": s8(SLOT_P4_IDX),
            "raw_hex": raw.hex(),
        })
    return {
        "va": u64(data, base + R3["cand26_va"]),
        "raw_va": u64(data, base + R5["cand26_raw_va"]),
        "calls": u32(data, base + R3["cand26_calls"]),
        "seen": u32(data, base + R5["cand26_seen"]),
        "null": u32(data, base + R5["cand26_null"]),
        "bad_ptr": u32(data, base + R5["cand26_bad_ptr"]),
        "lock_busy": u32(data, base + R5["cand26_lock_busy"]),
        "no_cap": u32(data, base + R5["cand26_no_cap"]),
        "active": active,
        "slots": slots,
        "snapshots": snaps,
    }


def parse_r5_theme(data: bytes, base: int) -> dict:
    """Decode the fixed-VA R6 theme state exported by the GUI hook."""
    color = u32(data, base + R5["af_color"])
    lr = [u64(data, base + R5["theme_lr"] + 8 * i) for i in range(4)]
    return {
        "magic": data[base + R5["magic"]:base + R5["magic"] + 8]
                 .decode("ascii", "replace"),
        "magic_ok": data[base + R5["magic"]:base + R5["magic"] + 8] ==
                    R5_THEME_MAGIC,
        "af_color_rgba": color,
        "af_color_hex": f"0x{color:08X}",
        "af_color_name": ("stock" if color == 0 else
                          "ice-cyan #00FFFF" if color == 0x00FFFFFF else
                          "bright-pink #FF69B4" if color == 0xFF69B4FF else
                          "unknown"),
        "theme_total_calls": u32(data, base + R5["theme_total_calls"]),
        "theme_calls_active": u32(data, base + R5["theme_calls"]),
        "theme_idx_hits": [u32(data, base + R5["theme_hits"] + 4 * i)
                           for i in range(3)],
        "theme_lr": lr,
        "theme_lr_entries": [
            {"slot": i, "idx": (v >> LR_IDX_SHIFT) & 0xFFFF,
             "lr": v & LR_ADDR_MASK, "packed": v,
             "lr_hex": f"0x{v & LR_ADDR_MASK:X}"}
            for i, v in enumerate(lr) if v != 0
        ],
    }


def parse_r9_block(data: bytes, base: int) -> dict:
    """Decode the R8 Grade-A rescue block plus the R9 decode-reject tail."""
    lv_last = u32(data, base + R9["lv_last"])
    p3 = [u16(data, base + R9["p3"] + 2 * j) for j in range(5)]
    p0 = [u16(data, base + R9["p0"] + 2 * j) for j in range(5)]
    return {
        "magic": u32(data, base + R9["magic"]),
        "magic_ok": u32(data, base + R9["magic"]) == R9_MAGIC,
        "lv_frames": u32(data, base + R9["lv_frames"]),
        "lv_last_mean": lv_last & 0xFF,
        "lv_last_grad": (lv_last >> 8) & 0xFF,
        "cand26_rescues": u32(data, base + R9["rescues"]),
        "cand26_obj_ok": u32(data, base + R9["obj_ok"]),
        "cand26_obj_multi": u32(data, base + R9["obj_multi"]),
        "cand26_obj_bad": u32(data, base + R9["obj_bad"]),
        "pool_cal_ok": u32(data, base + R9["pool_cal_ok"]),
        "pool_denom_w": u16(data, base + R9["denom_w"]),
        "pool_denom_h": u16(data, base + R9["denom_h"]),
        "pool_va": u64(data, base + R9["pool_va"]),
        "cand26_p3": {
            "cx": p3[0], "cy": p3[1], "w": p3[2], "h": p3[3],
            "score": p3[4], "present": int(p3[2] != 0 and p3[3] != 0),
        },
        "cand26_p0": {
            "cx": p0[0], "cy": p0[1], "w": p0[2], "h": p0[3],
            "score": p0[4], "present": int(p0[2] != 0 and p0[3] != 0),
        },
        "mode_overrides": u32(data, base + R9["mode_overrides"]),
        "cand26_bad_cls": u32(data, base + R9["bad_cls"]),
        "cand26_bad_pos": u32(data, base + R9["bad_pos"]),
        "cand26_bad_sz": u32(data, base + R9["bad_sz"]),
        "cand26_last_bad_raw": u32(data, base + R9["last_bad_raw"]),
    }


def parse_r10_block(data: bytes, base: int) -> dict:
    """Decode the 16-byte R10 AF-box / Region-6 telemetry block."""
    last_wh = u32(data, base + R10["last_wh"])
    mask = u32(data, base + R10["idx_mask"])
    return {
        "commits": u32(data, base + R10["commits"]),
        "recolors": u32(data, base + R10["recolors"]),
        "last_wh": last_wh,
        "last_w": last_wh & 0xFFFF,
        "last_h": (last_wh >> 16) & 0xFFFF,
        "idx_mask": mask,
        "idx_mask_hex": f"0x{mask:08X}",
        "indices_seen": [i for i in range(32) if (mask >> i) & 1],
        "palette_target": R10["palette_target"],
        "palette_target_name": "stock Pure Blue #0000FF (index 11)",
    }


def parse_l1_block(data: bytes, base: int) -> dict:
    """Decode the 32-byte R12 pure Layer-1 AF-overlay telemetry block.

    Hook #7 is Layer-1 only, so every counter here is a 0x3400..0x3690
    indexed-overlay event on slots 0..9 for both units.  Layer 0
    (0x2400..0x2690 YYUV+Alpha HUD/MENU) never reaches the observer.
    """
    wh = u32(data, base + L1["last_wh"])
    idx = u32(data, base + L1["idx_mask"])
    okfail = u32(data, base + L1["buf_ok_fail"])
    slotdirty = u32(data, base + L1["slot_dirty"])
    xy = u32(data, base + L1["last_xy"])
    st = u32(data, base + L1["last_slot_type"])
    slot_mask = (slotdirty >> 16) & 0xFFFF
    dirty_mask = slotdirty & 0xFFFF
    return {
        "l1_commits": u32(data, base + L1["commits"]),
        "l1_recolors": u32(data, base + L1["recolors"]),
        "l1_last_wh": wh,
        "l1_last_w": wh & 0xFFFF,
        "l1_last_h": (wh >> 16) & 0xFFFF,
        "l1_idx_mask": idx,
        "l1_idx_mask_hex": f"0x{idx:08X}",
        "l1_indices_seen": [i for i in range(32) if (idx >> i) & 1],
        "l1_buf_ok": okfail & 0xFFFF,
        "l1_buf_fail": (okfail >> 16) & 0xFFFF,
        "l1_slot_mask": slot_mask,
        "l1_slot_mask_hex": f"0x{slot_mask:04X}",
        "l1_slots": [i for i in range(10) if (slot_mask >> i) & 1],
        "l1_dirty_slot_mask": dirty_mask,
        "l1_dirty_slot_mask_hex": f"0x{dirty_mask:04X}",
        "l1_dirty_slots": [i for i in range(10) if (dirty_mask >> i) & 1],
        "l1_last_xy": xy,
        "l1_last_x": xy & 0x3FFF,
        "l1_last_y": (xy >> 16) & 0x3FFF,
        "l1_last_slot_type": st,
        "l1_last_slot": st & 0xFF,
        "l1_last_en": (st >> 8) & 0xFF,
        "l1_last_stride": (st >> 16) & 0xFFFF,
        "layer": 1,
        "layer_bank": "0x3400..0x3690 indexed AF overlay",
        "layer0_commits": 0,
        "palette_target": L1["palette_target"],
    }


def parse_r19t_block(data: bytes, base: int) -> dict:
    """Decode the Phase R19 "r19t" telemetry block (0x890..0x990).

    Hook #7 live + shadow vote metrics and the 8-bin spread histogram, the
    Hook #8 (0x40DFFC78) error-coast metrics, the live visual seqlock and the
    Bird/Animal Slim NEON counters are exported once per B2P build from
    z8p_control_t.r19.
    """
    def gu(name):
        return u32(data, base + R19T[name])

    def gs(name):
        return s32(data, base + R19T[name])

    return {
        "magic": gu("magic"),
        "magic_hex": f"0x{gu('magic'):08X}",
        "magic_ok": gu("magic") == R19T_MAGIC,
        "version": gu("version"),
        "size": gu("size"),
        "vote_calls": gu("vote_calls"),
        "vote_n2_calls": gu("vote_n2_calls"),
        "vote_splits": gu("vote_splits"),
        "vote_overrides": gu("vote_overrides"),
        "vote_max_n": gu("vote_max_n"),
        "vote_last_n": gu("vote_last_n"),
        "vote_last_t": gs("vote_last_t"),
        "vote_t_max": gs("vote_t_max"),
        "vote_prev_pos": gs("vote_prev_pos"),
        "vote_prev_valid": gu("vote_prev_valid"),
        "vote_last_out": gs("vote_last_out"),
        "vote_max_spread": gs("vote_max_spread"),
        "vote_last_spread": gs("vote_last_spread"),
        "vote_n2_sum": gu("vote_n2_sum"),
        "vote_shadow_splits": gu("vote_shadow_splits"),
        "vote_shadow_overrides": gu("vote_shadow_overrides"),
        "vote_shadow_last_out": gs("vote_shadow_last_out"),
        "vote_spread_hist": [u32(data, base + R19T["vote_spread_hist"] + 4 * i)
                             for i in range(8)],
        "coast_calls": gu("coast_calls"),
        "coast_holds": gu("coast_holds"),
        "coast_releases": gu("coast_releases"),
        "coast_run": gu("coast_run"),
        "coast_min_err": gs("coast_min_err"),
        "coast_max_err": gs("coast_max_err"),
        "coast_last_raw": gs("coast_last_raw"),
        "coast_last_out": gs("coast_last_out"),
        "coast_last_t": gs("coast_last_t"),
        "vis_gear": gu("vis_gear"),
        "vis_db": gu("vis_db"),
        "vis_cx": gu("vis_cx"),
        "vis_cy": gu("vis_cy"),
        "bird_reject_mask": gu("bird_reject_mask"),
        "animal_mode_calls": gu("animal_mode_calls"),
        "animal_class2_calls": gu("animal_class2_calls"),
        "animal_gate_pass": gu("animal_gate_pass"),
        "animal_worker_runs": gu("animal_worker_runs"),
        "animal_write_p4": gu("animal_write_p4"),
        "animal_write_p0": gu("animal_write_p0"),
        "neon_runs": gu("neon_runs"),
        "neon_last_us": gu("neon_last_us"),
        "crc_skips": gu("crc_skips"),
        "animal_p1_runs": gu("animal_p1_runs"),
        "animal_write_p1": gu("animal_write_p1"),
        "vote_grid_ok": gu("vote_grid_ok"),
        "vote_grid_cells_last": gu("vote_grid_cells"),
        "vote_grid_count": gu("vote_grid_cells") & 0xFF,
        "vote_grid_row0": (gu("vote_grid_cells") >> 8) & 0xFF,
        "vote_grid_col0": (gu("vote_grid_cells") >> 16) & 0xFF,
        "l2_tightens": gu("l2_tightens"),
        "l2_widens_writes": gu("l2_widens_writes"),
        "l2_ff_widens": gu("l2_widens_writes") & 0xFFFF,
        "l2_writes": (gu("l2_widens_writes") >> 16) & 0xFFFF,
        "l2_state_ff": gu("l2_state_ff"),
        "l2_cur_gear": gu("l2_state_ff") & 0xFF,
        "l2_max_gear": (gu("l2_state_ff") >> 8) & 0xFF,
        "l2_pub_mean_y": (gu("l2_state_ff") >> 16) & 0xFF,
        "l2_pub_grad_x": (gu("l2_state_ff") >> 24) & 0xFF,
        "reserved": [u32(data, base + R19T["reserved"] + 4 * i)
                     for i in range(6)],
    }


def parse_r11_block(data: bytes, base: int) -> dict:
    """Decode the legacy R11 all-slot OSD telemetry block (compatibility)."""
    packed = u32(data, base + 0x8A4)
    wh = u32(data, base + 0x8A8)
    st = u32(data, base + 0x8AC)
    return {
        "all_commits": u32(data, base + 0x8A0),
        "all_slot_mask": packed & 0xFFFF,
        "idx_slot_mask": (packed >> 16) & 0xFFFF,
        "last_all_wh": wh,
        "last_slot_type": st,
    }


def parse_r3(data: bytes) -> dict:
    base = REID_OFF
    reid_bytes = len(data) - REID_OFF - 4
    checks = {
        "magic": data[base:base + 8] == R4_MAGIC,
        "version": u32(data, base + R3["version"]) == VERSION,
        "bytes": u32(data, base + R3["bytes"]) == reid_bytes,
        "r5_theme_magic": data[base + R5["magic"]:base + R5["magic"] + 8] ==
                          R5_THEME_MAGIC,
        "r8_magic": u32(data, base + R9["magic"]) == R9_MAGIC,
    }
    hist_count = u32(data, base + R3["hist_count"])
    hist_valid = u32(data, base + R3["hist_valid"])
    hist_rows = []
    if hist_valid and hist_count <= 4:
        for i in range(hist_count):
            bins = [u16(data, base + R3["hists"] + (i * 24 + j) * 2)
                    for j in range(24)]
            hist_rows.append({
                "index": i,
                "box": [u16(data, base + R3["hist_boxes"] +
                            (i * 4 + j) * 2) for j in range(4)],
                "bins": bins,
                "luma_bins": bins[0:8],
                "chroma_bins": bins[8:24],
                "sum": sum(bins),
            })
    land5_count = u32(data, base + R3["land5_count"])
    if land5_count > LAND5_MAX:
        raise SystemExit(f"land5 record count {land5_count} > {LAND5_MAX}")
    land5 = []
    for i in range(land5_count):
        r = base + R3["land5_rec"] + i * LAND5_REC
        land5.append({
            "index": i,
            "seq": u32(data, r + L5["seq"]),
            "mode": u32(data, r + L5["mode"]),
            "cls": u32(data, r + L5["cls"]),
            "ok": u32(data, r + L5["ok"]),
            "runs": u32(data, r + L5["runs"]),
            "infer_us": u32(data, r + L5["infer_us"]),
            "face": {
                "cx": u16(data, r + L5["face"] + 0),
                "cy": u16(data, r + L5["face"] + 2),
                "w": u16(data, r + L5["face"] + 4),
                "h": u16(data, r + L5["face"] + 6),
            },
            "expanded": {
                "x": u32(data, r + L5["expanded"] + 0),
                "y": u32(data, r + L5["expanded"] + 4),
                "w": u32(data, r + L5["expanded"] + 8),
                "h": u32(data, r + L5["expanded"] + 12),
            },
            "pts_q12": [s32(data, r + L5["pts"] + 4 * j) for j in range(10)],
        })
    return {
        "magic": data[base:base + 8].decode("ascii", "replace"),
        "version": u32(data, base + R3["version"]),
        "bytes": u32(data, base + R3["bytes"]),
        "checks": checks,
        "locks": u64(data, base + R3["locks"]),
        "swaps": u64(data, base + R3["swaps"]),
        "eye_promotes": u64(data, base + R3["eye_promotes"]),
        "coast_recoveries": u64(data, base + R3["coast_recoveries"]),
        "rejects": u64(data, base + R3["rejects"]),
        "releases": u64(data, base + R3["releases"]),
        "lock_ms": u32(data, base + R3["lock_ms"]),
        "last_k": u32(data, base + R3["last_k"]),
        "body_w": u32(data, base + R3["body_w"]),
        "body_h": u32(data, base + R3["body_h"]),
        "cx": s32(data, base + R3["cx"]),
        "cy": s32(data, base + R3["cy"]),
        "vx": s32(data, base + R3["vx"]),
        "vy": s32(data, base + R3["vy"]),
        "hist_valid": hist_valid,
        "hist_ms": u32(data, base + R3["hist_ms"]),
        "hist_count": hist_count,
        "hists": hist_rows,
        "cost": {
            "dsp_q8": u16(data, base + R3["cost"] + 0),
            "scale_q8": u16(data, base + R3["cost"] + 2),
            "app_q8": u16(data, base + R3["cost"] + 4),
            "eye": u16(data, base + R3["cost"] + 6),
        },
        "last_score": u32(data, base + R3["last_score"]),
        "p3_ptr_before": u64(data, base + R3["p3_ptr_before"]),
        "p3_ptr_after": u64(data, base + R3["p3_ptr_after"]),
        "p3_box_before": [u16(data, base + R3["p3_box_before"] + 2 * j)
                          for j in range(6)],
        "p3_box_after": [u16(data, base + R3["p3_box_after"] + 2 * j)
                         for j in range(6)],
        "land5_runs": u64(data, base + R3["land5_runs"]),
        "land5_ok": u64(data, base + R3["land5_ok"]),
        "land5_mode0": u32(data, base + R3["land5_mode0"]),
        "land5_mode1": u32(data, base + R3["land5_mode1"]),
        "land5_count": land5_count,
        "land5_last_seq": u32(data, base + R3["land5_last_seq"]),
        "land5": land5,
        # ---- R4 appended telemetry ------------------------------------
        "coast_holds": u64(data, base + R3["coast_holds"]),
        "af_drop_limit_ms": u32(data, base + R3["af_drop_limit_ms"]),
        "af_drop_age_ms": u32(data, base + R3["af_drop_age_ms"]),
        "saved_valid": u32(data, base + R3["saved_valid"]),
        "saved_cx": s32(data, base + R3["saved_cx"]),
        "saved_cy": s32(data, base + R3["saved_cy"]),
        "proto_valid": u32(data, base + R3["proto_valid"]),
        "proto_hist": [u16(data, base + R3["proto_hist"] + 2 * j)
                       for j in range(24)],
        "proto_sum": sum(u16(data, base + R3["proto_hist"] + 2 * j)
                         for j in range(24)),
        "hist_runs": u64(data, base + R3["hist_runs"]),
        "hist_ok": u64(data, base + R3["hist_ok"]),
        "hist_chain_fail": u64(data, base + R3["hist_chain_fail"]),
        "cand26": parse_cand26(data, base),
        "theme": parse_r5_theme(data, base),
        "r8": parse_r9_block(data, base),
        "r10": (parse_r10_block(data, base)
                if len(data) == 27_684 else None),
        "r11": None,
        "l1": (parse_l1_block(data, base)
               if len(data) == 27_700 else None),
        "r19t": (parse_r19t_block(data, base)
                 if len(data) >= 28_420 else None),
    }


def build_doc(data: bytes) -> dict:
    header = {
        "magic": data[0:8].decode("ascii"),
        "version": u32(data, 0x008),
        "header_bytes": u32(data, 0x00C),
        "file_bytes": u32(data, 0x010),
        "people_rec_bytes": u32(data, 0x014),
        "cand_rec_bytes": u32(data, 0x018),
        "people_max": u32(data, 0x01C),
        "cand_max": u32(data, 0x020),
        "people_snaps_count": u32(data, 0x024),
        "cand_snaps_count": u32(data, 0x028),
        "people_nonzero_hits": u32(data, 0x02C),
        "people_calls": u64(data, 0x030),
        "cand_calls": u64(data, 0x038),
        "mode_counts": [u32(data, 0x040 + 4 * i) for i in range(8)],
        "class_table_valid": u32(data, 0x060),
        "class_table": [u32(data, 0x064 + 4 * i) for i in range(15)],
        "people_seq": u32(data, 0x0A0),
        "cand_seq": u32(data, 0x0A4),
        "idle_bg_skipped": u64(data, 0x0A8),
        "cand_hook_va": u64(data, 0x0B0),
        "cand_active_last": u32(data, 0x0B8),
        "cand_distinct_last": u32(data, 0x0BC),
        "cand_records_last": u32(data, 0x0C0),
        "people_multi": u32(data, 0x0C4),
        "people_valid": u32(data, 0x0C8),
        "class_table_reads": u32(data, 0x0CC),
        "people_used": u32(data, 0x0D0),
        "reid_locks": u64(data, 0x0D8),
        "reid_swaps": u64(data, 0x0E0),
        "reid_eye_promotes": u64(data, 0x0E8),
        "reid_coast": u64(data, 0x0F0),
        "reid_rejects": u64(data, 0x0F8),
        "crc32": u32(data, len(data) - 4),
        "crc32_ok": True,
    }
    people = [parse_people(data, i)
              for i in range(header["people_snaps_count"])]
    cand = [parse_cand(data, i) for i in range(header["cand_snaps_count"])]
    return {"header": header, "people": people, "cand": cand,
            "r3": parse_r3(data)}


def print_doc(doc: dict) -> None:
    h = doc["header"]
    r3 = doc["r3"]
    print("== Z8BR_B2P.BIN (R9 v6) ==")
    print(f"magic={h['magic']} version={h['version']} bytes={h['file_bytes']} "
          f"crc32=0x{h['crc32']:08X} OK")
    print(f"people_calls={h['people_calls']} cand_calls={h['cand_calls']} "
          f"people_snaps={h['people_snaps_count']} "
          f"cand_snaps={h['cand_snaps_count']} "
          f"nonzero_hits={h['people_nonzero_hits']} "
          f"idle_bg_skipped={h['idle_bg_skipped']}")
    print(f"cand_hook_va=0x{h['cand_hook_va']:X} "
          f"people_used=0x{h['people_used']:04X} "
          f"people_multi={h['people_multi']} people_valid={h['people_valid']}")
    print("mode_counts=" +
          " ".join(f"{i}:{h['mode_counts'][i]}" for i in range(8)))
    print(f"class_table_valid={h['class_table_valid']} "
          f"class_table_reads={h['class_table_reads']}")
    print("== 0xA029D7230 runtime class table ==")
    for i, v in enumerate(h["class_table"]):
        print(f"  idx {i:2d}: {v:10d}  0x{v:08X}")
    print(f"== People/Animal snapshots ({len(doc['people'])}) ==")
    for p in doc["people"]:
        r = p["rec"]
        print(f"  [{p['index']:2d}] tick={p['tick_ms']}ms mode={p['mode']} "
              f"seq={p['seq']} mask=0x{p['part_mask']:02X} "
              f"active_parts={p['active_parts']} idle_bg={int(p['idle_bg'])} "
              f"af_status=0x{p['af_state_status']:08X} "
              f"class={r['class']} type={r['type']} valid={r['valid']} "
              f"score={r['score']} count={r['count']} "
              f"result_va=0x{p['result_va']:X}")
        for part in p["parts"]:
            print(f"      {part['name']} box=({part['cx']},{part['cy']},"
                  f"{part['w']}x{part['h']}) score={part['score']} "
                  f"flag={part['flag']} aux={part['aux']} "
                  f"id={part['desc_id']} active={int(part['active'])}")
    print(f"== live Bird multi-record snapshots ({len(doc['cand'])}) ==")
    for c in doc["cand"]:
        print(f"  [{c['index']}] tick={c['tick_ms']}ms mode={c['mode']} "
              f"aliases={c['alias_count']} records={c['record_count']} "
              f"ctx=0x{c['ctx_va']:X} container=0x{c['container_va']:X} "
              f"active={c['active_count']} distinct={c['distinct_count']} "
              f"parsed_distinct={c['parsed_distinct']} "
              f"primary={c['primary_idx']} hook=0x{c['hook_va']:X}")
        for ri, r in enumerate(c["records"]):
            print(f"      rec{ri} class={r['class']} "
                  f"type={r['type']} valid={r['valid']} score={r['score']} "
                  f"active_parts={r['active_parts']} "
                  f"bird={int(r['bird_candidate'])} box={r['box']}")
            for part in r["parts"]:
                if not part["active"]:
                    continue
                print(f"          {part['name']} box=({part['cx']},"
                      f"{part['cy']},{part['w']}x{part['h']}) "
                      f"score={part['score']} flag={part['flag']}")
    print("== R4 Sticky Multi-Bird ReID ==")
    print(f"magic={r3['magic']} version={r3['version']} bytes={r3['bytes']} "
          f"checks={r3['checks']}")
    print(f"locks={r3['locks']} swaps={r3['swaps']} "
          f"eye_promotes={r3['eye_promotes']} "
          f"coast_recoveries={r3['coast_recoveries']} "
          f"rejects={r3['rejects']} releases={r3['releases']}")
    print(f"lock_ms={r3['lock_ms']} last_k={r3['last_k']} "
          f"body={r3['body_w']}x{r3['body_h']} "
          f"centre=({r3['cx']},{r3['cy']}) "
          f"velocity=({r3['vx']},{r3['vy']}) px/s")
    print(f"hist_valid={r3['hist_valid']} hist_ms={r3['hist_ms']} "
          f"hist_count={r3['hist_count']} "
          f"cost(dsp,scale,app,eye)={r3['cost']} "
          f"last_score={r3['last_score']}")
    print(f"coast_holds={r3['coast_holds']} "
          f"af_drop_limit_ms={r3['af_drop_limit_ms']} "
          f"af_drop_age_ms={r3['af_drop_age_ms']}")
    print(f"saved_valid={r3['saved_valid']} "
          f"saved_centre=({r3['saved_cx']},{r3['saved_cy']}) "
          f"proto_valid={r3['proto_valid']} proto_sum={r3['proto_sum']}")
    if r3["proto_valid"]:
        print(f"  proto_hist={r3['proto_hist']}")
    print(f"hist_runs={r3['hist_runs']} hist_ok={r3['hist_ok']} "
          f"hist_chain_fail={r3['hist_chain_fail']}")
    for row in r3["hists"]:
        print(f"  hist[{row['index']}] box={row['box']} sum={row['sum']} "
              f"luma={row['luma_bins']} chroma={row['chroma_bins']}")
    print(f"consumer_p3_before=0x{r3['p3_ptr_before']:X} "
          f"{r3['p3_box_before']} -> after=0x{r3['p3_ptr_after']:X} "
          f"{r3['p3_box_after']}")
    c26 = r3["cand26"]
    print(f"== R5/R6 read-only 26-slot cand26 (va=0x{c26['va']:X} "
          f"raw_va=0x{c26['raw_va']:X} seen={c26['seen']} "
          f"copies={c26['calls']} active={c26['active']} "
          f"slots={c26['slots']}) ==")
    print(f"  va_delta_from_raw={c26['raw_va'] - c26['va']} "
          f"raw_aperture=0x{c26['raw_va'] >> 36:X} "
          f"(0xA low window, 0xE Run #17 high window)")
    print(f"  skip counters: null={c26['null']} bad_ptr={c26['bad_ptr']} "
          f"lock_busy={c26['lock_busy']} no_cap={c26['no_cap']}")
    for snap in c26["snapshots"]:
        print(f"  slot[{snap['index']:2d}] status={snap['status']} "
              f"state={snap['state']} "
              f"p0/p1/p3/p4={snap['p0_idx']}/{snap['p1_idx']}/"
              f"{snap['p3_idx']}/{snap['p4_idx']} "
              f"raw={snap['raw_hex']}")
    r8 = r3["r8"]
    print(f"== R8 Grade-A cand26/pool rescue "
          f"(rescues={r8['cand26_rescues']} "
          f"obj_ok={r8['cand26_obj_ok']} multi={r8['cand26_obj_multi']} "
          f"bad={r8['cand26_obj_bad']} cal_ok={r8['pool_cal_ok']}) ==")
    print(f"  pool=0x{r8['pool_va']:X} denom={r8['pool_denom_w']}x"
          f"{r8['pool_denom_h']} p3={r8['cand26_p3']} "
          f"p0={r8['cand26_p0']} mode_overrides={r8['mode_overrides']}")
    print(f"== R9 cand26 decode-reject tail (0x880..0x890) ==")
    print(f"  bad_cls={r8['cand26_bad_cls']} bad_pos={r8['cand26_bad_pos']} "
          f"bad_sz={r8['cand26_bad_sz']} "
          f"last_bad_raw=0x{r8['cand26_last_bad_raw']:08X} "
          f"(cls={r8['cand26_last_bad_raw'] & 0xFFFF} "
          f"pos={(r8['cand26_last_bad_raw'] >> 16) & 0xFF} "
          f"sz={(r8['cand26_last_bad_raw'] >> 24) & 0xFF})")
    if r3.get("r19t") is not None:
        r19 = r3["r19t"]
        print("== R19 depth vote + error coast + Animal Slim "
              "telemetry (0x890..0x990) ==")
        print(f"  magic={r19['magic_hex']} ok={int(r19['magic_ok'])} "
              f"version={r19['version']} size={r19['size']}")
        print(f"  vote  calls={r19['vote_calls']} N>=2={r19['vote_n2_calls']} "
              f"splits={r19['vote_splits']} overrides={r19['vote_overrides']} "
              f"max_n={r19['vote_max_n']} last_n={r19['vote_last_n']} "
              f"T={r19['vote_last_t']} T_max={r19['vote_t_max']} "
              f"prev_pos={r19['vote_prev_pos']} "
              f"prev_valid={r19['vote_prev_valid']} "
              f"out={r19['vote_last_out']}")
        print(f"  spread max={r19['vote_max_spread']} "
              f"last={r19['vote_last_spread']} sum={r19['vote_n2_sum']} "
              f"shadow_splits={r19['vote_shadow_splits']} "
              f"shadow_overrides={r19['vote_shadow_overrides']} "
              f"shadow_out={r19['vote_shadow_last_out']} "
              f"hist={r19['vote_spread_hist']}")
        print(f"  grid  ok={r19['vote_grid_ok']} "
              f"count={r19['vote_grid_count']} row0={r19['vote_grid_row0']} "
              f"col0={r19['vote_grid_col0']} "
              f"packed=0x{r19['vote_grid_cells_last']:08X}")
        print(f"  l2_gear cur={r19['l2_cur_gear']} max={r19['l2_max_gear']} "
              f"tightens={r19['l2_tightens']} "
              f"ff_widens={r19['l2_ff_widens']} writes={r19['l2_writes']} "
              f"mean_y={r19['l2_pub_mean_y']} "
              f"grad_x={r19['l2_pub_grad_x']}")
        print(f"  coast calls={r19['coast_calls']} holds={r19['coast_holds']} "
              f"releases={r19['coast_releases']} run={r19['coast_run']} "
              f"min={r19['coast_min_err']} max={r19['coast_max_err']} "
              f"raw={r19['coast_last_raw']} out={r19['coast_last_out']} "
              f"T={r19['coast_last_t']}")
        print(f"  vis   gear={r19['vis_gear']} db={r19['vis_db']} "
              f"cx={r19['vis_cx']} cy={r19['vis_cy']}")
        print(f"  bird  reject_mask=0x{r19['bird_reject_mask']:08X}")
        print(f"  animal mode={r19['animal_mode_calls']} "
              f"class2={r19['animal_class2_calls']} "
              f"gate={r19['animal_gate_pass']} "
              f"worker={r19['animal_worker_runs']} "
              f"p4={r19['animal_write_p4']} p0={r19['animal_write_p0']} "
              f"p1_runs={r19['animal_p1_runs']} "
              f"p1_write={r19['animal_write_p1']}")
        print(f"  neon  runs={r19['neon_runs']} "
              f"last_us={r19['neon_last_us']} "
              f"crc_skips={r19['crc_skips']} "
              f"reserved={r19['reserved']}")
    elif r3.get("l1") is not None:
        l1 = r3["l1"]
        print("== R12 pure Layer-1 AF-overlay telemetry (0x890..0x8B0) ==")
        print(f"  layer=1 ({l1['layer_bank']}) layer0_commits="
              f"{l1['layer0_commits']}")
        print(f"  l1_commits={l1['l1_commits']} "
              f"l1_recolors={l1['l1_recolors']} "
              f"last_wh={l1['l1_last_w']}x{l1['l1_last_h']} "
              f"last_xy=({l1['l1_last_x']},{l1['l1_last_y']})")
        print(f"  slot_mask={l1['l1_slot_mask_hex']} "
              f"slots={l1['l1_slots']} "
              f"dirty={l1['l1_dirty_slot_mask_hex']} "
              f"buf_ok={l1['l1_buf_ok']} buf_fail={l1['l1_buf_fail']} "
              f"idx_mask={l1['l1_idx_mask_hex']} "
              f"seen={l1['l1_indices_seen']} "
              f"target=idx {l1['palette_target']} (stock Pure Blue)")
        print(f"  last_slot={l1['l1_last_slot']} en={l1['l1_last_en']} "
              f"stride={l1['l1_last_stride']}")
    elif r3.get("r10") is not None:
        r10 = r3["r10"]
        print("== R10 AF-box Region-6 recolor (0x890..0x8A0, legacy) ==")
        print(f"  commits={r10['commits']} recolors={r10['recolors']} "
              f"last_wh={r10['last_w']}x{r10['last_h']} "
              f"idx_mask={r10['idx_mask_hex']} seen={r10['indices_seen']} "
              f"target=idx {r10['palette_target']} "
              f"({r10['palette_target_name']})")
    th = r3["theme"]
    print(f"== R6 GUI theme hook telemetry (magic={th['magic']} "
          f"ok={int(th['magic_ok'])}) ==")
    print(f"  af_color={th['af_color_hex']} ({th['af_color_name']}) "
          f"theme_total_calls={th['theme_total_calls']} "
          f"theme_calls_active={th['theme_calls_active']}")
    print(f"  idx_hits 50/54/60={th['theme_idx_hits']}")
    print(f"  theme_lr raw={[hex(v) for v in th['theme_lr']]}")
    if th["theme_lr_entries"]:
        for e in th["theme_lr_entries"]:
            print(f"    lr[{e['slot']}] idx={e['idx']} "
                  f"caller=0x{e['lr']:X} packed=0x{e['packed']:016X}")
    else:
        print("    lr[] = none (no remapped index seen, or af_color == 0)")
    print(f"== R3 CPU1 land5 shadow (runs={r3['land5_runs']} "
          f"ok={r3['land5_ok']} mode0={r3['land5_mode0']} "
          f"mode1={r3['land5_mode1']}) ==")
    for rec in r3["land5"]:
        print(f"  [{rec['index']}] seq={rec['seq']} mode={rec['mode']} "
              f"cls={rec['cls']} ok={rec['ok']} runs={rec['runs']} "
              f"infer_us={rec['infer_us']} face={rec['face']} "
              f"expanded={rec['expanded']} pts_q12={rec['pts_q12']}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("path", type=pathlib.Path)
    ap.add_argument("--json", type=pathlib.Path, default=None)
    args = ap.parse_args()
    data = load(args.path)
    doc = build_doc(data)
    if not all(doc["r3"]["checks"].values()):
        raise SystemExit(f"bad R3 section: {doc['r3']['checks']}")
    print_doc(doc)
    if args.json is not None:
        args.json.write_text(json.dumps(doc, indent=2) + "\n",
                             encoding="utf-8")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, struct.error) as exc:
        print(f"parse_b2p: {exc}", file=sys.stderr)
        raise SystemExit(1)
