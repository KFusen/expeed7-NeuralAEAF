#!/usr/bin/env python3
"""Decode `Z8BRNP2K.BIN` v2 -- the 04.68.00 calibrated dual-skeleton dump.

The file is exactly 2,048 bytes and is emitted from CPU1 by the 04.68.00
firmware after H1/H2/H3 have observed live skeleton data.  It carries:

  * H1 telemetry and the 0x1D single-shot / concurrent-launch counters,
  * the live calibrated RAM threshold tables (NP2K +0x598[10], +0x760[8]),
  * the full 16 x 16 B `0x1F` People skeleton boxes,
  * the full 16 x 16 B `0x20` Bird skeleton boxes,
  * the 04.68 `DIG1` calibration block at 0x300 (H1 pointer chain + guard
    bitmap, true all-frame cadence, peak scores and per-class histograms),
  * IEEE CRC32 over 0x000..0x7FB at 0x7FC.

A 04.66 file has zeros at 0x300 and is still accepted (DIG1 absent).
Pointers may live in any of the three real-Z8 RAM apertures:
0x40000000..0x80000000, 0x840000000..0xB00000000 and
0xC40000000..0xF00000000.

Usage:
    python parse_z8brnp2k_v2.py Z8BRNP2K.BIN
    python parse_z8brnp2k_v2.py Z8BRNP2K.BIN --views --json out.json
    python parse_z8brnp2k_v2.py --selftest
"""
from __future__ import annotations

import argparse
import json
import pathlib
import struct
import sys
import tempfile
import zlib

FILE_BYTES = 2048
CRC_OFF = 0x7FC
MAGIC = b"NP2K"
VERSION = 2
HDR_BYTES = 0x40
DDR_LOW_LO = 0x40000000
DDR_LOW_HI = 0x80000000
DDR_LO = 0x840000000
DDR_HI = 0xB00000000
DDR_CACHED_LO = 0xC40000000
DDR_CACHED_HI = 0xF00000000
DIAG_OFF = 0x300
DIAG_MAGIC = 0x31474944  # "DIG1"
FUSE_OFF = 0x340
FUSE_MAGIC = 0x31535546  # "FUS1"
SKM_OFF = 0x3A0
SKM_MAGIC = 0x314D4B53   # "SKM1"
HZ60_OFF = 0x400
HZ60_MAGIC = 0x30365A48  # "HZ60"
UPIN_OFF = 0x420
UPIN_MAGIC = 0x4E495055  # "UPIN"
UP73_OFF = 0x440
UP73_MAGIC = 0x33375055  # "UP73"
SP74_OFF = 0x460
SP74_MAGIC = 0x34375053  # "SP74"
SP74_BYTES = 0x100
PD74_OFF = 0x560
PD74_MAGIC = 0x34374450  # "PD74"
PD74_BYTES = 0x280

FLAGS = {
    0x0001: "LIVE",
    0x0002: "INIT",
    0x0004: "H1",
    0x0008: "H2",
    0x0010: "H3",
    0x0020: "CAP1F",
    0x0040: "CAP20",
    0x0080: "THR1F",
    0x0100: "THR20",
    0x0200: "STREAM",
}

DIAG_FAIL_BITS = {
    0x0001: "ctx",
    0x0002: "x21",
    0x0004: "frame",
    0x0008: "cfg",
    0x0010: "mode/mask",
    0x0020: "lv_off",
    0x0040: "ptr0_bad",
}

# 04.68 `FUS1` block: magic at 0x340, then 18 u32 live fusion counters.
FUSE_FIELDS = (
    "ppl_calls", "ppl_fresh_1f", "ppl_synth_p4", "ppl_head_promote",
    "ppl_bridge_drop", "ppl_yield_native", "ppl_reject_gate",
    "ppl_last_eye_xy", "ppl_last_eye_score",
    "bird_calls", "bird_fresh_20", "bird_refine_p3", "bird_promote_p3",
    "bird_fullarea_apply", "bird_yield_slim", "bird_reject_gate",
    "bird_last_eye_xy", "bird_last_eye_score",
)

# 04.71 `SKM1` block: magic at 0x3A0, then 23 u32/i32 Skeleton-Master fields.
SKM_FIELDS = (
    "ppl_master_takeover", "ppl_tier2_head", "ppl_tier3_shldr",
    "ppl_bridge_m1", "ppl_cold_peek", "ppl_vel_lead",
    "bird_p4_synth", "bird_tier2_geom", "bird_tier3_hold",
    "bird_bridge_drop", "bird_wide_roi", "bird_vel_lead",
    "h7_depth_hold", "h7_depth_rack", "h7_depth_pos", "h7_depth_conf",
    "ppl_rej_mode", "ppl_rej_anchor", "ppl_rej_stale",
    "ppl_rej_roi", "ppl_rej_bridge", "last_ppl_vxy", "last_bird_vxy",
)

# 04.71 `HZ60` block: magic at 0x400, then 7 u32 60 Hz & H20 cadence fields.
HZ60_FIELDS = (
    "h1_ppl_60hz_skips", "shoot_mode_last", "shoot_mode_mask",
    "sched_cfg_last", "sched_cfg_alt", "h1_ppl_60hz_elig", "h1_ppl_60hz_bail",
)

# 04.72 `UPIN` block: magic at 0x420, then 7 u32 upstream IPU-700 injection fields.
UPIN_FIELDS = (
    "up_calls", "up_inject_total", "up_inject_odd60", "up_inject_miss",
    "up_inject_promote", "up_tier_pack", "up_skip_pack",
)

# 04.73 `UP73` block: magic at 0x440, then 5 u32 switching/motion/ID-weld fields.
UP73_FIELDS = (
    "up_odd60_yield", "up_vel_leads", "up_tree_ext_hits",
    "up_id_welds", "up_diag_pack",
)


PEOPLE_KP = {
    0: "left_eye", 1: "right_eye", 2: "nose", 3: "left_ear", 4: "right_ear",
    5: "left_shoulder", 6: "right_shoulder", 7: "left_elbow",
    8: "right_elbow", 9: "head_box",
}
BIRD_KP = {
    0: "left_eye", 1: "right_eye", 2: "beak", 3: "crown",
    4: "left_wing", 5: "right_wing", 6: "tail", 7: "bird_body",
}

THR1F_OFF = 0x0C8
THR20_OFF = 0x0DC
ANI_BOX_OFF = 0x100
VEH_BOX_OFF = 0x200


class Np2kError(ValueError):
    pass


def u16(b: bytes, off: int) -> int:
    return struct.unpack_from("<H", b, off)[0]


def u32(b: bytes, off: int) -> int:
    return struct.unpack_from("<I", b, off)[0]


def u64(b: bytes, off: int) -> int:
    return struct.unpack_from("<Q", b, off)[0]


def ddr_ok(p: int, n: int = 1, allow_cached: bool = False) -> bool:
    """Accept all three real-Z8 RAM apertures; reject MMIO and wrapping.

    `allow_cached` is retained for callers that want to document the high
    cached alias explicitly; all three apertures are now always valid because
    the 04.68 firmware validates pointers with np2k_ram_ok().
    """
    if (p & 3) != 0:
        return False
    if DDR_LOW_LO <= p < DDR_LOW_HI and n <= DDR_LOW_HI - p:
        return True
    if DDR_LO <= p < DDR_HI and n <= DDR_HI - p:
        return True
    if DDR_CACHED_LO <= p < DDR_CACHED_HI and n <= DDR_CACHED_HI - p:
        return True
    return False


def decode_box(raw: bytes, idx: int, names: dict[int, str],
               model: str) -> dict:
    x, y, w, h = struct.unpack_from("<HHHH", raw, 0)
    cls = struct.unpack_from("<I", raw, 8)[0]
    score = struct.unpack_from("<I", raw, 12)[0]
    return {
        "index": idx,
        "class": cls,
        "name": names.get(cls, f"{model}_class_{cls}"),
        "x": x, "y": y, "w": w, "h": h,
        "score": score,
        "nonzero": any(raw),
    }


def parse(data: bytes) -> dict:
    if len(data) != FILE_BYTES:
        raise Np2kError(f"file is {len(data)} B, expected {FILE_BYTES}")
    if data[0:4] != MAGIC:
        raise Np2kError(f"magic {data[0:4]!r} != {MAGIC!r}")
    version = u16(data, 4)
    if version != VERSION:
        raise Np2kError(f"version {version} != {VERSION}")
    hdr = u16(data, 6)
    if hdr != HDR_BYTES:
        raise Np2kError(f"hdr_bytes {hdr:#x} != {HDR_BYTES:#x}")
    total = u32(data, 8)
    if total != FILE_BYTES:
        raise Np2kError(f"total_bytes {total} != {FILE_BYTES}")
    crc_stored = u32(data, CRC_OFF)
    crc_calc = zlib.crc32(data[:CRC_OFF]) & 0xFFFFFFFF
    if crc_stored != crc_calc:
        raise Np2kError(f"CRC32 {crc_stored:#010x} != {crc_calc:#010x}")

    flags = u32(data, 0x0C)
    np2k_ptr0 = u64(data, 0x020)
    desc_1f = u64(data, 0x0B8)
    desc_20 = u64(data, 0x0C0)
    for name, p, cached in (("np2k_ptr0", np2k_ptr0, True),
                          ("desc_1f", desc_1f, True),
                          ("desc_20", desc_20, True)):
        if p != 0 and not ddr_ok(p, 0x10, allow_cached=cached):
            raise Np2kError(f"{name} {p:#x} is not a valid DDR pointer")

    cntfrq = u32(data, 0x010) or 1
    min1f = u64(data, 0x080)
    min20 = u64(data, 0x088)
    ani_count = u32(data, 0x0F0)
    veh_count = u32(data, 0x0F4)
    if ani_count > 16 or veh_count > 16:
        raise Np2kError(f"box count {ani_count}/{veh_count} > 16")
    if u32(data, 0x090) > 16 or u32(data, 0x094) > 16:
        raise Np2kError("last box count > 16")

    # ---- 04.68 DIG1 calibration block (0x300) ------------------------
    diag_magic = u32(data, DIAG_OFF)

    def cadence(ticks: int) -> dict:
        if not ticks:
            return {"ticks": 0, "ms": 0.0, "fps": 0.0}
        return {"ticks": int(ticks),
                "ms": round(ticks * 1000.0 / cntfrq, 6),
                "fps": round(cntfrq / ticks, 6)}

    if diag_magic == DIAG_MAGIC:
        fail = u32(data, 0x304)
        ctx = u64(data, 0x308)
        frame = u64(data, 0x310)
        cfg = u64(data, 0x318)
        diag = {
            "present": True,
            "magic": diag_magic,
            "h1_fail_mask": fail,
            "h1_fail_names": [n for bit, n in DIAG_FAIL_BITS.items()
                              if fail & bit],
            "h1_last_ctx": ctx,
            "h1_last_ctx_valid": ctx != 0 and ddr_ok(ctx, 0x60),
            "h1_last_frame": frame,
            "h1_last_frame_valid": frame != 0 and ddr_ok(frame, 0x9E8),
            "h1_last_cfg": cfg,
            "h1_last_cfg_valid": cfg != 0 and ddr_ok(cfg, 0x2C98),
            "min_dt_1f_all": cadence(u32(data, 0x320)),
            "min_dt_20_all": cadence(u32(data, 0x324)),
            "peak_score_1f": u16(data, 0x328),
            "peak_score_20": u16(data, 0x32A),
            "cls_hits_1f": list(data[0x32C:0x336]),
            "cls_hits_20": list(data[0x336:0x33E]),
            "pad": data[0x33E:0x340].hex(),
        }
    else:
        # 100% backward compatibility: a 04.66 writer left 0x300.. zero.
        if any(data[DIAG_OFF:0x340]):
            raise Np2kError(f"bad DIG1 magic 0x{diag_magic:08x}")
        diag = {
            "present": False,
            "magic": 0,
            "h1_fail_mask": 0,
            "h1_fail_names": [],
            "h1_last_ctx": 0,
            "h1_last_ctx_valid": False,
            "h1_last_frame": 0,
            "h1_last_frame_valid": False,
            "h1_last_cfg": 0,
            "h1_last_cfg_valid": False,
            "min_dt_1f_all": cadence(0),
            "min_dt_20_all": cadence(0),
            "peak_score_1f": 0,
            "peak_score_20": 0,
            "cls_hits_1f": [0] * 10,
            "cls_hits_20": [0] * 8,
            "pad": "0000",
        }

    # ---- 04.68 FUS1 direct-AF fusion block (0x340..0x39F) ------------
    fuse_magic = u32(data, FUSE_OFF)
    if fuse_magic == FUSE_MAGIC:
        fuse = {"present": True, "magic": fuse_magic,
                "pad": data[0x38C:0x3A0].hex()}
        for i, name in enumerate(FUSE_FIELDS):
            fuse[name] = u32(data, FUSE_OFF + 4 + 4 * i)
    elif any(data[FUSE_OFF:0x3A0]):
        raise Np2kError(f"bad FUS1 magic 0x{fuse_magic:08x}")
    else:
        # 04.66/04.67 writers left 0x340..0x39F zero.
        fuse = {"present": False, "magic": 0,
                "pad": "00" * 0x14}
        for name in FUSE_FIELDS:
            fuse[name] = 0

    # ---- 04.71 SKM1 Skeleton-Master block (0x3A0..0x3FF) --------------
    skm_magic = u32(data, SKM_OFF)
    if skm_magic == SKM_MAGIC:
        skm = {"present": True, "magic": skm_magic}
        for i, name in enumerate(SKM_FIELDS):
            if name == "h7_depth_pos":
                skm[name] = struct.unpack_from("<i", data, SKM_OFF + 4 + 4 * i)[0]
            else:
                skm[name] = u32(data, SKM_OFF + 4 + 4 * i)
    elif any(data[SKM_OFF:0x400]):
        raise Np2kError(f"bad SKM1 magic 0x{skm_magic:08x}")
    else:
        skm = {"present": False, "magic": 0}
        for name in SKM_FIELDS:
            skm[name] = 0

    # ---- 04.71 HZ60 60 Hz & H20 cadence block (0x400..0x41F) ----------
    hz60_magic = u32(data, HZ60_OFF)
    if hz60_magic == HZ60_MAGIC:
        hz60 = {"present": True, "magic": hz60_magic}
        for i, name in enumerate(HZ60_FIELDS):
            hz60[name] = u32(data, HZ60_OFF + 4 + 4 * i)
    elif any(data[HZ60_OFF:0x420]):
        raise Np2kError(f"bad HZ60 magic 0x{hz60_magic:08x}")
    else:
        hz60 = {"present": False, "magic": 0}
        for name in HZ60_FIELDS:
            hz60[name] = 0

    # ---- 04.72 UPIN upstream IPU-700 bucket injection (0x420..0x43F) --
    upin_magic = u32(data, UPIN_OFF)
    if upin_magic == UPIN_MAGIC:
        upin = {"present": True, "magic": upin_magic}
        for i, name in enumerate(UPIN_FIELDS):
            upin[name] = u32(data, UPIN_OFF + 4 + 4 * i)
    elif any(data[UPIN_OFF:0x440]):
        raise Np2kError(f"bad UPIN magic 0x{upin_magic:08x}")
    else:
        upin = {"present": False, "magic": 0}
        for name in UPIN_FIELDS:
            upin[name] = 0

    # ---- 04.73 UP73 switching/motion/ID-weld telemetry (0x440..0x457) -
    up73_magic = u32(data, UP73_OFF)
    if up73_magic == UP73_MAGIC:
        up73 = {"present": True, "magic": up73_magic}
        for i, name in enumerate(UP73_FIELDS):
            up73[name] = u32(data, UP73_OFF + 4 + 4 * i)
    elif any(data[UP73_OFF:0x458]):
        raise Np2kError(f"bad UP73 magic 0x{up73_magic:08x}")
    else:
        up73 = {"present": False, "magic": 0}
        for name in UP73_FIELDS:
            up73[name] = 0

    # ---- 04.77 SP74 one-shot Stage-2 input snapshot (0x460..0x55F) ----
    sp74_magic = u32(data, SP74_OFF)
    if sp74_magic == SP74_MAGIC:
        sp74 = {
            "present": True,
            "magic": sp74_magic,
            "flags": u32(data, SP74_OFF + 0x04),
            "buf2_va": u64(data, SP74_OFF + 0x08),
            "p_self_ptr": u64(data, SP74_OFF + 0x10),
            "box": [u16(data, SP74_OFF + 0x18 + 2 * i) for i in range(6)],
            "s2_skip_cnt": u32(data, SP74_OFF + 0x24),
            "bkt_mismatch": u32(data, SP74_OFF + 0x28),
            "h1_vsync_saves": u32(data, SP74_OFF + 0x2C),
            "buf2": data[SP74_OFF + 0x30:SP74_OFF + 0x100].hex(),
        }
    elif any(data[SP74_OFF:SP74_OFF + SP74_BYTES]):
        raise Np2kError(f"bad SP74 magic 0x{sp74_magic:08x}")
    else:
        sp74 = {
            "present": False, "magic": 0, "flags": 0, "buf2_va": 0,
            "p_self_ptr": 0, "box": [0] * 6, "s2_skip_cnt": 0,
            "bkt_mismatch": 0, "h1_vsync_saves": 0, "buf2": "00" * 208,
        }

    # ---- 04.77 PD74 read-only phase-detect profile snapshot (0x560..0x7DF) -
    pd74_magic = u32(data, PD74_OFF)
    if pd74_magic == PD74_MAGIC:
        centers = []
        for k in range(4):
            co = PD74_OFF + 0x228 + 20 * k
            centers.append({
                "index": k,
                "A": struct.unpack_from("<i", data, co + 0)[0],
                "B": struct.unpack_from("<i", data, co + 4)[0],
                "C": u16(data, co + 8),
                "D": u16(data, co + 10),
                "E": u16(data, co + 12),
                "pad": u16(data, co + 14),
                "F": struct.unpack_from("<i", data, co + 16)[0],
            })
        pd74 = {
            "present": True,
            "magic": pd74_magic,
            "flags": u32(data, PD74_OFF + 0x04),
            "flag_names": [n for bit, n in (
                (1, "lr_ok"), (2, "pool_ok"), (4, "nonzero_lr"),
                (8, "grid_ok")) if u32(data, PD74_OFF + 0x04) & bit],
            "pool_base": u64(data, PD74_OFF + 0x08),
            "l_meta0": u32(data, PD74_OFF + 0x10),
            "l_meta1": u32(data, PD74_OFF + 0x14),
            "r_meta0": u32(data, PD74_OFF + 0x18),
            "r_meta1": u32(data, PD74_OFF + 0x1C),
            "l_prof": list(struct.unpack_from("<65i", data, PD74_OFF + 0x20)),
            "r_prof": list(struct.unpack_from("<65i", data, PD74_OFF + 0x124)),
            "centers": centers,
        }
    elif any(data[PD74_OFF:PD74_OFF + PD74_BYTES]):
        raise Np2kError(f"bad PD74 magic 0x{pd74_magic:08x}")
    else:
        pd74 = {
            "present": False, "magic": 0, "flags": 0, "flag_names": [],
            "pool_base": 0, "l_meta0": 0, "l_meta1": 0, "r_meta0": 0,
            "r_meta1": 0, "l_prof": [0] * 65, "r_prof": [0] * 65,
            "centers": [],
        }

    people = [decode_box(data[ANI_BOX_OFF + 16 * i:
                               ANI_BOX_OFF + 16 * (i + 1)], i,
                         PEOPLE_KP, "people") for i in range(ani_count)]
    bird = [decode_box(data[VEH_BOX_OFF + 16 * i:
                            VEH_BOX_OFF + 16 * (i + 1)], i,
                       BIRD_KP, "bird") for i in range(veh_count)]

    return {
        "header": {
            "magic": data[0:4].decode("ascii"),
            "version": version,
            "hdr_bytes": hdr,
            "total_bytes": total,
            "flags": flags,
            "flag_names": [n for bit, n in FLAGS.items() if flags & bit],
            "cntfrq": cntfrq,
            "sample_ticks": u64(data, 0x028),
            "writes": u32(data, 0x03C),
        },
        "h1": {
            "hits": u64(data, 0x040),
            "cmd1d_calls": u64(data, 0x048),
            "launch_1f": u64(data, 0x050),
            "launch_20": u64(data, 0x058),
            "np2k_0x1d_loaded": u32(data, 0x0A8),
            "mode_2c94": u32(data, 0x014),
            "mode_seen_mask": u32(data, 0x018),
            "ctx_mask": u32(data, 0x01C),
            "np2k_ptr0": np2k_ptr0,
            "init_flag_1d50": u32(data, 0x030),
            "stream_w": u32(data, 0x034),
            "stream_h": u32(data, 0x038),
        },
        "h2": {
            "hits": u64(data, 0x060),
            "nonzero_hits": u64(data, 0x068),
            "min_dt_ticks": min1f,
            "min_dt_ms": round(min1f * 1000.0 / cntfrq, 6) if min1f else 0.0,
            "count": u32(data, 0x090),
            "last_cv": u64(data, 0x098),
            "max_seen": u32(data, 0x0AC),
            "desc": desc_1f,
            "boxes": people,
        },
        "h3": {
            "hits": u64(data, 0x070),
            "nonzero_hits": u64(data, 0x078),
            "min_dt_ticks": min20,
            "min_dt_ms": round(min20 * 1000.0 / cntfrq, 6) if min20 else 0.0,
            "count": u32(data, 0x094),
            "last_cv": u64(data, 0x0A0),
            "max_seen": u32(data, 0x0B0),
            "desc": desc_20,
            "boxes": bird,
        },
        "thresholds": {
            "people_0x1f": [u16(data, THR1F_OFF + 2 * i) for i in range(10)],
            "bird_0x20": [u16(data, THR20_OFF + 2 * i) for i in range(8)],
        },
        "diag": diag,
        "fuse": fuse,
        "skm": skm,
        "hz60": hz60,
        "upin": upin,
        "up73": up73,
        "sp74": sp74,
        "pd74": pd74,
        "crc32": {"stored": crc_stored, "calculated": crc_calc, "ok": True},
    }


def print_boxes(title: str, boxes: list[dict]) -> None:
    print(f"  {title} ({len(boxes)} boxes)")
    for b in boxes:
        print(f"    [{b['index']:2d}] {b['name']:<14s} "
              f"x={b['x']:<5d} y={b['y']:<5d} w={b['w']:<5d} h={b['h']:<5d} "
              f"score={b['score']:#010x}")
    if not boxes:
        print("    (none)")


def print_diag(d: dict) -> None:
    if not d.get("present"):
        print("DIG1 diagnostics: absent (04.66-era file, 0x300..0x33F all zero)")
        return
    fail = d["h1_fail_mask"]
    names = ",".join(d["h1_fail_names"]) or "none"
    print(f"DIG1 diagnostics @0x300: magic=0x{d['magic']:08x} "
          f"h1_fail_mask=0x{fail:04x} [{names}]")
    print(f"   H1 last ctx=0x{d['h1_last_ctx']:x} (valid={d['h1_last_ctx_valid']}) "
          f"frame=0x{d['h1_last_frame']:x} (valid={d['h1_last_frame_valid']}) "
          f"cfg=0x{d['h1_last_cfg']:x} (valid={d['h1_last_cfg_valid']})")
    c1 = d["min_dt_1f_all"]
    c2 = d["min_dt_20_all"]
    print(f"   true all-frame cadence 0x1F={c1['ticks']} ticks "
          f"({c1['ms']} ms, {c1['fps']} fps)")
    print(f"   true all-frame cadence 0x20={c2['ticks']} ticks "
          f"({c2['ms']} ms, {c2['fps']} fps)")
    print(f"   peak scores 0x1F={d['peak_score_1f']} 0x20={d['peak_score_20']}")
    print(f"   People class hits (0..9)={d['cls_hits_1f']}")
    print(f"   Bird   class hits (0..7)={d['cls_hits_20']}")


def print_fuse(f: dict) -> None:
    if not f.get("present"):
        print("FUS1 direct-AF fusion: absent (04.66/04.67-era file, "
              "0x340..0x39F all zero)")
        return
    print(f"FUS1 direct-AF fusion @0x340: magic=0x{f['magic']:08x}")
    print(f"   People calls={f['ppl_calls']} fresh_1f={f['ppl_fresh_1f']} "
          f"synth_p4={f['ppl_synth_p4']} head_promote={f['ppl_head_promote']} "
          f"bridge={f['ppl_bridge_drop']} yield={f['ppl_yield_native']} "
          f"reject={f['ppl_reject_gate']} eye=0x{f['ppl_last_eye_xy']:08x} "
          f"score={f['ppl_last_eye_score']}")
    print(f"   Bird   calls={f['bird_calls']} fresh_20={f['bird_fresh_20']} "
          f"refine_p3={f['bird_refine_p3']} promote_p3={f['bird_promote_p3']} "
          f"fullarea={f['bird_fullarea_apply']} yield_slim={f['bird_yield_slim']} "
          f"reject={f['bird_reject_gate']} eye=0x{f['bird_last_eye_xy']:08x} "
          f"score={f['bird_last_eye_score']}")


def print_report(r: dict, views: bool) -> None:
    h = r["header"]
    print(f"Z8BRNP2K.BIN v{h['version']}  {h['total_bytes']} B  "
          f"flags=0x{h['flags']:04x} [{','.join(h['flag_names'])}]")
    print(f"  cntfrq={h['cntfrq']}  sample_ticks={h['sample_ticks']}  "
          f"writes={h['writes']}")
    print(f"  CRC32=0x{r['crc32']['stored']:08x} OK")
    h1 = r["h1"]
    print(f"H1 hits={h1['hits']} cmd1d={h1['cmd1d_calls']} "
          f"launch1f={h1['launch_1f']} launch20={h1['launch_20']} "
          f"loaded={h1['np2k_0x1d_loaded']}")
    print(f"   mode={h1['mode_2c94']} seen_mask=0x{h1['mode_seen_mask']:04x} "
          f"ctx_mask=0x{h1['ctx_mask']:02x} np2k_ptr0=0x{h1['np2k_ptr0']:x} "
          f"init={h1['init_flag_1d50']} stream={h1['stream_w']}x"
          f"{h1['stream_h']}")
    for tag in ("h2", "h3"):
        x = r[tag]
        model = "0x1F People" if tag == "h2" else "0x20 Bird"
        print(f"{tag.upper()} {model} hits={x['hits']} "
              f"nonzero={x['nonzero_hits']} count={x['count']} "
              f"max={x['max_seen']} min_dt={x['min_dt_ticks']} ticks "
              f"({x['min_dt_ms']} ms) desc=0x{x['desc']:x}")
        print_boxes(model, x["boxes"])
    t = r["thresholds"]
    print(f"RAM thresholds 0x1F={t['people_0x1f']}")
    print(f"RAM thresholds 0x20={t['bird_0x20']}")
    print_diag(r["diag"])
    print_fuse(r["fuse"])
    sk = r["skm"]
    if sk.get("present"):
        pvx, pvy = struct.unpack("<hh", struct.pack("<I", sk["last_ppl_vxy"]))
        bvx, bvy = struct.unpack("<hh", struct.pack("<I", sk["last_bird_vxy"]))
        print(f"SKM1 skeleton-master @0x3A0: magic=0x{sk['magic']:08x}")
        print(f"   People takeover={sk['ppl_master_takeover']} tier2={sk['ppl_tier2_head']} "
              f"tier3_shldr={sk['ppl_tier3_shldr']} bridge_m1={sk['ppl_bridge_m1']} "
              f"cold_peek={sk['ppl_cold_peek']} vel_lead={sk['ppl_vel_lead']} v=({pvx},{pvy})")
        print(f"   People rej[mode={sk['ppl_rej_mode']} anchor={sk['ppl_rej_anchor']} "
              f"stale={sk['ppl_rej_stale']} roi={sk['ppl_rej_roi']} bridge={sk['ppl_rej_bridge']}]")
        print(f"   Bird   p4_synth={sk['bird_p4_synth']} tier2_geom={sk['bird_tier2_geom']} "
              f"tier3_hold={sk['bird_tier3_hold']} bridge={sk['bird_bridge_drop']} "
              f"wide_roi={sk['bird_wide_roi']} vel_lead={sk['bird_vel_lead']} v=({bvx},{bvy})")
        print(f"   Hook#7 depth_hold={sk['h7_depth_hold']} depth_rack={sk['h7_depth_rack']} "
              f"pos={sk['h7_depth_pos']} conf={sk['h7_depth_conf']}")
    hz = r["hz60"]
    if hz.get("present"):
        print(f"HZ60 60Hz/H20 cadence @0x400: magic=0x{hz['magic']:08x} "
              f"ppl_60hz_skips={hz['h1_ppl_60hz_skips']} elig={hz['h1_ppl_60hz_elig']} "
              f"bail={hz['h1_ppl_60hz_bail']} shoot_mode=0x{hz['shoot_mode_last']:x} "
              f"mask=0x{hz['shoot_mode_mask']:08x} sched=0x{hz['sched_cfg_last']:08x} "
              f"alt=0x{hz['sched_cfg_alt']:08x}")
    up = r["upin"]
    if up.get("present"):
        tp = up["up_tier_pack"]
        sp = up["up_skip_pack"]
        print(f"UPIN upstream IPU-700 @0x420: magic=0x{up['magic']:08x} "
              f"calls={up['up_calls']} inject={up['up_inject_total']} "
              f"(odd60={up['up_inject_odd60']} miss={up['up_inject_miss']} "
              f"promote={up['up_inject_promote']}) "
              f"tiers[T1={tp & 255} T2={(tp >> 8) & 255} T3={(tp >> 16) & 255} eyes={(tp >> 24) & 255}] "
              f"skip[ptr={sp & 255} d0_0={(sp >> 8) & 255} ipu_ok={(sp >> 16) & 255} nopose={(sp >> 24) & 255}]")
    u7 = r.get("up73", {})
    if u7.get("present"):
        dp = u7["up_diag_pack"]
        vx_i = struct.unpack("<b", bytes([(dp >> 16) & 255]))[0]
        vy_i = struct.unpack("<b", bytes([(dp >> 24) & 255]))[0]
        print(f"UP73 switching/motion @0x440: magic=0x{u7['magic']:08x} "
              f"odd60_yield={u7['up_odd60_yield']} vel_leads={u7['up_vel_leads']} "
              f"tree_ext={u7['up_tree_ext_hits']} id_welds={u7['up_id_welds']} "
              f"skip0={dp & 255} scale_ok={(dp >> 8) & 255} v384=({vx_i},{vy_i})")
    sp = r.get("sp74", {})
    if sp.get("present"):
        print(f"SP74 Stage-2 snapshot @0x460: magic=0x{sp['magic']:08x} "
              f"flags=0x{sp['flags']:x} buf2=0x{sp['buf2_va']:x} "
              f"p_self=0x{sp['p_self_ptr']:x} box={sp['box']} "
              f"s2_skips={sp['s2_skip_cnt']} bkt_mismatch={sp['bkt_mismatch']} "
              f"h1_vsync_saves={sp['h1_vsync_saves']}")
        print(f"   Stage-2 buf2[0xD0] = {sp['buf2'][:64]}"
              f"{'...' if len(sp['buf2']) > 64 else ''}")
    pd = r.get("pd74", {})
    if pd.get("present"):
        print(f"PD74 PD profile @0x560: magic=0x{pd['magic']:08x} "
              f"flags=0x{pd['flags']:x} [{','.join(pd['flag_names'])}] "
              f"pool=0x{pd['pool_base']:x} lr_meta="
              f"[{pd['l_meta0']},{pd['l_meta1']},{pd['r_meta0']},{pd['r_meta1']}]")
        print(f"   Lprof={pd['l_prof']}")
        print(f"   Rprof={pd['r_prof']}")
        for c in pd["centers"]:
            print(f"   center[{c['index']}] A={c['A']} B={c['B']} "
                  f"C={c['C']} D={c['D']} E={c['E']} F={c['F']}")
    if views:
        print("raw box bytes:")
        for tag, boxes in (("0x1F", r["h2"]["boxes"]),
                           ("0x20", r["h3"]["boxes"])):
            print(f"  {tag} ({len(boxes)} boxes):")
            for b in boxes:
                raw = struct.pack("<HHHHII", b["x"], b["y"], b["w"], b["h"],
                                  b["class"], b["score"])
                print("    " + " ".join(f"{v:02x}" for v in raw))


def build_selftest(diag: bool = True) -> bytes:
    import binascii
    d = bytearray(FILE_BYTES)
    d[0:4] = MAGIC
    struct.pack_into("<H", d, 4, VERSION)
    struct.pack_into("<H", d, 6, HDR_BYTES)
    struct.pack_into("<I", d, 8, FILE_BYTES)
    struct.pack_into("<I", d, 0x0C, 0x3FF)
    struct.pack_into("<I", d, 0x010, 62500000)
    struct.pack_into("<I", d, 0x014, 5)
    struct.pack_into("<I", d, 0x018, 0x20)
    struct.pack_into("<I", d, 0x01C, 0x28)
    # 04.68 exercises the low cached RAM aperture (0x40000000..0x80000000).
    struct.pack_into("<Q", d, 0x020, 0x50000000)
    struct.pack_into("<Q", d, 0x028, 123456789)
    struct.pack_into("<I", d, 0x030, 1)
    struct.pack_into("<I", d, 0x034, 384)
    struct.pack_into("<I", d, 0x038, 256)
    struct.pack_into("<I", d, 0x03C, 2)
    struct.pack_into("<Q", d, 0x040, 40)
    struct.pack_into("<Q", d, 0x048, 1)
    struct.pack_into("<Q", d, 0x050, 0)
    struct.pack_into("<Q", d, 0x058, 3)
    struct.pack_into("<Q", d, 0x060, 7)
    struct.pack_into("<Q", d, 0x068, 6)
    struct.pack_into("<Q", d, 0x070, 8)
    struct.pack_into("<Q", d, 0x078, 7)
    struct.pack_into("<Q", d, 0x080, 33333)
    struct.pack_into("<Q", d, 0x088, 40000)
    struct.pack_into("<I", d, 0x090, 3)
    struct.pack_into("<I", d, 0x094, 2)
    struct.pack_into("<Q", d, 0x098, 1111)
    struct.pack_into("<Q", d, 0x0A0, 2222)
    struct.pack_into("<I", d, 0x0A8, 1)
    struct.pack_into("<I", d, 0x0AC, 16)
    struct.pack_into("<I", d, 0x0B0, 9)
    struct.pack_into("<Q", d, 0x0B8, 0xA01000800)
    struct.pack_into("<Q", d, 0x0C0, 0xA01000900)
    for i in range(10):
        struct.pack_into("<H", d, THR1F_OFF + 2 * i, 250 + i)
    for i in range(8):
        struct.pack_into("<H", d, THR20_OFF + 2 * i, 260 + i)
    struct.pack_into("<I", d, 0x0F0, 3)
    struct.pack_into("<I", d, 0x0F4, 2)
    for i in range(3):
        struct.pack_into("<HHHHII", d, ANI_BOX_OFF + 16 * i,
                         10 + i, 20 + i, 30 + i, 40 + i, 0, 1000 + i)
    for i in range(2):
        struct.pack_into("<HHHHII", d, VEH_BOX_OFF + 16 * i,
                         50 + i, 60 + i, 70 + i, 80 + i, 1, 2000 + i)
    if diag:
        struct.pack_into("<I", d, 0x300, DIAG_MAGIC)
        struct.pack_into("<I", d, 0x304, 0)
        struct.pack_into("<Q", d, 0x308, 0xA029463B8)
        struct.pack_into("<Q", d, 0x310, 0xA03BD25D0)
        struct.pack_into("<Q", d, 0x318, 0xA03BD4340)
        struct.pack_into("<I", d, 0x320, 20000)
        struct.pack_into("<I", d, 0x324, 25000)
        struct.pack_into("<H", d, 0x328, 977)
        struct.pack_into("<H", d, 0x32A, 966)
        for i in range(10):
            d[0x32C + i] = i + 1
        for i in range(8):
            d[0x336 + i] = 10 + i
        struct.pack_into("<I", d, FUSE_OFF, FUSE_MAGIC)
        for i, name in enumerate(FUSE_FIELDS):
            struct.pack_into("<I", d, FUSE_OFF + 4 + 4 * i,
                             100 + i * 3 if not name.endswith("_xy")
                             else 0x11223344 + i)
        struct.pack_into("<I", d, SKM_OFF, SKM_MAGIC)
        for i, name in enumerate(SKM_FIELDS):
            if name == "h7_depth_pos":
                struct.pack_into("<i", d, SKM_OFF + 4 + 4 * i, -1234)
            else:
                struct.pack_into("<I", d, SKM_OFF + 4 + 4 * i, 200 + i)
        struct.pack_into("<I", d, HZ60_OFF, HZ60_MAGIC)
        for i, name in enumerate(HZ60_FIELDS):
            struct.pack_into("<I", d, HZ60_OFF + 4 + 4 * i, 300 + i)
        struct.pack_into("<I", d, UPIN_OFF, UPIN_MAGIC)
        for i, name in enumerate(UPIN_FIELDS):
            struct.pack_into("<I", d, UPIN_OFF + 4 + 4 * i, 400 + i)
        struct.pack_into("<I", d, UP73_OFF, UP73_MAGIC)
        for i, name in enumerate(UP73_FIELDS):
            struct.pack_into("<I", d, UP73_OFF + 4 + 4 * i, 500 + i)
        # 04.77 SP74 one-shot Stage-2 snapshot.
        struct.pack_into("<I", d, SP74_OFF, SP74_MAGIC)
        struct.pack_into("<I", d, SP74_OFF + 0x04, 0x0B)
        struct.pack_into("<Q", d, SP74_OFF + 0x08, 0xA01002000)
        struct.pack_into("<Q", d, SP74_OFF + 0x10, 0xA03870C80)
        for i in range(6):
            struct.pack_into("<H", d, SP74_OFF + 0x18 + 2 * i, 10 + i)
        struct.pack_into("<I", d, SP74_OFF + 0x24, 7)
        struct.pack_into("<I", d, SP74_OFF + 0x28, 2)
        struct.pack_into("<I", d, SP74_OFF + 0x2C, 9)
        for i in range(208):
            d[SP74_OFF + 0x30 + i] = i & 0xFF
        # 04.77 PD74 read-only profile snapshot.
        struct.pack_into("<I", d, PD74_OFF, PD74_MAGIC)
        struct.pack_into("<I", d, PD74_OFF + 0x04, 0x0F)
        struct.pack_into("<Q", d, PD74_OFF + 0x08, 0xA037D3000)
        struct.pack_into("<I", d, PD74_OFF + 0x10, 11)
        struct.pack_into("<I", d, PD74_OFF + 0x14, 12)
        struct.pack_into("<I", d, PD74_OFF + 0x18, 13)
        struct.pack_into("<I", d, PD74_OFF + 0x1C, 14)
        for i in range(65):
            struct.pack_into("<i", d, PD74_OFF + 0x20 + 4 * i, 100 + i)
            struct.pack_into("<i", d, PD74_OFF + 0x124 + 4 * i, 200 + i)
        for k in range(4):
            co = PD74_OFF + 0x228 + 20 * k
            struct.pack_into("<iiHHHHi", d, co, 600 + k, 700 + k,
                             800 + k, 900 + k, 1000 + k, 0, 1100 + k)
    struct.pack_into("<I", d, CRC_OFF, zlib.crc32(d[:CRC_OFF]) & 0xFFFFFFFF)
    return bytes(d)


def selftest() -> int:
    good = build_selftest(True)
    r = parse(good)
    assert r["crc32"]["ok"]
    assert r["h2"]["count"] == 3 and r["h3"]["count"] == 2
    assert r["h2"]["boxes"][0]["name"] == "left_eye"
    assert r["h3"]["boxes"][1]["name"] == "right_eye"
    assert r["thresholds"]["people_0x1f"][0] == 250
    assert r["h1"]["np2k_ptr0"] == 0x50000000  # low cached RAM accepted
    d = r["diag"]
    assert d["present"] and d["magic"] == DIAG_MAGIC
    assert d["h1_fail_mask"] == 0 and d["h1_fail_names"] == []
    assert d["h1_last_ctx"] == 0xA029463B8 and d["h1_last_ctx_valid"]
    assert d["h1_last_frame"] == 0xA03BD25D0 and d["h1_last_frame_valid"]
    assert d["h1_last_cfg"] == 0xA03BD4340 and d["h1_last_cfg_valid"]
    assert d["min_dt_1f_all"]["ticks"] == 20000
    assert d["min_dt_1f_all"]["ms"] == 0.32
    assert d["min_dt_1f_all"]["fps"] == 3125.0
    assert d["min_dt_20_all"]["ticks"] == 25000
    assert d["peak_score_1f"] == 977 and d["peak_score_20"] == 966
    assert d["cls_hits_1f"] == list(range(1, 11))
    assert d["cls_hits_20"] == list(range(10, 18))
    assert d["pad"] == "0000"
    assert r["fuse"]["present"] and r["fuse"]["magic"] == FUSE_MAGIC
    assert r["fuse"]["ppl_calls"] == 100
    assert r["fuse"]["bird_calls"] == 100 + 9 * 3
    assert r["fuse"]["ppl_last_eye_xy"] == 0x11223344 + 7
    assert r["fuse"]["pad"] == "00" * 0x14
    assert r["skm"]["present"] and r["skm"]["magic"] == SKM_MAGIC
    assert r["skm"]["h7_depth_pos"] == -1234
    assert r["hz60"]["present"] and r["hz60"]["magic"] == HZ60_MAGIC
    assert r["hz60"]["h1_ppl_60hz_skips"] == 300
    sp = r["sp74"]
    assert sp["present"] and sp["magic"] == SP74_MAGIC
    assert sp["flags"] == 0x0B and sp["buf2_va"] == 0xA01002000
    assert sp["p_self_ptr"] == 0xA03870C80 and sp["box"] == list(range(10, 16))
    assert sp["s2_skip_cnt"] == 7 and sp["bkt_mismatch"] == 2
    assert sp["h1_vsync_saves"] == 9
    assert sp["buf2"][0:16] == "0001020304050607"
    pd = r["pd74"]
    assert pd["present"] and pd["magic"] == PD74_MAGIC
    assert pd["flags"] == 0x0F and pd["flag_names"] == [
        "lr_ok", "pool_ok", "nonzero_lr", "grid_ok"]
    assert pd["pool_base"] == 0xA037D3000
    assert (pd["l_meta0"], pd["l_meta1"], pd["r_meta0"], pd["r_meta1"]) == (
        11, 12, 13, 14)
    assert pd["l_prof"][0] == 100 and pd["l_prof"][64] == 164
    assert pd["r_prof"][0] == 200 and pd["r_prof"][64] == 264
    assert pd["centers"][0]["A"] == 600 and pd["centers"][3]["F"] == 1103
    # 100% backward compatibility: a 04.66-era file has zeros at 0x300.
    legacy = build_selftest(False)
    rl = parse(legacy)
    assert rl["diag"]["present"] is False
    assert rl["diag"]["min_dt_1f_all"]["ticks"] == 0
    assert rl["diag"]["cls_hits_1f"] == [0] * 10
    assert rl["fuse"]["present"] is False
    assert rl["fuse"]["ppl_calls"] == 0 and rl["fuse"]["bird_calls"] == 0
    assert rl["skm"]["present"] is False and rl["hz60"]["present"] is False
    assert rl["sp74"]["present"] is False and rl["pd74"]["present"] is False
    # All three apertures are accepted for np2k_ptr0.
    for ptr in (0x50000000, 0x840001000, 0xE19421800):
        b = bytearray(good)
        struct.pack_into("<Q", b, 0x020, ptr)
        struct.pack_into("<I", b, CRC_OFF, zlib.crc32(b[:CRC_OFF]) & 0xFFFFFFFF)
        assert parse(bytes(b))["h1"]["np2k_ptr0"] == ptr
    corruptions = []
    b = bytearray(good)
    struct.pack_into("<I", b, CRC_OFF, u32(b, CRC_OFF) ^ 1)
    corruptions.append(bytes(b))
    b = bytearray(good)
    b[0:4] = b"NP2J"
    corruptions.append(bytes(b))
    corruptions.append(good[:0x100])
    for off, val, size in (
        (0x008, 99, 4),          # total_bytes
        (0x004, 3, 2),           # version
        (0x020, 0x1FC00000, 8),  # np2k_ptr0 outside DDR (MMIO)
        (0x020, 0x10000000, 8),  # np2k_ptr0 MMIO low
        (0x0B8, 0xA01000802, 8), # unaligned desc
        (0x0F0, 17, 4),          # 0x1F count > 16
        (0x0F4, 17, 4),          # 0x20 count > 16
        (DIAG_OFF, 0xDEADBEEF, 4),  # garbage in the DIG1 slot
        (FUSE_OFF, 0xDEADBEEF, 4),  # garbage in the FUS1 slot
        (SKM_OFF, 0xDEADBEEF, 4),   # garbage in the SKM1 slot
        (HZ60_OFF, 0xDEADBEEF, 4),  # garbage in the HZ60 slot
        (UPIN_OFF, 0xDEADBEEF, 4),  # garbage in the UPIN slot
        (UP73_OFF, 0xDEADBEEF, 4),  # garbage in the UP73 slot
        (SP74_OFF, 0xDEADBEEF, 4),  # garbage in the SP74 slot
        (PD74_OFF, 0xDEADBEEF, 4),  # garbage in the PD74 slot
    ):
        b = bytearray(good)
        if size == 8:
            struct.pack_into("<Q", b, off, val)
        elif size == 4:
            struct.pack_into("<I", b, off, val)
        else:
            struct.pack_into("<H", b, off, val)
        struct.pack_into("<I", b, CRC_OFF,
                         zlib.crc32(b[:CRC_OFF]) & 0xFFFFFFFF)
        corruptions.append(bytes(b))
    bad_cases = 0
    for bad in corruptions:
        try:
            parse(bad)
        except Np2kError:
            bad_cases += 1
        else:
            raise AssertionError("bad dump was accepted")
    assert bad_cases == len(corruptions)
    print(f"parse_z8brnp2k_v2 selftest PASS: valid 2048 B + DIG1 block + "
          f"legacy zero block + 3 RAM apertures + {bad_cases} rejected "
          f"corruptions")
    return 0


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("file", nargs="?")
    ap.add_argument("--json", dest="json_path")
    ap.add_argument("--views", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ns = ap.parse_args(argv[1:])
    if ns.selftest:
        return selftest()
    if not ns.file:
        ap.error("file or --selftest required")
    data = pathlib.Path(ns.file).read_bytes()
    try:
        report = parse(data)
    except Np2kError as exc:
        print(f"Z8BRNP2K.BIN v2 INVALID: {exc}", file=sys.stderr)
        return 2
    report["file"] = str(pathlib.Path(ns.file))
    print_report(report, ns.views)
    if ns.json_path:
        pathlib.Path(ns.json_path).write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"JSON: {ns.json_path}")
    return 0


if __name__ == "__main__":
    if hasattr(sys, "set_int_max_str_digits"):
        sys.set_int_max_str_digits(0)
    raise SystemExit(main(sys.argv))
