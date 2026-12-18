#!/usr/bin/env python3
"""Decode Nikon Z8 C 4.85 / C 5.10 `Z8NPDSHD.BIN` (NSH1) Neural PDAF shadow file.

Layout (little endian, exactly 62,472 bytes):
  1,024 B  scorecard header (magic "NSH1", version 1, 2, 3 or 4; version 2
           adds eight Active Neural PDAF u32 counters at 0x220..0x23C; version 3
           adds lens identification/calibration telemetry at 0x240..0x29F;
           version 4 adds Lead-Lag and Tier B/C rescue counters at
           0x2A0..0x2AF and frame flag bits 4..7)
 61,440 B  320-slot frame ring (320 x 192 B = 64 B summary + 16 x 8 B tuples)
      8 B  footer ("END5" + CRC32 over bytes [0:62468])

The decoder verifies size, NSH1/END5 magic, CRC32, ring cursor consistency,
decodes all cumulative scorecard fields and prints human-readable latency
histograms, H20 vs idle/halfpress latency, clean-window MAE, D==3 rescue
rates, bimodal & all-red-box statistics, and sample per-frame comparisons.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import struct
import sys
import zlib

FILE_BYTES = 62472
HEADER_BYTES = 1024
RING_SLOTS = 320
FRAME_BYTES = 192
FRAME_SUMMARY = 64
WIN_TUPLES = 16
WIN_TUPLE_BYTES = 8
RING_OFF = 1024
FOOTER_OFF = 1024 + RING_SLOTS * FRAME_BYTES
CRC_OFF = FOOTER_OFF + 4
CRC_LEN = CRC_OFF
MAGIC = b"NSH1"
END_MAGIC = b"END5"
FRAME_MAGIC = b"SH85"
VALID_VERSIONS = (1, 2, 3, 4, 5, 6)

# Header field offsets (must match z8_probe_npd.h).
OFF_H_MAGIC = 0x000
OFF_H_VERSION = 0x004
OFF_H_WRITES = 0x008
OFF_H_CNTFRQ = 0x00C
OFF_H_FIRST_TS = 0x010
OFF_H_LAST_TS = 0x018
OFF_H_TOTAL_H14 = 0x020
OFF_H_TOTAL_WINDOWS = 0x028
OFF_H_INFER_TICKS_SUM = 0x030
OFF_H_HOOK_TICKS_SUM = 0x038
OFF_H_INFER_MIN_US = 0x040
OFF_H_INFER_MAX_US = 0x044
OFF_H_HOOK_MIN_US = 0x048
OFF_H_HOOK_MAX_US = 0x04C
OFF_H_INFER_HIST = 0x050
OFF_H_AF_HIST = 0x090
OFF_H_MODE_BASE = 0x0D0
MODE_STRIDE = 0x040
OFF_H_CLEAN_CNT = 0x190
OFF_H_SINGLE_ERR_SUM = 0x198
OFF_H_FUSED_ERR_SUM = 0x1A0
OFF_H_RAW_C0_ERR_SUM = 0x1A8
OFF_H_FUSED_LT_0P5 = 0x1B0
OFF_H_FUSED_LT_1P0 = 0x1B4
OFF_H_FUSED_LT_2P0 = 0x1B8
OFF_H_SINGLE_SIGN_OK = 0x1BC
OFF_H_FUSED_SIGN_OK = 0x1C0
OFF_H_RAW_C0_CNT = 0x1C4
OFF_H_FINAL_ERR_SUM = 0x1C8
OFF_H_FINAL_CNT = 0x1D0
OFF_H_D3_TOTAL = 0x1D8
OFF_H_D3_EMPTY_GATED = 0x1DC
OFF_H_D3_NONEMPTY = 0x1E0
OFF_H_D3_NN_HIGHCONF = 0x1E4
OFF_H_D3_NN_AGREE_LT2PX = 0x1E8
OFF_H_D3_CHECKED_WITH_REF = 0x1EC
OFF_H_BIMODAL_FRAMES = 0x1F0
OFF_H_BIMODAL_WINDOWS = 0x1F4
OFF_H_BIMODAL_TIGHTER = 0x1F8
OFF_H_REDBOX_FRAMES = 0x1FC
OFF_H_REDBOX_NONEMPTY = 0x200
OFF_H_REDBOX_RESCUED = 0x204
OFF_H_RING_HEAD = 0x208
OFF_H_RING_COUNT = 0x20C
OFF_H_RING_SEQ = 0x210
OFF_H_DROPPED_FLUSH = 0x214
OFF_H_NORM_TICKS_SUM = 0x218
OFF_H_ACTIVE_ENABLED = 0x220  # version >= 2 only
OFF_H_ACTIVE_FRAMES = 0x224
OFF_H_ACTIVE_CLEAN_WINS = 0x228
OFF_H_ACTIVE_D3_WINS = 0x22C
OFF_H_ACTIVE_REDBOX_FRAMES = 0x230
OFF_H_ACTIVE_REDBOX_WINS = 0x234
OFF_H_ACTIVE_DEADBAND_KEPT = 0x238
OFF_H_ACTIVE_CLAMPED_SKIP = 0x23C
OFF_H_RESERVED_V1 = 0x220
OFF_H_RESERVED_V2 = 0x240
OFF_H_LENS_PROFILE_ID = 0x240      # u32 (0=NIKKOR/Default, 1=Viltrox 135/1.8, 2=3rd-Party Fast)
OFF_H_LENS_F_NUM_Q8 = 0x244        # u32 live aperture F_Q8 (e.g. 0x1CD = f/1.8)
OFF_H_LENS_MOUNT_PROP = 0x248      # u32 mount2c | (prop44 << 16)
OFF_H_LENS_DISP_BIAS_Q8 = 0x24C    # s32 active per-lens disp bias in Q8
OFF_H_LENS_ROOT_SIG = 0x250        # u32[4] Z-mount lens root header
OFF_H_ACTIVE_SPARSE_REDBOX = 0x260 # u32 shallow-DOF sparse red-box rescues
OFF_H_LENS_DETECT_FLAGS = 0x264    # u32 detect bitmask
OFF_H_LENS_MAKE = 0x268            # char[8] EXIF LensMake
OFF_H_LENS_MODEL = 0x270           # char[48] EXIF LensModel
OFF_H_RESERVED_V3 = 0x2A0
OFF_H_LL_LEAD_FRAMES = 0x2A0       # u32 predictive lead frames
OFF_H_LL_BRAKE_FRAMES = 0x2A4      # u32 approach braking frames
OFF_H_LL_DAMP_FRAMES = 0x2A8       # u32 sign-flip overshoot damping frames
OFF_H_ACTIVE_TIERBC_REDBOX = 0x2AC # u32 Tier B/C red-box rescue frames
OFF_H_RESERVED_V4 = 0x2B0
OFF_H_NP2K_MAGIC = 0x2B0
OFF_H_NP2K_MODE_SEEN = 0x2B4
OFF_H_NP2K_LAST_MODE = 0x2B8
OFF_H_NP2K_H2_IPU_PASS = 0x2BC
OFF_H_NP2K_H2_NP2K_SKIP = 0x2C0
OFF_H_NP2K_H3_IPU_PASS = 0x2C4
OFF_H_NP2K_H3_NP2K_SKIP = 0x2C8
OFF_H_NP2K_H2_IPU_MODES = 0x2CC
OFF_H_NP2K_H3_IPU_MODES = 0x2D0
OFF_H_NP2K_STK_1F_HITS = 0x2D4
OFF_H_NP2K_STK_20_HITS = 0x2D8
OFF_H_NP2K_STK_MODES = 0x2DC
OFF_H_NP2K_OUR_1F = 0x2E0
OFF_H_NP2K_OUR_20 = 0x2E4
OFF_H_RESERVED_V5 = 0x2E8
# 05.29.00 S1-W eye-center distance-weighted multi-cell fusion block 0x300..0x32F
OFF_H_S1_MAGIC = 0x300
OFF_H_S1_CALLS = 0x304
OFF_H_S1_APPLIED_EYE = 0x308
OFF_H_S1_APPLIED_HEAD = 0x30C
OFF_H_S1_BYP_SP = 0x310
OFF_H_S1_BYP_NOBOX = 0x314
OFF_H_S1_FB_ST = 0x318
OFF_H_S1_FB_INV = 0x31C
OFF_H_S1_DELTA_ABS_SUM = 0x320
OFF_H_S1_FUSED_MULTI = 0x324
OFF_H_S1_ROW_SHIFT_MASK = 0x328
OFF_H_S1_F_OPEN_Q8 = 0x32C         # u32 live full-open F_Q8 (0 = unavailable)
S1_BLOCK_END = 0x330
S1EY_MAGIC = 0x59453153  # "S1EY" little endian
# v4.1 eye-guided weighting / temporal prior block 0x330..0x33F
OFF_H_P23_MAGIC = 0x330
OFF_H_P23_EYE_GUIDED = 0x334
OFF_H_P23_TEMP_PRIOR = 0x338
OFF_H_P23_TEMP_RESET = 0x33C
P23_BLOCK_END = 0x340
P23_MAGIC = 0x50323350  # "P23P" little endian
# 05.29/05.30 DFD fallback telemetry block 0x340..0x363
OFF_H_DFD_MAGIC = 0x340
OFF_H_DFD_MICRO = 0x344
OFF_H_DFD_MACRO = 0x348
OFF_H_DFD_CONVERGE = 0x34C
OFF_H_DFD_REVERSE = 0x350
OFF_H_DFD_PULLBACK = 0x354
OFF_H_DFD_SEED = 0x358
OFF_H_DFD_VGRAD = 0x35C
OFF_H_DFD_COOLDOWN = 0x360
DFD_BLOCK_END = 0x364
DFD1_MAGIC = 0x31444644  # "DFD1" little endian
# Rev8 3D-Tracking read-only probe block 0x368..0x3B4 (20 x u32 = 80 B)
OFF_H_TD3_MAGIC = 0x368
OFF_H_TD3_SAMPLES = 0x36C
OFF_H_TD3_D0_MODE_MASK = 0x370
OFF_H_TD3_CFG_MODE_MASK = 0x374
OFF_H_TD3_AREA_SEL_MASK = 0x378
OFF_H_TD3_IDLE_ACT_HITS = 0x37C
OFF_H_TD3_IDLE_MODES = 0x380
OFF_H_TD3_IDLE_D0_WH = 0x384
OFF_H_TD3_IDLE_D0_CXY = 0x388
OFF_H_TD3_IDLE_CFG_XY1 = 0x38C
OFF_H_TD3_IDLE_CFG_XY2 = 0x390
OFF_H_TD3_ACT_MODES = 0x394
OFF_H_TD3_ACT_D0_WH = 0x398
OFF_H_TD3_ACT_D0_CXY = 0x39C
OFF_H_TD3_ACT_CFG_XY1 = 0x3A0
OFF_H_TD3_ACT_CFG_XY2 = 0x3A4
OFF_H_TD3_ACT_CX_MM = 0x3A8
OFF_H_TD3_ACT_CY_MM = 0x3AC
OFF_H_TD3_IDLE_CX_MM = 0x3B0
OFF_H_TD3_IDLE_CY_MM = 0x3B4
TD3_BLOCK_END = 0x3B8
TD3_MAGIC = 0x52504433  # "3DPR" little endian
IPU1_MAGIC = b"IPU1"
SUBJ_MODE_NAMES = {
    0: "Off", 1: "Auto", 2: "People", 3: "Animal",
    4: "Vehicle", 5: "Bird", 6: "Plane",
}
LENS_PROFILE_NAMES = {
    0: "NIKKOR/Default",
    1: "Viltrox AF 135/1.8 LAB Z",
    2: "3rd-Party Fast Prime",
}

INFER_HIST_LABELS = [
    "0-100us", "100-200", "200-300", "300-400", "400-500", "500-600",
    "600-700", "700-800", "800-900", "900-1000", "1000-1100",
    "1100-1200", "1200-1300", "1300-1400", "1400-1500", ">=1500us",
]
AF_HIST_LABELS = [
    "<4ms", "4-6ms", "6-9ms", "9-12ms", "12-18ms", "18-25ms",
    "25-35ms", "35-50ms", ">=50ms", "extra9", "extra10", "extra11",
    "extra12", "extra13", "extra14", "extra15",
]
MODE_NAMES = ["idle", "halfpress", "h20_burst"]


def s16(v: int) -> int:
    v &= 0xFFFF
    return v - 0x10000 if v & 0x8000 else v


def s32(v: int) -> int:
    v &= 0xFFFFFFFF
    return v - 0x100000000 if v & 0x80000000 else v


def u32(data: bytes, off: int) -> int:
    return struct.unpack_from("<I", data, off)[0]


def u64(data: bytes, off: int) -> int:
    return struct.unpack_from("<Q", data, off)[0]


def decode(data: bytes) -> dict:
    errors: list[str] = []
    if len(data) != FILE_BYTES:
        errors.append(f"size {len(data)} != {FILE_BYTES}")

    def need(off: int, n: int) -> bytes:
        return data[off:off + n]

    hdr = {
        "magic": need(OFF_H_MAGIC, 4).decode("latin1"),
        "version": u32(data, OFF_H_VERSION),
        "writes": u32(data, OFF_H_WRITES),
        "cntfrq": u32(data, OFF_H_CNTFRQ),
        "first_ts": u64(data, OFF_H_FIRST_TS),
        "last_ts": u64(data, OFF_H_LAST_TS),
        "total_h14_frames": u64(data, OFF_H_TOTAL_H14),
        "total_windows_eval": u64(data, OFF_H_TOTAL_WINDOWS),
        "infer_ticks_sum": u64(data, OFF_H_INFER_TICKS_SUM),
        "total_hook_ticks_sum": u64(data, OFF_H_HOOK_TICKS_SUM),
        "infer_min_us": u32(data, OFF_H_INFER_MIN_US),
        "infer_max_us": u32(data, OFF_H_INFER_MAX_US),
        "hook_min_us": u32(data, OFF_H_HOOK_MIN_US),
        "hook_max_us": u32(data, OFF_H_HOOK_MAX_US),
        "infer_us_hist": list(struct.unpack_from("<16I", data, OFF_H_INFER_HIST)),
        "af_period_us_hist": list(
            struct.unpack_from("<16I", data, OFF_H_AF_HIST)),
    }
    if need(OFF_H_MAGIC, 4) != MAGIC:
        errors.append(f"header magic {need(OFF_H_MAGIC, 4)!r} != b'NSH1'")
    if hdr["version"] not in VALID_VERSIONS:
        errors.append(f"version {hdr['version']} not in {VALID_VERSIONS}")
    if hdr["writes"] < 1:
        errors.append(f"writes {hdr['writes']} < 1")
    if hdr["cntfrq"] == 0:
        errors.append("cntfrq == 0")
    if hdr["version"] >= 5:  # v6 keeps the v5 header layout
        reserved_off = OFF_H_RESERVED_V5
    elif hdr["version"] >= 4:
        reserved_off = OFF_H_RESERVED_V4
    elif hdr["version"] >= 3:
        reserved_off = OFF_H_RESERVED_V3
    elif hdr["version"] >= 2:
        reserved_off = OFF_H_RESERVED_V2
    else:
        reserved_off = OFF_H_RESERVED_V1
    s1_present = (len(data) >= S1_BLOCK_END and
                  u32(data, OFF_H_S1_MAGIC) == S1EY_MAGIC)
    p23_present = (len(data) >= P23_BLOCK_END and
                   u32(data, OFF_H_P23_MAGIC) == P23_MAGIC)
    dfd_present = (len(data) >= DFD_BLOCK_END and
                   u32(data, OFF_H_DFD_MAGIC) == DFD1_MAGIC)
    td3_present = (len(data) >= TD3_BLOCK_END and
                   u32(data, OFF_H_TD3_MAGIC) == TD3_MAGIC)
    # S1EY (0x300..0x32F), P23P (0x330..0x33F), DFD1 (0x340..0x363) and
    # 3DPR (0x368..0x3B7) are defined.
    scrub = bytearray(data[:RING_OFF])
    if s1_present:
        scrub[OFF_H_S1_MAGIC:S1_BLOCK_END] = bytes(
            S1_BLOCK_END - OFF_H_S1_MAGIC)
    if p23_present:
        scrub[OFF_H_P23_MAGIC:P23_BLOCK_END] = bytes(
            P23_BLOCK_END - OFF_H_P23_MAGIC)
    if dfd_present:
        scrub[OFF_H_DFD_MAGIC:DFD_BLOCK_END] = bytes(
            DFD_BLOCK_END - OFF_H_DFD_MAGIC)
    if td3_present:
        scrub[OFF_H_TD3_MAGIC:TD3_BLOCK_END] = bytes(
            TD3_BLOCK_END - OFF_H_TD3_MAGIC)
    if any(scrub[reserved_off:]):
        # reserved bytes may be touched only by future versions; flag non-zero
        errors.append("header reserved bytes non-zero")

    modes = []
    for mi, name in enumerate(MODE_NAMES):
        base = OFF_H_MODE_BASE + mi * MODE_STRIDE
        modes.append({
            "name": name,
            "count": u64(data, base + 0x00),
            "infer_ticks_sum": u64(data, base + 0x08),
            "hook_ticks_sum": u64(data, base + 0x10),
            "infer_us_sum": u64(data, base + 0x18),
            "hook_us_sum": u64(data, base + 0x20),
            "infer_min_us": u32(data, base + 0x28),
            "infer_max_us": u32(data, base + 0x2C),
            "hook_min_us": u32(data, base + 0x30),
            "hook_max_us": u32(data, base + 0x34),
        })
    hdr["shoot_modes"] = modes
    hdr["clean"] = {
        "cnt": u64(data, OFF_H_CLEAN_CNT),
        "single_abs_err_q8_sum": u64(data, OFF_H_SINGLE_ERR_SUM),
        "fused_abs_err_q8_sum": u64(data, OFF_H_FUSED_ERR_SUM),
        "raw_c0_abs_err_sum": u64(data, OFF_H_RAW_C0_ERR_SUM),
        "fused_lt_0p5px": u32(data, OFF_H_FUSED_LT_0P5),
        "fused_lt_1p0px": u32(data, OFF_H_FUSED_LT_1P0),
        "fused_lt_2p0px": u32(data, OFF_H_FUSED_LT_2P0),
        "single_sign_ok": u32(data, OFF_H_SINGLE_SIGN_OK),
        "fused_sign_ok": u32(data, OFF_H_FUSED_SIGN_OK),
        "raw_c0_cnt": u32(data, OFF_H_RAW_C0_CNT),
        "final_abs_err_sum": u64(data, OFF_H_FINAL_ERR_SUM),
        "final_cnt": u32(data, OFF_H_FINAL_CNT),
    }
    hdr["d3_rescue"] = {
        "total": u32(data, OFF_H_D3_TOTAL),
        "empty_gated": u32(data, OFF_H_D3_EMPTY_GATED),
        "nonempty": u32(data, OFF_H_D3_NONEMPTY),
        "nn_highconf": u32(data, OFF_H_D3_NN_HIGHCONF),
        "nn_agree_lt2px": u32(data, OFF_H_D3_NN_AGREE_LT2PX),
        "nn_checked_with_ref": u32(data, OFF_H_D3_CHECKED_WITH_REF),
    }
    hdr["bimodal"] = {
        "frames": u32(data, OFF_H_BIMODAL_FRAMES),
        "windows": u32(data, OFF_H_BIMODAL_WINDOWS),
        "nn_tighter_spread": u32(data, OFF_H_BIMODAL_TIGHTER),
    }
    hdr["redbox"] = {
        "frames": u32(data, OFF_H_REDBOX_FRAMES),
        "frames_nonempty": u32(data, OFF_H_REDBOX_NONEMPTY),
        "frames_nn_rescued": u32(data, OFF_H_REDBOX_RESCUED),
    }
    hdr["ring"] = {
        "head": u32(data, OFF_H_RING_HEAD),
        "count": u32(data, OFF_H_RING_COUNT),
        "seq": u32(data, OFF_H_RING_SEQ),
        "dropped_flushing": u32(data, OFF_H_DROPPED_FLUSH),
        "norm_ticks_sum": u64(data, OFF_H_NORM_TICKS_SUM),
    }
    active_offs = {
        "enabled": OFF_H_ACTIVE_ENABLED,
        "frames": OFF_H_ACTIVE_FRAMES,
        "clean_wins": OFF_H_ACTIVE_CLEAN_WINS,
        "d3_wins": OFF_H_ACTIVE_D3_WINS,
        "redbox_frames": OFF_H_ACTIVE_REDBOX_FRAMES,
        "redbox_wins": OFF_H_ACTIVE_REDBOX_WINS,
        "deadband_kept": OFF_H_ACTIVE_DEADBAND_KEPT,
        "clamped_skip": OFF_H_ACTIVE_CLAMPED_SKIP,
    }
    hdr["active"] = {
        key: u32(data, off) if hdr["version"] >= 2 else 0
        for key, off in active_offs.items()
    }
    hdr["active"]["sparse_redbox_frames"] = (
        u32(data, OFF_H_ACTIVE_SPARSE_REDBOX) if hdr["version"] >= 3 else 0)
    hdr["active"]["tierbc_redbox_frames"] = (
        u32(data, OFF_H_ACTIVE_TIERBC_REDBOX) if hdr["version"] >= 4 else 0)

    if hdr["version"] >= 3:
        hdr["lens"] = {
            "profile_id": u32(data, OFF_H_LENS_PROFILE_ID),
            "f_num_q8": u32(data, OFF_H_LENS_F_NUM_Q8),
            "f_num": u32(data, OFF_H_LENS_F_NUM_Q8) / 256.0,
            "mount_prop": u32(data, OFF_H_LENS_MOUNT_PROP),
            "disp_bias_q8": s32(u32(data, OFF_H_LENS_DISP_BIAS_Q8)),
            "root_sig": list(
                struct.unpack_from("<4I", data, OFF_H_LENS_ROOT_SIG)),
            "detect_flags": u32(data, OFF_H_LENS_DETECT_FLAGS),
            "make": need(OFF_H_LENS_MAKE, 8).split(b"\0", 1)[0].decode(
                "ascii", "ignore"),
            "model": need(OFF_H_LENS_MODEL, 48).split(b"\0", 1)[0].decode(
                "ascii", "ignore"),
        }
    else:
        hdr["lens"] = {
            "profile_id": 0,
            "f_num_q8": 0,
            "f_num": 0.0,
            "mount_prop": 0,
            "disp_bias_q8": 0,
            "root_sig": [0, 0, 0, 0],
            "detect_flags": 0,
            "make": "",
            "model": "",
        }

    hdr["leadlag"] = {
        "lead_frames": u32(data, OFF_H_LL_LEAD_FRAMES) if hdr["version"] >= 4 else 0,
        "brake_frames": u32(data, OFF_H_LL_BRAKE_FRAMES) if hdr["version"] >= 4 else 0,
        "damp_frames": u32(data, OFF_H_LL_DAMP_FRAMES) if hdr["version"] >= 4 else 0,
    }

    hdr["s1ey"] = None
    if s1_present:
        hdr["s1ey"] = {
            "magic": need(OFF_H_S1_MAGIC, 4).decode("latin1"),
            "calls": u32(data, OFF_H_S1_CALLS),
            "applied_eye": u32(data, OFF_H_S1_APPLIED_EYE),
            "applied_head": u32(data, OFF_H_S1_APPLIED_HEAD),
            "byp_sp": u32(data, OFF_H_S1_BYP_SP),
            "byp_nobox": u32(data, OFF_H_S1_BYP_NOBOX),
            "fb_st": u32(data, OFF_H_S1_FB_ST),
            "fb_inv": u32(data, OFF_H_S1_FB_INV),
            "delta_abs_sum": u32(data, OFF_H_S1_DELTA_ABS_SUM),
            "fused_multi": u32(data, OFF_H_S1_FUSED_MULTI),
            "row_shift_mask": u32(data, OFF_H_S1_ROW_SHIFT_MASK),
            "f_open_q8": u32(data, OFF_H_S1_F_OPEN_Q8),
        }
        hdr["s1ey"]["row_shift_bits"] = [
            b for b in range(8) if hdr["s1ey"]["row_shift_mask"] & (1 << b)]

    hdr["p23"] = None
    if p23_present:
        hdr["p23"] = {
            "eye_guided_frames": u32(data, OFF_H_P23_EYE_GUIDED),
            "temp_prior_frames": u32(data, OFF_H_P23_TEMP_PRIOR),
            "temp_reset_frames": u32(data, OFF_H_P23_TEMP_RESET),
        }

    hdr["dfd"] = None
    if dfd_present:
        hdr["dfd"] = {
            "micro_frames": u32(data, OFF_H_DFD_MICRO),
            "macro_frames": u32(data, OFF_H_DFD_MACRO),
            "converge_frames": u32(data, OFF_H_DFD_CONVERGE),
            "reverse_frames": u32(data, OFF_H_DFD_REVERSE),
            "peak_pullback_frames": u32(data, OFF_H_DFD_PULLBACK),
            "probe_seed_frames": u32(data, OFF_H_DFD_SEED),
            "vgrad_frames": u32(data, OFF_H_DFD_VGRAD),
            "cooldown_yields": u32(data, OFF_H_DFD_COOLDOWN),
        }

    hdr["td3"] = None
    if td3_present:
        def td3_bits(mask: int) -> list[int]:
            return [b for b in range(32) if mask & (1 << b)]

        def td3_modes(v: int) -> dict:
            return {
                "raw": v,
                "d0_mode": v & 0xFF,
                "cfg_mode": (v >> 8) & 0xFF,
                "area_sel": (v >> 16) & 0xFF,
                "subj_mode": (v >> 24) & 0xFF,
            }

        def td3_wh(v: int) -> dict:
            return {"w": v & 0xFFFF, "h": (v >> 16) & 0xFFFF}

        def td3_xy(v: int, a: str, b: str) -> dict:
            return {a: s16(v & 0xFFFF), b: s16(v >> 16)}

        def td3_mm(v: int) -> dict:
            return {"min": s16(v & 0xFFFF), "max": s16(v >> 16)}

        hits = u32(data, OFF_H_TD3_IDLE_ACT_HITS)
        d0_mask = u32(data, OFF_H_TD3_D0_MODE_MASK)
        cfg_mask = u32(data, OFF_H_TD3_CFG_MODE_MASK)
        area_mask = u32(data, OFF_H_TD3_AREA_SEL_MASK)
        hdr["td3"] = {
            "magic": "3DPR",
            "samples": u32(data, OFF_H_TD3_SAMPLES),
            "d0_mode_mask": d0_mask,
            "d0_mode_bits": td3_bits(d0_mask),
            "cfg_mode_mask": cfg_mask,
            "cfg_mode_bits": td3_bits(cfg_mask),
            "area_sel_mask": area_mask,
            "area_sel_bits": td3_bits(area_mask),
            "idle_hits": hits & 0xFFFF,
            "active_hits": (hits >> 16) & 0xFFFF,
            "idle": {
                "modes": td3_modes(u32(data, OFF_H_TD3_IDLE_MODES)),
                "d0_wh": td3_wh(u32(data, OFF_H_TD3_IDLE_D0_WH)),
                "d0_cxy": td3_xy(u32(data, OFF_H_TD3_IDLE_D0_CXY),
                                 "cx", "cy"),
                "cfg_xy1": td3_xy(u32(data, OFF_H_TD3_IDLE_CFG_XY1),
                                  "x1", "y1"),
                "cfg_xy2": td3_xy(u32(data, OFF_H_TD3_IDLE_CFG_XY2),
                                  "x2", "y2"),
                "cx_mm": td3_mm(u32(data, OFF_H_TD3_IDLE_CX_MM)),
                "cy_mm": td3_mm(u32(data, OFF_H_TD3_IDLE_CY_MM)),
            },
            "active": {
                "modes": td3_modes(u32(data, OFF_H_TD3_ACT_MODES)),
                "d0_wh": td3_wh(u32(data, OFF_H_TD3_ACT_D0_WH)),
                "d0_cxy": td3_xy(u32(data, OFF_H_TD3_ACT_D0_CXY),
                                 "cx", "cy"),
                "cfg_xy1": td3_xy(u32(data, OFF_H_TD3_ACT_CFG_XY1),
                                  "x1", "y1"),
                "cfg_xy2": td3_xy(u32(data, OFF_H_TD3_ACT_CFG_XY2),
                                  "x2", "y2"),
                "cx_mm": td3_mm(u32(data, OFF_H_TD3_ACT_CX_MM)),
                "cy_mm": td3_mm(u32(data, OFF_H_TD3_ACT_CY_MM)),
            },
        }

    hdr["np2k_ipu"] = None
    if hdr["version"] >= 5 and need(OFF_H_NP2K_MAGIC, 4) == IPU1_MAGIC:
        probe_offs = {
            "modes_seen": OFF_H_NP2K_MODE_SEEN,
            "last_mode": OFF_H_NP2K_LAST_MODE,
            "h2_ipu_pass": OFF_H_NP2K_H2_IPU_PASS,
            "h2_np2k_skip": OFF_H_NP2K_H2_NP2K_SKIP,
            "h3_ipu_pass": OFF_H_NP2K_H3_IPU_PASS,
            "h3_np2k_skip": OFF_H_NP2K_H3_NP2K_SKIP,
            "h2_ipu_modes": OFF_H_NP2K_H2_IPU_MODES,
            "h3_ipu_modes": OFF_H_NP2K_H3_IPU_MODES,
            "stock_1f": OFF_H_NP2K_STK_1F_HITS,
            "stock_20": OFF_H_NP2K_STK_20_HITS,
            "stock_modes": OFF_H_NP2K_STK_MODES,
            "our_1f": OFF_H_NP2K_OUR_1F,
            "our_20": OFF_H_NP2K_OUR_20,
        }
        probe = {key: u32(data, off) for key, off in probe_offs.items()}

        def mode_names(mask: int) -> list[str]:
            return [SUBJ_MODE_NAMES.get(bit, f"mode{bit}")
                    for bit in range(32) if mask & (1 << bit)]

        probe["modes_seen_names"] = mode_names(probe["modes_seen"])
        probe["h2_ipu_mode_names"] = mode_names(probe["h2_ipu_modes"])
        probe["h3_ipu_mode_names"] = mode_names(probe["h3_ipu_modes"])
        probe["stock_np2k_mode_names"] = mode_names(probe["stock_modes"])
        hdr["np2k_ipu"] = probe

    footer_magic = need(FOOTER_OFF, 4)
    stored_crc = u32(data, CRC_OFF)
    calc_crc = zlib.crc32(data[:CRC_LEN]) & 0xFFFFFFFF
    crc_ok = footer_magic == END_MAGIC and stored_crc == calc_crc
    if footer_magic != END_MAGIC:
        errors.append(f"footer magic {footer_magic!r} != b'END5'")
    if stored_crc != calc_crc:
        errors.append(f"CRC32 0x{stored_crc:08x} != 0x{calc_crc:08x}")

    # Ring decode.
    records = []
    bad_slots = []
    for slot in range(RING_SLOTS):
        off = RING_OFF + slot * FRAME_BYTES
        raw = data[off:off + FRAME_BYTES]
        if raw == bytes(FRAME_BYTES):
            continue
        if raw[:4] != FRAME_MAGIC:
            bad_slots.append(slot)
            continue
        seq = u32(raw, 0x04)
        ts = u64(raw, 0x08)
        if hdr["version"] >= 6:
            infer_us = struct.unpack_from("<H", raw, 0x10)[0]
            hook_us = struct.unpack_from("<H", raw, 0x12)[0]
            lp = struct.unpack_from("<i", raw, 0x14)[0]
            lt = struct.unpack_from("<i", raw, 0x38)[0]
            lens_pos = None if lp == 0x7FFFFFFF else lp
            lens_tgt = None if lt == 0x7FFFFFFF else lt
            nk_spread = struct.unpack_from("<H", raw, 0x34)[0]
            nn_spread = struct.unpack_from("<H", raw, 0x36)[0]
            flags = struct.unpack_from("<I", raw, 0x3C)[0]
        else:
            infer_us = u32(raw, 0x10)
            hook_us = u32(raw, 0x14)
            lens_pos = None
            lens_tgt = None
            nk_spread = s32(u32(raw, 0x34))
            nn_spread = s32(u32(raw, 0x38))
            flags = u32(raw, 0x3C)
        rec = {
            "slot": slot,
            "magic": raw[:4].decode("latin1"),
            "seq": seq,
            "ts_24mhz": ts,
            "infer_us": infer_us,
            "hook_us": hook_us,
            "lens_pos": lens_pos,
            "lens_tgt": lens_tgt,
            "af_period_us": u32(raw, 0x18),
            "shoot_mode": struct.unpack_from("<H", raw, 0x1C)[0],
            "af_subject_mode": struct.unpack_from("<H", raw, 0x1E)[0],
            "K_lens": u32(raw, 0x20),
            "count": struct.unpack_from("<H", raw, 0x24)[0],
            "n_win": raw[0x26],
            "n_valid_nikon": raw[0x27],
            "n_highconf_nn": raw[0x28],
            "n_gated_empty": raw[0x29],
            "servo_vel": s32(struct.unpack_from("<H", raw, 0x2A)[0] | (flags & 0xFFFF0000)),
            "nikon_med_disp_q8": s32(u32(raw, 0x2C)),
            "nn_med_disp_q8": s32(u32(raw, 0x30)),
            "nikon_spread_q8": nk_spread,
            "nn_spread_q8": nn_spread,
            "flags": flags,
            "drive_op": (flags >> 12) & 0xF,
            "windows": [],
        }
        rec["flags_decoded"] = {
            "bimodal": bool(rec["flags"] & 1),
            "redbox": bool(rec["flags"] & 2),
            "h20_burst": bool(rec["flags"] & 4),
            "sparse_redbox": bool(rec["flags"] & 8),
            "tierbc_redbox": bool(rec["flags"] & 0x10),
            "ll_lead": bool(rec["flags"] & 0x20),
            "ll_brake": bool(rec["flags"] & 0x40),
            "ll_damp": bool(rec["flags"] & 0x80),
            "step_move": bool(rec["flags"] & 0x100),
            "dfd_micro": bool(rec["flags"] & 0x200),
            "dfd_macro": bool(rec["flags"] & 0x400),
            "dfd_rev": bool(rec["flags"] & 0x800),
        }
        for wi in range(WIN_TUPLES):
            to = FRAME_SUMMARY + wi * WIN_TUPLE_BYTES
            md = raw[to + 0]
            qual = raw[to + 1]
            val = raw[to + 2]
            wf = raw[to + 3]
            nk_q4 = s16(struct.unpack_from("<H", raw, to + 4)[0])
            nn_q4 = s16(struct.unpack_from("<H", raw, to + 6)[0])
            rec["windows"].append({
                "index": wi,
                "mode": (md >> 4) & 0x0F,
                "state_D": md & 0x0F,
                "nn_qual": qual,
                "nn_valid": val,
                "flags": wf,
                "gated": bool(wf & 1),
                "nikon_disp_q4": None if nk_q4 == 0x7FFF else nk_q4,
                "nikon_disp_px": None if nk_q4 == 0x7FFF else nk_q4 / 16.0,
                "nikon_disp_invalid": nk_q4 == 0x7FFF,
                "nn_fused_disp_q4": nn_q4,
                "nn_fused_disp_px": nn_q4 / 16.0,
            })
        records.append(rec)

    if bad_slots:
        errors.append(f"ring slots with non-zero/non-SH85 data: {bad_slots[:8]}")
    records_sorted = sorted(records, key=lambda r: r["seq"])
    if len(records) != hdr["ring"]["count"]:
        errors.append(
            f"ring valid records {len(records)} != header ring_count "
            f"{hdr['ring']['count']}")
    if hdr["ring"]["seq"] % RING_SLOTS != hdr["ring"]["head"]:
        errors.append(
            f"ring head {hdr['ring']['head']} != seq%320 "
            f"{hdr['ring']['seq'] % RING_SLOTS}")
    if min(hdr["ring"]["seq"], RING_SLOTS) != hdr["ring"]["count"]:
        errors.append(
            f"ring count {hdr['ring']['count']} != min(seq,320)")
    seqs = [r["seq"] for r in records_sorted]
    if len(set(seqs)) != len(seqs):
        errors.append("duplicate frame seq in ring")

    return {
        "file_bytes": len(data),
        "header": hdr,
        "footer": {
            "magic": footer_magic.decode("latin1"),
            "stored_crc": stored_crc,
            "calc_crc": calc_crc,
            "crc_ok": crc_ok,
        },
        "ring_records": records_sorted,
        "ring_slots_nonempty": len(records),
        "errors": errors,
        "ok": not errors,
    }


def _fmt_us(v: float) -> str:
    return f"{v:.1f}"


def print_report(path: pathlib.Path, rep: dict) -> None:
    h = rep["header"]
    f = rep["footer"]
    total = h["total_h14_frames"]
    cnt = h["cntfrq"] if h["cntfrq"] else 1
    print(f"Z8NPDSHD file={path} bytes={rep['file_bytes']} "
          f"magic={h['magic']} version={h['version']} writes={h['writes']} "
          f"cntfrq={h['cntfrq']}")
    print(f"CRC32 {'OK' if f['crc_ok'] else 'FAIL'} "
          f"stored=0x{f['stored_crc']:08x} calc=0x{f['calc_crc']:08x}")
    print(f"frames total_h14={total} total_windows={h['total_windows_eval']} "
          f"first_ts={h['first_ts']} last_ts={h['last_ts']}")

    # Latency summary.
    inf_ticks = h["infer_ticks_sum"]
    hook_ticks = h["total_hook_ticks_sum"]
    denom = total if total else 1
    avg_inf_us = (inf_ticks / 24.0 / denom) if total else 0.0
    avg_hook_us = (hook_ticks / 24.0 / denom) if total else 0.0
    print(f"Latency: infer_sum_ticks={inf_ticks} "
          f"({inf_ticks / 24.0:.1f} us total) avg={_fmt_us(avg_inf_us)}us "
          f"min={h['infer_min_us']}us max={h['infer_max_us']}us")
    print(f"         hook_sum_ticks={hook_ticks} "
          f"({hook_ticks / 24.0:.1f} us total) avg={_fmt_us(avg_hook_us)}us "
          f"min={h['hook_min_us']}us max={h['hook_max_us']}us")
    print(f"         norm_sum_ticks={h['ring']['norm_ticks_sum']} "
          f"({h['ring']['norm_ticks_sum'] / 24.0:.1f} us total)")
    print("Infer us histogram:")
    for label, c in zip(INFER_HIST_LABELS, h["infer_us_hist"]):
        if c:
            print(f"  {label:>10}: {c}")
    print("AF period us histogram:")
    for label, c in zip(AF_HIST_LABELS, h["af_period_us_hist"]):
        if c:
            print(f"  {label:>10}: {c}")

    print("Shoot-mode latency:")
    for m in h["shoot_modes"]:
        n = m["count"]
        ai = (m["infer_ticks_sum"] / 24.0 / n) if n else 0.0
        ah = (m["hook_ticks_sum"] / 24.0 / n) if n else 0.0
        print(f"  {m['name']:>9}: n={n} infer_avg={_fmt_us(ai)}us "
              f"infer_min={m['infer_min_us']}us infer_max={m['infer_max_us']}us "
              f"hook_avg={_fmt_us(ah)}us "
              f"hook_min={m['hook_min_us']}us hook_max={m['hook_max_us']}us "
              f"infer_us_sum={m['infer_us_sum']} hook_us_sum={m['hook_us_sum']}")

    c = h["clean"]
    n = c["cnt"] if c["cnt"] else 1
    print(f"Clean vs Nikon: n={c['cnt']} "
          f"single_MAE={c['single_abs_err_q8_sum'] / n / 256.0:.4f}px "
          f"fused_MAE={c['fused_abs_err_q8_sum'] / n / 256.0:.4f}px")
    print(f"  fused <0.5px={c['fused_lt_0p5px']} <1.0px={c['fused_lt_1p0px']} "
          f"<2.0px={c['fused_lt_2p0px']} "
          f"single_sign_ok={c['single_sign_ok']}/{c['cnt']} "
          f"fused_sign_ok={c['fused_sign_ok']}/{c['cnt']}")
    rc_n = c["raw_c0_cnt"] if c["raw_c0_cnt"] else 1
    fn_n = c["final_cnt"] if c["final_cnt"] else 1
    print(f"  raw_c0_MAE={c['raw_c0_abs_err_sum'] / rc_n:.2f} "
          f"raw_c0_cnt={c['raw_c0_cnt']} "
          f"final_MAE(extra)={c['final_abs_err_sum'] / fn_n:.2f} "
          f"final_cnt={c['final_cnt']}")

    d = h["d3_rescue"]
    agree_rate = (d["nn_agree_lt2px"] / d["nn_checked_with_ref"]
                  if d["nn_checked_with_ref"] else 0.0)
    print(f"D==3 rescue: total={d['total']} empty_gated={d['empty_gated']} "
          f"nonempty={d['nonempty']} nn_highconf={d['nn_highconf']} "
          f"checked_with_ref={d['nn_checked_with_ref']} "
          f"agree_lt2px={d['nn_agree_lt2px']} rate={agree_rate:.3f}")
    b = h["bimodal"]
    print(f"Bimodal: frames={b['frames']} windows={b['windows']} "
          f"nn_tighter_spread={b['nn_tighter_spread']}")
    rb = h["redbox"]
    print(f"All-red-box: frames={rb['frames']} "
          f"nonempty={rb['frames_nonempty']} "
          f"nn_rescued={rb['frames_nn_rescued']}")
    print(f"Ring: head={h['ring']['head']} count={h['ring']['count']} "
          f"seq={h['ring']['seq']} "
          f"dropped_flushing={h['ring']['dropped_flushing']}")
    if h["version"] >= 2:
        a = h["active"]
        print(f"Active: enabled={a['enabled']} frames={a['frames']} "
              f"clean_wins={a['clean_wins']} d3_wins={a['d3_wins']} "
              f"redbox_frames={a['redbox_frames']} "
              f"redbox_wins={a['redbox_wins']} "
              f"deadband_kept={a['deadband_kept']} "
              f"clamped_skip={a['clamped_skip']} "
              f"sparse_redbox={a.get('sparse_redbox_frames', 0)} "
              f"tierbc_redbox={a.get('tierbc_redbox_frames', 0)}")
    if h["version"] >= 3:
        ln = h["lens"]
        pid = ln["profile_id"]
        sig = ",".join(f"0x{v:08x}" for v in ln["root_sig"])
        print(f"Lens: profile_id={pid} "
              f"({LENS_PROFILE_NAMES.get(pid, 'unknown')}) "
              f"model={ln['model']!r} make={ln['make']!r} "
              f"f_num={ln['f_num']:.2f} "
              f"disp_bias_q8={ln['disp_bias_q8']} "
              f"({ln['disp_bias_q8'] / 256.0:+.4f}px) "
              f"detect_flags=0x{ln['detect_flags']:08x} "
              f"mount_prop=0x{ln['mount_prop']:08x} "
              f"root_sig=[{sig}]")
    if h["version"] >= 4:
        ll = h["leadlag"]
        print(f"LeadLag: lead={ll['lead_frames']} "
              f"brake={ll['brake_frames']} damp={ll['damp_frames']}")
    s1 = h.get("s1ey")
    if s1:
        f_open = (f" f_open={s1['f_open_q8'] / 256.0:.2f}"
                  if s1["f_open_q8"] > 0 else "")
        print(f"S1EY (S1-W eye fusion): magic={s1['magic']} "
              f"calls={s1['calls']} applied_eye={s1['applied_eye']} "
              f"applied_head={s1['applied_head']} byp_sp={s1['byp_sp']} "
              f"byp_nobox={s1['byp_nobox']} fb_st={s1['fb_st']} "
              f"fb_inv={s1['fb_inv']} delta_abs_sum={s1['delta_abs_sum']} "
              f"fused_multi={s1['fused_multi']} "
              f"row_shift_mask=0x{s1['row_shift_mask']:02x}"
              f"{s1['row_shift_bits']}{f_open}")
    p23 = h.get("p23")
    if p23:
        print(f"P23P (v4.1): eye_guided={p23['eye_guided_frames']} "
              f"temp_prior={p23['temp_prior_frames']} "
              f"temp_reset={p23['temp_reset_frames']}")
    td3 = h.get("td3")
    if td3:
        def td3_mode_str(m: dict) -> str:
            return (f"d0={m['d0_mode']} cfg={m['cfg_mode']} "
                    f"area={m['area_sel']} subj={m['subj_mode']}")

        def td3_box_str(b: dict) -> str:
            return (f"d0_wh={b['d0_wh']['w']}x{b['d0_wh']['h']} "
                    f"d0_cxy=({b['d0_cxy']['cx']},{b['d0_cxy']['cy']}) "
                    f"cfg=({b['cfg_xy1']['x1']},{b['cfg_xy1']['y1']})-"
                    f"({b['cfg_xy2']['x2']},{b['cfg_xy2']['y2']}) "
                    f"cx_mm=[{b['cx_mm']['min']},{b['cx_mm']['max']}] "
                    f"cy_mm=[{b['cy_mm']['min']},{b['cy_mm']['max']}]")

        print(f"3DPR (3D-Tracking Probe): samples={td3['samples']} "
              f"hits=idle:{td3['idle_hits']}/act:{td3['active_hits']} "
              f"d0_mask=0x{td3['d0_mode_mask']:08x} "
              f"cfg_mask=0x{td3['cfg_mode_mask']:08x} "
              f"area_mask=0x{td3['area_sel_mask']:08x}")
        print(f"  idle: modes({td3_mode_str(td3['idle']['modes'])}) "
              f"{td3_box_str(td3['idle'])}")
        print(f"  act:  modes({td3_mode_str(td3['active']['modes'])}) "
              f"{td3_box_str(td3['active'])}")
    dfd = h.get("dfd")
    if dfd:
        print(f"DFD1 (fallback): micro={dfd['micro_frames']} "
              f"macro={dfd['macro_frames']} converge={dfd['converge_frames']} "
              f"reverse={dfd['reverse_frames']} "
              f"pullback={dfd['peak_pullback_frames']} "
              f"seed={dfd['probe_seed_frames']} vgrad={dfd['vgrad_frames']} "
              f"cooldown={dfd['cooldown_yields']}")
    p = h.get("np2k_ipu")
    if p:
        def names(items: list[str]) -> str:
            return "[" + ",".join(items) + "]"

        last = SUBJ_MODE_NAMES.get(p["last_mode"], f"mode{p['last_mode']}")
        print(f"NP2K/IPU1 Probe: modes_seen={names(p['modes_seen_names'])} "
              f"last_mode={p['last_mode']}({last}) "
              f"h2_ipu_pass={p['h2_ipu_pass']} "
              f"h2_np2k_skip={p['h2_np2k_skip']} "
              f"h2_ipu_modes={names(p['h2_ipu_mode_names'])}")
        print(f"                 h3_ipu_pass={p['h3_ipu_pass']} "
              f"h3_np2k_skip={p['h3_np2k_skip']} "
              f"h3_ipu_modes={names(p['h3_ipu_mode_names'])} "
              f"stock_1f={p['stock_1f']} stock_20={p['stock_20']} "
              f"stock_modes={names(p['stock_np2k_mode_names'])} "
              f"our_1f={p['our_1f']} our_20={p['our_20']}")

    recs = rep["ring_records"]
    if recs:
        print(f"Ring frames ({len(recs)}):")
        idxs = list(range(len(recs))) if len(recs) <= 8 else (
            list(range(4)) + list(range(len(recs) - 4, len(recs))))
        for idx in idxs:
            r = recs[idx]
            fl = r["flags"]
            print(f"  seq={r['seq']:>5} slot={r['slot']:>3} "
                  f"ts={r['ts_24mhz']} infer={r['infer_us']}us "
                  f"hook={r['hook_us']}us af={r['af_period_us']}us "
                  f"sm=0x{r['shoot_mode']:03x} subj={r['af_subject_mode']} "
                  f"K={r['K_lens']} cnt={r['count']} nwin={r['n_win']} "
                  f"nikon_valid={r['n_valid_nikon']} nn_hc={r['n_highconf_nn']} "
                  f"gated={r['n_gated_empty']} "
                  f"nikon_med_q8={r['nikon_med_disp_q8']} "
                  f"nn_med_q8={r['nn_med_disp_q8']} "
                  f"nikon_spread_q8={r['nikon_spread_q8']} "
                  f"nn_spread_q8={r['nn_spread_q8']} "
                  f"pos={r['lens_pos']} tgt={r['lens_tgt']} "
                  f"op={r['drive_op']} "
                  f"vel={r['servo_vel']} "
                  f"flags=0x{fl:02x}"
                  f"{'(B)' if fl & 1 else ''}"
                  f"{'(R)' if fl & 2 else ''}"
                  f"{'(H20)' if fl & 4 else ''}"
                  f"{'(SR)' if fl & 8 else ''}"
                  f"{'(TBC)' if fl & 0x10 else ''}"
                  f"{'(LD)' if fl & 0x20 else ''}"
                  f"{'(BK)' if fl & 0x40 else ''}"
                  f"{'(DP)' if fl & 0x80 else ''}"
                  f"{'(STEP)' if fl & 0x100 else ''}")
            print("    win: " + " ".join(
                f"{w['index']}:m{w['mode']}/D{w['state_D']}"
                f"{'G' if w['gated'] else ''} q{w['nn_qual']} v{w['nn_valid']} "
                f"nk={w['nikon_disp_q4'] if w['nikon_disp_q4'] is not None else 'INV'} "
                f"nn={w['nn_fused_disp_q4']}"
                for w in r["windows"]))
    else:
        print("Ring frames: (none)")


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("file", type=pathlib.Path)
    ap.add_argument("--json", type=pathlib.Path, default=None)
    ns = ap.parse_args(argv[1:])

    raw = ns.file.read_bytes()
    rep = decode(raw)
    print_report(ns.file, rep)
    for e in rep["errors"][:20]:
        print(f"ERROR: {e}")
    if ns.json is not None:
        ns.json.parent.mkdir(parents=True, exist_ok=True)
        ns.json.write_text(json.dumps(rep, indent=2) + "\n",
                           encoding="utf-8")
    ok = rep["ok"]
    print(f"Z8NPDSHD {ns.file.name} {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
