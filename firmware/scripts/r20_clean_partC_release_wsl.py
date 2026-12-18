#!/usr/bin/env python3
"""Phase R19 (04.83.00) Part C: real Z8 RTOS + fresh 8 GiB FAT32 card.

04.83.00 clean-daily: boots `dist-probe-0483-clean-daily/Z_8_0483.bin` on the
real Z8 RTOS image under WSL QEMU 11.1.1 with a fresh 8 GiB virtual FAT32 NVMe
card.  The firmware must leave **ZERO** Z8BR* files on the card while every
live EL1 subsystem (H1 People 0x713 / Bird 0x725, H2 0x1F capture + skip[2]=1
+ UPIN, H3 0x20 capture + skip[3]=1, FUS1 People/Bird, L2 Table[09], 13 hooks,
stock sites and model checks) stays 100% active and bit-identical to C 4.82.

Where earlier releases parsed the card-emitted Z8BRNP2K.BIN, this release reads
the equivalent `c->np2k_dual` control page fields and `z8p_np2k_live_t` DMA
telemetry directly over GDB, and proves the silent-card contract
(`z8br_files == []`, `unexpected == []`, `fsck_exit == 0`, np2k writes == 0).
Only the probe's private control page and its private heap images are injected;
no Nikon image/AF/UI buffer is written.
"""
from __future__ import annotations

import argparse
import binascii
import hashlib
import json
import mmap
import os
import pathlib
import struct
import subprocess
import sys
import time

sys.dont_write_bytecode = True
WSL_TOOLS = pathlib.Path("/root/z8-work/z8-qemu/tools")
sys.path.insert(0, str(WSL_TOOLS))
HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "repos" / "z8-452v3-toolkit" / "toolkit"))

from z8prores.package import Package  # noqa: E402
from r20_clean_pkg import open_package  # noqa: E402
from full_guest import Guest  # noqa: E402
from boot_z8 import boot  # noqa: E402
from stream import run  # noqa: E402
from control import Control  # noqa: E402


class HalfPressControl(Control):
    """Press (and release) the half-shutter once LiveView is ready.

    The stock boot sequence ends with a half-shutter *release* only.  The
    1548 Region-6 AF canvas is committed while the AF box is actually drawn,
    so Part C needs one real press to make Hook #7 publish live telemetry.
    """

    def __init__(self):
        super().__init__(0)
        self._pressed = False

    def publish(self, path, row, ready=False):
        super().publish(path, row, ready=ready)
        if ready and not self._pressed:
            self.queue.put_nowait(('button', 7))
            self._pressed = True
from rom_inputs import attach  # noqa: E402
from control import png_from_ppm  # noqa: E402
import virtual_card  # noqa: E402
import fat32_card as fat32  # noqa: E402

QEMU = pathlib.Path("/root/z8-work/build/qemu-system-aarch64")
RAW = pathlib.Path("/root/z8-work/z8-qemu/.local/liveview.raw")
MANIFEST = ROOT / "dist-probe-0529-s1-eye" / "MANIFEST.json"
LINK_JSON = HERE.parent / "build_rel0512_npd_clean_rescue" / "z8_probe_link.json"
PROBE_VA = 0x40BA0000
PROBE_RESERVE = 0x20000
ALIAS_VA = 0x40BC0000
ALIAS_BYTES = 0x20000
IDENTITY = "05.29.00"
EG_BASE_VA = 0x40160000
RUNTIME_ID_OFF = 0x14EAA90
CONTROL_VA = 0xA101D4000
REGISTRY_VA = 0xA03203E08
CTX_VA = 0xA03B694D8
CTL_L2 = 5816
L2_BUF_PTR = 8
L2_READY = 124
L2_ALLOC_FAIL = 128
L2_COUNT = 132
L2_WRITES = 136
L2_LAST_WRITTEN = 140
L2_TABLE_DONE = 152
L2_BIAS_DONE = 156
L2_LAST_ERROR = 160
L2_PTR_FLAGS = 164
L2_PERIODIC = 240
L2_STATIC_FLAGS = 244
L2_T9_PATCHED = 252
L2_T9_WRITES = 256
L2_HEADER = 0x820
L2_SNAP = 0x4D8
L2_H_STATIC_FLAGS = 0x74
L2_H_TABLE = 0x78
L2_S_TABLE = 0x450
# R2-Adapt private state (appended to z8p_control_t at offset 6224).
B2_OFF = 6224
B2_BYTES = 1960
B2_RESULT_VA = CONTROL_VA + 0x2000
B2_AF_VA = CONTROL_VA + 0x2100
B2_CONT_VA = CONTROL_VA + 0x2200
B2_STACK_TOP = CONTROL_VA + 0x3E00
B2_FILE_BYTES = 28420
B2_FILE_MAGIC = b"Z8BRB2P6"
B2_FILE_VERSION = 6
B2_CLASS_VA = 0xA029D7230
# R2 Bird context / record layout.
BIRD_REC0_OFF = 0x1B38
BIRD_SEQ_OFF = 0x1B2C
BIRD_REC_BYTES = 0x100
B2_CAND_OFF = 0x2200
B2_CAND_REC = 0x830
CAND_CTX_OFF = 0x3000
# Exact R10 z8p_b2_state_t offsets (offsetof, stage_r10/src).
B2_READY = 148
B2_PEOPLE_COUNT = 152
B2_CAND_COUNT = 156
B2_PEOPLE_SEQ = 160
B2_CAND_SEQ = 164
B2_WRITES = 168
B2_LAST_WRITTEN = 172
B2_CLASS_PACK = 176
B2_CLASS_VALID = 176
B2_CLASS_TABLE = 180
B2_LOCK = 240
B2_PEOPLE_USED = 244
B2_IDLE_SKIPPED = 248
B2_CAND_ACTIVE = 256
B2_CAND_DISTINCT = 260
B2_CAND_RECORDS = 264
B2_PEOPLE_MULTI = 268
B2_PEOPLE_VALID = 272
B2_CLASS_READS = 176
B2_CAND26_VA = 1816
B2_CAND26_SEEN = 1824
B2_CAND26_NULL = 1828
B2_CAND26_BAD_PTR = 1832
B2_CAND26_LOCK_BUSY = 1836
B2_CAND26_NO_CAP = 1840
B2_CAND26_CALLS = 1844
B2_CAND26_ACTIVE = 1848
B2_CAND26_SLOTS = 1852
B2_D0_VA = 1856
B2_RESCUES = 1864
B2_OBJ_OK = 1868
B2_OBJ_MULTI = 1872
B2_OBJ_BAD = 1876
B2_P3 = 1880
B2_P0 = 1890
B2_MODE_OVERRIDES = 1900
B2_SCALE_VA = 1904
B2_POOL_VA = 1912
B2_POOL_PACK = 1920
B2_CAL_OK = 1920
B2_DENOM_W = 1920
B2_DENOM_H = 1920
# R14 GV380T live counters (offsetof, z8p_b2_state_t).
B2_GV_MAGIC = 1924
B2_GV_TOTAL = 1928
B2_GV_COLOR = 1932
B2_GV_UNIQUE = 1936
B2_GV_DROPS = 1940
B2_GV_LAST_RGBA = 1944
B2_GV_LAST_LR = 1948
B2_GV_G2 = 1952
B2_REID_BASE = 296
# R8 B2P file R8B1 block.
B2P_R8_MAGIC = 0x83C
B2P_R8_LV_FRAMES = 0x840
B2P_R8_RESCUES = 0x84C
B2P_R8_OBJ_OK = 0x850
B2P_R8_OBJ_BAD = 0x858
B2P_R8_CAL_OK = 0x85C
# R9 zero-blind-spot tail (0x880..0x890).
B2P_R9_BAD_CLS = 0x880
B2P_R9_BAD_POS = 0x884
B2P_R9_BAD_SZ = 0x888
B2P_R9_LAST_BAD_RAW = 0x88C
# R19 compact telemetry block (0x890..0x990), 64 x u32, magic "R19T".
B2P_R19T_MAGIC = 0x890
B2P_R19T_VERSION = 0x894
B2P_R19T_SIZE = 0x898
B2P_R19T_VOTE_CALLS = 0x89C
B2P_R19T_VOTE_N2 = 0x8A0
B2P_R19T_VOTE_SPLITS = 0x8A4
B2P_R19T_VOTE_OVERRIDES = 0x8A8
B2P_R19T_VOTE_MAXN = 0x8AC
B2P_R19T_VOTE_LASTN = 0x8B0
B2P_R19T_VOTE_LAST_T = 0x8B4
B2P_R19T_VOTE_T_MAX = 0x8B8
B2P_R19T_VOTE_PREV = 0x8BC
B2P_R19T_VOTE_PREV_VALID = 0x8C0
B2P_R19T_VOTE_LAST_OUT = 0x8C4
B2P_R19T_VOTE_MAX_SPREAD = 0x8C8
B2P_R19T_VOTE_LAST_SPREAD = 0x8CC
B2P_R19T_VOTE_N2_SUM = 0x8D0
B2P_R19T_VOTE_SHADOW_SPLITS = 0x8D4
B2P_R19T_VOTE_SHADOW_OVERRIDES = 0x8D8
B2P_R19T_VOTE_SHADOW_LAST_OUT = 0x8DC
B2P_R19T_VOTE_SPREAD_HIST = 0x8E0
B2P_R19T_COAST_CALLS = 0x900
B2P_R19T_COAST_HOLDS = 0x904
B2P_R19T_COAST_RELEASES = 0x908
B2P_R19T_COAST_RUN = 0x90C
B2P_R19T_COAST_MIN = 0x910
B2P_R19T_COAST_MAX = 0x914
B2P_R19T_COAST_LAST_RAW = 0x918
B2P_R19T_COAST_LAST_OUT = 0x91C
B2P_R19T_COAST_LAST_T = 0x920
B2P_R19T_VIS_GEAR = 0x924
B2P_R19T_VIS_DB = 0x928
B2P_R19T_VIS_CX = 0x92C
B2P_R19T_VIS_CY = 0x930
B2P_R19T_BIRD_REJECT = 0x934
B2P_R19T_ANIMAL_MODE = 0x938
B2P_R19T_ANIMAL_CLASS2 = 0x93C
B2P_R19T_ANIMAL_GATE = 0x940
B2P_R19T_ANIMAL_WORKER = 0x944
B2P_R19T_ANIMAL_P4 = 0x948
B2P_R19T_ANIMAL_P0 = 0x94C
B2P_R19T_NEON_RUNS = 0x950
B2P_R19T_NEON_LAST_US = 0x954
B2P_R19T_CRC_SKIPS = 0x958
B2P_R19T_ANIMAL_P1_RUNS = 0x95C
B2P_R19T_ANIMAL_WRITE_P1 = 0x960
# R8 L2 header defocus block and LiveView counters.
L2_R8_MAGIC = 0x7DC
L2_R8_WORDS = 0x7E0
L2_R8_VALID = 0x7F4
L2_LV_FRAMES = 0x810
L2_LV_LAST = 0x814
DEFOCUS_VA = 0xA029EA0C0
DEFOCUS_WORDS = 5
R8B1_MAGIC = 0x31423852
GUI_HOOK_VA = 0x4032DE68
GUI_STOCK_WORD = 0xD2957209
T9_VA = 0xA0291FF0C
T9_FIELDS = (0x18, 0x1C, 0x20, 0x24, 0x28, 0x2C, 0x30)
GEAR_X = (96, 72, 56)
GEAR_THR = {96: 4992, 72: 3744, 56: 2912}
T9_ORIG = (4992, 96, 104, 2756, 1836, 96, 104)
# Adaptive idle table after the guard/gear machinery settles at Gear 1 (72).
T9_TUNED = (3744, 72, 104, 2756, 1836, 72, 104)
HOOKS = ((0x40DFF680, "z8_probe_result_trampoline"),
         (0x40DB56E0, "z8_probe_publish_trampoline"),
         (0x403805BC, "z8_probe_spawn_trampoline"),
         (0x40DFF66C, "z8_probe_mode_tap_trampoline"),
         (0x410F2F38, "z8_probe_cand_tap_trampoline"),
         (0x40E1F854, "z8_probe_r19_vote_trampoline"),
         (0x40DFFC78, "z8_probe_r19_err_trampoline"),
         (0x40FE76A8, "z8_probe_h2_trampoline"),
         (0x40FE7E68, "z8_probe_h3_trampoline"),
         (0x40FEBA20, "z8_probe_h1_trampoline"),
         (0x40FEA1E0, "z8_probe_s2_trampoline"),
         (0x40E2C1A4, "z8_probe_npd_trampoline"),
         (0x40E0FCA0, "z8_probe_servo_op3_trampoline"),
         (0x40E15FBC, "z8_probe_s1_trampoline"),
         (0x40E0EB30, "z8_probe_servo_op3_e530_trampoline"),
         (0x40E0F570, "z8_probe_servo_op3_e530_trampoline"))
STOCK_SITES = ((0x40695D28, 0xD29A1608),
               (0x40695D40, 0xD29A1608),
               (0x40217CB4, 0xB8287934),
               (0x40DFBAFC, 0xB900198A),
               (0x40E06CA8, 0xB9005AF9),
               (0x402115F8, 0xB8287934),
               (0x402AD034, 0x794002BB),
               (0x4032DE68, 0xD2957209),
               (0x40FE8CE0, 0xF94116C8),
               (0x40E0E810, 0x710B513F))
MAGIC = 0x5A385035
CTL_VERSION = 3
EXPECTED_SLIM_CRC = 0x084F2EA9
# Exact Run #4 CR1 head box (capture 04), centre-origin.
BOX = (4385, 2605, 276, 258, 923)
# Stage 6D-a3 body-only small bird: P3 empty, P0 400x300 at the same centre.
BODY_BOX = (4000, 2600, 400, 300, 900)
BODY_SEQ = 778
# z8p_control_t offsets (z8_probe.h).
CTL_UI_DET_HITS = 32
CTL_CROPS_DONE = 2936
CTL_CROP_ATTEMPTS = 2940
CTL_CROP_OK = 2944
CTL_CROP_FAIL = 2948
CTL_CROP_NOBOX_SKIPS = 3156
CTL_LATEST_BOX_CV = 3136
CTL_LATEST_BOX_VALID = 3144
CTL_LATEST_BOX_SEQ = 3148
CTL_LATEST_BOX_RESULT = 3160
CTL_AF = 4968
CTL_AF_STATS = CTL_AF + 48
AF_FF_VALID = 4
AF_FF_CV = 8
AF_ST_FRAMES = 0
AF_ST_ACTIVE = 4
AF_ST_APPLIED = 16
AF_ST_PASS = 40
AF_ST_WORKER_RUNS = 8
AF_TRACE = 136
AF_TRACE_HEAD = 128
AF_TRACE_COUNT = 132
AF_TRACE_LAST_CV = 448
AF_PENDING = 472
AF_FILE_WRITES = 464
AF_FILE_OK = 56
TRACE_N = 8
TRACE_SIZE = 52


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def u16(b: bytes, off: int) -> int:
    return struct.unpack_from("<H", b, off)[0]


def i16(b: bytes, off: int) -> int:
    return struct.unpack_from("<h", b, off)[0]


def i32(b: bytes, off: int) -> int:
    return struct.unpack_from("<i", b, off)[0]


def u32(b: bytes, off: int) -> int:
    return struct.unpack_from("<I", b, off)[0]


def i32(b: bytes, off: int) -> int:
    return struct.unpack_from("<i", b, off)[0]


def u64(b: bytes, off: int) -> int:
    return struct.unpack_from("<Q", b, off)[0]


def branch_target(word: int, site: int):
    op = word >> 26
    if op not in (0x05, 0x25):
        return None
    imm = word & 0x03FFFFFF
    if imm & 0x02000000:
        imm -= 0x04000000
    return site + imm * 4


def local_path(p) -> pathlib.Path:
    q = str(p)
    if len(q) >= 3 and q[1] == ":" and q[0].isalpha():
        return pathlib.Path("/mnt/" + q[0].lower() + q[2:].replace("\\", "/"))
    return pathlib.Path(q)


def bench(b: bytes, off: int) -> dict:
    return {
        "bytes": u32(b, off + 0x00),
        "runs": u32(b, off + 0x04),
        "crc32": f"0x{u32(b, off + 0x08):08X}",
        "expected_crc32": f"0x{u32(b, off + 0x0C):08X}",
        "ok": u32(b, off + 0x10),
        "parity": u32(b, off + 0x14),
        "has_bird_logit": u32(b, off + 0x18),
        "eye_x_q8": struct.unpack_from("<i", b, off + 0x1C)[0],
        "eye_y_q8": struct.unpack_from("<i", b, off + 0x20)[0],
        "warmup_ok": u32(b, off + 0x24),
        "ticks": [u64(b, off + 0x28 + 8 * i) for i in range(10)],
    }


def parse_trace(b: bytes) -> list[dict]:
    out = []
    for i in range(TRACE_N):
        e = b[i * TRACE_SIZE:(i + 1) * TRACE_SIZE]
        out.append({
            "slot": i, "result_seq": u32(e, 0), "applied": u32(e, 4),
            "pre": [u16(e, 8), u16(e, 10)], "post": [u16(e, 12), u16(e, 14)],
            "head": [u16(e, 16), u16(e, 18)],
            "d2": [u16(e, 20), u16(e, 22), u16(e, 24), u16(e, 26)],
            "r": [u16(e, 28), u16(e, 30), u16(e, 32), u16(e, 34)],
            "bird_logit": i32(e, 36), "vis_logit": i32(e, 40),
            "infer_us": u32(e, 44), "flags": u32(e, 48),
        })
    return out


def control_dict(b: bytes) -> dict:
    af = b[CTL_AF:CTL_AF + 0x300]
    b2 = b[B2_OFF:B2_OFF + B2_BYTES]
    return {
        "magic": f"0x{u32(b, 0):08X}",
        "version": u32(b, 4),
        "result_calls": u32(b, 12),
        "bird_slot_hits": u64(b, 16),
        "publish_calls": u64(b, 24),
        "ui_det_hits": u64(b, 32),
        "spawn_calls": u64(b, 40),
        "worker_task": f"0x{u64(b, 48):X}",
        "worker_id": u64(b, 56),
        "worker_alive": u32(b, 64),
        "spawn_fail": u32(b, 68),
        "files_ok": u32(b, 72),
        "files_fail": u32(b, 76),
        "dumps": u32(b, 80),
        "ring_seq": u64(b, 120),
        "ring_head": u32(b, 128),
        "ring_count": u32(b, 132),
        "cntfrq": u64(b, 136),
        "current_el": u32(b, 144),
        "cpacr_el1": f"0x{u64(b, 152):X}",
        "mpidr_el1": f"0x{u64(b, 160):X}",
        "bench_570": bench(b, 168),
        "bench_slim": bench(b, 288),
        "boot_ok": u32(b, 408),
        "last_error": u32(b, 412),
        "ipu_120_ptr": f"0x{u64(b, 416):X}",
        "ipu_1a0_ptr": f"0x{u64(b, 424):X}",
        "ipu_preview_valid": [u32(b, 432), u32(b, 436)],
        "pub_sp": f"0x{u64(b, 968):X}",
        "pub_daif": f"0x{u64(b, 976):X}",
        "pub_lr": f"0x{u64(b, 984):X}",
        "first_publish_cv": u64(b, 992),
        "spawn_trigger_publish": u32(b, 1000),
        "publish_ctx_calls": u32(b, 1004),
        "midr_el1": f"0x{u64(b, 1008):X}",
        "id_aa64isar0_el1": f"0x{u64(b, 1016):X}",
        "id_aa64pfr0_el1": f"0x{u64(b, 1024):X}",
        "sctlr_el1": f"0x{u64(b, 1032):X}",
        "sctlr_a_bit": (u64(b, 1032) >> 1) & 1,
        "id_aa64isar0_dp": (u64(b, 1016) >> 44) & 0xF,
        "last_result_ptr": f"0x{u64(b, 1040):X}",
        "last_state_ptr": f"0x{u64(b, 1048):X}",
        "result_live_hits": u64(b, 1056),
        "live_result_valid": u32(b, 1104),
        "ring_zero_result": u32(b, 1124),
        "crops_done": u32(b, CTL_CROPS_DONE),
        "crop_attempts": u32(b, CTL_CROP_ATTEMPTS),
        "crop_ok": u32(b, CTL_CROP_OK),
        "crop_fail": u32(b, CTL_CROP_FAIL),
        "crop_nobox_skips": u32(b, CTL_CROP_NOBOX_SKIPS),
        "latest_box_cv": u64(b, CTL_LATEST_BOX_CV),
        "latest_box_valid": u32(b, CTL_LATEST_BOX_VALID),
        "latest_box_seq": u32(b, CTL_LATEST_BOX_SEQ),
        "af_ff_valid": u32(af, AF_FF_VALID),
        "af_ff_cv": u64(af, AF_FF_CV),
        "af_frames_seen": u32(af, 48 + AF_ST_FRAMES),
        "af_active_frames": u32(af, 48 + AF_ST_ACTIVE),
        "af_applied_frames": u32(af, 48 + AF_ST_APPLIED),
        "af_pass_through": u32(af, 48 + AF_ST_PASS),
        "af_trace_head": u32(af, AF_TRACE_HEAD),
        "af_trace_count": u32(af, AF_TRACE_COUNT),
        "af_trace_last_cv": u64(af, AF_TRACE_LAST_CV),
        "af_pending_valid": u32(af, AF_PENDING),
        "af_file_writes": u32(b, CTL_AF + AF_FILE_WRITES),
        "af_file_ok": u32(af, 48 + AF_FILE_OK),
        "af_veto_seq": u32(af, 520),
        "af_veto_valid": u32(af, 524),
        "af_veto_cv": u64(af, 528),
        "af_veto_margin": i32(af, 544),
        "af_veto_streak": u32(af, 552),
        "af_veto_runs": u32(af, 560),
        "af_veto_triggered": u32(af, 564),
        "af_veto_applied": u32(af, 568),
        "af_slim_cpu": af[572],
        "af_veto_cpu": af[573],
        "af_veto_worker_alive": u32(af, 576),
        "af_veto_last_us": u32(af, 580),
        "latest_box_seqlock": u32(b, 5664),
        "slim_smp_spawned": u32(b, 5668),
        "slim_alive": u32(b, 5672),
        "slim_task_id": u32(b, 5676),
        "slim_hb_cv": u64(b, 5704),
        "slim_heartbeat": u32(b, 5712),
        "slim_mpidr": f"0x{u64(b, 5720):X}",
        "veto_smp_spawned": u32(b, 5728),
        "veto_task_id": u32(b, 5732),
        "veto_hb_cv": u64(b, 5792),
        "veto_heartbeat": u32(b, 5800),
        "veto_mpidr": f"0x{u64(b, 5808):X}",
        # 04.53.01 P0 Auto-Sleep / standby state (r16 slot at 5560).
        "p0_lv_active_cv": u64(b, 5560),
        "p0_epoch": u32(b, 5568),
        "p0_lv_on": u32(b, 5572),
        "p0_standby": u32(b, 5576),
        "p0_spawn_guard": u32(b, 5580),
        "p0_veto_guard": u32(b, 5584),
        "p0_warm_false": u32(b, 5592),
        "p0_warm_real": u32(b, 5596),
        "p0_dup_spawn": u32(b, 5600),
        "p0_standby_entries": u32(b, 5604),
        "p0_lv_gate_skips": u32(b, 5608),
        "l2_buf_ptr": f"0x{u64(b, CTL_L2 + L2_BUF_PTR):X}",
        "l2_ready": u32(b, CTL_L2 + L2_READY),
        "l2_alloc_fail": u32(b, CTL_L2 + L2_ALLOC_FAIL),
        "l2_count": u32(b, CTL_L2 + L2_COUNT),
        "l2_writes": u32(b, CTL_L2 + L2_WRITES),
        "l2_last_written_count": u32(b, CTL_L2 + L2_LAST_WRITTEN),
        "l2_table_done": u32(b, CTL_L2 + L2_TABLE_DONE),
        "l2_bias_done": u32(b, CTL_L2 + L2_BIAS_DONE),
        "l2_last_error": u32(b, CTL_L2 + L2_LAST_ERROR),
        "l2_ptr_flags": f"0x{u32(b, CTL_L2 + L2_PTR_FLAGS):04X}",
        "l2_periodic": u32(b, CTL_L2 + L2_PERIODIC),
        "l2_static_flags": u32(b, CTL_L2 + L2_STATIC_FLAGS),
        "l2_t9_patched": u32(b, CTL_L2 + L2_T9_PATCHED),
        "l2_t9_writes": u32(b, CTL_L2 + L2_T9_WRITES),
        "b2_ready": u32(b2, B2_READY),
        "b2_cap_ptr": f"0x{u64(b2, 8):X}",
        "b2_file_ptr": f"0x{u64(b2, 16):X}",
        # R9 reclaimed the dead R8 cap_bytes/file_bytes fields in place:
        # offset 0/4 are cand26_bad_cls/pos and 144/148 are bad_sz/raw in R10.
        "b2_cand26_bad_cls": u32(b2, 0),
        "b2_cand26_bad_pos": u32(b2, 4),
        "b2_cand26_bad_sz": u32(b2, 144),
        "b2_cand26_last_bad_raw": u32(b2, 148),
        "b2_people_calls": u32(b2, 80),
        "b2_cand_calls": u32(b2, 84),
        "b2_people_nz": u32(b2, 88),
        "b2_people_count": u32(b2, B2_PEOPLE_COUNT),
        "b2_cand_count": u32(b2, B2_CAND_COUNT),
        "b2_people_seq": u32(b2, B2_PEOPLE_SEQ),
        "b2_cand_seq": u32(b2, B2_CAND_SEQ),
        "b2_writes": u32(b2, B2_WRITES),
        "b2_last_written_total": u32(b2, B2_LAST_WRITTEN),
        "b2_class_valid": u32(b2, B2_CLASS_PACK) & 1,
        "b2_class_table": [u32(b2, B2_CLASS_TABLE + 4 * i)
                           for i in range(15)],
        "b2_mode_counts": [u32(b2, 104 + 4 * i) for i in range(8)],
        "b2_people_used": u32(b2, B2_PEOPLE_USED),
        "b2_idle_skipped": u64(b2, B2_IDLE_SKIPPED),
        "b2_cand_hook_va": 0,
        "b2_cand_active": u32(b2, B2_CAND_ACTIVE),
        "b2_cand_distinct": u32(b2, B2_CAND_DISTINCT),
        "b2_cand_records": u32(b2, B2_CAND_RECORDS),
        "b2_people_multi": u32(b2, B2_PEOPLE_MULTI),
        "b2_people_valid": u32(b2, B2_PEOPLE_VALID),
        "b2_class_reads": u32(b2, B2_CLASS_PACK) >> 1,
        "b2_cand26_seen": u32(b2, B2_CAND26_SEEN),
        "b2_cand26_null": u32(b2, B2_CAND26_NULL),
        "b2_cand26_bad_ptr": u32(b2, B2_CAND26_BAD_PTR),
        "b2_cand26_lock_busy": u32(b2, B2_CAND26_LOCK_BUSY),
        "b2_cand26_no_cap": u32(b2, B2_CAND26_NO_CAP),
        "b2_cand26_calls": u32(b2, B2_CAND26_CALLS),
        "b2_cand26_active": u32(b2, B2_CAND26_ACTIVE),
        "b2_cand26_slots": u32(b2, B2_CAND26_SLOTS),
        "b2_cand26_raw_va": f"0x{u64(b2, B2_CAND26_VA):X}",
        "b2_rescues": u32(b2, B2_RESCUES),
        "b2_obj_ok": u32(b2, B2_OBJ_OK),
        "b2_obj_multi": u32(b2, B2_OBJ_MULTI),
        "b2_obj_bad": u32(b2, B2_OBJ_BAD),
        "b2_mode_overrides": u32(b2, B2_MODE_OVERRIDES),
        "b2_pool_cal_ok": u32(b2, B2_POOL_PACK) & 1,
        "b2_pool_va": f"0x{u64(b2, B2_POOL_VA):X}",
        "b2_denom_w": (u32(b2, B2_POOL_PACK) >> 1) & 0x7FFF,
        "b2_denom_h": (u32(b2, B2_POOL_PACK) >> 16) & 0xFFFF,
        "b2_gv_magic": u32(b2, B2_GV_MAGIC),
        "b2_gv_total": u32(b2, B2_GV_TOTAL),
        "b2_gv_color": u32(b2, B2_GV_COLOR),
        "b2_gv_unique": u32(b2, B2_GV_UNIQUE),
        "b2_gv_drops": u32(b2, B2_GV_DROPS),
        "b2_gv_last_rgba": u32(b2, B2_GV_LAST_RGBA),
        "b2_gv_last_lr": u32(b2, B2_GV_LAST_LR),
        "b2_gv_g2": u32(b2, B2_GV_G2),
        "r6_theme_af_color": u32(b, 0x1FF8),
        "r6_theme_reserved": u32(b, 0x1FFC),
        "af_trace": parse_trace(af[AF_TRACE:AF_TRACE + TRACE_N * TRACE_SIZE]),
    }


def parse_task_block(b: bytes) -> dict:
    return {
        "id": u32(b, 0),
        "entry": f"0x{u64(b, 8):X}",
        "prio_stack_pack": f"0x{u64(b, 16):X}",
        "stack_bytes": u64(b, 16) >> 32,
        "params0": u32(b, 24),
        "name": b[28:36].decode("ascii", "replace").rstrip("\0"),
        "state0": u32(b, 48),
        "start_arg": f"0x{u64(b, 40):X}",
    }


def qtest_write_bytes(g, va: int, data: bytes):
    """Write a private RW-alias buffer through qtest in 32-bit words."""
    pad = (-len(data)) & 3
    blob = data + bytes(pad)
    for off in range(0, len(blob), 4):
        g.wr(va + off, int.from_bytes(blob[off:off + 4], "little"))


def gdb_reg_hex(g, index: int) -> str:
    return g.rsp(f"p{index:x}", expect_ok=False)


def call_guest_hook(g, hook_va: int, x0: int, x1: int):
    """Call a probe function on pinned CPU0 (thread:01) and return cleanly.

    All x0..x30, PC and CPSR of CPU0 are saved through the GDB stub, DAIF is
    masked during the call, and LR points at PROBE_VA (z8_probe_entry, an
    unused 4-byte stub never executed by any RTOS thread) so CPU1/2/3 can
    never collide on the hardware breakpoint.
    """
    bp_va = PROBE_VA
    g.rsp("Hg1")
    saved = {i: gdb_reg_hex(g, i) for i in range(31)}
    saved_pc_hex = gdb_reg_hex(g, 32)
    saved_cpsr_hex = gdb_reg_hex(g, 33)
    saved_pc = int.from_bytes(bytes.fromhex(saved_pc_hex), "little")
    if saved_pc == 0:
        raise RuntimeError("GDB saved PC is zero")
    removed = False
    try:
        g.rsp(f"Z1,{bp_va:x},4")
        g.rsp(f"P0={x0.to_bytes(8, 'little').hex()}")
        g.rsp(f"P1={x1.to_bytes(8, 'little').hex()}")
        g.rsp(f"P1e={bp_va.to_bytes(8, 'little').hex()}")
        cpsr = int.from_bytes(bytes.fromhex(saved_cpsr_hex), "little")
        g.rsp(f"P21={(cpsr | 0x3C0).to_bytes(8, 'little').hex()}")
        g.rsp(f"P20={hook_va.to_bytes(8, 'little').hex()}")
        stop = g.rsp("c", expect_ok=False, accept_stop=True)
        if not (stop.startswith("T") or stop.startswith("S")):
            raise RuntimeError(f"hook call did not stop at breakpoint: {stop!r}")
        g.rsp(f"z1,{bp_va:x},4")
        removed = True
        g.rsp("Hg1")
        pc_now = int.from_bytes(bytes.fromhex(gdb_reg_hex(g, 32)), "little")
        if pc_now != bp_va:
            raise RuntimeError(
                f"hook returned to {pc_now:#x}, expected {bp_va:#x} (stop={stop!r})")
        return stop
    finally:
        if not removed:
            try:
                g.rsp(f"z1,{bp_va:x},4")
            except Exception:
                pass
        g.rsp("Hg1")
        for index, value in saved.items():
            g.rsp(f"P{index:x}={value}")
        g.rsp(f"P20={saved_pc_hex}")
        g.rsp(f"P21={saved_cpsr_hex}")


def call_guest_ret(g, fn_va: int, x0: int = 0, x1: int = 0) -> int:
    """Call a tiny leaf function on pinned CPU0 (thread:01) and return x0."""
    bp_va = PROBE_VA
    g.rsp("Hg1")
    saved = {i: gdb_reg_hex(g, i) for i in range(31)}
    saved_pc_hex = gdb_reg_hex(g, 32)
    saved_cpsr_hex = gdb_reg_hex(g, 33)
    saved_pc = int.from_bytes(bytes.fromhex(saved_pc_hex), "little")
    if saved_pc == 0:
        raise RuntimeError("GDB saved PC is zero")
    removed = False
    try:
        g.rsp(f"Z1,{bp_va:x},4")
        g.rsp(f"P0={x0.to_bytes(8, 'little').hex()}")
        g.rsp(f"P1={x1.to_bytes(8, 'little').hex()}")
        g.rsp(f"P1e={bp_va.to_bytes(8, 'little').hex()}")
        cpsr = int.from_bytes(bytes.fromhex(saved_cpsr_hex), "little")
        g.rsp(f"P21={(cpsr | 0x3C0).to_bytes(8, 'little').hex()}")
        g.rsp(f"P20={fn_va.to_bytes(8, 'little').hex()}")
        stop = g.rsp("c", expect_ok=False, accept_stop=True)
        if not (stop.startswith("T") or stop.startswith("S")):
            raise RuntimeError(f"leaf call did not stop: {stop!r}")
        g.rsp(f"z1,{bp_va:x},4")
        removed = True
        g.rsp("Hg1")
        pc_now = int.from_bytes(bytes.fromhex(gdb_reg_hex(g, 32)), "little")
        if pc_now != bp_va:
            raise RuntimeError(
                f"leaf returned to {pc_now:#x}, expected {bp_va:#x} (stop={stop!r})")
        raw = bytes.fromhex(gdb_reg_hex(g, 0))
        return int.from_bytes(raw, "little")
    finally:
        if not removed:
            try:
                g.rsp(f"z1,{bp_va:x},4")
            except Exception:
                pass
        g.rsp("Hg1")
        for index, value in saved.items():
            g.rsp(f"P{index:x}={value}")
        g.rsp(f"P20={saved_pc_hex}")
        g.rsp(f"P21={saved_cpsr_hex}")


def call_guest_ret_args(g, fn_va: int, args) -> int:
    """Call a short function on pinned CPU0 (thread:01) with x0..x3 preset."""
    bp_va = PROBE_VA
    g.rsp("Hg1")
    saved = {i: gdb_reg_hex(g, i) for i in range(31)}
    saved_pc_hex = gdb_reg_hex(g, 32)
    saved_cpsr_hex = gdb_reg_hex(g, 33)
    saved_pc = int.from_bytes(bytes.fromhex(saved_pc_hex), "little")
    if saved_pc == 0:
        raise RuntimeError("GDB saved PC is zero")
    removed = False
    try:
        g.rsp(f"Z1,{bp_va:x},4")
        for i, value in enumerate(args[:4]):
            g.rsp(f"P{i}={int(value).to_bytes(8, 'little').hex()}")
        g.rsp(f"P1e={bp_va.to_bytes(8, 'little').hex()}")
        cpsr = int.from_bytes(bytes.fromhex(saved_cpsr_hex), "little")
        g.rsp(f"P21={(cpsr | 0x3C0).to_bytes(8, 'little').hex()}")
        g.rsp(f"P20={fn_va.to_bytes(8, 'little').hex()}")
        stop = g.rsp("c", expect_ok=False, accept_stop=True)
        if not (stop.startswith("T") or stop.startswith("S")):
            raise RuntimeError(f"leaf call did not stop: {stop!r}")
        g.rsp(f"z1,{bp_va:x},4")
        removed = True
        g.rsp("Hg1")
        pc_now = int.from_bytes(bytes.fromhex(gdb_reg_hex(g, 32)), "little")
        if pc_now != bp_va:
            raise RuntimeError(
                f"leaf returned to {pc_now:#x}, expected {bp_va:#x} (stop={stop!r})")
        raw = bytes.fromhex(gdb_reg_hex(g, 0))
        return int.from_bytes(raw, "little")
    finally:
        if not removed:
            try:
                g.rsp(f"z1,{bp_va:x},4")
            except Exception:
                pass
        g.rsp("Hg1")
        for index, value in saved.items():
            g.rsp(f"P{index:x}={value}")
        g.rsp(f"P20={saved_pc_hex}")
        g.rsp(f"P21={saved_cpsr_hex}")


def wr64(g, va: int, value: int):
    g.wr(va, value & 0xFFFFFFFF)
    g.wr(va + 4, (value >> 32) & 0xFFFFFFFF)


def make_b2_people(mode: int) -> bytes:
    img = bytearray(0x110)
    struct.pack_into("<III", img, 0x00, mode, 700 + mode, 0x00010101)
    rec = 0x10
    struct.pack_into("<I", img, rec + 0x04, 1)
    struct.pack_into("<I", img, rec + 0x08, 1)
    struct.pack_into("<I", img, rec + 0x10, 2)
    struct.pack_into("<I", img, rec + 0x14, 1)
    struct.pack_into("<I", img, rec + 0x18, 1)
    struct.pack_into("<I", img, rec + 0x1C, 897)
    if mode == 0:
        parts = {2: (220, 120, 24, 12, 0x2A0),
                 3: (130, 150, 23, 13, 0x381),
                 4: (260, 124, 24, 12, 0x2A1)}
    else:
        parts = {0: (400, 260, 40, 30, 0x321)}
    for idx, (cx, cy, w, h, score) in parts.items():
        p = rec + 0x20 + idx * 0x14
        struct.pack_into("<IHHHHH", img, p, idx + 1, cx, cy, w, h, score)
    return bytes(img)


def make_b2_container(active: int) -> bytes:
    """R8 26-slot cand26 array: slot header at +0x20, state +0x14, status +0x34.

    The first twelve bytes of each 0x50 slot header are live int8_t sub-pool
    indices (P0=+6, P1=+7, P3=+10, P4=+11); -1 means absent.
    """
    buf = bytearray(0x850)
    for i in range(26):
        p = 0x20 + i * 0x50
        for off in (6, 7, 10, 11):
            struct.pack_into("<b", buf, p + off, -1)
    for i in range(active):
        p = 0x20 + i * 0x50
        for off in (6, 7, 10, 11):
            struct.pack_into("<b", buf, p + off, 5 + i)
        struct.pack_into("<I", buf, p + 0x14, 2)     # state rule
        struct.pack_into("<I", buf, p + 0x34, 2)     # status rule
    return bytes(buf)


def make_r2_bird_ctx(variant: int = 0):
    """Private Bird post-processor context records (R2/R3 fixture)."""
    recs = bytearray(0x800)
    for i in range(3):
        r = i * BIRD_REC_BYTES
        struct.pack_into("<I", recs, r + 0x10, 7 if i == 2 else 2)
        struct.pack_into("<I", recs, r + 0x14, 1)
        struct.pack_into("<I", recs, r + 0x18, 1)
        struct.pack_into("<I", recs, r + 0x1C, 800 + i)
        p3 = r + 0x20 + 3 * 0x14
        struct.pack_into("<IHHHHHHH", recs, p3, 0x381,
                         500 + 140 * i + variant * 3, 200 + i,
                         80, 60, 800 + i, 0, 0)
    return bytes(recs), 0x1234


def call_hook_site(g, hook_va: int, resume_va: int, regs: dict, sp: int):
    """Execute a real hook body on pinned CPU0 (thread:01) and stop at resume."""
    g.rsp("Hg1")
    saved = {i: gdb_reg_hex(g, i) for i in range(31)}
    saved_sp = gdb_reg_hex(g, 31)
    saved_pc_hex = gdb_reg_hex(g, 32)
    saved_cpsr_hex = gdb_reg_hex(g, 33)
    removed = False
    try:
        g.rsp(f"Z1,{resume_va:x},4")
        for index, value in regs.items():
            g.rsp(f"P{index:x}=" +
                  (value & 0xFFFFFFFFFFFFFFFF).to_bytes(8, "little").hex())
        g.rsp(f"P1f={sp.to_bytes(8, 'little').hex()}")
        cpsr = int.from_bytes(bytes.fromhex(saved_cpsr_hex), "little")
        g.rsp(f"P21={(cpsr | 0x3C0).to_bytes(8, 'little').hex()}")
        g.rsp(f"P20={hook_va.to_bytes(8, 'little').hex()}")
        stop = g.rsp("c", expect_ok=False, accept_stop=True)
        if not (stop.startswith("T") or stop.startswith("S")):
            raise RuntimeError(f"hook {hook_va:#x} did not stop: {stop!r}")
        g.rsp(f"z1,{resume_va:x},4")
        removed = True
        g.rsp("Hg1")
        pc = int.from_bytes(bytes.fromhex(gdb_reg_hex(g, 32)), "little")
        if pc != resume_va:
            raise RuntimeError(
                f"hook stopped at {pc:#x}, expected {resume_va:#x} (stop={stop!r})")
        observed = {i: int.from_bytes(bytes.fromhex(gdb_reg_hex(g, i)),
                                      "little") for i in range(31)}
        return {"stop": stop, "pc": hex(pc), "regs": observed}
    finally:
        if not removed:
            try:
                g.rsp(f"z1,{resume_va:x},4")
            except Exception:
                pass
        g.rsp("Hg1")
        for index, value in saved.items():
            g.rsp(f"P{index:x}={value}")
        g.rsp(f"P1f={saved_sp}")
        g.rsp(f"P20={saved_pc_hex}")
        g.rsp(f"P21={saved_cpsr_hex}")


NP2K_CTX_VA = 0xA03BD1DE8
NP2K_STREAM_VA = 0xA03BD4340
NP2K_DSPS_A_VA = 0xA02E7FA00
NP2K_DSPS_B_VA = 0xA02C925A0
NP2K_DMA_VA = 0xA101D8000

# 04.68 ELF3 post-process calibration tables (guest VAs = EG + eg_offset).
ELF3_TABLE_SPECS = (
    ("ANI ClassEffectiveTh_Table", 0x01A72EE8,
     struct.pack("<10H", *([240] * 10))),
    ("ANI ClassReferenceTh_Table", 0x01A72EFC,
     struct.pack("<10H", *([180] * 10))),
    ("ANI Threshold_Table", 0x01A72F10, struct.pack("<3f", 0.18, 0.24, 0.70)),
    ("ANI CvIndex_Table", 0x01A7EA9C, bytes((
        0x00, 0x00, 0x00, 0x01, 0x00, 0x02, 0x01, 0x03,
        0x12, 0x03, 0x01, 0x04, 0x01, 0x05, 0x01, 0x06,
        0x01, 0x07, 0x01, 0x08, 0x01, 0x09, 0x12, 0x09))),
    ("VEH ClassEffectiveTh_Table", 0x01A7EAC8,
     struct.pack("<8H", 340, 340, 340, 340, 340, 340, 480, 340)),
    ("VEH ClassReferenceTh_Table", 0x01A7EAD8,
     struct.pack("<8H", *([240] * 8))),
    ("VEH Threshold_Table", 0x01A7EAE8, struct.pack("<3f", 0.26, 0.34, 0.70)),
)
ELF3_CV_SPECS = (
    ("ANI Cv_Table", 0x01A72F1C, 12),
    ("VEH Cv_Table", 0x01A7EAF4, 32),
)
ELF3_UNTOUCHED_SPECS = (
    ("ANI AnchorBox_Table", 0x01A72ED4,
     bytes.fromhex("070007003c003c00a0008c00c800c800")),
    ("VEH AnchorBox_Table", 0x01A7EAB4,
     bytes.fromhex("0b000b00230023005a005a00af00af00")),
    ("VEH CvIndex_Table", 0x01A9DEF4, bytes.fromhex(
        "0000010012001300000101011201130100020102120213020003010312031303"
        "0004010412041304000501051205130500060106120613060007010712071307")),
)


def elf3_observe(g) -> dict:
    """Read every patched ELF3 table from the live EL8 guest image."""
    obs = {"tables": {}, "cv_identity": {}}
    ok = True
    for name, off, want in ELF3_TABLE_SPECS:
        got = g.read_bytes(EG_BASE_VA + off, len(want))
        good = got == want
        obs["tables"][name] = {"eg_offset": hex(off), "bytes": len(want),
                               "ok": good}
        ok = ok and good
    for name, off, rows in ELF3_CV_SPECS:
        data = g.read_bytes(EG_BASE_VA + off, rows * 4000)
        vals = struct.unpack("<%df" % (rows * 1000), data)
        rowok = True
        for r in range(rows):
            row = vals[r * 1000:(r + 1) * 1000]
            if row[0] != 0.0 or abs(row[999] - 0.999) > 1e-6:
                rowok = False
                break
            if any(row[i] > row[i + 1] for i in range(999)):
                rowok = False
                break
        obs["cv_identity"][name] = {"eg_offset": hex(off), "rows": rows,
                                    "ok": rowok}
        ok = ok and rowok
    for name, off, stock in ELF3_UNTOUCHED_SPECS:
        got = g.read_bytes(EG_BASE_VA + off, len(stock))
        good = got == stock
        obs["tables"][name] = {"eg_offset": hex(off), "bytes": len(stock),
                               "ok": good}
        ok = ok and good
    obs["ok"] = ok
    return obs



def inject_np2k_dual(g, symbols: dict, read_cv_va: int):
    """Exercise the real linked 04.68 H1/H2/H3 trampolines on live -smp 4 EL1.

    Uses strictly private DDR scratch (0xA101CC000..0xA101D3FFF) for ctx/x21/
    frame/cfg/desc/boxes and saves+restores any live 0xA03BD1DE8 slots touched
    so the running Nikon Z8 RTOS is 100% undisturbed when QEMU resumes.
    """
    arena = 0xA101CC000  # 32 KiB unused dump-ring RW DDR alias in release mode
    frame_va = arena + 0x0000   # 0x0000..0x0FFF
    cfg_va = arena + 0x1000     # 0x1000..0x3FFF (cfg+0x2C94 = 0x3C94)
    desc1f_va = arena + 0x4000
    box1f_va = arena + 0x4100
    desc20_va = arena + 0x4300
    box20_va = arena + 0x4400
    ctx_va = arena + 0x4800     # private mock ctx (never overwrites live 0xA029463B8!)
    x21_va = arena + 0x4900     # private mock x21 (0x4900+0x1D54 = 0x6654 < 0x8000!)
    np2k = NP2K_CTX_VA

    # Zero private np2k_dual state in control page (offset 0x1A0, size 0x2C8) and DMA state
    qtest_write_bytes(g, CONTROL_VA + 0x1A0, bytes(0x2C8))
    qtest_write_bytes(g, NP2K_DMA_VA + 0x7800, bytes(0x100))
    # 04.80/04.81: clear the appended H1/H13 latency-pressure + deferred d0_0
    # relay tail of the live state (s1_dt_cv at live+0x6C0 .. up_d0_relays end
    # at 0x6F0) so the EL1 H1/H2/H3 probes start from a calm, deterministic
    # zero-pressure state; all 04.79 live fusion/prototype state is untouched.
    qtest_write_bytes(g, NP2K_DMA_VA + 0x7900 + 0x6C0, bytes(0x30))

    # Save live Nikon 0xA03BD1DE8 slots we temporarily populate for H1/H2/H3
    saved_np2k = {}
    for off, n in ((0x000, 8), (0x3F0, 4), (0x410, 8), (0x5B8, 4), (0x5D8, 8)):
        saved_np2k[off] = g.read_bytes(np2k + off, n)
    diag = {}

    try:
        # Populate np2k header + read-only stock IPU thresholds
        qtest_write_bytes(g, np2k + 0x000, struct.pack("<Q", 0x0E19421800))
        qtest_write_bytes(g, np2k + 0x598,
                          struct.pack("<10H", *(801 + i for i in range(10))))
        qtest_write_bytes(g, np2k + 0x760,
                          struct.pack("<8H", *(900 + i for i in range(8))))

        # Private x21 flags (+5576 booted=1, +0x1D50 pend=0) and 384x256 stream
        qtest_write_bytes(g, x21_va + 5576, b"\x01")
        qtest_write_bytes(g, x21_va + 0x1D50, b"\x00")
        slot = NP2K_STREAM_VA + 2 * 0x1A0 + 0x120
        qtest_write_bytes(g, slot + 0x36, struct.pack("<HH", 384, 256))

        # Pointer chain: ctx+0x58 -> frame, *(frame+0x9E0) -> cfg, cfg+0x2C94 -> mode
        qtest_write_bytes(g, ctx_va + 0x58, struct.pack("<Q", frame_va))
        qtest_write_bytes(g, frame_va + 0x9E0, struct.pack("<Q", cfg_va))

        # H1 Test 1: People mode (mode=2, stock mask 0x703) -> ORs 0x10 => 0x713
        qtest_write_bytes(g, cfg_va + 0x2C94, struct.pack("<I", 2))
        qtest_write_bytes(g, ctx_va + 0x28, struct.pack("<I", 0x703))
        r_h1_ppl = call_hook_site(g, 0x40FEBA20, 0x40FEBA24,
                                  {19: ctx_va, 21: x21_va}, B2_STACK_TOP)
        mask_ppl = u32(g.read_bytes(ctx_va + 0x28, 4), 0)

        # H1 Test 2: Bird mode (mode=5, stock mask 0x721) -> ORs 0x04 => 0x725
        qtest_write_bytes(g, cfg_va + 0x2C94, struct.pack("<I", 5))
        qtest_write_bytes(g, ctx_va + 0x28, struct.pack("<I", 0x721))
        r_h1_bird = call_hook_site(g, 0x40FEBA20, 0x40FEBA24,
                                   {19: ctx_va, 21: x21_va}, B2_STACK_TOP)
        mask_bird = u32(g.read_bytes(ctx_va + 0x28, 4), 0)

        # Seed ELF3 12-byte box arrays for H2 (3 People boxes) and H3 (2 Bird boxes)
        b1f = bytearray()
        for i in range(3):
            b1f += struct.pack("<HHHHHh", 100 + 10 * i, 80 + 5 * i, 24, 20, 910 + i, i)
        qtest_write_bytes(g, box1f_va, bytes(b1f))
        qtest_write_bytes(g, desc1f_va, struct.pack("<H6xQ", 3, box1f_va))
        qtest_write_bytes(g, np2k + 0x410, struct.pack("<Q", desc1f_va))

        b20 = bytearray()
        for i in range(2):
            b20 += struct.pack("<HHHHHh", 180 + 15 * i, 120 + 6 * i, 40, 32, 880 + i, 7 if i == 1 else 0)
        qtest_write_bytes(g, box20_va, bytes(b20))
        qtest_write_bytes(g, desc20_va, struct.pack("<H6xQ", 2, box20_va))
        qtest_write_bytes(g, np2k + 0x5D8, struct.pack("<Q", desc20_va))

        # H2 Test 1: is_np2k==0 (IPU 744) MUST leave desc1f count untouched (3)
        qtest_write_bytes(g, np2k + 0x3F0, struct.pack("<I", 0))
        call_hook_site(g, 0x40FE76A8, 0x40FE76AC, {}, B2_STACK_TOP)
        ipu_cnt_after = struct.unpack("<H", g.read_bytes(desc1f_va, 2))[0]

        # H2 Test 2: is_np2k==1 (ELF3 0x1F) captures 3 boxes, sets skip[2]=1
        # (exact H2_x0 = frame_ctx + 0x29A8 with frame_ctx == h1_last_ctx) and
        # zeroes desc1f count.
        qtest_write_bytes(g, ctx_va + 0x2732, b"\x00")
        qtest_write_bytes(g, np2k + 0x3F0, struct.pack("<I", 1))
        call_hook_site(g, 0x40FE76A8, 0x40FE76AC,
                       {0: ctx_va + 0x29A8}, B2_STACK_TOP)
        elf1f_cnt_after = struct.unpack("<H", g.read_bytes(desc1f_va, 2))[0]
        h2_skip2 = g.read_bytes(ctx_va + 0x2732, 1)[0]

        # H3 Test: is_np2k==1 (ELF3 0x20) captures 2 boxes, sets skip[3]=1
        # (exact H3_x0 = frame_ctx + 0x29F8) and zeroes desc20 count.
        qtest_write_bytes(g, ctx_va + 0x2733, b"\x00")
        qtest_write_bytes(g, np2k + 0x5B8, struct.pack("<I", 1))
        call_hook_site(g, 0x40FE7E68, 0x40FE7E6C,
                       {0: ctx_va + 0x29F8}, B2_STACK_TOP)
        elf20_cnt_after = struct.unpack("<H", g.read_bytes(desc20_va, 2))[0]
        h3_skip3 = g.read_bytes(ctx_va + 0x2733, 1)[0]

        # 04.68 live direct fusion on the linked code.  Feed one fresh 0x1F
        # People frame (P0 head + eye) and one fresh 0x20 Bird frame, then
        # call the exact compiled fusion entry points on this stopped CPU.
        people_va = arena + 0x5000
        bird_va = arena + 0x5800
        people = bytearray(0x710)
        struct.pack_into("<III", people, 0x00, 0, 0x468, 0x00010101)
        prec = 0x10
        struct.pack_into("<IIII", people, prec + 0x10, 2, 1, 1, 900)
        struct.pack_into("<6H", people, prec + 0x24,
                         4128, 2752, 400, 400, 900, 0)
        qtest_write_bytes(g, people_va, bytes(people))
        qtest_write_bytes(g, box1f_va, struct.pack(
            "<12H", 192, 128, 10, 8, 380, 0,
            192, 128, 20, 20, 500, 3))
        qtest_write_bytes(g, desc1f_va, struct.pack("<H6xQ", 2, box1f_va))
        call_hook_site(g, 0x40FE76A8, 0x40FE76AC, {}, B2_STACK_TOP)

        bird = bytearray(0x710)
        struct.pack_into("<III", bird, 0x00, 2, 0x469, 0x00010101)
        brec = 0x10
        struct.pack_into("<IIII", bird, brec + 0x10, 2, 1, 1, 900)
        struct.pack_into("<6H", bird, brec + 0x24,
                         4128, 2752, 400, 300, 800, 0)
        qtest_write_bytes(g, bird_va, bytes(bird))
        qtest_write_bytes(g, box20_va, struct.pack(
            "<6H", 192, 128, 10, 8, 420, 0))
        qtest_write_bytes(g, desc20_va, struct.pack("<H6xQ", 1, box20_va))
        call_hook_site(g, 0x40FE7E68, 0x40FE7E6C, {}, B2_STACK_TOP)

        ppl_fuse_ret = call_guest_ret_args(
            g, int(symbols["z8p_np2k_people_fuse"]["va"], 16),
            (CONTROL_VA, people_va))
        bird_fuse_ret = call_guest_ret_args(
            g, int(symbols["z8p_np2k_bird_fuse"]["va"], 16),
            (CONTROL_VA, bird_va))
        people_after = g.read_bytes(people_va, 0x90)
        bird_after = g.read_bytes(bird_va, 0x80)
        fuse_live = g.read_bytes(NP2K_DMA_VA + 0x7900, 0x700)
        fuse_stats = struct.unpack_from("<18I", fuse_live, 0x2C4)
        fuse_obs = {
            "people_ret": ppl_fuse_ret,
            "bird_ret": bird_fuse_ret,
            "people_p4": struct.unpack_from("<3I", people_after, 0x84),
            "bird_p3": struct.unpack_from("<4H", bird_after, 0x70),
            "stats": list(fuse_stats),
        }

        # 04.68 diagnostics live in the control page's np2k_dual overlay.
        dual = CONTROL_VA + 0x1A0
        diag = {
            "h1_last_ctx": u64(g.read_bytes(dual + 0x280, 8), 0),
            "h1_last_frame": u64(g.read_bytes(dual + 0x288, 8), 0),
            "h1_last_cfg": u64(g.read_bytes(dual + 0x290, 8), 0),
            "h1_fail_mask": u32(g.read_bytes(dual + 0x298, 4), 0),
            "min_dt_1f_all": u32(g.read_bytes(dual + 0x29C, 4), 0),
            "min_dt_20_all": u32(g.read_bytes(dual + 0x2A0, 4), 0),
            "peak_score_1f": struct.unpack("<H", g.read_bytes(
                dual + 0x2BE, 2))[0],
            "peak_score_20": struct.unpack("<H", g.read_bytes(
                dual + 0x2C0, 2))[0],
            "cls_hits_1f": list(g.read_bytes(dual + 0x2AC, 10)),
            "cls_hits_20": list(g.read_bytes(dual + 0x2B6, 8)),
            "diag_flags": u32(g.read_bytes(dual + 0x2C4, 4), 0),
        }

        # 04.72 live EL1 upstream IPU-700 5-bucket injection via H1 -> H2(x0).
        up_ctx_va = arena + 0x5000  # 0xA101D1000..0xA101D39FF (< 0xA101D4000)
        qtest_write_bytes(g, up_ctx_va, bytes(0x2A00))
        qtest_write_bytes(g, up_ctx_va + 0x58, struct.pack("<Q", frame_va))
        qtest_write_bytes(g, cfg_va + 0x2C94, struct.pack("<I", 2))
        qtest_write_bytes(g, up_ctx_va + 0x28, struct.pack("<I", 0x700))
        h2_arg_va = up_ctx_va + 0x29A8
        qtest_write_bytes(g, h2_arg_va + 0x10, struct.pack("<HH", 384, 256))
        qtest_write_bytes(g, h2_arg_va + 0x20, struct.pack("<qqq", 0, 0, 1024))
        qtest_write_bytes(g, h2_arg_va + 0x40, struct.pack("<Q", up_ctx_va + 0x60))
        qtest_write_bytes(g, up_ctx_va + 0x60 + 4 * 0x148 + 0x144, struct.pack("<H", 850))
        qtest_write_bytes(g, up_ctx_va + 0x60 + 5 * 0x148 + 0x144, struct.pack("<H", 850))
        call_hook_site(g, 0x40FEBA20, 0x40FEBA24,
                       {19: up_ctx_va, 21: x21_va}, B2_STACK_TOP)
        # 05.29 2-frame cold-start proof on live EL1:
        # (1) Single-frame weak noise/occluded target (380/420) in cold start MUST NOT inject.
        qtest_write_bytes(g, box1f_va, struct.pack(
            "<18H",
            192, 120, 10, 8, 380, 0,
            196, 122, 32, 34, 420, 3,
            212, 156, 20, 18, 350, 7))
        qtest_write_bytes(g, desc1f_va, struct.pack("<H6xQ", 3, box1f_va))
        qtest_write_bytes(g, np2k + 0x3F0, struct.pack("<I", 1))
        call_hook_site(g, 0x40FE76A8, 0x40FE76AC,
                       {0: h2_arg_va}, B2_STACK_TOP)
        up_cold_weak_done0 = g.read_bytes(up_ctx_va + 0x26D0, 1)[0]
        # (2) Frame 1 of a human (REye 620 + Head 650 + RShoulder 480) holds for 2-frame confirm.
        qtest_write_bytes(g, box1f_va, struct.pack(
            "<18H",
            192, 120, 10, 8, 620, 0,
            196, 122, 32, 34, 650, 3,
            212, 156, 20, 18, 480, 7))
        qtest_write_bytes(g, desc1f_va, struct.pack("<H6xQ", 3, box1f_va))
        qtest_write_bytes(g, np2k + 0x3F0, struct.pack("<I", 1))
        call_hook_site(g, 0x40FE76A8, 0x40FE76AC,
                       {0: h2_arg_va}, B2_STACK_TOP)
        up_cold_f1_done0 = g.read_bytes(up_ctx_va + 0x26D0, 1)[0]
        # (3) Frame 2 confirms within 32 px and injects all 5 buckets cleanly.
        qtest_write_bytes(g, desc1f_va, struct.pack("<H6xQ", 3, box1f_va))
        qtest_write_bytes(g, np2k + 0x3F0, struct.pack("<I", 1))
        call_hook_site(g, 0x40FE76A8, 0x40FE76AC,
                       {0: h2_arg_va}, B2_STACK_TOP)
        up_done0 = g.read_bytes(up_ctx_va + 0x26D0, 1)[0]
        up_done4 = g.read_bytes(up_ctx_va + 0x26D4, 1)[0]
        up_bkt_cnts = [
            u32(g.read_bytes(up_ctx_va + 0x60 + k * 0x148 + 0x140, 4), 0)
            for k in (0, 1, 2, 4, 5)]
        up_pose = list(struct.unpack("<HxxIH", g.read_bytes(up_ctx_va + 0x2780, 10)))
        upstream_obs = {
            "cold_weak_done0": up_cold_weak_done0,
            "cold_f1_done0": up_cold_f1_done0,
            "done0": up_done0,
            "done4": up_done4,
            "bkt_cnts": up_bkt_cnts,
            "pose_guard": up_pose,
        }
    finally:
        for off, orig in saved_np2k.items():
            qtest_write_bytes(g, np2k + off, orig)

    # Refresh lv_active_cv & latest_box_cv so CPU1 wakes immediately on resume,
    # runs Slim NEON + Gear2 adapt + emits Z8BRNP2K.BIN v2.
    cur_cv = call_guest_ret(g, read_cv_va)
    qtest_write_bytes(g, CONTROL_VA + 5560, struct.pack("<Q", cur_cv))
    qtest_write_bytes(g, CONTROL_VA + CTL_LATEST_BOX_CV, struct.pack("<Q", cur_cv))

    return {
        "h1_ppl_mask": hex(mask_ppl),
        "h1_ppl_w8": hex(r_h1_ppl["regs"][8] & 0xFFFFFFFF),
        "h1_bird_mask": hex(mask_bird),
        "h1_bird_w8": hex(r_h1_bird["regs"][8] & 0xFFFFFFFF),
        "h2_ipu_cnt_untouched": ipu_cnt_after,
        "h2_elf1f_cnt_zeroed": elf1f_cnt_after,
        "h3_elf20_cnt_zeroed": elf20_cnt_after,
        "h2_skip2": h2_skip2,
        "h3_skip3": h3_skip3,
        "h1_expect_ctx": hex(ctx_va),
        "h1_expect_frame": hex(frame_va),
        "h1_expect_cfg": hex(cfg_va),
        "diag": diag,
        "fuse": fuse_obs,
        "upstream": upstream_obs,
    }


def inject_b2(g, symbols: dict, ctl: dict):
    """Reset only the probe's private B2 state and drive four real taps."""
    if ctl.get("b2_ready") != 1:
        ret = call_guest_ret(g, int(symbols["z8p_b2_init"]["va"], 16),
                             CONTROL_VA)
        ctl = control_dict(g.read_bytes(CONTROL_VA, 0x4000))
        ctl["b2_init_ret"] = ret
    cap_ptr = int(ctl["b2_cap_ptr"], 16)
    file_ptr = int(ctl["b2_file_ptr"], 16)
    if cap_ptr == 0:
        raise RuntimeError("B2 cap_ptr is zero")
    if file_ptr == 0:
        # 04.53.01 P0 release: b2_init allocates ONLY the capture image and
        # deliberately leaves file_ptr == 0.  The 32 KiB dump ring alias is
        # dead in release mode (Z8P_ENABLE_DUMP_WRITES == 0), so it is a safe,
        # fully mapped scratch for the deterministic B2 tap injection.
        file_ptr = 0xA101CC000
    # Zero only the probe's private B2 counters/timers; records 0..3 are
    # overwritten by the taps below.
    for off in (48, 56, 64, 72, 80, 88, 96, 104, 168, 172, 176, 180,
                184, 188, 192):
        wr64(g, CONTROL_VA + B2_OFF + off, 0)

    calls = []
    g.wr(B2_AF_VA, 0x12345678)
    for mode in (0, 1):
        qtest_write_bytes(g, B2_RESULT_VA, make_b2_people(mode))
        if mode:
            wr64(g, CONTROL_VA + B2_OFF + 48, 0)
        calls.append({"tap": "people", "mode": mode,
                      **call_hook_site(
                          g, 0x40DFF66C, 0x40DFF69C,
                          {8: 0xDEADBEEF, 19: B2_AF_VA,
                           20: B2_RESULT_VA}, B2_STACK_TOP)})

    # R4 Hook #6 at 0x410F2F38: x26 = private Bird post-processor ctx,
    # w20 = 2, w24 = alias count, and the caller [orig_sp + 0x78] word =
    # private 26-slot cand26 array (the live trampoline executes its own
    # `ldr x3, [sp, #0x178]`).  ctx/cand26 live in the probe's private
    # file image, which the next build overwrites with the final B2P.
    recs, seq = make_r2_bird_ctx(0)
    ctx = bytearray(0x1B38 + 0x800)
    struct.pack_into("<I", ctx, 0x1B28, 0)          # ctx header mode
    struct.pack_into("<I", ctx, 0x1B2C, seq)        # ctx header seq
    ctx[0x1B38:0x1B38 + len(recs)] = recs
    for i in range(3):
        struct.pack_into("<I", ctx, 0x1B38 + i * BIRD_REC_BYTES + 0x00, seq)
        struct.pack_into("<I", ctx, 0x1B38 + i * BIRD_REC_BYTES + 0x04, 1)
        struct.pack_into("<I", ctx, 0x1B38 + i * BIRD_REC_BYTES + 0x08, 1)
    qtest_write_bytes(g, file_ptr, bytes(ctx))
    cand26_va = file_ptr + 0x2400
    for active, aliases in ((1, 1), (3, 2)):
        qtest_write_bytes(g, cand26_va, make_b2_container(active))
        wr64(g, B2_STACK_TOP + 0x78, cand26_va)
        wr64(g, CONTROL_VA + B2_OFF + 56, 0)
        # R5 stores the 200 ms copy rate limit in the top-level control word
        # at +0x54; clear it so both injected taps produce a real capture.
        wr64(g, CONTROL_VA + 0x54, 0)
        calls.append({"tap": "cand26", "active": active,
                      "aliases": aliases,
                      "hook_va": "0x410f2f38",
                      "ctx_va": hex(file_ptr),
                      "cand26_va": hex(cand26_va),
                      **call_hook_site(
                          g, 0x410F2F38, 0x410F2F3C,
                          {1: 0, 20: 2, 24: aliases, 26: file_ptr},
                          B2_STACK_TOP)})
    # R14 Hook #7 at 0x402115F8 (real main GV380T op 0x47 reg 0xC1 store):
    # four real calls under Gear 2 with af_live=1: MENU gold (bit-exact),
    # the real Run #25 AF-C green (recoloured Pure Blue 0x0000FFFF through
    # the dead x1 slot), LiveView red (bit-exact) and near-grey
    # 0xCBCBCAFF (filtered by chroma spread <= 8).  Each ring slot is read
    # back from guest memory, so the exact stored paint word is verified.
    g.wr(CONTROL_VA + 5816 + 48, 56)                 # Gear 2 (56x104/2912)
    g.wr(CONTROL_VA + 8184 + 4, 1)                   # r5_theme.af_live = 1
    gv_sp = B2_STACK_TOP - 0x200
    gv_caller_sp = gv_sp + 0x60
    gv_ring = file_ptr + 0x2000
    wr64(g, gv_sp + 0x58, 0x402133B0)                # saved caller LR
    wr64(g, gv_caller_sp + 0x00, 0x40224840)         # real BL return
    wr64(g, gv_caller_sp + 0x08, 0x40253968)         # real BL return
    gv_cases = (
        (0xFCD723FF, 0xFCD723FF, 0x402133B0),  # MENU gold: untouched
        (0x00FF00FF, 0x0000FFFF, 0x402133B0),  # AF-C green: Pure Blue
        (0xF04848FF, 0xF04848FF, 0x402165E4),  # LiveView red: untouched
        (0xCBCBCAFF, 0xCBCBCAFF, 0x402165E4),  # near-grey: filtered
    )
    gv_words = []
    for idx_i, (rgba_v, want_v, lr_v) in enumerate(gv_cases):
        wr64(g, gv_sp + 0x58, lr_v)
        wr64(g, gv_ring + 4 * idx_i, 0xDEADBEEF)
        obs = call_hook_site(
            g, 0x40217CB4, 0x40217CB8,
            {8: idx_i, 9: gv_ring, 20: rgba_v, 28: 0x10000,
             25: 100, 24: 200, 27: 300, 26: 400},
            gv_sp)
        ring = u32(g.read_bytes(gv_ring + 4 * idx_i, 4), 0)
        # Only the low 32 bits (w1) carry the paint word; the trampoline's
        # saved-x1 slot only had a 32-bit store, so the high half is stale.
        x1 = obs["regs"][1] & 0xFFFFFFFF
        gv_words.append({
            "rgba": hex(rgba_v), "want": hex(want_v),
            "ring": hex(ring), "x1": hex(x1),
            "match": ring == want_v and x1 == want_v})
        calls.append({"tap": "gv380t_hook7", "rgba": hex(rgba_v),
                      "hook_va": "0x40217cb4", "want": hex(want_v),
                      "ring": hex(ring), "x1": hex(x1),
                      **obs})
    return {"calls": calls, "cap_ptr": hex(cap_ptr),
            "file_ptr": hex(file_ptr), "gv_words": gv_words,
            "control": control_dict(g.read_bytes(CONTROL_VA, 0x4000))}


def make_real_result_image() -> bytes:
    """Real-format Run #4 CR1 active result image."""
    img = bytearray(0x710)
    struct.pack_into("<III", img, 0x00, 2, 923, 0x00010101)
    struct.pack_into("<I", img, 0x0C, 0)
    for rec in range(4):
        base = 0x10 + rec * 0x100
        struct.pack_into("<I", img, base + 0x10, 2 if rec == 0 else 7)
        struct.pack_into("<I", img, base + 0x14, 1)
        struct.pack_into("<I", img, base + 0x18, 1)
        struct.pack_into("<I", img, base + 0x1C, BOX[4])
        struct.pack_into("<HHHHH", img, base + 0x60,
                         BOX[0], BOX[1], BOX[2], BOX[3], BOX[4])
        struct.pack_into("<H", img, base + 0x6A, 0)
        struct.pack_into("<H", img, base + 0xAC, 0x7FFF)
    return bytes(img)


def make_body_result_image() -> bytes:
    """Real-format body-only small-bird image: P0 400x300, P3 empty."""
    img = bytearray(0x710)
    struct.pack_into("<III", img, 0x00, 2, BODY_SEQ, 0x00010101)
    struct.pack_into("<I", img, 0x0C, 0)
    empty = (0x38, 0x4C, 0x60, 0x74, 0x88)
    for rec in range(4):
        base = 0x10 + rec * 0x100
        struct.pack_into("<I", img, base + 0x08, 0x00000100)
        struct.pack_into("<I", img, base + 0x0C, 1)
        struct.pack_into("<I", img, base + 0x10, 2 if rec == 0 else 7)
        struct.pack_into("<I", img, base + 0x14, 1)
        struct.pack_into("<I", img, base + 0x18, 1)
        struct.pack_into("<I", img, base + 0x1C, 0)
        struct.pack_into("<HHHHH", img, base + 0x24,
                         BODY_BOX[0], BODY_BOX[1], BODY_BOX[2], BODY_BOX[3],
                         BODY_BOX[4])
        struct.pack_into("<H", img, base + 0x2E, 0)
        struct.pack_into("<I", img, base + 0x30, 0)
        for off in empty:
            struct.pack_into("<H", img, base + off + 0x0A, 1)
        struct.pack_into("<H", img, base + 0xAC, 0x7FFF)
    return bytes(img)


def inject_box(g, hook_va: int):
    """Inject ONLY the probe's private control page, using the real hook."""
    result_va = CONTROL_VA + 0x3000
    qtest_write_bytes(g, result_va, make_real_result_image())
    for off in (CTL_LATEST_BOX_VALID, CTL_LATEST_BOX_SEQ, CTL_LATEST_BOX_CV,
                CTL_LATEST_BOX_CV + 4):
        g.wr(CONTROL_VA + off, 0)
    g.wr(CONTROL_VA + CTL_UI_DET_HITS, 1)
    g.wr(CONTROL_VA + CTL_UI_DET_HITS + 4, 0)
    stop = call_guest_hook(g, hook_va, result_va, 0)
    control = g.read_bytes(CONTROL_VA, 0x4000)
    ctl = control_dict(control)
    if ctl["latest_box_valid"] != 1 or ctl["latest_box_cv"] == 0:
        raise RuntimeError(
            f"hook did not latch a fresh box: valid={ctl['latest_box_valid']} "
            f"cv={ctl['latest_box_cv']}")
    got_box = struct.unpack_from("<HHHHH", control,
                                 CTL_LATEST_BOX_RESULT + 0x10 + 0x60)
    if tuple(got_box) != BOX:
        raise RuntimeError(f"hook latched box {got_box}, expected {BOX}")
    return {
        "va": hex(CONTROL_VA),
        "result_va": hex(result_va),
        "result_va_int": result_va,
        "method": "z8p_result_hook called on stopped CPU via GDB",
        "gdb_stop": stop,
        "fields": {
            "latest_box_cv": ctl["latest_box_cv"],
            "latest_box_valid": ctl["latest_box_valid"],
            "latest_box_seq": ctl["latest_box_seq"],
            "ui_det_hits": ctl["ui_det_hits"],
            "crops_done": ctl["crops_done"],
        },
        "camera_memory_touched": False,
    }


def seed_ff_custom(g, cv: int, head, dx: int, dy: int, src: int,
                   seq: int = 923):
    """Seed one valid bird-positive feed-forward record in the private page."""
    ff = bytearray(48)
    struct.pack_into("<I", ff, 0, 2)
    struct.pack_into("<I", ff, 4, 1)
    struct.pack_into("<Q", ff, 8, cv)
    struct.pack_into("<I", ff, 16, seq)
    struct.pack_into("<HHHH", ff, 20, head[0], head[1], head[2], head[3])
    struct.pack_into("<hh", ff, 28, dx, dy)
    struct.pack_into("<HH", ff, 32, head[0] + dx, head[1] + dy)
    struct.pack_into("<ii", ff, 36, 22482, 16639)
    ff[44] = src & 0xFF
    qtest_write_bytes(g, CONTROL_VA + CTL_AF, bytes(ff))
    if g.read_bytes(CONTROL_VA + CTL_AF, 48) != bytes(ff):
        raise RuntimeError("feed-forward seed readback mismatch")
    return {
        "cv": hex(cv), "seq": 2, "valid": 1, "src_slot": src,
        "head": list(head[:4]), "dx_eye": dx, "dy_eye": dy,
        "eye": [head[0] + dx, head[1] + dy],
        "bird_logit": 22482, "vis_logit": 16639,
    }


def seed_ff(g, cv: int):
    """Seed the head P3 record: offset -45/1, box 276x258, src_slot P3."""
    return seed_ff_custom(g, cv, BOX[:4], -45, 1, 0)


def apply_ff_cycle(g, hook_va: int, read_cv_va: int, result_va: int,
                   count: int = 12):
    """Call the real result hook `count` times with fresh active images.

    The AF counters/trace/pending are zeroed first so the 12 calls are exactly
    applied_frames 1..12.  Every call must rewrite the 16 P3 centre bytes and
    park a pending tuple; starting with call 2 each call also flushes the
    PREVIOUS tuple with the live post-publish D[2]/R and flag 0x80000000.
    """
    image = make_real_result_image()
    for off in (AF_ST_FRAMES, AF_ST_ACTIVE, AF_ST_APPLIED, 20, 24, 28, 32,
                36, AF_ST_PASS, 48, 52, 80, 84):
        g.wr(CONTROL_VA + CTL_AF + 48 + off, 0)
    g.wr(CONTROL_VA + CTL_AF + AF_TRACE_HEAD, 0)
    g.wr(CONTROL_VA + CTL_AF + AF_TRACE_COUNT, 0)
    for i in (0, 4):
        g.wr(CONTROL_VA + CTL_AF + AF_TRACE_LAST_CV + i, 0)
    qtest_write_bytes(g, CONTROL_VA + CTL_AF + AF_PENDING, bytes(48))
    applied = []
    diffs = []
    for i in range(count):
        qtest_write_bytes(g, result_va, image)
        pre = g.read_bytes(result_va, 0x710)
        cur_cv = call_guest_ret(g, read_cv_va)
        seed = seed_ff(g, cur_cv)
        # The 12-frame AF cycle is not a veto test: drop any CPU2-confirmed
        # record while the VM is stopped so every frame takes the P3 path.
        g.wr(CONTROL_VA + CTL_AF + 524, 0)
        stop = call_guest_hook(g, hook_va, result_va, 0)
        post = g.read_bytes(result_va, 0x710)
        diff = sum(1 for a, b in zip(pre, post) if a != b)
        only_p3 = True
        for off, (a, b) in enumerate(zip(pre, post)):
            if a == b:
                continue
            rec_off = (off - 0x10) % 0x100
            if off < 0x10 or (off - 0x10) // 0x100 >= 4 or \
                    rec_off < 0x60 or rec_off >= 0x64:
                only_p3 = False
        control = g.read_bytes(CONTROL_VA, 0x4000)
        ctl = control_dict(control)
        applied.append(ctl["af_applied_frames"])
        diffs.append({"call": i + 1, "bytes": diff, "only_p3": only_p3,
                      "applied": ctl["af_applied_frames"],
                      "ff_cv": seed["cv"], "stop": stop,
                      "post_cx": u16(post, 0x70), "post_cy": u16(post, 0x72)})
    control = g.read_bytes(CONTROL_VA, 0x4000)
    ctl = control_dict(control)
    post_trace = [t for t in ctl["af_trace"] if t["flags"] & 0x80000000]
    # Live D[2] (0xA03757280 + 0x0C) and R (0xA03227884 + 0x24).
    live_d2 = g.read_bytes(0xA0375728C, 8)
    live_r = g.read_bytes(0xA032278A8, 8)
    live_d2_vals = list(struct.unpack("<4H", live_d2))
    live_r_vals = list(struct.unpack("<4H", live_r))
    matched = [t for t in post_trace
               if t["d2"] == live_d2_vals and t["r"] == live_r_vals]
    return {
        "calls": count,
        "image_va": hex(result_va),
        "applied_sequence": applied,
        "diffs": diffs,
        "applied_frames": ctl["af_applied_frames"],
        "trace_count": ctl["af_trace_count"],
        "trace_post_count": len(post_trace),
        "post_trace": post_trace,
        "live_d2": live_d2_vals,
        "live_r": live_r_vals,
        "post_matches_live": len(matched),
        "latest_box_result_cx": [
            u16(control, CTL_LATEST_BOX_RESULT + 0x10 + i * 0x100 + 0x60)
            for i in range(4)],
        "latest_box_result_cy": [
            u16(control, CTL_LATEST_BOX_RESULT + 0x10 + i * 0x100 + 0x62)
            for i in range(4)],
        "pending_valid_end": ctl["af_pending_valid"],
    }


def apply_body_cycle(g, hook_va: int, read_cv_va: int, result_va: int,
                     count: int = 6):
    """Stage 6D-a3 body-only P0 -> P3 promotion (R1) + P0 mirror (R2).

    Runs the real result hook on a real-format body-only image with src_slot
    P0.  Each call must write P3 0x60..0x6F + rec+0x1C + P0.cx/cy (24 B per
    record) and park a tuple; calls 2..N flush the previous tuple with
    POST_PUBLISH | R1 | R2.  latest_box_result must keep the unmodified
    body-only P0 / empty P3 image.
    """
    image = make_body_result_image()
    applied = []
    diffs = []
    for i in range(count):
        qtest_write_bytes(g, result_va, image)
        pre = g.read_bytes(result_va, 0x710)
        cur_cv = call_guest_ret(g, read_cv_va)
        seed = seed_ff_custom(g, cur_cv, BODY_BOX[:4], 30, -10, 1,
                              BODY_SEQ)
        # Force latest_box_result to re-latch this frame.
        g.wr(CONTROL_VA + 3128, 0)
        g.wr(CONTROL_VA + 3128 + 4, 0)
        g.wr(CONTROL_VA + CTL_AF + 524, 0)   # not a veto test
        stop = call_guest_hook(g, hook_va, result_va, 0)
        post = g.read_bytes(result_va, 0x710)
        diff = sum(1 for a, b in zip(pre, post) if a != b)
        only_body = True
        for off, (a, b) in enumerate(zip(pre, post)):
            if a == b:
                continue
            rec_off = (off - 0x10) % 0x100
            if off < 0x10 or (off - 0x10) // 0x100 >= 4 or not (
                    (0x60 <= rec_off < 0x70) or
                    (0x1C <= rec_off < 0x20) or
                    (0x24 <= rec_off < 0x28)):
                only_body = False
        control = g.read_bytes(CONTROL_VA, 0x4000)
        ctl = control_dict(control)
        p3 = struct.unpack_from("<HHHHHH", post, 0x10 + 0x60)
        p0 = struct.unpack_from("<HHHH", post, 0x10 + 0x24)
        latest_p3_w = u16(control, CTL_LATEST_BOX_RESULT + 0x10 + 0x64)
        latest_p0_cx = u16(control, CTL_LATEST_BOX_RESULT + 0x10 + 0x24)
        applied.append(ctl["af_applied_frames"])
        diffs.append({"call": i + 1, "bytes": diff,
                      "only_body_r1_r2": only_body,
                      "applied": ctl["af_applied_frames"],
                      "ff_cv": seed["cv"], "stop": stop,
                      "p3": list(p3), "p0": list(p0),
                      "p3_score_mirror": u32(post, 0x10 + 0x1C),
                      "latest_p3_w": latest_p3_w,
                      "latest_p0_cx": latest_p0_cx})
    control = g.read_bytes(CONTROL_VA, 0x4000)
    ctl = control_dict(control)
    post_trace = [t for t in ctl["af_trace"] if t["flags"] & 0x80000000]
    body_post = [t for t in post_trace if (t["flags"] & 0x300) == 0x300]
    return {
        "calls": count,
        "applied_sequence": applied,
        "diffs": diffs,
        "applied_frames": ctl["af_applied_frames"],
        "trace_post_count": len(post_trace),
        "body_post_trace": body_post,
        "body_post_count": len(body_post),
        "pending_valid_end": ctl["af_pending_valid"],
    }


VETO_WH = (0x28, 0x3C, 0x50, 0x64, 0x78, 0x8C)


def make_veto_result_image(score: int = 923, flags0: int = 0) -> bytes:
    """Active class-1 image with class-1/subcode-1/flags0 records.

    rec0..rec3 carry a non-zero P0..P5 (w,h) sentinel on every descriptor;
    P3 keeps the active 276x258 box.  rec4..rec6 are class 6 / subcode 3 with
    their own sentinels so Recipe V must leave them byte-exact.
    """
    img = bytearray(0x710)
    struct.pack_into("<III", img, 0x00, 2, 923, 0x00010101)
    struct.pack_into("<I", img, 0x0C, 0)
    for rec in range(4):
        base = 0x10 + rec * 0x100
        struct.pack_into("<I", img, base + 0x08, flags0)
        struct.pack_into("<I", img, base + 0x0C, 1)
        struct.pack_into("<I", img, base + 0x10, 2 if rec == 0 else 7)
        struct.pack_into("<I", img, base + 0x14, 1)
        struct.pack_into("<I", img, base + 0x18, 1)
        struct.pack_into("<I", img, base + 0x1C, score)
        for k, off in enumerate(VETO_WH):
            if k == 3:
                continue
            struct.pack_into("<HH", img, base + off,
                             0x1111 + rec * 16 + k, 0x2222 + rec * 16 + k)
        struct.pack_into("<HHHHH", img, base + 0x60,
                         BOX[0], BOX[1], BOX[2], BOX[3], score)
        struct.pack_into("<H", img, base + 0x6A, 0)
        struct.pack_into("<H", img, base + 0xAC, 0x7FFF)
    for rec in range(3):
        base = 0x410 + rec * 0x100
        struct.pack_into("<I", img, base + 0x08, 0)
        struct.pack_into("<I", img, base + 0x0C, 3)
        struct.pack_into("<I", img, base + 0x14, 6)
        for k, off in enumerate(VETO_WH):
            struct.pack_into("<HH", img, base + off,
                             0x3333 + rec * 16 + k, 0x4444 + rec * 16 + k)
    return bytes(img)


def seed_veto_record(g, cv: int, margin: int = -6321):
    """Commit a K=2 veto record in the private control page (even seqlock)."""
    rec = bytearray(32)
    struct.pack_into("<I", rec, 0, 2)          # seq (even = committed)
    struct.pack_into("<I", rec, 4, 1)          # valid
    struct.pack_into("<Q", rec, 8, cv)         # cv
    struct.pack_into("<HHHH", rec, 16, BOX[0], BOX[1], BOX[2], BOX[3])
    struct.pack_into("<i", rec, 24, margin)
    rec[28] = 0
    qtest_write_bytes(g, CONTROL_VA + CTL_AF + 520, bytes(rec))
    if g.read_bytes(CONTROL_VA + CTL_AF + 520, 32) != bytes(rec):
        raise RuntimeError("veto seed readback mismatch")
    return {"valid": 1, "cv": hex(cv), "margin": margin,
            "box": list(BOX[:4])}


def apply_veto_cycle(g, hook_va: int, read_cv_va: int, result_va: int):
    """Live EL1 Recipe V: K=2 veto suppress, post-publish 0x80000400, then
    the score >= 925 bypass must never suppress."""
    image = make_veto_result_image(923)
    cur_cv = call_guest_ret(g, read_cv_va)
    seed = seed_veto_record(g, cur_cv)
    # Frame 1: Recipe V suppression (24 B/record, 0 forbidden bytes).
    qtest_write_bytes(g, result_va, image)
    pre = g.read_bytes(result_va, 0x710)
    stop1 = call_guest_hook(g, hook_va, result_va, 0)
    post = g.read_bytes(result_va, 0x710)
    ctl1 = control_dict(g.read_bytes(CONTROL_VA, 0x4000))
    diff1 = [i for i, (a, b) in enumerate(zip(pre, post)) if a != b]
    allowed = set()
    for rec in range(4):
        for off in VETO_WH:
            for d in range(4):
                allowed.add(0x10 + rec * 0x100 + off + d)
    class6_ok = all(pre[i] == post[i] for i in range(0x410, 0x710))
    pending_flags = u32(g.read_bytes(CONTROL_VA + CTL_AF + AF_PENDING + 16, 4), 0)
    # Frame 2: flush the parked tuple -> post-publish 0x80000400.
    qtest_write_bytes(g, result_va, image)
    stop2 = call_guest_hook(g, hook_va, result_va, 0)
    ctl2 = control_dict(g.read_bytes(CONTROL_VA, 0x4000))
    post_trace = [t for t in ctl2["af_trace"]
                  if (t["flags"] & 0x80000000) and (t["flags"] & 0x400)]
    # Frame 3: score >= 925 must bypass VetoNet/Recipe V completely.
    g.wr(CONTROL_VA + CTL_LATEST_BOX_CV, 0)
    g.wr(CONTROL_VA + CTL_LATEST_BOX_CV + 4, 0)
    g.wr(CONTROL_VA + 3128, 0)          # last_box_cv: clear the 50 ms throttle
    g.wr(CONTROL_VA + 3132, 0)
    qtest_write_bytes(g, result_va, make_veto_result_image(925, 0x100))
    pre3 = g.read_bytes(result_va, 0x710)
    cur_cv3 = call_guest_ret(g, read_cv_va)
    seed_ff(g, cur_cv3)
    stop3 = call_guest_hook(g, hook_va, result_va, 0)
    post3 = g.read_bytes(result_va, 0x710)
    ctl3 = control_dict(g.read_bytes(CONTROL_VA, 0x4000))
    diff3 = [i for i, (a, b) in enumerate(zip(pre3, post3)) if a != b]
    only_p3 = all(0x10 <= i < 0x710 and ((i - 0x10) % 0x100) in
                  (0x60, 0x61, 0x62, 0x63) and (i - 0x10) // 0x100 < 4
                  for i in diff3)
    return {
        "veto_seed": seed,
        "frame1": {"stop": stop1, "changed_bytes": len(diff1),
                   "all_zero": all(post[i] == 0 for i in diff1),
                   "only_recipe_v_offsets": all(i in allowed for i in diff1),
                   "class6_untouched": class6_ok,
                   "applied_frames": ctl1["af_applied_frames"],
                   "veto_applied": ctl1["af_veto_applied"],
                   "pending_flags": f"0x{pending_flags:08X}"},
        "frame2": {"stop": stop2,
                   "veto_applied": ctl2["af_veto_applied"],
                   "post_publish_veto_entries": len(post_trace),
                   "post_publish_flags": [f"0x{t['flags']:08X}"
                                          for t in post_trace]},
        "frame3_bypass": {"stop": stop3, "changed_bytes": len(diff3),
                          "only_p3": only_p3,
                          "applied_frames": ctl3["af_applied_frames"],
                          "veto_applied": ctl3["af_veto_applied"]},
        "diff_expected": 96,
    }


def seed_stock_card(card: pathlib.Path) -> dict:
    """Give the fresh FAT32 volume the normal Nikon directory structure.

    A real camera card always carries NIKON001.DSC, DCIM/, NIKON/ and
    NIKON/Z_8/.  The release firmware must leave exactly those entries alone
    (and create ZERO Z8BR* files), so the harness seeds them before boot.
    Uses a loop mount of the 1 MiB-offset partition; harness-only, never
    part of the firmware.
    """
    mount = pathlib.Path("/tmp/rel0453_card_mnt")
    mount.mkdir(parents=True, exist_ok=True)
    subprocess.run(["mount", "-o", "loop,offset=1048576", str(card),
                    str(mount)], check=True, text=True, capture_output=True)
    try:
        (mount / "DCIM").mkdir(exist_ok=True)
        (mount / "NIKON").mkdir(exist_ok=True)
        (mount / "NIKON" / "Z_8").mkdir(exist_ok=True)
        (mount / "NIKON001.DSC").write_bytes(
            b"NIKON D850/Z8 STOCK CARD\r\n" + bytes(1024))
        (mount / "DCIM" / "100NZ8").mkdir(exist_ok=True)
        (mount / "DCIM" / "100NZ8" / "_DSC0001.JPG").write_bytes(
            bytes(2048) + b"\xff\xd9")
        subprocess.run(["sync"], check=False)
    finally:
        subprocess.run(["umount", str(mount)], check=True, text=True,
                       capture_output=True)
    return {"seeded": ["NIKON001.DSC", "DCIM", "DCIM/100NZ8",
                       "DCIM/100NZ8/_DSC0001.JPG", "NIKON", "NIKON/Z_8"]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--firmware", type=pathlib.Path,
                    default=ROOT / "dist-probe-0529-s1-eye" / "Z_8_0529.bin")
    ap.add_argument("--card", type=pathlib.Path, default=None)
    ap.add_argument("--fresh-card", action="store_true")
    ap.add_argument("--seconds", type=int, default=35)
    ap.add_argument("--out", type=pathlib.Path, default=None)
    ap.add_argument("--json", type=pathlib.Path,
                    default=HERE / "stage_rel0512_npd_clean_rescue_partC.json")
    args = ap.parse_args()

    if args.out is None:
        out = pathlib.Path(f"/tmp/z8_partC_0512_out_{os.getpid()}")
    else:
        out = args.out
    out = out.resolve()
    if out.exists():
        raise SystemExit(f"output exists: {out}")
    fresh_card = args.fresh_card
    if args.card is None:
        card = pathlib.Path(f"/tmp/z8_partC_0512_card_{os.getpid()}.raw")
        fresh_card = True
    else:
        card = args.card
    card = card.resolve()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if manifest.get("identity") != IDENTITY:
        raise SystemExit(f"manifest identity {manifest.get('identity')} != "
                         f"{IDENTITY}")
    link = json.loads(LINK_JSON.read_text(encoding="utf-8"))
    symbols = link["symbols"]
    firmware_sha = sha(args.firmware.read_bytes())
    if firmware_sha != manifest["outputs"]["Z_8_0529.bin"]["sha256"]:
        raise SystemExit(
            "firmware SHA does not match manifest: {} {} != {}".format(
                args.firmware, firmware_sha,
                manifest["outputs"]["Z_8_0529.bin"]["sha256"]))

    stock_seed = None
    if fresh_card:
        if card.exists():
            raise SystemExit(f"--fresh-card but card exists: {card}")
        fat32.create(card, 8192 * 1024 * 1024)
        stock_seed = seed_stock_card(card)
    elif not card.is_file():
        raise SystemExit(f"missing card: {card}")
    card = fat32.validate(card)
    if "," in str(args.firmware.resolve()) or "," in str(card):
        raise SystemExit("comma in firmware/card path breaks QEMU -drive syntax")

    os.environ["Z8_ALLOW_MODIFIED_MAIN"] = "1"
    source_pkg = open_package(args.firmware.read_bytes())
    qemu_main = pathlib.Path(f"/tmp/rel0453-partC-main-{os.getpid()}.bin")
    qemu_main.write_bytes(source_pkg.eg[:-2])

    g = Guest(qemu_main, QEMU, RAW, out)
    g.command[g.command.index("-M") + 1] = g.command[
        g.command.index("-M") + 1].replace(
        "nikon-z8-lab,", "nikon-z8-full-lab,zr-sd-empty-fixture=on,")
    g.command[g.command.index("-M") + 1] += (
        ",dsp-boot-mailbox-model=on,dsp-ram-aperture-fixture=on"
        ",dsp-session-init-model=on,dsp-motion-functional-model=on"
        ",dsp-correction-init-model=on")
    g.command += ["-device",
                  f"loader,file={qemu_main},addr=0x40160000,force-raw=on,cpu-num=0"]
    attach(g)
    virtual_card.attach(g, card)

    runtime_id = b""
    after_boot = None
    control_before_injection = None
    ctl = {}
    injection = af_cycle = body_cycle = veto_cycle = b2_injection = None
    np2k_dual_obs = {}
    np2k_live_obs = {}
    elf3_obs: dict = {}
    probe = probe_tail = alias = b""
    hook_words = {}
    l2_fields = {}
    r19_fields = {}

    with g:
        boot(g)
        runtime_id = g.read_bytes(EG_BASE_VA + RUNTIME_ID_OFF, 8)
        after_boot = control_dict(g.read_bytes(CONTROL_VA, 0x4000))
        elf3_obs = elf3_observe(g)
        run(g, args.seconds, None)
        try:
            run(g, 10, HalfPressControl())
        except Exception as exc:  # noqa: BLE001
            print(f"half-press phase skipped: {exc!r}", flush=True)
        g.qmp.command("stop")
        ctl = control_dict(g.read_bytes(CONTROL_VA, 0x4000))
        # 04.72 Pure Hardware NPU+IPU: CPU1 service task + L2 must be alive;
        # CPU2 VetoNet is intentionally NEVER spawned (0 CPU neural networks!).
        for _ in range(40):
            if (ctl["worker_alive"] == 1 and ctl["slim_alive"] == 1 and
                    ctl["l2_ready"] == 1):
                break
            g.qmp.command("cont")
            time.sleep(5)
            g.qmp.command("stop")
            ctl = control_dict(g.read_bytes(CONTROL_VA, 0x4000))
        control_before_injection = ctl
        # Drive the real result hook / AF writeback / Body / Veto paths so the
        # live AF counters, Animal Slim and Gear engine are exercised in RAM.
        injection = inject_box(g, int(symbols["z8p_result_hook"]["va"], 16))
        af_cycle = apply_ff_cycle(
            g, int(symbols["z8p_result_hook"]["va"], 16),
            int(symbols["z8p_read_cv"]["va"], 16),
            injection["result_va_int"], 12)
        body_cycle = apply_body_cycle(
            g, int(symbols["z8p_result_hook"]["va"], 16),
            int(symbols["z8p_read_cv"]["va"], 16),
            injection["result_va_int"], 6)
        veto_cycle = apply_veto_cycle(
            g, int(symbols["z8p_result_hook"]["va"], 16),
            int(symbols["z8p_read_cv"]["va"], 16),
            injection["result_va_int"])
        # 05.12 NPD Shadow: inject_b2 and inject_np2k_dual both borrow
        # 0xA101CC000.. (up to 0xA101D3FFF) as test scratch, overlapping the
        # upper half of the Z8NPDSHD.BIN staging image and
        # z8p_npd_shadow_state_t: save before both, restore after both.
        saved_npd_arena = g.read_bytes(0xA101CC000, 0x8000)
        b2_injection = inject_b2(g, symbols, ctl)
        np2k_dual_obs = inject_np2k_dual(g, symbols, int(symbols["z8p_read_cv"]["va"], 16))
        qtest_write_bytes(g, 0xA101CC000, saved_npd_arena)

        # Exercise Hook #14 @ 0x40E2C1A4 on real EL1 (8 frames x 16 windows).
        npd_ctx_va = 0xA03870C80
        npd_lp_va = 0xA037D963C
        npd_st_va = 0xA101D3C00
        npd_saved = [
            (npd_ctx_va + 0x000, g.read_bytes(npd_ctx_va + 0x000, 4 + 16 * 0x3BC)),
            (npd_ctx_va + 0x73930, g.read_bytes(npd_ctx_va + 0x73930, 493 * 4)),
            (npd_ctx_va + 0x740E4, g.read_bytes(npd_ctx_va + 0x740E4, 493 * 4)),
            (npd_ctx_va + 0x74898, g.read_bytes(npd_ctx_va + 0x74898, 493 * 2)),
            (npd_ctx_va + 0x74C72, g.read_bytes(npd_ctx_va + 0x74C72, 493 * 2)),
            (npd_ctx_va + 0x7504C, g.read_bytes(npd_ctx_va + 0x7504C, 493 * 2)),
            (npd_ctx_va + 0x89E8E, g.read_bytes(npd_ctx_va + 0x89E8E, 2)),
            (npd_ctx_va + 0x89F2C, g.read_bytes(npd_ctx_va + 0x89F2C, 4)),
            (npd_ctx_va + 0x8AEE8, g.read_bytes(npd_ctx_va + 0x8AEE8, 0x80)),
            (npd_ctx_va + 0x8AFA2, g.read_bytes(npd_ctx_va + 0x8AFA2, 2)),
            (npd_ctx_va + 0x8B038, g.read_bytes(npd_ctx_va + 0x8B038, 4)),
            (npd_lp_va, g.read_bytes(npd_lp_va, 8)),
        ]
        npd_el1_obs = {}
        try:
            k_lens = 512
            g_off70 = -1200
            scale_0c = 1
            mode6_shift = 0
            w2_4e = 100
            grid_c = bytearray(493 * 2)
            grid_e = bytearray(493 * 2)
            recs = bytearray(4 + 16 * 0x3BC)
            struct.pack_into("<H", recs, 0, 16)
            for idx_w in range(16):
                dr, dc = divmod(idx_w, 4)
                r, c_col = 6 + dr, 12 + dc
                gidx = r * 29 + c_col
                struct.pack_into("<H", grid_c, 2 * gidx, idx_w)
                struct.pack_into("<H", grid_e, 2 * gidx, 0x10 | (idx_w & 3))
                base = 4 + idx_w * 0x3BC
                is_bad = idx_w in (14, 15)
                k_ch = 256
                disp_q8 = 0x3E700 if is_bad else ((idx_w - 7) * 64)
                off10 = 16
                k_eff = (k_lens * k_ch) >> 8
                if is_bad:
                    raw_c0 = 0x7FFFFFFF
                    lin_14 = 0x7FFFFFFF
                    final_a = 0x7FFFFFFF
                    st_d = 3
                    mt = 0
                else:
                    x12 = disp_q8 * scale_0c + off10
                    num = -(x12 * k_eff)
                    raw_c0 = (num + 255) >> 8 if num < 0 else num >> 8
                    lin_14 = raw_c0
                    fc = idx_w * 5
                    final_a = lin_14 + fc + g_off70
                    st_d = 0
                    mt = 1
                struct.pack_into("<HH", recs, base + 0x000, c_col, r)
                struct.pack_into("<I", recs, base + 0x004, 2)
                struct.pack_into("<iI", recs, base + 0x014, lin_14, st_d)
                struct.pack_into("<iiii", recs, base + 0x01C, k_ch, k_ch, k_ch, k_ch)
                struct.pack_into("<i", recs, base + 0x04C, 0 if is_bad else idx_w * 5)
                struct.pack_into("<H", recs, base + 0x054, 8)
                struct.pack_into("<i", recs, base + 0x088, final_a)
                struct.pack_into("<i", recs, base + 0x0C0, raw_c0)
                struct.pack_into("<i", recs, base + 0x340, 1000 + idx_w)
                struct.pack_into("<H", recs, base + 0x3AA, mt)
                struct.pack_into("<i", recs, base + 0x3AC, off10)
                struct.pack_into("<i", recs, base + 0x3B4, disp_q8)
                for s_i in range(65):
                    vl = 30000 - 400 * (s_i == (32 + (idx_w % 5))) + 10 * s_i
                    vr = 20000 - 300 * (s_i == (32 - (idx_w % 5))) + 10 * s_i
                    struct.pack_into("<i", recs, base + 0x138 + 4 * s_i, vl)
                    struct.pack_into("<i", recs, base + 0x23C + 4 * s_i, vr)
            qtest_write_bytes(g, npd_ctx_va + 0x000, bytes(recs))
            qtest_write_bytes(g, npd_ctx_va + 0x74898, bytes(grid_c))
            qtest_write_bytes(g, npd_ctx_va + 0x7504C, bytes(grid_e))
            qtest_write_bytes(g, npd_ctx_va + 0x89E8E, struct.pack("<H", w2_4e))
            qtest_write_bytes(g, npd_ctx_va + 0x89F2C, struct.pack("<I", k_lens))
            qtest_write_bytes(g, npd_ctx_va + 0x8AEE8, struct.pack("<hhhh", 12, 6, 16, 10))
            qtest_write_bytes(g, npd_ctx_va + 0x8AF10, struct.pack("<I", 0))
            qtest_write_bytes(g, npd_ctx_va + 0x8AF60, struct.pack("<HH", mode6_shift, scale_0c))
            qtest_write_bytes(g, npd_ctx_va + 0x8AFA2, struct.pack("<H", 0))
            qtest_write_bytes(g, npd_ctx_va + 0x8B038, struct.pack("<i", g_off70))

            for f_i in range(8):
                qtest_write_bytes(g, npd_lp_va, struct.pack("<ii", 10000 + f_i * 120, 11000 + f_i * 120))
                if f_i > 0:
                    # Backdate last_append_ts so >=100 ms ring pacing fires on every frame
                    st_cur = g.read_bytes(npd_st_va, 0x90)
                    ts_prev = u64(st_cur, 0x60)
                    qtest_write_bytes(g, npd_st_va + 0x60,
                                      struct.pack("<Q", max(0, ts_prev - 3_000_000)))
                call_hook_site(g, 0x40E2C1A4, 0x40E2C1A8, {19: npd_ctx_va}, B2_STACK_TOP)
            st_after_h14 = g.read_bytes(npd_st_va, 0x90)
            # Backdate first_ts by 5 s so CPU1 z8p_npd_poll flushes on resume.
            qtest_write_bytes(g, npd_st_va + 0x48,
                              struct.pack("<Q", max(1, u64(st_after_h14, 0x48) - 120_000_000)))
            npd_el1_obs = {
                "magic": f"0x{u32(st_after_h14, 0x00):08X}",
                "flushing_after_h14": u32(st_after_h14, 0x04),
                "writes_before_flush": u32(st_after_h14, 0x10),
                "ring_count_after_h14": u32(st_after_h14, 0x18),
                "total_h14_frames": u64(st_after_h14, 0x38),
                "total_windows_eval": u64(st_after_h14, 0x40),
                "infer_ticks_sum": u64(st_after_h14, 0x70),
                "total_hook_ticks_sum": u64(st_after_h14, 0x78),
            }
        finally:
            for va_s, blob_s in npd_saved:
                qtest_write_bytes(g, va_s, blob_s)

        ctl = control_dict(g.read_bytes(CONTROL_VA, 0x4000))
        # Resume the real RTOS so CPU1 publishes, Gear engine polls, and
        # z8p_npd_poll flushes A:\Z8NPDSHD.BIN (62,472 B) to the FAT32 card.
        for _it in range(30):
            g.qmp.command("cont")
            time.sleep(2)
            g.qmp.command("stop")
            ctl = control_dict(g.read_bytes(CONTROL_VA, 0x4000))
            np2k_writes = u32(g.read_bytes(CONTROL_VA + 0x1A0 + 0x54, 4), 0)
            npd_st_live = g.read_bytes(npd_st_va, 0x40)
            npd_writes = u32(npd_st_live, 0x10)
            npd_flushing = u32(npd_st_live, 0x04)
            if _it in (0, 2, 5, 11, 23, 29):
                print(f"resume[{_it}]: slim_hb={ctl['slim_heartbeat']} "
                      f"lv_on={ctl['p0_lv_on']} np2k_w={np2k_writes} "
                      f"npd_w={npd_writes} npd_fl={npd_flushing} "
                      f"l2_cnt={ctl['l2_count']} t9_w={ctl['l2_t9_writes']}",
                      flush=True)
            if (ctl["l2_count"] >= 1 and ctl["publish_calls"] >= 5 and
                    ctl["l2_t9_writes"] >= 3 and npd_writes >= 1 and npd_flushing == 0):
                break
        npd_st_final = g.read_bytes(npd_st_va, 0x40)
        npd_el1_obs["writes_after_flush"] = u32(npd_st_final, 0x10)
        npd_el1_obs["flushing_after_flush"] = u32(npd_st_final, 0x04)
        npd_el1_obs["ring_count_after_flush"] = u32(npd_st_final, 0x18)
        ctl_raw = g.read_bytes(CONTROL_VA, 0x4000)
        ctl = control_dict(ctl_raw)
        # 04.83 silent-card direct EL1 telemetry read (no card file parse):
        # c->np2k_dual @ control+0x1A0 and z8p_np2k_live_t @ DMA+0x7900.
        dual_raw = ctl_raw[0x1A0:0x1A0 + 0x2C8]
        live_raw = g.read_bytes(NP2K_DMA_VA + 0x7900, 0x700)
        state_raw = g.read_bytes(NP2K_DMA_VA + 0x7800, 8)
        np2k_live_obs = {
            "magic": u32(live_raw, 0x000),
            "fuse": list(struct.unpack_from("<18I", live_raw, 0x2C4)),
            "skm": list(struct.unpack_from("<23I", live_raw, 0x478)),
            "hz60": list(struct.unpack_from("<7I", live_raw, 0x4D4)),
            "upin": list(struct.unpack_from("<7I", live_raw, 0x4F0)),
            "up73": list(struct.unpack_from("<5I", live_raw, 0x544)),
            "sp74_flags": u32(live_raw, 0x578),
            "sp74_bkt_mismatch": u32(live_raw, 0x57C),
            "sp74_buf2_va": u64(live_raw, 0x580),
            "sp74_box": list(struct.unpack_from("<6H", live_raw, 0x588)),
            "sp74_h1_vsync_saves": u32(live_raw, 0x678),
            "dual": {
                "h1_hits": u32(dual_raw, 0x008),
                "h1_launch_1f": u32(dual_raw, 0x010),
                "h1_launch_20": u32(dual_raw, 0x014),
                "h2_hits": u32(dual_raw, 0x018),
                "h3_hits": u32(dual_raw, 0x020),
                "np2k_ptr0": u64(dual_raw, 0x000),
                "stream_w": u32(dual_raw, 0x040),
                "stream_h": u32(dual_raw, 0x044),
                "last_1f_count": u32(dual_raw, 0x04C),
                "last_20_count": u32(dual_raw, 0x050),
                "writes": u32(dual_raw, 0x054),
                "peak_score_1f": struct.unpack_from("<H", dual_raw, 0x2BE)[0],
                "peak_score_20": struct.unpack_from("<H", dual_raw, 0x2C0)[0],
                "diag_flags": u32(dual_raw, 0x2C4),
            },
            "state_magic": u32(state_raw, 0x0),
            "state_writes": u32(state_raw, 0x4),
        }
        probe = g.read_bytes(PROBE_VA, int(manifest["probe"]["bytes"]))
        probe_tail = g.read_bytes(PROBE_VA + int(manifest["probe"]["bytes"]),
                                  PROBE_RESERVE - int(manifest["probe"]["bytes"]))
        alias = g.read_bytes(ALIAS_VA, ALIAS_BYTES)
        hook_words = {f"{va:#x}": g.read_bytes(va, 4) for va, _sym in HOOKS}
        t9_live = [u32(g.read_bytes(T9_VA + off, 4), 0) for off in T9_FIELDS]
        l2_fields = {
            "ready": u32(ctl_raw, CTL_L2 + L2_READY),
            "count": u32(ctl_raw, CTL_L2 + L2_COUNT),
            "writes": u32(ctl_raw, CTL_L2 + L2_WRITES),
            "table_done": u32(ctl_raw, CTL_L2 + L2_TABLE_DONE),
            "t9_patched": u32(ctl_raw, CTL_L2 + L2_T9_PATCHED),
            "t9_writes": u32(ctl_raw, CTL_L2 + L2_T9_WRITES),
            "adapt_cur_gear": u32(ctl_raw, 6088),
            "adapt_max_gear": u32(ctl_raw, 6092),
            "adapt_tightens": u32(ctl_raw, 6112),
            "adapt_writes": u32(ctl_raw, 6140),
            "adapt_table_x": u32(ctl_raw, 5864),
            "adapt_table_y": u32(ctl_raw, 5868),
        }
        r19_fields = {
            "vote_calls": u32(ctl_raw, 184 + 0),
            "vote_n2_calls": u32(ctl_raw, 184 + 4),
            "vote_splits": u32(ctl_raw, 184 + 8),
            "vote_overrides": u32(ctl_raw, 184 + 12),
            "vote_grid_ok": u32(ctl_raw, 184 + 100),
            "vote_grid_cells_last": u32(ctl_raw, 184 + 104),
            "coast_calls": u32(ctl_raw, 292 + 0),
            "coast_holds": u32(ctl_raw, 292 + 4),
            "coast_releases": u32(ctl_raw, 292 + 8),
            "animal_mode_calls": u32(ctl_raw, 340 + 0),
            "animal_class2_calls": u32(ctl_raw, 340 + 4),
            "animal_gate_pass": u32(ctl_raw, 340 + 8),
            "animal_worker_runs": u32(ctl_raw, 340 + 12),
            "neon_runs": u32(ctl_raw, 340 + 24),
            "p1_runs": u32(ctl_raw, 376 + 16),
            "write_p1": u32(ctl_raw, 376 + 20),
            "latest_box_mode": u32(ctl_raw, 400),
        }
        hook_live = {}
        hook_ok = True
        for va, sym in HOOKS:
            word = int.from_bytes(hook_words[f"{va:#x}"], "little")
            target = branch_target(word, va)
            expected = int(symbols[sym]["va"], 16)
            ok = target == expected
            hook_ok = hook_ok and ok
            hook_live[f"{va:#x}"] = {"word": f"{word:08x}",
                                     "target": hex(target) if target is not None else None,
                                     "expected": hex(expected),
                                     "exact": ok}
        stock_live = {}
        stock_ok = True
        for va, want in STOCK_SITES:
            word = int.from_bytes(g.read_bytes(va, 4), "little")
            stock_live[f"{va:#x}"] = {"word": f"{word:08x}",
                                      "expected": f"{want:08x}",
                                      "stock": word == want}
            stock_ok = stock_ok and word == want
        gui_word = int.from_bytes(g.read_bytes(GUI_HOOK_VA, 4), "little")

    # QEMU is down: inspect the card.  NOTHING must have been written.
    files = fat32.catalog(card)["files"]
    fsck = fat32.audit(card)
    entries = {f["path"]: bool(f.get("directory")) for f in files}
    z8br = [p for p in entries
            if pathlib.PurePosixPath(p).name.upper().startswith("Z8BR")]
    ppl_name = "Z8BRPPL.BIN"
    np2k_name = "Z8BRNP2K.BIN"
    ppl_files = [p for p in z8br
                 if pathlib.PurePosixPath(p).name.upper() == ppl_name]
    np2k_files = [p for p in z8br
                  if pathlib.PurePosixPath(p).name.upper() == np2k_name]
    # 05.12 NPD Shadow: ONLY Z8NPDSHD.BIN (+ stock Nikon entries) may exist;
    # ZERO Z8BR* files or bytes may appear on card.
    npd_files = sorted(p for p in entries
                       if pathlib.PurePosixPath(p).name.upper().startswith("Z8NPD"))
    allow = {"NIKON001.DSC", "DCIM", "DCIM/100NZ8",
             "DCIM/100NZ8/_DSC0001.JPG", "NIKON", "NIKON/Z_8", "Z8NPDSHD.BIN"}
    unexpected = sorted(set(entries) - allow)
    npd_parsed = {}
    if "Z8NPDSHD.BIN" in entries:
        extracted_npd = out / "Z8NPDSHD.BIN"
        fat32.extract(card, "Z8NPDSHD.BIN", extracted_npd)
        pr = subprocess.run(
            [sys.executable, str(HERE.parent / "parse_z8npdshd.py"),
             str(extracted_npd), "--json", str(out / "z8npdshd_partC.json")],
            capture_output=True, text=True, check=False)
        npd_parsed = {
            "bytes": extracted_npd.stat().st_size,
            "rc": pr.returncode,
            "stdout": pr.stdout.strip(),
            "stderr": pr.stderr.strip(),
        }
        if (out / "z8npdshd_partC.json").exists():
            npd_parsed["report"] = json.loads((out / "z8npdshd_partC.json").read_text(encoding="utf-8"))
    # Raw byte scan: no Z8BR* card string may survive even in an orphaned
    # cluster or deleted directory entry.
    try:
        with open(card, "rb") as fh:
            with mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                z8br_bytes = mm.find(b"Z8BR") != -1
    except Exception:  # noqa: BLE001
        z8br_bytes = True

    checks = {
        "control_magic": ctl["magic"] == "0x5A385035",
        "control_version": ctl["version"] == 3,
        "current_el_1": ctl["current_el"] == 1,
        "worker_alive": ctl["worker_alive"] == 1,
        "worker_heartbeat": ctl["slim_heartbeat"] != 0,
        "slim_alive_cpu1": ctl["slim_alive"] == 1 and ctl["af_slim_cpu"] == 1,
        "cpu_ai_zero_veto_not_spawned": (ctl["af_veto_worker_alive"] == 0 and
                                         ctl["veto_smp_spawned"] == 0 and
                                         ctl["veto_task_id"] == 0),
        "cpu_ai_zero_neon_runs": r19_fields["neon_runs"] == 0,
        "publish_calls_active": ctl["publish_calls"] >= 5,
        "spawn_calls_active": ctl["spawn_calls"] >= 1,
        "af_applied_frames": ctl["af_applied_frames"] >= 12,
        "animal_mode_calls_live": r19_fields["animal_mode_calls"] >= 1,
        "l2_ready": l2_fields["ready"] == 1,
        "l2_count": l2_fields["count"] >= 1,
        "l2_table_done": l2_fields["table_done"] == 1,
        "l2_table09_guarded_writes": l2_fields["t9_writes"] >= 3 and
                                     l2_fields["t9_patched"] == 1,
        "l2_gear2_engine": l2_fields["adapt_max_gear"] == 2,
        "l2_adapt_writes": l2_fields["adapt_writes"] >= 1,
        "l2_gear2_56x104": (l2_fields["adapt_cur_gear"] != 2 or
                            (l2_fields["adapt_table_x"] == 56 and
                             l2_fields["adapt_table_y"] == 104)),
        "l2_t9_live_tuned": list(t9_live) in (list(T9_TUNED),
                                              list(T9_ORIG)),
        "b2_ready": ctl["b2_ready"] == 1,
        "b2_people_or_cand": (ctl["b2_people_calls"] +
                              ctl["b2_cand_calls"]) >= 1,

        # ---- release no-card-log invariants --------------------------
        "zero_af_file_writes": ctl["af_file_writes"] == 0,
        "zero_l2_writes": l2_fields["writes"] == 0,
        "zero_b2_writes": ctl["b2_writes"] == 0,
        "zero_boot_ok": ctl["boot_ok"] == 0,
        "zero_files_ok": ctl["files_ok"] == 0,
        "zero_files_fail": ctl["files_fail"] == 0,
        "zero_dumps": ctl["dumps"] == 0,
        "zero_z8br_card_files": z8br == [],
        "zero_z8br_card_bytes": not z8br_bytes,
        "ppl_probe_file_absent": len(ppl_files) == 0,
        "np2k_probe_file_absent": len(np2k_files) == 0,
        "np2k_dual_writes_zero": np2k_live_obs["dual"]["writes"] == 0,
        "np2k_dma_state_untouched": (
            np2k_live_obs["state_magic"] == 0 and
            np2k_live_obs["state_writes"] == 0),
        "np2k_v2_h1_inject_ok": (
            np2k_dual_obs["h1_ppl_mask"] == "0x713" and
            np2k_dual_obs["h1_ppl_w8"] == "0x713" and
            np2k_dual_obs["h1_bird_mask"] == "0x725" and
            np2k_dual_obs["h1_bird_w8"] == "0x725"),
        "np2k_v2_h2_h3_ui_zero_ok": (
            np2k_dual_obs["h2_ipu_cnt_untouched"] == 3 and
            np2k_dual_obs["h2_elf1f_cnt_zeroed"] == 0 and
            np2k_dual_obs["h3_elf20_cnt_zeroed"] == 0),
        "np2k_v2_skip_flags_ok": (
            np2k_dual_obs["h2_skip2"] == 1 and
            np2k_dual_obs["h3_skip3"] == 1),
        "np2k_v2_h1_diag_ok": (
            np2k_dual_obs["diag"]["h1_last_ctx"] ==
            int(np2k_dual_obs["h1_expect_ctx"], 16) and
            np2k_dual_obs["diag"]["h1_last_frame"] ==
            int(np2k_dual_obs["h1_expect_frame"], 16) and
            np2k_dual_obs["diag"]["h1_last_cfg"] ==
            int(np2k_dual_obs["h1_expect_cfg"], 16) and
            np2k_dual_obs["diag"]["h1_fail_mask"] == 0 and
            (np2k_dual_obs["diag"]["diag_flags"] & 0x7) == 0x7),
        "np2k_v2_h2_h3_diag_ok": (
            np2k_dual_obs["diag"]["cls_hits_1f"][0] >= 1 and
            np2k_dual_obs["diag"]["cls_hits_1f"][1] >= 1 and
            np2k_dual_obs["diag"]["cls_hits_1f"][2] >= 1 and
            np2k_dual_obs["diag"]["cls_hits_1f"][3] >= 1 and
            np2k_dual_obs["diag"]["cls_hits_1f"][4] == 0 and
            np2k_dual_obs["diag"]["peak_score_1f"] == 912 and
            np2k_dual_obs["diag"]["cls_hits_20"][0] >= 1 and
            np2k_dual_obs["diag"]["cls_hits_20"][7] >= 1 and
            np2k_dual_obs["diag"]["peak_score_20"] == 881),
        "np2k_v2_live_fusion_ok": (
            np2k_dual_obs["fuse"]["people_ret"] == 1 and
            np2k_dual_obs["fuse"]["people_p4"][0] == 0x0AC01020 and
            np2k_dual_obs["fuse"]["bird_ret"] == 1 and
            np2k_dual_obs["fuse"]["bird_p3"][0] == 4128 and
            np2k_dual_obs["fuse"]["bird_p3"][1] == 2752 and
            np2k_dual_obs["fuse"]["stats"][2] >= 1 and
            np2k_dual_obs["fuse"]["stats"][12] >= 1),
        "np2k_v2_upstream_ipu700_ok": (
            np2k_dual_obs["upstream"]["cold_weak_done0"] == 0 and
            np2k_dual_obs["upstream"]["cold_f1_done0"] == 0 and
            np2k_dual_obs["upstream"]["done0"] == 1 and
            np2k_dual_obs["upstream"]["done4"] == 1 and
            np2k_dual_obs["upstream"]["bkt_cnts"] == [1, 1, 1, 1, 0] and
            np2k_dual_obs["upstream"]["pose_guard"] == [0, 0, 1]),
        "np2k_live_fus1_upin_ok": (
            np2k_live_obs["magic"] == 0x564C504E and
            np2k_live_obs["fuse"][2] >= 1 and
            np2k_live_obs["fuse"][12] >= 1 and
            np2k_live_obs["upin"][1] >= 1 and
            np2k_live_obs["upin"][2] >= 1),
        "np2k_live_dual_fields_ok": (
            np2k_live_obs["dual"]["h1_hits"] >= 2 and
            np2k_live_obs["dual"]["h1_launch_1f"] >= 1 and
            np2k_live_obs["dual"]["h1_launch_20"] >= 1 and
            np2k_live_obs["dual"]["np2k_ptr0"] == 0x0E19421800 and
            np2k_live_obs["dual"]["stream_w"] == 384 and
            np2k_live_obs["dual"]["stream_h"] == 256 and
            np2k_live_obs["dual"]["last_1f_count"] == 3 and
            np2k_live_obs["dual"]["last_20_count"] == 2 and
            np2k_live_obs["dual"]["peak_score_1f"] >= 912 and
            np2k_live_obs["dual"]["peak_score_20"] >= 881),
        "elf3_tables_exact": elf3_obs.get("ok") is True,
        "card_only_stock_nikon": not unexpected,
        "fsck_exit_0": fsck["fsck_exit"] == 0,
        "fsck_no_errors": fsck["fsck_exit"] == 0,

        # ---- firmware / runtime identity -----------------------------
        "runtime_identity_05_11_00": runtime_id == IDENTITY.encode(),
        "npd_el1_hook14_shadow_8": (
            npd_el1_obs.get("magic") == "0x5353504E" and
            npd_el1_obs.get("total_h14_frames", 0) >= 8 and
            npd_el1_obs.get("total_windows_eval", 0) >= 128 and
            npd_el1_obs.get("ring_count_after_h14", 0) >= 8 and
            npd_el1_obs.get("total_hook_ticks_sum", 0) > 0),
        "npd_cpu1_flushed_shadow": (
            1 <= npd_el1_obs.get("writes_after_flush", 0) <= 30 and
            npd_el1_obs.get("flushing_after_flush") == 0),
        "npd_card_file_exact_62472": (
            npd_files == ["Z8NPDSHD.BIN"] and
            npd_parsed.get("bytes") == 62472 and
            npd_parsed.get("rc") == 0),
        "hook14_npd_site_bl": (
            int.from_bytes(hook_words["0x40e2c1a4"], "little") >> 26) == 0x25,
        # ---- 04.72 Pure Hardware NPU+IPU: CPU1 service live, CPU2 untouched --
        "cpu1_service_task_live": (ctl["slim_task_id"] != 0 and
                                   ctl["slim_smp_spawned"] == 1 and
                                   ctl["slim_heartbeat"] > 0 and
                                   ctl["af_slim_cpu"] == 1),
        "cpu2_untouched_zero_veto": (ctl["veto_task_id"] == 0 and
                                     ctl["veto_smp_spawned"] == 0 and
                                     ctl["veto_heartbeat"] == 0 and
                                     ctl["af_veto_worker_alive"] == 0),
        # ---- 04.53.01 P0 Auto-Sleep ----------------------------------
        "p0_warm_false_zero": ctl["p0_warm_false"] == 0,
        "p0_dup_spawn_zero": ctl["p0_dup_spawn"] == 0,
        "p0_spawn_guard_released": ctl["p0_spawn_guard"] == 0,
        "p0_veto_guard_released": ctl["p0_veto_guard"] == 0,
        "p0_lv_on_active": ctl["p0_lv_on"] == 1,
        "p0_epoch_generation": ctl["p0_epoch"] >= 1,
        "p0_l2_buf_ptr_zero": ctl["l2_buf_ptr"] == "0x0",
        "p0_b2_file_ptr_zero": ctl["b2_file_ptr"] == "0x0",
        "probe_bytes": len(probe) == int(manifest["probe"]["bytes"]),
        "probe_sha256": sha(probe) == manifest["probe"]["sha256"],
        "probe_tail_zero": not any(probe_tail),
        "second_128k_zero": not any(alias),
        "sixteen_hooks_exact": hook_ok,
        "s1_site_b": (
            int.from_bytes(hook_words["0x40e15fbc"], "little") >> 26) == 0x05,
        "retired_stock_sites": stock_ok,
        "gui_theme_stock": gui_word == 0xD2957209,
        "zero_exceptions": not (g.data.get("exceptions") or []),
    }
    model_failed = [c for c in (g.data.get("checks") or [])
                    if not c.get("passed", True)]
    checks["model_checks_pass"] = len(model_failed) == 0
    failed = [k for k, v in checks.items() if not v]
    status = "PASS" if not failed else "FAIL"
    report = {
        "schema": "z8-probe-0512-npd-clean-rescue-partC/v1",
        "status": status,
        "stage": "REL0512_NPD_CLEAN_RESCUE",
        "part": "C",
        "npd_el1": npd_el1_obs,
        "npd_card_parsed": npd_parsed,
        "np2k_dual_el1": np2k_dual_obs,
        "np2k_live_el1": np2k_live_obs,
        "elf3": elf3_obs,
        "firmware": {"path": str(args.firmware), "bytes": args.firmware.stat().st_size,
                     "sha256": firmware_sha, "identity": IDENTITY},
        "runtime_identity": runtime_id.decode("ascii", "replace"),
        "card": {"path": str(card), "seed": stock_seed,
                 "entries": sorted(entries),
                 "z8br_files": z8br, "ppl_probe_ok": False,
                 "unexpected": unexpected, "fsck": fsck},
        "control": ctl,
        "control_after_boot": after_boot,
        "control_before_injection": control_before_injection,
        "l2": l2_fields,
        "r19": r19_fields,
        "table09_live": {"va": hex(T9_VA), "words": list(t9_live)},
        "hooks": hook_live,
        "stock_sites": stock_live,
        "injection": injection,
        "af_cycle": af_cycle,
        "body_cycle": body_cycle,
        "veto_cycle": veto_cycle,
        "b2_injection": b2_injection,
        "model_checks": {"total": len(g.data.get("checks") or []),
                         "failed": [c.get("name") for c in model_failed]},
        "checks": checks,
        "passed": sum(1 for v in checks.values() if v),
        "total": len(checks),
        "failed": failed,
    }
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": status, "passed": report["passed"],
                      "total": report["total"], "failed": failed,
                      "card_entries": sorted(entries)}, indent=2))
    return 0 if status == "PASS" else 1

if __name__ == "__main__":
    raise SystemExit(main())
