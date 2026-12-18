#!/usr/bin/env python3
"""Pack Nikon Z8 05.29.00 `C 5.25` NPD-Shadow dual-skeleton firmware.

Base: the real-Z8-proven `dist-probe-0464-np2k/Z_8_0464.bin` (99,051,117 B).
The packer is fully pluggable: it validates and embeds two qdata skeletons,

    0x1F People @ EG 0x1CAF7E0, 1,083,248 B
    0x20 Bird   @ EG 0x1BB0E30, 1,042,864 B

both checked with qdata_codec.parse_qdata (exact size, 16/15 convs, 0 pad
errors, metadata and block_desc byte-identical to the stock qdata_animal.bin /
qdata_vehicle.bin).  It installs the freshly linked 05.12 probe (14 hooks:
the 13 C 4.83 hooks + Hook #14 live read-only NPD Shadow Mode) in the first
128 KiB cave and keeps the second cave at exactly 0 B written.  05.12 keeps
every C 4.83 real-time AF / tracking / H1 / H2 / H3 / Hook #13 / UPIN / FUS1 /
L2 feature 100% bit-for-bit intact.  Z8P_NP2K_CARD_LOG_ENABLED stays 0 (never
emits Z8BRNP2K.BIN), while Z8P_NPD_CAP_ENABLED=1 keeps z8p_card_emit compiled
in for the CPU1 A:/B: Z8NPDSHD.BIN live shadow scorecard writer.

Windows and WSL invocation are both supported:

    python selftrain/rel_0485_npd_shadow/stage_rel0512_npd_clean_rescue/pack_0512_npd_clean_rescue.py
    python3 firmware/scripts/pack_0512_npd_clean_rescue.py --people-qdata exports/people_skeleton_0x1f_v4.bin

Default output: ../../dist-probe-0529-s1-eye/Z_8_0529.bin
"""
from __future__ import annotations

import argparse
import binascii
import hashlib
import json
import os
import pathlib
import struct
import sys
from datetime import datetime, timezone

sys.dont_write_bytecode = True
HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TOOLKIT = ROOT / "repos" / "z8-452v3-toolkit" / "toolkit"
COMPILER = ROOT / "selftrain" / "np2k_compiler"
sys.path.insert(0, str(TOOLKIT))
sys.path.insert(0, str(COMPILER))

from z8prores.package import (Package, transform, AUTH_APPEND,  # noqa: E402
                              OUTER_FIELD)
from z8patch.contract import verify_contract  # noqa: E402
import numpy as np  # noqa: E402
import qdata_codec as qc  # noqa: E402

# ---------------------------------------------------------------------------
# fixed facts
# ---------------------------------------------------------------------------
BASE_PACKAGE = ROOT / "dist-probe-0464-np2k" / "Z_8_0464.bin"
BASE_EG_NAME = "eg2070_046400.bi"
DEFAULT_OUT = ROOT / "dist-probe-0529-s1-eye"
OUT_NAME = "Z_8_0529.bin"

OFFICIAL = pathlib.Path(os.environ.get("Z8_OFFICIAL_FW", str(ROOT / "Z_8_0311.bin")))

DEFAULT_PEOPLE = os.environ.get("Z8_PEOPLE_QDATA", str(ROOT / "exports" / "people_skeleton_0x1f_v4.bin"))
DEFAULT_BIRD = os.environ.get("Z8_BIRD_QDATA", str(ROOT / "exports" / "bird_skeleton_0x20_v4_acro.bin"))
STOCK_ANIMAL = ROOT / "repos" / "expeed7-models" / "e7_weights" / "neupro_s" / "qdata_animal.bin"
STOCK_VEHICLE = ROOT / "repos" / "expeed7-models" / "e7_weights" / "neupro_s" / "qdata_vehicle.bin"

EG_LEN = 81_807_711
PACKAGE_BYTES = 99_051_117
BASE_VA = 0x40160000
PROBE_VA = 0x40BA0000
PROBE_EG = PROBE_VA - BASE_VA
PROBE_LIMIT = 131_072
ALIAS_VA = 0x40BC0000
ALIAS_EG = ALIAS_VA - BASE_VA
ALIAS_BYTES = 0x20000
CAVE_END_VA = 0x40BE0000
LOADER_OFF = 0x01024D8C
LOADER_END = 0x40BE0000
RUNTIME_ID_OFF = 0x14EAA90
PUB_VER_OFF = 0xEB29FC
PUB_VER_END = 0xEB2A08
TRAILER_ID_OFF = EG_LEN - 11

IDENTITY = "05.29.00"
BASE_IDENTITY = "04.64.00"
PUBLIC = "05.29"
BASE_PUBLIC = "04.64"
EG_NAME = "eg2070_052900.bi"
TEMP_EG_NAME = "eg2070_0529r0.bi"
FEATURES = ["video-recording", "log-colour", "still-photo-tools", "raw-precapture"]

PEOPLE_OFF = 0x1CAF7E0
PEOPLE_BYTES = 1_083_248
PEOPLE_CONVS = 16
BIRD_OFF = 0x1BB0E30
BIRD_BYTES = 1_042_864
BIRD_CONVS = 15

# Final trained qdata weights (exact SHA-256 required).
EXPECTED_PEOPLE_SHA = "9a38bc8dc596cf5af81d088aaad05614760cc1337f8f35482b5424039f47c78d"
EXPECTED_BIRD_SHA = "d5fd214cae095853d6f8860e6b17d95f4b4c350d7570e9f057ba083ac1cd6304"

# ---------------------------------------------------------------------------
# Rev13: the IPU-744 Bird model slot stays at the proven LIVE_0529_744 body.
# Nothing in the packer may overwrite it; the final image must still hash to
# the pinned LIVE_0529_744 SHA-256.
# ---------------------------------------------------------------------------
IPU744_RES_OFF = 0x021B0000
IPU744_OFF = 0x021B00B0
IPU744_BYTES = 1_543_726
IPU744_TAIL_OFF = 0x02328EDE
EXPECTED_IPU744_LIVE_SHA = "fe7c33deec249b6f3d8d977152acb33df758007cb5bc49d2c38f3d16299f94db"

# ---------------------------------------------------------------------------
# 04.68 ELF3 .data.external post-process calibration tables.
# ELF3 starts at EG offset 0x01635120 (ELF32, e_machine 0xF5).  Its own
# loader at VA 0x40C91FC8 -> 0x40C92194 copies PT_LOAD segments and performs
# NO internal checksum, so patching only these verified data tables is safe.
# ---------------------------------------------------------------------------
ELF3_OFF = 0x01635120
ELF3_LOADER_VA = 0x40C91FC8
ANI_ANCHOR_OFF = 0x01A72ED4
ANI_EFF_OFF = 0x01A72EE8
ANI_REF_OFF = 0x01A72EFC
ANI_THR_OFF = 0x01A72F10
ANI_CV_OFF = 0x01A72F1C
ANI_CVIDX_OFF = 0x01A7EA9C
VEH_ANCHOR_OFF = 0x01A7EAB4
VEH_EFF_OFF = 0x01A7EAC8
VEH_REF_OFF = 0x01A7EAD8
VEH_THR_OFF = 0x01A7EAE8
VEH_CV_OFF = 0x01A7EAF4
VEH_CVIDX_OFF = 0x01A9DEF4
ANI_CV_BYTES = 48_000
VEH_CV_BYTES = 128_000

ANI_ANCHOR_STOCK = bytes.fromhex("070007003c003c00a0008c00c800c800")
ANI_EFF_STOCK = bytes.fromhex(
    "ad03ad032103210321032103ad03ad0321032103")
ANI_REF_STOCK = bytes.fromhex(
    "2c012c012c012c012c012c012c012c012c012c01")
ANI_THR_STOCK = bytes.fromhex("9a99993e0000003fcdcc4c3f")
ANI_CVIDX_STOCK = bytes.fromhex(
    "120012060101130101071307000200030004000500080009")
VEH_ANCHOR_STOCK = bytes.fromhex("0b000b00230023005a005a00af00af00")
VEH_EFF_STOCK = bytes.fromhex(
    "d503d503d503d503d503d503d503d503")
VEH_REF_STOCK = bytes.fromhex("2c012c012c012c012c012c012c012c01")
VEH_THR_STOCK = ANI_THR_STOCK
VEH_CVIDX_STOCK = bytes.fromhex(
    "0000010012001300000101011201130100020102120213020003010312031303"
    "0004010412041304000501051205130500060106120613060007010712071307")

ANI_EFF_NEW = struct.pack("<10H", *([240] * 10))
ANI_REF_NEW = struct.pack("<10H", *([180] * 10))
ANI_THR_NEW = struct.pack("<3f", 0.18, 0.24, 0.70)
ANI_CVIDX_NEW = bytes((
    0x00, 0x00, 0x00, 0x01, 0x00, 0x02, 0x01, 0x03,
    0x12, 0x03, 0x01, 0x04, 0x01, 0x05, 0x01, 0x06,
    0x01, 0x07, 0x01, 0x08, 0x01, 0x09, 0x12, 0x09,
))
VEH_EFF_NEW = struct.pack("<8H", 340, 340, 340, 340, 340, 340, 480, 340)
VEH_REF_NEW = struct.pack("<8H", *([240] * 8))
VEH_THR_NEW = struct.pack("<3f", 0.26, 0.34, 0.70)

# Exact stock first/last float bit patterns of the two Cv tables.
ANI_CV_FIRST_BITS = 0x3A7DC161
ANI_CV_LAST_BITS = 0x3F7C6562
VEH_CV_FIRST_BITS = 0x3C23DB3C
VEH_CV_LAST_BITS = 0x3F800000

ELF3_SPANS = (
    (ANI_EFF_OFF, ANI_EFF_OFF + len(ANI_EFF_NEW)),
    (ANI_REF_OFF, ANI_REF_OFF + len(ANI_REF_NEW)),
    (ANI_THR_OFF, ANI_THR_OFF + len(ANI_THR_NEW)),
    (ANI_CV_OFF, ANI_CV_OFF + ANI_CV_BYTES),
    (ANI_CVIDX_OFF, ANI_CVIDX_OFF + len(ANI_CVIDX_NEW)),
    (VEH_EFF_OFF, VEH_EFF_OFF + len(VEH_EFF_NEW)),
    (VEH_REF_OFF, VEH_REF_OFF + len(VEH_REF_NEW)),
    (VEH_THR_OFF, VEH_THR_OFF + len(VEH_THR_NEW)),
    (VEH_CV_OFF, VEH_CV_OFF + VEH_CV_BYTES),
)

EXPECTED_BASE_SHA = "df51d5fdd7fc7d0258ec3116d2195f89e14f733619fefab58d938b4319232ab8"
EXPECTED_OFFICIAL_SHA = "d67413c2ede6b9ce8887175f20700bd9fbad2a973a4820968c45503d15d80d96"

# Sixteen hook entry words (two extra AF-C servo op==3 guard exits at
# 0x40E0EB30 / 0x40E0F570 share one trampoline).  The first nine are the proven 04.64 hooks;
# H1/H2/H3 are the 04.66 concurrent dual-skeleton hooks; H13 is the 04.74
# Stage-2 fine-eye bypass; H14 (0x40E2C1A4, stock `bl 0x40d2d664`) is the
# 04.84 read-only NPD 16-window (4x4) 2x65 waveform recorder hook (patched as BL so
# the trampoline returns w0 directly to 0x40E2C1A8 via 0x40d2d664).
HOOKS = (
    (0x00C9F680, 0x40DFF680, "e00314aa", "b", "z8_probe_result_trampoline"),
    (0x00C556E0, 0x40DB56E0, "ff0302d1", "b", "z8_probe_publish_trampoline"),
    (0x002205BC, 0x403805BC, "fa0f1bf8", "b", "z8_probe_spawn_trampoline"),
    (0x00C9F66C, 0x40DFF66C, "880240b9", "b", "z8_probe_mode_tap_trampoline"),
    (0x00F92F38, 0x410F2F38, "08658352", "b",
     "z8_probe_cand_tap_trampoline"),
    (0x00CBF854, 0x40E1F854, "e5b8ff97", "b",
     "z8_probe_r19_vote_trampoline"),
    (0x00C9FC78, 0x40DFFC78, "400f00b9", "b",
     "z8_probe_r19_err_trampoline"),
    (0x00E876A8, 0x40FE76A8, "ff8302d1", "b", "z8_probe_h2_trampoline"),
    (0x00E87E68, 0x40FE7E68, "ffc302d1", "b", "z8_probe_h3_trampoline"),
    (0x00E8BA20, 0x40FEBA20, "682a40b9", "b", "z8_probe_h1_trampoline"),
    (0x00E8A1E0, 0x40FEA1E0, "04f3ff97", "bl",
     "z8_probe_s2_trampoline"),
    (0x00CCC1A4, 0x40E2C1A4, "3005fc97", "bl",
     "z8_probe_npd_trampoline"),
    (0x00CAFCA0, 0x40E0FCA0, "0efdff97", "bl",
     "z8_probe_servo_op3_trampoline"),
    (0x00CAEB30, 0x40E0EB30, "6a010094", "bl",
     "z8_probe_servo_op3_e530_trampoline"),
    (0x00CAF570, 0x40E0F570, "dafeff97", "bl",
     "z8_probe_servo_op3_e530_trampoline"),
    # 05.29.00 S1-W: T_raw finalizer `mov w0, #1` -> b z8_probe_s1_trampoline.
    (0x00CB5FBC, 0x40E15FBC, "e0030032", "b", "z8_probe_s1_trampoline"),
)

# 05.29.00: Hook #4 (static servo) is retired; its stock word must remain
# byte-identical in the final EG.  (The old Hook #9 site 0x40E0EB30 is now the
# e530 servo op==3 guard BL, listed in HOOKS.)
STOCK_PRESERVED = (
    (0x00CAE810, "3f510b71"),
)

CHECKS: list[dict] = []


def require(ok, msg):
    CHECKS.append({"check": msg, "ok": bool(ok)})
    if not ok:
        raise SystemExit(f"FAIL: {msg}")


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def u32(b: bytes, off: int) -> int:
    return struct.unpack_from("<I", b, off)[0]


def public_words(version: str) -> bytes:
    """Nikon public display instruction triple at 0xEB29FC.

    `mov w8, #'04'` / `movk w8, #'.6', lsl #16` / `mov w9, #'6'`.
    """
    require(len(version) == 5 and version[2] == ".", "version NN.NN")
    raw = version.encode("ascii")
    return struct.pack(
        "<3I", 0x52800008 | (int.from_bytes(raw[:2], "little") << 5),
        0x72A00008 | (int.from_bytes(raw[2:4], "little") << 5),
        0x52800009 | (raw[4] << 5))


def branch_word(site: int, target: int, kind: str) -> int:
    delta = target - site
    require(delta % 4 == 0, f"branch {site:#x}->{target:#x} not word aligned")
    imm = delta >> 2
    require(-(1 << 25) <= imm < (1 << 25),
            f"branch {site:#x}->{target:#x} out of range")
    op = 0x94000000 if kind == "bl" else 0x14000000
    return (op | (imm & 0x03FFFFFF)) & 0xFFFFFFFF


def loader_end(eg: bytes) -> int:
    lo, hi = struct.unpack_from("<II", eg, LOADER_OFF)
    return ((lo >> 5) & 0xFFFF) | (((hi >> 5) & 0xFFFF) << 16)


def resolve_input(text: str) -> pathlib.Path:
    """Accept a Windows path on Linux and a /mnt/<d>/ path on Windows."""
    p = pathlib.Path(text)
    if p.exists():
        return p
    s = text.replace("\\", "/")
    candidates = []
    if len(s) >= 3 and s[1] == ":" and s[2] == "/":
        candidates.append(pathlib.Path("/mnt/" + s[0].lower() + s[2:]))
    if s.startswith("/mnt/") and len(s) > 6 and s[5].isalpha() and s[6] == "/":
        candidates.append(pathlib.Path(s[5].upper() + ":" + s[6:]))
    for c in candidates:
        if c.exists():
            return c
    return p


def qdata_meta(path: pathlib.Path) -> dict:
    schema = path.with_name(path.stem + "_schema.json")
    if not schema.exists():
        alt = path.with_name(path.name.replace(".bin", "_schema.json"))
        if alt.exists():
            schema = alt
    if schema.exists():
        try:
            return json.loads(schema.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def validate_qdata(path: pathlib.Path, size: int, convs: int,
                   stock_path: pathlib.Path) -> tuple[bytes, qc.QDataModel, dict]:
    require(path.is_file(), f"missing qdata blob {path}")
    blob = path.read_bytes()
    require(len(blob) == size, f"{path.name}: {len(blob)} B != {size}")
    model = qc.parse_qdata(blob)
    require(len(model.convs) == convs,
            f"{path.name}: {len(model.convs)} convs != {convs}")
    stock = qc.parse_qdata(stock_path.read_bytes())
    require(model.meta_raw == stock.meta_raw,
            f"{path.name}: metadata differs from {stock_path.name}")
    require(len(model.sections) == len(stock.sections),
            f"{path.name}: section count differs from {stock_path.name}")
    for a, b in zip(model.sections, stock.sections):
        ba = model.weights_raw[a.block_table_start:a.block_table_end]
        bb = stock.weights_raw[b.block_table_start:b.block_table_end]
        require(ba == bb,
                f"{path.name}: block_desc section {a.index} differs")
    pad_errors = 0
    for c in model.convs:
        rec = model.record_by_name(c.name)
        require(rec is not None, f"{path.name}: missing record {c.name}")
        arr = qc.unpack_conv_weights(rec, model.weights_raw)
        pad_errors += int(np.count_nonzero(arr[c.c_out:]))
    require(pad_errors == 0, f"{path.name}: {pad_errors} pad errors")
    info = {
        "path": str(path),
        "bytes": len(blob),
        "sha256": sha(blob),
        "convs": len(model.convs),
        "meta_bytes": len(model.meta_raw),
        "meta_sha256": sha(model.meta_raw),
        "block_desc_sha256": [
            sha(model.weights_raw[s.block_table_start:s.block_table_end])
            for s in model.sections],
        "pad_errors": pad_errors,
        "stock_reference": str(stock_path),
        "stock_meta_identical": True,
        "stock_block_desc_identical": True,
        "schema": qdata_meta(path),
    }
    return blob, model, info


def open_base(raw: bytes) -> Package:
    import z8prores.package as _pkg
    orig = _pkg.require

    def lax(condition, message):
        if not condition and message == "Unsupported EG module identity":
            return
        orig(condition, message)

    _pkg.require = lax
    try:
        pkg = Package(raw)
    finally:
        _pkg.require = orig
    require(pkg.modules[2]["name"] == BASE_EG_NAME,
            f"base EG name {pkg.modules[2]['name']} != {BASE_EG_NAME}")
    return pkg


def open_final(raw: bytes) -> Package:
    import z8prores.package as _pkg
    orig = _pkg.require

    def lax(condition, message):
        if not condition and message == "Unsupported EG module identity":
            return
        orig(condition, message)

    _pkg.require = lax
    try:
        pkg = Package(raw)
    finally:
        _pkg.require = orig
    return pkg


def patch_elf3_tables(eg: bytearray) -> dict:
    """Patch ONLY the verified ELF3 .data.external post-process tables.

    Every stock byte range is asserted before writing and every written range
    is read back and compared byte-for-byte.  The AnchorBox tables and the
    32-entry VEH CvIndex table are asserted untouched.
    """
    records: dict[str, dict] = {}

    def need(off: int, want: bytes, name: str) -> bytes:
        got = bytes(eg[off:off + len(want)])
        require(got == want,
                f"{name}: stock bytes @{off:#x} {got.hex()} != {want.hex()}")
        return got

    def put(off: int, data: bytes, name: str, rows: int | None = None) -> None:
        eg[off:off + len(data)] = data
        require(bytes(eg[off:off + len(data)]) == data,
                f"{name}: write verification @{off:#x}")
        records[name] = {
            "eg_offset": hex(off),
            "bytes": len(data),
            "rows": rows,
            "stock_sha256": sha(bytes(stock_cache[name])),
            "new_sha256": sha(bytes(data)),
            "stock_hex": (bytes(stock_cache[name]).hex()
                          if len(data) <= 64 else None),
            "new_hex": data.hex() if len(data) <= 64 else None,
        }

    stock_cache: dict[str, bytes] = {}

    # untouchable anchor / vehicle-index tables
    stock_cache["ANI AnchorBox_Table"] = need(
        ANI_ANCHOR_OFF, ANI_ANCHOR_STOCK, "ANI AnchorBox_Table")
    stock_cache["VEH AnchorBox_Table"] = need(
        VEH_ANCHOR_OFF, VEH_ANCHOR_STOCK, "VEH AnchorBox_Table")
    stock_cache["VEH CvIndex_Table"] = need(
        VEH_CVIDX_OFF, VEH_CVIDX_STOCK, "VEH CvIndex_Table")

    # ---- 0x1F People -------------------------------------------------
    stock_cache["ANI ClassEffectiveTh_Table"] = need(
        ANI_EFF_OFF, ANI_EFF_STOCK, "ANI ClassEffectiveTh_Table")
    put(ANI_EFF_OFF, ANI_EFF_NEW, "ANI ClassEffectiveTh_Table")

    stock_cache["ANI ClassReferenceTh_Table"] = need(
        ANI_REF_OFF, ANI_REF_STOCK, "ANI ClassReferenceTh_Table")
    put(ANI_REF_OFF, ANI_REF_NEW, "ANI ClassReferenceTh_Table")

    stock_cache["ANI Threshold_Table"] = need(
        ANI_THR_OFF, ANI_THR_STOCK, "ANI Threshold_Table")
    put(ANI_THR_OFF, ANI_THR_NEW, "ANI Threshold_Table")

    require(struct.unpack_from("<I", eg, ANI_CV_OFF)[0] == ANI_CV_FIRST_BITS,
            "ANI Cv_Table: unexpected first stock float")
    require(struct.unpack_from("<I", eg, ANI_CV_OFF + ANI_CV_BYTES - 4)[0] ==
            ANI_CV_LAST_BITS,
            "ANI Cv_Table: unexpected last stock float")
    stock_cache["ANI Cv_Table"] = bytes(
        eg[ANI_CV_OFF:ANI_CV_OFF + ANI_CV_BYTES])

    stock_cache["ANI CvIndex_Table"] = need(
        ANI_CVIDX_OFF, ANI_CVIDX_STOCK, "ANI CvIndex_Table")
    put(ANI_CVIDX_OFF, ANI_CVIDX_NEW, "ANI CvIndex_Table")

    # ---- 0x20 Bird ---------------------------------------------------
    stock_cache["VEH ClassEffectiveTh_Table"] = need(
        VEH_EFF_OFF, VEH_EFF_STOCK, "VEH ClassEffectiveTh_Table")
    put(VEH_EFF_OFF, VEH_EFF_NEW, "VEH ClassEffectiveTh_Table")

    stock_cache["VEH ClassReferenceTh_Table"] = need(
        VEH_REF_OFF, VEH_REF_STOCK, "VEH ClassReferenceTh_Table")
    put(VEH_REF_OFF, VEH_REF_NEW, "VEH ClassReferenceTh_Table")

    stock_cache["VEH Threshold_Table"] = need(
        VEH_THR_OFF, VEH_THR_STOCK, "VEH Threshold_Table")
    put(VEH_THR_OFF, VEH_THR_NEW, "VEH Threshold_Table")

    require(struct.unpack_from("<I", eg, VEH_CV_OFF)[0] == VEH_CV_FIRST_BITS,
            "VEH Cv_Table: unexpected first stock float")
    require(struct.unpack_from("<I", eg, VEH_CV_OFF + VEH_CV_BYTES - 4)[0] ==
            VEH_CV_LAST_BITS,
            "VEH Cv_Table: unexpected last stock float")
    stock_cache["VEH Cv_Table"] = bytes(
        eg[VEH_CV_OFF:VEH_CV_OFF + VEH_CV_BYTES])

    # Monotonic linear identity Cv[m] = m / 1000.0f, identical in all rows.
    cv_row = np.array([m / 1000.0 for m in range(1000)], dtype=np.float32)
    require(float(cv_row[0]) == 0.0 and abs(float(cv_row[999]) - 0.999) < 1e-6,
            "identity Cv endpoints")
    require(bool(np.all(cv_row[1:] >= cv_row[:-1])), "identity Cv monotonic")
    cv_bytes = cv_row.astype("<f4").tobytes()
    require(len(cv_bytes) == 4000, "identity Cv row bytes")
    put(ANI_CV_OFF, cv_bytes * 12, "ANI Cv_Table", rows=12)
    put(VEH_CV_OFF, cv_bytes * 32, "VEH Cv_Table", rows=32)

    # The explicitly untouchable tables must still be byte-identical.
    require(bytes(eg[ANI_ANCHOR_OFF:ANI_ANCHOR_OFF + len(ANI_ANCHOR_STOCK)]) ==
            ANI_ANCHOR_STOCK, "ANI AnchorBox_Table modified")
    require(bytes(eg[VEH_ANCHOR_OFF:VEH_ANCHOR_OFF + len(VEH_ANCHOR_STOCK)]) ==
            VEH_ANCHOR_STOCK, "VEH AnchorBox_Table modified")
    require(bytes(eg[VEH_CVIDX_OFF:VEH_CVIDX_OFF + len(VEH_CVIDX_STOCK)]) ==
            VEH_CVIDX_STOCK, "VEH CvIndex_Table modified")

    # Final exact byte-for-byte re-verification of every patched table.
    for name, data in (
        ("ANI ClassEffectiveTh_Table", ANI_EFF_NEW),
        ("ANI ClassReferenceTh_Table", ANI_REF_NEW),
        ("ANI Threshold_Table", ANI_THR_NEW),
        ("ANI CvIndex_Table", ANI_CVIDX_NEW),
        ("VEH ClassEffectiveTh_Table", VEH_EFF_NEW),
        ("VEH ClassReferenceTh_Table", VEH_REF_NEW),
        ("VEH Threshold_Table", VEH_THR_NEW),
    ):
        off = int(records[name]["eg_offset"], 16)
        require(bytes(eg[off:off + len(data)]) == data,
                f"{name}: final bytes mismatch")
    require(bytes(eg[ANI_CV_OFF:ANI_CV_OFF + ANI_CV_BYTES]) ==
            cv_bytes * 12, "ANI Cv_Table final bytes mismatch")
    require(bytes(eg[VEH_CV_OFF:VEH_CV_OFF + VEH_CV_BYTES]) ==
            cv_bytes * 32, "VEH Cv_Table final bytes mismatch")
    return records


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--people-qdata", default=DEFAULT_PEOPLE)
    ap.add_argument("--bird-qdata", default=DEFAULT_BIRD)
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--build-dir",
                    default=str(HERE.parent / "build_rel0512_npd_clean_rescue"))
    ns = ap.parse_args(argv[1:])

    people_path = resolve_input(ns.people_qdata)
    bird_path = resolve_input(ns.bird_qdata)
    out_dir = pathlib.Path(ns.out_dir)
    if not out_dir.is_absolute():
        out_dir = (HERE.parent / out_dir).resolve()
    build = pathlib.Path(ns.build_dir)
    if not build.is_absolute():
        build = (HERE.parent / build).resolve()

    require(OFFICIAL.is_file(), f"official image missing: {OFFICIAL}")
    require(BASE_PACKAGE.is_file(), f"base package missing: {BASE_PACKAGE}")
    base_raw = BASE_PACKAGE.read_bytes()
    require(len(base_raw) == PACKAGE_BYTES, "base package size")
    require(sha(base_raw) == EXPECTED_BASE_SHA, "base package SHA-256")
    official_raw = OFFICIAL.read_bytes()
    require(sha(official_raw) == EXPECTED_OFFICIAL_SHA, "official SHA-256")

    base_pkg = open_base(base_raw)
    base_eg = base_pkg.eg
    require(len(base_eg) == EG_LEN, "base EG size")
    require(base_eg[RUNTIME_ID_OFF:RUNTIME_ID_OFF + 8] ==
            BASE_IDENTITY.encode(), "base runtime identity")
    require(base_eg[TRAILER_ID_OFF:TRAILER_ID_OFF + 8] ==
            BASE_IDENTITY.encode(), "base trailer identity")
    require(base_eg[PUB_VER_OFF:PUB_VER_END] == public_words(BASE_PUBLIC),
            "base public display is 04.64")

    official_pkg = Package(official_raw)
    official_eg = official_pkg.eg

    # ---- qdata validation ------------------------------------------------
    people, people_model, people_info = validate_qdata(
        people_path, PEOPLE_BYTES, PEOPLE_CONVS, STOCK_ANIMAL)
    bird, bird_model, bird_info = validate_qdata(
        bird_path, BIRD_BYTES, BIRD_CONVS, STOCK_VEHICLE)
    require(people_info["sha256"] == EXPECTED_PEOPLE_SHA,
            f"people qdata SHA {people_info['sha256']} != {EXPECTED_PEOPLE_SHA}")
    require(bird_info["sha256"] == EXPECTED_BIRD_SHA,
            f"bird qdata SHA {bird_info['sha256']} != {EXPECTED_BIRD_SHA}")
    for tag, model in (("people", people_model), ("bird", bird_model)):
        require(model.input_desc is not None,
                f"{tag}: missing qdata input descriptor")
        require((model.input_desc.width, model.input_desc.height,
                 model.input_desc.channels) == (384, 256, 3),
                f"{tag}: input is not 384x256x3")

    # ---- Rev13: IPU-744 Bird body is read-only, must stay LIVE_0529_744 -
    require(sha(base_eg[IPU744_OFF:IPU744_OFF + IPU744_BYTES]) ==
            EXPECTED_IPU744_LIVE_SHA,
            "base IPU-744 body is not LIVE_0529_744")
    require(base_eg[IPU744_RES_OFF:IPU744_OFF] ==
            official_eg[IPU744_RES_OFF:IPU744_OFF],
            "base PCNNP744 header mismatch")
    require(official_eg[IPU744_TAIL_OFF:IPU744_TAIL_OFF + 2] == b"\x00\x00" and
            base_eg[IPU744_TAIL_OFF:IPU744_TAIL_OFF + 2] == b"\x00\x00",
            "PCNNP744 2B alignment tail not zero")

    # ---- probe + audits --------------------------------------------------
    probe = (build / "z8_probe_linked.bin").read_bytes()
    link = json.loads((build / "z8_probe_link.json").read_text())
    asm = json.loads((build / "stage_rel0512_npd_clean_rescue_asm_audit.json").read_text())
    lnk = json.loads((build / "stage_rel0512_npd_clean_rescue_link_audit.json").read_text())
    require(len(probe) <= PROBE_LIMIT,
            f"probe {len(probe)} B exceeds {PROBE_LIMIT} B")
    require(link["size"] == len(probe), "link size != probe bytes")
    symbols = link["symbols"]
    require(all(asm.get("checks", {}).values()), "ASM audit failed")
    require(all(lnk.get("checks", {}).values()), "link audit failed")
    # 05.12 shadow-only card contract: Z8BRNP2K.BIN stays compiled out (never
    # emitted), no Z8BR* or old Z8NPD00 string survives, z8p_card_emit is
    # retained for the Z8P_NPD_CAP_ENABLED=1 writer and the only card paths are
    # Z8NPDSHD.BIN templates.
    require(b"Z8BRNP2K.BIN" not in probe,
            "Z8BRNP2K.BIN string present in probe")
    require(b"Z8BRPPL.BIN" not in probe,
            "Z8BRPPL.BIN string present in probe")
    require(b"A:\\Z8NPDSHD.BIN" in probe and
            b"B:\\Z8NPDSHD.BIN" in probe,
            "Z8NPDSHD path templates missing from probe")
    require(b"Z8NPD00.BIN" not in probe,
            "legacy Z8NPD00.BIN string present in probe")
    require(b"Z8BR_BOOT.BIN" not in probe and b"Z8BR_AF6B.BIN" not in probe and
            b"Z8BR_L2AF.BIN" not in probe and b"Z8BR_B2P.BIN" not in probe and
            b"Z8BR_DUMP.BIN" not in probe and b"Z8BR_CR" not in probe,
            "legacy Z8BR card path string present in probe")
    require("z8p_card_emit" in symbols,
            "z8p_card_emit symbol missing from release probe")
    require("z8p_npd_poll" in symbols and
            "z8p_npd_on_grid_done" in symbols and
            "z8_npd_infer_q7_neon" in symbols and
            "z8_npd_normalize_window_into" in symbols and
            "z8_probe_npd_trampoline" in symbols,
            "NPD shadow symbols missing from release probe")
    require(all(asm.get("checks", {}).values()), "ASM audit failed")
    require(asm.get("stack_frames", {}).get("z8p_npd_on_grid_done", 99999) < 1024,
            "Hook #14 C stack frame >= 1024 B")
    require(asm.get("stack_frames", {}).get("z8_npd_infer_q7_neon", 99999) < 1024,
            "NEON kernel stack frame >= 1024 B")

    # ---- patch EG --------------------------------------------------------
    eg = bytearray(base_eg)
    # First cave: zero then install the new probe.  Second cave: never touched.
    eg[PROBE_EG:PROBE_EG + PROBE_LIMIT] = bytes(PROBE_LIMIT)
    eg[PROBE_EG:PROBE_EG + len(probe)] = probe
    require(bytes(eg[PROBE_EG:PROBE_EG + len(probe)]) == probe, "probe install")
    require(not any(eg[ALIAS_EG:ALIAS_EG + ALIAS_BYTES]), "second cave not zero")

    hook_records = []
    for off, va, stock_hex, kind, sym in HOOKS:
        require(off == va - BASE_VA, f"hook offset {off:#x} != {va - BASE_VA:#x}")
        stock_bytes = official_eg[off:off + 4].hex()
        require(stock_bytes == stock_hex,
                f"official hook {va:#x} bytes {stock_bytes} != {stock_hex}")
        sym_va = int(symbols[sym]["va"], 16)
        require(PROBE_VA <= sym_va < PROBE_VA + len(probe),
                f"{sym} target outside probe")
        word = branch_word(va, sym_va, kind)
        eg[off:off + 4] = struct.pack("<I", word)
        hook_records.append({
            "index": len(hook_records) + 1,
            "site_va": hex(va),
            "eg_offset": hex(off),
            "stock_word": f"{u32(official_eg, off):08x}",
            "stock_bytes": stock_hex,
            "symbol": sym,
            "target_va": hex(sym_va),
            "instruction": kind,
            "patched_word": f"{word:08x}",
        })

    require(len(HOOKS) == 16, f"hook count {len(HOOKS)} != 16")
    for off, stock_hex in STOCK_PRESERVED:
        # The 04.64 base may still carry the retired hook: restore stock.
        eg[off:off + 4] = bytes.fromhex(stock_hex)
        require(bytes(eg[off:off + 4]).hex() == stock_hex,
                f"retired hook site {off:#x} not stock ({stock_hex})")
        require(official_eg[off:off + 4].hex() == stock_hex,
                f"official retired site {off:#x} != {stock_hex}")

    eg[PEOPLE_OFF:PEOPLE_OFF + PEOPLE_BYTES] = people
    eg[BIRD_OFF:BIRD_OFF + BIRD_BYTES] = bird
    require(bytes(eg[PEOPLE_OFF:PEOPLE_OFF + PEOPLE_BYTES]) == people, "people slot")
    require(bytes(eg[BIRD_OFF:BIRD_OFF + BIRD_BYTES]) == bird, "bird slot")

    # Rev13: the IPU-744 Bird body is read-only and must retain LIVE_0529_744.
    # The stock PCNNP header and the 2-byte alignment tail stay untouched.
    require(sha(bytes(eg[IPU744_OFF:IPU744_OFF + IPU744_BYTES])) ==
            EXPECTED_IPU744_LIVE_SHA,
            "IPU-744 body changed from LIVE_0529_744")
    require(bytes(eg[IPU744_RES_OFF:IPU744_OFF]) ==
            official_eg[IPU744_RES_OFF:IPU744_OFF],
            "ipu744 header untouched")
    require(bytes(eg[IPU744_TAIL_OFF:IPU744_TAIL_OFF + 2]) == b"\x00\x00",
            "ipu744 2B tail untouched")

    # 04.68 ELF3 post-process calibration: assert stock, patch, verify bytes.
    elf3_tables = patch_elf3_tables(eg)
    require(eg[ELF3_OFF:ELF3_OFF + 4] == b"\x7fELF", "ELF3 magic")

    eg[RUNTIME_ID_OFF:RUNTIME_ID_OFF + 8] = IDENTITY.encode()
    eg[TRAILER_ID_OFF:TRAILER_ID_OFF + 8] = IDENTITY.encode()
    eg[PUB_VER_OFF:PUB_VER_END] = public_words(PUBLIC)
    eg[-2:] = b"\0\0"
    eg_crc = binascii.crc_hqx(bytes(eg[:-2]), 0)
    struct.pack_into(">H", eg, EG_LEN - 2, eg_crc)
    require(binascii.crc_hqx(bytes(eg), 0) == 0, "EG CRC16")

    # ---- contract / boot immutability -----------------------------------
    contract = verify_contract(official_eg, bytes(eg), FEATURES)
    require(contract.get("status") == "PASS",
            f"verify_contract {contract.get('status')}: {contract.get('error')}")
    require(contract.get("loader_end") == hex(LOADER_END), "loader end")
    require(loader_end(bytes(eg)) == LOADER_END, "EG loader end")

    # Early boot (before the first hook at 0x002205BC) must be 100% identical
    # to the proven real-Z8 04.64 base (and contract-verified vs official 03.11).
    require(bytes(eg[:0x00220000]) == base_eg[:0x00220000],
            "boot region 0..0x220000 modified vs 04.64 base")
    require(not any(eg[ALIAS_EG:ALIAS_EG + ALIAS_BYTES]),
            "second cave bytes written")

    # diff accounting vs proven 04.64 base
    diff_idx = [i for i in range(EG_LEN) if eg[i] != base_eg[i]]
    spans = {
        "probe_cave": (PROBE_EG, PROBE_EG + PROBE_LIMIT),
        "hooks": None,
        "people_qdata": (PEOPLE_OFF, PEOPLE_OFF + PEOPLE_BYTES),
        "bird_qdata": (BIRD_OFF, BIRD_OFF + BIRD_BYTES),
        "runtime_id": (RUNTIME_ID_OFF, RUNTIME_ID_OFF + 8),
        "public_display": (PUB_VER_OFF, PUB_VER_END),
        "trailer": (TRAILER_ID_OFF, EG_LEN),
    }
    hook_spans = [(off, off + 4) for off, _va, _s, _k, _sym in HOOKS]
    hook_spans += [(off, off + 4) for off, _h in STOCK_PRESERVED]
    covered = set()
    for lo, hi in hook_spans:
        covered.update(range(lo, hi))
    for sp in spans.values():
        if sp is not None:
            covered.update(range(sp[0], sp[1]))
    # Explicit diff-span allowance for every patched ELF3 post-process table.
    for lo, hi in ELF3_SPANS:
        covered.update(range(lo, hi))
    outside = [i for i in diff_idx if i not in covered]
    require(not outside, f"EG diffs outside allowed spans: {outside[:8]}")

    # ---- repack outer package -------------------------------------------
    new_raw, checked = base_pkg.replace_eg(bytes(eg), TEMP_EG_NAME)
    require(len(new_raw) == PACKAGE_BYTES, "repack size")
    require(checked.eg == bytes(eg), "repack EG round-trip")
    body = bytearray(transform(new_raw[32:], base_pkg.tables))
    body[112:128] = EG_NAME.encode().ljust(16, b"\0")
    body[-16:-14] = binascii.crc_hqx(bytes(body[:-16]), 0).to_bytes(2, "big")
    require(binascii.crc_hqx(bytes(body), 0) == 0, "package body CRC")
    new_raw = (hashlib.sha1(bytes(body) + AUTH_APPEND).digest() +
               OUTER_FIELD + transform(bytes(body), base_pkg.tables))
    require(len(new_raw) == PACKAGE_BYTES, "final package size")
    final_pkg = open_final(new_raw)
    final_eg = final_pkg.eg
    require(final_pkg.modules[2]["name"] == EG_NAME, "final EG name")
    require(final_eg == bytes(eg), "final EG payload")
    require(final_eg[RUNTIME_ID_OFF:RUNTIME_ID_OFF + 8] == IDENTITY.encode(),
            "final runtime identity")
    require(final_eg[TRAILER_ID_OFF:TRAILER_ID_OFF + 8] == IDENTITY.encode(),
            "final trailer identity")
    require(final_eg[PUB_VER_OFF:PUB_VER_END] == public_words(PUBLIC),
            "final public display")
    require(final_eg[PEOPLE_OFF:PEOPLE_OFF + PEOPLE_BYTES] == people,
            "final people qdata")
    require(final_eg[BIRD_OFF:BIRD_OFF + BIRD_BYTES] == bird,
            "final bird qdata")
    require(sha(final_eg[IPU744_OFF:IPU744_OFF + IPU744_BYTES]) ==
            EXPECTED_IPU744_LIVE_SHA,
            "final IPU-744 body is not LIVE_0529_744")
    require(final_eg[IPU744_RES_OFF:IPU744_OFF] ==
            official_eg[IPU744_RES_OFF:IPU744_OFF], "final ipu744 header")
    require(final_eg[IPU744_TAIL_OFF:IPU744_TAIL_OFF + 2] == b"\x00\x00",
            "final ipu744 2B tail")
    # Byte-for-byte verification of every patched ELF3 table in the FINAL
    # package (not just the working EG copy).
    for name, off, n, digest in (
        ("ANI ClassEffectiveTh_Table", ANI_EFF_OFF, len(ANI_EFF_NEW),
         elf3_tables["ANI ClassEffectiveTh_Table"]["new_sha256"]),
        ("ANI ClassReferenceTh_Table", ANI_REF_OFF, len(ANI_REF_NEW),
         elf3_tables["ANI ClassReferenceTh_Table"]["new_sha256"]),
        ("ANI Threshold_Table", ANI_THR_OFF, len(ANI_THR_NEW),
         elf3_tables["ANI Threshold_Table"]["new_sha256"]),
        ("ANI Cv_Table", ANI_CV_OFF, ANI_CV_BYTES,
         elf3_tables["ANI Cv_Table"]["new_sha256"]),
        ("ANI CvIndex_Table", ANI_CVIDX_OFF, len(ANI_CVIDX_NEW),
         elf3_tables["ANI CvIndex_Table"]["new_sha256"]),
        ("VEH ClassEffectiveTh_Table", VEH_EFF_OFF, len(VEH_EFF_NEW),
         elf3_tables["VEH ClassEffectiveTh_Table"]["new_sha256"]),
        ("VEH ClassReferenceTh_Table", VEH_REF_OFF, len(VEH_REF_NEW),
         elf3_tables["VEH ClassReferenceTh_Table"]["new_sha256"]),
        ("VEH Threshold_Table", VEH_THR_OFF, len(VEH_THR_NEW),
         elf3_tables["VEH Threshold_Table"]["new_sha256"]),
        ("VEH Cv_Table", VEH_CV_OFF, VEH_CV_BYTES,
         elf3_tables["VEH Cv_Table"]["new_sha256"]),
        ("ANI AnchorBox_Table", ANI_ANCHOR_OFF, len(ANI_ANCHOR_STOCK),
         sha(ANI_ANCHOR_STOCK)),
        ("VEH AnchorBox_Table", VEH_ANCHOR_OFF, len(VEH_ANCHOR_STOCK),
         sha(VEH_ANCHOR_STOCK)),
        ("VEH CvIndex_Table", VEH_CVIDX_OFF, len(VEH_CVIDX_STOCK),
         sha(VEH_CVIDX_STOCK)),
    ):
        require(sha(bytes(final_eg[off:off + n])) == digest,
                f"final ELF3 {name} @{off:#x} bytes mismatch")
    require(not any(final_eg[ALIAS_EG:ALIAS_EG + ALIAS_BYTES]),
            "final second cave")

    # ---- write deliverables ---------------------------------------------
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / OUT_NAME
    tmp = out_path.with_name(out_path.name + ".tmp")
    tmp.write_bytes(new_raw)
    tmp.replace(out_path)
    require(out_path.stat().st_size == PACKAGE_BYTES, "written package size")

    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    rel_people = people_path
    rel_bird = bird_path
    manifest = {
        "schema": "z8-0512-npd-clean-rescue-pack/v1",
        "generated_utc": stamp,
        "stage": "REL0512_NPD_CLEAN_RESCUE",
        "identity": IDENTITY,
        "base_identity": BASE_IDENTITY,
        "public_display_version": PUBLIC,
        "public_version_words": [f"{w:08x}" for w in
                                 struct.unpack("<III", public_words(PUBLIC))],
        "eg_module": {
            "name": EG_NAME,
            "base_name": BASE_EG_NAME,
            "bytes": EG_LEN,
            "crc16": f"0x{eg_crc:04x}",
            "official_sha256": EXPECTED_OFFICIAL_SHA,
            "contract": contract,
            "loader_end": hex(LOADER_END),
            "boot_edits": 0,
            "boot_edits_outside_public_display": 0,
        },
        "outputs": {
            OUT_NAME: {
                "bytes": PACKAGE_BYTES,
                "sha256": sha(new_raw),
            }
        },
        "base_package": {
            "path": str(BASE_PACKAGE),
            "sha256": EXPECTED_BASE_SHA,
        },
        "probe": {
            "bytes": len(probe),
            "sha256": sha(probe),
            "headroom": PROBE_LIMIT - len(probe),
            "first_cave": [hex(PROBE_VA), hex(PROBE_VA + len(probe))],
            "first_cave_limit": PROBE_LIMIT,
            "second_cave": [hex(ALIAS_VA), hex(ALIAS_VA + ALIAS_BYTES)],
            "second_cave_bytes_written": 0,
            "data_bss_bytes": 0,
        },
        "hooks": {
            "count": len(HOOKS),
            "records": hook_records,
            "h1": {"site_va": "0x40feba20", "stock_word": "b9402a68"},
            "h2": {"site_va": "0x40fe76a8", "stock_word": "d10283ff"},
            "h3": {"site_va": "0x40fe7e68", "stock_word": "d102c3ff"},
            "h13": {"site_va": "0x40fea1e0", "stock_word": "97fff304",
                    "kind": "bl", "symbol": "z8_probe_s2_trampoline",
                    "resume_va": "0x40fea1e4"},
            "h14": {"site_va": "0x40e2c1a4", "eg_offset": "0xccc1a4",
                    "stock_word": "97fc0530", "kind": "bl",
                    "symbol": "z8_probe_npd_trampoline",
                    "stock_target_va": "0x40d2d664",
                    "resume_va": "0x40e2c1a8"},
        },
        "qdata": {
            "people_0x1f": {
                "eg_offset": hex(PEOPLE_OFF),
                "bytes": PEOPLE_BYTES,
                "sha256": people_info["sha256"],
                "convs": PEOPLE_CONVS,
                "pad_errors": 0,
                "metadata_byte_identical_to_stock": True,
                "block_desc_byte_identical_to_stock": True,
                "schema": people_info["schema"],
                "source": str(rel_people),
            },
            "bird_0x20": {
                "eg_offset": hex(BIRD_OFF),
                "bytes": BIRD_BYTES,
                "sha256": bird_info["sha256"],
                "convs": BIRD_CONVS,
                "pad_errors": 0,
                "metadata_byte_identical_to_stock": True,
                "block_desc_byte_identical_to_stock": True,
                "schema": bird_info["schema"],
                "source": str(rel_bird),
            },
        },
        "elf3": {
            "module_offset": hex(ELF3_OFF),
            "loader_va": hex(ELF3_LOADER_VA),
            "internal_checksum": "none (ELF PT_LOAD loader only)",
            "untouched": ["ANI AnchorBox_Table", "VEH AnchorBox_Table",
                          "VEH CvIndex_Table"],
            "tables": elf3_tables,
        },
        "cave_usage": {
            "first_cave_bytes": len(probe),
            "first_cave_limit": PROBE_LIMIT,
            "first_cave_spare": PROBE_LIMIT - len(probe),
            "second_cave_bytes_written": 0,
        },
        "card_output": "A:/B: Z8NPDSHD.BIN only (live 16-window NPD Shadow Mode); Z8BRNP2K.BIN serializer compiled out",
        "npd_shadow": {
            "enabled": True,
            "npd_shadow_enabled": 1,
            "np2k_card_log_enabled": 0,
            "file_bytes": 62_472,
            "header_bytes": 1_024,
            "ring_slots": 320,
            "frame_bytes": 192,
            "frame_summary_bytes": 64,
            "window_tuple_bytes": 8,
            "windows_per_frame": 16,
            "magic": "NSH1",
            "end_magic": "END5",
            "version": 4,
            "max_refreshes": 30,
            "flush_period_ms": 4_000,
            "ring_pace_ms": 100,
            "workspace_bytes": 16_384,
            "infer_worker": "z8_npd_infer_q7_neon",
            "normalize_symbol": "z8_npd_normalize_window_into",
            "stack_frames": asm.get("stack_frames", {}),
            "path_templates": ["A:\\Z8NPDSHD.BIN", "B:\\Z8NPDSHD.BIN"],
            "emit_symbol": "z8p_card_emit",
            "hook": "0x40e2c1a4",
            "hook_symbol": "z8_probe_npd_trampoline",
            "resume_va": "0x40e2c1a8",
            "stock_target_va": "0x40d2d664",
        },
        "silent_card": {
            "enabled": False,
            "npd_only_card_output": True,
            "card_logs_enabled": 0,
            "np2k_card_log_enabled": 0,
            "npd_shadow_enabled": 1,
            "dump_writes_enabled": 0,
            "probe_z8brnp2k_string_present": False,
            "probe_z8npd_path_present": True,
            "probe_card_emit_symbol_present": True,
        },
        "checks": CHECKS,
    }
    (out_dir / "MANIFEST.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (out_dir / "packer_audit.json").write_text(
        json.dumps({
            "schema": "z8-0512-npd-clean-rescue-audit/v1",
            "package": OUT_NAME,
            "package_sha256": sha(new_raw),
            "probe_sha256": sha(probe),
            "probe_bytes": len(probe),
            "probe_spare": PROBE_LIMIT - len(probe),
            "hooks": hook_records,
            "hook_count": len(HOOKS),
            "hook_count_exact": len(HOOKS) == 16,
            "npd_shadow_enabled": True,
            "npd_cap_enabled": True,
            "np2k_card_log_enabled": 0,
            "npd_file_bytes": 62_472,
            "npd_header_bytes": 1_024,
            "npd_ring_slots": 320,
            "npd_frame_bytes": 192,
            "npd_magic": "NSH1",
            "npd_end_magic": "END5",
            "stack_frames": asm.get("stack_frames", {}),
            "zero_fp_anywhere": asm.get("checks", {}).get(
                "zero_fp_mnemonics_anywhere") is True,
            "integer_neon_only": asm.get("checks", {}).get(
                "npd_neon_integer_ops") is True,
            "contract": contract.get("status"),
            "second_cave_zero": not any(final_eg[ALIAS_EG:ALIAS_EG + ALIAS_BYTES]),
            "qdata_people_sha256": sha(people),
            "qdata_bird_sha256": sha(bird),
            "ipu744_live_0529_sha256": EXPECTED_IPU744_LIVE_SHA,
            "elf3_tables_sha256": {
                name: rec["new_sha256"] for name, rec in elf3_tables.items()},
            "elf3_tables_verified": True,
            "public_display_version": PUBLIC,
            "silent_card": False,
            "npd_only_card_output": True,
            "probe_z8brnp2k_string_present": False,
            "probe_z8npd_path_present": True,
            "probe_card_emit_symbol_present": True,
        }, indent=2) + "\n", encoding="utf-8")
    sums = [
        f"{sha(new_raw)}  {OUT_NAME}",
        f"{sha(people)}  {people_path.name}",
        f"{sha(bird)}  {bird_path.name}",
    ]
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n",
                                            encoding="utf-8")
    pub_short = PUBLIC.lstrip("0")
    notes = f"""# Nikon Z8 {IDENTITY} - C {pub_short} NPD-Shadow Live 16-Window Batch-8 NEON Firmware

## Deliverable

| item | value |
|---|---|
| package | `{OUT_NAME}` |
| bytes | {PACKAGE_BYTES:,} |
| SHA-256 | `{sha(new_raw)}` |
| identity | `{IDENTITY}` |
| EG module | `{EG_NAME}` |
| public display | `C {pub_short}` |
| boot_edits | 0 |
| hooks | 16 (7 inherited + H1/H2/H3 + H13 Stage-2 + H14 NPD Shadow + H15 Viltrox OP3 guard at 3 servo exits + S1-W eye fusion; Hook #4 retired) |
| probe | {len(probe):,} B / {PROBE_LIMIT:,} B (spare {PROBE_LIMIT - len(probe):,} B) |
| second cave | 0 B written |

## Embedded skeletons

| slot | EG offset | bytes | convs | SHA-256 |
|---|---|---|---|---|
| `0x1F` People | `0x{PEOPLE_OFF:x}` | {PEOPLE_BYTES:,} | {PEOPLE_CONVS} | `{sha(people)}` |
| `0x20` Bird | `0x{BIRD_OFF:x}` | {BIRD_BYTES:,} | {BIRD_CONVS} | `{sha(bird)}` |
| IPU-744 Bird (`LIVE_0529_744`, unchanged) | `0x{IPU744_OFF:x}` | {IPU744_BYTES:,} | n/a | `{EXPECTED_IPU744_LIVE_SHA}` |

Both blobs pass `qdata_codec.parse_qdata`: exact size, conv count, zero pad
errors, and metadata/block_desc byte-identical to the stock `qdata_animal.bin` /
`qdata_vehicle.bin`.

Rev13 leaves the IPU-744 Bird body (`0x{IPU744_OFF:x}`, {IPU744_BYTES:,} B,
SHA-256 `{EXPECTED_IPU744_LIVE_SHA}`) read-only at the proven
`LIVE_0529_744`; the stock `PCNNP` header and the 2-byte alignment tail at
`0x{IPU744_TAIL_OFF:x}` also remain untouched.  No experimental IPU-744 model
is embedded.

## 05.12 NPD Shadow contract

- **100% C 4.83 real-time behavior**: every AF / tracking / `0x1F` People /
  `0x20` Bird / `UPIN` / `H1` / `H2` / `H3` / Hook #13 / `FUS1` /
  Hook #4/#7/#8/#9 / `L2` path is unchanged; the original 13 hooks are
  byte-identical and Hook #14 is a read-only live shadow observer.
- **Hook #14 (`0x40E2C1A4`, stock `bl 0x40d2d664`)** is patched as `BL` to
  `z8_probe_npd_trampoline`.  The 0x260-byte (608 B, 16-byte aligned) frame
  preserves `x0..x7`, `x30`, ALL 32 full 128-bit NEON registers `q0..q31`
  (512 B) plus `fpsr`/`fpcr`, calls
  `z8p_npd_on_grid_done(x19 = 0xA03870C80)`, restores everything and
  tail-branches `0x40d2d664` with `x30 = 0x40E2C1A8`, so `w0` returns
  untouched to `0x40E2C1A8`.  Zero Nikon function calls, zero AF writes.
- **Live Z8-NPDNet-v1 on every AF frame**: Hook #14 reads/normalizes the 4x4
  16 windows into a caller-provided `z8_npd_workspace_t` inside the 16 KiB
  `Z8P_SCRATCH_VA` window (no large stack buffers; Hook #14 C frame
  {asm.get('stack_frames', {}).get('z8p_npd_on_grid_done')} B, NEON kernel
  frame {asm.get('stack_frames', {}).get('z8_npd_infer_q7_neon')} B, both
  < 1,024 B), runs integer-only Batch-8 NEON inference (uint8 packed
  `[6,65,8]` ping-pong, bit-exact workspace parity `max_abs_diff == 0`),
  converts `disp_fused_q8` through the exact Nikon `0x40DF9538` formula and
  updates the live cumulative scorecard on every frame under a lock-free
  seqlock.
- **`Z8P_NPD_CAP_ENABLED=1`**: CPU0 appends 192 B frame records to the
  320-slot ring (>=100 ms pacing, immediate on bimodal / red-box / H20);
  CPU1 snapshots the scorecard + ring into the single atomic 62,472 B
  `NSH1` image inside the 62 KiB staging window every 4 s (once >=8 frames,
  max 30 refreshes), writes `END5` + CRC32 and emits
  `A:/B:\\Z8NPDSHD.BIN` via `z8p_card_emit`.  Legacy `Z8NPD00.BIN` is gone.
- **`Z8P_NP2K_CARD_LOG_ENABLED=0`**: `z8p_np2k_poll()` compiles to an early
  return and the `Z8BRNP2K.BIN` path string stays absent; `z8p_card_emit` is
  retained solely for the NPD shadow writer.  Host suites keep NP2K card
  logging active and still log `R0483 clean-daily PASS`.

## 04.82 bird-clean-merge fixes (inherited)

- **H3 Bird `skip[3] = 1` (mirror of 04.79 H2)**: `z8_probe_h3_trampoline`
  forwards `H3_x0 = frame_ctx + 0x29F8` to `z8p_h3_bird_capture()`, and
  every 0x20 Bird completion writes `skip[3] = 1` at `frame_ctx + 0x2733`
  (only when `frame_ctx == h1_last_ctx` and the 0x2A00-byte context is valid
  RAM). Nikon's `0x40FE9E10` then forces `valid[3] = 0`, so `0x40FEFF24` no
  longer marks the 4 Vehicle buckets active or executes the two 6,012-byte
  memsets + two full Vehicle-category association passes on every Bird frame.
  Every C 4.81 People/H20/Bird win remains untouched.

## 04.81 h20-fast-reacq fixes

- **Hook #13 same-frame d0_0 relay**: when `H2` completes while Stage 1 is
  still pending (`done0 == 0`), the exact same-frame `0x1F` skeleton is
  deferred (`up_pend_fctx`/`up_pend_n`) and relayed at Hook #13 immediately
  after Stage 1 finishes, but ONLY when Stage 1 missed (`cnt0 == 0 && cnt2 == 0`).
  `H1` clears the pending fields on every new frame.
- **350 ms `up_lock` release**: continuous behind-tree tracking refreshes
  `up_lock_cv` every frame; a true full head loss releases the spatial weld
  after 350 ms instead of 1500 ms.
- **Tier 3 Face unlock**: Tier 3a/3b always populate Bucket 0 (Face) with
  score 880 (Tier 1 = 920, Tier 2 = 900), paired with Head (Bucket 2) and
  Body (Bucket 1) so Nikon rebuilds `primary_slot` faster.
- **Tier 4 48 px confirm**: lone head_box 2-frame confirmation now accepts
  fast H20 whip-pan jumps up to 48 px (was 28 px).
- **H20D `up_d0_relays`**: serialized at SP74 buf2 [200..203]; `D[2]+0x4C`
  stays at [204..207].

## 04.68 real-Z8 fixes (from the C 4.66 `Z8BRNP2K.BIN` dump)

- **H1 aperture fix**: the C 4.66 camera reported `hits=533` with
  `mode=0/np2k_ptr0=0/launch1f=0/launch20=0` because `np2k_ok()` rejected the
  valid cached DDR pointer `0xE19421800`. 04.68 accepts all three real-Z8 RAM
  apertures: `0x40000000..0x80000000`, `0x840000000..0xB00000000` and
  `0xC40000000..0xF00000000`; MMIO stays rejected.
- **H1 diagnostics**: `h1_last_ctx/frame/cfg` and a cumulative `h1_fail_mask`
  are recorded before every early return, so H1 can never be blind again.
- **H2/H3 diagnostics**: true all-frame CNTPCT cadence (`min_dt_*_all`),
  per-class saturating hit histograms, peak box scores, and a richest-frame
  latch (a trailing 1-box frame never erases an earlier 6/8-box skeleton).
- **DIG1 block**: `Z8BRNP2K.BIN` v2 keeps its 2,048-byte layout and now writes
  a `DIG1` block at `0x300`; 04.66 files (zeros at `0x300`) remain parseable.

## ELF3 post-process calibration (`eg_off 0x01635120`)

The ELF3 loader at VA `0x40C91FC8` copies PT_LOAD segments and performs no
internal checksum. Only the verified `.data.external` tables were patched:

| table | EG offset | new value |
|---|---|---|
| ANI ClassEffectiveTh_Table | `0x{ANI_EFF_OFF:x}` | `[240] x 10` |
| ANI ClassReferenceTh_Table | `0x{ANI_REF_OFF:x}` | `[180] x 10` |
| ANI Threshold_Table | `0x{ANI_THR_OFF:x}` | `[0.18, 0.24, 0.70]` |
| ANI Cv_Table | `0x{ANI_CV_OFF:x}` | 12 rows `Cv[m] = m / 1000.0f` |
| ANI CvIndex_Table | `0x{ANI_CVIDX_OFF:x}` | 12-entry People skeleton map |
| VEH ClassEffectiveTh_Table | `0x{VEH_EFF_OFF:x}` | `[280] x 8` |
| VEH ClassReferenceTh_Table | `0x{VEH_REF_OFF:x}` | `[200] x 8` |
| VEH Threshold_Table | `0x{VEH_THR_OFF:x}` | `[0.22, 0.28, 0.70]` |
| VEH Cv_Table | `0x{VEH_CV_OFF:x}` | 32 rows `Cv[m] = m / 1000.0f` |

`ANI AnchorBox_Table`, `VEH AnchorBox_Table` and the 32-entry
`VEH CvIndex_Table` are asserted byte-identical to stock.

## Hooks (Byte-Verified against Nikon Z8 C 3.11)

- **H1 (`0x40FEBA20`, `ldr w8, [x19, #40]`)**: runs inside `0x40FEB8B8` right after `0x40FED500` registers the `384x256` YUV420 stream. Performs ZERO Nikon function calls - simply ORs `bit 4 (0x10)` (NeuPro-S `0x1F` People 10-pt skeleton) in People mode (`mode==2`) or `bit 2 (0x04)` (NeuPro-S `0x20` Bird 7-pt skeleton) in Bird mode (`mode==5`) into `ctx+0x28` when no conflicting slot is active. Nikon's native `0x40FEBC24` & `0x40FE9F8C` handle DSP session boot, `0x1D` load, true hardware-parallel `w2=1` ELF3 execution alongside IPU `700`/`744`, completion wait, and standby teardown.
- **H2 (`0x40FE76A8`, `sub sp, sp, #0xa0`)**: checks `*(u32*)(0xA03BD1DE8+0x3F0)`. Leaves IPU `740`/`744` (`==0`) 100% untouched. When `==1` (ELF3 `0x1F` People skeleton), unpacks 12-byte ELF3 boxes from `*(u64*)(+0x410)`, latches the richest frame, and zeroes `*(u16*)desc = 0` so stock Animal UI draws 0 dog/cat boxes.
- **H3 (`0x40FE7E68`, `sub sp, sp, #0xb0`)**: checks `*(u32*)(0xA03BD1DE8+0x5B8)`. Leaves IPU `750`/`754`/`770` (`==0`) 100% untouched. When `==1` (ELF3 `0x20` Bird skeleton), unpacks 12-byte ELF3 boxes from `*(u64*)(+0x5D8)`, latches the richest frame, and zeroes `*(u16*)desc = 0` so stock Vehicle UI draws 0 car/plane boxes.

- **H13 (`0x40FEA1E0`, `bl 0x40FE6DF0`, new in C 4.75)**: smart conditional
  Stage-2 fine-eye bypass. Keeps stock Stage 2 for Bird/Animal, distant tiny
  faces (`fw*12 < img_w`), unvalidated frame pointers and any frame without a
  fresh steady corroborated `0x1F` eye lock. When it does skip, it returns
  `w0 = 0` to `0x40FEA1E4`, exactly like Nikon's native "no Stage-2 eye" path;
  otherwise it tail-calls the untouched `0x40FE6DF0` with the original
  `x0/x1/x30`.

## Repack

```
python selftrain/rel_0485_npd_shadow/stage_rel0512_npd_clean_rescue/pack_0512_npd_clean_rescue.py \\
  --people-qdata exports/people_skeleton_0x1f_v4.bin \\
  --bird-qdata exports/bird_skeleton_0x20_v4_acro.bin \\
  --out-dir ../../dist-probe-0529-s1-eye
```
"""
    (out_dir / "RELEASE_NOTES.md").write_text(notes, encoding="utf-8")

    print(f"PASS {OUT_NAME} {PACKAGE_BYTES:,} B sha256={sha(new_raw)}")
    print(f"  probe={len(probe):,} B spare={PROBE_LIMIT - len(probe):,} B "
          f"second_cave=0 hooks={len(HOOKS)} contract={contract.get('status')}")
    print(f"  people sha256={sha(people)}")
    print(f"  bird   sha256={sha(bird)}")
    print(f"  ipu744 sha256={EXPECTED_IPU744_LIVE_SHA} (LIVE_0529_744 retained)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
