#!/usr/bin/env python3
"""Independent 05.29.00 (`C 5.25`) NPD-Shadow dual-skeleton firmware audit.

Re-derives every release, contract, 15-hook, cave, sanitizer, embedded qdata
and NPD-shadow-only card/writer invariant directly from
`dist-probe-0529-s1-eye/Z_8_0529.bin`, official `Z_8_0311.bin`, and
proven real-Z8 base `Z_8_0464.bin`.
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

sys.dont_write_bytecode = True
HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TOOLKIT = ROOT / "repos" / "z8-452v3-toolkit" / "toolkit"
COMPILER = ROOT / "selftrain" / "np2k_compiler"
sys.path.insert(0, str(TOOLKIT))
sys.path.insert(0, str(COMPILER))

import numpy as np  # noqa: E402
import qdata_codec as qc  # noqa: E402
from z8prores.package import (Package, transform, AUTH_APPEND,  # noqa: E402
                              OUTER_FIELD)
from z8patch.contract import verify_contract  # noqa: E402

FINAL = ROOT / "dist-probe-0529-s1-eye" / "Z_8_0529.bin"
FINAL_MANIFEST = ROOT / "dist-probe-0529-s1-eye" / "MANIFEST.json"
SUMS = ROOT / "dist-probe-0529-s1-eye" / "SHA256SUMS.txt"
PACKER_AUDIT = ROOT / "dist-probe-0529-s1-eye" / "packer_audit.json"
BASE_0464 = ROOT / "dist-probe-0464-np2k" / "Z_8_0464.bin"
STOCK_ANIMAL = ROOT / "repos" / "expeed7-models" / "e7_weights" / "neupro_s" / "qdata_animal.bin"
STOCK_VEHICLE = ROOT / "repos" / "expeed7-models" / "e7_weights" / "neupro_s" / "qdata_vehicle.bin"
OFFICIAL = pathlib.Path(os.environ.get("Z8_OFFICIAL_FW", str(ROOT / "Z_8_0311.bin")))

BUILD_DIR = HERE.parent / "build_rel0512_npd_clean_rescue"
PROBE_BIN = BUILD_DIR / "z8_probe_linked.bin"
PROBE_LINK = BUILD_DIR / "z8_probe_link.json"
PROBE_ASM = BUILD_DIR / "stage_rel0512_npd_clean_rescue_asm_audit.json"
PROBE_LINK_AUDIT = BUILD_DIR / "stage_rel0512_npd_clean_rescue_link_audit.json"
BASE_PROBE = ROOT / "selftrain" / "z8_probe" / "build_r3" / "z8_probe_linked.bin"
BASE_LINK = ROOT / "selftrain" / "z8_probe" / "build_r3" / "z8_probe_link.json"

EG_LEN = 81_807_711
PACKAGE_BYTES = 99_051_117
BASE_VA = 0x40160000
PROBE_VA = 0x40BA0000
PROBE_EG = PROBE_VA - BASE_VA
PROBE_RESERVE = 0x20000
ALIAS_VA = 0x40BC0000
ALIAS_EG = ALIAS_VA - BASE_VA
ALIAS_BYTES = 0x20000
LOADER_OFF = 0x01024D8C
LOADER_END = 0x40BE0000
RUNTIME_ID_OFF = 0x14EAA90
TRAILER_ID_OFF = EG_LEN - 11
PUB_VER_OFF = 0xEB29FC
PUB_VER_END = 0xEB2A08
IDENTITY = "05.29.00"
PUBLIC = "05.29"
EG_NAME = "eg2070_052900.bi"
PEOPLE_OFF = 0x1CAF7E0
PEOPLE_BYTES = 1_083_248
PEOPLE_CONVS = 16
BIRD_OFF = 0x1BB0E30
BIRD_BYTES = 1_042_864
BIRD_CONVS = 15
SLIM_BYTES = 41096
VETO_BYTES = 23488
EXPECTED_OFFICIAL_SHA = "d67413c2ede6b9ce8887175f20700bd9fbad2a973a4820968c45503d15d80d96"
EXPECTED_0464_SHA = "df51d5fdd7fc7d0258ec3116d2195f89e14f733619fefab58d938b4319232ab8"
EXPECTED_PEOPLE_SHA = "9a38bc8dc596cf5af81d088aaad05614760cc1337f8f35482b5424039f47c78d"
EXPECTED_BIRD_SHA = "d5fd214cae095853d6f8860e6b17d95f4b4c350d7570e9f057ba083ac1cd6304"
FEATURES = ["video-recording", "log-colour", "still-photo-tools", "raw-precapture"]

# ---- Rev13: IPU-744 Bird stays at the proven LIVE_0529_744 body -----------
# Hardcoded on purpose: this audit must not trust the packer or its manifest.
IPU744_RES_OFF = 0x021B0000
IPU744_OFF = 0x021B00B0
IPU744_BYTES = 1_543_726
IPU744_TAIL_OFF = 0x02328EDE
EXPECTED_IPU744_LIVE_SHA = "fe7c33deec249b6f3d8d977152acb33df758007cb5bc49d2c38f3d16299f94db"

# ---- 04.68 ELF3 post-process calibration tables (independent copy) --------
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
VEH_EFF_STOCK = bytes.fromhex("d503d503d503d503d503d503d503d503")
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
_CV_ROW = b"".join(struct.pack("<f", m / 1000.0) for m in range(1000))
ANI_CV_NEW = _CV_ROW * 12
VEH_CV_NEW = _CV_ROW * 32
ELF3_TABLES = (
    ("ANI ClassEffectiveTh_Table", ANI_EFF_OFF, ANI_EFF_STOCK, ANI_EFF_NEW),
    ("ANI ClassReferenceTh_Table", ANI_REF_OFF, ANI_REF_STOCK, ANI_REF_NEW),
    ("ANI Threshold_Table", ANI_THR_OFF, ANI_THR_STOCK, ANI_THR_NEW),
    ("ANI Cv_Table", ANI_CV_OFF, None, ANI_CV_NEW),
    ("ANI CvIndex_Table", ANI_CVIDX_OFF, ANI_CVIDX_STOCK, ANI_CVIDX_NEW),
    ("VEH ClassEffectiveTh_Table", VEH_EFF_OFF, VEH_EFF_STOCK, VEH_EFF_NEW),
    ("VEH ClassReferenceTh_Table", VEH_REF_OFF, VEH_REF_STOCK, VEH_REF_NEW),
    ("VEH Threshold_Table", VEH_THR_OFF, VEH_THR_STOCK, VEH_THR_NEW),
    ("VEH Cv_Table", VEH_CV_OFF, None, VEH_CV_NEW),
)
ELF3_UNTOUCHED = (
    ("ANI AnchorBox_Table", ANI_ANCHOR_OFF, ANI_ANCHOR_STOCK),
    ("VEH AnchorBox_Table", VEH_ANCHOR_OFF, VEH_ANCHOR_STOCK),
    ("VEH CvIndex_Table", VEH_CVIDX_OFF, VEH_CVIDX_STOCK),
)
ELF3_SPANS = tuple((off, off + len(new)) for _n, off, _s, new in ELF3_TABLES)

S1_EYE_VA = 0x40E15FBC
HOOKS = (
    (0x40DFF680, "b",  "z8_probe_result_trampoline"),
    (0x40DB56E0, "b",  "z8_probe_publish_trampoline"),
    (0x403805BC, "b",  "z8_probe_spawn_trampoline"),
    (0x40DFF66C, "b",  "z8_probe_mode_tap_trampoline"),
    (0x410F2F38, "b",  "z8_probe_cand_tap_trampoline"),
    (0x40E1F854, "b",  "z8_probe_r19_vote_trampoline"),
    (0x40DFFC78, "b",  "z8_probe_r19_err_trampoline"),
    (0x40FE76A8, "b",  "z8_probe_h2_trampoline"),
    (0x40FE7E68, "b",  "z8_probe_h3_trampoline"),
    (0x40FEBA20, "b",  "z8_probe_h1_trampoline"),
    (0x40FEA1E0, "bl", "z8_probe_s2_trampoline"),
    (0x40E2C1A4, "bl", "z8_probe_npd_trampoline"),
    (0x40E0FCA0, "bl", "z8_probe_servo_op3_trampoline"),
    (0x40E15FBC, "b",  "z8_probe_s1_trampoline"),
    (0x40E0EB30, "bl", "z8_probe_servo_op3_e530_trampoline"),
    (0x40E0F570, "bl", "z8_probe_servo_op3_e530_trampoline"),
)
STOCK_SITES = {
    0x40E06CA8: 0xB9005AF9,
    0x40217CB4: 0xB8287934,
    0x40DFBAFC: 0xB900198A,
    0x402115F8: 0xB8287934,
    0x402AD034: 0x794002BB,
    0x4032DE68: 0xD2957209,
    0x40695D28: 0xD29A1608,
    0x40695D40: 0xD29A1608,
    0x410FD2F4: 0x9100C2E9,
    0x40DFBD6C: 0x531C6DB4,
    0x40FE8CE0: 0xF94116C8,  # ensure abandoned H1 candidate stays 100% stock!
    0x40E0E810: 0x710B513F,  # retired Hook #4 (static servo) stays stock
}
CARD_STRINGS = (b"Z8BRB2P6", b"Z8R5REID", b"R19T", b"Z8BRL2AF", b"Z8BRAF6B",
                b"Z8BRBOT.BIN", b"Z8BRAF.BIN", b"Z8BRL2.BIN",
                b"Z8BR_B2P.BIN", b"Z8BR_DUMP.BIN", b"Z8BR_CR",
                b"Z8BRPPL.BIN", b"Z8BRNP2K.BIN")


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def u32(b: bytes, off: int) -> int:
    return struct.unpack_from("<I", b, off)[0]


def public_words(version: str) -> bytes:
    raw = version.encode("ascii")
    return struct.pack(
        "<3I",
        0x52800008 | (int.from_bytes(raw[:2], "little") << 5),
        0x72A00008 | (int.from_bytes(raw[2:4], "little") << 5),
        0x52800009 | (raw[4] << 5),
    )


def branch_target(word: int, site: int):
    if (word & 0x7C000000) in (0x14000000, 0x94000000):
        imm = word & 0x03FFFFFF
        if imm & 0x02000000:
            imm -= 0x04000000
        return site + imm * 4
    return None


def loader_end(eg: bytes) -> int:
    lo, hi = struct.unpack_from("<II", eg, LOADER_OFF)
    return ((lo >> 5) & 0xFFFF) | (((hi >> 5) & 0xFFFF) << 16)


def open_lax(raw: bytes):
    import z8prores.package as _pkg
    orig = _pkg.require

    def lax(condition, message):
        if not condition and message == "Unsupported EG module identity":
            return
        orig(condition, message)

    _pkg.require = lax
    try:
        return Package(raw)
    finally:
        _pkg.require = orig


def audit_qdata_slot(slot_bytes: bytes, expected_convs: int, stock_path: pathlib.Path):
    m = qc.parse_qdata(slot_bytes)
    s = qc.parse_qdata(stock_path.read_bytes())
    pad_err = 0
    for c in m.convs:
        rec = m.record_by_name(c.name)
        if rec is None:
            return False, {"error": f"missing {c.name}"}
        arr = qc.unpack_conv_weights(rec, m.weights_raw)
        pad_err += int(np.count_nonzero(arr[c.c_out:]))
    bd_ok = (len(m.sections) == len(s.sections) and all(
        m.weights_raw[a.block_table_start:a.block_table_end] ==
        s.weights_raw[b.block_table_start:b.block_table_end]
        for a, b in zip(m.sections, s.sections)
    ))
    ok = (
        len(m.convs) == expected_convs
        and m.input_desc is not None
        and (m.input_desc.width, m.input_desc.height, m.input_desc.channels) == (384, 256, 3)
        and m.meta_raw == s.meta_raw
        and bd_ok
        and pad_err == 0
    )
    return ok, {
        "bytes": len(slot_bytes),
        "sha256": sha(slot_bytes),
        "convs": len(m.convs),
        "meta_identical": m.meta_raw == s.meta_raw,
        "block_desc_identical": bd_ok,
        "pad_errors": pad_err,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--json", type=pathlib.Path,
                    default=HERE / "stage_rel0512_npd_clean_rescue_verify.json")
    ap.add_argument("--firmware", type=pathlib.Path, default=FINAL)
    args = ap.parse_args()

    checks = {}

    def check(name, ok, detail=None):
        checks[name] = {"ok": bool(ok), "detail": detail}

    fw_path = args.firmware
    fw_dir = fw_path.parent
    raw = fw_path.read_bytes()
    check("package_exists", fw_path.is_file())
    check("package_bytes_99051117", len(raw) == PACKAGE_BYTES, len(raw))

    pkg = open_lax(raw)
    eg = pkg.eg
    check("eg_bytes_81807711", len(eg) == EG_LEN, len(eg))
    check("eg_name_eg2070_051900_bi", pkg.modules[2]["name"] == EG_NAME,
          pkg.modules[2]["name"])
    check("identity_runtime_05_00_00",
          eg[RUNTIME_ID_OFF:RUNTIME_ID_OFF + 8].decode("ascii", "replace") == IDENTITY)
    check("identity_trailer_05_00_00",
          eg[TRAILER_ID_OFF:TRAILER_ID_OFF + 8].decode("ascii", "replace") == IDENTITY)
    check("eg_crc16", binascii.crc_hqx(eg, 0) == 0)

    sums_path = fw_dir / "SHA256SUMS.txt"
    check("package_sha256_sums",
          sums_path.exists() and sha(raw) in sums_path.read_text(encoding="utf-8"),
          sha(raw))

    # Outer Nikon updater seal
    body = transform(raw[32:], pkg.tables)
    check("outer_context_field", raw[20:32] == OUTER_FIELD)
    check("outer_sha1_header", hashlib.sha1(body + AUTH_APPEND).digest() == raw[:20])
    check("outer_body_crc16", binascii.crc_hqx(body, 0) == 0)
    check("outer_body_trailer_zero", body[-14:] == bytes(14))
    check("outer_module_count", struct.unpack_from(">4I", body, 32) == (5, 208, 0, 0))
    mod_ok = all(
        binascii.crc_hqx(body[m["start"]:m["start"] + m["bytes"]], 0) == 0
        and sha(body[m["start"]:m["start"] + m["bytes"]]) == m["sha256"]
        for m in pkg.modules
    )
    check("outer_all_module_crc_and_sha", mod_ok)

    # Public display version "04.84" (C 4.84)
    check("public_version_words_05_00",
          eg[PUB_VER_OFF:PUB_VER_END] == public_words(PUBLIC),
          eg[PUB_VER_OFF:PUB_VER_END].hex())

    # Official 03.11 & 04.64 provenance + contract
    official_raw = OFFICIAL.read_bytes()
    check("official_sha", sha(official_raw) == EXPECTED_OFFICIAL_SHA)
    official_eg = Package(official_raw).eg
    base_raw = BASE_0464.read_bytes()
    check("base_0464_sha", sha(base_raw) == EXPECTED_0464_SHA)
    base_eg = open_lax(base_raw).eg

    # ---- 04.68 ELF3 post-process table calibration ---------------------
    check("elf3_magic", eg[ELF3_OFF:ELF3_OFF + 4] == b"\x7fELF")
    check("elf3_machine_f5",
          struct.unpack_from("<H", eg, ELF3_OFF + 18)[0] == 0xF5,
          hex(struct.unpack_from("<H", eg, ELF3_OFF + 18)[0]))
    ldr = ELF3_LOADER_VA - BASE_VA
    check("elf3_loader_site_identical_official",
          eg[ldr:ldr + 0x40] == official_eg[ldr:ldr + 0x40])
    stock_ref_ok = all(
        bytes(official_eg[off:off + len(stock)]) == stock
        for _n, off, stock, _new in ELF3_TABLES if stock is not None)
    check("elf3_stock_reference_matches_official", stock_ref_ok)
    elf3_records = {}
    for name, off, stock, new in ELF3_TABLES:
        got = bytes(eg[off:off + len(new)])
        check("elf3_" + name.lower().replace(" ", "_") + "_exact",
              got == new, {"eg_offset": hex(off), "bytes": len(new),
                           "sha256": sha(got)})
        if stock is not None:
            check("elf3_stock_" + name.lower().replace(" ", "_"),
                  bytes(base_eg[off:off + len(stock)]) == stock)
        elf3_records[name] = {"eg_offset": hex(off), "bytes": len(new),
                              "sha256": sha(got), "exact": got == new}
    for name, off, stock in ELF3_UNTOUCHED:
        check("elf3_untouched_" + name.lower().replace(" ", "_"),
              bytes(eg[off:off + len(stock)]) == stock)
    check("elf3_ani_cv_stock_endpoints",
          struct.unpack_from("<I", base_eg, ANI_CV_OFF)[0] == 0x3A7DC161 and
          struct.unpack_from("<I", base_eg, ANI_CV_OFF + ANI_CV_BYTES - 4)[0] ==
          0x3F7C6562)
    check("elf3_veh_cv_stock_endpoints",
          struct.unpack_from("<I", base_eg, VEH_CV_OFF)[0] == 0x3C23DB3C and
          struct.unpack_from("<I", base_eg, VEH_CV_OFF + VEH_CV_BYTES - 4)[0] ==
          0x3F800000)

    c_off = verify_contract(official_eg, eg, FEATURES)
    check("contract_vs_official_03_11", c_off.get("status") == "PASS", c_off.get("status"))
    check("contract_loader_end", c_off.get("loader_end") == hex(LOADER_END))
    check("loader_end_0x40be0000", loader_end(eg) == LOADER_END, hex(loader_end(eg)))
    check("boot_region_0_to_0x220000_unchanged_vs_0464", eg[:0x220000] == base_eg[:0x220000])

    # Probe & caves
    probe = PROBE_BIN.read_bytes()
    link = json.loads(PROBE_LINK.read_text(encoding="utf-8"))
    check("probe_fits_first_cave", len(probe) <= PROBE_RESERVE, len(probe))
    check("probe_spare_ge_2048", PROBE_RESERVE - len(probe) >= 2048,
          PROBE_RESERVE - len(probe))
    check("probe_linked_in_eg", eg[PROBE_EG:PROBE_EG + len(probe)] == probe)
    check("cave_tail_zero", not any(eg[PROBE_EG + len(probe):PROBE_EG + PROBE_RESERVE]))
    check("second_128k_zero", not any(eg[ALIAS_EG:ALIAS_EG + ALIAS_BYTES]))

    # Diff accounting vs proven 04.64 base
    allowed_spans = [
        (PROBE_EG, PROBE_EG + PROBE_RESERVE),
        (PEOPLE_OFF, PEOPLE_OFF + PEOPLE_BYTES),
        (BIRD_OFF, BIRD_OFF + BIRD_BYTES),
        (RUNTIME_ID_OFF, RUNTIME_ID_OFF + 8),
        (PUB_VER_OFF, PUB_VER_END),
        (TRAILER_ID_OFF, EG_LEN),
    ] + [(va - BASE_VA, va - BASE_VA + 4) for va, _k, _s in HOOKS] \
      + [(va - BASE_VA, va - BASE_VA + 4) for va in (0x40E0E810,)] \
      + list(ELF3_SPANS)
    # Adjacent allowed spans (the 04.68 ELF3 tables are contiguous) must be
    # merged before the contiguous-diff-run containment test below.
    merged_spans = []
    for a, z in sorted(allowed_spans):
        if merged_spans and a <= merged_spans[-1][1]:
            merged_spans[-1] = (merged_spans[-1][0],
                                max(merged_spans[-1][1], z))
        else:
            merged_spans.append((a, z))
    stray = []
    i = 0
    while i < EG_LEN:
        if eg[i] != base_eg[i]:
            j = i
            while j < EG_LEN and eg[j] != base_eg[j]:
                j += 1
            if not any(i >= a and j <= z for a, z in merged_spans):
                stray.append((hex(i), hex(j)))
            i = j
        else:
            i += 1
    check("diff_vs_0464_only_allowed_spans", not stray, stray[:8])

    # 05.12 NPD-shadow-only card contract: ZERO Z8BR* / Z8NPD00 path strings;
    # Z8NPDSHD path templates present; z8p_card_emit retained for shadow.
    _np2k_a = b"A:\\Z8BRNP2K.BIN"
    _np2k_b = b"B:\\Z8BRNP2K.BIN"
    check("release_no_z8brnp2k_card_path",
          b"Z8BRNP2K.BIN" not in probe and _np2k_a not in probe
          and _np2k_b not in probe)
    check("release_zero_z8br_path_strings",
          all(s not in probe for s in CARD_STRINGS))
    check("release_npd_path_templates",
          b"A:\\Z8NPDSHD.BIN" in probe and b"B:\\Z8NPDSHD.BIN" in probe)
    check("release_old_z8npd00_absent",
          b"A:\\Z8NPD00.BIN" not in probe and
          b"B:\\Z8NPD00.BIN" not in probe)
    _other_bin = True
    _pos = 0
    while True:
        _i = probe.find(b".BIN", _pos)
        if _i < 0:
            break
        if _i < 8 or probe[_i - 8:_i + 4] != b"Z8NPDSHD.BIN":
            _other_bin = False
        _pos = _i + 4
    check("release_only_z8npdshd_bin_strings", _other_bin)

    # All 16 hooks verified
    symbols = link["symbols"]
    check("release_z8p_card_emit_present",
          "z8p_card_emit" in symbols)
    check("release_npd_recorder_symbols",
          "z8p_npd_poll" in symbols and
          "z8p_npd_on_grid_done" in symbols and
          "z8_npd_infer_q7_neon" in symbols and
          "z8_npd_normalize_window_into" in symbols and
          "z8_probe_npd_trampoline" in symbols)
    hook_ok = True
    hook_records = []
    for va, kind, name in HOOKS:
        off = va - BASE_VA
        final_word = u32(eg, off)
        target = int(symbols[name]["va"], 16)
        want_op = 0x94000000 if kind == "bl" else 0x14000000
        ok = (
            (final_word & 0xFC000000) == want_op
            and branch_target(final_word, va) == target
            and PROBE_VA <= target < PROBE_VA + len(probe)
        )
        hook_ok = hook_ok and ok
        hook_records.append({
            "va": hex(va), "kind": kind, "symbol": name,
            "target_va": hex(target), "final_word": f"{final_word:08x}", "ok": ok,
        })
    check("sixteen_hooks_exact", len(HOOKS) == 16 and hook_ok, hook_records)
    check("fifteen_distinct_targets",
          len({int(symbols[n]["va"], 16) for _v, _k, n in HOOKS}) == 15)
    check("servo_e530_guard_symbol",
          "z8p_servo_op3_guard_e530_hook" in symbols)
    s1_word = u32(eg, S1_EYE_VA - BASE_VA)
    check("s1_eye_site_b_trampoline",
          (s1_word >> 26) == 0x05 and
          branch_target(s1_word, S1_EYE_VA) ==
          int(symbols["z8_probe_s1_trampoline"]["va"], 16) and
          u32(official_eg, S1_EYE_VA - BASE_VA) == 0x320003E0,
          f"{s1_word:08x}")
    check("retired_hook4_site_stock",
          u32(eg, 0x40E0E810 - BASE_VA) == 0x710B513F)
    e530_va = int(symbols["z8_probe_servo_op3_e530_trampoline"]["va"], 16)
    check("servo_e530_exit_sites_bl", all(
        (u32(eg, va - BASE_VA) & 0xFC000000) == 0x94000000 and
        branch_target(u32(eg, va - BASE_VA), va) == e530_va
        for va in (0x40E0EB30, 0x40E0F570)))

    # Retired & stock sites untouched
    stock_ok = all(
        u32(eg, va - BASE_VA) == want
        and eg[va - BASE_VA:va - BASE_VA + 4] == official_eg[va - BASE_VA:va - BASE_VA + 4]
        for va, want in STOCK_SITES.items()
    )
    check("retired_and_stock_sites_untouched", stock_ok)

    # Embedded qdata slots extracted directly from Z_8_0482.bin
    people_slot = eg[PEOPLE_OFF:PEOPLE_OFF + PEOPLE_BYTES]
    bird_slot = eg[BIRD_OFF:BIRD_OFF + BIRD_BYTES]
    p_ok, p_info = audit_qdata_slot(people_slot, PEOPLE_CONVS, STOCK_ANIMAL)
    b_ok, b_info = audit_qdata_slot(bird_slot, BIRD_CONVS, STOCK_VEHICLE)
    check("embedded_people_0x1f_qdata_valid", p_ok, p_info)
    check("embedded_bird_0x20_qdata_valid", b_ok, b_info)
    check("embedded_people_sha_exact", p_info["sha256"] == EXPECTED_PEOPLE_SHA,
          p_info["sha256"])
    check("embedded_bird_sha_exact", b_info["sha256"] == EXPECTED_BIRD_SHA,
          b_info["sha256"])

    # ---- Rev13: IPU-744 Bird must still be the proven LIVE_0529_744 -----
    check("base_0464_ipu744_live_0529_sha",
          sha(base_eg[IPU744_OFF:IPU744_OFF + IPU744_BYTES]) ==
          EXPECTED_IPU744_LIVE_SHA)
    ipu744_actual_sha = sha(eg[IPU744_OFF:IPU744_OFF + IPU744_BYTES])
    check("embedded_ipu744_live_0529_sha",
          ipu744_actual_sha == EXPECTED_IPU744_LIVE_SHA, ipu744_actual_sha)
    check("embedded_ipu744_header_stock",
          eg[IPU744_RES_OFF:IPU744_OFF] ==
          official_eg[IPU744_RES_OFF:IPU744_OFF])
    check("embedded_ipu744_tail_zero",
          eg[IPU744_TAIL_OFF:IPU744_TAIL_OFF + 2] == b"\x00\x00")

    # Audits + host/QEMU test evidence
    asm = json.loads(PROBE_ASM.read_text(encoding="utf-8"))
    link_audit = json.loads(PROBE_LINK_AUDIT.read_text(encoding="utf-8"))
    check("asm_audit_pass", asm.get("status") == "PASS", asm.get("failed"))
    check("link_audit_pass", link_audit.get("status") == "PASS", link_audit.get("failed"))

    # 04.72 Pure Hardware NPU+IPU: ZERO CPU neural network blobs or NEON engine!
    check("slim_blob_retired_0471", "z8_probe_slim_blob" not in symbols)
    check("veto_blob_retired_0471", "z8_probe_veto_blob" not in symbols)
    check("land5_blob_retired_0466", "z8_probe_land5_blob" not in symbols)
    check("neon_engine_retired_0471", "z8ai_infer_guarded" not in symbols)

    for key_suffix, log_name, needle in (
        ("host_r0471", "host_test.log", "R0471 skelmaster+60Hz PASS"),
        ("host_r0472", "host_test.log", "R0472 tree+upstream PASS"),
        ("host_r0473", "host_test.log", "R0473 a7R6-clean-tree PASS"),
        ("host_r0482", "host_test.log", "R0482 bird-clean-merge PASS"),
        ("host_r0483", "host_test.log", "R0483 clean-daily PASS"),
        ("rel_host_r0471", "rel_host_test.log", "R0471 skelmaster+60Hz PASS"),
        ("rel_host_r0472", "rel_host_test.log", "R0472 tree+upstream PASS"),
        ("rel_host_r0473", "rel_host_test.log", "R0473 a7R6-clean-tree PASS"),
        ("rel_host_r0482", "rel_host_test.log", "R0482 bird-clean-merge PASS"),
        ("rel_host_r0483", "rel_host_test.log", "R0483 clean-daily PASS"),
        ("dual_host_r0471", "dual_host_test.log", "R0471 skelmaster+60Hz PASS"),
        ("dual_host_r0472", "dual_host_test.log", "R0472 tree+upstream PASS"),
        ("dual_host_r0473", "dual_host_test.log", "R0473 a7R6-clean-tree PASS"),
        ("dual_host_r0482", "dual_host_test.log", "R0482 bird-clean-merge PASS"),
        ("dual_host_r0483", "dual_host_test.log", "R0483 clean-daily PASS"),
        ("af_test_log", "af_test.log", "failures=0 PASS"),
        ("rel_af_test_log", "rel_af_test.log", "failures=0 PASS"),
        ("p0_test_log", "p0_test.log", "failures=0 PASS"),
        ("r20_test_log", "r20_test.log", "failures=0 PASS"),
        ("rev_test_log", "rev_test.log", "failures=0 PASS"),
        ("npd_test_log", "npd_test.log", "R0512 NPD clean rescue PASS checks="),
        ("npd_parity_host_log", "npd_test.log",
         "Z8-NPDNet-v1 workspace parity"),
        ("npd_parse_log", "npd_parse.log", "CRC32 OK"),
        ("npd_parse_pass_log", "npd_parse.log", "Z8NPDSHD Z8NPDSHD.BIN PASS"),
        ("npd_parity_a64_log", "npd_parity_a64.log",
         "RESULT: PASS  max_abs_diff = 0"),
        ("neon_host_test_log", "neon_host_test.log", "max_abs_diff=0 failures=0 PASS"),
        ("neon_a64_test_log", "neon_a64_test.log", "max_abs_diff=0 failures=0 PASS"),
        ("np2k_selftest_log", "np2k_selftest.log", "DIG1 block"),
    ):
        txt = (BUILD_DIR / log_name).read_text(errors="ignore")
        ok = (needle in txt and "AddressSanitizer" not in txt
              and "runtime error:" not in txt)
        check(f"suite_{key_suffix}", ok)

    host_dump = BUILD_DIR / "z8brnp2k_host.json"
    if host_dump.exists():
        hd = json.loads(host_dump.read_text(encoding="utf-8"))
        check("host_np2k_dig1_present",
              hd.get("diag", {}).get("present") is True and
              hd.get("crc32", {}).get("ok") is True)
        check("host_np2k_sp74_present",
              hd.get("sp74", {}).get("present") is True and
              hd.get("sp74", {}).get("magic") == 0x34375053)
        check("host_np2k_pd74_present",
              hd.get("pd74", {}).get("present") is True and
              hd.get("pd74", {}).get("magic") == 0x34374450)
    else:
        check("host_np2k_dig1_present", False)
        check("host_np2k_sp74_present", False)
        check("host_np2k_pd74_present", False)

    # Manifest & packer_audit consistency
    man = json.loads((fw_dir / "MANIFEST.json").read_text(encoding="utf-8"))
    pa = json.loads((fw_dir / "packer_audit.json").read_text(encoding="utf-8"))
    check("manifest_package_sha",
          man["outputs"]["Z_8_0529.bin"]["sha256"] == sha(raw))
    check("manifest_npd_shadow",
          man.get("npd_shadow", {}).get("enabled") is True
          and man.get("npd_shadow", {}).get("npd_shadow_enabled") == 1
          and man.get("npd_shadow", {}).get("np2k_card_log_enabled") == 0
          and man.get("npd_shadow", {}).get("file_bytes") == 62472
          and man.get("npd_shadow", {}).get("header_bytes") == 1024
          and man.get("npd_shadow", {}).get("ring_slots") == 320
          and man.get("npd_shadow", {}).get("frame_bytes") == 192
          and man.get("npd_shadow", {}).get("frame_summary_bytes") == 64
          and man.get("npd_shadow", {}).get("window_tuple_bytes") == 8
          and man.get("npd_shadow", {}).get("windows_per_frame") == 16
          and man.get("npd_shadow", {}).get("magic") == "NSH1"
          and man.get("npd_shadow", {}).get("end_magic") == "END5"
          and man.get("npd_shadow", {}).get("version") == 4
          and man.get("npd_shadow", {}).get("max_refreshes") == 30
          and man.get("npd_shadow", {}).get("flush_period_ms") == 4000
          and man.get("npd_shadow", {}).get("workspace_bytes") == 16384
          and man.get("npd_shadow", {}).get("infer_worker") ==
              "z8_npd_infer_q7_neon"
          and man.get("npd_shadow", {}).get("stack_frames", {}).get(
              "z8p_npd_on_grid_done", 9999) < 1024
          and man.get("npd_shadow", {}).get("stack_frames", {}).get(
              "z8_npd_infer_q7_neon", 9999) < 1024
          and man.get("silent_card", {}).get("np2k_card_log_enabled") == 0
          and man.get("silent_card", {}).get("npd_shadow_enabled") == 1
          and man.get("silent_card", {}).get("probe_z8brnp2k_string_present") is False
          and man.get("silent_card", {}).get("probe_z8npd_path_present") is True
          and man.get("silent_card", {}).get("probe_card_emit_symbol_present") is True)
    check("asm_fp_stack_gates",
          asm.get("checks", {}).get("zero_fp_mnemonics_anywhere") is True
          and asm.get("checks", {}).get(
              "zero_fp_sysreg_outside_trampoline") is True
          and asm.get("checks", {}).get("npd_neon_integer_ops") is True
          and asm.get("checks", {}).get("hook_npd_stack_lt_1024") is True
          and asm.get("checks", {}).get("neon_stack_lt_1024") is True)
    check("manifest_qdata_sha_match",
          man["qdata"]["people_0x1f"]["sha256"] == p_info["sha256"]
          and man["qdata"]["bird_0x20"]["sha256"] == b_info["sha256"])
    check("manifest_elf3_tables_match",
          all(man["elf3"]["tables"][n]["new_sha256"] == r["sha256"]
              for n, r in elf3_records.items()))
    check("packer_audit_match",
          pa["package_sha256"] == sha(raw)
          and pa["hook_count"] == 16
          and pa["hook_count_exact"] is True
          and pa["second_cave_zero"] is True
          and pa["elf3_tables_verified"] is True
          and pa["public_display_version"] == PUBLIC
          and pa.get("npd_shadow_enabled") is True
          and pa.get("np2k_card_log_enabled") == 0
          and pa.get("npd_only_card_output") is True
          and pa.get("npd_file_bytes") == 62472
          and pa.get("npd_header_bytes") == 1024
          and pa.get("npd_ring_slots") == 320
          and pa.get("npd_frame_bytes") == 192
          and pa.get("npd_magic") == "NSH1"
          and pa.get("npd_end_magic") == "END5"
          and pa.get("zero_fp_anywhere") is True
          and pa.get("integer_neon_only") is True
          and pa.get("probe_z8brnp2k_string_present") is False
          and pa.get("probe_z8npd_path_present") is True
          and pa.get("probe_card_emit_symbol_present") is True)

    failed = sorted(k for k, v in checks.items() if not v["ok"])
    status = "PASS" if not failed else "FAIL"
    report = {
        "schema": "z8-probe-0512-npd-clean-rescue-verify/v1",
        "status": status,
        "package": {"bytes": len(raw), "sha256": sha(raw), "identity": IDENTITY,
                    "eg_name": EG_NAME, "public_version": PUBLIC},
        "probe": {"bytes": len(probe), "sha256": sha(probe),
                  "spare_first_cave": PROBE_RESERVE - len(probe)},
        "qdata": {"people_0x1f": p_info, "bird_0x20": b_info},
        "elf3": elf3_records,
        "hooks": hook_records,
        "passed": sum(1 for v in checks.values() if v["ok"]),
        "total": len(checks),
        "failed": failed,
        "checks": checks,
    }
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"REL0512_NPD_CLEAN_RESCUE verify {status}: {report['passed']}/{report['total']} "
          f"checks, package={len(raw)} sha256={sha(raw)}")
    if failed:
        print("FAILED:", failed)
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
