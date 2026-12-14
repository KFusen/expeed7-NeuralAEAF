#!/usr/bin/env python3
"""Independent 04.66.00 (`C 4.66`) Dual-Skeleton NP2K package audit.

Re-derives every release, contract, hook, cave, sanitizer, and embedded qdata
invariant directly from `dist-probe-0466-np2k-dual/Z_8_0466.bin`, official
`Z_8_0311.bin`, and proven real-Z8 base `Z_8_0464.bin`.
"""
from __future__ import annotations

import argparse
import binascii
import hashlib
import json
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

FINAL = ROOT / "dist-probe-0466-np2k-dual" / "Z_8_0466.bin"
FINAL_MANIFEST = ROOT / "dist-probe-0466-np2k-dual" / "MANIFEST.json"
SUMS = ROOT / "dist-probe-0466-np2k-dual" / "SHA256SUMS.txt"
PACKER_AUDIT = ROOT / "dist-probe-0466-np2k-dual" / "packer_audit.json"
BASE_0464 = ROOT / "dist-probe-0464-np2k" / "Z_8_0464.bin"
STOCK_ANIMAL = ROOT / "repos" / "expeed7-models" / "e7_weights" / "neupro_s" / "qdata_animal.bin"
STOCK_VEHICLE = ROOT / "repos" / "expeed7-models" / "e7_weights" / "neupro_s" / "qdata_vehicle.bin"
OFFICIAL = pathlib.Path("/mnt/e/3059/Z_8_0311.bin")
if not OFFICIAL.exists():
    OFFICIAL = pathlib.Path(r"e:\3059\Z_8_0311.bin")

BUILD_DIR = HERE.parent / "build_rel0466_np2k_dual"
PROBE_BIN = BUILD_DIR / "z8_probe_linked.bin"
PROBE_LINK = BUILD_DIR / "z8_probe_link.json"
PROBE_ASM = BUILD_DIR / "stage_rel0466_np2k_dual_asm_audit.json"
PROBE_LINK_AUDIT = BUILD_DIR / "stage_rel0466_np2k_dual_link_audit.json"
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
IDENTITY = "04.66.00"
PUBLIC = "04.66"
EG_NAME = "eg2070_046600.bi"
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
FEATURES = ["video-recording", "log-colour", "still-photo-tools", "raw-precapture"]

REV_BRAKE_VA = 0x40E0EB30
HOOKS = (
    (0x40DFF680, "b",  "z8_probe_result_trampoline"),
    (0x40DB56E0, "b",  "z8_probe_publish_trampoline"),
    (0x403805BC, "b",  "z8_probe_spawn_trampoline"),
    (0x40E0E810, "b",  "z8_probe_static_servo_trampoline"),
    (0x40DFF66C, "b",  "z8_probe_mode_tap_trampoline"),
    (0x410F2F38, "b",  "z8_probe_cand_tap_trampoline"),
    (0x40E1F854, "b",  "z8_probe_r19_vote_trampoline"),
    (0x40DFFC78, "b",  "z8_probe_r19_err_trampoline"),
    (0x40E0EB30, "bl", "z8_probe_rev_brake_trampoline"),
    (0x40FE76A8, "b",  "z8_probe_h2_trampoline"),
    (0x40FE7E68, "b",  "z8_probe_h3_trampoline"),
    (0x40FEBA20, "b",  "z8_probe_h1_trampoline"),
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
}
CARD_STRINGS = (b"Z8BRB2P6", b"Z8R5REID", b"R19T", b"Z8BRL2AF", b"Z8BRAF6B",
                b"Z8BRBOT.BIN", b"Z8BRAF.BIN", b"Z8BRL2.BIN",
                b"Z8BR_B2P.BIN", b"Z8BR_DUMP.BIN", b"Z8BR_CR",
                b"Z8BRPPL.BIN")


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
                    default=HERE / "stage_rel0466_np2k_dual_verify.json")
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
    check("eg_name_eg2070_046600_bi", pkg.modules[2]["name"] == EG_NAME,
          pkg.modules[2]["name"])
    check("identity_runtime_04_66_00",
          eg[RUNTIME_ID_OFF:RUNTIME_ID_OFF + 8].decode("ascii", "replace") == IDENTITY)
    check("identity_trailer_04_66_00",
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

    # Public display version "04.66" (C 4.66)
    check("public_version_words_04_66",
          eg[PUB_VER_OFF:PUB_VER_END] == public_words(PUBLIC),
          eg[PUB_VER_OFF:PUB_VER_END].hex())

    # Official 03.11 & 04.64 provenance + contract
    official_raw = OFFICIAL.read_bytes()
    check("official_sha", sha(official_raw) == EXPECTED_OFFICIAL_SHA)
    official_eg = Package(official_raw).eg
    base_raw = BASE_0464.read_bytes()
    check("base_0464_sha", sha(base_raw) == EXPECTED_0464_SHA)
    base_eg = open_lax(base_raw).eg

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
    ] + [(va - BASE_VA, va - BASE_VA + 4) for va, _k, _s in HOOKS]
    stray = []
    i = 0
    while i < EG_LEN:
        if eg[i] != base_eg[i]:
            j = i
            while j < EG_LEN and eg[j] != base_eg[j]:
                j += 1
            if not any(i >= a and j <= z for a, z in allowed_spans):
                stray.append((hex(i), hex(j)))
            i = j
        else:
            i += 1
    check("diff_vs_0464_only_allowed_spans", not stray, stray[:8])

    # Card strings in probe: ONLY A:\Z8BRNP2K.BIN and B:\Z8BRNP2K.BIN
    _np2k_a = b"A:\\Z8BRNP2K.BIN"
    _np2k_b = b"B:\\Z8BRNP2K.BIN"
    _resid = probe.replace(_np2k_a, b"").replace(_np2k_b, b"")
    check("release_only_np2k_card_paths",
          all(s not in probe for s in CARD_STRINGS)
          and probe.count(_np2k_a) == 1 and probe.count(_np2k_b) == 1
          and b".BIN" not in _resid and b"A:\\" not in _resid and b"B:\\" not in _resid)

    # All 12 hooks verified
    symbols = link["symbols"]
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
    check("twelve_hooks_exact", len(HOOKS) == 12 and hook_ok, hook_records)
    check("twelve_distinct_targets",
          len({int(symbols[n]["va"], 16) for _v, _k, n in HOOKS}) == 12)

    # Retired & stock sites untouched
    stock_ok = all(
        u32(eg, va - BASE_VA) == want
        and eg[va - BASE_VA:va - BASE_VA + 4] == official_eg[va - BASE_VA:va - BASE_VA + 4]
        for va, want in STOCK_SITES.items()
    )
    check("retired_and_stock_sites_untouched", stock_ok)

    # Embedded qdata slots extracted directly from Z_8_0466.bin
    people_slot = eg[PEOPLE_OFF:PEOPLE_OFF + PEOPLE_BYTES]
    bird_slot = eg[BIRD_OFF:BIRD_OFF + BIRD_BYTES]
    p_ok, p_info = audit_qdata_slot(people_slot, PEOPLE_CONVS, STOCK_ANIMAL)
    b_ok, b_info = audit_qdata_slot(bird_slot, BIRD_CONVS, STOCK_VEHICLE)
    check("embedded_people_0x1f_qdata_valid", p_ok, p_info)
    check("embedded_bird_0x20_qdata_valid", b_ok, b_info)

    # Audits + host/QEMU test evidence
    asm = json.loads(PROBE_ASM.read_text(encoding="utf-8"))
    link_audit = json.loads(PROBE_LINK_AUDIT.read_text(encoding="utf-8"))
    check("asm_audit_pass", asm.get("status") == "PASS", asm.get("failed"))
    check("link_audit_pass", link_audit.get("status") == "PASS", link_audit.get("failed"))

    # Slim & VetoNet bit-identical to proven R3
    base_probe = BASE_PROBE.read_bytes()
    base_link = json.loads(BASE_LINK.read_text(encoding="utf-8"))
    def get_blob(l, b, name, n):
        v = int(l["symbols"][name]["va"], 16)
        return b[v - PROBE_VA:v - PROBE_VA + n]
    check("slim_blob_identical_r3",
          get_blob(link, probe, "z8_probe_slim_blob", SLIM_BYTES) ==
          get_blob(base_link, base_probe, "z8_probe_slim_blob", SLIM_BYTES))
    check("veto_blob_identical_r3",
          get_blob(link, probe, "z8_probe_veto_blob", VETO_BYTES) ==
          get_blob(base_link, base_probe, "z8_probe_veto_blob", VETO_BYTES))

    for log_name, needle in (
        ("host_test.log", "R0466 dual PASS"),
        ("rel_host_test.log", "R0466 dual PASS"),
        ("af_test.log", "failures=0 PASS"),
        ("rel_af_test.log", "failures=0 PASS"),
        ("p0_test.log", "failures=0 PASS"),
        ("r20_test.log", "failures=0 PASS"),
        ("rev_test.log", "failures=0 PASS"),
        ("neon_host_test.log", "max_abs_diff=0 failures=0 PASS"),
        ("neon_a64_test.log", "max_abs_diff=0 failures=0 PASS"),
    ):
        txt = (BUILD_DIR / log_name).read_text(errors="ignore")
        ok = (needle in txt and "AddressSanitizer" not in txt
              and "runtime error:" not in txt)
        check(f"suite_{log_name.replace('.', '_')}", ok)

    # Manifest & packer_audit consistency
    man = json.loads((fw_dir / "MANIFEST.json").read_text(encoding="utf-8"))
    pa = json.loads((fw_dir / "packer_audit.json").read_text(encoding="utf-8"))
    check("manifest_package_sha",
          man["outputs"]["Z_8_0466.bin"]["sha256"] == sha(raw))
    check("manifest_qdata_sha_match",
          man["qdata"]["people_0x1f"]["sha256"] == p_info["sha256"]
          and man["qdata"]["bird_0x20"]["sha256"] == b_info["sha256"])
    check("packer_audit_match",
          pa["package_sha256"] == sha(raw)
          and pa["hook_count"] == 12
          and pa["second_cave_zero"] is True
          and pa["public_display_version"] == PUBLIC)

    failed = sorted(k for k, v in checks.items() if not v["ok"])
    status = "PASS" if not failed else "FAIL"
    report = {
        "schema": "z8-probe-0466-np2k-dual-verify/v1",
        "status": status,
        "package": {"bytes": len(raw), "sha256": sha(raw), "identity": IDENTITY,
                    "eg_name": EG_NAME, "public_version": PUBLIC},
        "probe": {"bytes": len(probe), "sha256": sha(probe),
                  "spare_first_cave": PROBE_RESERVE - len(probe)},
        "qdata": {"people_0x1f": p_info, "bird_0x20": b_info},
        "hooks": hook_records,
        "passed": sum(1 for v in checks.values() if v["ok"]),
        "total": len(checks),
        "failed": failed,
        "checks": checks,
    }
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"REL0466_DUAL verify {status}: {report['passed']}/{report['total']} "
          f"checks, package={len(raw)} sha256={sha(raw)}")
    if failed:
        print("FAILED:", failed)
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
