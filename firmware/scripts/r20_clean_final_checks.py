#!/usr/bin/env python3
"""05.29.00 NPD-Shadow final independent checks.

Reads the packed image, linked probe, audits, host logs and optional QEMU
Part C report and asserts every acceptance gate.  The deterministic re-pack is
performed in an isolated temporary directory and must be byte-identical.
"""
from __future__ import annotations

import binascii
import hashlib
import json
import pathlib
import shutil
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
from r20_clean_pkg import open_package  # noqa: E402

DIST = ROOT / "dist-probe-0529-s1-eye"
PKG = DIST / "Z_8_0529.bin"
MANIFEST = DIST / "MANIFEST.json"
AUDIT = DIST / "packer_audit.json"
SUMS = DIST / "SHA256SUMS.txt"
NOTES = DIST / "RELEASE_NOTES.md"
BUILD = HERE.parent / "build_rel0512_npd_clean_rescue"

EG_LEN = 81_807_711
PACKAGE_BYTES = 99_051_117
EG_NAME = "eg2070_052900.bi"
IDENTITY = "05.29.00"
PUBLIC = "05.29"
RUNTIME_ID_OFF = 0x14EAA90
TRAILER_ID_OFF = EG_LEN - 11
PUB_VER_OFF = 0xEB29FC
HOOK_COUNT = 16
HOOK14_SITE = 0x40E2C1A4
HOOK14_STOCK = 0x97FC0530
NPDSHD_FILE_BYTES = 62_472
NPDSHD_HEADER_BYTES = 1_024
NPDSHD_RING_SLOTS = 320
NPDSHD_FRAME_BYTES = 192
NPDSHD_WINDOWS = 16

# ---- Rev13: IPU-744 Bird stays at LIVE_0529_744 ----------------------------
IPU744_OFF = 0x021B00B0
IPU744_BYTES = 1_543_726
IPU744_TAIL_OFF = 0x02328EDE
EXPECTED_IPU744_LIVE_SHA = "fe7c33deec249b6f3d8d977152acb33df758007cb5bc49d2c38f3d16299f94db"


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def u32(b: bytes, off: int) -> int:
    return struct.unpack_from("<I", b, off)[0]


def public_words(version: str) -> bytes:
    raw = version.encode("ascii")
    return struct.pack(
        "<3I", 0x52800008 | (int.from_bytes(raw[:2], "little") << 5),
        0x72A00008 | (int.from_bytes(raw[2:4], "little") << 5),
        0x52800009 | (raw[4] << 5))


def main() -> int:
    checks: dict[str, bool] = {}
    details: dict[str, object] = {}

    def ck(name: str, ok: bool) -> None:
        checks[name] = bool(ok)

    raw = PKG.read_bytes()
    man = json.loads(MANIFEST.read_text(encoding="utf-8"))
    aud = json.loads(AUDIT.read_text(encoding="utf-8"))
    pkg = open_package(raw)
    eg = pkg.eg

    # ---- package identity / seal -------------------------------------
    ck("package_exists", PKG.is_file())
    ck("package_bytes", len(raw) == PACKAGE_BYTES)
    pkg_sha = sha(raw)
    ck("package_sha256_manifest",
       man.get("outputs", {}).get("Z_8_0529.bin", {}).get("sha256") == pkg_sha)
    ck("package_sums", pkg_sha in SUMS.read_text(encoding="utf-8"))
    ck("eg_bytes", len(eg) == EG_LEN)
    ck("eg_name", pkg.modules[2]["name"] == EG_NAME)
    ck("runtime_identity", eg[RUNTIME_ID_OFF:RUNTIME_ID_OFF + 8] ==
       IDENTITY.encode())
    ck("trailer_identity", eg[TRAILER_ID_OFF:TRAILER_ID_OFF + 8] ==
       IDENTITY.encode())
    ck("eg_crc16", binascii.crc_hqx(eg, 0) == 0)
    ck("public_display_05_00", eg[PUB_VER_OFF:PUB_VER_OFF + 12] ==
       public_words(PUBLIC))
    ck("manifest_identity", man.get("identity") == IDENTITY)
    ck("manifest_eg_name",
       man.get("eg_module", {}).get("name") == EG_NAME)
    ck("manifest_output", "Z_8_0529.bin" in (man.get("outputs") or {}))
    ck("packer_audit_pass", aud.get("package_sha256") == pkg_sha)
    ck("notes_identity", IDENTITY in NOTES.read_text(encoding="utf-8"))
    ck("notes_public_5_29", "05.29" in NOTES.read_text(encoding="utf-8"))

    # ---- probe / cave / control --------------------------------------
    probe = (BUILD / "z8_probe_linked.bin").read_bytes()
    link = json.loads((BUILD / "z8_probe_link.json").read_text())
    asm = json.loads((BUILD / "stage_rel0512_npd_clean_rescue_asm_audit.json").read_text())
    lnk = json.loads((BUILD / "stage_rel0512_npd_clean_rescue_link_audit.json").read_text())
    ck("probe_le_131072", len(probe) <= 131_072)
    ck("probe_link_size", link["size"] == len(probe))
    ck("probe_link_sha", link["sha256"] == sha(probe))
    ck("probe_manifest_sha",
       man.get("probe", {}).get("sha256") == sha(probe) and
       man.get("probe", {}).get("bytes") == len(probe))
    ck("probe_audit_sha",
       aud.get("probe_sha256") == sha(probe) and
       aud.get("probe_bytes") == len(probe))
    ck("probe_undef_empty", link["undef"] == [])
    ck("first_cave_exact",
       eg[0x40BA0000 - 0x40160000:
          0x40BA0000 - 0x40160000 + len(probe)] == probe and
       not any(eg[0x40BA0000 - 0x40160000 + len(probe):
                  0x40BC0000 - 0x40160000]))
    ck("second_cave_zero", not any(
        eg[0x40BC0000 - 0x40160000:0x40BE0000 - 0x40160000]))
    ck("control_size_0x2000", (BUILD / "offsets.txt").read_text(
        encoding="utf-8").splitlines()[0] == "sizeof=8192")
    ck("no_writable_data_bss", not any(
        s["name"] in (".data", ".bss") and s["bytes"] for s in link["sections"]))
    ck("link_audit_pass", lnk.get("status") == "PASS")
    ck("probe_spare_ge_2048", lnk["probe"]["spare_bytes"] >= 2048)
    ck("fifteen_trampolines", lnk["checks"].get(
        "all_fifteen_trampolines") is True and
       lnk["checks"].get("fifteen_distinct_trampolines") is True)
    e530_va = int(link["symbols"].get(
        "z8_probe_servo_op3_e530_trampoline", {}).get("va", "0"), 16)
    for site in (0x40E0EB30, 0x40E0F570):
        word = u32(eg, site - 0x40160000)
        imm = word & 0x03FFFFFF
        imm -= (imm & 0x02000000) << 1
        ck(f"servo_e530_bl_{site:08x}",
           (word & 0xFC000000) == 0x94000000 and site + imm * 4 == e530_va)
    ck("retired_hook4_site_stock",
       u32(eg, 0x40E0E810 - 0x40160000) == 0x710B513F)
    ck("hook14_bl_site",
       (u32(eg, HOOK14_SITE - 0x40160000) & 0xFC000000) == 0x94000000)
    ck("hook14_present_in_manifest",
       any(r.get("site_va") == hex(HOOK14_SITE) and
           r.get("stock_word") == f"{HOOK14_STOCK:08x}" and
           r.get("symbol") == "z8_probe_npd_trampoline" and
           r.get("instruction") == "bl" for r in aud.get("hooks", [])))
    ck("hook_count_16_manifest",man["hooks"]["count"] == HOOK_COUNT and
       aud.get("hook_count") == HOOK_COUNT and
       aud.get("hook_count_exact") is True)

    # ---- Rev13: IPU-744 Bird stays at LIVE_0529_744 -------------------
    ck("ipu744_live_0529_sha",
       sha(eg[IPU744_OFF:IPU744_OFF + IPU744_BYTES]) ==
       EXPECTED_IPU744_LIVE_SHA)
    ck("ipu744_tail_zero",
       eg[IPU744_TAIL_OFF:IPU744_TAIL_OFF + 2] == b"\x00\x00")

    # ---- NPD-only card contract --------------------------------------
    ck("probe_no_legacy_card_strings",
       all(s not in probe for s in (
           b"Z8BRNP2K.BIN", b"Z8BRPPL.BIN", b"Z8BR_BOOT.BIN",
           b"Z8BR_AF6B.BIN", b"Z8BR_L2AF.BIN", b"Z8BR_B2P.BIN",
           b"Z8BR_DUMP.BIN", b"Z8BR_CR", b"Z8BRB2P6", b"Z8R5REID",
           b"R19T", b"Z8BRL2AF", b"Z8BRAF6B")))
    ck("probe_no_z8brnp2k", b"Z8BRNP2K.BIN" not in probe)
    ck("probe_z8npd_paths",
       b"A:\\Z8NPDSHD.BIN" in probe and b"B:\\Z8NPDSHD.BIN" in probe)
    ck("probe_old_z8npd00_absent",
       b"Z8NPD00.BIN" not in probe)
    ck("probe_card_emit_present", "z8p_card_emit" in link["symbols"])
    ck("probe_npd_symbols",
       all(n in link["symbols"] for n in (
           "z8p_npd_init", "z8p_npd_poll", "z8p_npd_on_grid_done",
           "z8_npd_infer_q7_neon", "z8_npd_normalize_window_into",
           "z8_probe_npd_trampoline")))
    ck("manifest_npd_flags",
       man.get("npd_shadow", {}).get("npd_shadow_enabled") == 1 and
       man.get("npd_shadow", {}).get("np2k_card_log_enabled") == 0 and
       man.get("npd_shadow", {}).get("file_bytes") == NPDSHD_FILE_BYTES and
       man.get("npd_shadow", {}).get("header_bytes") == NPDSHD_HEADER_BYTES and
       man.get("npd_shadow", {}).get("ring_slots") == NPDSHD_RING_SLOTS and
       man.get("npd_shadow", {}).get("frame_bytes") == NPDSHD_FRAME_BYTES and
       man.get("npd_shadow", {}).get("windows_per_frame") == NPDSHD_WINDOWS and
       man.get("npd_shadow", {}).get("magic") == "NSH1" and
       man.get("npd_shadow", {}).get("end_magic") == "END5" and
       man.get("npd_shadow", {}).get("version") == 4 and
       man.get("npd_shadow", {}).get("max_refreshes") == 30 and
       man.get("npd_shadow", {}).get("flush_period_ms") == 4000 and
       man.get("npd_shadow", {}).get("workspace_bytes") == 16384)
    ck("audit_npd_flags",
       aud.get("npd_shadow_enabled") is True and
       aud.get("np2k_card_log_enabled") == 0 and
       aud.get("npd_only_card_output") is True and
       aud.get("probe_card_emit_symbol_present") is True and
       aud.get("probe_z8npd_path_present") is True and
       aud.get("probe_z8brnp2k_string_present") is False and
       aud.get("npd_file_bytes") == NPDSHD_FILE_BYTES and
       aud.get("npd_header_bytes") == NPDSHD_HEADER_BYTES and
       aud.get("npd_ring_slots") == NPDSHD_RING_SLOTS and
       aud.get("npd_frame_bytes") == NPDSHD_FRAME_BYTES and
       aud.get("npd_magic") == "NSH1" and
       aud.get("npd_end_magic") == "END5" and
       aud.get("zero_fp_anywhere") is True and
       aud.get("integer_neon_only") is True)

    # ---- strict ASM audit --------------------------------------------
    elf = asm.get("elf", {})
    ck("asm_audit_pass", asm.get("status") == "PASS")
    ck("asm_zero_at_s1e1r", elf.get("at_s1e1r_count") == 0)
    ck("asm_zero_par_el1", elf.get("par_el1_count") == 0)
    ck("asm_zero_nonworker_simd_fp",
       asm["checks"].get("zero_simd_fp_nonworker_objects") is True)
    ck("asm_zero_r19_div", asm["checks"].get(
        "zero_division_r19_vote_object") is True)
    ck("asm_zero_r20_div", asm["checks"].get(
        "zero_division_r20_geometry_object") is True)
    ck("asm_zero_rev_brake_div", asm["checks"].get(
        "zero_division_rev_brake_object") is True)
    ck("asm_zero_static_af_div", asm["checks"].get(
        "zero_division_static_af_object") is True)
    ck("asm_zero_np2k_div", asm["checks"].get(
        "zero_division_np2k_object") is True)
    ck("asm_zero_npd_div", asm["checks"].get(
        "zero_division_npd_object") is True)
    ck("asm_zero_simd_fp_s1_object", asm["checks"].get(
        "zero_simd_fp_s1_object") is True)
    ck("asm_hook_s1_eye_structural", asm["checks"].get(
        "hook_s1_eye_structural") is True and
       asm["checks"].get("zero_simd_fp_hook_s1_eye") is True)
    ck("asm_s1_stack_lt_1024", asm["checks"].get(
        "s1_stack_lt_1024") is True)
    ck("probe_s1_symbols",
       all(n in link["symbols"] for n in (
           "z8_probe_s1_trampoline", "z8p_s1_on_traw_done")) and
       not any(n in link["symbols"] for n in (
           "z8_probe_static_servo_trampoline",
           "z8_probe_rev_brake_trampoline")))
    ck("asm_hook_s2_structural", asm["checks"].get(
        "hook_s2_structural") is True)
    ck("asm_hook_npd_structural", asm["checks"].get(
        "hook_npd_structural") is True)
    ck("asm_hook_npd_zero_nikon_calls", asm["checks"].get(
        "hook_npd_zero_nikon_calls") is True)
    ck("asm_hook_npd_reaches_grid_done", asm["checks"].get(
        "hook_npd_reaches_on_grid_done") is True)
    ck("asm_neon_zero_fp", asm["checks"].get("neon_zero_fp") is True)
    ck("asm_neon_zero_dot", asm["checks"].get("neon_zero_sdot_udot") is True)
    ck("asm_neon_zero_mmio", asm["checks"].get("neon_zero_mmio") is True)
    ck("asm_zero_fp_anywhere",
       asm["checks"].get("zero_fp_mnemonics_anywhere") is True)
    ck("asm_zero_fp_sysreg_outside_trampoline",
       asm["checks"].get("zero_fp_sysreg_outside_trampoline") is True)
    ck("asm_npd_neon_integer_ops",
       asm["checks"].get("npd_neon_integer_ops") is True)
    ck("asm_hook_npd_stack_lt_1024",
       asm["checks"].get("hook_npd_stack_lt_1024") is True and
       asm.get("stack_frames", {}).get("z8p_npd_on_grid_done", 99999) < 1024)
    ck("asm_neon_stack_lt_1024",
       asm["checks"].get("neon_stack_lt_1024") is True and
       asm.get("stack_frames", {}).get("z8_npd_infer_q7_neon", 99999) < 1024)
    ck("asm_no_hook_to_ai", asm.get("hook_reaches_z8ai") == [])

    # ---- host ASan/UBSan/LSan suites ---------------------------------
    def log(name: str) -> str:
        return (BUILD / name).read_text(errors="ignore")

    def clean(name: str) -> bool:
        t = log(name)
        return ("AddressSanitizer" not in t and "runtime error:" not in t
                and "LeakSanitizer" not in t)

    ck("host_core_pass", "R0483 clean-daily PASS" in log("host_test.log") and
       "failures=0 PASS" in log("host_test.log"))
    ck("host_af_pass", "failures=0 PASS" in log("af_test.log"))
    ck("host_p0_pass", "failures=0 PASS" in log("p0_test.log"))
    ck("host_r20_pass", "failures=0 PASS" in log("r20_test.log") and
       "Static AF-C servo PASS" in log("r20_test.log"))
    # Host-only: z8_probe_rev.c is kept for the standalone host test; the
    # firmware blob omits it (Hook #9 retired in 05.29.00).
    ck("host_reversal_brake_pass",
       "Reversal Brake PASS" in log("rev_test.log") and
       "failures=0 PASS" in log("rev_test.log"))
    ck("release_host_pass", "R0483 clean-daily PASS" in
       log("rel_host_test.log") and "failures=0 PASS" in log("rel_host_test.log"))
    ck("release_af_pass", "failures=0 PASS" in log("rel_af_test.log"))
    ck("dual_host_pass", "R0483 clean-daily PASS" in
       log("dual_host_test.log") and "failures=0 PASS" in log("dual_host_test.log"))
    ck("npd_host_pass",
       "R0512 NPD clean rescue PASS" in log("npd_test.log") and
       "failures=0" in log("npd_test.log") and
       "max_abs_diff=0 PASS" in log("npd_test.log") and
       "NEON Batch-8 vs python" in log("npd_parity_a64.log") and
       "RESULT: PASS  max_abs_diff = 0" in log("npd_parity_a64.log"))
    ck("np2k_parser_selftest",
       "parse_z8brnp2k_v2 selftest PASS" in log("np2k_selftest.log"))
    ck("np2k_host_parse_ok",
       "Z8BRNP2K.BIN v2" in log("np2k_parse.log") and
       "CRC32=" in log("np2k_parse.log") and
       " OK" in log("np2k_parse.log") and
       "DIG1 diagnostics" in log("np2k_parse.log"))
    ck("npd_host_parse_ok",
       "CRC32 OK" in log("npd_parse.log") and
       "Z8NPDSHD Z8NPDSHD.BIN PASS" in log("npd_parse.log"))
    ck("neon_host_crc", "0x084F2EA9" in log("neon_host_test.log") and
       "failures=0 PASS" in log("neon_host_test.log"))
    ck("neon_a64_crc", "0x084F2EA9" in log("neon_a64_test.log") and
       "failures=0 PASS" in log("neon_a64_test.log"))
    for name in ("host_test.log", "af_test.log", "p0_test.log",
                 "r20_test.log", "rev_test.log", "rel_host_test.log",
                 "rel_af_test.log", "dual_host_test.log", "npd_test.log"):
        ck(f"sanitizer_clean_{name}", clean(name))
    iso = json.loads((BUILD / "r20_static_isolation.json").read_text())
    ck("static_isolation", iso.get("status") == "PASS" and
       not any(iso.get("forbidden_in_function", {}).values()))

    # ---- host NPD shadow JSON sanity ---------------------------------
    npdj = BUILD / "z8npdshd_host.json"
    if npdj.exists():
        nd = json.loads(npdj.read_text(encoding="utf-8"))
        hdr = nd.get("header", {})
        ck("npd_json_ok",
           nd.get("ok") is True and
           nd.get("file_bytes") == NPDSHD_FILE_BYTES and
           nd.get("footer", {}).get("crc_ok") is True and
           hdr.get("magic") == "NSH1" and
           hdr.get("version") == 6 and
           hdr.get("np2k_ipu") is not None and
           hdr.get("writes", 0) >= 1 and
           hdr.get("cntfrq") == 24000000 and
           hdr.get("total_h14_frames", 0) >= 8 and
           hdr.get("clean", {}).get("cnt", 0) > 0 and
           hdr.get("d3_rescue", {}).get("total", 0) > 0 and
           hdr.get("bimodal", {}).get("frames", 0) > 0 and
           hdr.get("redbox", {}).get("frames", 0) > 0 and
           nd.get("ring_slots_nonempty", 0) >= 1 and
           (nd.get("header", {}).get("ring", {}).get("count", 0) ==
            nd.get("ring_slots_nonempty")))
    else:
        ck("npd_json_ok", False)

    # ---- independent verify ------------------------------------------
    ver = json.loads((HERE / "stage_rel0512_npd_clean_rescue_verify.json").read_text())
    ck("verify_pass", ver.get("status") == "PASS" and
       ver.get("failed") == [])

    # ---- optional QEMU Part C report (not run in this stage) ---------
    partc_path = HERE / "stage_rel0512_npd_clean_rescue_partC.json"
    details["qemu_partC"] = "not present (reviewer runs Part C separately)"
    if partc_path.exists():
        pc = json.loads(partc_path.read_text(encoding="utf-8"))
        pcc = pc.get("checks", {})
        ck("partC_pass", pc.get("status") == "PASS" and
           pc.get("failed") == [])
        ck("partC_zero_z8br_files", pcc.get("zero_z8br_card_files") is True)
        ck("partC_sixteen_hooks", pcc.get("sixteen_hooks_exact") is True)
        details["qemu_partC"] = {"status": pc.get("status"),
                                 "passed": pc.get("passed"),
                                 "total": pc.get("total")}

    # ---- deterministic re-pack in an isolated directory --------------
    repack_root = BUILD / "repack_check"
    if repack_root.exists():
        shutil.rmtree(repack_root)
    tgt = repack_root / "dist-probe-0529-s1-eye"
    tgt.mkdir(parents=True)
    r = subprocess.run([sys.executable, str(HERE / "pack_0512_npd_clean_rescue.py"),
                        "--out-dir", str(tgt)],
                       capture_output=True, text=True)
    ck("repack_rc", r.returncode == 0)
    ck("repack_byte_identical", (tgt / "Z_8_0529.bin").is_file() and
       (tgt / "Z_8_0529.bin").read_bytes() == raw)
    shutil.rmtree(repack_root, ignore_errors=True)

    failed = sorted(k for k, v in checks.items() if not v)
    status = "PASS" if not failed else "FAIL"
    report = {
        "schema": "z8-probe-0512-npd-clean-rescue-final-checks/v1",
        "status": status,
        "identity": IDENTITY,
        "package": {"bytes": len(raw), "sha256": pkg_sha,
                    "eg_name": EG_NAME, "public_display": PUBLIC},
        "probe": {"bytes": len(probe), "sha256": sha(probe),
                  "spare": lnk["probe"]["spare_bytes"],
                  "limit": 131_072, "hooks": HOOK_COUNT,
                  "npd_shadow_enabled": True,
                  "np2k_card_log_enabled": 0,
                  "stack_frames": asm.get("stack_frames", {})},
        "qemu_partC": details["qemu_partC"],
        "checks": checks,
        "passed": sum(1 for v in checks.values() if v),
        "total": len(checks),
        "failed": failed,
    }
    out = HERE / "stage_rel0512_npd_clean_rescue_final_checks.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"FINAL {status}: {report['passed']}/{report['total']} checks, "
          f"package={len(raw)} sha256={pkg_sha}")
    print(f"probe={len(probe)} B spare={lnk['probe']['spare_bytes']} B "
          f"hooks={HOOK_COUNT} npd_shadow=1 np2k_card_log=0")
    if failed:
        print("failed:", failed)
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
