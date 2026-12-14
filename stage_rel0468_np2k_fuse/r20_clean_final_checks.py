#!/usr/bin/env python3
"""04.54.01 Clean Isolated R20 release final independent checks.

Reads the packed image, linked probe, audits, host logs and QEMU Part B/C
reports and asserts every acceptance gate.  The deterministic re-pack is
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

DIST = ROOT / "dist-probe-0464-np2k"
PKG = DIST / "Z_8_0464.bin"
MANIFEST = DIST / "MANIFEST.json"
AUDIT = DIST / "packer_audit.json"
SUMS = DIST / "SHA256SUMS.txt"
NOTES = DIST / "RELEASE_NOTES.md"
BUILD = HERE.parent / "build_rel0464_np2k"

EG_LEN = 81_807_711
PACKAGE_BYTES = 99_051_117
EG_NAME = "eg2070_046400.bi"
IDENTITY = "04.64.00"
PROBE_BYTES = 130_936
PROBE_SHA = "7043d38a4484cd6fab856d9baa8960691a641da5cc9845624eb6fc0d44edaec8"
PROBE_INSNS = 15_037
PACKAGE_SHA = \
    "df51d5fdd7fc7d0258ec3116d2195f89e14f733619fefab58d938b4319232ab8"
RUNTIME_ID_OFF = 0x14EAA90
TRAILER_ID_OFF = EG_LEN - 11
PUB_VER_OFF = 0xEB29FC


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
    ck("package_sha256", sha(raw) == PACKAGE_SHA)
    ck("package_sums", sha(raw) in SUMS.read_text(encoding="utf-8"))
    ck("eg_bytes", len(eg) == EG_LEN)
    ck("eg_name", pkg.modules[2]["name"] == EG_NAME)
    ck("runtime_identity", eg[RUNTIME_ID_OFF:RUNTIME_ID_OFF + 8] ==
       IDENTITY.encode())
    ck("trailer_identity", eg[TRAILER_ID_OFF:TRAILER_ID_OFF + 8] ==
       IDENTITY.encode())
    ck("eg_crc16", binascii.crc_hqx(eg, 0) == 0)
    ck("public_display_4_61", eg[PUB_VER_OFF:PUB_VER_OFF + 12] ==
       public_words("04.64"))
    ck("public_word_eb2a04", u32(eg, 0xEB2A04) == 0x52800689)
    ck("manifest_identity", man.get("identity") == IDENTITY)
    ck("manifest_eg_name", man.get("eg_name") == EG_NAME)
    ck("manifest_output", "Z_8_0464.bin" in (man.get("outputs") or {}))
    ck("packer_audit_pass", aud.get("status") == "PASS")
    ck("notes_identity", IDENTITY in NOTES.read_text(encoding="utf-8"))
    ck("notes_public_4_61", "C 4.64" in NOTES.read_text(encoding="utf-8"))

    # ---- probe / cave / control --------------------------------------
    probe = (BUILD / "z8_probe_linked.bin").read_bytes()
    link = json.loads((BUILD / "z8_probe_link.json").read_text())
    asm = json.loads((BUILD / "stage_rel0464_np2k_asm_audit.json").read_text())
    lnk = json.loads((BUILD / "stage_rel0464_np2k_link_audit.json").read_text())
    ck("probe_bytes", len(probe) == PROBE_BYTES)
    ck("probe_sha256", sha(probe) == PROBE_SHA)
    ck("probe_le_131072", len(probe) <= 131_072)
    ck("probe_link_size", link["size"] == len(probe))
    ck("probe_link_sha", link["sha256"] == sha(probe))
    ck("probe_undef_empty", link["undef"] == [])
    ck("second_cave_zero", not any(
        eg[0x40BC0000 - 0x40160000:0x40BE0000 - 0x40160000]))
    ck("control_size_0x2000", (BUILD / "offsets.txt").read_text(
        encoding="utf-8").splitlines()[0] == "sizeof=8192")
    ck("no_writable_data_bss", not any(
        s["name"] in (".data", ".bss") and s["bytes"] for s in link["sections"]))
    ck("link_audit_pass", lnk.get("status") == "PASS")
    ck("probe_spare", lnk["probe"]["spare_bytes"] >= 128)
    ck("nine_hooks", lnk["checks"].get(
        "all_nine_trampolines") is True and
       lnk["checks"].get("nine_distinct_trampolines") is True)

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
    ck("asm_hook_rev_brake_structural", asm["checks"].get(
        "hook_rev_brake_structural") is True)
    ck("asm_neon_zero_fp", asm["checks"].get("neon_zero_fp") is True)
    ck("asm_neon_zero_dot", asm["checks"].get("neon_zero_sdot_udot") is True)
    ck("asm_neon_zero_mmio", asm["checks"].get("neon_zero_mmio") is True)
    ck("asm_no_hook_to_ai", asm.get("hook_reaches_z8ai") == [])

    # ---- host ASan/UBSan/LSan suites ---------------------------------
    def log(name: str) -> str:
        return (BUILD / name).read_text(errors="ignore")

    ck("host_core_1226", "checks=1268 failures=0 PASS" in log("host_test.log"))
    ck("host_core_real_l5_e2e",
       "R0464 REAL land5 E2E PASS actual z8ai_infer_guarded pts "
       "1536/1668/2613/1681" in log("host_test.log"))
    ck("host_af_1038", "checks=1038 failures=0 PASS" in log("af_test.log"))
    ck("host_p0_143", "checks=143 failures=0 PASS" in log("p0_test.log"))
    ck("host_r20_pass", "failures=0 PASS" in log("r20_test.log") and
       "R20 CPU1/CPU2 isolation PASS" in log("r20_test.log") and
       "R20 vis_any PASS" in log("r20_test.log") and
       "R20 Gear2 class cap PASS" in log("r20_test.log") and
       "R20 land5 handoff PASS" in log("r20_test.log") and
       "R20 highres PASS" in log("r20_test.log") and
       "Static AF-C servo PASS" in log("r20_test.log"))
    ck("host_reversal_brake_pass",
       "Reversal Brake PASS" in log("rev_test.log") and
       "failures=0 PASS" in log("rev_test.log"))
    ck("release_host_314", "checks=356 failures=0 PASS" in
       log("rel_host_test.log"))
    ck("release_host_real_l5_e2e",
       "R0464 REAL land5 E2E PASS" in log("rel_host_test.log"))
    ck("release_af_231", "checks=231 failures=0 PASS" in
       log("rel_af_test.log"))
    ck("np2k_parser_selftest",
       "parse_z8brnp2k selftest PASS" in log("np2k_selftest.log"))
    ck("np2k_host_parse_ok",
       "all pointer/CRC/range checks: OK" in log("np2k_parse.log"))
    ck("neon_host_crc", "0x084F2EA9" in log("neon_host_test.log") and
       "failures=0 PASS" in log("neon_host_test.log"))
    ck("neon_a64_crc", "0x084F2EA9" in log("neon_a64_test.log") and
       "failures=0 PASS" in log("neon_a64_test.log"))
    for name in ("host_test.log", "af_test.log", "p0_test.log",
                 "r20_test.log", "rev_test.log", "rel_host_test.log",
                 "rel_af_test.log"):
        ck(f"sanitizer_clean_{name}", "AddressSanitizer" not in log(name)
           and "runtime error:" not in log(name)
           and "LeakSanitizer" not in log(name))
    iso = json.loads((BUILD / "r20_static_isolation.json").read_text())
    ck("static_isolation", iso.get("status") == "PASS" and
       not any(iso.get("forbidden_in_function", {}).values()))

    # ---- QEMU Part B EL1 ---------------------------------------------
    pb = json.loads((HERE / "r20_clean_partB_el1.json").read_text())
    pbc = pb.get("checks", {})
    ck("partB_pass", pb.get("status") == "PASS" and
       pb.get("passed") == pb.get("total") and pb.get("failed") == [])
    ck("partB_null_guard", pbc.get("p0_null_page_fault") is True and
       pbc.get("p0_null_page_table_unmapped") is True)
    ck("partB_no_exception", pbc.get("no_el1_exception") is True)
    ck("partB_far_0x90", int(pb.get("exception_trap", {}).get(
        "far_el1", "0"), 16) == 0x90)
    ck("partB_all_hooks", all(pbc.get(k) is True for k in (
        "servo_hold_tag", "servo_pass_tag", "servo_native_damped_tag",
        "servo_ftz_damped_tag", "servo_uninit_magic_stock_fallback",
        "servo_null_pred_passthrough", "servo_null_mount_native_default",
        "hook6_w8_1b28", "hook5_w8_zero",
        "r19_hook7_vote_site", "r19_hook7_vote_calls",
        "r19_hook7_regs_preserved", "r19_hook8_coast_site",
        "r19_hook8_regs_preserved", "rev_brake_tail_clamp",
        "rev_brake_first_move_1x", "rev_brake_bif_passthrough",
        "rev_brake_first_reversal_50pct", "rev_brake_op3_to_op4",
        "rev_brake_second_reversal_375pct", "rev_brake_ftz_op3_to_op2",
        "rev_brake_hook4_mutex", "rev_brake_magic_failsafe")))
    ck("partB_r20_features", all(pbc.get(k) is True for k in (
        "r20_map_preview", "r20_geom_1to1_96x64", "r20_gate_strict",
        "r20_vis_any_people", "r20_gear2_class_cap",
        "r20_land5_closer_eye", "r20_land5_p4_writeback",
        "r20_highres_track", "r20_highres_prev_synth",
        "r20_highres_step_ran")))
    ck("partB_r462_real_land5_e2e", all(pbc.get(k) is True for k in (
        "r462_real_l5_inference_pts",
        "r462_real_l5_eye_center_not_topleft",
        "r462_real_l5_vis_pass_bark_reject",
        "r462_real_l5_synth_publish",
        "r462_real_l5_synth_apply",
        "r462_real_l5_vis_trace_grads")))
    ck("partB_r460_l5_scale_25pct_clamp",
       pbc.get("r460_l5_scale_exact") is True and
       pbc.get("r460_native_p4_yield_no_write") is True)
    ck("partB_neon", pbc.get("r19_neon_bit_exact") is True and
       pbc.get("r19_neon_crc") is True and
       pbc.get("r19_neon_speedup") is True)
    ck("partB_np2k_probe", all(pbc.get(k) is True for k in (
        "r464_np2k_build", "r464_np2k_timing", "r464_np2k_reject",
        "r464_np2k_write", "r464_np2k_guard")))
    ck("partB_zero_card", pbc.get("rel_zero_card_create") is True and
       pbc.get("rel_zero_card_write") is True and
       pbc.get("rel_zero_card_close") is True and
       pbc.get("rel_zero_card_remove") is True and
       pbc.get("rel_card_write_api_noop") is True)

    # ---- QEMU Part C full RTOS ---------------------------------------
    pc = json.loads((HERE / "r20_clean_partC_card.json").read_text())
    pcc = pc.get("checks", {})
    ck("partC_pass", pc.get("status") == "PASS" and
       pc.get("passed") == pc.get("total") and pc.get("failed") == [])
    ck("partC_fsck", pcc.get("fsck_exit_0") is True)
    ck("partC_zero_z8br_files", pcc.get("zero_z8br_card_files") is True)
    ck("partC_zero_z8br_bytes", pcc.get("zero_z8br_card_bytes") is True)
    ck("partC_p0_warm_false", pcc.get("p0_warm_false_zero") is True)
    ck("partC_p0_dup_spawn", pcc.get("p0_dup_spawn_zero") is True)
    ck("partC_l2_buf_null", pcc.get("p0_l2_buf_ptr_zero") is True)
    ck("partC_b2_file_null", pcc.get("p0_b2_file_ptr_zero") is True)
    ck("partC_slim_tid", pcc.get("slim_task_live") is True)
    ck("partC_veto_tid", pcc.get("veto_task_live") is True)
    ck("partC_zero_exceptions", pcc.get("zero_exceptions") is True)
    ck("partC_nine_hooks", pcc.get("nine_hooks_exact") is True)
    ck("partC_rev_brake_bl", pcc.get("rev_brake_site_bl") is True)
    ck("partC_np2k_probe", all(pcc.get(k) for k in (
        "np2k_probe_file_ok", "np2k_probe_single",
        "np2k_probe_live_flags", "np2k_probe_ani_192",
        "np2k_probe_stream_384x256")))

    # ---- independent verify ------------------------------------------
    ver = json.loads((HERE / "stage_rel0464_np2k_verify.json").read_text())
    ck("verify_pass", ver.get("status") == "PASS" and
       ver.get("failed") == [])

    # ---- deterministic re-pack in an isolated directory --------------
    repack_root = BUILD / "repack_check"
    if repack_root.exists():
        shutil.rmtree(repack_root)
    tgt = repack_root / "dist-probe-0464-np2k"
    tgt.mkdir(parents=True)
    r = subprocess.run([sys.executable, str(HERE / "pack_r20_clean.py"),
                        "--out-dir", str(tgt)],
                       capture_output=True, text=True)
    ck("repack_rc", r.returncode == 0)
    ck("repack_byte_identical", (tgt / "Z_8_0464.bin").is_file() and
       (tgt / "Z_8_0464.bin").read_bytes() == raw)
    shutil.rmtree(repack_root, ignore_errors=True)

    failed = sorted(k for k, v in checks.items() if not v)
    status = "PASS" if not failed else "FAIL"
    report = {
        "schema": "z8-probe-0464-np2k-final-checks/v1",
        "status": status,
        "identity": IDENTITY,
        "package": {"bytes": len(raw), "sha256": sha(raw),
                    "eg_name": EG_NAME, "public_display": "04.64"},
        "probe": {"bytes": len(probe), "sha256": sha(probe),
                  "spare": lnk["probe"]["spare_bytes"],
                  "limit": 131_072},
        "checks": checks,
        "passed": sum(1 for v in checks.values() if v),
        "total": len(checks),
        "failed": failed,
    }
    out = HERE / "stage_rel0464_np2k_final_checks.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"FINAL {status}: {report['passed']}/{report['total']} checks, "
          f"package={len(raw)} sha256={sha(raw)}")
    if failed:
        print("failed:", failed)
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())




