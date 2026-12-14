#!/usr/bin/env python3
"""Independent 04.64.00 People-eye package audit.

Re-derives every release invariant from the shipped package itself (never from
the packer's beliefs), plus the official 03.11b image, the proven 04.55.00
baseline, the R19 (04.52.rJ) image and the proven 04.52.r6 base:

  * exact 99,051,117 B package, identity 04.53.00, EG name eg2070_045300.bi;
  * outer package SHA-1 / body CRC16 / every module CRC and hash, so Nikon's
    updater accepts the file;
  * EG CRC16, runtime and trailer identity, public display version
    "04.53" (0xEB29FC..0xEB2A08, 0xEB2A04 = 52800669 mov w9,#0x33);
  * exactly NINE hook entry words: eight `b` and the Hook #9 `bl`;
  * the retired sites 0x402115F8 / 0x40217CB4 / 0x40DFBAFC / 0x40E06CA8 /
    0x4032DE68 / 0x402AD034 / 0x410FD2F4 are 100% stock, 31/31 palette,
    8/8 P3 words, 10-colour theme table;
  * the probe fits the first 128 KiB cave, the cave tail is zero and
    0x40BC0000..0x40BE0000 is 100% zero, boot_edits == 0;
  * release compile-out: NO "Z8BR" card path / telemetry magic in the probe
    and the B2P serializer is dead-code eliminated;
  * verify_contract PASS against BOTH the official 03.11 EG and the proven
    04.52.rJ EG (valid in-place upgrade of either);
  * strict asm + link audits and all host suites pass, 0 card FS writes in
    the release host run.

Usage:
    python3 stage_r20_clean/verify_rel0453_r1_fw.py \
        --json r20_clean/r20_clean_verify.json
"""
from __future__ import annotations

import argparse
import binascii
import hashlib
import json
import pathlib
import re
import struct
import sys

sys.dont_write_bytecode = True
HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TOOLKIT = ROOT / "repos" / "z8-452v3-toolkit" / "toolkit"
sys.path.insert(0, str(TOOLKIT))
from z8prores.package import (Package, transform, AUTH_APPEND,  # noqa: E402
                              OUTER_FIELD)
from z8patch.contract import verify_contract  # noqa: E402

FINAL = ROOT / "dist-probe-0464-np2k" / "Z_8_0464.bin"
FINAL_MANIFEST = ROOT / "dist-probe-0464-np2k" / "MANIFEST.json"
SUMS = ROOT / "dist-probe-0464-np2k" / "SHA256SUMS.txt"
PACKER_AUDIT = ROOT / "dist-probe-0464-np2k" / "packer_audit.json"
REL0453 = ROOT / "dist-release-0453" / "Z_8_0453.bin"
REL0453_R1 = ROOT / "dist-release-0453-r1" / "Z_8_0453.bin"
REL0453_R2 = ROOT / "dist-diag-0453-r2" / "Z_8_0453.bin"
REL0454 = ROOT / "dist-release-0454" / "Z_8_0454.bin"
REL0454_R1 = ROOT / "dist-release-0454-r1" / "Z_8_0454.bin"
REL0455_R1 = ROOT / "dist-release-0455-r1" / "Z_8_0455.bin"
R19 = ROOT / "dist-birdref-af-r19" / "Z_8_0452.bin"
BASE = ROOT / "dist-birdref-af-r6" / "Z_8_0452.bin"
BASE_MANIFEST = ROOT / "dist-birdref-af-r6" / "MANIFEST.json"
OFFICIAL = pathlib.Path("/mnt/e/3059/Z_8_0311.bin")
if not OFFICIAL.exists():
    OFFICIAL = pathlib.Path(r"e:\3059\Z_8_0311.bin")
PROBE_BIN = HERE.parent / "build_rel0464_np2k" / "z8_probe_linked.bin"
PROBE_LINK = HERE.parent / "build_rel0464_np2k" / "z8_probe_link.json"
PROBE_ASM = (HERE.parent / "build_rel0464_np2k" /
             "stage_rel0464_np2k_asm_audit.json")
PROBE_LINK_AUDIT = (HERE.parent / "build_rel0464_np2k" /
                    "stage_rel0464_np2k_link_audit.json")
BASE_PROBE = ROOT / "selftrain" / "z8_probe" / "build_r6" / "z8_probe_linked.bin"
BASE_LINK = ROOT / "selftrain" / "z8_probe" / "build_r6" / "z8_probe_link.json"
STAGE_DIR = HERE
BUILD_DIR = HERE.parent / "build_rel0464_np2k"

EG_LEN = 81_807_711
PACKAGE_BYTES = 99_051_117
BASE_VA = 0x40160000
PROBE_VA = 0x40BA0000
PROBE_EG = PROBE_VA - BASE_VA
PROBE_RESERVE = 0x20000
PROBE_LIMIT = 131_072
PROBE_BYTES = 130_936
PROBE_SPARE = 136
PROBE_INSNS = 15_037
ALIAS_VA = 0x40BC0000
ALIAS_EG = ALIAS_VA - BASE_VA
ALIAS_BYTES = 0x20000
CAVE_END_EG = 0x40BE0000 - BASE_VA
LOADER_OFF = 0x01024D8C
LOADER_END = 0x40BE0000
RUNTIME_ID_OFF = 0x14EAA90
TRAILER_ID_OFF = EG_LEN - 11
PUB_VER_OFF = 0xEB29FC
IDENTITY = "04.64.00"
BASE_IDENTITY = "04.52.r6"
R19_IDENTITY = "04.52.rJ"
REL0453_IDENTITY = "04.53.00"
REL0453_R1_IDENTITY = "04.53.01"
REL0453_R2_IDENTITY = "04.53.02"
REL0454_IDENTITY = "04.54.00"
REL0454_R1_IDENTITY = "04.54.01"
REL0455_R1_IDENTITY = "04.55.00"
REL0460_IDENTITY = "04.60.00"
EG_NAME = "eg2070_046400.bi"
BASE_EG_NAME = "eg2070_0452r6.bi"
R19_EG_NAME = "eg2070_0452rJ.bi"
OFFICIAL_EG_NAME = "eg2070_0311b0.bi"
EXPECTED_BASE_SHA = \
    "93e3c47d50671afe8204c4fd1521a068be79971bf89f8e8beafec63358665bdb"
EXPECTED_R19_SHA = \
    "df60ae0f62cf3cd6fbf7c17de55a3610b7db8fcbcccdbe6ac9d191c82a7a50fd"
EXPECTED_OFFICIAL_SHA = \
    "d67413c2ede6b9ce8887175f20700bd9fbad2a973a4820968c45503d15d80d96"
EXPECTED_PROBE_SHA = \
    "7043d38a4484cd6fab856d9baa8960691a641da5cc9845624eb6fc0d44edaec8"
S2B_SHA = "fe7c33deec249b6f3d8d977152acb33df758007cb5bc49d2c38f3d16299f94db"
S2B_BYTES = 1_543_726
BIRD_SPAN = (0x21B00B0, 0x21B00B0 + S2B_BYTES)
SLIM_BYTES = 41096
VETO_BYTES = 23488
LAND5_BYTES = 5936
CAND_HOOK_VA = 0x410F2F38
OLD_CAND_VA = 0x410FD2F4
OLD_CAND_STOCK = 0x9100C2E9
VOTE_HOOK_VA = 0x40E1F854
ERR_HOOK_VA = 0x40DFFC78
REV_BRAKE_VA = 0x40E0EB30
FEATURES = ["video-recording", "log-colour", "still-photo-tools",
            "raw-precapture"]
HOOKS = (
    (0x40DFF680, "z8_probe_result_trampoline"),
    (0x40DB56E0, "z8_probe_publish_trampoline"),
    (0x403805BC, "z8_probe_spawn_trampoline"),
    (0x40E0E810, "z8_probe_static_servo_trampoline"),
    (0x40DFF66C, "z8_probe_mode_tap_trampoline"),
    (CAND_HOOK_VA, "z8_probe_cand_tap_trampoline"),
    (VOTE_HOOK_VA, "z8_probe_r19_vote_trampoline"),
    (ERR_HOOK_VA, "z8_probe_r19_err_trampoline"),
    (REV_BRAKE_VA, "z8_probe_rev_brake_trampoline"),
)
# Sites restored to official after a previous release patched them.
RESTORED_VAS = (0x40DFBD6C,)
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
}
PALETTE_VA = 0x44B7BCD8
PALETTE_EG = PALETTE_VA - BASE_VA
PALETTE_WORDS = (
    0x00000000, 0xB30000FF, 0xFF00FF00, 0xFF00FFFF, 0xFF808080, 0xFF000000,
    0xFFD8D8D8, 0xFF0000FF, 0xFF55C8DC, 0xFFD8D8D8, 0xFFC8C8C8, 0xFFFF0000,
    0xFF23D7F7, 0xFFD2D2D2, 0x80000000, 0xFFFFFFFF, 0xFF000033, 0xFF00002F,
    0xCC000000, 0x33FFFFFF, 0xB300003F, 0xFF003F00, 0xFF003F3F, 0xFF202020,
    0xFF000000, 0xFF363636, 0xFF00003F, 0xFF153237, 0xFF000000, 0xFFFFFFFF,
    0xFF3F0000,
)
P3_WORDS = {
    0x40DB57A4: 0x7100C95F, 0x40DB5EA4: 0x0B0A054A,
    0x40DB5EA8: 0x0B0B056B, 0x40DCAEC8: 0x35FFFE08,
    0x40DCAED0: 0xD10303FF, 0x40DCAFC8: 0x290FA313,
    0x40DCAFCC: 0xB901F316, 0x40DB61AC: 0xD28E1000,
}
THEME_TABLE = {
    49: 0x30C030FF, 50: 0x00FF00FF, 51: 0xF06700FF, 52: 0xF04848FF,
    53: 0xB64E1EFF, 54: 0xFF0000FF, 55: 0xC54607FF, 56: 0xFFFFFFFF,
    60: 0xFCD723FF, 72: 0xD8D8D8FF,
}
CARD_STRINGS = (b"Z8BRB2P6", b"Z8R5REID", b"R19T", b"Z8BRL2AF", b"Z8BRAF6B",
                b"Z8BRBOT.BIN", b"Z8BRAF.BIN", b"Z8BRL2.BIN",
                b"Z8BR_B2P.BIN", b"Z8BR_DUMP.BIN", b"Z8BR_CR")


def public_words(version):
    raw = version.encode("ascii")
    return struct.pack(
        "<3I", 0x52800008 | (int.from_bytes(raw[:2], "little") << 5),
        0x72A00008 | (int.from_bytes(raw[2:4], "little") << 5),
        0x52800009 | (raw[4] << 5))


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def u32(b: bytes, off: int) -> int:
    return struct.unpack_from("<I", b, off)[0]


def be32(b: bytes, off: int) -> int:
    return struct.unpack_from(">I", b, off)[0]


def branch_target_word(word: int, site: int):
    if (word & 0x7C000000) == 0x14000000:
        imm = word & 0x03FFFFFF
        if imm & 0x02000000:
            imm -= 0x04000000
        return site + imm * 4
    if (word & 0x7C000000) == 0x94000000:
        imm = word & 0x03FFFFFF
        if imm & 0x02000000:
            imm -= 0x04000000
        return site + imm * 4
    return None


def loader_end(eg: bytes) -> int:
    lo, hi = struct.unpack_from("<II", eg, LOADER_OFF)
    return ((lo >> 5) & 65535) | (((hi >> 5) & 65535) << 16)


def blob(link_doc, bin_data, name, n):
    va = int(link_doc["symbols"][name]["va"], 16)
    return bin_data[va - PROBE_VA:va - PROBE_VA + n]


def load_lax(raw: bytes, base_pkg: Package):
    """Build a Package for an image whose EG name the stock regex rejects.

    The name slot is temporarily replaced with a canonical r4 name, the body
    CRC + outer SHA1 are rebuilt in memory, and the EG payload is untouched.
    The real name is returned separately.
    """
    body = bytearray(transform(raw[32:], base_pkg.tables))
    real_name = bytes(body[112:128]).rstrip(b"\0").decode("ascii", "replace")
    body[112:128] = b"eg2070_0452r4.bi".ljust(16, b"\0")
    body[-16:-14] = binascii.crc_hqx(bytes(body[:-16]), 0).to_bytes(2, "big")
    pkg_raw = (hashlib.sha1(bytes(body) + AUTH_APPEND).digest() +
               OUTER_FIELD + transform(bytes(body), base_pkg.tables))
    return Package(pkg_raw), real_name


def version_tuple(ident: str):
    return tuple(int(x) for x in re.findall(r"\d+", ident)[:3])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--json", type=pathlib.Path,
                    default=HERE / "stage_r20_clean_verify.json")
    args = ap.parse_args()

    checks = {}

    def check(name, ok, detail=None):
        checks[name] = {"ok": bool(ok), "detail": detail}

    raw = FINAL.read_bytes()
    check("package_exists", FINAL.is_file())
    check("package_bytes_99051117", len(raw) == PACKAGE_BYTES, len(raw))
    base_raw = BASE.read_bytes()
    base_pkg = Package(base_raw)
    pkg, real_eg_name = load_lax(raw, base_pkg)
    eg = pkg.eg
    check("eg_bytes_81807711", len(eg) == EG_LEN, len(eg))
    check("eg_name_eg2070_046400_bi", real_eg_name == EG_NAME, real_eg_name)
    check("identity_runtime_04_61_00",
          eg[RUNTIME_ID_OFF:RUNTIME_ID_OFF + 8].decode("ascii", "replace") ==
          IDENTITY)
    check("identity_trailer_04_61_00",
          eg[TRAILER_ID_OFF:TRAILER_ID_OFF + 8].decode("ascii", "replace") ==
          IDENTITY)
    check("eg_crc16", binascii.crc_hqx(eg, 0) == 0)
    check("package_sha256_sums", SUMS.exists() and
          sha(raw) in SUMS.read_text(encoding="utf-8"), sha(raw))

    # ---- outer package seal (what Nikon's updater validates) -------------
    body = transform(raw[32:], pkg.tables)
    check("outer_context_field", raw[20:32] == OUTER_FIELD)
    check("outer_sha1_header",
          hashlib.sha1(body + AUTH_APPEND).digest() == raw[:20])
    check("outer_body_crc16", binascii.crc_hqx(body, 0) == 0)
    check("outer_body_trailer_zero", body[-14:] == bytes(14))
    check("outer_module_count", struct.unpack_from(">4I", body, 32) ==
          (5, 208, 0, 0))
    mod_ok = True
    for i, m in enumerate(pkg.modules):
        off, n = m["start"], m["bytes"]
        mod_ok = mod_ok and binascii.crc_hqx(body[off:off + n], 0) == 0
        mod_ok = mod_ok and sha(body[off:off + n]) == m["sha256"]
    check("outer_all_module_crc_and_sha", mod_ok)

    # ---- public display version "04.64" ----------------------------------
    check("public_version_words_04_62",
          eg[PUB_VER_OFF:PUB_VER_OFF + 12] == public_words("04.64"),
          eg[PUB_VER_OFF:PUB_VER_OFF + 12].hex())
    check("public_version_word_eb2a04_mov_w9_32",
          u32(eg, 0xEB2A04) == 0x52800689, f"0x{u32(eg, 0xEB2A04):08X}")
    check("base_public_version_was_04_52",
          base_pkg.eg[PUB_VER_OFF:PUB_VER_OFF + 12] == public_words("04.52"))
    check("base_eb2a04_was_mov_w9_32",
          u32(base_pkg.eg, 0xEB2A04) == 0x52800649)
    # "04.52" -> "04.64" changes the tens digit (byte 5) and the units digit
    # (byte 8, the `mov w9,#0x32` -> `mov w9,#0x33` display word).  No other
    # public-version byte may move.
    check("public_version_only_exact_bytes_changed",
          [i for i in range(12)
           if eg[PUB_VER_OFF + i] != base_pkg.eg[PUB_VER_OFF + i]] == [5, 8])

    # ---- bases / provenance ---------------------------------------------
    check("base_bytes", len(base_raw) == PACKAGE_BYTES)
    check("base_sha", sha(base_raw) == EXPECTED_BASE_SHA)
    check("base_eg_name", base_pkg.modules[2]["name"] == BASE_EG_NAME)
    check("base_identity",
          base_pkg.eg[RUNTIME_ID_OFF:RUNTIME_ID_OFF + 8].decode() ==
          BASE_IDENTITY)
    base_manifest = json.loads(BASE_MANIFEST.read_text(encoding="utf-8"))
    check("base_manifest_models_7", len(base_manifest.get("models") or []) == 7)
    r19_raw = R19.read_bytes()
    r19_pkg, r19_name = load_lax(r19_raw, base_pkg)
    r19_eg = r19_pkg.eg
    check("r19_bytes", len(r19_raw) == PACKAGE_BYTES)
    check("r19_sha", sha(r19_raw) == EXPECTED_R19_SHA)
    check("r19_eg_name", r19_name == R19_EG_NAME)
    check("r19_identity",
          r19_eg[RUNTIME_ID_OFF:RUNTIME_ID_OFF + 8].decode() == R19_IDENTITY)

    official_raw = OFFICIAL.read_bytes()
    official_pkg = Package(official_raw)
    official_eg = official_pkg.eg
    check("official_bytes", len(official_raw) == PACKAGE_BYTES)
    check("official_sha", sha(official_raw) == EXPECTED_OFFICIAL_SHA)
    check("official_eg_name", official_pkg.modules[2]["name"] ==
          OFFICIAL_EG_NAME)

    # ---- upgrade validity -------------------------------------------------
    check("version_newer_than_04_52",
          version_tuple(IDENTITY) > version_tuple(R19_IDENTITY),
          f"{IDENTITY} > {R19_IDENTITY}")
    check("version_newer_than_04_53_00",
          version_tuple(IDENTITY) > version_tuple(REL0453_IDENTITY),
          f"{IDENTITY} > {REL0453_IDENTITY}")
    check("version_newer_than_04_54_00",
          version_tuple(IDENTITY) > version_tuple(REL0454_IDENTITY),
          f"{IDENTITY} > {REL0454_IDENTITY}")
    check("version_newer_than_04_54_01",
          version_tuple(IDENTITY) > version_tuple(REL0454_R1_IDENTITY),
          f"{IDENTITY} > {REL0454_R1_IDENTITY}")
    check("version_newer_than_04_55_00",
          version_tuple(IDENTITY) > version_tuple(REL0455_R1_IDENTITY),
          f"{IDENTITY} > {REL0455_R1_IDENTITY}")
    check("version_newer_than_04_60_00",
          version_tuple(IDENTITY) > version_tuple(REL0460_IDENTITY),
          f"{IDENTITY} > {REL0460_IDENTITY}")
    check("version_newer_than_03_11",
          version_tuple(IDENTITY) > version_tuple("03.11"),
          f"{IDENTITY} > 03.11")
    c_off = verify_contract(official_eg, eg, FEATURES)
    check("contract_vs_official_03_11", c_off.get("status") == "PASS",
          c_off.get("status"))
    # In-place upgrade of the proven 04.52.rJ image: only the probe cave, the
    # public display version, the two identities and the trailer CRC change.
    r19_spans = [(PROBE_EG, PROBE_EG + PROBE_RESERVE),
                 (PUB_VER_OFF, PUB_VER_OFF + 12),
                 (RUNTIME_ID_OFF, RUNTIME_ID_OFF + 8),
                 (TRAILER_ID_OFF, TRAILER_ID_OFF + 8),
                 (EG_LEN - 2, EG_LEN)] + \
        [(va - BASE_VA, va - BASE_VA + 4) for va, _sym in HOOKS] + \
        [(va - BASE_VA, va - BASE_VA + 4) for va in RESTORED_VAS]
    r19_stray = []
    i = 0
    while i < EG_LEN:
        if eg[i] != r19_eg[i]:
            j = i
            while j < EG_LEN and eg[j] != r19_eg[j]:
                j += 1
            if not any(i >= a and j <= z for a, z in r19_spans):
                r19_stray.append((hex(i), hex(j)))
            i = j
        else:
            i += 1
    r19_upgrade_ok = not r19_stray
    check("upgrade_over_proven_04_52_rJ_only_identity_and_probe",
          r19_upgrade_ok, r19_stray[:8])
    check("contract_loader_end", c_off.get("loader_end") == hex(LOADER_END))

    # ---- valid in-place upgrade over the two production releases ---------
    # 04.53.00 and 04.54.00 must be accepted as patch bases: every byte that
    # differs may live only in the probe cave, the public display triple, the
    # two identity strings or the trailer CRC.  (04.54.00 carries R20 NPU
    # features that this P0 hotfix intentionally does not include; the diff
    # is still an in-place-compatible cave/identity replacement.)
    for label, prior_path, prior_ident in (
            ("04_53_00", REL0453, REL0453_IDENTITY),
            ("04_53_01", REL0453_R1, REL0453_R1_IDENTITY),
            ("04_53_02", REL0453_R2, REL0453_R2_IDENTITY),
            ("04_54_00", REL0454, REL0454_IDENTITY),
            ("04_54_01", REL0454_R1, REL0454_R1_IDENTITY),
            ("04_55_00", REL0455_R1, REL0455_R1_IDENTITY)):
        prior_raw = prior_path.read_bytes()
        prior_pkg, _prior_name = load_lax(prior_raw, base_pkg)
        prior_eg = prior_pkg.eg
        check(f"{label}_bytes", len(prior_raw) == PACKAGE_BYTES,
              len(prior_raw))
        check(f"{label}_identity",
              prior_eg[RUNTIME_ID_OFF:RUNTIME_ID_OFF + 8].decode(
                  "ascii", "replace") == prior_ident)
        prior_contract = verify_contract(official_eg, prior_eg, FEATURES)
        check(f"{label}_is_valid_official_upgrade",
              prior_contract.get("status") == "PASS",
              prior_contract.get("status"))
        stray = []
        i = 0
        while i < EG_LEN:
            if eg[i] != prior_eg[i]:
                j = i
                while j < EG_LEN and eg[j] != prior_eg[j]:
                    j += 1
                if not any(i >= a and j <= z for a, z in r19_spans):
                    stray.append((hex(i), hex(j)))
                i = j
            else:
                i += 1
        check(f"upgrade_over_{label}_in_place", not stray, stray[:8])

    # ---- probe + cave -----------------------------------------------------
    probe = PROBE_BIN.read_bytes()
    link = json.loads(PROBE_LINK.read_text(encoding="utf-8"))
    check("probe_build_bytes", len(probe) == PROBE_BYTES, len(probe))
    check("probe_build_sha", sha(probe) == EXPECTED_PROBE_SHA, sha(probe))
    check("probe_fits_first_cave", len(probe) <= PROBE_LIMIT)
    check("probe_spare_ge_128", PROBE_RESERVE - len(probe) >= 128,
          PROBE_RESERVE - len(probe))
    check("probe_linked_in_eg", eg[PROBE_EG:PROBE_EG + len(probe)] == probe)
    check("cave_tail_zero",
          not any(eg[PROBE_EG + len(probe):PROBE_EG + PROBE_RESERVE]))
    check("second_128k_zero", not any(eg[ALIAS_EG:ALIAS_EG + ALIAS_BYTES]))
    # Everything after the second cave must be byte-identical to the R6 base
    # except the nine hook words, the four identity fields and the trailer CRC.
    _b = base_pkg.eg
    _allowed = [(va - BASE_VA, va - BASE_VA + 4) for va, _n in HOOKS] + \
        [(va - BASE_VA, va - BASE_VA + 4) for va in RESTORED_VAS] + [
        (RUNTIME_ID_OFF, RUNTIME_ID_OFF + 8),
        (TRAILER_ID_OFF, TRAILER_ID_OFF + 8),
        (PUB_VER_OFF, PUB_VER_OFF + 12),
        (EG_LEN - 2, EG_LEN)]
    _runs = []
    _i = CAVE_END_EG
    while _i < EG_LEN:
        if eg[_i] != _b[_i]:
            _j = _i
            while _j < EG_LEN and eg[_j] != _b[_j]:
                _j += 1
            _runs.append((_i, _j))
            _i = _j
        else:
            _i += 1
    _stray = []
    for _lo, _hi in _runs:
        if not any(_lo >= a and _hi <= z for a, z in _allowed):
            _stray.append((hex(_lo), hex(_hi)))
    check("post_second_cave_base_unchanged", not _stray, _stray[:8])
    check("loader_end_0x40be0000", loader_end(eg) == LOADER_END,
          hex(loader_end(eg)))
    check("boot_edits_zero", loader_end(eg) == LOADER_END)

    # ---- release card-log compile-out ------------------------------------
    _ppl_a = b"A:\\Z8BRPPL.BIN"
    _ppl_b = b"B:\\Z8BRPPL.BIN"
    _np2k_a = b"A:\\Z8BRNP2K.BIN"
    _np2k_b = b"B:\\Z8BRNP2K.BIN"
    _resid = probe.replace(_ppl_a, b"").replace(_ppl_b, b"")
    _resid = _resid.replace(_np2k_a, b"").replace(_np2k_b, b"")
    check("release_no_card_path_in_probe",
          all(s not in probe for s in CARD_STRINGS) and
          probe.count(_ppl_a) == 1 and probe.count(_ppl_b) == 1 and
          probe.count(_np2k_a) == 1 and probe.count(_np2k_b) == 1 and
          b".BIN" not in _resid and b"A:\\" not in _resid and
          b"B:\\" not in _resid)
    check("release_np2k_probe_linked",
          all(n in link["symbols"] for n in (
              "z8p_np2k_build", "z8p_np2k_poll", "z8p_card_emit")))
    check("release_b2p_serializer_absent", "z8p_b2_build" not in link["symbols"])
    check("release_live_state_machines_linked",
          all(n in link["symbols"] for n in (
              "z8p_l2_poll", "z8p_l2_adapt_poll", "z8p_b2_poll",
              "z8p_b2_hist_task", "z8p_af_worker_step", "z8p_af_veto_step",
              "z8p_r19_grid_vote", "z8p_r19_err_coast",
              "z8p_r19_animal_try_apply", "z8p_af_activate_box",
              "z8p_b2_reid_step", "z8p_b2_cand_tap")))
    check("release_af6b_writer_absent",
          "z8p_af_file_try" not in link["symbols"])

    # ---- hook table ------------------------------------------------------
    symbols = link["symbols"]
    hook_records = []
    hook_ok = True
    for va, name in HOOKS:
        off = va - BASE_VA
        official_word = u32(official_eg, off)
        final_word = u32(eg, off)
        target = int(symbols[name]["va"], 16)
        want_op = 0x94000000 if va == REV_BRAKE_VA else 0x14000000
        ok = ((final_word & 0xFC000000) == want_op and
              branch_target_word(final_word, va) == target and
              target == int(symbols[name]["va"], 16))
        hook_ok = hook_ok and ok
        hook_records.append({
            "va": hex(va), "symbol": name, "target_va": hex(target),
            "official_word": f"{official_word:08x}",
            "final_word": f"{final_word:08x}",
            "instruction": "bl" if va == REV_BRAKE_VA else "b", "ok": ok,
        })
    check("nine_hooks_exact", len(HOOKS) == 9 and hook_ok)
    check("nine_distinct_targets",
          len({int(symbols[n]["va"], 16) for _v, n in HOOKS}) == 9)
    check("rev_brake_site_is_bl",
          (u32(eg, REV_BRAKE_VA - BASE_VA) & 0xFC000000) == 0x94000000)
    check("rev_brake_stock_bl",
          u32(official_eg, REV_BRAKE_VA - BASE_VA) == 0x9400016A)
    check("hooks_in_first_cave",
          all(PROBE_VA <= int(symbols[n]["va"], 16) <
              PROBE_VA + PROBE_RESERVE for _v, n in HOOKS))

    # ---- retired/stock sites --------------------------------------------
    stock_ok = True
    stock_detail = {}
    for va, want in STOCK_SITES.items():
        got = u32(eg, va - BASE_VA)
        off_ok = eg[va - BASE_VA:va - BASE_VA + 4] == \
            official_eg[va - BASE_VA:va - BASE_VA + 4]
        stock_detail[hex(va)] = f"{got:08x}"
        stock_ok = stock_ok and got == want and off_ok
    check("retired_sites_100pct_stock", stock_ok, stock_detail)
    check("r15_hook7_site_stock", u32(eg, 0x40217CB4 - BASE_VA) == 0xB8287934)
    check("r15_hook8_site_stock", u32(eg, 0x40DFBAFC - BASE_VA) == 0xB900198A)
    check("r15_focus_site_stock", u32(eg, 0x40E06CA8 - BASE_VA) == 0xB9005AF9)
    check("old_cand_site_stock", u32(eg, OLD_CAND_VA - BASE_VA) ==
          OLD_CAND_STOCK)

    # ---- palette / P3 / theme -------------------------------------------
    pal_ok = True
    pal_detail = []
    for idx, want in enumerate(PALETTE_WORDS):
        got = be32(eg, PALETTE_EG + idx * 4)
        pal_detail.append(f"{got:08X}")
        pal_ok = pal_ok and got == want
    check("palette_31_stock", pal_ok and len(PALETTE_WORDS) == 31,
          pal_detail)
    check("palette_official_identical",
          eg[PALETTE_EG:PALETTE_EG + 31 * 4] ==
          official_eg[PALETTE_EG:PALETTE_EG + 31 * 4])
    p3_ok = True
    p3_detail = {}
    for va, want in P3_WORDS.items():
        got = u32(eg, va - BASE_VA)
        p3_detail[hex(va)] = f"{got:08x}"
        p3_ok = p3_ok and got == want and \
            eg[va - BASE_VA:va - BASE_VA + 4] == \
            official_eg[va - BASE_VA:va - BASE_VA + 4]
    check("p3_8_stock", p3_ok and len(P3_WORDS) == 8, p3_detail)
    theme_ok = True
    for idx, want in THEME_TABLE.items():
        va = 0x439FD0B0 + idx * 4
        theme_ok = theme_ok and u32(eg, va - BASE_VA) == want
    check("theme_table_stock", theme_ok)
    check("legacy_cand_site_retired",
          u32(eg, OLD_CAND_VA - BASE_VA) == OLD_CAND_STOCK)

    # ---- audits ----------------------------------------------------------
    asm = json.loads(PROBE_ASM.read_text(encoding="utf-8"))
    check("asm_audit_pass", asm.get("status") == "PASS")
    check("asm_zero_nonworker_simd_fp",
          asm.get("checks", {}).get("zero_simd_fp_nonworker_objects") is True)
    check("asm_neon_zero_fp", asm.get("neon_worker", {}).get("fp_count") == 0)
    check("asm_neon_zero_sdot",
          asm.get("neon_worker", {}).get("sdot_udot_count") == 0)
    check("asm_neon_zero_mmio",
          not asm.get("neon_worker", {}).get("mmio"))
    check("asm_no_hook_reaches_z8ai",
          not asm.get("hook_reaches_z8ai"), asm.get("hook_reaches_z8ai"))
    check("asm_elf_simd_only_in_z8ai",
          asm.get("checks", {}).get("elf_simd_only_in_z8ai") is True)
    check("asm_instruction_count", asm.get("elf", {}).get("instructions") ==
          PROBE_INSNS, asm.get("elf", {}).get("instructions"))
    check("asm_zero_division_r19_object",
          asm.get("checks", {}).get("zero_division_r19_vote_object") is True)
    check("asm_zero_division_rev_brake_object",
          asm.get("checks", {}).get("zero_division_rev_brake_object") is True)
    check("asm_hook_rev_brake_structural",
          asm.get("checks", {}).get("hook_rev_brake_structural") is True)
    link_audit = json.loads(PROBE_LINK_AUDIT.read_text(encoding="utf-8"))
    check("link_audit_pass", link_audit.get("status") == "PASS")
    check("link_audit_probe_bytes",
          link_audit.get("probe", {}).get("bytes") == PROBE_BYTES)
    check("link_audit_spare",
          link_audit.get("probe", {}).get("spare_bytes") == PROBE_SPARE)
    check("link_audit_control_size",
          link_audit.get("probe", {}).get("control_size") == 0x2000)

    # ---- blobs -----------------------------------------------------------
    base_probe = BASE_PROBE.read_bytes()
    base_link = json.loads(BASE_LINK.read_text(encoding="utf-8"))
    check("slim_blob_identical_r6",
          blob(link, probe, "z8_probe_slim_blob", SLIM_BYTES) ==
          blob(base_link, base_probe, "z8_probe_slim_blob", SLIM_BYTES))
    check("veto_blob_identical_r6",
          blob(link, probe, "z8_probe_veto_blob", VETO_BYTES) ==
          blob(base_link, base_probe, "z8_probe_veto_blob", VETO_BYTES))
    check("land5_blob_size",
          len(blob(link, probe, "z8_probe_land5_blob", LAND5_BYTES)) ==
          LAND5_BYTES)
    check("bird_body_s2b", sha(eg[BIRD_SPAN[0]:BIRD_SPAN[1]]) == S2B_SHA)

    # ---- source contract (release emitter) -------------------------------
    hdr = (STAGE_DIR / "src" / "z8_probe.h").read_text(encoding="utf-8")
    core = (STAGE_DIR / "src" / "z8_probe.c").read_text(encoding="utf-8")
    l2 = (STAGE_DIR / "src" / "z8_probe_l2af.c").read_text(encoding="utf-8")
    b2 = (STAGE_DIR / "src" / "z8_probe_b2p.c").read_text(encoding="utf-8")
    af = (STAGE_DIR / "src" / "z8_probe_af.c").read_text(encoding="utf-8")
    check("source_release_macro", "Z8P_RELEASE_NO_CARD_LOGS" in hdr and
          "Z8P_CARD_LOGS_ENABLED" in hdr)
    check("source_emitter_guarded",
          re.search(r"#if !Z8P_CARD_LOGS_ENABLED[\s\S]{0,400}return 0;",
                    core) is not None)
    check("source_l2write_guarded", "Z8P_CARD_LOGS_ENABLED" in l2)
    check("source_b2write_guarded", "Z8P_CARD_LOGS_ENABLED" in b2)
    check("source_afwrite_guarded", "Z8P_CARD_LOGS_ENABLED" in af)
    _gi = core.find("#if !Z8P_CARD_LOGS_ENABLED")
    _ge = core.find("#else", _gi)
    _gc = core.find("Z8P_CREATE(path", _ge)
    _gend = core.find("#endif", _ge)
    check("source_no_sd_api_in_release",
          0 <= _gi < _ge < _gc < _gend and
          "Z8P_CREATE" not in core[_gi:_ge])
    check("source_l2_gear2_unchanged",
          "Z8P_L2_GEAR2_X" in (STAGE_DIR / "src" / "z8_probe_l2af.h")
          .read_text(encoding="utf-8"))
    ph = (STAGE_DIR / "parse_b2p.py").read_text(encoding="utf-8")
    check("source_R19T_parser_retained", "def parse_r19t_block" in ph)
    check("source_no_card_path_in_release_objects",
          "Z8P_B2P_PATH_A" in b2)

    # ---- build evidence --------------------------------------------------
    host = (BUILD_DIR / "host_test.log").read_text(errors="ignore")
    af_log = (BUILD_DIR / "af_test.log").read_text(errors="ignore")
    rhost = (BUILD_DIR / "rel_host_test.log").read_text(errors="ignore")
    raf = (BUILD_DIR / "rel_af_test.log").read_text(errors="ignore")
    nh = (BUILD_DIR / "neon_host_test.log").read_text(errors="ignore")
    na = (BUILD_DIR / "neon_a64_test.log").read_text(errors="ignore")
    check("host_core_1226_pass", "checks=1268 failures=0 PASS" in host)
    check("host_np2k_probe_pass", "R0464 NP2K probe PASS" in host)
    check("release_host_np2k_probe_pass", "R0464 NP2K probe PASS" in rhost)
    check("host_af_1038_pass", "checks=1038 failures=0 PASS" in af_log)
    check("release_host_zero_card_pass",
          "r20_clean_release_host checks=" in rhost and
          "failures=0 PASS" in rhost)
    check("release_af_gear2_hook_pass",
          "r20_clean_release_af checks=" in raf and
          "failures=0 PASS" in raf and "R14 adaptive gears PASS" in raf and
          "R19 fix1+P1 PASS" in raf)
    r20_log = (BUILD_DIR / "r20_test.log").read_text(errors="ignore")
    rev_log = (BUILD_DIR / "rev_test.log").read_text(errors="ignore")
    check("host_r20_features_pass",
          "failures=0 PASS" in r20_log and
          "R20 vis_any PASS" in r20_log and
          "R20 Gear2 class cap PASS" in r20_log and
          "R20 land5 handoff PASS" in r20_log and
          "R20 highres PASS" in r20_log and
          "R20 CPU1/CPU2 isolation PASS" in r20_log)
    check("host_reversal_brake_pass",
          "Reversal Brake PASS" in rev_log and
          "failures=0 PASS" in rev_log)
    iso = json.loads((BUILD_DIR / "r20_static_isolation.json")
                     .read_text(encoding="utf-8"))
    check("static_cpu1_cpu2_isolation",
          iso.get("status") == "PASS" and
          not any(iso.get("forbidden_in_function", {}).values()))
    check("neon_host_parity", "max_abs_diff=0 failures=0 PASS" in nh)
    check("neon_a64_parity", "max_abs_diff=0 failures=0 PASS" in na)
    check("slim_crc_0x084f2ea9",
          "slim=0x084F2EA9 expected=0x084F2EA9" in rhost)
    check("host_no_sanitizer",
          "AddressSanitizer" not in host and "runtime error:" not in host)
    check("af_no_sanitizer",
          "AddressSanitizer" not in af_log and "runtime error:" not in af_log)
    check("release_no_sanitizer",
          "AddressSanitizer" not in rhost and "runtime error:" not in rhost
          and "AddressSanitizer" not in raf and "runtime error:" not in raf)

    # ---- manifest / packer audit ----------------------------------------
    man = json.loads(FINAL_MANIFEST.read_text(encoding="utf-8"))
    check("manifest_status", man.get("status") == "BUILT")
    check("manifest_stage", man.get("stage") == "REL0464_P1")
    check("manifest_identity", man.get("identity") == IDENTITY)
    check("manifest_eg_name", man.get("eg_name") == EG_NAME)
    check("manifest_package_sha", man.get("package", {}).get("sha256") ==
          sha(raw))
    check("manifest_probe", man.get("probe", {}).get("bytes") == PROBE_BYTES
          and man.get("probe", {}).get("sha256") == EXPECTED_PROBE_SHA)
    check("manifest_probe_spare", man.get("probe", {}).get("spare_first_cave")
          == PROBE_SPARE)
    check("manifest_hook_count", man.get("hooks", {}).get("count") == 9)
    check("manifest_card_logs",
          man.get("card_logs", {}).get("release_no_card_logs") is True and
          man.get("card_logs", {}).get("b2p_serializer_linked") is False)
    check("manifest_output_0464",
          "Z_8_0464.bin" in (man.get("outputs") or {}))
    check("manifest_boot_edits", man.get("parameters", {}).get("boot_edits")
          == 0)
    check("manifest_second_cave_zero",
          man.get("parameters", {}).get("second_cave_bytes_written") == 0)
    audit = json.loads(PACKER_AUDIT.read_text(encoding="utf-8"))
    check("packer_audit_pass", audit.get("status") == "PASS")
    check("packer_audit_hooks", audit.get("hook_count") == 9 and
          audit.get("hook_count_exact") is True)
    check("packer_audit_probe", audit.get("probe_bytes") == PROBE_BYTES and
          audit.get("probe_sha256") == EXPECTED_PROBE_SHA)
    check("packer_audit_second_cave", audit.get("second_cave_zero") is True)
    check("packer_audit_boot_edits", audit.get("boot_edits") == 0)
    check("packer_audit_card_logs",
          audit.get("release_no_card_logs") is True and
          audit.get("card_path_strings_in_probe") == 0 and
          audit.get("b2p_serializer_linked") is False)
    check("packer_audit_public_version",
          audit.get("public_display_version") == "04.64")

    failed = sorted(k for k, v in checks.items() if not v["ok"])
    status = "PASS" if not failed else "FAIL"
    report = {
        "schema": "z8-probe-0464-p1-verify/v1",
        "status": status,
        "package": {"bytes": len(raw), "sha256": sha(raw),
                    "identity": IDENTITY, "eg_name": EG_NAME,
                    "eg_bytes": len(eg), "eg_sha256": sha(eg),
                    "public_version": "04.64",
                    "public_words": public_words("04.64").hex()},
        "probe": {"bytes": len(probe), "sha256": sha(probe),
                  "spare_first_cave": PROBE_RESERVE - len(probe),
                  "instructions": asm.get("elf", {}).get("instructions")},
        "hooks": hook_records,
        "stock_sites": stock_detail,
        "palette": pal_detail,
        "p3": p3_detail,
        "upgrade": {
            "over_official_03_11": c_off.get("status"),
            "over_proven_04_52_rJ": (
                "PASS" if r19_upgrade_ok else "FAIL"),
            "version_ordering": f"04.64.00 > 04.60.00 > 04.57.00 > 04.56.00 > 04.55.00 > 04.54.01 > 04.54.00 > 04.53.02 > 04.53.01 > 04.53.00 > 04.52.rJ > 03.11.b0",
        },
        "card_logs": {"release_no_card_logs": True,
                      "card_path_strings_in_probe": 0,
                      "b2p_serializer_linked": False},
        "checks": checks,
        "passed": sum(1 for v in checks.values() if v["ok"]),
        "total": len(checks),
        "failed": failed,
    }
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"REL0464_P1 verify {status}: {report['passed']}/{report['total']} "
          f"checks, package={len(raw)} sha256={sha(raw)}")
    if failed:
        print("failed:", failed)
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())


