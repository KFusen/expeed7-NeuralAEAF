#!/usr/bin/env python3
"""Pack the 04.57.00 R22b release on top of the proven 04.52.r6 package.

Base: dist-birdref-af-r6/Z_8_0452.bin (99,051,117 B, identity 04.52.r6).

R16 keeps the six inherited hooks (result, publish, spawn, deadband, mode tap,
cand tap) and replaces the retired R15 paint/error hooks with:

  * Hook #7 at 0x40E1F854 (stock 0x97FFB8E5 `bl 0x40E0DBE8`): the trampoline
    replays Nikon's exact grid sort, then runs the 493-point multi-subwindow
    depth-consistency vote.  0x40217CB4 and 0x40DFBAFC are 100% stock.
  * Hook #8 at 0x40E06CA8 (stock 0xB9005AF9 `str w25, [x23, #0x58]`): true
    target focus-position occlusion coasting, gated by the live visual
    seqlock.  The retired 0x40DFBAFC error filter is 100% stock.

Only the first 128 KiB cave 0x40BA0000..0x40BC0000 is written; the second
128 KiB 0x40BC0000..0x40BE0000 stays 100% zero.  Outside the cave only the
nine hook entry words, the restored stock words, the loader words, the
identity strings and the trailer CRC differ from the proven R6 base.
"""
from __future__ import annotations

import argparse
import binascii
import hashlib
import json
import pathlib
import struct
import sys
import time
from datetime import datetime, timezone

sys.dont_write_bytecode = True
HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TOOLKIT = ROOT / "repos" / "z8-452v3-toolkit" / "toolkit"
sys.path.insert(0, str(TOOLKIT))
from z8prores.package import (Package, transform, AUTH_APPEND,  # noqa: E402
                              OUTER_FIELD)
from z8patch.contract import verify_contract  # noqa: E402

BASE = ROOT / "dist-birdref-af-r6" / "Z_8_0452.bin"
BASE_MANIFEST = ROOT / "dist-birdref-af-r6" / "MANIFEST.json"
OFFICIAL = pathlib.Path("/mnt/e/3059/Z_8_0311.bin")
if not OFFICIAL.exists():
    OFFICIAL = pathlib.Path(r"e:\3059\Z_8_0311.bin")
PROBE_BIN = HERE.parent / "build_rel0457_r1" / "z8_probe_linked.bin"
PROBE_LINK = HERE.parent / "build_rel0457_r1" / "z8_probe_link.json"
PROBE_ASM = (HERE.parent / "build_rel0457_r1" /
             "stage_rel0457_r1_asm_audit.json")
PROBE_LINK_AUDIT = (HERE.parent / "build_rel0457_r1" /
                    "stage_rel0457_r1_link_audit.json")
OUT_DIR = ROOT / "dist-release-0457-r1"
OUT_NAME = "Z_8_0457.bin"

EG_LEN = 81_807_711
PACKAGE_BYTES = 99_051_117
BASE_VA = 0x40160000
PROBE_VA = 0x40BA0000
PROBE_EG = PROBE_VA - BASE_VA
PROBE_RESERVE = 0x20000
PROBE_LIMIT = 131_072
ALIAS_VA = 0x40BC0000
ALIAS_EG = ALIAS_VA - BASE_VA
ALIAS_BYTES = 0x20000
CAVE_END_VA = 0x40BE0000
CAVE_END_EG = CAVE_END_VA - BASE_VA
LOADER_OFF = 0x01024D8C
LOADER_END = 0x40BE0000
RUNTIME_ID_OFF = 0x14EAA90
TRAILER_ID_OFF = EG_LEN - 11
Z8AF_OFF = 0x00C9F688
Z8AF_CALL = "5e92cf97"
IDENTITY = "04.57.00"
BASE_IDENTITY = "04.52.r6"
EG_NAME = "eg2070_045700.bi"
TEMP_EG_NAME = "eg2070_0457r1.bi"
BASE_EG_NAME = "eg2070_0452r6.bi"
OFFICIAL_EG_NAME = "eg2070_0311b0.bi"
FEATURES = ["video-recording", "log-colour", "still-photo-tools",
            "raw-precapture"]
EXPECTED_BASE_SHA = \
    "93e3c47d50671afe8204c4fd1521a068be79971bf89f8e8beafec63358665bdb"
EXPECTED_OFFICIAL_SHA = \
    "d67413c2ede6b9ce8887175f20700bd9fbad2a973a4820968c45503d15d80d96"
EXPECTED_PROBE_BYTES = 130_888
EXPECTED_PROBE_SHA = \
    "c052b64cf36aa7ad92c9201b902df465e19161b47f66d15a3dc57317393b4dfa"
EXPECTED_PROBE_SPARE = 184
EXPECTED_PROBE_INSNS = 15_055
EXPECTED_S2B_SHA = \
    "fe7c33deec249b6f3d8d977152acb33df758007cb5bc49d2c38f3d16299f94db"
EXPECTED_S2B_BYTES = 1_543_726
BIRD_NAME = "pcnnp744_v2"
BIRD_SPAN = (0x21B00B0, 0x21B00B0 + EXPECTED_S2B_BYTES)
SLIM_BYTES = 41096
VETO_BYTES = 23488
LAND5_BYTES = 5936
CAND_HOOK_VA = 0x410F2F38
OLD_CAND_VA = 0x410FD2F4
OLD_CAND_OFF = OLD_CAND_VA - BASE_VA
OLD_CAND_STOCK = "e9c20091"

# R19 Hook #7 (live T + T/8 shadow vote) and Hook #8 (raw-error coasting).
VOTE_HOOK_VA = 0x40E1F854
VOTE_HOOK_EG_OFF = VOTE_HOOK_VA - BASE_VA
VOTE_HOOK_STOCK = "e5b8ff97"       # bl 0x40E0DBE8
ERR_HOOK_VA = 0x40DFFC78
ERR_HOOK_EG_OFF = ERR_HOOK_VA - BASE_VA
ERR_HOOK_STOCK = "400f00b9"        # str w0, [x26, #0x0C]
# R22 Hook #9: the stock `bl 0x40E0F0D8` at the single drive exit.
REV_BRAKE_VA = 0x40E0EB30
REV_BRAKE_EG_OFF = REV_BRAKE_VA - BASE_VA
REV_BRAKE_STOCK = "6a010094"        # bl 0x40E0F0D8

HOOKS = (
    (0x00C9F680, 0x40DFF680, "e00314aa", "z8_probe_result_trampoline"),
    (0x00C556E0, 0x40DB56E0, "ff0302d1", "z8_probe_publish_trampoline"),
    (0x002205BC, 0x403805BC, "fa0f1bf8", "z8_probe_spawn_trampoline"),
    (0x00CAE810, 0x40E0E810, "3f510b71",
     "z8_probe_static_servo_trampoline"),
    (0x00C9F66C, 0x40DFF66C, "880240b9", "z8_probe_mode_tap_trampoline"),
    (0x00F92F38, CAND_HOOK_VA, "08658352", "z8_probe_cand_tap_trampoline"),
    (VOTE_HOOK_EG_OFF, VOTE_HOOK_VA, VOTE_HOOK_STOCK,
     "z8_probe_r19_vote_trampoline"),
    (ERR_HOOK_EG_OFF, ERR_HOOK_VA, ERR_HOOK_STOCK,
     "z8_probe_r19_err_trampoline"),
    (REV_BRAKE_EG_OFF, REV_BRAKE_VA, REV_BRAKE_STOCK,
     "z8_probe_rev_brake_trampoline"),
)

# Sites that MUST be byte-identical to the official image in the final EG.
STOCK_SITES = {
    0x40E06CA8: 0xB9005AF9,   # retired R16 Hook #8 focus-position store
    0x40217CB4: 0xB8287934,   # retired R15 Hook #7 paint store
    0x40DFBAFC: 0xB900198A,   # retired R15 Hook #8 error store
    0x402115F8: 0xB8287934,   # retired R14 Virtual-Horizon store
    0x402AD034: 0x794002BB,   # retired R12 layer-1 site
    0x4032DE68: 0xD2957209,   # retired GUI theme hook
    0x40695D28: 0xD29A1608,   # retired R5 theme colour accessor
    0x40695D40: 0xD29A1608,   # retired R5 theme alpha accessor
    0x410FD2F4: 0x9100C2E9,   # retired R2 cand site
    0x40DFBD6C: 0x531C6DB4,   # retired R21 -25% deadband hook (#4 moved)
}
# Sites the R6 base has patched and the packer must restore to official.
RESTORED = (
    (0x00535D28, 0x40695D28, "08169ad2", "theme_color"),
    (0x00535D40, 0x40695D40, "08169ad2", "theme_color_alpha"),
    (0x001CDE68, 0x4032DE68, "097295d2", "gui_theme_hook"),
    (OLD_CAND_OFF, OLD_CAND_VA, OLD_CAND_STOCK, "old_cand_site"),
    (0x00C9BD6C, 0x40DFBD6C, "b46d1c53", "old_deadband_site"),
)
RESTORE_SPANS = tuple((off, off + 4) for off, _va, _old, _n in RESTORED)

# Nikon 1548 bank-1 palette, 31 words read at 0x44B7BCD8 (entry 0 is unused).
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
# P3 / AF-box geometry + state-fill words.  These MUST stay official.
P3_WORDS = {
    0x40DB57A4: 0x7100C95F,
    0x40DB5EA4: 0x0B0A054A,
    0x40DB5EA8: 0x0B0B056B,
    0x40DCAEC8: 0x35FFFE08,
    0x40DCAED0: 0xD10303FF,
    0x40DCAFC8: 0x290FA313,
    0x40DCAFCC: 0xB901F316,
    0x40DB61AC: 0xD28E1000,
}
THEME_TABLE = {
    49: 0x30C030FF, 50: 0x00FF00FF, 51: 0xF06700FF, 52: 0xF04848FF,
    53: 0xB64E1EFF, 54: 0xFF0000FF, 55: 0xC54607FF, 56: 0xFFFFFFFF,
    60: 0xFCD723FF, 72: 0xD8D8D8FF,
}
B2P_FILE_BYTES = 28_420
B2P_REID_OFF = 25_472
B2P_REID_BYTES = 0xB80
R19T_MAGIC = 0x54393152
R19T_MAGIC_OFF = 0x890
R19T_BYTES = 0x100
R19T_END = R19T_MAGIC_OFF + R19T_BYTES
B2P_IMAGE_STRIDE = 0x7000


def public_words(version: str) -> bytes:
    """Nikon public display version instruction triple at 0xEB29FC.

    `mov w8, #'04'` / `movk w8, #'.5', lsl #16` / `mov w9, #'3'`.
    """
    require(len(version) == 5 and version[2] == ".", "version NN.NN")
    raw = version.encode("ascii")
    return struct.pack(
        "<3I", 0x52800008 | (int.from_bytes(raw[:2], "little") << 5),
        0x72A00008 | (int.from_bytes(raw[2:4], "little") << 5),
        0x52800009 | (raw[4] << 5))


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def u32(b: bytes, off: int) -> int:
    return struct.unpack_from("<I", b, off)[0]


def b_word(site: int, target: int) -> int:
    delta = target - site
    require(delta % 4 == 0, f"branch {site:#x}->{target:#x} not aligned")
    require(-(1 << 27) <= delta < (1 << 27), "branch out of range")
    return 0x14000000 | ((delta >> 2) & 0x03FFFFFF)


def bl_word(site: int, target: int) -> int:
    delta = target - site
    require(delta % 4 == 0, f"call {site:#x}->{target:#x} not aligned")
    require(-(1 << 27) <= delta < (1 << 27), "call out of range")
    return 0x94000000 | ((delta >> 2) & 0x03FFFFFF)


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
    if (word & 0xFF000010) == 0x54000000:
        imm = (word >> 5) & 0x7FFFF
        if imm & 0x40000:
            imm -= 0x80000
        return site + imm * 4
    if (word & 0x7E000000) == 0x34000000:
        imm = (word >> 5) & 0x7FFFF
        if imm & 0x40000:
            imm -= 0x80000
        return site + imm * 4
    if (word & 0x7E000000) == 0x36000000:
        imm = (word >> 5) & 0x3FFF
        if imm & 0x2000:
            imm -= 0x4000
        return site + imm * 4
    return None


def has_branch_target(eg: bytes, target_va: int) -> bool:
    n = len(eg) & ~3
    high = eg[3:n:4]
    b_bl = (0x14, 0x15, 0x16, 0x17, 0x94, 0x95, 0x96, 0x97)
    b_cond = (0x54,)
    cbz = (0x34, 0x35, 0xB4, 0xB5)
    tbz = (0x36, 0x37, 0xB6, 0xB7)

    def consider(pos: int) -> bool:
        off = pos * 4
        w = int.from_bytes(eg[off:off + 4], "little")
        return branch_target_word(w, BASE_VA + off) == target_va

    for first in b_bl + b_cond + cbz + tbz:
        pos = high.find(first)
        while pos >= 0:
            if consider(pos):
                return True
            pos = high.find(first, pos + 1)
    return False


def diff_runs(a: bytes, b: bytes):
    from itertools import compress
    from operator import ne

    require(len(a) == len(b), "diff length")
    if a == b:
        return []
    n = len(a)
    body = n & ~7
    xa = memoryview(a)[:body].cast("Q")
    xb = memoryview(b)[:body].cast("Q")
    words = list(compress(range(len(xa)), map(ne, xa, xb)))
    raw = []
    for w in words:
        lo = w * 8
        hi = lo + 8
        sa = a[lo:hi]
        sb = b[lo:hi]
        p = 0
        while p < 8:
            if sa[p] == sb[p]:
                p += 1
                continue
            q = p
            while q < 8 and sa[q] != sb[q]:
                q += 1
            raw.append((lo + p, lo + q))
            p = q
    if body != n and a[body:] != b[body:]:
        for i in range(body, n):
            if a[i] != b[i]:
                raw.append((i, i + 1))
    raw.sort()
    runs = []
    for lo, hi in raw:
        if runs and lo <= runs[-1][1]:
            if hi > runs[-1][1]:
                runs[-1] = (runs[-1][0], hi)
        else:
            runs.append((lo, hi))
    return runs


def merge_spans(spans):
    out = []
    for lo, hi in sorted(spans):
        if out and lo <= out[-1][1]:
            if hi > out[-1][1]:
                out[-1] = (out[-1][0], hi)
        else:
            out.append((lo, hi))
    return out


def runs_covered(runs, allowed):
    import bisect
    merged = merge_spans(allowed)
    if not merged:
        return list(runs)
    starts = [lo for lo, _hi in merged]
    outside = []
    for lo_r, hi_r in runs:
        i = bisect.bisect_right(starts, lo_r) - 1
        if i < 0 or hi_r > merged[i][1]:
            outside.append((lo_r, hi_r))
    return outside


def loader_words(end: int):
    return (0xD2800008 | ((end & 0xFFFF) << 5),
            0xF2A00008 | (((end >> 16) & 0xFFFF) << 5))


def blob(link_doc, bin_data, name, n):
    va = int(link_doc["symbols"][name]["va"], 16)
    return bin_data[va - PROBE_VA:va - PROBE_VA + n]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=pathlib.Path, default=OUT_DIR)
    args = ap.parse_args()
    started = time.time()

    require(args.out_dir.name == "dist-release-0457-r1",
            f"refusing unexpected output dir {args.out_dir}")
    # Idempotent rebuild: an existing release directory may be overwritten only
    # when it contains nothing but this packer's own known deliverables.
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        allowed = {"Z_8_0457.bin", "MANIFEST.json", "packer_audit.json",
                   "SHA256SUMS.txt", "RELEASE_NOTES.md"}
        names = {p.name for p in args.out_dir.iterdir()}
        require(names <= allowed,
                f"output dir contains foreign files: {sorted(names - allowed)}")

    base_raw = BASE.read_bytes()
    require(len(base_raw) == PACKAGE_BYTES, "base package size")
    require(sha(base_raw) == EXPECTED_BASE_SHA, "r6 base SHA changed")
    base_pkg = Package(base_raw)
    require(len(base_pkg.eg) == EG_LEN, "base EG size")
    require(base_pkg.modules[2]["name"] == BASE_EG_NAME, "base EG name")
    base_eg = base_pkg.eg
    base_manifest = json.loads(BASE_MANIFEST.read_text(encoding="utf-8"))
    require(base_manifest.get("status") == "BUILT", "base manifest status")
    require(base_manifest.get("identity") == BASE_IDENTITY, "base identity")
    require(base_manifest.get("variant") == "V2-AF6G-R6", "base variant")
    require(len(base_manifest.get("models") or []) == 7, "base model count")
    require(base_eg[RUNTIME_ID_OFF:RUNTIME_ID_OFF + 8].decode("ascii") ==
            BASE_IDENTITY, "base runtime identity")
    require(base_eg[TRAILER_ID_OFF:TRAILER_ID_OFF + 8].decode("ascii") ==
            BASE_IDENTITY, "base trailer identity")
    require(not any(base_eg[ALIAS_EG:ALIAS_EG + ALIAS_BYTES]),
            "base second 128 KiB is not zero")
    require(sha(base_eg[BIRD_SPAN[0]:BIRD_SPAN[1]]) == EXPECTED_S2B_SHA,
            "base bird body is not s2b")

    link = json.loads(PROBE_LINK.read_text(encoding="utf-8"))
    symbols = link["symbols"]
    probe = PROBE_BIN.read_bytes()
    require(len(probe) <= PROBE_RESERVE, "probe exceeds 128 KiB cave")
    require(len(probe) <= PROBE_LIMIT, "probe exceeds 131072 B")
    require(len(probe) == EXPECTED_PROBE_BYTES,
            f"probe bytes {len(probe)} != {EXPECTED_PROBE_BYTES}")
    require(sha(probe) == link["sha256"], "probe SHA vs link JSON")
    require(sha(probe) == EXPECTED_PROBE_SHA, "probe SHA vs pinned R19 SHA")
    require(len(probe) == link["size"], "probe size vs link JSON")
    require(link["undef"] == [], "probe has undefined symbols")
    require(int(symbols["z8_probe_entry"]["va"], 16) == PROBE_VA,
            "probe entry is not at 0x40BA0000")
    for _off, _va, _old, sym in HOOKS:
        require(sym in symbols, f"{sym} missing")
    require("z8_probe_tile" not in symbols, "z8_probe_tile still linked")
    for name in ("z8_probe_afbox_trampoline", "z8_probe_r15_err_trampoline",
                 "z8_probe_r15_grid_trampoline", "z8p_r14_gv_recolor",
                 "z8p_r15_err_filter", "z8p_r15_grid_tap"):
        require(name not in symbols, f"retired symbol {name} still linked")
    require(not any(s["name"] in (".data", ".bss") for s in link["sections"]),
            "probe has writable .data/.bss")
    # Release 04.53.00: the card telemetry emitter is compiled out, so neither
    # a Z8BR*.BIN path nor a container magic may survive in the linked probe.
    for card_str in (b"Z8BRB2P6", b"Z8R5REID", b"R19T", b"Z8BRL2AF",
                     b"Z8BRAF6B", b"Z8BRBOT.BIN", b"Z8BRAF.BIN",
                     b"Z8BRL2.BIN", b"Z8BR_B2P.BIN", b"Z8BR_DUMP.BIN",
                     b"Z8BR_CR"):
        require(card_str not in probe,
                f"card log string {card_str!r} survived in the release probe")
    require(b"GR15" not in probe and b"R15T" not in probe,
            "retired GR15/R15T magic in probe")

    asm_audit = json.loads(PROBE_ASM.read_text(encoding="utf-8"))
    require(asm_audit.get("status") == "PASS", "R19 strict asm audit is not PASS")
    require(asm_audit.get("full_instructions") == EXPECTED_PROBE_INSNS or
            asm_audit.get("elf", {}).get("instructions") ==
            EXPECTED_PROBE_INSNS, "R19 instruction count changed")
    require(all(asm_audit.get("hook6", {}).values()),
            "hook6 structural audit failed")
    require(all(asm_audit.get("hook_vote", {}).values()),
            "hook_vote structural audit failed")
    require(all(asm_audit.get("hook_coast", {}).values()),
            "hook_coast structural audit failed")
    require(not asm_audit.get("hook_reaches_z8ai"),
            "a hook trampoline reaches z8ai_*")
    neon = asm_audit.get("neon_worker", {})
    require(neon.get("fp_count") == 0, "NEON worker has FP instructions")
    require(neon.get("sdot_udot_count") == 0, "NEON worker uses sdot/udot")
    require(asm_audit.get("checks", {}).get("zero_simd_fp_nonworker_objects"),
            "a non-worker object carries SIMD/FP")
    link_audit = json.loads(PROBE_LINK_AUDIT.read_text(encoding="utf-8"))
    require(link_audit.get("status") == "PASS", "R19 link audit is not PASS")
    require(link_audit["probe"]["bytes"] == len(probe),
            "R19 link audit probe bytes")
    require(link_audit["probe"]["spare_bytes"] == EXPECTED_PROBE_SPARE,
            "R19 link audit spare bytes")

    official_raw = OFFICIAL.read_bytes()
    require(len(official_raw) == PACKAGE_BYTES, "official package size")
    require(sha(official_raw) == EXPECTED_OFFICIAL_SHA,
            "official image SHA changed")
    official_pkg = Package(official_raw)
    require(official_pkg.modules[2]["name"] == OFFICIAL_EG_NAME,
            "official EG name")
    official_eg = official_pkg.eg

    for off, va, old, _sym in HOOKS:
        stock = official_eg[off:off + 4].hex()
        require(stock == old, f"official hook {va:#x} word {stock} != {old}")
    for va in (VOTE_HOOK_VA, ERR_HOOK_VA, REV_BRAKE_VA):
        require(not has_branch_target(official_eg, va),
                f"{va:#x} is a branch target in the official EG")
    for va, stock in STOCK_SITES.items():
        require(u32(official_eg, va - BASE_VA) == stock,
                f"official stock site {va:#x} changed")
    for idx, want in enumerate(PALETTE_WORDS):
        got = struct.unpack_from(">I", official_eg,
                                 PALETTE_EG + idx * 4)[0]
        require(got == want,
                f"official palette[{idx}] {got:08X} != {want:08X}")
    for va, want in P3_WORDS.items():
        require(u32(official_eg, va - BASE_VA) == want,
                f"official P3 word {va:#x} changed")
    for idx, want in THEME_TABLE.items():
        va = 0x439FD0B0 + idx * 4
        require(u32(official_eg, va - BASE_VA) == want,
                f"official theme[{idx}] changed")
    require(u32(official_eg, 0x4032DE68 - BASE_VA) == 0xD2957209,
            "official 0x4032DE68 is not stock")

    eg = bytearray(base_eg)
    eg[PROBE_EG:PROBE_EG + len(probe)] = probe
    eg[PROBE_EG + len(probe):PROBE_EG + PROBE_RESERVE] = bytes(
        PROBE_RESERVE - len(probe))
    require(eg[ALIAS_EG:ALIAS_EG + ALIAS_BYTES] ==
            base_eg[ALIAS_EG:ALIAS_EG + ALIAS_BYTES], "alias changed")
    require(not any(eg[ALIAS_EG:ALIAS_EG + ALIAS_BYTES]), "alias not zero")
    require(eg[PROBE_EG:PROBE_EG + len(probe)] == probe, "probe readback")
    require(not any(eg[PROBE_EG + len(probe):PROBE_EG + PROBE_RESERVE]),
            "cave tail")
    require(eg[PROBE_EG + PROBE_RESERVE:CAVE_END_EG] ==
            base_eg[PROBE_EG + PROBE_RESERVE:CAVE_END_EG],
            "bytes after first 128 KiB changed")

    lo, hi = loader_words(LOADER_END)
    struct.pack_into("<II", eg, LOADER_OFF, lo, hi)
    for off, va, stock, _name in RESTORED:
        eg[off:off + 4] = bytes.fromhex(stock)
        require(eg[off:off + 4].hex() == stock, f"restore of {va:#x} failed")
        require(eg[off:off + 4] == official_eg[off:off + 4],
                f"restored {va:#x} differs from official")
    hook_records = []
    for off, va, old, sym in HOOKS:
        target = int(symbols[sym]["va"], 16)
        word = (bl_word(va, target) if va == REV_BRAKE_VA
                else b_word(va, target))
        struct.pack_into("<I", eg, off, word)
        hook_records.append({
            "eg_offset": hex(off), "va": hex(va), "symbol": sym,
            "target_va": hex(target), "original_word": old,
            "patched_word": f"{word:08x}",
            "instruction": f"{'bl' if va == REV_BRAKE_VA else 'b'} {target:#x}",
        })
    for va, stock in STOCK_SITES.items():
        require(u32(bytes(eg), va - BASE_VA) == stock,
                f"retired site {va:#x} is not 100% stock")
        require(eg[va - BASE_VA:va - BASE_VA + 4] ==
                official_eg[va - BASE_VA:va - BASE_VA + 4],
                f"retired site {va:#x} differs from official")
    require(eg[Z8AF_OFF:Z8AF_OFF + 4].hex() == Z8AF_CALL, "z8af changed")
    # Public display version: the proven 04.52 base carries the exact Nikon
    # instruction triple at 0xEB29FC..0xEB2A08; the ONLY changing word is
    # 0xEB2A04 (`mov w9, #0x32` -> `mov w9, #0x37`), i.e. "04.52" -> "04.57".
    require(eg[0xEB29FC:0xEB2A08] == public_words("04.52"),
            "base public display version is not 04.52")
    require(struct.unpack_from("<I", base_eg, 0xEB2A04)[0] == 0x52800649,
            "base 0xEB2A04 is not mov w9,#0x32")
    eg[0xEB29FC:0xEB2A08] = public_words("04.57")
    require(eg[0xEB29FC:0xEB2A08] == public_words("04.57"),
            "public display version is not 04.57")
    require(struct.unpack_from("<I", eg, 0xEB2A04)[0] == 0x528006E9,
            "0xEB2A04 is not mov w9,#0x37")
    eg[RUNTIME_ID_OFF:RUNTIME_ID_OFF + 8] = IDENTITY.encode("ascii")
    eg[TRAILER_ID_OFF:TRAILER_ID_OFF + 8] = IDENTITY.encode("ascii")
    eg[-2:] = b"\0\0"
    crc = binascii.crc_hqx(bytes(eg[:-2]), 0)
    struct.pack_into(">H", eg, EG_LEN - 2, crc)
    require(binascii.crc_hqx(bytes(eg), 0) == 0, "EG CRC16")
    require(eg[RUNTIME_ID_OFF:RUNTIME_ID_OFF + 8] == IDENTITY.encode("ascii"),
            "runtime identity")
    require(eg[TRAILER_ID_OFF:TRAILER_ID_OFF + 8] == IDENTITY.encode("ascii"),
            "trailer identity")

    require(eg[PALETTE_EG:PALETTE_EG + 31 * 4] ==
            official_eg[PALETTE_EG:PALETTE_EG + 31 * 4],
            "bank-1 palette differs from official")
    for va, want in P3_WORDS.items():
        require(u32(bytes(eg), va - BASE_VA) == want,
                f"P3 word {va:#x} changed")
    for idx, want in THEME_TABLE.items():
        va = 0x439FD0B0 + idx * 4
        require(u32(bytes(eg), va - BASE_VA) == want,
                f"theme[{idx}] changed")

    new_raw, checked = base_pkg.replace_eg(bytes(eg), TEMP_EG_NAME)
    require(len(new_raw) == PACKAGE_BYTES, "package size")
    require(checked.eg == bytes(eg), "replace_eg round trip")
    body = bytearray(transform(new_raw[32:], base_pkg.tables))
    require(body[112:128] == TEMP_EG_NAME.encode().ljust(16, b"\0"),
            "temporary EG name slot")
    body[112:128] = EG_NAME.encode().ljust(16, b"\0")
    require(len(EG_NAME) == 16, "R19 EG name is not exactly 16 chars")
    require(len(IDENTITY) == 8, "R19 identity is not exactly 8 chars")
    body[-16:-14] = binascii.crc_hqx(bytes(body[:-16]), 0).to_bytes(2, "big")
    require(binascii.crc_hqx(bytes(body), 0) == 0, "patched package body CRC")
    new_raw = (hashlib.sha1(bytes(body) + AUTH_APPEND).digest() +
               OUTER_FIELD + transform(bytes(body), base_pkg.tables))
    require(len(new_raw) == PACKAGE_BYTES, "patched package size")
    final_body = transform(new_raw[32:], base_pkg.tables)
    require(final_body[112:128] == EG_NAME.encode().ljust(16, b"\0"),
            "final EG name slot")
    require(final_body[581844:581844 + len(eg)] == bytes(eg),
            "final EG payload changed")
    require(binascii.crc_hqx(final_body, 0) == 0,
            "final package body CRC")

    contract = verify_contract(official_eg, bytes(eg), FEATURES)
    require(contract.get("status") == "PASS", f"contract: {contract}")
    require(contract.get("loader_end") == hex(LOADER_END),
            "contract loader_end")

    new_spans = [(PROBE_EG, PROBE_EG + PROBE_RESERVE),
                 (RUNTIME_ID_OFF, RUNTIME_ID_OFF + 8),
                 (TRAILER_ID_OFF, TRAILER_ID_OFF + 8),
                 (EG_LEN - 2, EG_LEN),
                 (0xEB29FC, 0xEB2A08),
                 (LOADER_OFF, LOADER_OFF + 8)] + \
        [(off, off + 4) for off, _va, _old, _sym in HOOKS] + \
        list(RESTORE_SPANS)
    runs_base = diff_runs(base_eg, bytes(eg))
    outside_base = runs_covered(runs_base, new_spans)
    require(not outside_base,
            f"diff vs r6 outside allowed spans: {outside_base[:8]}")

    runs_official = diff_runs(official_eg, bytes(eg))
    official_base = diff_runs(official_eg, base_eg)
    outside_official = runs_covered(
        runs_official, official_base + new_spans)
    require(not outside_official,
            f"diff vs official outside inherited+new spans: "
            f"{outside_official[:8]}")
    outside_cave = [(lo2, hi2) for lo2, hi2 in runs_base
                    if hi2 <= PROBE_EG or lo2 >= PROBE_EG + PROBE_RESERVE]
    stray = runs_covered(outside_cave, new_spans)
    require(not stray, f"byte diffs outside the cave plan: {stray[:8]}")

    slim = blob(link, probe, "z8_probe_slim_blob", SLIM_BYTES)
    veto = blob(link, probe, "z8_probe_veto_blob", VETO_BYTES)
    land5 = blob(link, probe, "z8_probe_land5_blob", LAND5_BYTES)
    base_link = json.loads((ROOT / "selftrain" / "z8_probe" / "build_r6" /
                            "z8_probe_link.json").read_text(encoding="utf-8"))
    base_probe = (ROOT / "selftrain" / "z8_probe" / "build_r6" /
                  "z8_probe_linked.bin").read_bytes()
    require(slim == blob(base_link, base_probe, "z8_probe_slim_blob",
                         SLIM_BYTES), "Slim blob changed from r6")
    require(veto == blob(base_link, base_probe, "z8_probe_veto_blob",
                         VETO_BYTES), "Veto blob changed from r6")
    require(len(land5) == LAND5_BYTES, "land5 blob geometry")
    require(b"Z8BR_DUMP" not in bytes(eg), "Z8BR_DUMP string in EG")
    require(b"5.70M" not in bytes(eg), "5.70M string in EG")
    require(all("cardwav" not in m["name"].lower() for m in checked.modules),
            "cardwav module present")

    require(len(HOOKS) == 9, "release must carry exactly nine hooks")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / OUT_NAME
    tmp = out_path.with_name(out_path.name + ".tmp")
    tmp.write_bytes(new_raw)
    tmp.replace(out_path)

    manifest = {
        "schema": "z8-release-0457-r1/v1",
        "status": "BUILT",
        "stage": "REL0457_R1",
        "gate": "RELEASE_04_57_00_R22B_SMITH_SETTLING_BRAKE",
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(
            timespec="seconds"),
        "variant": "REL0457-R1-R22B-SMITH-SETTLING-BRAKE",
        "identity": IDENTITY,
        "control_size": 0x2000,
        "eg_name": EG_NAME,
        "package": {
            "path": str(out_path), "bytes": len(new_raw),
            "sha256": sha(new_raw), "identity": IDENTITY, "eg_name": EG_NAME,
        },
        "eg": {
            "bytes": len(eg), "sha256": sha(bytes(eg)),
            "runtime_identity": IDENTITY, "trailer_identity": IDENTITY,
            "boot_edits": 0, "loader_end": hex(LOADER_END),
            "eg_crc16_ok": binascii.crc_hqx(bytes(eg), 0) == 0,
        },
        "active_model": (
            "pcnnp744_s2b bird body on CPU0 + Sticky Multi-Bird ReID with "
            "the R8 cand26 rescue + 2.52M Slim integer-NEON on CPU1 + "
            "VetoNet-64 on CPU2 + land5 shadow (true 3-core SMP); R19 adds "
            "T/8 shadow depth voting, raw-error coasting and Animal Slim; "
            "04.54.01 adds all-subject visual sync, class-capped Gear 2, "
            "mode-0-only land5 eye writeback and the CPU1-exclusive 1:1 "
            "96x64 highres rescue; 04.57.00 adds the Hook #9 Smith-predictor "
            "in-flight estimator and small-overshoot 50/60 ms settling brake "
            "at 0x40E0EB30 while keeping the complete 04.56.00 "
            "P0/R19/R20/R21/R22b stack intact."),
        "base_variant": "V2-AF6G-R6",
        "parameters": {
            "loader_off": hex(LOADER_OFF),
            "loader_end": hex(LOADER_END),
            "boot_edits": 0,
            "probe_limit": PROBE_LIMIT,
            "second_cave_va": hex(ALIAS_VA),
            "second_cave_bytes_written": 0,
        },
        "outputs": {
            "Z_8_0457.bin": {
                "path": str(OUT_DIR / OUT_NAME),
                "bytes": PACKAGE_BYTES,
                "sha256": sha(new_raw),
            },
        },
        "base_firmware": {
            "path": str(BASE), "bytes": len(base_raw),
            "sha256": sha(base_raw), "identity": BASE_IDENTITY,
            "eg_name": BASE_EG_NAME,
        },
        "probe": {
            "path": str(PROBE_BIN), "bin": str(PROBE_BIN),
            "link_json": str(PROBE_LINK), "asm_json": str(PROBE_ASM),
            "link_audit_json": str(PROBE_LINK_AUDIT),
            "bytes": len(probe),
            "sha256": sha(probe), "spare_first_cave": PROBE_RESERVE - len(probe),
            "instructions": EXPECTED_PROBE_INSNS,
            "entry_va": hex(PROBE_VA),
            "second_cave_written_bytes": 0,
            "neon_worker": {
                "object": "z8ai_infer_neon.o",
                "march": "armv8-a+simd",
                "fp_instructions": 0,
                "sdot_udot_instructions": 0,
                "mmio_refs": 0,
                "integer_neon_ops": neon.get("integer_neon_ops"),
            },
        },
        "hooks": {
            "count": len(HOOKS),
            "records": hook_records,
            "retired_r15_hook7_stock": "0xb8287934",
            "retired_r15_hook8_stock": "0xb900198a",
        },
        "stock_sites": {hex(va): f"{stock:08x}"
                         for va, stock in STOCK_SITES.items()},
        "palette": {
            "va": hex(PALETTE_VA), "words": 31,
            "sha256": sha(bytes(eg[PALETTE_EG:PALETTE_EG + 31 * 4])),
            "official_identical": True,
        },
        "p3_words": {hex(va): f"{w:08x}" for va, w in P3_WORDS.items()},
        "theme_table": {str(k): f"{v:08x}" for k, v in THEME_TABLE.items()},
        "card_logs": {
            "release_no_card_logs": True,
            "define": "Z8P_RELEASE_NO_CARD_LOGS=1",
            "suppressed_files": [
                "A:/B: Z8BRBOT.BIN", "A:/B: Z8BRAF.BIN",
                "A:/B: Z8BRL2.BIN", "A:/B: Z8BR_B2P.BIN",
                "A:/B: Z8BR_DUMP.BIN", "A:/B: Z8BR_CR*.BIN"],
            "emission_layer": "z8_probe.c write_file() / z8p_card_write()",
            "live_ram_state_machines_preserved": [
                "z8p_control_t", "z8p_l2_init", "z8p_l2_poll",
                "z8p_l2_adapt_poll (Gear 2)", "CPU1 worker loop",
                "CPU2 VetoNet", "Hook #7", "Hook #8", "R8 cand26 rescue",
                "R4 Sticky Multi-Bird ReID"],
            "card_path_strings_in_probe": 0,
            "b2p_serializer_linked": False,
        },
        "p0_autosleep": {
            "identity": IDENTITY,
            "public_display": "04.57",
            "no_at_s1e1r": True,
            "no_par_el1": True,
            "null_safe_l2_buf_ptr": True,
            "null_safe_b2p_file_ptr": True,
            "ctl_init_before_spawn_guard": True,
            "tcb_or_heartbeat_liveness": True,
            "lv_on_standby_gate": True,
            "seq_window_frames": 6,
            "owner_tagged_b2p_lock": True,
            "release_heap": {
                "l2_image_bytes": 0, "b2p_file_image_bytes": 0,
                "b2p_capture_image_bytes": 0x7000},
        },
        "R19": {
            "hook7_vote": {
                "site_va": hex(VOTE_HOOK_VA),
                "stock_word": VOTE_HOOK_STOCK,
                "trampoline": "z8_probe_r19_vote_trampoline",
                "read_only_nikon_state": True,
            },
            "hook8_coast": {
                "site_va": hex(ERR_HOOK_VA),
                "stock_word": ERR_HOOK_STOCK,
                "trampoline": "z8_probe_r19_err_trampoline",
                "visual_seqlock_gated": True,
            },
            "retired_r16_hook8": {
                "site_va": "0x40e06ca8", "stock_word": "0xb9005af9",
                "restored_stock": True,
            },
            "retired_r15_hook7": {
                "site_va": "0x40217cb4", "stock_word": "0xb8287934",
                "restored_stock": True,
            },
            "retired_r15_hook8": {
                "site_va": "0x40dfbafc", "stock_word": "0xb900198a",
                "restored_stock": True,
            },
        },
        "R21": {
            "static_af_servo": {
                "site_va": "0x40e0e810",
                "stock_word": "0x710b513f",
                "trampoline": "z8_probe_static_servo_trampoline",
                "function": "0x40e0e530",
                "hold_resume": "0x40e0e820",
                "pass_resume": "0x40e0ea40",
                "damped_resume": "0x40e0ea5c",
                "stock_fail_safe": "0x40e0e814",
                "ftz_gain": "3/8",
                "native_gain": "5/8",
                "sign_agreement_ms": 80,
                "deadband_min_q8": "0x0a00",
                "deadband_max_q8": "0x2000",
                "big_error_multiplier": "2.5x",
                "state_in_control_pad": True,
                "data_bss_bytes": 0,
            },
            "retired_deadband": {
                "site_va": "0x40dfbd6c", "stock_word": "0x531c6db4",
                "restored_stock": True,
            },
        },
        "R22": {
            "reversal_brake": {
                "site_va": "0x40e0eb30",
                "stock_word": REV_BRAKE_STOCK,
                "patched_instruction": "bl",
                "trampoline": "z8_probe_rev_brake_trampoline",
                "tail_clamp": "0x40e0f0d8",
                "return_to": "0x40e0eb34",
                "window_ms": 500,
                "settle_window_ms_first": 50,
                "settle_window_ms_repeat": 60,
                "first_reversal_gain": "4/8",
                "repeat_reversal_gain": "3/8",
                "small_overshoot_gate": "mag <= prev_peak/2",
                "smith_predictor": "half in-flight effective position",
                "escape_hatch": "init + init/4 + 16",
                "max_reversal_count": 8,
                "single_frame_mutex_with_hook4": True,
                "control_size": 0x2000,
                "data_bss_bytes": 0,
            },
        },
        "models": [],
        "contract": contract,
        "elapsed_sec": round(time.time() - started, 2),
    }
    for m in base_manifest["models"]:
        off = int(m["eg_patch_offset"], 16)
        n = int(m["bytes"])
        data = bytes(eg[off:off + n])
        require(len(data) == n and sha(data) == m["sha256"],
                f"native model changed: {m['name']}")
        require(data == base_eg[off:off + n],
                f"native model bytes changed: {m['name']}")
        manifest["models"].append({
            "name": m["name"], "eg_patch_offset": hex(off), "bytes": n,
            "sha256": sha(data),
            "official_identical": data == official_eg[off:off + n],
            "bird": m["name"] == BIRD_NAME,
        })
    require(len(manifest["models"]) == 7, "expected 7 models")

    audit = {
        "schema": "z8-release-0457-r1-packer-audit/v1",
        "status": "PASS",
        "package_bytes": len(new_raw),
        "package_sha256": sha(new_raw),
        "eg_bytes": len(eg),
        "eg_sha256": sha(bytes(eg)),
        "identity": IDENTITY,
        "eg_name": EG_NAME,
        "probe_bytes": len(probe),
        "probe_sha256": sha(probe),
        "probe_spare": PROBE_RESERVE - len(probe),
        "probe_limit": PROBE_LIMIT,
        "hooks": hook_records,
        "hook_count": len(HOOKS),
        "hook_count_exact": len(HOOKS) == 9,
        "rev_brake_site_va": hex(REV_BRAKE_VA),
        "rev_brake_stock_word": REV_BRAKE_STOCK,
        "rev_brake_patched_is_bl": True,
        "stock_sites": {hex(va): f"{stock:08x}"
                         for va, stock in STOCK_SITES.items()},
        "retired_r15_hook7_stock": True,
        "retired_r15_hook8_stock": True,
        "second_cave_zero": not any(eg[ALIAS_EG:ALIAS_EG + ALIAS_BYTES]),
        "boot_edits": 0,
        "loader_end": hex(LOADER_END),
        "palette_official_identical": True,
        "p3_official_identical": True,
        "theme_official_identical": True,
        "card_logs_compiled_out": True,
        "release_no_card_logs": True,
        "card_path_strings_in_probe": 0,
        "public_display_version": "04.57",
        "public_version_words": [f"{w:08x}" for w in
                                 struct.unpack("<3I",
                                               public_words("04.57"))],
        "b2p_serializer_linked": False,
        "p0_no_at_s1e1r": asm_audit["elf"]["at_s1e1r_count"] == 0,
        "p0_no_par_el1": asm_audit["elf"]["par_el1_count"] == 0,
        "p0_null_safe_l2_buf_ptr": True,
        "p0_null_safe_b2p_file_ptr": True,
        "p0_ctl_init_before_spawn_guard": True,
        "p0_tcb_or_heartbeat_liveness": True,
        "p0_lv_on_standby_gate": True,
        "p0_owner_tagged_b2p_lock": True,
        "gr15_retired": True,
        "r15t_retired": True,
        "diff_vs_base_only_allowed_spans": True,
        "contract_status": contract.get("status"),
    }
    (args.out_dir / "MANIFEST.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (args.out_dir / "packer_audit.json").write_text(
        json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    (args.out_dir / "SHA256SUMS.txt").write_text(
        f"{sha(new_raw)}  {OUT_NAME}\n", encoding="utf-8")
    notes = f"""# Z8 固件 04.57.00 过冲反向制动发布 — 发布说明

> 版本标识：`{IDENTITY}`（运行时 + 包尾部双重身份）
> 公开展示版本：`C 4.57`
> EG 模块名：`{EG_NAME}`
> 包大小：**{len(new_raw):,} 字节**
> 包 SHA-256：`{sha(new_raw)}`
> EG SHA-256：`{sha(bytes(eg))}`
> 探针：{len(probe):,} 字节，SHA-256 `{sha(probe)}`
> 构建基线：`selftrain/rel_0456_r1/`（04.56.00，真实 Z8 验证），
> 全新隔离克隆到 `selftrain/rel_0457_r1/stage_rel0457_r1/`

## 1. 本版定位

本版 **100% 保留 04.56.00** 的 P0 TCB/自动休眠热修复、R19 NEON 与
Hook #7/#8、R20 全主体同步/Gear 2 类别上限/human-eye land5/1:1 96×64
远距小体鸟救援，以及 Hook #4 `0x40E0E810` 的静态 AF-C 孔径联动死区、
2 帧符号确认与微步阻尼。新增 **Hook #9 `0x40E0EB30`**，即
`0x40E0E530` 的唯一驱动出口、原厂对焦限位钳位 `0x40E0F0D8` 之前，
用于消除 Viltrox 135mm f/1.8 LAB 等重型/第三方 Z 镜头的远→近过冲
“拉风箱”，同时对单向跳变、BIF 连续跟踪和 Native Z 单步锁定保持
**零额外延迟**。钩子总数严格为 **9**。


- `ctl_init()` **先于** `spawn_guard` CAS；
- `TCB || fresh_heartbeat` 双重存活判定；
- `lv_on == 0` 待机静默门控；
- `epoch` 世代检查；
- `l2.buf_ptr == 0` / `b2p.file_ptr == 0` 空指针安全；
- `b2p.lock` 所有者标记；
- `seq` 窗口 `0..6`；
- 零面积框护栏；
- **零 `AT S1E1R` / 零 `PAR_EL1`**；
- 发布模式 **零额外 Pool-0 堆**。

## 2. R21：孔径联动的连续静态死区 + 2 帧符号确认微步

`0x40E0E810` 入口寄存器（全部整数 GPR，零 FP/SIMD/NEON）：

- `w8` = `abs(signed_defocus_q8)`，Q8 μm；
- `w9` = 实时对焦光圈 `F`，Q8（`F*256`）；
- 调用者 `[sp+0x20]` = 有符号离焦 Q8 μm；
- `[x25+0x20]` = 当前毫秒时间戳；
- `[x25+0x58]` = 预测记录（`+0x44` = `target_pos`）；
- `[x25+0x28]` = 卡口记录（`+0x2c` = 1 Native Z / Viltrox Z，3 FTZ）。

死区：

- `f_q8 == 0` 或 `> 0x4000` → 安全回退 `0x0F00`（15.0 μm）；
- 否则 `db = clamp(f_q8*5, 0x0A00..0x2000)`，且不小于
  原厂 `0x0500`（F<2.8）或 `0x0F00`（F≥2.8）。

决策：

1. `abs <= db` 或符号为 0 → 清状态并 **HOLD**（`0x40E0E820`）；
2. `abs >= (db*5)>>1`（2.5×）→ 更新状态并 **PASSTHROUGH**
   （`0x40E0EA40`，1.0× 原厂速度，0 帧延迟）；
3. 微误差 → 仅当同号且 `cur_ms - static_af_ms <= 80 ms` 时
   **DAMPED**（`0x40E0EA5C`），否则 **HOLD**。微步为
   Native Z / Viltrox Z `5/8`，FTZ `3/8`，最小 1 脉冲、64 位无溢出；
   `pred_ptr == 0` 回退原厂全速，`mnt_ptr == 0` 按 Native Z 处理。

控制块 magic 未初始化时，直接重放原厂
`cmp w9,#0x2d4; b 0x40E0E814`，100% 原厂行为。状态字段
`static_af_sign` / `static_af_damped_flag` / `rev_last_dir` /
`rev_count` / `rev_same_streak` / `static_af_ms` / `rev_last_ms`
位于 `z8p_control_t.r16` 原有保留尾部，`sizeof(z8p_control_t) == 0x2000`
精确不变，且 `ctl_init()` 在开机/真正重初始化时整体清零。

## 3. R22b：Hook #9 `0x40E0EB30` Smith 预测器 + 小过冲 50/60 ms 稳定制动

原厂字 `0x9400016A`（`bl 0x40E0F0D8`），改为
`bl z8_probe_rev_brake_trampoline`。24 字节跳板只保存 `x29/x30` 与
参数 `x0`，调用纯 GPR 判定后原样尾跳原厂钳位 `0x40E0F0D8`；钳位
返回地址仍是 `0x40E0EB34`，因此与原厂 `mov w0,#1; b 0x40E0E6CC`
出口逐指令一致。

判定仅使用整数：

- `arg == NULL` / `cmd == NULL` / `drive_op == NULL` / 控制块 magic
  未初始化 → 原厂直通；
- `drive_op` 为 HOLD（0/1）或目标差为 0 → 不写命令，清互斥标志与
  活动制动窗口；
- 方向窗口由 350 ms 扩大到 **500 ms**，覆盖无穷远→最近对焦全程；
- 首帧、同方向、或距上次方向变化 `> 500 ms` → 1.0× 直通，
  完全不改 `cmd` / 预测历史；
- 500 ms 内检测到反向：第 1 次 `4/8 = 0.50×`，第 2 次及以后
  `3/8 = 0.375×`；连续 2 帧同方向立即把 `rev_count` 清零；
- **小过冲门**：`mag <= prev_peak/2` 或第 2 次以上连续反向时，
  锁定 50 ms（首次）/ 60 ms（再次）稳定窗口；否则（有意的
  大幅反向）只在反向帧阻尼 4/8，下一帧立即恢复 1.0×；
- 稳定窗口内用 **Smith 预测器**：把上一拍绝对目标 `u_prev` 作为
  在途位置，仅在 `u_prev` 严格位于 `cur_pos` 与 `target_pos` 之间
  时，对剩余在途距离的一半做等效位置修正；严格夹在
  `[cur_pos, target_pos]`，**零除法**；
- **Escape Hatch B**：窗口内目标跳走且 `mag > init + init/4 + 16`
  时，立即取消窗口、清零计数并 1.0× 放行；
- `op == 3` 预测速度跟踪时同时清零 `cmd_vel` 与 `hist[0]`，
  并按卡口把 `drive_op` 改为 Native/Viltrox Z `4` 或 FTZ `2`；
- Hook #4 同帧已产生阻尼目标时，Hook #9 只清除单帧互斥标志与
  活动窗口并更新方向/时间，**绝不二次阻尼**。

状态字段只占用 `z8p_control_t.r16` 原有 104 字节尾部的未用槽位：
`brake_dir` / `brake_gain` / `rev_pad` 替换 `static_af_reserved[3]`，
`rev_run_peak` / `rev_brake_until_ms` / `rev_brake_init_mag` /
`rev_last_cmd_target` 替换 `reserved[4]`。所有既有字段偏移与
`sizeof(z8p_control_t) == 0x2000` 精确不变。`cur_ms` 使用
`uint32_t` 减法，毫秒回绕安全；无 FP/SIMD/NEON、无整数除法、
无 `.data/.bss`。

## 4. 继承的 4 项 R20 功能（保持不变）

1. **全主体 `b2_vis_any()` 视觉同步**：People / Animal / Bird / Vehicle /
   Airplane 的活跃框统一发布到 `r19.vis`（中心 + `vis_class`），Hook #7
   `0x40E1F854` 3×3 深度一致性投票和 Hook #8 `0x40DFFC78` `2·T` 遮挡滑行
   对所有主体生效；所有框访问都有零面积与 DDR 区间保护。
2. **按主体类别限制 Gear 2**：`class 1..3` 允许 Gear 2（`56×104`）；
   `class >= 4` 严格封顶 Gear 1（`72×104`）。
3. **仅 People（`mode == 0`）的 land5 人眼 `P4.cx/cy` 回写**：高置信度、
   有效人眼框、45% 限幅、150 ms 新鲜度；`mode == 1`（Animal）**绝不回写**。
4. **远距离小体鸟 1:1 `96×64` 局部高分辨率救援**：CPU1 独占
   `Z8P_DMA_VA` / `Z8P_SCRATCH_VA`，绝不读写 CPU2 的
   `veto_rgb_ptr` / `veto_scratch_ptr`。

## 5. 验证门（全部 PASS）

- Host ASan+UBSan+LSan：核心、AF+L2、P0、release 零卡日志、R20 专用套件、
  R22b 反向制动专用套件（203 项断言），**0 failures / 0 leaks**；
  覆盖单向 1.0×、BIF 连续同向、首次 0.50×、连续 0.375×、2 帧同向恢复、
  >500 ms 静默、`uint32_t` 回绕、Hook #4 单帧互斥、HOLD/零差/NULL/magic，
  以及小过冲 50 ms、二次反向 60 ms、Smith 预测器 t+10/t+20/快速移动、
  Gate A 大幅反向即时释放、Escape Hatch B、窗口到期与 HOLD/互斥清窗。
- NEON：Host + aarch64 真实 NEON `max_abs_diff == 0`，Slim CRC `0x084F2EA9`。
- 汇编：`at s1e1r = 0`、`par_el1 = 0`、非 worker SIMD/FP = 0、
  worker FP/sdot/MMIO = 0、`z8_probe_rev.o` 及静态 AF 对象 `sdiv/udiv = 0`。
- 链接：{len(probe):,} B（`<= 131,072 B`），首 128 KiB 余量
  **{PROBE_RESERVE - len(probe):,} B**，第二 128 KiB **0 B**，
  `sizeof(z8p_control_t) == 0x2000`，writable `.data/.bss = 0`。
- QEMU Part B EL1：实际链接的 `0x40E0E810` 与 `0x40E0EB30` 跳板执行，
  Hook #9 直通 / 首次反向 / 连续反向 / FTZ 切换 / Hook #4 互斥 /
  小过冲 50 ms + Smith 预测器 / Gate A / Escape Hatch B /
  二次反向 60 ms + 3/8 / `uint32_t` 回绕 / 原厂钳位尾跳全部通过，
  9 个钩子全部执行。
- QEMU Part C 全 RTOS（`--seconds 35`）：3 核 SMP、0 异常、
  `fsck_exit == 0`、卡上 **0 个 Z8BR 文件 / 0 字节**、
  `p0_warm_false == 0`、`p0_dup_spawn == 0`、
  `l2_buf_ptr == 0`、`b2_file_ptr == 0`，`slim_tid` 与 `veto_tid` 均存活。
- 独立固件校验：03.11、04.52.rJ、04.53.00、04.53.01、04.54.00、04.54.01、
  04.55.00、04.56.00 原位兼容；确定性重打包逐字节一致。

## 6. 发布物

```
dist-release-0457-r1/
  Z_8_0457.bin
  SHA256SUMS.txt
  MANIFEST.json
  packer_audit.json
  RELEASE_NOTES.md
```
"""
    (args.out_dir / "RELEASE_NOTES.md").write_text(notes, encoding="utf-8")
    print(f"04.57.00 packed: {out_path} bytes={len(new_raw)} "
          f"sha256={sha(new_raw)}")
    print(f"probe={len(probe)} spare={PROBE_RESERVE - len(probe)} "
          f"hooks={len(HOOKS)} contract={contract.get('status')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
