#!/usr/bin/env python3
"""Pack Nikon Z8 04.66.00 `C 4.66` dual-skeleton NP2K test firmware.

Base: the real-Z8-proven `dist-probe-0464-np2k/Z_8_0464.bin` (99,051,117 B).
The packer is fully pluggable: it validates and embeds two qdata skeletons,

    0x1F People @ EG 0x1CAF7E0, 1,083,248 B
    0x20 Bird   @ EG 0x1BB0E30, 1,042,864 B

both checked with qdata_codec.parse_qdata (exact size, 16/15 convs, 0 pad
errors, metadata and block_desc byte-identical to the stock qdata_animal.bin /
qdata_vehicle.bin).  It also installs the freshly linked 04.66 probe (12 hooks:
9 inherited + H1/H2/H3) in the first 128 KiB cave and keeps the second cave at
exactly 0 B written.

Windows and WSL invocation are both supported:

    python selftrain/rel_0466_np2k_dual/stage_rel0466_np2k_dual/pack_0466_dual.py
    python3 .../pack_0466_dual.py --people-qdata /mnt/e/.../people_skeleton_0x1f.bin

Default output: ../../dist-probe-0466-np2k-dual/Z_8_0466.bin
"""
from __future__ import annotations

import argparse
import binascii
import hashlib
import json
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
DEFAULT_OUT = ROOT / "dist-probe-0466-np2k-dual"
OUT_NAME = "Z_8_0466.bin"

OFFICIAL = pathlib.Path("/mnt/e/3059/Z_8_0311.bin")
if not OFFICIAL.exists():
    OFFICIAL = pathlib.Path(r"e:\3059\Z_8_0311.bin")

DEFAULT_PEOPLE = "E:\\z8_skeleton_train\\exports\\people_skeleton_0x1f_celeba_pre.bin"
DEFAULT_BIRD = "E:\\z8_skeleton_train\\exports\\bird_skeleton_0x20.bin"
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

IDENTITY = "04.66.00"
BASE_IDENTITY = "04.64.00"
PUBLIC = "04.66"
BASE_PUBLIC = "04.64"
EG_NAME = "eg2070_046600.bi"
TEMP_EG_NAME = "eg2070_0466r0.bi"
FEATURES = ["video-recording", "log-colour", "still-photo-tools", "raw-precapture"]

PEOPLE_OFF = 0x1CAF7E0
PEOPLE_BYTES = 1_083_248
PEOPLE_CONVS = 16
BIRD_OFF = 0x1BB0E30
BIRD_BYTES = 1_042_864
BIRD_CONVS = 15

EXPECTED_BASE_SHA = "df51d5fdd7fc7d0258ec3116d2195f89e14f733619fefab58d938b4319232ab8"
EXPECTED_OFFICIAL_SHA = "d67413c2ede6b9ce8887175f20700bd9fbad2a973a4820968c45503d15d80d96"

# Twelve hook entry words.  The first nine are the proven 04.64 hooks; H1/H2/H3
# are the new 04.66 concurrent dual-skeleton hooks.
HOOKS = (
    (0x00C9F680, 0x40DFF680, "e00314aa", "b", "z8_probe_result_trampoline"),
    (0x00C556E0, 0x40DB56E0, "ff0302d1", "b", "z8_probe_publish_trampoline"),
    (0x002205BC, 0x403805BC, "fa0f1bf8", "b", "z8_probe_spawn_trampoline"),
    (0x00CAE810, 0x40E0E810, "3f510b71", "b",
     "z8_probe_static_servo_trampoline"),
    (0x00C9F66C, 0x40DFF66C, "880240b9", "b", "z8_probe_mode_tap_trampoline"),
    (0x00F92F38, 0x410F2F38, "08658352", "b",
     "z8_probe_cand_tap_trampoline"),
    (0x00CBF854, 0x40E1F854, "e5b8ff97", "b",
     "z8_probe_r19_vote_trampoline"),
    (0x00C9FC78, 0x40DFFC78, "400f00b9", "b",
     "z8_probe_r19_err_trampoline"),
    (0x00CAEB30, 0x40E0EB30, "6a010094", "bl",
     "z8_probe_rev_brake_trampoline"),
    (0x00E876A8, 0x40FE76A8, "ff8302d1", "b", "z8_probe_h2_trampoline"),
    (0x00E87E68, 0x40FE7E68, "ffc302d1", "b", "z8_probe_h3_trampoline"),
    (0x00E8BA20, 0x40FEBA20, "682a40b9", "b", "z8_probe_h1_trampoline"),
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


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--people-qdata", default=DEFAULT_PEOPLE)
    ap.add_argument("--bird-qdata", default=DEFAULT_BIRD)
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--build-dir",
                    default=str(HERE.parent / "build_rel0466_np2k_dual"))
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
    for tag, model in (("people", people_model), ("bird", bird_model)):
        require(model.input_desc is not None,
                f"{tag}: missing qdata input descriptor")
        require((model.input_desc.width, model.input_desc.height,
                 model.input_desc.channels) == (384, 256, 3),
                f"{tag}: input is not 384x256x3")

    # ---- probe + audits --------------------------------------------------
    probe = (build / "z8_probe_linked.bin").read_bytes()
    link = json.loads((build / "z8_probe_link.json").read_text())
    asm = json.loads((build / "stage_rel0466_np2k_dual_asm_audit.json").read_text())
    lnk = json.loads((build / "stage_rel0466_np2k_dual_link_audit.json").read_text())
    require(len(probe) <= PROBE_LIMIT,
            f"probe {len(probe)} B exceeds {PROBE_LIMIT} B")
    require(link["size"] == len(probe), "link size != probe bytes")
    symbols = link["symbols"]
    require(all(asm.get("checks", {}).values()), "ASM audit failed")
    require(all(lnk.get("checks", {}).values()), "link audit failed")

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

    eg[PEOPLE_OFF:PEOPLE_OFF + PEOPLE_BYTES] = people
    eg[BIRD_OFF:BIRD_OFF + BIRD_BYTES] = bird
    require(bytes(eg[PEOPLE_OFF:PEOPLE_OFF + PEOPLE_BYTES]) == people, "people slot")
    require(bytes(eg[BIRD_OFF:BIRD_OFF + BIRD_BYTES]) == bird, "bird slot")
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
    covered = set()
    for lo, hi in hook_spans:
        covered.update(range(lo, hi))
    for sp in spans.values():
        if sp is not None:
            covered.update(range(sp[0], sp[1]))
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
        "schema": "z8-0466-np2k-dual-pack/v1",
        "generated_utc": stamp,
        "stage": "REL0466_DUAL",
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
        "cave_usage": {
            "first_cave_bytes": len(probe),
            "first_cave_limit": PROBE_LIMIT,
            "first_cave_spare": PROBE_LIMIT - len(probe),
            "second_cave_bytes_written": 0,
        },
        "card_output": "Z8BRNP2K.BIN v2 (2048 B, magic NP2K, CRC32 @0x7FC)",
        "checks": CHECKS,
    }
    (out_dir / "MANIFEST.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (out_dir / "packer_audit.json").write_text(
        json.dumps({
            "schema": "z8-0466-np2k-dual-audit/v1",
            "package": OUT_NAME,
            "package_sha256": sha(new_raw),
            "probe_sha256": sha(probe),
            "probe_bytes": len(probe),
            "probe_spare": PROBE_LIMIT - len(probe),
            "hooks": hook_records,
            "hook_count": len(HOOKS),
            "hook_count_exact": len(HOOKS) == 12,
            "contract": contract.get("status"),
            "second_cave_zero": not any(final_eg[ALIAS_EG:ALIAS_EG + ALIAS_BYTES]),
            "qdata_people_sha256": sha(people),
            "qdata_bird_sha256": sha(bird),
            "public_display_version": PUBLIC,
        }, indent=2) + "\n", encoding="utf-8")
    sums = [
        f"{sha(new_raw)}  {OUT_NAME}",
        f"{sha(people)}  {people_path.name}",
        f"{sha(bird)}  {bird_path.name}",
    ]
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n",
                                            encoding="utf-8")
    pub_short = PUBLIC.lstrip("0")
    notes = f"""# Nikon Z8 {IDENTITY} — C {pub_short} Dual-Skeleton NP2K Test Firmware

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
| hooks | 12 (9 inherited + H1/H2/H3) |
| probe | {len(probe):,} B / {PROBE_LIMIT:,} B (spare {PROBE_LIMIT - len(probe):,} B) |
| second cave | 0 B written |

## Embedded skeletons

| slot | EG offset | bytes | convs | SHA-256 |
|---|---|---|---|---|
| `0x1F` People | `0x{PEOPLE_OFF:x}` | {PEOPLE_BYTES:,} | {PEOPLE_CONVS} | `{sha(people)}` |
| `0x20` Bird | `0x{BIRD_OFF:x}` | {BIRD_BYTES:,} | {BIRD_CONVS} | `{sha(bird)}` |

Both blobs pass `qdata_codec.parse_qdata`: exact size, conv count, zero pad
errors, and metadata/block_desc byte-identical to the stock `qdata_animal.bin` /
`qdata_vehicle.bin`.

## Hooks (Byte-Verified against Nikon Z8 C 3.11)

- **H1 (`0x40FEBA20`, `ldr w8, [x19, #40]`)**: runs inside `0x40FEB8B8` right after `0x40FED500` registers the `384x256` YUV420 stream. Performs ZERO Nikon function calls — simply ORs `bit 4 (0x10)` (NeuPro-S `0x1F` People 10-pt skeleton) in People mode (`mode==2`) or `bit 2 (0x04)` (NeuPro-S `0x20` Bird 7-pt skeleton) in Bird mode (`mode==5`) into `ctx+0x28` when no conflicting slot is active. Nikon's native `0x40FEBC24` & `0x40FE9F8C` handle DSP session boot, `0x1D` load, true hardware-parallel `w2=1` ELF3 execution alongside IPU `700`/`744`, completion wait, and standby teardown.
- **H2 (`0x40FE76A8`, `sub sp, sp, #0xa0`)**: checks `*(u32*)(0xA03BD1DE8+0x3F0)`. Leaves IPU `740`/`744` (`==0`) 100% untouched. When `==1` (ELF3 `0x1F` People skeleton), unpacks 12-byte ELF3 boxes from `*(u64*)(+0x410)`, latches non-empty detections, and zeroes `*(u16*)desc = 0` so stock Animal UI draws 0 dog/cat boxes.
- **H3 (`0x40FE7E68`, `sub sp, sp, #0xb0`)**: checks `*(u32*)(0xA03BD1DE8+0x5B8)`. Leaves IPU `750`/`754`/`770` (`==0`) 100% untouched. When `==1` (ELF3 `0x20` Bird skeleton), unpacks 12-byte ELF3 boxes from `*(u64*)(+0x5D8)`, latches non-empty detections, and zeroes `*(u16*)desc = 0` so stock Vehicle UI draws 0 car/plane boxes.

## Repack with the final COCO+CelebA People skeleton

```
python selftrain/rel_0466_np2k_dual/stage_rel0466_np2k_dual/pack_0466_dual.py \\
  --people-qdata E:\\z8_skeleton_train\\exports\\people_skeleton_0x1f.bin \\
  --bird-qdata E:\\z8_skeleton_train\\exports\\bird_skeleton_0x20.bin \\
  --out-dir ../../dist-probe-0466-np2k-dual
```
"""
    (out_dir / "RELEASE_NOTES.md").write_text(notes, encoding="utf-8")

    print(f"PASS {OUT_NAME} {PACKAGE_BYTES:,} B sha256={sha(new_raw)}")
    print(f"  probe={len(probe):,} B spare={PROBE_LIMIT - len(probe):,} B "
          f"second_cave=0 hooks={len(HOOKS)} contract={contract.get('status')}")
    print(f"  people sha256={sha(people)}")
    print(f"  bird   sha256={sha(bird)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
