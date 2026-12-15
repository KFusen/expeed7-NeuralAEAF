#!/usr/bin/env python3
"""Standalone, self-contained Nikon Z 8 Neural AF / Neural PDAF firmware builder.

Works directly inside a clean `git clone` of `KFusen/expeed7-NeuralAEAF` on
Linux / WSL (requires `aarch64-linux-gnu-gcc`, `aarch64-linux-gnu-ld`,
`aarch64-linux-gnu-objdump`, `gcc`, `python3`, `numpy`) and a legally obtained
official Nikon `Z_8_0311.bin`.

Example usage:
    python3 scripts/build_firmware.py \
        --base-fw /path/to/Z_8_0311.bin \
        --profile c513-silent \
        --out-dir ./dist

Available profiles:
    c483         Dual-skeleton NPU (0x1F People + 0x20 Bird, 60 Hz parallel,
                 H20 fast re-acq, 5-7 Hz bird anti-oscillation), 13 hooks,
                 NO Hook #14 PDAF, 0 card writes.
    c484         C 4.83 + Hook #14 read-only 4x4 raw PDAF waveform recorder
                 (Z8NPD00..23.BIN).
    c485         C 4.83 + Hook #14 read-only live 16-window NEON Neural PDAF
                 Shadow Mode (Z8NPDSHD.BIN telemetry).
    c512         C 4.83 + Full Active 16-window NEON Neural PDAF + live
                 multi-lens auto-calibration + mode=2 support mask + D==1
                 full-speed red-box rescue + Z8NPDSHD.BIN (NSH1 v4) telemetry.
    c513-silent  Identical to c512 real-time AF & Active Neural PDAF, with
                 ZERO card writes (z8p_card_emit & Z8NPDSHD.BIN compiled out).
    c523         C 5.23: Z8-NPDNet-v3 multi-lens encoder-truth Neural PDAF +
                 Hook #15 (0x40E0FCA0) 4-zone Viltrox 135/1.8 HyperVCM op=3 servo
                 guard, 15 hooks, Z8NPDSHD.BIN telemetry (05.23.00).
    c523-silent  Identical to c523 with ZERO card writes (05.23.01).
    c524-cap     C 5.24: read-only NPD1 v2 universal multi-lens live-encoder
                 capture (firmware/capture_0524), 14 hooks, no Hook #15
                 (05.24.00).
"""
from __future__ import annotations

import argparse
import binascii
import hashlib
import json
import pathlib
import struct
import subprocess
import sys

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
FW_SRC = REPO_ROOT / "firmware" / "src"
FW_CAP0484 = REPO_ROOT / "firmware" / "capture_0484"
FW_CAP0524 = REPO_ROOT / "firmware" / "capture_0524"
FW_SCRIPTS = REPO_ROOT / "firmware" / "scripts"
Z8_FW_MOD = REPO_ROOT / "research" / "z8_fw_module"
C_ENGINE = REPO_ROOT / "training" / "c_engine_legacy"
sys.path.insert(0, str(FW_SCRIPTS))

from z8prores.package import AUTH_APPEND, OUTER_FIELD, Package, transform  # noqa: E402

EXPECTED_OFFICIAL_SHA = "d67413c2ede6b9ce8887175f20700bd9fbad2a973a4820968c45503d15d80d96"
EG_LEN = 81_807_711
PROBE_VA = 0x40BA0000
PROBE_OFF = PROBE_VA - 0x40160000
PROBE_LIMIT = 131_072  # 128 KiB first cave
LOADER_OFF = 0x01024D8C
LOADER_END = 0x40BE0000
RUNTIME_ID_OFF = 0x014EAA90
TRAILER_ID_OFF = EG_LEN - 11
PUB_OFF = 0x00EB29FC
PEOPLE_OFF = 0x1CAF7E0
BIRD_OFF = 0x1BB0E30

HOOKS_13 = (
    (0x00C9F680, 0x40DFF680, "e00314aa", "b", "z8_probe_result_trampoline"),
    (0x00C556E0, 0x40DB56E0, "ff0302d1", "b", "z8_probe_publish_trampoline"),
    (0x002205BC, 0x403805BC, "fa0f1bf8", "b", "z8_probe_spawn_trampoline"),
    (0x00CAE810, 0x40E0E810, "3f510b71", "b", "z8_probe_static_servo_trampoline"),
    (0x00C9F66C, 0x40DFF66C, "880240b9", "b", "z8_probe_mode_tap_trampoline"),
    (0x00F92F38, 0x410F2F38, "08658352", "b", "z8_probe_cand_tap_trampoline"),
    (0x00CBF854, 0x40E1F854, "e5b8ff97", "b", "z8_probe_r19_vote_trampoline"),
    (0x00C9FC78, 0x40DFFC78, "400f00b9", "b", "z8_probe_r19_err_trampoline"),
    (0x00CAEB30, 0x40E0EB30, "6a010094", "bl", "z8_probe_rev_brake_trampoline"),
    (0x00E876A8, 0x40FE76A8, "ff8302d1", "b", "z8_probe_h2_trampoline"),
    (0x00E87E68, 0x40FE7E68, "ffc302d1", "b", "z8_probe_h3_trampoline"),
    (0x00E8BA20, 0x40FEBA20, "682a40b9", "b", "z8_probe_h1_trampoline"),
    (0x00E8A1E0, 0x40FEA1E0, "04f3ff97", "bl", "z8_probe_s2_trampoline"),
)
HOOK_14 = (0x00CCC1A4, 0x40E2C1A4, "3005fc97", "bl", "z8_probe_npd_trampoline")
HOOK_15 = (0x00CAFCA0, 0x40E0FCA0, "0efdff97", "bl", "z8_probe_servo_op3_trampoline")

PROFILES = {
    "c483": {
        "identity": "04.83.00", "public": "04.83", "eg_name": "eg2070_048300.bi",
        "out_name": "Z_8_0483.bin", "hooks": HOOKS_13, "npd_cap": 0,
        "npd_active": 0, "npd_card_log": 0, "use_cap0484": False,
    },
    "c484": {
        "identity": "04.84.00", "public": "04.84", "eg_name": "eg2070_048400.bi",
        "out_name": "Z_8_0484.bin", "hooks": HOOKS_13 + (HOOK_14,), "npd_cap": 1,
        "npd_active": 0, "npd_card_log": 1, "use_cap0484": True,
    },
    "c485": {
        "identity": "04.85.00", "public": "04.85", "eg_name": "eg2070_048500.bi",
        "out_name": "Z_8_0485.bin", "hooks": HOOKS_13 + (HOOK_14,), "npd_cap": 1,
        "npd_active": 0, "npd_card_log": 1, "use_cap0484": False,
    },
    "c512": {
        "identity": "05.12.00", "public": "05.12", "eg_name": "eg2070_051200.bi",
        "out_name": "Z_8_0512.bin", "hooks": HOOKS_13 + (HOOK_14,), "npd_cap": 1,
        "npd_active": 1, "npd_card_log": 1, "use_cap0484": False,
    },
    "c513-silent": {
        "identity": "05.13.00", "public": "05.13", "eg_name": "eg2070_051300.bi",
        "out_name": "Z_8_0513.bin", "hooks": HOOKS_13 + (HOOK_14,), "npd_cap": 1,
        "npd_active": 1, "npd_card_log": 0, "use_cap0484": False,
    },
    "c523": {
        "identity": "05.23.00", "public": "05.23", "eg_name": "eg2070_052300.bi",
        "out_name": "Z_8_0523.bin", "hooks": HOOKS_13 + (HOOK_14, HOOK_15),
        "npd_cap": 1, "npd_active": 1, "npd_card_log": 1,
        "use_cap0484": False, "use_cap0524": False,
    },
    "c523-silent": {
        "identity": "05.23.01", "public": "05.23", "eg_name": "eg2070_052301.bi",
        "out_name": "Z_8_0523_silent.bin", "hooks": HOOKS_13 + (HOOK_14, HOOK_15),
        "npd_cap": 1, "npd_active": 1, "npd_card_log": 0,
        "use_cap0484": False, "use_cap0524": False,
    },
    "c524-cap": {
        "identity": "05.24.00", "public": "05.24", "eg_name": "eg2070_052400.bi",
        "out_name": "Z_8_0524.bin", "hooks": HOOKS_13 + (HOOK_14,),
        "npd_cap": 1, "npd_active": 0, "npd_card_log": 1,
        "use_cap0484": False, "use_cap0524": True,
    },
}


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def run(cmd: list[str], cwd: pathlib.Path | None = None) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def encode_branch(kind: str, from_va: int, to_va: int) -> bytes:
    delta = to_va - from_va
    if (delta & 3) != 0 or not (-(1 << 27) <= delta < (1 << 27)):
        raise ValueError(f"branch out of range: {from_va:#x} -> {to_va:#x}")
    op = 0x14000000 if kind == "b" else 0x94000000
    return struct.pack("<I", op | ((delta >> 2) & 0x03FFFFFF))


def public_words(version: str) -> bytes:
    raw = version.encode("ascii")
    w0 = 0x52800008 | (((raw[0] | (raw[1] << 8)) & 0xFFFF) << 5)
    w1 = 0x72A00008 | (((raw[2] | (raw[3] << 8)) & 0xFFFF) << 5)
    w2 = 0x52800009 | ((raw[4] & 0xFFFF) << 5)
    return struct.pack("<3I", w0, w1, w2)


def apply_elf3_tables(eg: bytearray) -> None:
    """Apply the byte-verified ELF3 post-processing calibration tables."""
    patches = (
        (0x01A72EE8, struct.pack("<10H", *([240] * 10))),
        (0x01A72EFC, struct.pack("<10H", *([180] * 10))),
        (0x01A72F10, struct.pack("<3f", 0.18, 0.24, 0.70)),
        (0x01A7EA9C, bytes((
            0x00, 0x00, 0x00, 0x01, 0x01, 0x01, 0x00, 0x02,
            0x00, 0x03, 0x00, 0x04, 0x01, 0x05, 0x01, 0x06,
            0x00, 0x07, 0x00, 0x08, 0x01, 0x09, 0x12, 0x09,
        ))),
        (0x01A7EAC8, struct.pack("<8H", 340, 340, 340, 340, 340, 340, 480, 340)),
        (0x01A7EAD8, struct.pack("<8H", *([240] * 8))),
        (0x01A7EAE8, struct.pack("<3f", 0.26, 0.34, 0.70)),
    )
    for off, val in patches:
        eg[off:off + len(val)] = val

    # Exact monotonic linear identity Cv[m] = m / 1000.0f across every row
    cv_row = np.array([m / 1000.0 for m in range(1000)], dtype=np.float32)
    cv_bytes = cv_row.astype("<f4").tobytes()
    for off, nbytes in ((0x01A72F1C, 48_000), (0x01A7EAF4, 128_000)):
        eg[off:off + nbytes] = cv_bytes * (nbytes // len(cv_bytes))


def build_probe(prof: dict, build_dir: pathlib.Path,
                extra_defs: list[str]) -> tuple[bytes, dict[str, int]]:
    build_dir.mkdir(parents=True, exist_ok=True)
    src = FW_SRC
    fw_defs = [
        "-DZ8P_DUAL_STATE=1",
        "-DZ8P_PPL_PROBE_ENABLED=0",
        "-DZ8P_LAND5_ENABLED=0",
        "-DZ8P_CPU_AI_ENABLED=0",
        "-DZ8P_CARD_LOGS_ENABLED=0",
        "-DZ8P_ENABLE_DUMP_WRITES=0u",
        "-DZ8P_NP2K_CARD_LOG_ENABLED=0",
        f"-DZ8P_NPD_CAP_ENABLED={prof['npd_cap']}",
        f"-DZ8P_NPD_ACTIVE_ENABLED={prof['npd_active']}",
        f"-DZ8P_NPD_CARD_LOG_ENABLED={prof['npd_card_log']}",
        "-DZ8P_CARD_SHORT_NAMES=1",
        "-DZ8P_RELEASE_NO_CARD_LOGS=1",
    ] + extra_defs

    # 1. Generate exact z8p_r5_offsets.h via host gcc
    off_bin = build_dir / "offsets_r20_clean"
    run(["gcc", "-I", str(src), "-I", str(Z8_FW_MOD), "-I", str(C_ENGINE),
         str(FW_SCRIPTS / "offsets_r20_clean.c"), "-o", str(off_bin)])
    hdr_txt = subprocess.check_output([str(off_bin), "--header"], text=True)
    (build_dir / "z8p_r5_offsets.h").write_text(hdr_txt, encoding="utf-8")

    # 2. Cross-compile freestanding AArch64 objects (-mgeneral-regs-only)
    cf = [
        "-Os", "-std=c11", "-ffreestanding", "-fno-builtin",
        "-fno-stack-protector", "-fno-asynchronous-unwind-tables",
        "-fno-unwind-tables", "-fno-tree-loop-distribute-patterns",
        "-fno-pie", "-fno-pic", "-fomit-frame-pointer",
        "-mgeneral-regs-only", "-march=armv8-a", "-mstrict-align",
        "-Wall", "-Wextra", "-ffunction-sections", "-fdata-sections",
        "-I", str(build_dir), "-I", str(src),
        "-I", str(Z8_FW_MOD), "-I", str(C_ENGINE),
    ] + fw_defs

    c_files = [
        src / "z8_probe.c", src / "z8_probe_crop.c", src / "z8_probe_af.c",
        src / "z8_probe_l2af.c", src / "z8_probe_b2p.c", src / "z8_probe_r19.c",
        src / "z8_probe_r19_animal.c", src / "z8_probe_r20.c",
        src / "z8_probe_static_af.c", src / "z8_probe_rev.c",
        src / "z8_probe_np2k.c",
    ]
    use_cap0524 = bool(prof.get("use_cap0524", False))
    use_cap = prof["use_cap0484"] or use_cap0524  # standalone read-only capture, no NEON
    if prof["use_cap0484"]:
        (build_dir / "z8_probe_npd.h").write_bytes(
            (FW_CAP0484 / "z8_probe_npd_cap.h").read_bytes())
        c_files.append(FW_CAP0484 / "z8_probe_npd_cap.c")
    elif use_cap0524:
        (build_dir / "z8_probe_npd.h").write_bytes(
            (FW_CAP0524 / "z8_probe_npd.h").read_bytes())
        c_files.append(FW_CAP0524 / "z8_probe_npd.c")
    else:
        c_files.append(src / "z8_probe_npd.c")

    objs: list[pathlib.Path] = []
    for c_src in c_files:
        obj = build_dir / (c_src.stem + ".o")
        extra = []
        if use_cap0524 and c_src.parent == FW_CAP0524:
            # capture_0524 headers take precedence over firmware/src
            extra += ["-I", str(FW_CAP0524)]
            cmd_cf = []
            skip = False
            for i, a in enumerate(cf):
                if skip:
                    skip = False
                    continue
                if a == "-I" and cf[i + 1] == str(src):
                    cmd_cf += ["-I", str(FW_CAP0524), "-I", str(src)]
                    skip = True
                    continue
                cmd_cf.append(a)
            run(["aarch64-linux-gnu-gcc"] + cmd_cf + ["-c", str(c_src), "-o", str(obj)])
            objs.append(obj)
            continue
        if c_src.name == "z8_probe_b2p.c":
            extra += ["-fno-tree-forwprop", "-fno-ipa-modref"]
        run(["aarch64-linux-gnu-gcc"] + cf + extra + ["-c", str(c_src), "-o", str(obj)])
        objs.append(obj)

    if prof["npd_cap"] and not use_cap:
        neon_obj = build_dir / "z8_npd_infer_neon.o"
        ncf = [
            "-O2", "-std=c11", "-ffreestanding", "-fno-builtin",
            "-fno-stack-protector", "-fno-asynchronous-unwind-tables",
            "-fno-unwind-tables", "-fno-tree-loop-distribute-patterns",
            "-fno-pie", "-fno-pic", "-fomit-frame-pointer",
            "-march=armv8-a+simd", "-mstrict-align", "-Wall", "-Wextra",
            "-ffunction-sections", "-fdata-sections",
            "-I", str(src), "-I", str(build_dir),
        ] + fw_defs
        run(["aarch64-linux-gnu-gcc"] + ncf + [
            "-c", str(src / "z8_npd_infer_neon.c"), "-o", str(neon_obj)
        ])
        objs.append(neon_obj)

    hooks_obj = build_dir / "z8_probe_hooks.o"
    run(["aarch64-linux-gnu-gcc", "-I", str(build_dir), "-I", str(src)] +
        fw_defs + ["-c", str(src / "z8_probe_hooks.S"), "-o", str(hooks_obj)])
    objs.append(hooks_obj)

    # 3. Relocatable GC-sections combine + checked link at 0x40BA0000
    undefs = [
        "-u", "z8_probe_entry",
        "-u", "z8_probe_result_trampoline",
        "-u", "z8_probe_publish_trampoline",
        "-u", "z8_probe_spawn_trampoline",
        "-u", "z8_probe_static_servo_trampoline",
        "-u", "z8_probe_rev_brake_trampoline",
        "-u", "z8_probe_mode_tap_trampoline",
        "-u", "z8_probe_cand_tap_trampoline",
        "-u", "z8_probe_r19_vote_trampoline",
        "-u", "z8_probe_r19_err_trampoline",
        "-u", "z8_probe_h1_trampoline",
        "-u", "z8_probe_h2_trampoline",
        "-u", "z8_probe_h3_trampoline",
        "-u", "z8_probe_s2_trampoline",
    ]
    if prof["npd_cap"]:
        undefs += ["-u", "z8_probe_npd_trampoline"]
        if not use_cap:
            undefs += [
                "-u", "z8_npd_infer_q7_neon",
                "-u", "z8_npd_normalize_window_into",
                "-u", "z8_npd_nikon_linearize",
            ]
    if HOOK_15 in prof["hooks"]:
        undefs += ["-u", "z8_probe_servo_op3_trampoline"]

    combined = build_dir / "z8_probe_combined.o"
    run(["aarch64-linux-gnu-ld", "-r", "--gc-sections"] + undefs +
        ["-o", str(combined)] + [str(o) for o in objs])

    probe_bin = build_dir / "z8_probe_linked.bin"
    link_json = build_dir / "z8_probe_link.json"
    run([sys.executable, str(src / "stage4b_link.py"), str(combined),
         "--bin", str(probe_bin), "--json", str(link_json),
         "--limit", "0x40BC0000"])

    raw_probe = probe_bin.read_bytes()
    if len(raw_probe) > PROBE_LIMIT:
        raise RuntimeError(f"probe {len(raw_probe)} B exceeds 128 KiB limit {PROBE_LIMIT}")

    link_meta = json.loads(link_json.read_text(encoding="utf-8"))
    syms = {k: int(v["va"], 16) if isinstance(v, dict) else int(v, 0)
            for k, v in link_meta["symbols"].items()}
    return raw_probe, syms


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-fw", required=True, help="Path to official Nikon Z_8_0311.bin")
    ap.add_argument("--profile", required=True, choices=sorted(PROFILES.keys()))
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "dist"))
    ap.add_argument("--define", action="append", default=[],
                    help="Extra -D macro override (e.g. Z8P_NPD_CARD_LOG_ENABLED=0)")
    args = ap.parse_args()

    prof = PROFILES[args.profile]
    base_fw = pathlib.Path(args.base_fw).resolve()
    out_dir = pathlib.Path(args.out_dir).resolve()
    build_dir = out_dir / f"build_{args.profile}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verify official Z_8_0311.bin
    official_raw = base_fw.read_bytes()
    if sha(official_raw) != EXPECTED_OFFICIAL_SHA:
        raise RuntimeError(
            f"Unexpected Z_8_0311.bin SHA-256: {sha(official_raw)} "
            f"(expected {EXPECTED_OFFICIAL_SHA})"
        )

    # 2. Assemble bit-exact 0x1F People & 0x20 Bird skeleton qdata from pure .npz weights
    skel_dir = build_dir / "skeletons"
    run([sys.executable, str(REPO_ROOT / "npu_compiler" / "skeleton_weights.py"),
         "assemble", "--base-fw", str(base_fw), "--out-dir", str(skel_dir)])
    people_qdata = (skel_dir / "people_skeleton_0x1f.bin").read_bytes()
    bird_qdata = (skel_dir / "bird_skeleton_0x20.bin").read_bytes()

    # 3. Compile & link probe
    extra_defs = [f"-D{d}" for d in args.define]
    probe, syms = build_probe(prof, build_dir, extra_defs)
    print(f"Probe linked: {len(probe):,} B / {PROBE_LIMIT:,} B "
          f"(spare {PROBE_LIMIT - len(probe):,} B)")

    # 4. Patch official EG payload cleanly
    pkg = Package(official_raw)
    eg = bytearray(pkg.eg)

    if any(eg[PROBE_OFF:PROBE_OFF + PROBE_LIMIT]):
        raise RuntimeError("First 128 KiB cave is not zero in base image")
    eg[PROBE_OFF:PROBE_OFF + len(probe)] = probe

    eg[PEOPLE_OFF:PEOPLE_OFF + len(people_qdata)] = people_qdata
    eg[BIRD_OFF:BIRD_OFF + len(bird_qdata)] = bird_qdata

    apply_elf3_tables(eg)

    for off, va, stock_hex, kind, sym in prof["hooks"]:
        if eg[off:off + 4].hex() != stock_hex:
            raise RuntimeError(f"Stock bytes mismatch at {va:#x}: {eg[off:off+4].hex()} != {stock_hex}")
        if sym not in syms:
            raise RuntimeError(f"Missing trampoline symbol: {sym}")
        eg[off:off + 4] = encode_branch(kind, va, syms[sym])

    # Extend loader range to cover 0x40BA0000..0x40BE0000 cave
    struct.pack_into("<I", eg, LOADER_OFF, LOADER_END)

    # Stamp firmware identity (runtime + trailer) & public display version
    id_bytes = prof["identity"].encode("ascii")
    eg[RUNTIME_ID_OFF:RUNTIME_ID_OFF + 8] = id_bytes
    eg[TRAILER_ID_OFF:TRAILER_ID_OFF + 8] = id_bytes
    eg[PUB_OFF:PUB_OFF + 12] = public_words(prof["public"])

    # Recompute trailing EG CRC-16/XMODEM
    eg[-2:] = b"\x00\x00"
    eg_crc = binascii.crc_hqx(bytes(eg[:-2]), 0)
    struct.pack_into(">H", eg, EG_LEN - 2, eg_crc)
    if binascii.crc_hqx(bytes(eg), 0) != 0:
        raise RuntimeError("EG CRC16 verification failed")

    # Repack outer Nikon Z 8 firmware package with approved release EG name
    eg_name = prof["eg_name"]
    temp_eg_name = eg_name[:-5] + "r0.bi"
    new_raw, checked = pkg.replace_eg(bytes(eg), temp_eg_name)
    if checked.eg != bytes(eg):
        raise RuntimeError("repack EG round-trip mismatch")
    body = bytearray(transform(new_raw[32:], pkg.tables))
    body[112:128] = eg_name.encode("ascii").ljust(16, b"\x00")
    body[-16:-14] = binascii.crc_hqx(bytes(body[:-16]), 0).to_bytes(2, "big")
    if binascii.crc_hqx(bytes(body), 0) != 0:
        raise RuntimeError("package body CRC16 verification failed")
    out_raw = (hashlib.sha1(bytes(body) + AUTH_APPEND).digest() +
               OUTER_FIELD + transform(bytes(body), pkg.tables))

    out_path = out_dir / prof["out_name"]
    out_path.write_bytes(out_raw)
    print(f"PASS {out_path} ({len(out_raw):,} B) sha256={sha(out_raw)}")


if __name__ == "__main__":
    main()
