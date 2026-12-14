#!/usr/bin/env python3
"""Decode Z8 ``Z8BR_BOOT.BIN`` and ``Z8BR_DUMP.BIN`` (schema v2 and v3).

The boot container keeps its 0x80-byte header.  Stage 5A-2 grows the v3 dump
header to 0x88 so it can carry both ``last_result_ptr`` and
``last_state_ptr``; the decoder also still accepts the original 0x80-byte v3
dump header (and the v2 dump) for backward compatibility.  All fields are
little-endian with a trailing IEEE CRC32 over everything before it.  This
decoder verifies
magic/version/size/CRC, decodes the 2.52M Slim benchmark (the 5.70M record is
kept as an all-zero disabled record), the IPU raw pointers/previews, the six
AF/UI result slots, D, pre_D and R (UI boxes), and emits JSON plus Markdown.

Version 2 (``real_z8_capture_01``) and version 3 (Stage 5A-1) are both
supported.  Version 3 adds:

* ``MIDR_EL1`` / ``ID_AA64ISAR0_EL1`` / ``ID_AA64PFR0_EL1`` / ``SCTLR_EL1``
  in the boot container, decoded here into implementer, part number,
  ``sdot_supported`` (``DP >= 1``), FP/AdvSIMD, SVE and the SCTLR_EL1.A bit;
* one un-timed warm-up plus 10 timed ``cntvct_el0`` runs (min/median/avg/max);
* the live bird-box capture counters and the nonzero byte map of the captured
  ``result`` frame.

No third-party dependency: binascii.crc32 is the same IEEE 802.3 CRC32 as
z8p_crc32() in z8_probe.c.
"""
from __future__ import annotations

import argparse
import binascii
import hashlib
import json
import pathlib
import struct
import sys

BOOT_MAGIC = b"Z8BRBOOT"
DUMP_MAGIC = b"Z8BRDUMP"
BOOT_HEADER = 0x80
DUMP_HEADER = 0x88          # Stage 5A-2 (last_result_ptr + last_state_ptr)
DUMP_HEADER_LEGACY = 0x80    # original v2/v3 dump header
SLOT_BYTES = 0xE00
RING_SLOTS = 6
RESULT_BYTES = 0x710
D_BYTES = 0x300
R_BYTES = 0x3C4
SNAP_RESULT_OFF = 0x10
SNAP_D_OFF = 0x720
SNAP_PRE_D_OFF = 0xA20
SNAP_R_OFF = 0xA28

# Per-container-version boot layouts.
LAYOUTS = {
    2: {"cpu_off": None, "bench_off": 0x80, "bench_bytes": 0x50,
        "ticks": 5, "preview_off": 0x120, "total": 0x320,
        "dump_live_off": None, "dump_header": DUMP_HEADER_LEGACY},
    3: {"cpu_off": 0x68, "bench_off": 0x88, "bench_bytes": 0x78,
        "ticks": 10, "preview_off": 0x178, "total": 0x378,
        "dump_live_off": 0x70, "dump_header": DUMP_HEADER},
}
SCHEMAS = {2: "z8br-dump/v1", 3: "z8br-dump/v2"}

EXPECTED = {
    "model_570": {"bytes": 0, "crc": 0x3F39DBA3, "macs": 0,
                  "params": 0, "disabled": True},
    "model_slim": {"bytes": 41096, "crc": 0x084F2EA9, "macs": 2519712,
                   "params": 33394, "disabled": False},
}

IMPLEMENTERS = {
    0x41: "ARM", 0x42: "Broadcom", 0x43: "Cavium", 0x44: "DEC",
    0x46: "Fujitsu", 0x48: "HiSilicon", 0x49: "Infineon",
    0x4D: "Motorola/Freescale", 0x4E: "NVIDIA", 0x50: "APM",
    0x51: "Qualcomm", 0x53: "Samsung", 0x56: "Marvell", 0x61: "Apple",
    0x69: "Intel", 0xC0: "Ampere",
}

ARM_PARTS = {
    0xD03: "Cortex-A53", 0xD04: "Cortex-A35", 0xD05: "Cortex-A55",
    0xD06: "Cortex-A65", 0xD07: "Cortex-A57", 0xD08: "Cortex-A72",
    0xD09: "Cortex-A73", 0xD0A: "Cortex-A75", 0xD0B: "Cortex-A76",
    0xD0C: "Neoverse-N1", 0xD0D: "Cortex-A77", 0xD0E: "Cortex-A76AE",
    0xD13: "Cortex-A65AE", 0xD15: "Cortex-A78", 0xD16: "Cortex-A55AE",
    0xD1B: "Cortex-A78C", 0xD40: "Neoverse-V1", 0xD41: "Cortex-A78C",
    0xD44: "Cortex-X1", 0xD46: "Cortex-A510", 0xD48: "Cortex-X2",
    0xD49: "Neoverse-N2", 0xD4A: "Neoverse-E1", 0xD4B: "Cortex-A78AE",
    0xD4C: "Cortex-X1C", 0xD4D: "Cortex-A715", 0xD4E: "Cortex-X3",
    0xD80: "Cortex-A520", 0xD81: "Cortex-A720", 0xD82: "Cortex-X4",
}

# ID_AA64ISAR0_EL1 nibble fields that matter for kernel selection.
ISAR0_FIELDS = [
    ("AES", 4), ("SHA1", 8), ("SHA2", 12), ("CRC32", 16), ("Atomic", 20),
    ("RDM", 28), ("SHA3", 32), ("SM3", 36), ("SM4", 40), ("DP", 44),
    ("FHM", 48), ("TS", 52), ("I8MM", 56), ("LSE", 60),
]


def crc32(data: bytes) -> int:
    return binascii.crc32(data) & 0xFFFFFFFF


def u16(b: bytes, off: int) -> int:
    return struct.unpack_from("<H", b, off)[0]


def u32(b: bytes, off: int) -> int:
    return struct.unpack_from("<I", b, off)[0]


def s32(b: bytes, off: int) -> int:
    return struct.unpack_from("<i", b, off)[0]


def u64(b: bytes, off: int) -> int:
    return struct.unpack_from("<Q", b, off)[0]


def hx(value: int, width: int = 0) -> str:
    return f"0x{value:0{width}X}" if width else f"0x{value:X}"


def read_container(path: pathlib.Path, magic: bytes) -> tuple[bytes, dict]:
    data = path.read_bytes()
    if len(data) < BOOT_HEADER + 4:
        raise ValueError(f"{path}: too short ({len(data)} bytes)")
    if data[:8] != magic:
        raise ValueError(f"{path}: bad magic {data[:8]!r}, expected {magic!r}")
    version = u32(data, 0x08)
    header = u32(data, 0x0C)
    total = u32(data, 0x10)
    if version not in LAYOUTS:
        raise ValueError(f"{path}: version {version}, expected one of "
                         f"{sorted(LAYOUTS)}")
    allowed = ({BOOT_HEADER} if magic == BOOT_MAGIC else
               {DUMP_HEADER, DUMP_HEADER_LEGACY})
    if header not in allowed:
        raise ValueError(f"{path}: header size {header:#x}, expected one of "
                         f"{sorted(hex(h) for h in allowed)}")
    if total < header or total + 4 > len(data):
        raise ValueError(f"{path}: total {total} outside {len(data)} bytes")
    if len(data) != total + 4:
        raise ValueError(f"{path}: trailing bytes ({len(data)} != {total + 4})")
    stored = u32(data, total)
    actual = crc32(data[:total])
    info = {
        "path": str(path),
        "bytes": len(data),
        "magic": magic.decode("ascii"),
        "version": version,
        "header_bytes": header,
        "total_bytes": total,
        "crc32": hx(stored, 8),
        "computed_crc32": hx(actual, 8),
        "crc_ok": stored == actual,
        "sha256": hashlib.sha256(data).hexdigest(),
    }
    if stored != actual:
        raise ValueError(f"{path}: CRC32 {stored:#010x} != {actual:#010x}")
    return data, info


# ----------------------------------------------------------------------
# CPU ISA decoding
# ----------------------------------------------------------------------
def decode_midr(midr: int) -> dict:
    implementer = (midr >> 24) & 0xFF
    variant = (midr >> 20) & 0xF
    arch = (midr >> 16) & 0xF
    part = (midr >> 4) & 0xFFF
    revision = midr & 0xF
    if implementer == 0x41:
        part_name = ARM_PARTS.get(part, f"ARM part 0x{part:03X}")
    else:
        part_name = f"part 0x{part:03X}"
    return {
        "raw": hx(midr, 16),
        "implementer": hx(implementer, 2),
        "implementer_name": IMPLEMENTERS.get(implementer,
                                             f"unknown 0x{implementer:02X}"),
        "variant": hx(variant),
        "architecture": hx(arch),
        "part_number": hx(part, 3),
        "part_name": part_name,
        "revision": hx(revision),
    }


def decode_isar0(isar0: int) -> dict:
    fields = {name: (isar0 >> shift) & 0xF for name, shift in ISAR0_FIELDS}
    dp = fields["DP"]
    return {
        "raw": hx(isar0, 16),
        "fields": {k: hx(v) for k, v in fields.items()},
        "dp": dp,
        "sdot_supported": dp >= 1,
        "dotprod_note": ("FEAT_DotProd present: sdot/udot usable on a future "
                         "kernel build" if dp >= 1 else
                         "FEAT_DotProd absent: the shipped kernel stays on "
                         "ARMv8.0 smlal/sadalp integer NEON"),
        "i8mm_supported": fields["I8MM"] >= 1,
        "lse_supported": fields["LSE"] >= 1,
    }


def decode_pfr0(pfr0: int) -> dict:
    return {
        "raw": hx(pfr0, 16),
        "el0_fp_advsimd": (pfr0 >> 0) & 0xF,
        "el1_fp_advsimd": (pfr0 >> 4) & 0xF,
        "el2_fp_advsimd": (pfr0 >> 8) & 0xF,
        "el3_fp_advsimd": (pfr0 >> 12) & 0xF,
        "el0_sve": (pfr0 >> 16) & 0xF,
        "el1_sve": (pfr0 >> 20) & 0xF,
        "fp_advsimd_supported": ((pfr0 >> 0) & 0xF) != 0xF,
        "sve_supported": ((pfr0 >> 16) & 0xF) not in (0x0, 0xF),
    }


def decode_sctlr(sctlr: int) -> dict:
    return {
        "raw": hx(sctlr, 16),
        "a_bit": (sctlr >> 1) & 1,
        "unaligned_access_ok": ((sctlr >> 1) & 1) == 0,
        "note": ("SCTLR_EL1.A == 0: unaligned LDR Q (vld1q_*) is legal, which "
                 "is the precondition of the NEON kernel"
                 if ((sctlr >> 1) & 1) == 0 else
                 "SCTLR_EL1.A == 1: alignment checking is on; the NEON "
                 "kernel's unaligned loads would fault"),
    }


def decode_boot_flags(flags: int) -> dict:
    return {
        "raw": hx(flags, 8),
        "integer_neon_engine": bool(flags & 1),
        "sdot": bool(flags & 2),
        "fp_advsimd": bool(flags & 4),
        "sve": bool(flags & 8),
        "sctlr_a_clear": bool(flags & 16),
        "scalar_fallback": bool(flags & 32),
    }


def parse_ipu(b: bytes, base: int) -> dict:
    """IPU block at dump+0x48 (dump) with previews at +0x38 from that base."""
    p120 = u64(b, base + 0x00)
    p1a0 = u64(b, base + 0x08)
    ipu_1a8 = u64(b, base + 0x10)
    ipu_2c8 = u64(b, base + 0x18)
    valid0 = u32(b, base + 0x20)
    valid1 = u32(b, base + 0x24)
    prev0 = b[base + 0x38:base + 0x38 + 256]
    prev1 = b[base + 0x138:base + 0x138 + 256]
    return {
        "ipu_120_ptr": hx(p120),
        "ipu_1a0_ptr": hx(p1a0),
        "ipu_1a8": hx(ipu_1a8),
        "ipu_2c8": hx(ipu_2c8),
        "preview_valid": [valid0, valid1],
        "ipu_120_preview_sha256": hashlib.sha256(prev0).hexdigest(),
        "ipu_1a0_preview_sha256": hashlib.sha256(prev1).hexdigest(),
        "ipu_120_preview_hex": prev0[:64].hex(),
        "ipu_1a0_preview_hex": prev1[:64].hex(),
        "pointer_in_af_window": [0xA00000000 <= p120 < 0xA40000000,
                                 0xA00000000 <= p1a0 < 0xA40000000],
    }


def parse_bench(b: bytes, off: int, cntfrq: int, name: str, nticks: int) -> dict:
    runs = u32(b, off + 0x04)
    ticks = [u64(b, off + 0x28 + 8 * i) for i in range(nticks)]
    rec = {
        "name": name,
        "bytes": u32(b, off + 0x00),
        "runs": runs,
        "crc32": hx(u32(b, off + 0x08), 8),
        "expected_crc32": hx(u32(b, off + 0x0C), 8),
        "ok": u32(b, off + 0x10),
        "parity": bool(u32(b, off + 0x14)),
        "has_bird_logit": u32(b, off + 0x18),
        "eye_x_q8": s32(b, off + 0x1C),
        "eye_y_q8": s32(b, off + 0x20),
        "warmup_ok": u32(b, off + 0x24),
        "ticks": ticks,
        "tick_slots": nticks,
    }
    exp = EXPECTED[name]
    rec["bytes_expected"] = exp["bytes"]
    rec["macs"] = exp["macs"]
    rec["params"] = exp["params"]
    rec["disabled"] = bool(runs == 0)
    if rec["disabled"]:
        rec["parity"] = False
        rec["crc_matches_expected"] = rec["bytes"] == 0 and u32(b, off + 0x08) == 0
    else:
        rec["crc_matches_expected"] = u32(b, off + 0x08) == exp["crc"]
    used = ticks[:runs] if runs else []
    total_ticks = sum(used)
    if cntfrq and total_ticks and not rec["disabled"]:
        ms = [t * 1000.0 / cntfrq for t in used]
        ordered = sorted(used)
        n = len(ordered)
        median = (ordered[n // 2] if n % 2 else
                  (ordered[n // 2 - 1] + ordered[n // 2]) / 2.0)
        rec["ms_per_crop"] = [round(m, 3) for m in ms]
        rec["ms_avg"] = round(total_ticks * 1000.0 / (cntfrq * max(runs, 1)), 3)
        rec["ms_min"] = round(min(used) * 1000.0 / cntfrq, 3)
        rec["ms_max"] = round(max(used) * 1000.0 / cntfrq, 3)
        rec["ms_median"] = round(median * 1000.0 / cntfrq, 3)
        rec["fps"] = round(runs * cntfrq / total_ticks, 3)
        rec["ticks_all_runs_used"] = len(used) == runs
    else:
        rec["ms_per_crop"] = []
        rec["ms_avg"] = rec["ms_min"] = rec["ms_max"] = 0.0
        rec["ms_median"] = 0.0
        rec["fps"] = 0.0
    rec["ticks_all_present"] = all(t != 0 for t in used) if used else False
    return rec


def parse_boot(path: pathlib.Path) -> dict:
    b, info = read_container(path, BOOT_MAGIC)
    lay = LAYOUTS[info["version"]]
    if info["total_bytes"] != lay["total"]:
        raise ValueError(f"{path}: boot total {info['total_bytes']} != "
                         f"{lay['total']:#x} (v{info['version']})")
    cntfrq = u32(b, 0x20)
    boot = {
        **info,
        "schema": SCHEMAS[info["version"]],
        "counter_cv": u64(b, 0x18),
        "flags": u32(b, 0x14),
        "cntfrq": cntfrq,
        "current_el": u32(b, 0x24),
        "cpacr_el1": hx(u64(b, 0x28)),
        "mpidr_el1": hx(u64(b, 0x30)),
        "task_registry": hx(u64(b, 0x38)),
        "boot_flags": decode_boot_flags(u32(b, 0x14)),
        "ipu": {
            "ipu_1a8": hx(u64(b, 0x40)),
            "ipu_2c8": hx(u64(b, 0x48)),
            "ipu_120_ptr": hx(u64(b, 0x50)),
            "ipu_1a0_ptr": hx(u64(b, 0x58)),
            "preview_valid": [u32(b, 0x60), u32(b, 0x64)],
            "ipu_120_preview_hex": b[lay["preview_off"]:lay["preview_off"] + 64].hex(),
            "ipu_1a0_preview_hex": b[lay["preview_off"] + 256:lay["preview_off"] + 320].hex(),
            "ipu_120_preview_sha256": hashlib.sha256(
                b[lay["preview_off"]:lay["preview_off"] + 256]).hexdigest(),
            "ipu_1a0_preview_sha256": hashlib.sha256(
                b[lay["preview_off"] + 256:lay["preview_off"] + 512]).hexdigest(),
        },
        "bench": {
            "model_570": parse_bench(b, lay["bench_off"], cntfrq, "model_570",
                                     lay["ticks"]),
            "model_slim": parse_bench(b, lay["bench_off"] + lay["bench_bytes"],
                                      cntfrq, "model_slim", lay["ticks"]),
        },
    }
    if lay["cpu_off"] is not None:
        midr = u64(b, lay["cpu_off"] + 0x00)
        isar0 = u64(b, lay["cpu_off"] + 0x08)
        pfr0 = u64(b, lay["cpu_off"] + 0x10)
        sctlr = u64(b, lay["cpu_off"] + 0x18)
        boot["cpu"] = {
            "midr_el1": decode_midr(midr),
            "id_aa64isar0_el1": decode_isar0(isar0),
            "id_aa64pfr0_el1": decode_pfr0(pfr0),
            "sctlr_el1": decode_sctlr(sctlr),
        }
    else:
        boot["cpu"] = None
    return boot


def decode_result(result: bytes) -> list[dict]:
    slots = []
    for slot in range(1, 7):
        base = 0x110 + 0x100 * (slot - 1)
        raw = result[base:base + 0x100]
        cls = u32(result, base + 0x14)
        slots.append({
            "slot": slot,
            "offset": hx(base),
            "active": result[base + 8],
            "class": cls,
            "class_is_bird_hook": cls == 6,
            "crc32": hx(crc32(raw), 8),
            "nonzero_bytes": sum(1 for x in raw if x),
            "head_hex": raw[:32].hex(),
        })
    return slots


def decode_result_nonzero(result: bytes, gap: int = 16,
                          max_regions: int = 48) -> dict:
    """Nonzero byte map of the whole 0x710-byte result frame.

    Contiguous runs separated by fewer than ``gap`` zero bytes are merged so
    the report shows the packed slot records rather than one row per byte.
    """
    runs = []
    start = None
    last = None
    for i, x in enumerate(result):
        if x:
            if start is None:
                start = i
            elif last is not None and i - last > gap:
                runs.append((start, last))
                start = i
            last = i
    if start is not None:
        runs.append((start, last))
    regions = [{"start": hx(a, 3), "end": hx(b + 1, 3),
                "start_off": a, "bytes": b - a + 1,
                "hash": hashlib.sha256(result[a:b + 1]).hexdigest()[:16]}
               for a, b in runs]
    return {
        "total_bytes": len(result),
        "nonzero_bytes": sum(1 for x in result if x),
        "first_nonzero": (hx(result.index(next(x for x in result if x)), 3)
                          if any(result) else None),
        "region_count": len(regions),
        "regions": regions[:max_regions],
        "truncated": len(regions) > max_regions,
    }


def decode_d(d: bytes) -> dict:
    records = []
    for rec in range(3):
        off = rec * 0x100
        raw = d[off:off + 0x100]
        records.append({
            "record": rec,
            "offset": hx(off),
            "u32": [hx(u32(d, off + 4 * i), 8) for i in range(16)],
            "u16": [hx(u16(d, off + 2 * i), 4) for i in range(32)],
            "stage3d_fields": {
                "+0x40": hx(u32(d, off + 0x40), 8),
                "+0x44": hx(u32(d, off + 0x44), 8),
                "+0x4C": hx(u32(d, off + 0x4C), 8),
            },
            "crc32": hx(crc32(raw), 8),
            "hex": raw.hex(),
        })
    return {
        "base": "0xA03757080",
        "bytes": len(d),
        "records": records,
        "note": "3 x 0x100 records; exact D field semantics remain NEEDS_REAL_CAMERA_CHECK",
    }


def decode_pre_d(p: bytes) -> dict:
    return {
        "base": "0xA03757078",
        "u32": [hx(u32(p, 0), 8), hx(u32(p, 4), 8)],
        "u16": [hx(u16(p, 0), 4), hx(u16(p, 2), 4), hx(u16(p, 4), 4), hx(u16(p, 6), 4)],
        "hex": p.hex(),
        "note": "0x40DB55C4 packs four u16 into R-8 (stage3d publish map)",
    }


def decode_r(r: bytes) -> dict:
    count = u32(r, 0x324)
    count = min(count, 60)
    items = []
    for i in range(count):
        off = 0x24 + 12 * i
        items.append({
            "index": i,
            "offset": hx(off),
            "u32": [hx(u32(r, off + 4 * k), 8) for k in range(3)],
            "u16": [hx(u16(r, off + 2 * k), 4) for k in range(6)],
        })
    slots_b = []
    for i in range(8):
        off = 0x340 + 12 * i
        slots_b.append({
            "index": i,
            "offset": hx(off),
            "active": r[0x3A4 + i],
            "u32": [hx(u32(r, off + 4 * k), 8) for k in range(3)],
        })
    return {
        "base": "0xA03227884",
        "bytes": len(r),
        "header_u32": {
            f"+0x{off:02X}": hx(u32(r, off), 8)
            for off in (0x00, 0x04, 0x08, 0x0C, 0x10, 0x14, 0x18, 0x1C,
                        0x324, 0x3C0)
        },
        "list_a_count": count,
        "list_a_nonempty": count > 0,
        "list_a": items,
        "list_b": slots_b,
        "active_flags": list(r[0x3A4:0x3AC]),
        "note": "R layout from stage3d_publish_map.json; u16 split NEEDS_QEMU",
    }


def parse_dump(path: pathlib.Path) -> dict:
    b, info = read_container(path, DUMP_MAGIC)
    lay = LAYOUTS[info["version"]]
    count = u32(b, 0x18)
    head = u32(b, 0x1C)
    if count > RING_SLOTS:
        raise ValueError(f"{path}: ring_count {count} > {RING_SLOTS}")
    header = info["header_bytes"]
    slot_off = header + 0x200          # two 256-byte IPU previews
    expected_total = slot_off + count * SLOT_BYTES
    if info["total_bytes"] != expected_total:
        raise ValueError(f"{path}: total {info['total_bytes']} != {expected_total}")
    ipu = parse_ipu(b, 0x48)
    ring = []
    latest = None
    nonempty_slots = 0
    for i in range(count):
        off = slot_off + i * SLOT_BYTES
        slot = (head + RING_SLOTS - i) % RING_SLOTS
        result = b[off + SNAP_RESULT_OFF:off + SNAP_RESULT_OFF + RESULT_BYTES]
        d = b[off + SNAP_D_OFF:off + SNAP_D_OFF + D_BYTES]
        pre_d = b[off + SNAP_PRE_D_OFF:off + SNAP_PRE_D_OFF + 8]
        r = b[off + SNAP_R_OFF:off + SNAP_R_OFF + R_BYTES]
        rcount = min(u32(r, 0x324), 60)
        if rcount > 0:
            nonempty_slots += 1
        rec = {
            "slot": slot,
            "seq": u32(b, off + 0x00),
            "mode": u32(b, off + 0x04),
            "cv": u64(b, off + 0x08),
            "r_list_a_count": rcount,
            "has_real_boxes": rcount > 0,
            "result_crc32": hx(crc32(result), 8),
            "d_crc32": hx(crc32(d), 8),
            "r_crc32": hx(crc32(r), 8),
        }
        ring.append(rec)
        if i == 0:
            latest = {
                **rec,
                "result_slots": decode_result(result),
                "result_nonzero": decode_result_nonzero(result),
                "d": decode_d(d),
                "pre_d": decode_pre_d(pre_d),
                "r": decode_r(r),
            }
    dump = {
        **info,
        "schema": SCHEMAS[info["version"]],
        "dump_no": u32(b, 0x14),
        "ring_count": count,
        "ring_head": head,
        "cv": u64(b, 0x20),
        "bird_slot_hits": u64(b, 0x28),
        "ui_det_hits": u64(b, 0x30),
        "result_calls": u64(b, 0x38),
        "publish_calls": u64(b, 0x40),
        "nonempty_ring_slots": nonempty_slots,
        "all_slots_have_real_boxes": count > 0 and nonempty_slots == count,
        "live_capture": ({
            "result_live_hits": u64(b, lay["dump_live_off"]),
            "last_result_ptr": hx(u64(b, lay["dump_live_off"] + 8)),
            "last_result_ptr_is_0x40DFF680":
                u64(b, lay["dump_live_off"] + 8) == 0x40DFF680,
            "last_state_ptr": (hx(u64(b, lay["dump_live_off"] + 16))
                               if header >= 0x88 else None),
        } if lay["dump_live_off"] is not None else None),
        "ipu": ipu,
        "ring": ring,
        "latest": latest,
    }
    return dump


# ----------------------------------------------------------------------
# Markdown
# ----------------------------------------------------------------------
CPU_ROWS = """
## CPU ISA identification (`MIDR_EL1` / `ID_AA64ISAR0_EL1` / `ID_AA64PFR0_EL1`)

| register | value | decode |
|---|---|---|
"""


def cpu_markdown(boot: dict) -> list[str]:
    cpu = boot.get("cpu")
    if cpu is None:
        return ["## CPU ISA identification", "",
                "Container version 2 carries no ISA registers; re-flash a v3 "
                "probe to capture `MIDR_EL1` / `ID_AA64ISAR0_EL1` / "
                "`ID_AA64PFR0_EL1` / `SCTLR_EL1`.", ""]
    midr = cpu["midr_el1"]
    isar = cpu["id_aa64isar0_el1"]
    pfr = cpu["id_aa64pfr0_el1"]
    sctlr = cpu["sctlr_el1"]
    flag = boot["boot_flags"]
    return [
        "## CPU ISA identification",
        "",
        "| register | value | decode |",
        "|---|---|---|",
        f"| `MIDR_EL1` | `{midr['raw']}` | implementer `{midr['implementer']}` "
        f"({midr['implementer_name']}), part `{midr['part_number']}` "
        f"**{midr['part_name']}**, variant `{midr['variant']}`, "
        f"revision `{midr['revision']}` |",
        f"| `ID_AA64ISAR0_EL1` | `{isar['raw']}` | DP=`{isar['fields']['DP']}` "
        f"-> **sdot_supported = {isar['sdot_supported']}**; I8MM=`"
        f"{isar['fields']['I8MM']}`; LSE=`{isar['fields']['LSE']}` |",
        f"| `ID_AA64PFR0_EL1` | `{pfr['raw']}` | EL0 FP/AdvSIMD=`"
        f"{pfr['el0_fp_advsimd']}`; EL0 SVE=`{pfr['el0_sve']}` "
        f"-> fp_advsimd={pfr['fp_advsimd_supported']}, "
        f"sve={pfr['sve_supported']} |",
        f"| `SCTLR_EL1` | `{sctlr['raw']}` | A bit = `{sctlr['a_bit']}` "
        f"-> unaligned LDR Q legal = **{sctlr['unaligned_access_ok']}** |",
        "",
        f"- boot flags `{flag['raw']}`: integer NEON engine "
        f"{flag['integer_neon_engine']}, sdot {flag['sdot']}, "
        f"FP/AdvSIMD {flag['fp_advsimd']}, SVE {flag['sve']}, "
        f"SCTLR.A clear {flag['sctlr_a_clear']}",
        f"- {isar['dotprod_note']}",
        f"- {sctlr['note']}",
        "",
    ]


def bench_table_markdown(boot: dict) -> list[str]:
    bslim = boot["bench"]["model_slim"]
    return [
        "| model | bytes | MACs | runs/ok | warm-up | CRC32 | expected | parity | "
        "bird logit | eye Q8 | min ms | median ms | avg ms | max ms | FPS |",
        "|---|---:|---:|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|",
        f"| 2.52M Slim | {bslim['bytes']} | {bslim['macs']} | "
        f"{bslim['ok']}/{bslim['runs']} | {bool(bslim['warmup_ok'])} | "
        f"`{bslim['crc32']}` | `{bslim['expected_crc32']}` | {bslim['parity']} | "
        f"{bslim['has_bird_logit']} | {bslim['eye_x_q8']}/{bslim['eye_y_q8']} | "
        f"{bslim['ms_min']} | {bslim['ms_median']} | {bslim['ms_avg']} | "
        f"{bslim['ms_max']} | {bslim['fps']} |",
    ]


def build_markdown(boot: dict, dump: dict, summary: dict) -> str:
    b570 = boot["bench"]["model_570"]
    bslim = boot["bench"]["model_slim"]
    lines = [
        "# Z8 probe BOOT + DUMP",
        "",
        f"Generated by `parse_z8br_dump.py`; schema `{boot['schema']}`; "
        f"container version **{boot['version']}**.",
        "",
        "## Container verification",
        "",
        "| file | magic | version | bytes | CRC32 | verified | SHA-256 |",
        "|---|---|---:|---:|---|---|---|",
        f"| `{pathlib.Path(boot['path']).name}` | `{boot['magic']}` | {boot['version']} | "
        f"{boot['bytes']} | `{boot['crc32']}` | {boot['crc_ok']} | `{boot['sha256'][:16]}…` |",
        f"| `{pathlib.Path(dump['path']).name}` | `{dump['magic']}` | {dump['version']} | "
        f"{dump['bytes']} | `{dump['crc32']}` | {dump['crc_ok']} | `{dump['sha256'][:16]}…` |",
        "",
        "## Boot identity",
        "",
        f"- counter_cv `{boot['counter_cv']}`; cntfrq `{boot['cntfrq']}`; CurrentEL `{boot['current_el']}`",
        f"- CPACR_EL1 `{boot['cpacr_el1']}`; MPIDR_EL1 `{boot['mpidr_el1']}`",
        f"- TASK_REGISTRY `{boot['task_registry']}`",
        "",
    ]
    lines += cpu_markdown(boot)
    lines += [
        "## EXPEED 7 benchmark (captured `cntvct_el0`, 1 warm-up + "
        f"{bslim['tick_slots']} timed runs)",
        "",
    ]
    lines += bench_table_markdown(boot)
    if b570.get("disabled"):
        lines += [
            "",
            "5.70M: **disabled / omitted** (`bytes=0`, `runs=0`) — this Slim-only "
            "firmware does not contain or execute the 5.70M model.",
        ]
    lines += [
        "",
        f"Timing source: one `cntvct_el0` delta per crop at `cntfrq={boot['cntfrq']}`; "
        "min/median/avg/max ms/crop come from the captured ticks (median removes "
        "RTOS preemption outliers).",
        "",
        "## Live bird-box capture",
        "",
        "| field | value |",
        "|---|---|",
        f"| bird_slot_hits | {dump['bird_slot_hits']} |",
        f"| ui_det_hits | {dump['ui_det_hits']} |",
        f"| result_calls | {dump['result_calls']} |",
        f"| publish_calls | {dump['publish_calls']} |",
        f"| ring_count | {dump['ring_count']} |",
        f"| ring_head | {dump['ring_head']} |",
        f"| non-empty ring slots (R.count > 0) | **{dump['nonempty_ring_slots']}** "
        f"/ {dump['ring_count']} |",
        f"| all slots carry real boxes | **{dump['all_slots_have_real_boxes']}** |",
    ]
    live = dump.get("live_capture")
    if live is not None:
        lines += [
            f"| result_live_hits | {live['result_live_hits']} |",
            f"| last_result_ptr | `{live['last_result_ptr']}` "
            f"(== 0x40DFF680: {live['last_result_ptr_is_0x40DFF680']}) |",
            f"| last_state_ptr | `{live['last_state_ptr']}` |",
        ]
    lines += [
        "",
        "## IPU raw pointers / previews (dump)",
        "",
        "| field | value |",
        "|---|---|",
        f"| ipu_120_ptr | `{dump['ipu']['ipu_120_ptr']}` |",
        f"| ipu_1a0_ptr | `{dump['ipu']['ipu_1a0_ptr']}` |",
        f"| ipu_1a8 | `{dump['ipu']['ipu_1a8']}` |",
        f"| ipu_2c8 | `{dump['ipu']['ipu_2c8']}` |",
        f"| preview_valid | {dump['ipu']['preview_valid']} |",
        f"| in AF window | {dump['ipu']['pointer_in_af_window']} |",
        "",
        f"## Ring ({dump['ring_count']} slots, head {dump['ring_head']}, newest first)",
        "",
        "| slot | seq | mode | cv | R list A count | real boxes | result CRC32 |",
        "|---:|---:|---:|---:|---:|---|---|",
    ]
    for rec in dump["ring"]:
        lines.append(f"| {rec['slot']} | {rec['seq']} | {rec['mode']} | "
                     f"{rec['cv']} | {rec['r_list_a_count']} | "
                     f"{rec['has_real_boxes']} | `{rec['result_crc32']}` |")
    latest = dump.get("latest")
    if latest is not None:
        nz = latest["result_nonzero"]
        lines += [
            "",
            f"## Latest snapshot (slot {latest['slot']}, seq {latest['seq']}, "
            f"mode {latest['mode']})",
            "",
            "### Result slots 1..6",
            "",
            "| slot | active | class | bird hook class | CRC32 | nonzero |",
            "|---:|---:|---:|---|---|---:|",
        ]
        for s in latest["result_slots"]:
            lines.append(f"| {s['slot']} | {s['active']} | {s['class']} | "
                         f"{s['class_is_bird_hook']} | `{s['crc32']}` | {s['nonzero_bytes']} |")
        lines += [
            "",
            "### `result` nonzero byte map (0x000..0x710)",
            "",
            f"- nonzero bytes **{nz['nonzero_bytes']}** / {nz['total_bytes']}; "
            f"first nonzero offset `{nz['first_nonzero']}`; "
            f"{nz['region_count']} merged region(s)",
            "",
            "| start | end | bytes | hash |",
            "|---|---|---:|---|",
        ]
        for region in nz["regions"]:
            lines.append(f"| `{region['start']}` | `{region['end']}` | "
                         f"{region['bytes']} | `{region['hash']}` |")
        lines += [
            "",
            "### D (`0xA03757080`, 3 x 0x100)",
            "",
            "| record | u32[0..7] | +0x40 | +0x44 | +0x4C | CRC32 |",
            "|---:|---|---|---|---|---|",
        ]
        for rec in latest["d"]["records"]:
            vals = ", ".join(rec["u32"][:8])
            lines.append(f"| {rec['record']} | {vals} | {rec['stage3d_fields']['+0x40']} | "
                         f"{rec['stage3d_fields']['+0x44']} | {rec['stage3d_fields']['+0x4C']} | "
                         f"`{rec['crc32']}` |")
        pre = latest["pre_d"]
        lines += [
            "",
            "### pre_D (`0xA03757078`)",
            "",
            f"- u32: {', '.join(pre['u32'])}",
            f"- u16: {', '.join(pre['u16'])}",
            "",
            "### R / UI boxes (`0xA03227884`)",
            "",
            f"- header: {', '.join(f'{k}={v}' for k, v in latest['r']['header_u32'].items())}",
            f"- list A count: {latest['r']['list_a_count']} (stride 12 at R+0x24)",
            f"- list A non-empty: **{latest['r']['list_a_nonempty']}**",
            f"- list B active flags: {latest['r']['active_flags']}",
            "",
            "| list A # | u32[0] | u32[1] | u32[2] | u16[0..5] |",
            "|---:|---|---|---|---|",
        ]
        for item in latest["r"]["list_a"]:
            u16s = ", ".join(item["u16"])
            lines.append(f"| {item['index']} | {item['u32'][0]} | "
                         f"{item['u32'][1]} | {item['u32'][2]} | {u16s} |")
    lines += [
        "",
        "## Verdict",
        "",
        f"- containers: {'PASS' if summary['containers_crc_ok'] else 'FAIL'} "
        "(magic + IEEE CRC32)",
        f"- 5.70M: {'disabled / omitted' if b570.get('disabled') else ('PASS' if b570['parity'] else 'FAIL')}",
        f"- 2.52M Slim: "
        f"{'disabled / omitted (B2-2 bench removal)' if bslim.get('disabled') else ('PASS' if bslim['parity'] else 'FAIL')} "
        f"(`{bslim['crc32']}` vs `{bslim['expected_crc32']}`)",
        f"- live bird-box capture: "
        f"{'n/a (v2 container)' if summary['live_boxes_ok'] is None else ('PASS' if summary['live_boxes_ok'] else 'FAIL')} "
        f"({dump['nonempty_ring_slots']}/{dump['ring_count']} slots with "
        f"`R.count > 0`)",
        "",
        "Real-camera caveats: D/R field semantics and IPU preview ownership remain "
        "NEEDS_REAL_CAMERA_CHECK; this decoder reports observed bytes only.",
        "",
    ]
    return "\n".join(lines)


def build_boot_markdown(boot: dict, summary: dict) -> str:
    """Markdown for a Z8BR_BOOT.BIN recovered from a card with no DUMP yet."""
    b570 = boot["bench"]["model_570"]
    bslim = boot["bench"]["model_slim"]
    lines = [
        "# Z8 probe BOOT (card boot, no DUMP captured)",
        "",
        f"Generated by `parse_z8br_dump.py`; schema `{boot['schema']}`; "
        f"container version **{boot['version']}**.",
        "",
        "## Container verification",
        "",
        "| file | magic | version | bytes | CRC32 | verified | SHA-256 |",
        "|---|---|---:|---:|---|---|---|",
        f"| `{pathlib.Path(boot['path']).name}` | `{boot['magic']}` | {boot['version']} | "
        f"{boot['bytes']} | `{boot['crc32']}` | {boot['crc_ok']} | `{boot['sha256'][:16]}…` |",
        "",
        "No `Z8BR_DUMP.BIN` was present: this cold boot produced no detected-subject / "
        "UI-detection event, so the dump ring was never written.",
        "",
        "## Boot identity",
        "",
        f"- counter_cv `{boot['counter_cv']}`; cntfrq `{boot['cntfrq']}`; CurrentEL `{boot['current_el']}`",
        f"- CPACR_EL1 `{boot['cpacr_el1']}`; MPIDR_EL1 `{boot['mpidr_el1']}`",
        f"- TASK_REGISTRY `{boot['task_registry']}`",
        "",
    ]
    lines += cpu_markdown(boot)
    lines += [
        "## EXPEED 7 benchmark (captured `cntvct_el0`, 1 warm-up + "
        f"{bslim['tick_slots']} timed runs)",
        "",
    ]
    lines += bench_table_markdown(boot)
    if b570.get("disabled"):
        lines += [
            "",
            "5.70M: **disabled / omitted** (`bytes=0`, `runs=0`) — this Slim-only "
            "firmware does not contain or execute the 5.70M model.",
        ]
    lines += [
        "",
        f"Timing source: one `cntvct_el0` delta per crop at `cntfrq={boot['cntfrq']}`.",
        "",
        "## IPU raw pointers / previews (boot header)",
        "",
        "| field | value |",
        "|---|---|",
        f"| ipu_120_ptr | `{boot['ipu']['ipu_120_ptr']}` |",
        f"| ipu_1a0_ptr | `{boot['ipu']['ipu_1a0_ptr']}` |",
        f"| ipu_1a8 | `{boot['ipu']['ipu_1a8']}` |",
        f"| ipu_2c8 | `{boot['ipu']['ipu_2c8']}` |",
        f"| preview_valid | {boot['ipu']['preview_valid']} |",
        "",
        "## Verdict",
        "",
        f"- container: {'PASS' if summary['containers_crc_ok'] else 'FAIL'} "
        "(magic + IEEE CRC32)",
        f"- 5.70M: {'disabled / omitted' if b570.get('disabled') else ('PASS' if b570['parity'] else 'FAIL')}",
        f"- 2.52M Slim: "
        f"{'disabled / omitted (B2-2 bench removal)' if bslim.get('disabled') else ('PASS' if bslim['parity'] else 'FAIL')} "
        f"(`{bslim['crc32']}` vs `{bslim['expected_crc32']}`)",
        "",
        "Real-camera caveats: D/R field semantics and IPU preview ownership remain "
        "NEEDS_REAL_CAMERA_CHECK; this decoder reports observed bytes only.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--boot", type=pathlib.Path, required=True)
    ap.add_argument("--dump", type=pathlib.Path,
                    help="optional Z8BR_DUMP.BIN; omit for a card boot with no "
                         "detected-subject event")
    ap.add_argument("--json", type=pathlib.Path, required=True)
    ap.add_argument("--markdown", type=pathlib.Path, required=True)
    args = ap.parse_args()

    boot = parse_boot(args.boot)
    dump = parse_dump(args.dump) if args.dump is not None else None
    # v2 predates the live-capture fix, so its ring is expected to be empty and
    # the flag is reported as unknown rather than failing the container.
    if dump is None or dump["version"] < 3:
        live_boxes_ok = None
    else:
        live_boxes_ok = bool(dump["ring_count"] > 0 and
                             dump["nonempty_ring_slots"] == dump["ring_count"])
    summary = {
        "mode": "boot+dump" if dump is not None else "boot-only",
        "container_version": boot["version"],
        "schema": boot["schema"],
        "containers_crc_ok": bool(boot["crc_ok"] and (dump is None or dump["crc_ok"])),
        "bench_parity": {
            "model_570": "disabled" if boot["bench"]["model_570"].get("disabled")
                         else boot["bench"]["model_570"]["parity"],
            "model_slim": "disabled" if boot["bench"]["model_slim"].get("disabled")
                          else boot["bench"]["model_slim"]["parity"],
        },
        "active_model": "2.52M Slim",
        "live_boxes_ok": live_boxes_ok,
        "cpu": (None if boot["cpu"] is None else {
            "implementer": boot["cpu"]["midr_el1"]["implementer_name"],
            "part": boot["cpu"]["midr_el1"]["part_name"],
            "dp": boot["cpu"]["id_aa64isar0_el1"]["dp"],
            "sdot_supported": boot["cpu"]["id_aa64isar0_el1"]["sdot_supported"],
            "sctlr_a_clear": boot["cpu"]["sctlr_el1"]["unaligned_access_ok"],
        }),
        "verdict": "PASS" if (
            boot["crc_ok"] and (dump is None or dump["crc_ok"]) and
            (boot["bench"]["model_slim"]["parity"] or
             boot["bench"]["model_slim"].get("disabled")) and
            (live_boxes_ok is None or live_boxes_ok)) else "FAIL",
    }
    result = {
        "schema": boot["schema"],
        "boot": boot,
        "dump": dump,
        "summary": summary,
    }
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.markdown.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    args.markdown.write_text(
        build_markdown(boot, dump, summary) if dump is not None
        else build_boot_markdown(boot, summary), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0 if summary["verdict"] == "PASS" else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError) as exc:
        print(f"parse error: {exc}", file=sys.stderr)
        raise SystemExit(1)
