#!/usr/bin/env python3
"""Decode `Z8BRNP2K.BIN` v2 -- the 04.66.00 dual-skeleton NP2K capture.

The file is exactly 2,048 bytes and is emitted from CPU1 by the 04.66.00
firmware after H1/H2/H3 have observed live skeleton data.  It carries:

  * H1 telemetry and the 0x1D single-shot / concurrent-launch counters,
  * the live calibrated RAM threshold tables (NP2K +0x598[10], +0x760[8]),
  * the full 16 x 16 B `0x1F` People skeleton boxes,
  * the full 16 x 16 B `0x20` Bird skeleton boxes,
  * IEEE CRC32 over 0x000..0x7FB at 0x7FC.

Usage:
    python parse_z8brnp2k_v2.py Z8BRNP2K.BIN
    python parse_z8brnp2k_v2.py Z8BRNP2K.BIN --views --json out.json
    python parse_z8brnp2k_v2.py --selftest
"""
from __future__ import annotations

import argparse
import json
import pathlib
import struct
import sys
import tempfile
import zlib

FILE_BYTES = 2048
CRC_OFF = 0x7FC
MAGIC = b"NP2K"
VERSION = 2
HDR_BYTES = 0x40
DDR_LO = 0x840000000
DDR_HI = 0xB00000000
DDR_CACHED_LO = 0xC40000000
DDR_CACHED_HI = 0xF00000000

FLAGS = {
    0x0001: "LIVE",
    0x0002: "INIT",
    0x0004: "H1",
    0x0008: "H2",
    0x0010: "H3",
    0x0020: "CAP1F",
    0x0040: "CAP20",
    0x0080: "THR1F",
    0x0100: "THR20",
    0x0200: "STREAM",
}

PEOPLE_KP = {
    0: "left_eye", 1: "right_eye", 2: "nose", 3: "left_ear", 4: "right_ear",
    5: "left_shoulder", 6: "right_shoulder", 7: "left_elbow",
    8: "right_elbow", 9: "head_box",
}
BIRD_KP = {
    0: "left_eye", 1: "right_eye", 2: "beak", 3: "crown",
    4: "left_wing", 5: "right_wing", 6: "tail", 7: "bird_body",
}

THR1F_OFF = 0x0C8
THR20_OFF = 0x0DC
ANI_BOX_OFF = 0x100
VEH_BOX_OFF = 0x200


class Np2kError(ValueError):
    pass


def u16(b: bytes, off: int) -> int:
    return struct.unpack_from("<H", b, off)[0]


def u32(b: bytes, off: int) -> int:
    return struct.unpack_from("<I", b, off)[0]


def u64(b: bytes, off: int) -> int:
    return struct.unpack_from("<Q", b, off)[0]


def ddr_ok(p: int, n: int = 1, allow_cached: bool = False) -> bool:
    if (p & 3) != 0:
        return False
    if DDR_LO <= p < DDR_HI and n <= DDR_HI - p:
        return True
    if allow_cached and DDR_CACHED_LO <= p < DDR_CACHED_HI and n <= DDR_CACHED_HI - p:
        return True
    return False


def decode_box(raw: bytes, idx: int, names: dict[int, str],
               model: str) -> dict:
    x, y, w, h = struct.unpack_from("<HHHH", raw, 0)
    cls = struct.unpack_from("<I", raw, 8)[0]
    score = struct.unpack_from("<I", raw, 12)[0]
    return {
        "index": idx,
        "class": cls,
        "name": names.get(cls, f"{model}_class_{cls}"),
        "x": x, "y": y, "w": w, "h": h,
        "score": score,
        "nonzero": any(raw),
    }


def parse(data: bytes) -> dict:
    if len(data) != FILE_BYTES:
        raise Np2kError(f"file is {len(data)} B, expected {FILE_BYTES}")
    if data[0:4] != MAGIC:
        raise Np2kError(f"magic {data[0:4]!r} != {MAGIC!r}")
    version = u16(data, 4)
    if version != VERSION:
        raise Np2kError(f"version {version} != {VERSION}")
    hdr = u16(data, 6)
    if hdr != HDR_BYTES:
        raise Np2kError(f"hdr_bytes {hdr:#x} != {HDR_BYTES:#x}")
    total = u32(data, 8)
    if total != FILE_BYTES:
        raise Np2kError(f"total_bytes {total} != {FILE_BYTES}")
    crc_stored = u32(data, CRC_OFF)
    crc_calc = zlib.crc32(data[:CRC_OFF]) & 0xFFFFFFFF
    if crc_stored != crc_calc:
        raise Np2kError(f"CRC32 {crc_stored:#010x} != {crc_calc:#010x}")

    flags = u32(data, 0x0C)
    np2k_ptr0 = u64(data, 0x020)
    desc_1f = u64(data, 0x0B8)
    desc_20 = u64(data, 0x0C0)
    for name, p, cached in (("np2k_ptr0", np2k_ptr0, True),
                          ("desc_1f", desc_1f, False),
                          ("desc_20", desc_20, False)):
        if p != 0 and not ddr_ok(p, 0x10, allow_cached=cached):
            raise Np2kError(f"{name} {p:#x} is not a valid DDR pointer")

    cntfrq = u32(data, 0x010) or 1
    min1f = u64(data, 0x080)
    min20 = u64(data, 0x088)
    ani_count = u32(data, 0x0F0)
    veh_count = u32(data, 0x0F4)
    if ani_count > 16 or veh_count > 16:
        raise Np2kError(f"box count {ani_count}/{veh_count} > 16")
    if u32(data, 0x090) > 16 or u32(data, 0x094) > 16:
        raise Np2kError("last box count > 16")

    people = [decode_box(data[ANI_BOX_OFF + 16 * i:
                               ANI_BOX_OFF + 16 * (i + 1)], i,
                         PEOPLE_KP, "people") for i in range(ani_count)]
    bird = [decode_box(data[VEH_BOX_OFF + 16 * i:
                            VEH_BOX_OFF + 16 * (i + 1)], i,
                       BIRD_KP, "bird") for i in range(veh_count)]

    return {
        "header": {
            "magic": data[0:4].decode("ascii"),
            "version": version,
            "hdr_bytes": hdr,
            "total_bytes": total,
            "flags": flags,
            "flag_names": [n for bit, n in FLAGS.items() if flags & bit],
            "cntfrq": cntfrq,
            "sample_ticks": u64(data, 0x028),
            "writes": u32(data, 0x03C),
        },
        "h1": {
            "hits": u64(data, 0x040),
            "cmd1d_calls": u64(data, 0x048),
            "launch_1f": u64(data, 0x050),
            "launch_20": u64(data, 0x058),
            "np2k_0x1d_loaded": u32(data, 0x0A8),
            "mode_2c94": u32(data, 0x014),
            "mode_seen_mask": u32(data, 0x018),
            "ctx_mask": u32(data, 0x01C),
            "np2k_ptr0": np2k_ptr0,
            "init_flag_1d50": u32(data, 0x030),
            "stream_w": u32(data, 0x034),
            "stream_h": u32(data, 0x038),
        },
        "h2": {
            "hits": u64(data, 0x060),
            "nonzero_hits": u64(data, 0x068),
            "min_dt_ticks": min1f,
            "min_dt_ms": round(min1f * 1000.0 / cntfrq, 6) if min1f else 0.0,
            "count": u32(data, 0x090),
            "last_cv": u64(data, 0x098),
            "max_seen": u32(data, 0x0AC),
            "desc": desc_1f,
            "boxes": people,
        },
        "h3": {
            "hits": u64(data, 0x070),
            "nonzero_hits": u64(data, 0x078),
            "min_dt_ticks": min20,
            "min_dt_ms": round(min20 * 1000.0 / cntfrq, 6) if min20 else 0.0,
            "count": u32(data, 0x094),
            "last_cv": u64(data, 0x0A0),
            "max_seen": u32(data, 0x0B0),
            "desc": desc_20,
            "boxes": bird,
        },
        "thresholds": {
            "people_0x1f": [u16(data, THR1F_OFF + 2 * i) for i in range(10)],
            "bird_0x20": [u16(data, THR20_OFF + 2 * i) for i in range(8)],
        },
        "crc32": {"stored": crc_stored, "calculated": crc_calc, "ok": True},
    }


def print_boxes(title: str, boxes: list[dict]) -> None:
    print(f"  {title} ({len(boxes)} boxes)")
    for b in boxes:
        print(f"    [{b['index']:2d}] {b['name']:<14s} "
              f"x={b['x']:<5d} y={b['y']:<5d} w={b['w']:<5d} h={b['h']:<5d} "
              f"score={b['score']:#010x}")
    if not boxes:
        print("    (none)")


def print_report(r: dict, views: bool) -> None:
    h = r["header"]
    print(f"Z8BRNP2K.BIN v{h['version']}  {h['total_bytes']} B  "
          f"flags=0x{h['flags']:04x} [{','.join(h['flag_names'])}]")
    print(f"  cntfrq={h['cntfrq']}  sample_ticks={h['sample_ticks']}  "
          f"writes={h['writes']}")
    print(f"  CRC32=0x{r['crc32']['stored']:08x} OK")
    h1 = r["h1"]
    print(f"H1 hits={h1['hits']} cmd1d={h1['cmd1d_calls']} "
          f"launch1f={h1['launch_1f']} launch20={h1['launch_20']} "
          f"loaded={h1['np2k_0x1d_loaded']}")
    print(f"   mode={h1['mode_2c94']} seen_mask=0x{h1['mode_seen_mask']:04x} "
          f"ctx_mask=0x{h1['ctx_mask']:02x} np2k_ptr0=0x{h1['np2k_ptr0']:x} "
          f"init={h1['init_flag_1d50']} stream={h1['stream_w']}x"
          f"{h1['stream_h']}")
    for tag in ("h2", "h3"):
        x = r[tag]
        model = "0x1F People" if tag == "h2" else "0x20 Bird"
        print(f"{tag.upper()} {model} hits={x['hits']} "
              f"nonzero={x['nonzero_hits']} count={x['count']} "
              f"max={x['max_seen']} min_dt={x['min_dt_ticks']} ticks "
              f"({x['min_dt_ms']} ms) desc=0x{x['desc']:x}")
        print_boxes(model, x["boxes"])
    t = r["thresholds"]
    print(f"RAM thresholds 0x1F={t['people_0x1f']}")
    print(f"RAM thresholds 0x20={t['bird_0x20']}")
    if views:
        print("raw box bytes:")
        for tag, boxes in (("0x1F", r["h2"]["boxes"]),
                           ("0x20", r["h3"]["boxes"])):
            print(f"  {tag} ({len(boxes)} boxes):")
            for b in boxes:
                raw = struct.pack("<HHHHII", b["x"], b["y"], b["w"], b["h"],
                                  b["class"], b["score"])
                print("    " + " ".join(f"{v:02x}" for v in raw))


def build_selftest() -> bytes:
    import binascii
    d = bytearray(FILE_BYTES)
    d[0:4] = MAGIC
    struct.pack_into("<H", d, 4, VERSION)
    struct.pack_into("<H", d, 6, HDR_BYTES)
    struct.pack_into("<I", d, 8, FILE_BYTES)
    struct.pack_into("<I", d, 0x0C, 0x3FF)
    struct.pack_into("<I", d, 0x010, 62500000)
    struct.pack_into("<I", d, 0x014, 5)
    struct.pack_into("<I", d, 0x018, 0x20)
    struct.pack_into("<I", d, 0x01C, 0x28)
    struct.pack_into("<Q", d, 0x020, 0xA03BD1DE8)
    struct.pack_into("<Q", d, 0x028, 123456789)
    struct.pack_into("<I", d, 0x030, 1)
    struct.pack_into("<I", d, 0x034, 384)
    struct.pack_into("<I", d, 0x038, 256)
    struct.pack_into("<I", d, 0x03C, 2)
    struct.pack_into("<Q", d, 0x040, 40)
    struct.pack_into("<Q", d, 0x048, 1)
    struct.pack_into("<Q", d, 0x050, 0)
    struct.pack_into("<Q", d, 0x058, 3)
    struct.pack_into("<Q", d, 0x060, 7)
    struct.pack_into("<Q", d, 0x068, 6)
    struct.pack_into("<Q", d, 0x070, 8)
    struct.pack_into("<Q", d, 0x078, 7)
    struct.pack_into("<Q", d, 0x080, 33333)
    struct.pack_into("<Q", d, 0x088, 40000)
    struct.pack_into("<I", d, 0x090, 3)
    struct.pack_into("<I", d, 0x094, 2)
    struct.pack_into("<Q", d, 0x098, 1111)
    struct.pack_into("<Q", d, 0x0A0, 2222)
    struct.pack_into("<I", d, 0x0A8, 1)
    struct.pack_into("<I", d, 0x0AC, 16)
    struct.pack_into("<I", d, 0x0B0, 9)
    struct.pack_into("<Q", d, 0x0B8, 0xA01000800)
    struct.pack_into("<Q", d, 0x0C0, 0xA01000900)
    for i in range(10):
        struct.pack_into("<H", d, THR1F_OFF + 2 * i, 250 + i)
    for i in range(8):
        struct.pack_into("<H", d, THR20_OFF + 2 * i, 260 + i)
    struct.pack_into("<I", d, 0x0F0, 3)
    struct.pack_into("<I", d, 0x0F4, 2)
    for i in range(3):
        struct.pack_into("<HHHHII", d, ANI_BOX_OFF + 16 * i,
                         10 + i, 20 + i, 30 + i, 40 + i, 0, 1000 + i)
    for i in range(2):
        struct.pack_into("<HHHHII", d, VEH_BOX_OFF + 16 * i,
                         50 + i, 60 + i, 70 + i, 80 + i, 1, 2000 + i)
    struct.pack_into("<I", d, CRC_OFF, zlib.crc32(d[:CRC_OFF]) & 0xFFFFFFFF)
    return bytes(d)


def selftest() -> int:
    good = build_selftest()
    r = parse(good)
    assert r["crc32"]["ok"]
    assert r["h2"]["count"] == 3 and r["h3"]["count"] == 2
    assert r["h2"]["boxes"][0]["name"] == "left_eye"
    assert r["h3"]["boxes"][1]["name"] == "right_eye"
    assert r["thresholds"]["people_0x1f"][0] == 250
    corruptions = []
    b = bytearray(good)
    struct.pack_into("<I", b, CRC_OFF, u32(b, CRC_OFF) ^ 1)
    corruptions.append(bytes(b))
    b = bytearray(good)
    b[0:4] = b"NP2J"
    corruptions.append(bytes(b))
    corruptions.append(good[:0x100])
    for off, val, size in (
        (0x008, 99, 4),          # total_bytes
        (0x004, 3, 2),           # version
        (0x020, 0x1FC00000, 8),  # np2k_ptr0 outside DDR
        (0x0B8, 0xA01000802, 8), # unaligned desc
        (0x0F0, 17, 4),          # 0x1F count > 16
        (0x0F4, 17, 4),          # 0x20 count > 16
    ):
        b = bytearray(good)
        if size == 8:
            struct.pack_into("<Q", b, off, val)
        elif size == 4:
            struct.pack_into("<I", b, off, val)
        else:
            struct.pack_into("<H", b, off, val)
        struct.pack_into("<I", b, CRC_OFF,
                         zlib.crc32(b[:CRC_OFF]) & 0xFFFFFFFF)
        corruptions.append(bytes(b))
    bad_cases = 0
    for bad in corruptions:
        try:
            parse(bad)
        except Np2kError:
            bad_cases += 1
        else:
            raise AssertionError("bad dump was accepted")
    assert bad_cases == len(corruptions)
    print(f"parse_z8brnp2k_v2 selftest PASS: valid 2048 B + "
          f"{bad_cases} rejected corruptions")
    return 0


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("file", nargs="?")
    ap.add_argument("--json", dest="json_path")
    ap.add_argument("--views", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ns = ap.parse_args(argv[1:])
    if ns.selftest:
        return selftest()
    if not ns.file:
        ap.error("file or --selftest required")
    data = pathlib.Path(ns.file).read_bytes()
    try:
        report = parse(data)
    except Np2kError as exc:
        print(f"Z8BRNP2K.BIN v2 INVALID: {exc}", file=sys.stderr)
        return 2
    report["file"] = str(pathlib.Path(ns.file))
    print_report(report, ns.views)
    if ns.json_path:
        pathlib.Path(ns.json_path).write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"JSON: {ns.json_path}")
    return 0


if __name__ == "__main__":
    if hasattr(sys, "set_int_max_str_digits"):
        sys.set_int_max_str_digits(0)
    raise SystemExit(main(sys.argv))
