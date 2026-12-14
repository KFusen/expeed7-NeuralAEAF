#!/usr/bin/env python3
"""decode `Z8BRNP2K.BIN` --the 04.64.00 pure read-only NP2K probe.

The 1,024-byte file is emitted by the Nikon Z8 firmware from a *validated*
DDR-only read of the CEVA NeuPro-S (NP2K) state.  This tool checks the CRC32
trailer and every recorded pointer, then prints:

  * the 0x1D program-download header,
  * the 0x1F Animal / 0x20 Vehicle output descriptors (raw windows + the
    pointed-to 192 B / 32 B buffers with u16/s16/u32/f32 views),
  * the summary descriptor 0x780 and its +0x80 buffer,
  * the first active input-stream slot: W/H, plane0/1/2, deltas and 16 B of
    each plane (YUV420 plane-size check),
  * CNTPCT timing: first/last sample, per-subject change count, minimum
    interval in ticks and milliseconds,
  * the DSPS2 task/driver first 16 B.

Usage:
    python parse_z8brnp2k.py Z8BRNP2K.BIN
    python parse_z8brnp2k.py Z8BRNP2K.BIN --views --json out.json
    python parse_z8brnp2k.py --selftest
"""
from __future__ import annotations

import argparse
import binascii
import json
import math
import pathlib
import struct
import sys
import tempfile

FILE_BYTES = 1024
CRC_OFF = 0x3FC
MAGIC = b"NP2K"
VERSION = 1
DDR_LO = 0xA00000000
DDR_HI = 0xA80000000

FLAGS = {
    0x0001: "LIVE",
    0x0002: "INIT",
    0x0004: "HDR",
    0x0008: "ANI",
    0x0010: "VEH",
    0x0020: "STREAM",
    0x0040: "DESC",
    0x0080: "P80",
    0x0100: "ANI_CHG",
    0x0200: "VEH_CHG",
}
TP = {0x01: "P0", 0x02: "P1", 0x04: "P2"}

ANI_OFF = 0x0F0
VEH_OFF = 0x230
STREAM_OFF = 0x370
DSPS_A_OFF = 0x3D8
DSPS_B_OFF = 0x3E8
SUBJECT_BYTES = 0x140
STREAM_BYTES = 0x68


def u16(b: bytes, o: int) -> int:
    return struct.unpack_from("<H", b, o)[0]


def u32(b: bytes, o: int) -> int:
    return struct.unpack_from("<I", b, o)[0]


def u64(b: bytes, o: int) -> int:
    return struct.unpack_from("<Q", b, o)[0]


def i16(b: bytes, o: int) -> int:
    return struct.unpack_from("<h", b, o)[0]


def i32(b: bytes, o: int) -> int:
    return struct.unpack_from("<i", b, o)[0]


def f32(b: bytes, o: int) -> float:
    return struct.unpack_from("<f", b, o)[0]


def ptr_ok(p: int, n: int) -> bool:
    return (DDR_LO <= p < DDR_HI) and (p & 3) == 0 and n >= 0 and \
        p + n <= DDR_HI


def flag_names(v: int) -> list[str]:
    return [name for bit, name in FLAGS.items() if v & bit]


def hexdump(b: bytes, base: int = 0, width: int = 16) -> str:
    out = []
    for i in range(0, len(b), width):
        chunk = b[i:i + width]
        hx = " ".join(f"{x:02x}" for x in chunk)
        txt = "".join(chr(x) if 32 <= x < 127 else "." for x in chunk)
        out.append(f"    {base + i:04x}: {hx:<47}  {txt}")
    return "\n".join(out)


def views(b: bytes) -> dict:
    """u16 / s16 / u32 / f32 interpretation of a 192-byte buffer."""
    n16 = len(b) // 2
    n32 = len(b) // 4
    return {
        "u16": [u16(b, i * 2) for i in range(n16)],
        "s16": [i16(b, i * 2) for i in range(n16)],
        "u32": [u32(b, i * 4) for i in range(n32)],
        "f32": [f32(b, i * 4) for i in range(n32)],
    }


def fmt_views(name: str, b: bytes, enabled: bool) -> list[str]:
    out = [f"  {name}: {len(b)} B"]
    v = views(b)
    if enabled:
        for key in ("u16", "s16", "u32", "f32"):
            vals = v[key]
            out.append(f"    {key}[{len(vals)}]:")
            for i in range(0, len(vals), 8):
                out.append("      " + " ".join(f"{x:>12}" for x in vals[i:i + 8]))
    else:
        out.append("    u16[0..7]: " + " ".join(str(x) for x in v["u16"][:8]))
        out.append("    u32[0..7]: " + " ".join(str(x) for x in v["u32"][:8]))
        out.append("    f32[0..7]: " + " ".join(f"{x:.6g}" for x in v["f32"][:8]))
    return out


def validate(f: dict) -> list[str]:
    errs = []
    if f.get("magic") != MAGIC:
        errs.append(f"bad magic {f.get('magic')!r}")
    if f.get("version") != VERSION:
        errs.append(f"bad version {f.get('version')}")
    if f.get("hdr_bytes") != 0x30:
        errs.append(f"bad header bytes {f.get('hdr_bytes')}")
    if f.get("total_bytes") != FILE_BYTES:
        errs.append(f"bad total {f.get('total_bytes')}")
    if not f.get("crc_ok"):
        errs.append("CRC32 trailer mismatch")
    for name in ("hdr_ptr", "desc780", "p80"):
        p = f.get(name, 0)
        if p and not ptr_ok(p, 8):
            errs.append(f"{name} {p:#x} outside DDR / unaligned")
    for sub in ("ani", "veh"):
        s = f[sub]
        for name in ("d0", "d1"):
            p = s[name]
            if p and not ptr_ok(p, 1):
                errs.append(f"{sub}.{name} {p:#x} outside DDR / unaligned")
        if s["d0_len"] and not ptr_ok(s["d0"], s["d0_len"]):
            errs.append(f"{sub}.d0 range invalid")
        if s["d1_len"] and not ptr_ok(s["d1"], s["d1_len"]):
            errs.append(f"{sub}.d1 range invalid")
    st = f["stream"]
    for name in ("p0", "p1", "p2"):
        p = st[name]
        if p and not ptr_ok(p, 16):
            errs.append(f"stream.{name} {p:#x} outside DDR / unaligned")
    return errs


def parse(raw: bytes) -> dict:
    if len(raw) != FILE_BYTES:
        raise ValueError(f"file is {len(raw)} B, expected {FILE_BYTES}")
    crc_calc = binascii.crc32(raw[:CRC_OFF]) & 0xFFFFFFFF
    crc_file = u32(raw, CRC_OFF)
    f: dict = {
        "magic": raw[0:4],
        "version": u16(raw, 0x004),
        "hdr_bytes": u16(raw, 0x006),
        "total_bytes": u32(raw, 0x008),
        "flags": u32(raw, 0x00C),
        "flags_names": flag_names(u32(raw, 0x00C)),
        "sample_ticks": u64(raw, 0x010),
        "first_cv": u64(raw, 0x018),
        "last_cv": u64(raw, 0x020),
        "cntfrq": u32(raw, 0x028),
        "ctx": u64(raw, 0x030) or 0xA03BD1DE8,
        "init_flag": u64(raw, 0x038),
        "hdr_ptr": u64(raw, 0x040),
        "hdr": raw[0x048:0x048 + 0x48],
        "desc780": u64(raw, 0x090),
        "u16_7d0": [u16(raw, 0x098 + 2 * i) for i in range(4)],
        "desc780_buf": raw[0x0A0:0x0A0 + 0x28],
        "p80": u64(raw, 0x0C8),
        "p80_buf": raw[0x0D0:0x0D0 + 32],
        "crc_calc": crc_calc,
        "crc_file": crc_file,
        "crc_ok": crc_calc == crc_file,
    }
    for name, off in (("ani", ANI_OFF), ("veh", VEH_OFF)):
        s = {
            "d0": u64(raw, off + 0x00),
            "d1": u64(raw, off + 0x08),
            "raw0": raw[off + 0x10:off + 0x30],
            "raw1": raw[off + 0x30:off + 0x50],
            "chg": u32(raw, off + 0x50),
            "min_ticks": u32(raw, off + 0x54),
            "d0_len": u32(raw, off + 0x58),
            "d1_len": u32(raw, off + 0x5C),
            "b0": raw[off + 0x60:off + 0x60 + 192],
            "b1": raw[off + 0x120:off + 0x120 + 32],
        }
        frq = f["cntfrq"] or 62500000
        s["min_ms"] = (s["min_ticks"] * 1000.0 / frq) if s["min_ticks"] else 0.0
        f[name] = s
    o = STREAM_OFF
    p0, p1, p2 = u64(raw, o + 0x10), u64(raw, o + 0x18), u64(raw, o + 0x20)
    st = {
        "slot": u32(raw, o + 0x00),
        "flags": u32(raw, o + 0x04),
        "plane_names": [n for bit, n in TP.items()
                        if u32(raw, o + 0x04) & bit],
        "w": u32(raw, o + 0x08),
        "h": u32(raw, o + 0x0C),
        "p0": p0,
        "p1": p1,
        "p2": p2,
        "b0": raw[o + 0x38:o + 0x38 + 16],
        "b1": raw[o + 0x48:o + 0x48 + 16],
        "b2": raw[o + 0x58:o + 0x58 + 16],
    }
    st["d01"] = (p1 - p0) if (p0 and p1) else 0
    st["d12"] = (p2 - p1) if (p1 and p2) else 0
    if st["w"] and st["h"]:
        y = st["w"] * st["h"]
        c = (st["w"] // 2) * (st["h"] // 2)
        st["y_bytes"] = y
        st["uv_bytes"] = c
        st["c420_layout"] = (st["d01"] in (0, y) and st["d12"] in (0, c))
    f["stream"] = st
    f["dsps2_a"] = raw[DSPS_A_OFF:DSPS_A_OFF + 16]
    f["dsps2_b"] = raw[DSPS_B_OFF:DSPS_B_OFF + 16]
    frq = f["cntfrq"] or 62500000
    f["sample_ms"] = f["sample_ticks"] * 1000.0 / frq
    if f["first_cv"] and f["sample_ticks"] >= f["first_cv"]:
        f["live_ms"] = (f["sample_ticks"] - f["first_cv"]) * 1000.0 / frq
    else:
        f["live_ms"] = 0.0
    f["errors"] = validate(f)
    return f


def print_report(f: dict, view: bool, out=sys.stdout) -> None:
    w = out.write
    w("Z8BRNP2K.BIN --Nikon Z8 04.64.00 NP2K read-only probe\n")
    w(f"  magic/version : {f['magic'].decode(errors='replace')} v{f['version']}"
      f"  hdr=0x{f['hdr_bytes']:x}  total={f['total_bytes']}\n")
    w(f"  flags         : 0x{f['flags']:04x} "
      f"{','.join(f['flags_names']) or '-'}\n")
    w(f"  CRC32         : 0x{f['crc_file']:08x} "
      f"{'OK' if f['crc_ok'] else 'MISMATCH'} "
      f"(calc 0x{f['crc_calc']:08x})\n")
    w(f"  CNTFRQ        : {f['cntfrq']} Hz\n")
    w(f"  sample        : {f['sample_ticks']} ticks = {f['sample_ms']:.3f} ms\n")
    w(f"  first live    : {f['first_cv']} ticks; window {f['live_ms']:.3f} ms\n")
    w(f"  NP2K ctx      : 0x{f['ctx']:x}  init_flag=0x{f['init_flag']:x}\n")

    h = f["hdr"]
    w("\n[0x1D program-download header] ptr=0x%x valid=%s\n" %
      (f["hdr_ptr"], bool(f["flags"] & 0x4)))
    w(f"  +0x00 u32 0x{u32(h, 0x00):08x} (expect 0x10800)\n")
    for i, base in enumerate((0x08, 0x18)):
        w(f"  program[{i}]  ptr=0x{u64(h, base):x} len=0x{u64(h, base + 8):x} "
          f"({u64(h, base + 8)})\n")
    w(f"  workspace    ptr=0x{u64(h, 0x28):x} len=0x{u64(h, 0x30):x} "
      f"({u64(h, 0x30)})\n")
    w("  raw:\n" + hexdump(h, 0x048, 24) + "\n")

    for name, label in (("ani", "0x1F Animal"), ("veh", "0x20 Vehicle")):
        s = f[name]
        w(f"\n[{label} output descriptors]\n")
        w(f"  d0=0x{s['d0']:x} len={s['d0_len']}   "
          f"d1=0x{s['d1']:x} len={s['d1_len']}\n")
        w(f"  raw window @+0x{'488' if name == 'ani' else '650'}:\n"
          + hexdump(s["raw0"], 0, 16) + "\n")
        w(f"  raw window @+0x{'590' if name == 'ani' else '758'}:\n"
          + hexdump(s["raw1"], 0, 16) + "\n")
        w(f"  changes={s['chg']}  min_dt={s['min_ticks']} ticks "
          f"({s['min_ms']:.3f} ms)\n")
        if s["d0_len"]:
            for line in fmt_views("d0 buffer", s["b0"], view):
                w(line + "\n")
        else:
            w("  d0 buffer: not valid / not captured\n")
        if s["d1_len"]:
            w("  d1 buffer:\n" + hexdump(s["b1"], 0, 16) + "\n")
        else:
            w("  d1 buffer: not valid / not captured\n")

    st = f["stream"]
    w("\n[input stream --first active slot]\n")
    if st["flags"] & 0x1:
        w(f"  slot={st['slot']} planes={','.join(st['plane_names'])} "
          f"W={st['w']} H={st['h']}\n")
        w(f"  plane0=0x{st['p0']:x}\n  plane1=0x{st['p1']:x} "
          f"(+{st['d01']})\n  plane2=0x{st['p2']:x} (+{st['d12']})\n")
        if st["w"] and st["h"]:
            w(f"  YUV420 expectation: Y={st['y_bytes']} B, "
              f"U=V={st['uv_bytes']} B  layout_ok={st['c420_layout']}\n")
        for i in range(3):
            b = st[f"b{i}"]
            w(f"  plane{i} first 16 B:\n" + hexdump(b, 0, 16) + "\n")
        yv = st["b0"]
        w("  plane0 u16[0..7]: " +
          " ".join(str(u16(yv, 2 * i)) for i in range(8)) + "\n")
    else:
        w("  no active stream slot captured\n")

    w("\n[summary 0x780]\n")
    w(f"  desc780=0x{f['desc780']:x}  u16[4]@+0x7D0="
      f"{f['u16_7d0']}\n")
    w("  desc780[0x00..0x27]:\n" + hexdump(f["desc780_buf"], 0, 16) + "\n")
    w(f"  p80=0x{f['p80']:x}\n")
    w("  p80[0..31]:\n" + hexdump(f["p80_buf"], 0, 16) + "\n")

    w("\n[DSPS2 task/driver]\n")
    w("  0xA02E7FA00: " + f["dsps2_a"].hex() + "\n")
    w("  0xA02C925A0: " + f["dsps2_b"].hex() + "\n")

    if f["errors"]:
        w("\nERRORS:\n")
        for e in f["errors"]:
            w(f"  - {e}\n")
    else:
        w("\nall pointer/CRC/range checks: OK\n")


def to_json(f: dict) -> dict:
    d = dict(f)
    d["magic"] = f["magic"].decode(errors="replace")
    for k in ("hdr", "desc780_buf", "p80_buf", "dsps2_a", "dsps2_b"):
        d[k] = f[k].hex()
    for sub in ("ani", "veh"):
        s = dict(f[sub])
        for k in ("raw0", "raw1", "b0", "b1"):
            s[k] = s[k].hex()
        d[sub] = s
    s = dict(f["stream"])
    for k in ("b0", "b1", "b2"):
        s[k] = s[k].hex()
    d["stream"] = s
    return d


def selftest() -> int:
    """Build a synthetic non-zero dump + an invalid-pointer dump and decode."""
    raw = bytearray(FILE_BYTES)
    raw[0:4] = MAGIC
    struct.pack_into("<HHII", raw, 0x004, VERSION, 0x30, FILE_BYTES, 0x1FF)
    struct.pack_into("<QQQ", raw, 0x010, 7000000000, 5000000000, 7000000000)
    struct.pack_into("<I", raw, 0x028, 62500000)
    struct.pack_into("<Q", raw, 0x030, 0xA03BD1DE8)
    struct.pack_into("<Q", raw, 0x038, 1)
    struct.pack_into("<Q", raw, 0x040, 0xA01000000)
    hdr = bytearray(0x48)
    struct.pack_into("<I", hdr, 0x00, 0x10800)
    struct.pack_into("<QQ", hdr, 0x08, 0xA01001000, 0x1000)
    struct.pack_into("<QQ", hdr, 0x18, 0xA01002000, 0x2000)
    struct.pack_into("<QQ", hdr, 0x28, 0xA01003000, 0x384D00)
    raw[0x048:0x048 + 0x48] = hdr
    struct.pack_into("<Q", raw, 0x090, 0xA01010000)
    struct.pack_into("<HHHH", raw, 0x098, 7, 9, 11, 13)
    raw[0x0A0:0x0A0 + 0x28] = bytes(range(0x28))
    struct.pack_into("<Q", raw, 0x0C8, 0xA01020000)
    raw[0x0D0:0x0D0 + 32] = bytes(range(32))
    for off, d0, d1, chg, mn in ((ANI_OFF, 0xA01030000, 0xA01040000, 3, 2000000),
                                 (VEH_OFF, 0xA01050000, 0xA01060000, 2, 2100000)):
        struct.pack_into("<QQ", raw, off, d0, d1)
        raw[off + 0x10:off + 0x30] = bytes((i + off) & 0xFF for i in range(32))
        raw[off + 0x30:off + 0x50] = bytes((i * 3 + off) & 0xFF for i in range(32))
        struct.pack_into("<IIII", raw, off + 0x50, chg, mn, 192, 32)
        for i in range(192):
            raw[off + 0x60 + i] = (i * 7) & 0xFF
        for i in range(32):
            raw[off + 0x120 + i] = (i * 11) & 0xFF
    o = STREAM_OFF
    struct.pack_into("<IIII", raw, o, 3, 0x7, 384, 256)
    struct.pack_into("<QQQ", raw, o + 0x10,
                     0xA01070000, 0xA01070000 + 384 * 256,
                     0xA01070000 + 384 * 256 + 384 * 256 // 4)
    for i in range(3):
        for j in range(16):
            raw[o + 0x38 + i * 16 + j] = (i * 16 + j + 1) & 0xFF
    raw[DSPS_A_OFF:DSPS_A_OFF + 16] = bytes(range(0x10))
    raw[DSPS_B_OFF:DSPS_B_OFF + 16] = bytes(range(0x10, 0x20))
    struct.pack_into("<I", raw, CRC_OFF,
                     binascii.crc32(bytes(raw[:CRC_OFF])) & 0xFFFFFFFF)

    f = parse(bytes(raw))
    ok = True

    def ck(name, cond, detail=""):
        nonlocal ok
        print(f"  {'PASS' if cond else 'FAIL'} {name} {detail}")
        ok = ok and bool(cond)

    ck("magic/version", f["magic"] == MAGIC and f["version"] == 1)
    ck("crc", f["crc_ok"])
    ck("header 0x10800", u32(f["hdr"], 0) == 0x10800)
    ck("program0", u64(f["hdr"], 0x08) == 0xA01001000 and
       u64(f["hdr"], 0x10) == 0x1000)
    ck("workspace", u64(f["hdr"], 0x30) == 0x384D00)
    ck("ani d0 buffer", f["ani"]["d0_len"] == 192 and
       f["ani"]["b0"][1] == 7 and f["ani"]["chg"] == 3)
    ck("ani min ms", abs(f["ani"]["min_ms"] - 32.0) < 1e-6,
       f"{f['ani']['min_ms']}")
    ck("veh min ms", abs(f["veh"]["min_ms"] - 33.6) < 1e-6,
       f"{f['veh']['min_ms']}")
    ck("stream slot", f["stream"]["slot"] == 3 and
       f["stream"]["w"] == 384 and f["stream"]["h"] == 256)
    ck("YUV420 deltas", f["stream"]["d01"] == 384 * 256 and
       f["stream"]["d12"] == 384 * 256 // 4 and f["stream"]["c420_layout"])
    ck("u16_7d0", f["u16_7d0"] == [7, 9, 11, 13])
    ck("no errors", not f["errors"], str(f["errors"]))

    # Invalid pointer: an MMIO address must be rejected by validate().
    bad = bytearray(raw)
    struct.pack_into("<Q", bad, ANI_OFF, 0x1FC00000)
    struct.pack_into("<I", bad, CRC_OFF,
                     binascii.crc32(bytes(bad[:CRC_OFF])) & 0xFFFFFFFF)
    fb = parse(bytes(bad))
    ck("invalid d0 rejected", any("ani.d0" in e for e in fb["errors"]),
       str(fb["errors"]))
    # Bad CRC must be rejected.
    bad2 = bytearray(raw)
    bad2[CRC_OFF] ^= 0xFF
    fb2 = parse(bytes(bad2))
    ck("bad crc rejected", not fb2["crc_ok"] and
       any("CRC32" in e for e in fb2["errors"]))
    # Unaligned pointer must be rejected.
    bad3 = bytearray(raw)
    struct.pack_into("<Q", bad3, VEH_OFF + 8, 0xA01060002)
    struct.pack_into("<I", bad3, CRC_OFF,
                     binascii.crc32(bytes(bad3[:CRC_OFF])) & 0xFFFFFFFF)
    fb3 = parse(bytes(bad3))
    ck("unaligned d1 rejected",
       any("veh.d1" in e for e in fb3["errors"]), str(fb3["errors"]))
    print("parse_z8brnp2k selftest " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("file", nargs="?", type=pathlib.Path)
    ap.add_argument("--views", action="store_true",
                    help="dump full u16/s16/u32/f32 views")
    ap.add_argument("--json", type=pathlib.Path)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    if args.file is None:
        ap.error("a Z8BRNP2K.BIN file is required")
    try:
        f = parse(args.file.read_bytes())
    except ValueError as exc:
        print(f"ERROR: {exc}")
        return 2
    print_report(f, args.views)
    if args.json:
        args.json.write_text(json.dumps(to_json(f), indent=2) + "\n")
    return 1 if f["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())

