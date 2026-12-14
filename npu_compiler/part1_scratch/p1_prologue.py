#!/usr/bin/env python3
"""Dissect the 0x2C0 weights prologue + the 0x1B0 secondary table."""
import struct, sys, hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "selftrain" / "np2k_compiler"))
import qdata_codec as qc

BL = {
    "VEH": ROOT / "repos/expeed7-models/e7_weights/neupro_s/qdata_vehicle.bin",
    "ANI": ROOT / "repos/expeed7-models/e7_weights/neupro_s/qdata_animal.bin",
    "QVEH": ROOT / "repos/expeed7-models/optimized_models/neupro_s/QDATA_VEH.BIN",
    "QANI": ROOT / "repos/expeed7-models/optimized_models/neupro_s/QDATA_ANI.BIN",
}

def u32(b,o): return struct.unpack_from("<I",b,o)[0]

for tag,p in BL.items():
    raw = p.read_bytes()
    m = qc.parse_qdata(raw)
    w = m.weights_raw
    print("="*90)
    print(tag, len(w), m.header.weights_size)
    print("prologue 0x00..0x60:")
    for o in range(0, 0x60, 0x10):
        print(f"  {o:04x}: " + " ".join(f"{u32(w,o+i):08x}" for i in range(0,16,4)))
    print("records 0x50 + 0x2C*k:")
    for k in range(8):
        o = 0x50 + 0x2C*k
        vals = struct.unpack_from("<11I", w, o)
        print(f"  rec{k} @0x{o:03x}: " + " ".join(f"{v:#x}" for v in vals))
    print("0x1B0..0x2C0 secondary table:")
    for o in range(0x1B0, 0x2C0, 0x10):
        print(f"  {o:04x}: " + " ".join(f"{u32(w,o+i):08x}" for i in range(0,16,4)))
    print("first payload bytes 0x2C0:")
    print("  " + w[0x2C0:0x2C0+32].hex(" "))
