#!/usr/bin/env python3
"""Dump the per-layer descriptor blocks (off[8], table entries)."""
import struct, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "selftrain" / "np2k_compiler"))
import qdata_codec as qc

p = ROOT / "repos/expeed7-models/e7_weights/neupro_s/qdata_vehicle.bin"
raw = p.read_bytes(); m = qc.parse_qdata(raw); w = m.weights_raw

def u32(b,o): return struct.unpack_from("<I",b,o)[0]
def dump(o,n,label):
    print(f"--- {label} @0x{o:x} n=0x{n:x}")
    for i in range(0,n,0x10):
        chunk=w[o+i:o+i+0x10]
        ints=" ".join(f"{u32(w,o+i+j):08x}" for j in range(0,min(16,len(chunk)),4))
        hexs=" ".join(f"{b:02x}" for b in chunk)
        print(f"  {o+i:06x}: {hexs:<47s} | {ints}")

# rec0 block and table entries
dump(0x2c890,0x50,"rec0 off[8] pre")
dump(0x2c8e0,0x50,"table[0] hdr")
dump(0x2c930,0x50,"table[1] hdr")
dump(0x2c980,0x100,"payload after")
# second block start
dump(0x2d110,0x120,"end of block0 / block1 pre")

# search for 5aa5a55a occurrences
import re
for mm in re.finditer(b"\x5a\xa5\xa5\x5a", w):
    if mm.start() > 0x300:
        print("MAGIC at", hex(mm.start()))
