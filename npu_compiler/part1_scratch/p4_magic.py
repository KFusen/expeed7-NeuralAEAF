#!/usr/bin/env python3
import struct, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "selftrain" / "np2k_compiler"))
import qdata_codec as qc
p=ROOT/"repos/expeed7-models/e7_weights/neupro_s/qdata_vehicle.bin"
raw=p.read_bytes(); m=qc.parse_qdata(raw); w=m.weights_raw
def u32(b,o): return struct.unpack_from("<I",b,o)[0]
def dump(o,n,label):
    print(f"--- {label} @0x{o:x} n=0x{n:x}")
    for i in range(0,n,0x10):
        chunk=w[o+i:o+i+0x10]
        hexs=" ".join(f"{b:02x}" for b in chunk)
        ints=" ".join(f"{u32(w,o+i+j):08x}" for j in range(0,min(16,len(chunk)),4))
        print(f"  {o+i:06x}: {hexs:<47s} | {ints}")
dump(0x3e3b0,0x140,"magic1 header")
dump(0xc15f0,0x140,"magic2 header")
# probe expected tensor sizes with changed clusters inside
# search for runs of int16
