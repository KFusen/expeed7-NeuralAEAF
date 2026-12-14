#!/usr/bin/env python3
"""Dump the metadata graph record stream with its numeric fields."""
import struct, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "selftrain" / "np2k_compiler"))
import qdata_codec as qc

for tag,fn in (("VEH","qdata_vehicle.bin"),("ANI","qdata_animal.bin")):
    p=ROOT/"repos/expeed7-models/e7_weights/neupro_s"/fn
    raw=p.read_bytes(); m=qc.parse_qdata(raw); meta=m.meta_raw
    print("="*100); print(tag,"meta",len(meta))
    # walk records from 0x22: each [u32 a][u32 b][u32 len][name]? test
    i=0x10
    print("raw first 0x100:")
    for o in range(0,0x100,0x10):
        print(f"  {o:04x}: "+" ".join(f"{b:02x}" for b in meta[o:o+16]))
    # find all name tokens with printable content and print preceding 12 bytes + next 12
    print("\ntokens in graph region (off<0x1200):")
    for t in m.strings:
        if t.off>0x1300: break
        pre=meta[max(0,t.off-12):t.off]
        print(f"  off=0x{t.off:04x} size={t.size:3d} name={t.text!r:40s} pre={pre.hex(' ')}")
