#!/usr/bin/env python3
"""Tabulate conv-body fields to locate stride/pad."""
import struct, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "selftrain" / "np2k_compiler"))
import qdata_codec as qc

for tag,fn in (("VEH","qdata_vehicle.bin"),):
    raw=(ROOT/"repos/expeed7-models/e7_weights/neupro_s"/fn).read_bytes()
    m=qc.parse_qdata(raw); meta=m.meta_raw
    print(tag)
    hdr="name             c_out  " + " ".join(f"+{o:02x}" for o in range(0x40,0x54))
    print(hdr)
    for c in m.convs:
        b=c.body_off; bs=meta[b+0x40:b+0x54]
        print(f"{c.name:<16s} {c.c_out:5d}  " + " ".join(f"{x:02x}" for x in bs))
    print()
    # u32 fields at selected offsets
    offs=[0x00,0x04,0x08,0x0c,0x10,0x14,0x18,0x1c,0x22,0x26,0x2a,0x2e,0x32,0x36,0x3a,0x9d]
    print("u32 fields:")
    print("name             " + " ".join(f"+{o:02x}      " for o in offs))
    for c in m.convs:
        b=c.body_off
        vals=[]
        for o in offs:
            vals.append(f"{struct.unpack_from('<I',meta,b+o)[0]:08x}")
        print(f"{c.name:<16s} " + " ".join(vals))
