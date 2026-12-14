#!/usr/bin/env python3
"""Dump conv descriptor body bytes to find stride/pad fields."""
import struct, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "selftrain" / "np2k_compiler"))
import qdata_codec as qc

for tag,fn in (("VEH","qdata_vehicle.bin"),("ANI","qdata_animal.bin")):
    p=ROOT/"repos/expeed7-models/e7_weights/neupro_s"/fn
    raw=p.read_bytes(); m=qc.parse_qdata(raw); meta=m.meta_raw
    print("="*120); print(tag)
    for c in m.convs:
        b=c.body_off
        body=meta[b:b+0xA8]
        # print first 0x60 in 16-byte rows
        print(f"\n-- {c.name} layout={c.layout} body=0x{b:x} c_out={c.c_out} k={c.kh}x{c.kw}")
        for r in range(0,0x60,0x10):
            chunk=body[r:r+0x10]
            print(f"   +{r:02x}: "+" ".join(f"{x:02x}" for x in chunk))
        print(f"   +0x9d count={struct.unpack_from('<I',body,0x9d)[0] if len(body)>=0xa1 else '?'}")
