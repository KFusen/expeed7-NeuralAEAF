#!/usr/bin/env python3
"""Print graph token trailers as u32 words."""
import struct, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "selftrain" / "np2k_compiler"))
import qdata_codec as qc
raw=(ROOT/"repos/expeed7-models/e7_weights/neupro_s/qdata_vehicle.bin").read_bytes()
m=qc.parse_qdata(raw); meta=m.meta_raw
toks=[t for t in m.strings if t.off<0x1100]
print("count",len(toks))
for i,t in enumerate(toks):
    end=t.off+t.size
    nxt=toks[i+1].off if i+1<len(toks) else 0x10c6
    tr=meta[end:nxt]
    words=[]
    for j in range(0,len(tr)-3,4):
        words.append(struct.unpack_from('<I',tr,j)[0])
    print(f"{i:3d} off=0x{t.off:04x} end=0x{end:04x} gap={nxt-end:2d} {t.text!r:42s} words={[hex(w) for w in words]}")
