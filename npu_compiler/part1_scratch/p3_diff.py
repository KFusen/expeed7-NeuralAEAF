#!/usr/bin/env python3
"""Cluster stock<->optimized diffs and dump directory boundaries."""
import struct, sys
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "selftrain" / "np2k_compiler"))
import qdata_codec as qc

P = {
 "VEH": (ROOT/"repos/expeed7-models/e7_weights/neupro_s/qdata_vehicle.bin",
         ROOT/"repos/expeed7-models/optimized_models/neupro_s/QDATA_VEH.BIN"),
 "ANI": (ROOT/"repos/expeed7-models/e7_weights/neupro_s/qdata_animal.bin",
         ROOT/"repos/expeed7-models/optimized_models/neupro_s/QDATA_ANI.BIN"),
}

def u32(b,o): return struct.unpack_from("<I",b,o)[0]

for tag,(a,b) in P.items():
    ra=a.read_bytes(); rb=b.read_bytes()
    m=qc.parse_qdata(ra); w=ra[0x40+m.header.meta_size:][:m.header.weights_size]
    wa=ra[0x40+m.header.meta_size:0x40+m.header.meta_size+m.header.weights_size]
    wb=rb[0x40+m.header.meta_size:0x40+m.header.meta_size+m.header.weights_size]
    d=np.nonzero(np.frombuffer(wa,np.uint8)!=np.frombuffer(wb,np.uint8))[0]
    # cluster with gap>4096
    gaps=np.nonzero(np.diff(d)>4096)[0]
    starts=np.r_[0,gaps+1]; ends=np.r_[gaps,len(d)-1]
    print("="*100); print(tag,"diff bytes",len(d),"weights",len(wa))
    for s,e in zip(starts,ends):
        lo=int(d[s]); hi=int(d[e])
        print(f"  cluster rel 0x{lo:06x}..0x{hi:06x}  ({hi-lo+1:,} B)  nchanged={e-s+1:,}")
    print("  magic positions:", [hex(i) for i in range(len(wa)-4) if wa[i:i+4]==b"\x5a\xa5\xa5\x5a"])
    print("  total diff",len(d))
