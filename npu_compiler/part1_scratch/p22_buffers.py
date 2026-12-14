#!/usr/bin/env python3
"""Which sub-buffers of each record change between stock and optimized?"""
import struct, sys
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "selftrain" / "np2k_compiler"))
import qdata_codec as qc
A=ROOT/"repos/expeed7-models/e7_weights/neupro_s/qdata_vehicle.bin"
B=ROOT/"repos/expeed7-models/optimized_models/neupro_s/QDATA_VEH.BIN"
ra=A.read_bytes(); rb=B.read_bytes(); m=qc.parse_qdata(ra)
w=ra[0x40+m.header.meta_size:0x40+m.header.meta_size+m.header.weights_size]
v=rb[0x40+m.header.meta_size:0x40+m.header.meta_size+m.header.weights_size]
def u32(b,o): return struct.unpack_from("<I",b,o)[0]
recs=[]
for k in range(8):
    o=0x50+0x2C*k; recs.append(list(struct.unpack_from("<11I",w,o)))
for k,r in enumerate(recs):
    nxt=recs[k+1][0] if k+1<len(recs) else 0x2c890
    segs=[("w",r[0],r[1]),("A",r[1],r[2]),("B",r[2],r[3]),("C",r[3],r[4]),("D",r[4],r[5]),("E",r[5],r[7]),("F",r[7],nxt)]
    print(f"rec{k} C={m.convs[k].c_out}")
    for nm,a,b in segs:
        da=w[a:b]; db=v[a:b]
        nd=int(np.count_nonzero(np.frombuffer(da,np.uint8)!=np.frombuffer(db,np.uint8)))
        print(f"   {nm} [0x{a:x},0x{b:x}) len={b-a:6d} changed={nd:6d}  head_bytes={da[:8].hex()}")
