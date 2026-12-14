#!/usr/bin/env python3
"""Verify the 8-channel-tiled layout and the 9-of-16 stencil; inspect head padding."""
import struct, sys
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "selftrain" / "np2k_compiler"))
import qdata_codec as qc

BL = {
 "VEH": (ROOT/"repos/expeed7-models/e7_weights/neupro_s/qdata_vehicle.bin", 0x2C0,0x990,0x3D30),
 "ANI": (ROOT/"repos/expeed7-models/e7_weights/neupro_s/qdata_animal.bin", 0x2C0,0x990,0x3D30),
 "QVEH": (ROOT/"repos/expeed7-models/optimized_models/neupro_s/QDATA_VEH.BIN", 0x2C0,0x990,0x3D30),
 "QANI": (ROOT/"repos/expeed7-models/optimized_models/neupro_s/QDATA_ANI.BIN", 0x2C0,0x990,0x3D30),
}
LAYERS=[("layer1",0x2C0,16,3,4),("layer2",0x990,16,16,4),("layer4",0x3D30,32,16,4)]

def off_tiled(o,i,ky,kx,CI,K,O2=8):
    return (((o//O2)*CI + i)*K + ky)*(O2*K) + (o%O2)*K + kx

for tag,(p,*_) in BL.items():
    raw=p.read_bytes(); m=qc.parse_qdata(raw); w=m.weights_raw
    print("="*100); print(tag)
    for name,off,co,ci,K in LAYERS:
        a=np.frombuffer(w,dtype="<i2",count=co*ci*K*K,offset=off); z=(a==0)
        masks={}; bad=[]
        for o in range(co):
            for i in range(ci):
                idx=[off_tiled(o,i,ky,kx,ci,K) for ky in range(K) for kx in range(K)]
                v=z[idx]
                masks.setdefault(tuple(np.nonzero(v)[0].tolist()),0)
                masks[tuple(np.nonzero(v)[0].tolist())]+=1
        print(f"\n-- {name} C_out={co} C_in={ci} k={K}: zero masks (16-cell stencil):")
        for kk,c in sorted(masks.items(),key=lambda x:-x[1])[:6]:
            print(f"   zeros at {kk} x{c}")
    # Head tensors: find via parse (need offsets). Use known section bases for VEH/ANI.
    # layer13 offset = S1 + rec3.off0
    # derive from parse later; hardcode known VEH/ANI values:
    heads = {"VEH":[(0x3e3c0+0x7f160,26,128,1),(0xc1600+0x36ab0,26,128,1)],
             "ANI":[(0x3e3c0+0x7f160,30,128,1),(0xc1a40+0x3fc80,30,96,1)],
             "QVEH":[(0x3e3c0+0x7f160,26,128,1),(0xc1600+0x36ab0,26,128,1)],
             "QANI":[(0x3e3c0+0x7f160,30,128,1),(0xc1a40+0x3fc80,30,96,1)]}
    if tag in heads:
        for hi,(off,co,ci,K) in enumerate(heads[tag]):
            span=((co+3)//4*4)*ci*K*K
            a=np.frombuffer(w,dtype="<i2",count=span,offset=off); z=(a==0)
            print(f"   head{hi} off=0x{off:x} C_out={co} C_in={ci} span={span} elems zeros={int(z.sum())}")
            # zero runs
            runs=[]; s=None
            for j,v in enumerate(z):
                if v and s is None: s=j
                if not v and s is not None: runs.append((s,j-s)); s=None
            if s is not None: runs.append((s,len(z)-s))
            print("     zero runs (start,len) largest:", sorted(runs,key=lambda r:-r[1])[:8])
