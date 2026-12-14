#!/usr/bin/env python3
"""Use per-channel scale vs max|int16| consistency to identify dense-layer layout."""
import struct, sys
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "selftrain" / "np2k_compiler"))
import qdata_codec as qc
p=ROOT/"repos/expeed7-models/e7_weights/neupro_s/qdata_vehicle.bin"
raw=p.read_bytes(); m=qc.parse_qdata(raw); w=m.weights_raw

def analyze(label, woff, co, ci, K, scale_off, stencil=None):
    a=np.frombuffer(w,dtype="<i2",count=co*ci*K*K,offset=woff)
    scales=np.frombuffer(w,dtype="<f4",count=co,offset=scale_off).astype(np.float64)
    print(f"\n== {label} C_out={co} C_in={ci} K={K}")
    # candidate A: plain OIHW contiguous
    A=a.reshape(co,ci,K*K)
    if stencil is not None:
        A=A[:,:,stencil]
    maxa=np.abs(A).max(axis=(1,2)).astype(np.float64)
    # candidate B: 8-channel tiled
    B=np.zeros((co,ci,K*K),dtype=np.int16)
    for o in range(co):
        for i in range(ci):
            for ky in range(K):
                for kx in range(K):
                    idx=(((o//8)*ci+i)*K+ky)*(8*K)+(o%8)*K+kx
                    B[o,i,ky*K+kx]=a[idx]
    if stencil is not None:
        B=B[:,:,stencil]
    maxb=np.abs(B).max(axis=(1,2)).astype(np.float64)
    for nm,mx in (("OIHW",maxa),("TILED8",maxb)):
        prod=scales*np.maximum(mx,1)
        # robust coefficient of variation
        cv=np.std(prod)/np.mean(prod)
        print(f"  {nm:6s}: scale*max|w| mean={prod.mean():.6g} cv={cv:.4f} "
              f"min={prod.min():.4g} max={prod.max():.4g}")
    print("  scales[:6]",scales[:6])

# layer3: woff 0x2a60, scale at 0x3c60 (from summary)
analyze("layer3",0x2a60,16,16,3,0x3c60)
# layer5: woff 0x7ed0, scale 0xc6d0
analyze("layer5",0x7ed0,32,32,3,0xc6d0)
# layer1: woff 0x2c0, scale 0x8c0, stencil
stencil=[0,1,2,3,4,6,8,9,12]
analyze("layer1",0x2c0,16,3,4,0x8c0,stencil)
# layer9: woff 0x1a550, scale 0x2c550
analyze("layer9",0x1a550,64,64,3,0x2c550)
