#!/usr/bin/env python3
"""Axis-order / padding forensics on the 4x4-stored layers."""
import struct, sys
import numpy as np
from pathlib import Path
from collections import Counter
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "selftrain" / "np2k_compiler"))
import qdata_codec as qc

BL = {
 "VEH": ROOT/"repos/expeed7-models/e7_weights/neupro_s/qdata_vehicle.bin",
 "ANI": ROOT/"repos/expeed7-models/e7_weights/neupro_s/qdata_animal.bin",
 "QVEH": ROOT/"repos/expeed7-models/optimized_models/neupro_s/QDATA_VEH.BIN",
 "QANI": ROOT/"repos/expeed7-models/optimized_models/neupro_s/QDATA_ANI.BIN",
}
# (name, weight_off, C_out, C_in)
LAYERS = [
 ("layer1-conv",0x2C0,16,3),
 ("layer2-conv",0x990,16,16),
 ("layer4-conv",0x3D30,32,16),
]

for tag,p in BL.items():
    raw=p.read_bytes(); m=qc.parse_qdata(raw); w=m.weights_raw
    print("="*110); print(tag)
    for name,off,co,ci in LAYERS:
        n=co*ci*16
        a=np.frombuffer(w,dtype="<i2",count=n,offset=off)
        nz=(a!=0)
        print(f"\n-- {name} C_out={co} C_in={ci} elems={n} nonzero={nz.sum()} zeros={n-nz.sum()}")
        # zero mask per 16-element block (assume OIHW, block=16)
        blocks=a.reshape(-1,16)
        pats=Counter()
        for b in blocks:
            pats[tuple(np.nonzero(b==0)[0].tolist())]+=1
        print("   16-elem block zero-position patterns (top 6):")
        for pat,c in pats.most_common(6):
            print(f"      {pat} x{c}")
        # zero mask per 4-element block (assume OHWI: spatial-major, I inside)
        blocks4=a.reshape(-1,4)
        pats4=Counter()
        for b in blocks4:
            pats4[tuple(np.nonzero(b==0)[0].tolist())]+=1
        print("   4-elem block zero-position patterns (top 6):")
        for pat,c in pats4.most_common(6):
            print(f"      {pat} x{c}")
        # per (o,i) 16-run, list nonzero ky,kx assuming row-major 4x4
        print("   first O-block (o=0) raw 16*i int16 (i=0..min(ci,2)):")
        for i in range(min(ci,3)):
            vec=a[i*16:(i+1)*16]
            print("     i=%d: "%i + " ".join(f"{v:6d}" for v in vec))
        # Try candidate zero coordinate for OIHW with 3x3 at (dy,dx)
        for dy in (0,1):
            for dx in (0,1):
                zpos=set()
                for ky in range(4):
                    for kx in range(4):
                        if not (dy<=ky<dy+3 and dx<=kx<dx+3):
                            zpos.add(ky*4+kx)
                # check every block of 16 has zeros exactly at zpos
                mask=np.ones(n,bool)
                for j in zpos: mask[j::16]=False
                # every masked-in position nonzero? every masked-out zero?
                zero_where_pad = (a[~mask]==0).all()
                nz_where_keep = (a[mask]!=0).all()
                if zero_where_pad or nz_where_keep:
                    print(f"   candidate OIHW 3x3@({dy},{dx}): pad_all_zero={zero_where_pad} keep_all_nonzero={nz_where_keep} padzero_frac={(a[~mask]==0).mean():.4f}")
