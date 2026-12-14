#!/usr/bin/env python3
"""Brute-force axis-order candidates for the 4x4-stored layers."""
import struct, sys, itertools
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "selftrain" / "np2k_compiler"))
import qdata_codec as qc

BL = {
 "VEH": ROOT/"repos/expeed7-models/e7_weights/neupro_s/qdata_vehicle.bin",
 "ANI": ROOT/"repos/expeed7-models/e7_weights/neupro_s/qdata_animal.bin",
 "QVEH": ROOT/"repos/expeed7-models/optimized_models/neupro_s/QDATA_VEH.BIN",
 "QANI": ROOT/"repos/expeed7-models/optimized_models/neupro_s/QDATA_ANI.BIN",
}
LAYERS = [
 ("layer1-conv",0x2C0,16,3),
 ("layer2-conv",0x990,16,16),
 ("layer4-conv",0x3D30,32,16),
]
AXES="OIKJ"   # K=ky, J=kx

for tag,p in BL.items():
    raw=p.read_bytes(); m=qc.parse_qdata(raw); w=m.weights_raw
    print("="*100); print(tag)
    for name,off,co,ci in LAYERS:
        n=co*ci*16
        a=np.frombuffer(w,dtype="<i2",count=n,offset=off)
        z=(a==0)
        print(f"\n-- {name} C_out={co} C_in={ci}")
        for perm in itertools.permutations(AXES):
            # shape in storage order = perm; assume row-major
            shape=tuple({"O":co,"I":ci,"K":4,"J":4}[ax] for ax in perm)
            if int(np.prod(shape))!=n: continue
            try:
                zz=z.reshape(shape)
            except Exception:
                continue
            # move O,I to front, K,J last
            src=[perm.index(x) for x in "OIKJ"]
            zz2=np.transpose(zz,src)
            counts=zz2.reshape(co,ci,16).sum(axis=2)
            if (counts==7).all():
                # check the 7 zero positions are the same 3x3 window for all o,i
                masks=set()
                for o in range(co):
                    for i in range(ci):
                        masks.add(tuple(np.nonzero(zz2[o,i].reshape(4,4).ravel())[0].tolist()))
                print(f"   *** MATCH perm={''.join(perm)}  zero masks={masks}")
            else:
                uniq=np.unique(counts)
                if len(uniq)<=6:
                    print(f"   perm={''.join(perm)} zero-counts per (o,i): {uniq}")
