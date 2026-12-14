#!/usr/bin/env python3
"""Find the true kernel-slot phase in the 4x4-stored tensors."""
import struct, sys
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "selftrain" / "np2k_compiler"))
import qdata_codec as qc
p=ROOT/"repos/expeed7-models/e7_weights/neupro_s/qdata_vehicle.bin"
raw=p.read_bytes(); m=qc.parse_qdata(raw); w=m.weights_raw

def search(off,n,co,ci,name):
    a=np.frombuffer(w,dtype="<i2",count=n,offset=off)
    z=(a==0)
    print(f"\n== {name} n={n}")
    for period in (128,192,256,64):
        if n%period: continue
        best=[]
        for s in range(0,period-15):
            for dy in range(2):
                for dx in range(2):
                    pset=set()
                    for ky in range(3):
                        for kx in range(3):
                            pset.add((dy+ky)*4+(dx+kx))
                    ok=True
                    for blk in range(n//period):
                        win=z[blk*period+s:blk*period+s+16]
                        if len(win)<16: ok=False;break
                        nz=set(np.nonzero(~win)[0].tolist())
                        if nz!=pset: ok=False;break
                    if ok: best.append((s,dy,dx))
        if best:
            print(f"  period={period} true kernel slots at start s (mod period): {best[:8]}")

search(0x2C0,768,16,3,"layer1")
search(0x990,4096,16,16,"layer2")
search(0x3D30,8192,32,16,"layer4")
