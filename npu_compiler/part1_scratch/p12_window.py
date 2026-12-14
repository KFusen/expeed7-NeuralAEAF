#!/usr/bin/env python3
"""Stronger: every (o,i) kernel's 7 zeros must be the complement of an
axis-aligned 3x3 window in (ky,kx); report the window."""
import struct, sys, itertools
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "selftrain" / "np2k_compiler"))
import qdata_codec as qc
p=ROOT/"repos/expeed7-models/e7_weights/neupro_s/qdata_vehicle.bin"
raw=p.read_bytes(); m=qc.parse_qdata(raw); w=m.weights_raw

def build(a, co, ci, axes, sizes):
    shape=sizes
    grids=np.indices(shape,sparse=True)
    coord={ax:g for ax,g in zip(axes,grids)}
    def combine(x1,x2,n2):
        if x1 in coord and x2 in coord:
            return coord[x1]*n2+coord[x2]
        if x1 in coord: return coord[x1]
        if x2 in coord: return coord[x2]
        return 0
    O=combine('O1','O2', sizes[axes.index('O2')] if 'O2' in axes else 1)
    I=combine('I1','I2', sizes[axes.index('I2')] if 'I2' in axes else 1)
    lin=np.zeros((co,ci,4,4),dtype=np.int64)
    Oarr=np.broadcast_to(O,shape).ravel(); Iarr=np.broadcast_to(I,shape).ravel()
    Karr=np.broadcast_to(coord['K'],shape).ravel(); Jarr=np.broadcast_to(coord['J'],shape).ravel()
    lin[Oarr,Iarr,Karr,Jarr]=np.arange(len(Oarr))
    return lin

a=np.frombuffer(w,dtype="<i2",count=768,offset=0x2C0); z=(a==0)
co,ci=16,3
for o1 in (1,2,4,8,16):
  o2=co//o1
  for i1 in (1,3):
    i2=ci//i1
    bs={'O1':o1,'O2':o2,'I1':i1,'I2':i2,'K':4,'J':4}
    for perm in itertools.permutations(bs):
        sizes=[bs[x] for x in perm]
        lin=build(a,co,ci,list(perm),sizes)
        masks=set()
        ok=True
        for o in range(co):
            for i in range(ci):
                msk=tuple(np.nonzero(z[lin[o,i]].reshape(4,4))[0].tolist())  # zero (ky,kx) positions? flatten
                # want zeros = complement of a 3x3 window
                nz=z[lin[o,i]].reshape(4,4)
                # nonzero positions
                pos=set(map(tuple,np.argwhere(~nz)))
                # 3x3 window?
                good=False
                for dy in (0,1):
                    for dx in (0,1):
                        win={(dy+ky,dx+kx) for ky in range(3) for kx in range(3)}
                        if pos==win: good=True; wpos=(dy,dx)
                if not good: ok=False; break
                masks.add(wpos)
            if not ok: break
        if ok:
            # strip size-1 dims
            eff=[(ax,sz) for ax,sz in zip(perm,sizes) if sz!=1]
            print("MATCH", eff, "3x3 window at",masks)
