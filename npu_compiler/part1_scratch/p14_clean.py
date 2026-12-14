#!/usr/bin/env python3
"""Clean search: find any axis layout (optionally split O/I) where every
(o,i) kernel has exactly 7 zeros and the zero mask is identical."""
import struct, sys, itertools
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "selftrain" / "np2k_compiler"))
import qdata_codec as qc
p=ROOT/"repos/expeed7-models/e7_weights/neupro_s/qdata_vehicle.bin"
raw=p.read_bytes(); m=qc.parse_qdata(raw); w=m.weights_raw

def linmap(co,ci,order,sizes):
    grids=np.indices(sizes,sparse=True)
    coord={lab:g for lab,g in zip(order,grids)}
    def dim(prefix):
        if prefix+'1' in coord and prefix+'2' in coord:
            s2=sizes[order.index(prefix+'2')]
            return coord[prefix+'1']*s2+coord[prefix+'2']
        for q in (prefix+'1',prefix+'2'):
            if q in coord: return coord[q]
        return np.zeros(sizes,dtype=int)
    O=dim('O'); I=dim('I')
    lin=np.zeros((co,ci,4,4),dtype=np.int64)
    lin[np.broadcast_to(O,sizes).ravel(),np.broadcast_to(I,sizes).ravel(),
        np.broadcast_to(coord['K'],sizes).ravel(),np.broadcast_to(coord['J'],sizes).ravel()]=np.arange(int(np.prod(sizes)))
    return lin

def check(a,co,ci,order,sizes):
    lin=linmap(co,ci,order,sizes)
    z=(a==0)
    first=None
    for o in range(co):
        for i in range(ci):
            mk=z[lin[o,i]]
            if mk.sum()!=7: return None
            if first is None: first=mk.copy()
            elif not np.array_equal(first,mk): return None
    return first

for tag,off,co,ci in (("L1",0x2C0,16,3),("L2",0x990,16,16),("L4",0x3D30,32,16)):
    a=np.frombuffer(w,dtype="<i2",count=co*ci*16,offset=off)
    print("="*70,tag)
    matches=[]
    for o1 in (1,2,4,8,16):
        o2=co//o1
        if o1*o2!=co: continue
        for i1 in (1,2,4,8,16):
            i2=ci//i1
            if i1*i2!=ci: continue
            bs={'O1':o1,'O2':o2,'I1':i1,'I2':i2,'K':4,'J':4}
            for perm in itertools.permutations(bs):
                sizes=[bs[x] for x in perm]
                mk=check(a,co,ci,list(perm),sizes)
                if mk is not None:
                    eff=tuple((ax,sz) for ax,sz in zip(perm,sizes) if sz!=1)
                    matches.append((eff,mk.copy()))
    seen=set()
    for eff,mk in matches:
        key=str(mk.tobytes())+str(eff)
        print("MATCH",eff)
        print("   "+" / ".join("".join('.' if v else '#' for v in row) for row in mk.reshape(4,4)))
        if len(seen)>8: break
        seen.add(key)
    print(" total matches",len(matches))
