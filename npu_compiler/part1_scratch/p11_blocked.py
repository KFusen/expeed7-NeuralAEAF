#!/usr/bin/env python3
"""Brute-force blocked axis layouts: find one where every (o,i) 3x3 kernel
maps to 16 storage cells with exactly 9 nonzeros."""
import struct, sys, itertools
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "selftrain" / "np2k_compiler"))
import qdata_codec as qc
p=ROOT/"repos/expeed7-models/e7_weights/neupro_s/qdata_vehicle.bin"
raw=p.read_bytes(); m=qc.parse_qdata(raw); w=m.weights_raw

def test(a, co, ci, dims_axes, dims_sizes):
    """dims_axes: list of labels in storage order. labels among
    O1,O2,I1,I2,K,J. returns True if every (o,i) kernel has 9 nonzero."""
    # build index tensor: iterate all dims
    shape=dims_sizes
    idx=np.arange(int(np.prod(shape))).reshape(shape)
    # build mapping: for each storage position, its (o,i,ky,kx)
    # create coordinate grids
    grids=np.indices(shape, sparse=True)
    coord={}
    for ax,g in zip(dims_axes,grids):
        coord[ax]=g
    O = coord.get('O1',0)*(shape[dims_axes.index('O2')] if 'O2' in dims_axes else 1) + coord.get('O2',0) if 'O1' in dims_axes and 'O2' in dims_axes else coord.get('O1',coord.get('O2',0))
    I = coord.get('I1',0)*(shape[dims_axes.index('I2')] if 'I2' in dims_axes else 1) + coord.get('I2',0) if 'I1' in dims_axes and 'I2' in dims_axes else coord.get('I1',coord.get('I2',0))
    # map each (o,i,ky,kx) -> linear idx; verify bijection
    lin=np.zeros((co,ci,4,4),dtype=np.int64)
    # broadcast O and I full
    # Easier: flatten coordinate arrays
    Oarr=np.broadcast_to(O,shape).ravel(); Iarr=np.broadcast_to(I,shape).ravel()
    Karr=np.broadcast_to(coord['K'],shape).ravel(); Jarr=np.broadcast_to(coord['J'],shape).ravel()
    lin[Oarr,Iarr,Karr,Jarr]=np.arange(len(Oarr))
    z=(a==0)
    for o in range(co):
        for i in range(ci):
            vals=z[lin[o,i]]
            if vals.sum()!=7:
                return False,(o,i,int(vals.sum()))
    return True,None

a=np.frombuffer(w,dtype="<i2",count=768,offset=0x2C0)
co,ci=16,3
found=[]
for o1 in (1,2,4,8,16):
    o2=co//o1
    for i1 in (1,3):
        i2=ci//i1
        base_sizes={'O1':o1,'O2':o2,'I1':i1,'I2':i2,'K':4,'J':4}
        axes=list(base_sizes)
        for perm in itertools.permutations(axes):
            sizes=[base_sizes[x] for x in perm]
            ok,info=test(a,co,ci,list(perm),sizes)
            if ok:
                found.append(perm); print("MATCH",perm)
            if len(found)>20: break
        if len(found)>20: break
    if len(found)>20: break
print("total",len(found))
