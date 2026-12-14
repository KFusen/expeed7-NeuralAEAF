#!/usr/bin/env python3
"""Print zero-mask grids for candidate blocked layouts."""
import struct, sys, itertools
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "selftrain" / "np2k_compiler"))
import qdata_codec as qc
p=ROOT/"repos/expeed7-models/e7_weights/neupro_s/qdata_vehicle.bin"
raw=p.read_bytes(); m=qc.parse_qdata(raw); w=m.weights_raw
a=np.frombuffer(w,dtype="<i2",count=768,offset=0x2C0); z=(a==0)
co,ci=16,3

def mask_for_layout(order):
    # order is a list of (label,size), all labels among O,I,K,J (unsplit)
    sizes=[s for _,s in order]
    grids=np.indices(sizes,sparse=True)
    coord={lab:g for (lab,_),g in zip(order,grids)}
    lin=np.zeros((co,ci,4,4),dtype=np.int64)
    lin[np.broadcast_to(coord['O'],sizes).ravel(),np.broadcast_to(coord['I'],sizes).ravel(),
        np.broadcast_to(coord['K'],sizes).ravel(),np.broadcast_to(coord['J'],sizes).ravel()]=np.arange(int(np.prod(sizes)))
    return lin

for order in [ [('I',3),('K',4),('O',16),('J',4)],
               [('O',16),('K',4),('J',4),('I',3)],
               [('I',3),('J',4),('O',16),('K',4)],
               [('K',4),('O',16),('J',4),('I',3)] ]:
    lin=mask_for_layout(order)
    print("layout", [x for x,_ in order])
    for o in range(3):
        for i in range(ci):
            zz=z[lin[o,i]].reshape(4,4)
            print(f"  o{o} i{i}: "+" / ".join("".join('.' if v else '#' for v in row) for row in zz))
    print()
