#!/usr/bin/env python3
import struct, sys
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "selftrain" / "np2k_compiler"))
import qdata_codec as qc
p=ROOT/"repos/expeed7-models/e7_weights/neupro_s/qdata_vehicle.bin"
raw=p.read_bytes(); m=qc.parse_qdata(raw); w=m.weights_raw

def viz(off,n,title,rowlen=64):
    a=np.frombuffer(w,dtype="<i2",count=n,offset=off)
    z=(a==0)
    # 4-group symbol
    sym={():'+',(1,3):'a',(2,3):'b',(1,2,3):'c',(0,):'d',(1,):'e',(2,):'f',(3,):'g'}
    s=''
    for i in range(0,n,4):
        t=tuple(np.nonzero(z[i:i+4])[0].tolist())
        s+=sym.get(t,'?')
    print(f"\n### {title}: 4-group symbols (each symbol = 4 int16; '+'=all nonzero)")
    for i in range(0,len(s),rowlen):
        print(f"{i*4:4d}: {s[i:i+rowlen]}")

viz(0x2C0,768,"layer1-conv",48)
viz(0x990,4096,"layer2-conv (first 1920)",48)
viz(0x3D30,8192,"layer4-conv (first 1920)",48)
