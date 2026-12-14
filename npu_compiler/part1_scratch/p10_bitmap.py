#!/usr/bin/env python3
import struct, sys
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "selftrain" / "np2k_compiler"))
import qdata_codec as qc
p=ROOT/"repos/expeed7-models/e7_weights/neupro_s/qdata_vehicle.bin"
raw=p.read_bytes(); m=qc.parse_qdata(raw); w=m.weights_raw
a=np.frombuffer(w,dtype="<i2",count=768,offset=0x2C0)
z=(a==0)
print("first 128 zero bitmap:")
for rl,name in ((8,"8x16"),(16,"16x8"),(4,"4x32"),(32,"32x4")):
    print(f"-- reshape {name}")
    for r in range(128//rl):
        row=z[r*rl:(r+1)*rl]
        print("   "+"".join('.' if v else '#' for v in row))
    break
print("\nfirst 128 as 8 rows x16 (period=128):")
for r in range(8):
    row=z[r*16:(r+1)*16]
    print(f"  slot{r}: "+"".join('.' if v else '#' for v in row))
print("\nnonzero values of first 128:")
print(a[:128])
