#!/usr/bin/env python3
"""Parse continuation sections S1/S2 for all blobs; derive per-layer C_in/k."""
import struct, sys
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
def u32(b,o): return struct.unpack_from("<I",b,o)[0]

for tag,p in BL.items():
    raw=p.read_bytes(); m=qc.parse_qdata(raw); w=m.weights_raw
    print("="*110); print(tag)
    s0_next = u32(w,0x34)+0x20
    # find continuation magic offsets
    magics=[i for i in range(0x100,len(w)-4) if w[i:i+4]==b"\x5a\xa5\xa5\x5a"]
    print("magics",[hex(x) for x in magics], "s0_next",hex(s0_next))
    S=[0]+[x-0x3C for x in magics]
    for si,base in enumerate(S):
        if base+0x40>len(w): continue
        count = u32(w,base+0x08) if si>0 else 8
        print(f" section{si} base=0x{base:x} hdr_count=0x{count:x} next=0x{u32(w,base+0x34):x}")
        # guess nrec from payload start: find first record off0 == distance to first data?
        recs=[]
        for k in range(8):
            o=base+0x50+0x2C*k
            if o+0x2C>len(w): break
            v=list(struct.unpack_from("<11I",w,o))
            if not (0 < v[0] < len(w)) or v[1]<=v[0] or v[1]>len(w): break
            recs.append(v)
        # payload start = min off0
        if recs:
            print("   payload_start(min off0)=0x%x ; rec0=%s"%(min(r[0] for r in recs), recs[0]))
        for k,v in enumerate(recs):
            span=v[1]-v[0]
            print(f"   r{k}: off0=0x{v[0]:06x} wspan=0x{span:06x} ({span:,}) "
                  f"bufs={[hex(v[j]-v[j-1]) for j in range(2,6)]} "
                  f"a1={hex(v[7]-v[5])} blk=0x{v[8]:x} n={v[9]} tbl=0x{v[10]:x}")
