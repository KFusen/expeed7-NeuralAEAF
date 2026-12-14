#!/usr/bin/env python3
"""Exact zero-set forensics of the 1x1 head tensors."""
import struct, sys
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "selftrain" / "np2k_compiler"))
import qdata_codec as qc
p=ROOT/"repos/expeed7-models/e7_weights/neupro_s/qdata_vehicle.bin"
raw=p.read_bytes(); m=qc.parse_qdata(raw); w=m.weights_raw

def show(off,co,ci,label):
    span=((co+3)//4*4)*ci
    a=np.frombuffer(w,dtype="<i2",count=span,offset=off); z=(a==0)
    zi=np.nonzero(z)[0]
    print(f"== {label} off=0x{off:x} co={co} ci={ci} span={span} zeros={len(zi)}")
    print("  first zeros:",zi[:24].tolist())
    print("  last zeros:",zi[-24:].tolist())
    print("  zero idx mod 8 counts:",np.bincount(zi%8,minlength=8).tolist())
    print("  zero idx mod 16 counts:",np.bincount(zi%16,minlength=16).tolist())
    print("  zero idx mod 28 counts:",np.bincount(zi%28,minlength=28).tolist())
    print("  zero idx // 128 hist:",np.bincount(zi//128).tolist())
    print("  last 64 bitmap:",''.join('.' if v else '#' for v in z[-64:]))
    # candidate: plain OIHW -> zeros in o>=co
    cand_plain=set(range(co*ci,span))
    print("  plain-OIHW padding match:",set(zi.tolist())==cand_plain)
    # candidate: O tiled by T, O_pad=align4(co), layout ((o//T)*ci+i)*T+(o%T)
    for T in (2,4,8,16):
        pos=set()
        for o in range(co,((co+T-1)//T)*T):
            for i in range(ci):
                idx=((o//T)*ci+i)*T+(o%T)
                if idx<span: pos.add(idx)
        if set(zi.tolist())==pos:
            print(f"  O-tiled T={T} padding match")
        else:
            inter=len(set(zi.tolist())&pos)
            print(f"  O-tiled T={T}: expected {len(pos)} got overlap {inter}")

show(0x3e3c0+0x7f160,26,128,"VEH head0 layer13")
show(0xc1600+0x36ab0,26,128,"VEH head1 layer19")
