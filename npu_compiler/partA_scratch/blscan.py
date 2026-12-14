import struct, sys
from csdis import *

def bl_targets(lo=0, hi=None):
    """scan for BL imm26 targeting range; BL opcode 100101 imm26"""
    hi = hi or len(DATA)
    res = {}
    for o in range(lo, hi - 3, 4):
        w = struct.unpack_from("<I", DATA, o)[0]
        if (w & 0xFC000000) == 0x94000000:
            imm = w & 0x03FFFFFF
            if imm & 0x02000000:
                imm -= 0x04000000
            t = (o + BASE) + imm * 4
            res.setdefault(t, []).append(o + BASE)
    return res

def callers_of(target):
    tbl = bl_targets()
    return tbl.get(target, [])

if __name__ == "__main__":
    t = int(sys.argv[1], 16)
    cs = callers_of(t)
    print(f"callers of 0x{t:X}: {len(cs)}")
    for c in cs:
        print(f"  0x{c:X} (file 0x{off(c):X})")
