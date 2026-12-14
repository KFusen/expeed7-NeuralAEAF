import struct, sys
from csdis import *

def adrp_refs(target, lo=0, hi=None):
    """find adrp+add/ldr pairs resolving to target"""
    hi = hi or len(DATA)
    out = []
    for o in range(lo, hi - 7, 4):
        w = struct.unpack_from("<I", DATA, o)[0]
        if (w & 0x9F000000) != 0x90000000:
            continue
        # adrp
        immlo = (w >> 29) & 3
        immhi = (w >> 5) & 0x7FFFF
        imm = (immhi << 2) | immlo
        if imm & (1 << 20):
            imm -= 1 << 21
        pc = (o + BASE)
        page = (pc & ~0xFFF) + (imm << 12)
        w2 = struct.unpack_from("<I", DATA, o + 4)[0]
        # add imm12 (64-bit)  : 1001000100 imm12 Rn Rd
        if (w2 & 0xFFC00000) == 0x91000000:
            imm12 = (w2 >> 10) & 0xFFF
            sh = (w2 >> 22) & 1
            v = page + (imm12 << (12 if sh else 0))
            if v == target:
                out.append((pc, 'add'))
        elif (w2 & 0xFFC00000) == 0xF9400000:
            imm12 = (w2 >> 10) & 0xFFF
            v = page + imm12 * 8
            if v == target:
                out.append((pc, 'ldr'))
    return out

if __name__ == "__main__":
    t = int(sys.argv[1], 16)
    for pc, k in adrp_refs(t):
        print(f"ref {k} at 0x{pc:X} (file 0x{off(pc):X})")
