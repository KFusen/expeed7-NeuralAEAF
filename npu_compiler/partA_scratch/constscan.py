import struct, sys
from capstone import *
from csdis import DATA, BASE, off

md = Cs(CS_ARCH_ARM64, CS_MODE_ARM)
md.detail = True

def find_const(target, lo=0, hi=None):
    """Linear scan building constants via movz/movk/movn; invalidate on other writes."""
    hi = hi or len(DATA) - 4
    hits = []
    regs = {}  # reg id -> value
    for o in range(lo, hi, 4):
        w = struct.unpack_from("<I", DATA, o)[0]
        va = o + BASE
        op = w & 0x7F800000
        # movz/movn: 0x52800000/0x12800000 (32-bit), 0xD2800000/0x92800000 (64)
        top = w & 0x1F800000
        if (w & 0x1F800000) in (0x12800000, 0x52800000):
            hw = (w >> 21) & 3
            imm = (w >> 5) & 0xFFFF
            rd = w & 0x1F
            val = imm << (hw * 16)
            regs[rd] = (val, w & 0x80000000 != 0, 32 if (w & 0x80000000) == 0 else 64)
            if not (w & 0x80000000) and val == target:
                hits.append((va, 'movz'))
            continue
        if (w & 0x1F800000) in (0x72800000, 0xB2800000):  # movk
            hw = (w >> 21) & 3
            imm = (w >> 5) & 0xFFFF
            rd = w & 0x1F
            if rd in regs:
                v, neg, sz = regs[rd]
                mask = ~(0xFFFF << (hw * 16))
                v = (v & mask) | (imm << (hw * 16))
                regs[rd] = (v, neg, sz)
                if v == target:
                    hits.append((va, 'movk'))
            continue
        # other instruction: invalidate written regs
        try:
            ins = next(md.disasm(DATA[o:o+4], va))
        except StopIteration:
            continue
        try:
            _, wr = ins.regs_access()
        except Exception:
            regs.clear()
            continue
        for r in wr:
            n = md.reg_name(r)
            for cand in list(regs):
                if md.reg_name(cand) == n:
                    del regs[cand]
    return hits

if __name__ == "__main__":
    t = int(sys.argv[1], 16)
    hs = find_const(t)
    print(f"const 0x{t:X}: {len(hs)} hits")
    for va, k in hs:
        print(f"  0x{va:X} {k} (file 0x{off(va):X})")
