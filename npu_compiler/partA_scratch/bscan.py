import struct, sys
from csdis import DATA, BASE, off

def branch_targets(target):
    out = []
    n = (len(DATA) - 4) // 4
    W = struct.unpack_from("<%dI" % n, DATA, 0)
    for i, w in enumerate(W):
        op = w & 0xFC000000
        if op in (0x14000000, 0x94000000):
            imm = w & 0x03FFFFFF
            if imm & 0x02000000:
                imm -= 0x04000000
            t = (i * 4 + BASE) + imm * 4
            if t == target:
                out.append((i * 4 + BASE, 'b' if op == 0x14000000 else 'bl'))
        elif (w & 0xFF000010) == 0x54000000:  # b.cond
            imm = (w >> 5) & 0x7FFFF
            if imm & 0x40000:
                imm -= 0x80000
            t = (i * 4 + BASE) + imm * 4
            if t == target:
                out.append((i * 4 + BASE, 'b.cond'))
    return out

if __name__ == "__main__":
    for a in sys.argv[1:]:
        t = int(a, 16)
        print(f"--- refs to 0x{t:X}")
        for va, k in branch_targets(t):
            print(f"  0x{va:X} {k} (file 0x{off(va):X})")
