import struct, sys
from csdis import DATA, BASE, off

def pattern(target, lo=0, hi=None):
    """find movz/movk chains producing target (64-bit), up to 4 insns, same Rd."""
    hi = hi or len(DATA) - 16
    out = []
    tgt = target
    words = struct.unpack_from("<I", DATA, 0)
    n = (hi) // 4
    for i in range(n):
        o = i * 4
        w = struct.unpack_from("<I", DATA, o)[0]
        if (w & 0xFF800000) not in (0xD2800000, 0xF2800000, 0x92800000, 0xB2800000):
            continue
        print_once = False
    return out

def find_chain(target):
    """Brute: look for movz R,#lo16 then movk R,#hi16 lsl16 (any hw order up to 4)."""
    hi = len(DATA) - 16
    n = hi // 4
    W = struct.unpack_from("<%dI" % n, DATA, 0)
    res = []
    t = target & 0xFFFFFFFFFFFFFFFF
    for i in range(n - 1):
        w = W[i]
        # movz 64-bit: 0xD2800000 mask 0xFF800000
        if (w & 0xFF800000) != 0xD2800000:
            continue
        hw = (w >> 21) & 3
        imm = (w >> 5) & 0xFFFF
        rd = w & 0x1F
        v = imm << (hw * 16)
        # chain forward up to 3 movk with same rd, allowing movz/movk only
        cv = v
        ok = [i]
        for j in range(i + 1, min(i + 4, n)):
            w2 = W[j]
            if (w2 & 0xFF800000) != 0xF2800000:
                ok.append(-1)
                break
            if (w2 & 0x1F) != rd:
                ok.append(-1)
                break
            hw2 = (w2 >> 21) & 3
            imm2 = (w2 >> 5) & 0xFFFF
            cv = (cv & ~(0xFFFF << (hw2 * 16))) | (imm2 << (hw2 * 16))
            ok.append(j)
            if cv == t:
                res.append((i * 4 + BASE, j * 4 + BASE))
                break
    return res

if __name__ == "__main__":
    t = int(sys.argv[1], 16)
    for a, b in find_chain(t):
        print(f"chain 0x{a:X}..0x{b:X}  (file 0x{off(a):X}..0x{off(b):X})")
