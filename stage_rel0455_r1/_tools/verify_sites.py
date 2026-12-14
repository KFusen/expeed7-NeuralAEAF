import struct

d = open("/root/z8-work/main-stock.bin", "rb").read()
BASE = 0x40160000

def u32(a):
    return struct.unpack_from("<I", d, a - BASE)[0]

# scan 0x40DFF928..0x40DFFC78 for ret / indirect branch
lo, hi = 0x40DFF928, 0x40DFFC78
rets = []
for a in range(lo, hi, 4):
    w = u32(a)
    if w == 0xD65F03C0:  # ret
        rets.append((hex(a), hex(w)))
print("ret count in range:", len(rets), rets[:10])

# call site at 0x40E2CD94
for a in [0x40E2CD90, 0x40E2CD94, 0x40E2CD98]:
    w = u32(a)
    print(hex(a), hex(w))
w = u32(0x40E2CD94)
if (w >> 26) == 0x25:  # bl
    imm = w & 0x03FFFFFF
    if imm & 0x02000000:
        imm -= 0x04000000
    print("bl target", hex(0x40E2CD94 + (imm << 2)))
