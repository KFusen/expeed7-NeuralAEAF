import struct
import hashlib

path = "/root/z8-work/main-stock.bin"
d = open(path, "rb").read()
print("main-stock", len(d), hashlib.sha256(d).hexdigest())
BASE = 0x40160000

def w(addr):
    return struct.unpack_from("<I", d, addr - BASE)[0]

for a in [0x40217CB4, 0x40DFBAFC, 0x402AD034, 0x402115F8, 0x4032DE68,
          0x40E06CA8, 0x40DFFC78, 0x40DFFC7C, 0x40E1F854, 0x40E1F858,
          0x40DFF66C, 0x40DFF680, 0x40E06CAC, 0x410F2F38, 0x403805BC,
          0x40DB56E0, 0x40DFBD6C]:
    print(hex(a), hex(w(a)))

# package check
pkg = open("/mnt/c/Users/chyfa/.gemini/antigravity/scratch/z8-311-expeed7-models/selftrain/z8_probe/../../../3059/Z_8_0311.bin", "rb").read()
print("pkg", len(pkg), hashlib.sha256(pkg).hexdigest())
