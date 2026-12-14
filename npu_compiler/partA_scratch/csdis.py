import sys, struct
from capstone import *

BIN = r"C:\Users\chyfa\.gemini\antigravity\scratch\z8-311-expeed7-models\selftrain\z8_probe\.re_cache\main-stock.bin"
BASE = 0x40160000
DATA = open(BIN, "rb").read()

def off(va):
    return va - BASE

def rd(va, n):
    return DATA[off(va):off(va)+n]

def u32(va):
    return struct.unpack_from("<I", DATA, off(va))[0]

def u64(va):
    return struct.unpack_from("<Q", DATA, off(va))[0]

md = Cs(CS_ARCH_ARM64, CS_MODE_ARM)
md.detail = False

def dis(va, n, label=""):
    code = rd(va, n)
    print(f"--- {label} VA 0x{va:X} ({n} bytes, file 0x{off(va):X}) ---")
    for i in md.disasm(code, va):
        bs = code[i.address-va:i.address-va+i.size].hex()
        print(f"VA 0x{i.address:X}: {bs:8s}  {i.mnemonic:8s} {i.op_str}")

def dis1(va):
    code = rd(va, 4)
    for i in md.disasm(code, va):
        print(f"VA 0x{i.address:X}: {code[:i.size].hex():8s}  {i.mnemonic:8s} {i.op_str}")
        return (i.mnemonic, i.op_str)
    return None

if __name__ == "__main__":
    va = int(sys.argv[1], 16)
    n = int(sys.argv[2], 16) if len(sys.argv) > 2 else 0x100
    dis(va, n)
