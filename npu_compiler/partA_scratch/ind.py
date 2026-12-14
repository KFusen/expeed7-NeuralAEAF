import struct, sys
from capstone import *
from csdis import DATA, BASE, off

md = Cs(CS_ARCH_ARM64, CS_MODE_ARM)
md.detail = False

def show(va, back=8, fwd=2):
    start = va - back * 4
    code = DATA[off(start):off(start) + (back + fwd) * 4]
    for i in md.disasm(code, start):
        mark = " <== " if i.address == va else "      "
        print(f"{mark}VA 0x{i.address:X}: {code[i.address-start:i.address-start+i.size].hex():8s} {i.mnemonic:8s} {i.op_str}")

def scan_indirect(lo, hi, kind='br'):
    """find br/blr xN and print context"""
    n = (hi - lo) // 4
    W = struct.unpack_from("<%dI" % n, DATA, off(lo))
    for i, w in enumerate(W):
        va = lo + i * 4
        is_br = (w & 0xFFFFFC1F) == 0xD61F0000
        is_blr = (w & 0xFFFFFC1F) == 0xD63F0000
        if (kind == 'br' and is_br) or (kind == 'blr' and is_blr):
            yield va

if __name__ == "__main__":
    lo = int(sys.argv[1], 16)
    hi = int(sys.argv[2], 16)
    kind = sys.argv[3] if len(sys.argv) > 3 else 'br'
    for va in scan_indirect(lo, hi, kind):
        print("="*70)
        show(va)
