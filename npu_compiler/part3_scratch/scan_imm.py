"""Streaming scan of the whole ARM64 text for instructions whose text contains
any of the given immediate substrings (e.g. '1e60', '1258')."""
import re, sys
from capstone import Cs, CS_ARCH_ARM64, CS_MODE_ARM
from z import DATA, BASE

md = Cs(CS_ARCH_ARM64, CS_MODE_ARM)
md.skipdata = True
LO, HI, CH = 0x40160000, 0x41800000, 0x100000
WANT = sys.argv[1].split(",")
out = sys.argv[2]
pat = re.compile(r"#0x(" + "|".join(WANT) + r")\b")

n = 0
with open(out, "w") as f:
    for base in range(LO, HI, CH):
        code = DATA[base - BASE: base - BASE + CH]
        for i in md.disasm(code, base):
            if not pat.search(i.op_str):
                continue
            o = i.address - base
            f.write(f"VA 0x{i.address:X}: {code[o:o+i.size].hex():8s}  {i.mnemonic:8s} {i.op_str}\n")
            n += 1
print(n, "->", out)
