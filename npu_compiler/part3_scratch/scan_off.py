"""Streaming scan of the whole ARM64 text for memory ops with specific
immediate offsets (regardless of base register)."""
import re, sys, json
from capstone import Cs, CS_ARCH_ARM64, CS_MODE_ARM
from z import DATA, BASE

md = Cs(CS_ARCH_ARM64, CS_MODE_ARM)
md.skipdata = True
LO, HI, CH = 0x40160000, 0x41800000, 0x100000

# offsets of interest (hex string as capstone prints them)
WANT = set(sys.argv[1].split(","))
out = sys.argv[2]
pat = re.compile(r"\[[^\]]*#0x([0-9a-f]+)\]")

n = 0
with open(out, "w") as f:
    for base in range(LO, HI, CH):
        code = DATA[base - BASE: base - BASE + CH]
        for i in md.disasm(code, base):
            o = i.address - base
            m = i.mnemonic
            if not m.startswith(("ldr", "str", "ldur", "stur")):
                continue
            mo = pat.search(i.op_str)
            if not mo:
                continue
            if mo.group(1) not in WANT:
                continue
            f.write(f"VA 0x{i.address:X}: {code[o:o+i.size].hex():8s}  {m:8s} {i.op_str}\n")
            n += 1
print(n, "->", out)
