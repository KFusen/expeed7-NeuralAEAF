"""Find BL / B / B.cond / ADRP references to a set of target VAs across the whole image."""
import sys, struct
from z import DATA, BASE, md, dis_list

# text range: scan the executable region conservatively
LO = 0x40000000
HI = 0x44000000

def scan_targets(targets):
    hits = {t: [] for t in targets}
    n = HI - LO
    # disassemble in 1 MB chunks
    CH = 0x100000
    for base in range(LO, HI, CH):
        code = DATA[base - BASE: base - BASE + CH]
        for i in md.disasm(code, base):
            m = i.mnemonic
            if m in ("bl", "b", "b.eq", "b.ne", "b.hi", "b.lo", "b.ls", "b.gt",
                     "b.ge", "b.lt", "b.le", "b.cs", "b.cc", "cbz", "cbnz", "tbz", "tbnz"):
                op = i.op_str
                if "#0x" in op:
                    t = int(op.rsplit("#0x", 1)[1], 16)
                    if t in hits:
                        off = i.address - base
                        hits[t].append((i.address, code[off:off + i.size].hex(), m, op))
    return hits

if __name__ == "__main__":
    targets = [int(x, 16) for x in sys.argv[1:]]
    hits = scan_targets(set(targets))
    for t in targets:
        print(f"=== targets of 0x{t:X}: {len(hits[t])} ===")
        for a, b, m, o in hits[t]:
            print(f"  VA 0x{a:X}: {b:8s}  {m:8s} {o}")
