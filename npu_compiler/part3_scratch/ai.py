"""Light abstract interpreter over the AArch64 image.

Tracks 64-bit constants materialised by movz/movk/mov/add/orr within
straight-line code and reports every memory access whose effective address
is (a) an absolute constant, or (b) an absolute constant + a scaled index.

Purpose: find all readers/writers of the NP2K global block (0xA3BD1DE8) and
the stream-object table (0xA3BD4340 + (id%6)*0x1A0 + 0x120).
"""
import sys
from capstone import Cs, CS_ARCH_ARM64, CS_MODE_ARM, CS_OP_REG, CS_OP_IMM, CS_OP_MEM
from capstone.arm64 import ARM64_OP_REG, ARM64_OP_IMM, ARM64_OP_MEM
from z import DATA, BASE

md = Cs(CS_ARCH_ARM64, CS_MODE_ARM)
md.detail = True

LO = 0x40000000
HI = 0x44000000
CH = 0x100000

REGS = [f"x{i}" for i in range(31)] + [f"w{i}" for i in range(31)] + ["sp", "wsp", "xzr", "wzr"]

MASK = (1 << 64) - 1

def is_w(r):
    return r.startswith("w")

def canon(r):
    if r in ("wzr", "xzr"):
        return "zr"
    if r in ("sp", "wsp"):
        return "sp"
    if r.startswith("w"):
        return "x" + r[1:]
    return r

def zext(v, bits):
    return v & ((1 << bits) - 1)

# ---- pass 1: collect branch targets -------------------------------------
def collect_targets():
    tg = set()
    for base in range(LO, HI, CH):
        code = DATA[base - BASE: base - BASE + CH]
        for i in md.disasm(code, base):
            m = i.mnemonic
            if (m.startswith("b") or m in ("cbz", "cbnz", "tbz", "tbnz")) and i.operands:
                op = i.operands[-1]
                if op.type == ARM64_OP_IMM:
                    tg.add(op.imm)
    return tg

def run(regions, targets, out):
    hits = []
    for base in range(LO, HI, CH):
        code = DATA[base - BASE: base - BASE + CH]
        reg = {}
        for i in md.disasm(code, base):
            o = i.address - base
            raw = code[o:o + i.size].hex()
            m = i.mnemonic
            if i.address in targets:
                reg = {}
            if m.startswith(".byte") or m == "data":
                continue
            # ---- evaluate operand writes
            ops = i.operands
            try:
                if m in ("movz", "movn", "movk") and len(ops) == 2:
                    rd = i.reg_name(ops[0].reg)
                    imm = ops[1].imm
                    shift = 0
                    sh = getattr(ops[1], "shift", None)
                    if sh is not None and getattr(sh, "type", 0) != 0:
                        shift = sh.value
                    elif len(ops) > 2 and ops[2].type == ARM64_OP_IMM:
                        shift = ops[2].imm
                    cd = canon(rd)
                    cur = reg.get(cd)
                    if m == "movz":
                        v = zext(imm << shift, 64)
                    elif m == "movn":
                        v = zext(~(zext(imm << shift, 64)), 64)
                    else:  # movk
                        if cur is None:
                            v = None
                        else:
                            v = (cur & ~(zext(0xFFFF << shift, 64))) | zext(imm << shift, 64)
                    if v is not None:
                        if is_w(rd):
                            v = zext(v, 32)
                        reg[cd] = v
                    else:
                        reg.pop(cd, None)
                    continue
                if m in ("mov", "orr") and len(ops) >= 2 and ops[0].type == ARM64_OP_REG:
                    rd = canon(i.reg_name(ops[0].reg))
                    src = None
                    if ops[1].type == ARM64_OP_REG:
                        src = reg.get(canon(i.reg_name(ops[1].reg)))
                    elif ops[1].type == ARM64_OP_IMM:
                        src = ops[1].imm
                    if src is not None:
                        if is_w(i.reg_name(ops[0].reg)):
                            src = zext(src, 32)
                        reg[rd] = src
                    else:
                        reg.pop(rd, None)
                    continue
                if m in ("add", "sub") and len(ops) >= 3 and ops[0].type == ARM64_OP_REG:
                    rd = canon(i.reg_name(ops[0].reg))
                    a = b = None
                    if ops[1].type == ARM64_OP_REG:
                        a = reg.get(canon(i.reg_name(ops[1].reg)))
                    elif ops[1].type == ARM64_OP_IMM:
                        a = ops[1].imm
                    sh = 0
                    if len(ops) >= 4 and ops[3].type == ARM64_OP_IMM:
                        sh = ops[3].imm
                    elif len(ops) == 3:
                        s2 = getattr(ops[2], "shift", None)
                        if s2 is not None and getattr(s2, "type", 0) != 0:
                            sh = s2.value
                    if a is not None:
                        if ops[2].type == ARM64_OP_REG:
                            b = reg.get(canon(i.reg_name(ops[2].reg)))
                        elif ops[2].type == ARM64_OP_IMM:
                            b = ops[2].imm
                        if b is not None:
                            if sh:
                                b = b << sh
                            v = (a + b) if m == "add" else (a - b)
                            v = zext(v, 64)
                            if is_w(i.reg_name(ops[0].reg)):
                                v = zext(v, 32)
                            reg[rd] = v
                            continue
                    reg.pop(rd, None)
                    continue
                if m == "ldr" and len(ops) == 2 and ops[0].type == ARM64_OP_REG:
                    rd = canon(i.reg_name(ops[0].reg))
                    if ops[1].type == ARM64_OP_MEM:
                        mem = ops[1].mem
                        bn = canon(i.reg_name(mem.base))
                        bv = reg.get(bn)
                        if bv is not None:
                            ea = zext(bv + mem.disp, 64)
                            if DEBUG:
                                print(f"DBG 0x{i.address:X} {m} {i.op_str} ea=0x{ea:X}", file=sys.stderr)
                            for lo, hi_, tag in regions:
                                if lo <= ea < hi_:
                                    hits.append((i.address, raw, m, i.op_str,
                                                 f"LOAD from 0x{ea:X} ({tag})"))
                    reg.pop(rd, None)
                    continue
                # any instruction with a memory operand: check EA
                if len(ops) >= 2 and ops[1].type == ARM64_OP_MEM:
                    mem = ops[1].mem
                    bn = canon(i.reg_name(mem.base))
                    bv = reg.get(bn)
                    if bv is not None:
                        ea = zext(bv + mem.disp, 64)
                        for lo, hi_, tag in regions:
                            if lo <= ea < hi_:
                                hits.append((i.address, raw, m, i.op_str,
                                             f"STORE to 0x{ea:X} ({tag})"))
            except Exception as e:
                pass
    with open(out, "w") as f:
        for a, raw, m, os_, note in hits:
            f.write(f"VA 0x{a:X}: {raw:8s}  {m:8s} {os_:40s} ; {note}\n")
    print(f"{len(hits)} hits -> {out}")

if __name__ == "__main__":
    regions = [(0xA3BD1DE8, 0xA3BD1DE8 + 0x2000, "NP2K_global"),
               (0xA3BD4340, 0xA3BD4340 + 0x120 + 6 * 0x1A0, "stream_tbl")]
    # add a big window for other interesting absolutes
    regions.append((0xA3BD0000, 0xA3BE0000, "near_global"))
    tg = collect_targets()
    print(f"{len(tg)} branch targets")
    run(regions, tg, sys.argv[1] if len(sys.argv) > 1 else "abs_hits.txt")
