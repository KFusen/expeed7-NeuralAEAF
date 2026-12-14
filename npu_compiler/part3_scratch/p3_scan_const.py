"""Targeted constant-base memory-access scanner (AArch64).

Tracks movz/movk/mov/add constants per register inside straight-line runs and
reports every memory access whose effective address falls in a target window.
"""
import sys
import struct

from capstone import Cs, CS_ARCH_ARM64, CS_MODE_ARM
from capstone.arm64 import ARM64_OP_REG, ARM64_OP_IMM, ARM64_OP_MEM

BIN = r"C:\Users\chyfa\.gemini\antigravity\scratch\z8-311-expeed7-models\selftrain\z8_probe\.re_cache\main-stock.bin"
BASE = 0x40160000
DATA = open(BIN, "rb").read()
md = Cs(CS_ARCH_ARM64, CS_MODE_ARM)
md.detail = True
MASK = (1 << 64) - 1


def canon(r):
    if r in ("wzr", "xzr"):
        return "zr"
    if r in ("sp", "wsp"):
        return "sp"
    if r.startswith("w"):
        return "x" + r[1:]
    return r


def is_w(r):
    return r.startswith("w")


def scan(lo, hi, windows, chunk=0x40000):
    hits = []
    for base in range(lo, hi, chunk):
        code = DATA[base - BASE: base - BASE + chunk]
        reg = {}
        # collect branch targets first so we can reset state
        targets = set()
        for i in md.disasm(code, base):
            if i.mnemonic.startswith("b") and i.operands:
                op = i.operands[-1]
                if op.type == ARM64_OP_IMM:
                    targets.add(op.imm)
        for i in md.disasm(code, base):
            if i.address in targets and i.address != base:
                reg = {}
            ops = i.operands
            m = i.mnemonic
            try:
                if m in ("movz", "movn", "movk") and len(ops) >= 2 and ops[0].type == ARM64_OP_REG:
                    rd = canon(i.reg_name(ops[0].reg))
                    imm = ops[1].imm
                    sh = 0
                    if "lsl #" in i.op_str:
                        sh = int(i.op_str.rsplit("lsl #", 1)[1].split()[0], 0)
                    if m == "movz":
                        v = (imm << sh) & MASK
                    elif m == "movn":
                        v = (~((imm << sh) & MASK)) & MASK
                    else:
                        cur = reg.get(rd)
                        v = None if cur is None else ((cur & ~(((0xFFFF << sh) & MASK))) | ((imm << sh) & MASK))
                    if v is not None:
                        if is_w(i.reg_name(ops[0].reg)):
                            v &= 0xFFFFFFFF
                        reg[rd] = v
                    else:
                        reg.pop(rd, None)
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
                            src &= 0xFFFFFFFF
                        reg[rd] = src
                    else:
                        reg.pop(rd, None)
                    continue
                if m in ("add", "sub") and len(ops) >= 3 and ops[0].type == ARM64_OP_REG:
                    rd = canon(i.reg_name(ops[0].reg))
                    a = reg.get(canon(i.reg_name(ops[1].reg))) if ops[1].type == ARM64_OP_REG else (ops[1].imm if ops[1].type == ARM64_OP_IMM else None)
                    b = reg.get(canon(i.reg_name(ops[2].reg))) if ops[2].type == ARM64_OP_REG else (ops[2].imm if ops[2].type == ARM64_OP_IMM else None)
                    sh = 0
                    if len(ops) > 3 and ops[3].type == ARM64_OP_IMM:
                        sh = ops[3].imm
                    if a is not None and b is not None:
                        v = (a + (b << sh)) if m == "add" else (a - (b << sh))
                        v &= MASK
                        if is_w(i.reg_name(ops[0].reg)):
                            v &= 0xFFFFFFFF
                        reg[rd] = v
                    else:
                        reg.pop(rd, None)
                    continue
                # memory access: use base register + disp
                if ops and ops[-1].type == ARM64_OP_MEM:
                    mem = ops[-1].mem
                    bn = canon(i.reg_name(mem.base))
                    bv = reg.get(bn)
                    if bv is not None:
                        ea = (bv + mem.disp) & MASK
                        for wlo, whi, tag in windows:
                            if wlo <= ea < whi:
                                raw = DATA[base - BASE + (i.address - base):base - BASE + (i.address - base) + i.size].hex()
                                hits.append((i.address, raw, m, i.op_str, ea, tag))
                # memory load clobbers the dest register value
                if m == "ldr" and ops and ops[0].type == ARM64_OP_REG:
                    reg.pop(canon(i.reg_name(ops[0].reg)), None)
            except Exception:
                pass
    return hits


if __name__ == "__main__":
    windows = [(0xA3BD1DE8, 0xA3BD1DE8 + 0x900, "NP2K_global"),
               (0xA3BD4340, 0xA3BD4340 + 0x120 + 6 * 0x1A0 + 0x1A0, "stream_tbl"),
               (0xA3BD25D0, 0xA3BD25D0 + 0x2000, "ctx_25D0")]
    lo = int(sys.argv[1], 16) if len(sys.argv) > 1 else 0x40C00000
    hi = int(sys.argv[2], 16) if len(sys.argv) > 2 else 0x41000000
    hits = scan(lo, hi, windows)
    for a, raw, m, o, ea, tag in hits:
        print(f"VA 0x{a:X}: {raw:8s} {m:8s} {o:40s} ; EA=0x{ea:X} {tag}")
    print(f"# {len(hits)} hits")
