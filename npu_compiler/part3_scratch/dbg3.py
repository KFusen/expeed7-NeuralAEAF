import ai
from capstone.arm64 import ARM64_OP_REG, ARM64_OP_IMM, ARM64_OP_MEM
from z import DATA, BASE

ai.md.skipdata = True
LO, HI = 0x40FE8500, 0x40FE8700
code = DATA[LO - BASE: LO - BASE + (HI - LO)]
reg = {}
targets = set()
for i in ai.md.disasm(code, LO):
    o = i.address - LO
    raw = code[o:o + i.size].hex()
    m = i.mnemonic
    if m.startswith(".byte") or m == "data":
        continue
    ops = i.operands
    try:
        if m in ("movz", "movn", "movk") and len(ops) == 2:
            rd = i.reg_name(ops[0].reg)
            imm = ops[1].imm
            sh = getattr(ops[1], "shift", None)
            shift = sh.value if (sh is not None and getattr(sh, "type", 0) != 0) else 0
            cd = ai.canon(rd)
            cur = reg.get(cd)
            if m == "movz":
                v = ai.zext(imm << shift, 64)
            elif m == "movn":
                v = ai.zext(~(ai.zext(imm << shift, 64)), 64)
            else:
                v = None if cur is None else ((cur & ~(ai.zext(0xFFFF << shift, 64))) | ai.zext(imm << shift, 64))
            if v is not None:
                if ai.is_w(rd):
                    v = ai.zext(v, 32)
                reg[cd] = v
            else:
                reg.pop(cd, None)
            print(hex(i.address), m, i.op_str, "->", hex(reg.get(cd, 0)))
            continue
        if m in ("mov", "orr") and len(ops) >= 2:
            rd = ai.canon(i.reg_name(ops[0].reg))
            if ops[1].type == ARM64_OP_REG:
                src = reg.get(ai.canon(i.reg_name(ops[1].reg)))
            elif ops[1].type == ARM64_OP_IMM:
                src = ops[1].imm
            else:
                src = None
            if src is not None:
                reg[rd] = ai.zext(src, 32) if ai.is_w(i.reg_name(ops[0].reg)) else src
            else:
                reg.pop(rd, None)
            print(hex(i.address), m, i.op_str, "->", reg.get(rd) and hex(reg.get(rd)))
            continue
        if m in ("add", "sub") and len(ops) >= 3:
            rd = ai.canon(i.reg_name(ops[0].reg))
            a = reg.get(ai.canon(i.reg_name(ops[1].reg))) if ops[1].type == ARM64_OP_REG else ops[1].imm
            sh = 0
            s2 = getattr(ops[2], "shift", None)
            if s2 is not None and getattr(s2, "type", 0) != 0:
                sh = s2.value
            b = reg.get(ai.canon(i.reg_name(ops[2].reg))) if ops[2].type == ARM64_OP_REG else ops[2].imm
            print(hex(i.address), m, i.op_str, "a", a and hex(a), "b", b and hex(b), "sh", sh)
            if a is not None and b is not None:
                v = ai.zext((a + (b << sh)) if m == "add" else (a - (b << sh)), 64)
                reg[rd] = ai.zext(v, 32) if ai.is_w(i.reg_name(ops[0].reg)) else v
            else:
                reg.pop(rd, None)
            continue
    except Exception as e:
        print("ERR", hex(i.address), m, repr(e))
