import ai
from capstone.arm64 import ARM64_OP_REG, ARM64_OP_IMM, ARM64_OP_MEM
from z import DATA, BASE

ai.md.skipdata = True
BASEVA = 0x40FE8500
CH = 0x200
code = DATA[BASEVA - BASE: BASEVA - BASE + CH]
reg = {}
for i in ai.md.disasm(code, BASEVA):
    if i.mnemonic.startswith(".byte") or i.mnemonic == "data":
        continue
    ops = i.operands
    print(hex(i.address), i.mnemonic, i.op_str, "nops", len(ops),
          [o.type for o in ops])
    if i.mnemonic in ("mov", "movk", "movz", "movn"):
        continue
    if len(ops) >= 2 and ops[1].type == ARM64_OP_MEM:
        b = ai.canon(i.reg_name(ops[1].mem.base))
        print("   mem base", b, hex(reg[b]) if b in reg else None,
              "disp", hex(ops[1].mem.disp))
