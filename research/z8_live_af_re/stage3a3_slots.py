#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Stage 3A-3: full AF result/slot and z8af field-access dumps."""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys

sys.dont_write_bytecode = True
ROOT = pathlib.Path(__file__).resolve().parents[2]
TOOLKIT = ROOT / "repos" / "z8-452v3-toolkit" / "toolkit"
sys.path.insert(0, str(TOOLKIT))
from z8prores.package import Package  # noqa: E402
from capstone import Cs, CS_ARCH_ARM64, CS_MODE_ARM  # noqa: E402
from capstone.arm64 import ARM64_OP_MEM  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parent
BASE = 0x40160000
OFFICIAL = pathlib.Path(r"e:\3059\Z_8_0311.bin")


def main() -> int:
    eg = Package(OFFICIAL.read_bytes()).eg
    core = (ROOT / "repos" / "z8-452v3-toolkit" / "toolkit" / "z8af" / "data" / "core_lite.bin").read_bytes()
    arena = (ROOT / "repos" / "z8-452v3-toolkit" / "toolkit" / "z8af" / "data" / "arena_v35.bin").read_bytes()
    md = Cs(CS_ARCH_ARM64, CS_MODE_ARM)
    md.detail = True

    def dump(image: bytes, start: int, end: int, name: str, va: int | None = None):
        code = image[start:end]
        rows = []
        accesses = []
        disasm_va = 0x401A0000 if name == "z8af_core" else 0x401E4000 if name == "z8af_arena" else (va if va is not None else start)
        for ins in md.disasm(code, disasm_va):
            rows.append(f"{ins.address:x}: {ins.bytes.hex()} {ins.mnemonic} {ins.op_str}")
            for op in ins.operands:
                if op.type == ARM64_OP_MEM:
                    base = ins.reg_name(op.mem.base)
                    accesses.append({
                        "va": f"0x{ins.address:x}",
                        "insn": f"{ins.mnemonic} {ins.op_str}",
                        "base": base,
                        "disp": f"0x{op.mem.disp:x}",
                        "abs_disp": op.mem.disp,
                        "size": None,
                    })
        (OUT / f"{name}.disasm.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")
        (OUT / f"{name}.accesses.json").write_text(json.dumps(accesses, indent=1) + "\n", encoding="utf-8")
        print(name, len(rows), len(accesses), f"0x{rows[0].split(':')[0] if rows else 0}")
        return rows, accesses

    # Full AF consumer; extend well past the first ret to include all returns.
    e236 = dump(eg, 0x40E236B0 - BASE, 0x40E25000 - BASE, "e236b0_full", 0x40E236B0)
    # Wrapper containing 0x40DFF680; start at the preceding function boundary.
    caller = dump(eg, 0x40DFF400 - BASE, 0x40DFF700 - BASE, "dff680_caller", 0x40DFF400)
    core_rows = dump(core, 0, len(core), "z8af_core", 0x401A0000)
    arena_rows = dump(arena, 0, len(arena), "z8af_arena", 0x401E4000)

    (OUT / "z8af_hashes.json").write_text(json.dumps({
        "core_lite.bin": hashlib.sha256(core).hexdigest(),
        "arena_v35.bin": hashlib.sha256(arena).hexdigest(),
    }, indent=1) + "\n", encoding="utf-8")

    # Condensed offset table for x0/x19/x20/x22 in the AF consumer and z8af.
    def offsets(accesses):
        out = {}
        for a in accesses:
            if a["base"] in ("x0", "x19", "x20", "x22", "x21", "x23"):
                key = (a["base"], a["abs_disp"])
                out.setdefault(f"{a['base']}+0x{a['abs_disp']:x}", []).append(a)
        return out

    (OUT / "stage3a3_offsets.json").write_text(json.dumps({
        "e236b0": offsets(e236[1]),
        "dff680_caller": offsets(caller[1]),
        "z8af_core": offsets(core_rows[1]),
        "z8af_arena": offsets(arena_rows[1]),
    }, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
