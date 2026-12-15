#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Stage 3A read-only disassembler / dataflow probe.

Decodes the official package in memory, then dumps exact AArch64 instructions
and data for the AF/IPU ranges.  No firmware is written, patched or executed.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import sys

sys.dont_write_bytecode = True

ROOT = pathlib.Path(__file__).resolve().parents[2]
TOOLKIT = ROOT / "repos" / "z8-452v3-toolkit" / "toolkit"
sys.path.insert(0, str(TOOLKIT))
from z8prores.package import Package  # noqa: E402

from capstone import Cs, CS_ARCH_ARM64, CS_MODE_ARM  # noqa: E402
from capstone.arm64 import ARM64_OP_IMM, ARM64_OP_MEM, ARM64_OP_REG  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parent
BASE = 0x40160000
DATA_OFF = 0x4B13000
DATA_VA = 0xA02808000
OFFICIAL = pathlib.Path(os.environ.get("Z8_OFFICIAL_FW", "Z_8_0311.bin"))
OFFICIAL_EG_SHA = "f85e0138e2f5e660ece8560de62e0d12cb795e0e14983e50f20b61dce906c46c"


def main() -> int:
    raw = OFFICIAL.read_bytes()
    eg = Package(raw).eg
    if hashlib.sha256(eg).hexdigest() != OFFICIAL_EG_SHA:
        raise SystemExit("official EG SHA mismatch")
    (OUT / "official_eg.sha256").write_text(
        hashlib.sha256(eg).hexdigest() + "  eg2070_0311b0.bi\n", encoding="ascii"
    )
    md = Cs(CS_ARCH_ARM64, CS_MODE_ARM)
    md.detail = True

    def read_va(va: int, n: int) -> bytes:
        if BASE <= va < BASE + len(eg):
            off = va - BASE
        elif DATA_VA <= va:
            off = DATA_OFF + (va - DATA_VA)
        else:
            raise ValueError(f"unmapped VA {va:#x}")
        if off < 0 or off + n > len(eg):
            raise ValueError(f"VA {va:#x} outside EG")
        return bytes(eg[off:off + n])

    def dump(start: int, end: int, name: str) -> list[dict]:
        code = read_va(start, end - start)
        rows = []
        for insn in md.disasm(code, start):
            ops = []
            for op in insn.operands:
                if op.type == ARM64_OP_IMM:
                    ops.append({"kind": "imm", "value": op.imm})
                elif op.type == ARM64_OP_MEM:
                    ops.append({"kind": "mem", "base": insn.reg_name(op.mem.base),
                                "index": insn.reg_name(op.mem.index),
                                "disp": op.mem.disp})
                elif op.type == ARM64_OP_REG:
                    ops.append({"kind": "reg", "reg": insn.reg_name(op.reg)})
            rows.append({
                "va": f"0x{insn.address:x}",
                "bytes": bytes(insn.bytes).hex(),
                "mnemonic": insn.mnemonic,
                "op_str": insn.op_str,
                "operands": ops,
            })
        (OUT / f"{name}.disasm.txt").write_text(
            "\n".join(f"{r['va']}: {r['bytes']}  {r['mnemonic']} {r['op_str']}" for r in rows) + "\n",
            encoding="utf-8",
        )
        (OUT / f"{name}.disasm.json").write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
        print(name, len(rows), f"0x{start:x}..0x{end:x}")
        return rows

    ranges = {
        "ipu_loader_a860": (0x40C9A860, 0x40C9A960),
        "ipu_init_af40": (0x40C9AF40, 0x40C9B040),
        "ipu_init_tail": (0x40C9B040, 0x40C9B300),
        "ipu_state_b4c0": (0x40C9B4C0, 0x40C9C300),
        "ipu_submit_2f2170": (0x402F2170, 0x402F2960),
        "dcache_d2b9c8": (0x40D2B9C8, 0x40D2BA20),
        "ipu_state_b300": (0x40C9B300, 0x40C9B4C0),
        "ipu_consumer_c300": (0x40C9C300, 0x40C9D100),
        "ipu_a6b8": (0x40C9A6B8, 0x40C9A860),
        "ipu_2f2960": (0x402F2960, 0x402F2B00),
    }
    dis = {name: dump(a, b, name) for name, (a, b) in ranges.items()}

    # Data windows used by the doc and by the loader/control block.
    data_ranges = {
        "resource_table_13168": (0xA02813168, 0xA02813380),
        "table_13488": (0xA02813488, 0xA02813540),
    }
    runtime_windows = {
        "control_block_90120": (0xA02E90120, 0xA02E902E0,
            "NOT_IN_EG: IPU shared-memory runtime VA; requires QEMU/live RAM"),
    }
    data = {}
    for name, (start, end) in data_ranges.items():
        blob = read_va(start, end - start)
        (OUT / f"{name}.bin").write_bytes(blob)
        words = [int.from_bytes(blob[i:i + 4], "little") for i in range(0, len(blob) - 3, 4)]
        data[name] = {
            "va": f"0x{start:x}", "bytes": len(blob), "sha256": hashlib.sha256(blob).hexdigest(),
            "u32": [f"0x{w:08x}" for w in words],
        }
    data["runtime_windows"] = {
        k: {"va": f"0x{a:x}", "end": f"0x{b:x}", "status": c}
        for k, (a, b, c) in runtime_windows.items()
    }
    (OUT / "data_windows.json").write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")

    # Search only the disassembled runtime ranges for the 744 / neighboring IDs.
    constants = {}
    for name, rows in dis.items():
        hits = []
        for row in rows:
            for op in row["operands"]:
                if op["kind"] == "imm" and op["value"] in (0x2BC, 0x2C8, 0x2D0, 0x2DC, 0x2E8, 0x2F4, 0x2FC, 0x302):
                    hits.append({"va": row["va"], "imm": f"0x{op['value']:x}", "insn": f"{row['mnemonic']} {row['op_str']}"})
        constants[name] = hits
    (OUT / "constant_hits.json").write_text(json.dumps(constants, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(constants, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
