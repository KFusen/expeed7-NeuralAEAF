#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Stage 3D read-only disassembly and R=0x0A03227884 xref scan."""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import struct
import sys

sys.dont_write_bytecode = True
ROOT = pathlib.Path(__file__).resolve().parents[2]
TOOLKIT = ROOT / "repos" / "z8-452v3-toolkit" / "toolkit"
sys.path.insert(0, str(TOOLKIT))
from z8prores.package import Package  # noqa: E402
from capstone import Cs, CS_ARCH_ARM64, CS_MODE_ARM  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parent
BASE = 0x40160000
DATA_VA = 0xA02808000
DATA_OFF = 0x4B13000
OFFICIAL = pathlib.Path(os.environ.get("Z8_OFFICIAL_FW", "Z_8_0311.bin"))
R = 0x0A03227884
R_RANGE = (0x0A03227000, 0x0A03228000)
R2 = 0x0A03227C50
RANGES = {
    "list_builder": (0x403805BC, 0x40380A00),
    "submit_path": (0x403809F0, 0x403851A0),
    "ui_state": (0x403851A0, 0x403852C0),
    "publish": (0x40DB56E0, 0x40DB5D00),
    "publish_tail": (0x40DB5D00, 0x40DB6200),
}


def main():
    eg = Package(OFFICIAL.read_bytes()).eg
    md = Cs(CS_ARCH_ARM64, CS_MODE_ARM)
    md.detail = True
    out = {}
    for name, (a, b) in RANGES.items():
        rows = []
        for ins in md.disasm(eg[a - BASE:b - BASE], a):
            rows.append(f"{ins.address:x}: {ins.bytes.hex()} {ins.mnemonic} {ins.op_str}")
        (OUT / f"stage3d_{name}.disasm.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")
        out[name] = {"start": f"0x{a:x}", "end": f"0x{b:x}", "instructions": len(rows)}
        print(name, len(rows))

    # Raw pointer/immediate occurrences across EG.
    hits = []
    for value, label in ((R, "R"), (R2, "R2")):
        pat = struct.pack("<Q", value)
        pos = 0
        while True:
            i = eg.find(pat, pos)
            if i < 0:
                break
            hits.append({"value": f"0x{value:x}", "label": label, "eg_offset": hex(i), "va": f"0x{BASE+i:x}", "width": 8})
            pos = i + 1
        pat4 = struct.pack("<I", value & 0xFFFFFFFF)
        pos = 0
        while True:
            i = eg.find(pat4, pos)
            if i < 0:
                break
            hits.append({"value": f"0x{value:x}", "label": label, "eg_offset": hex(i), "va": f"0x{BASE+i:x}", "width": 4})
            pos = i + 1

    # Scan raw 8-byte words in the R page range (possible pointer fields).
    for off in range(0, len(eg) - 8, 8):
        v = struct.unpack_from("<Q", eg, off)[0]
        if R_RANGE[0] <= v < R_RANGE[1]:
            hits.append({"value": f"0x{v:x}", "label": "R-range", "eg_offset": hex(off), "va": f"0x{BASE+off:x}", "width": 8})

    # MOVZ/MOVK sequence scan in the target functions.
    seq = []
    for name, (a, b) in RANGES.items():
        for ins in md.disasm(eg[a - BASE:b - BASE], a):
            if ins.mnemonic in ("movz", "movk", "mov") and any(
                    op.type == 2 and op.imm > 0x1000 for op in ins.operands):
                seq.append({"range": name, "va": f"0x{ins.address:x}", "insn": f"{ins.mnemonic} {ins.op_str}"})

    result = {
        "schema": "z8-live-af-stage3d-disasm/v1",
        "official_eg_sha256": hashlib.sha256(eg).hexdigest(),
        "targets": out,
        "R": hex(R),
        "R_scan_range": [hex(R_RANGE[0]), hex(R_RANGE[1])],
        "R2": hex(R2),
        "raw_pointer_hits": hits[:500],
        "large_immediates": seq[:500],
        "notes": {
            "raw_pointer_hits": "direct little-endian occurrences only; runtime heap pointers may be computed",
            "large_immediates": "MOVZ/MOVK/MOV immediates >0x1000 inside target ranges",
        },
    }
    (OUT / "stage3d_disasm.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"targets": out, "raw_hits": len(hits), "immediates": len(seq)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
