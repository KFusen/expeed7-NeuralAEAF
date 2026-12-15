#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Stage 3A-2 whole-EG cross-reference and AF consumer scan."""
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

OUT = pathlib.Path(__file__).resolve().parent
BASE = 0x40160000
DATA_VA = 0xA02808000
DATA_OFF = 0x4B13000
OFFICIAL = pathlib.Path(os.environ.get("Z8_OFFICIAL_FW", "Z_8_0311.bin"))
TEXT_END = DATA_OFF


def main() -> int:
    eg = Package(OFFICIAL.read_bytes()).eg
    md = Cs(CS_ARCH_ARM64, CS_MODE_ARM)
    md.detail = True
    text = eg[:TEXT_END]

    def target_of(va, word):
        imm = word & 0x03FFFFFF
        if imm & 0x02000000:
            imm -= 0x04000000
        return va + (imm << 2)

    direct = {}
    for target in (0x40C9B6B4, 0x40C0D2E8, 0x40C0CF0C, 0x407C2AA0, 0x407C2C48,
                   0x40DFF688, 0x40E236B0, 0x40E236B4):
        hits = []
        for off in range(0, len(text) - 4, 4):
            w = int.from_bytes(text[off:off + 4], "little")
            if (w & 0xFC000000) in (0x94000000, 0x14000000):
                if target_of(BASE + off, w) == target:
                    hits.append({
                        "va": f"0x{BASE + off:x}",
                        "kind": "BL" if (w & 0xFC000000) == 0x94000000 else "B",
                        "bytes": text[off:off + 4].hex(),
                    })
        direct[f"0x{target:x}"] = hits

    # ADRP + ADD/LD references to selected data/globals; scan all ADRP words.
    data_targets = [0xA02813358, 0xA028133A8, 0xA02E902C8, 0xA02E901A0,
                    0xA02E90120, 0xA02E901A8]
    data_hits = []
    for off in range(0, len(text) - 8, 4):
        w = int.from_bytes(text[off:off + 4], "little")
        if (w & 0x9F000000) != 0x90000000:
            continue
        immlo = (w >> 29) & 3
        immhi = (w >> 5) & 0x7FFFF
        imm = (immhi << 2) | immlo
        if imm & (1 << 20):
            imm -= 1 << 21
        va = BASE + off
        page = (va & ~0xFFF) + (imm << 12)
        # inspect next few instructions for ADD immediate
        try:
            for ins in md.disasm(text[off:off + 24], va):
                if ins.mnemonic == "adrp" and len(ins.operands) >= 2:
                    page = ins.operands[1].imm
                elif ins.mnemonic == "add" and len(ins.operands) >= 3:
                    target = page + ins.operands[2].imm
                    if target in data_targets:
                        data_hits.append({
                            "va": f"0x{ins.address:x}",
                            "target": f"0x{target:x}",
                            "insn": f"{ins.mnemonic} {ins.op_str}",
                        })
        except Exception:
            pass

    # Constant/record scan in the AF/high region.
    af_rows = []
    for start, end in ((0x40DF0000, 0x40E30000), (0x407C0000, 0x407D0000),
                       (0x40C9A000, 0x40C9D100)):
        for ins in md.disasm(eg[start - BASE:end - BASE], start):
            if ins.mnemonic == "ldrh":
                af_rows.append({"va": f"0x{ins.address:x}", "insn": f"ldrh {ins.op_str}"})
            if ins.mnemonic in ("cmp", "subs", "mov", "movz") and any(
                op.type == 2 and op.imm in (0x180, 0x100, 0x320, 0x321, 0x3E8, 6)
                for op in ins.operands
            ):
                af_rows.append({"va": f"0x{ins.address:x}", "insn": f"{ins.mnemonic} {ins.op_str}"})

    # Hook-site bytes across the three reviewed images.
    images = {
        "official": eg,
        "dist-birdref-v2": Package((ROOT / "dist-birdref-v2" / "Z_8_0452.bin").read_bytes()).eg,
        "dist-birdref-v3": Package((ROOT / "dist-birdref-v3" / "Z_8_0452.bin").read_bytes()).eg,
    }
    sites = {}
    for va in (0x40DFF680, 0x40DFF684, 0x40DFF688, 0x40C9B8C8):
        sites[f"0x{va:x}"] = {
            name: eg2[va - BASE:va - BASE + 4].hex() for name, eg2 in images.items()
        }
        sites[f"0x{va:x}"]["identical"] = len(set(sites[f"0x{va:x}"].values())) == 1

    result = {
        "schema": "z8-live-af-stage3a2-scan/v1",
        "official_eg_sha256": hashlib.sha256(eg).hexdigest(),
        "text_bytes": len(text),
        "direct_branches": direct,
        "data_refs": data_hits,
        "af_region_ldrh_and_constants": af_rows[:4000],
        "hook_site_bytes": sites,
        "notes": {
            "data_refs": "ADRP+ADD only; literal-pool and computed pointer references are not exhaustively resolved",
            "af_rows": "bounded to 0x40DF0000..0x40E30000, 0x407C0000..0x407D0000, 0x40C9A000..0x40C9D100",
        },
    }
    (OUT / "stage3a2_scan.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "direct_branch_counts": {k: len(v) for k, v in direct.items()},
        "data_refs": data_hits,
        "hook_site_bytes": sites,
        "af_row_count": len(af_rows),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
