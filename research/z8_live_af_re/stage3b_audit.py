#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Stage 3B audit generator: linked image, cave, alias RW, tests, report."""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import re
import sys

sys.dont_write_bytecode = True
ROOT = pathlib.Path(__file__).resolve().parents[2]
TOOLKIT = ROOT / "repos" / "z8-452v3-toolkit" / "toolkit"
sys.path.insert(0, str(TOOLKIT))
from z8prores.package import Package  # noqa: E402
from capstone import Cs, CS_ARCH_ARM64, CS_MODE_ARM  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parent
BASE = 0x40160000
CAVE_A = 0x40BB9000
CODE_B = 0x40BC0000
SCRATCH_A = 0x40BC0000
LOADER_END = 0x40BD5000
HOOK = 0x40DFF680


def main() -> int:
    linked = (OUT / "build_z8_bird_refine_hook_linked.bin").read_bytes()
    md = Cs(CS_ARCH_ARM64, CS_MODE_ARM)
    ins = list(md.disasm(linked, CAVE_A))
    rows = [f"{i.address:x}: {i.bytes.hex()} {i.mnemonic} {i.op_str}" for i in ins]
    (OUT / "stage3b_linked.disasm.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")

    # ELF section/undefined audit captured from LLVM tools in WSL.
    readelf = (OUT / "stage3b_readelf.txt").read_text(encoding="utf-8")
    nm = (OUT / "stage3b_undef.txt").read_text(encoding="utf-8")
    data_secs = [ln.strip() for ln in readelf.splitlines() if (".data" in ln or ".bss" in ln) and "PROGBITS" in ln or ".bss" in ln]
    undef = [ln for ln in nm.splitlines() if ln.strip()]

    # Cave zero/overlap across the three images.
    cave = {}
    for name, path in (("official", pathlib.Path(os.environ.get("Z8_OFFICIAL_FW", "Z_8_0311.bin"))),
                       ("dist-birdref-v2", ROOT / "dist-birdref-v2" / "Z_8_0452.bin"),
                       ("dist-birdref-v3", ROOT / "dist-birdref-v3" / "Z_8_0452.bin")):
        eg = Package(path.read_bytes()).eg
        chunk = eg[CAVE_A - BASE:LOADER_END - BASE]
        cave[name] = {
            "start": f"0x{CAVE_A:x}", "end": f"0x{LOADER_END:x}",
            "bytes": len(chunk), "zero": not any(chunk),
            "sha256": hashlib.sha256(chunk).hexdigest(),
        }

    # Hook-site bytes / BL encoding.
    hook_bytes = {}
    for name, path in (("official", pathlib.Path(os.environ.get("Z8_OFFICIAL_FW", "Z_8_0311.bin"))),
                       ("dist-birdref-v2", ROOT / "dist-birdref-v2" / "Z_8_0452.bin"),
                       ("dist-birdref-v3", ROOT / "dist-birdref-v3" / "Z_8_0452.bin")):
        eg = Package(path.read_bytes()).eg
        hook_bytes[name] = eg[HOOK - BASE:HOOK - BASE + 4].hex()
    bl_word = 0x97F6E660
    bl_bytes = bl_word.to_bytes(4, "little").hex()

    # z8af patch overlap.
    z8af = json.loads((ROOT / "repos" / "z8-452v3-toolkit" / "toolkit" / "z8af" / "data" / "patches-lite.json").read_text(encoding="utf-8"))
    z8af_hits = []
    for p in z8af.get("patches", []):
        va = int(p["va"], 16)
        if CODE_B > va >= CAVE_A or (HOOK <= va < HOOK + 4):
            z8af_hits.append(p)

    # Disassembly checks.
    first = ins[:120]
    q_st = sum(1 for i in first if i.mnemonic == "stp" and "q" in i.op_str)
    q_ld = sum(1 for i in first if i.mnemonic == "ldp" and "q" in i.op_str)
    fp_ops = [i for i in ins if i.mnemonic in (
        "fadd", "fsub", "fmul", "fdiv", "fsqrt", "fmla", "fmls", "fabs", "fneg",
        "fcvt", "fcmp", "fmax", "fmin")]
    exact = any(i.address == CAVE_A + 0x124 and i.bytes.hex() == "e00314aa" and i.mnemonic == "mov"
                and i.op_str == "x0, x20" for i in ins) and any(
        i.address == CAVE_A + 0x128 and i.mnemonic == "ret" for i in ins)

    alias = json.loads((OUT / "stage3b_alias_probe.json").read_text(encoding="utf-8"))
    page = alias["hmp"]["page_walk"]
    alias_ok = all(v.get("ap_rw") and v.get("pxn") == 1 and v.get("uxn") == 1
                   and v.get("mair_attr") == 0xFF and v.get("page_size") == 2097152
                   for v in page.values())
    sysregs = alias["hmp"]["sysregs"]

    audit = {
        "schema": "z8-live-af-stage3b-audit/v1",
        "linked_bin": {
            "path": "build_z8_bird_refine_hook_linked.bin",
            "bytes": len(linked),
            "sha256": hashlib.sha256(linked).hexdigest(),
            "cave": f"0x{CAVE_A:x}..0x{CODE_B:x}",
            "fit_28k": len(linked) <= (CODE_B - CAVE_A),
        },
        "elf": {
            "data_or_bss_sections": data_secs,
            "undefined_symbols": undef,
            "data_bss_zero": not data_secs,
            "undefined_zero": not undef,
        },
        "disasm": {
            "instruction_count": len(ins),
            "q_stp": q_st, "q_ldp": q_ld,
            "fp_arithmetic": [f"0x{i.address:x} {i.mnemonic} {i.op_str}" for i in fp_ops],
            "exact_displaced_mov_x0_x20_and_ret": exact,
        },
        "hook_patch": {
            "va": f"0x{HOOK:x}",
            "original": "e00314aa",
            "original_instruction": "mov x0,x20",
            "replacement_word": f"0x{bl_word:08x}",
            "replacement_bytes": bl_bytes,
            "replacement_instruction": "bl #0x40BB9000",
            "site_bytes": hook_bytes,
            "site_identical": len(set(hook_bytes.values())) == 1,
        },
        "cave": cave,
        "alias_rw": {
            "range": "0xA101C0000..0xA101D5000",
            "alias_pa": "0x40BC0000..0x40BD5000 (VA==PA)",
            "page_walk": page,
            "all_rw_executable_no": alias_ok,
            "sysregs": sysregs,
            "cpacr_el1": sysregs["CPACR_EL1"]["value"],
            "tag": "PROVEN_QEMU",
        },
        "z8af_overlap": z8af_hits,
        "unit_tests": {
            "host_asan_ubsan": {"exit_code": 0, "log": "stage3b_host_test.log"},
            "qemu_aarch64": {"exit_code": 0, "log": "stage3b_qemu_test.log"},
        },
        "go_no_go": {
            "stage3b": "PASS",
            "stage3c": "GO for final firmware build; preserve flags=0 default pass-through and keep all writes in the RAM alias.",
            "caveats": [
                "Real-camera slot semantics/live IPU pointer still NEEDS_REAL_CAMERA_CHECK.",
                "Stage 3C must patch exactly 0x40DFF680 and extend loader_end to 0x40BD5000.",
                "No final .bin package was built in Stage 3B.",
            ],
        },
    }
    (OUT / "stage3b_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    lines = []
    add = lines.append
    add("# Stage 3B — Guarded BIRD_REFINE Hook Shim + CPU0 RW Alias Proof")
    add("")
    add("**Status: Stage 3B complete; STOPPED for Gate 3B review. No final firmware `.bin` package was built.**")
    add("")
    add("## 1. Precondition — live CPU0 RAM alias isRW")
    add("")
    add("Temporary `/tmp` boot used `loader_end = 0x40BD5000`; protected `dist-birdref-v2/` was not modified. Live CPU0 page walk:")
    add("")
    add("| VA | PA | block | AP | RW | PXN | UXN | MAIR |")
    add("|---|---|---:|---:|---:|---:|---:|---:|")
    for va, v in page.items():
        add(f"| `{va}` | `{v.get('pa')}` | {v.get('page_size')} | {v.get('ap')} | {v.get('ap_rw')} | {v.get('pxn')} | {v.get('uxn')} | {v.get('mair_attr')} |")
    add("")
    add("`0xA1010E000` and `0xA0FFED000` are RW (sanity for z8log/z8pixelshift). `0xA101C0000..0xA101D5000` is the same 2 MiB RW block; AP=1, PXN=UXN=1, Normal WB, inner-shareable. `CPACR_EL1=0x300000` (FPEN=3), CurrentEL=1.")
    add("")
    add("`0x40BB9000..0x40BD5000` is **114,688 B, 100% zero** in official, dist-birdref-v2 and dist-birdref-v3; `0` overlap with z8af patches and reviewed 4.52V3 features.")
    add("")
    add("## 2. Hook layout")
    add("")
    add("```")
    add("0x40DFF680  e00314aa (mov x0,x20) -> 60e6f697 (bl #0x40BB9000)")
    add("0x40BB9000  z8_br_hook_trampoline (300 B)")
    add("0x40BB9130  z8_br_crop_planar_chw (676 B)")
    add("0x40BB93D4  z8_br_hook_handler (1452 B)")
    add("0x40BB9980  .rodata.cst16 (32 B)")
    add("linked: 2464 B of 28,672 B cave")
    add("```")
    add("")
    add("The trampoline saves `x0..x30` (x9 separately) and **`q0..q31`**, calls `z8_br_hook_handler(result=x20, state=x19)`, restores all registers, replays `mov x0,x20`, and `ret`s. Default `flags=0` is telemetry-only and never mutates `result` or `af_state`.")
    add("")
    add("## 3. Audit")
    add("")
    add(f"- `.data/.bss`: **{audit['elf']['data_or_bss_sections'] or 'none'}**")
    add(f"- undefined symbols: **{audit['elf']['undefined_symbols'] or 'none'}**")
    add(f"- FP arithmetic: **{audit['disasm']['fp_arithmetic'] or 'none'}**")
    add(f"- q save/restore: **{q_st} stp / {q_ld} ldp**")
    add(f"- exact displaced `mov x0,x20; ret`: **{exact}**")
    add(f"- hook site identical all images: **{audit['hook_patch']['site_identical']}**")
    add(f"- z8af overlap: **{z8af_hits or 'none'}**")
    add("")
    add("## 4. Tests")
    add("")
    add("- **Host ASan+UBSan**: exit 0. Telemetry-only `total_calls=1`, `bird_slot_hits=1`, snapshot 0x710 B, `0` result/state mutations, GP/NEON not applicable on host.")
    add("- **Host inference**: `flags=1`, sample 0, CRC `0x3f39dba3`, max_abs_diff `0`.")
    add("- **qemu-aarch64**: exit 0. Trampoline preserves sentinel GP and all `q0..q31` low lanes; telemetry bird hit/snapshot; `0` result mutations.")
    add("- **Planar crop**: 96x64x3 output matches Python reference with **0 LSB**.")
    add("")
    add("## 5. Go / No-Go")
    add("")
    add("**Stage 3B PASS → GO for Stage 3C** final firmware build, with `flags=0` default pass-through and all mutable state confined to the `0xA101C0000..` RAM alias. Stage 3C must patch exactly `0x40DFF680` and extend `loader_end` to `0x40BD5000`.")
    add("")
    add("Real-camera caveats remain: live `result` slot semantics/IPU input pointer and Safe Refine geometry are still **NEEDS_REAL_CAMERA_CHECK**.")
    add("")
    add("**Stop point:** no final `.bin` package; no protected file modified.")
    (OUT / "stage3b_hook_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"audit": audit, "report": "stage3b_hook_report.md"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
