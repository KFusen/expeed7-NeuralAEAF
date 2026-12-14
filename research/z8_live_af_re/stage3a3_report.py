#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Generate Stage 3A-3 slot/mmu update and report."""
from __future__ import annotations

import json
import pathlib
import sys

sys.dont_write_bytecode = True
OUT = pathlib.Path(__file__).resolve().parent
MAP = OUT / "stage3a_af_hook_map.json"


def main() -> int:
    m = json.loads(MAP.read_text(encoding="utf-8"))
    mmu = json.loads((OUT / "mmu-probe.json").read_text(encoding="utf-8"))
    offs = json.loads((OUT / "stage3a3_offsets.json").read_text(encoding="utf-8"))
    walk = mmu["hmp"]["page_walk"]
    sysregs = mmu["hmp"]["sysregs"]

    slots = {
        "result_base": "x19 (0x40E236B0) / x20 (0x40DFF680)",
        "slot_count": 7,
        "slot0": {
            "base": "+0x000",
            "data_bytes": "0x100",
            "fields": {
                "+0x04": "u32",
                "+0x18": "u8",
                "+0x1c": "u32",
                "+0x2c": "u32",
                "+0x38": "u16",
                "+0x3c": "u16",
                "+0x4c": "u16",
                "+0x9c": "u16",
            },
        },
        "subject_slots_1_to_6": {
            "base_formula": "0x110 + 0x100*(slot-1)",
            "bases": ["0x110", "0x210", "0x310", "0x410", "0x510", "0x610"],
            "fields": {
                "+0x08": "u8 active flag",
                "+0x14": "u32 class/slot (compared with 6)",
            },
        },
        "z8af_shadow": {
            "arena_va": "0x401E4000",
            "copy_count": 7,
            "shadow_bases": ["0x000", "0x128", "0x240", "0x358", "0x470", "0x588", "0x6a0"],
            "shadow_stride": "0x118",
            "shadow_metadata": {"+0x18": "active u8", "+0x24": "class u32"},
            "tag": "PROVEN_STATIC from 0x401E4000 wrapper copy loop and 0x401E4500 consumer",
        },
        "bird_gate": {
            "condition": "active slot 1..6 with class == 6",
            "evidence": "0x40E237EC etc; catalog 0xA028133A8 slot6",
            "tag": "PROVEN_STATIC compare/catalog; live Bird value NEEDS_QEMU",
        },
        "coordinate_fields": {
            "candidate": "+0x38/+0x3c/+0x4c/+0x9c in slot0; 0x40DFF6B8 clamps +4/+6/+8/+0xa four-u16 box",
            "tag": "PROVEN_STATIC offsets; coordinate domain/axis semantics NEEDS_QEMU",
        },
    }

    mmu_table = {}
    for va, w in walk.items():
        if not isinstance(w, dict):
            mmu_table[va] = w
            continue
        mmu_table[va] = {
            "pa": w.get("pa"),
            "page_size": w.get("page_size"),
            "level": w.get("level"),
            "ap": w.get("ap"),
            "ap_rw": w.get("ap_rw"),
            "pxn": w.get("pxn"),
            "uxn": w.get("uxn"),
            "af": w.get("af"),
            "sh": w.get("sh"),
            "attr_idx": w.get("attr_idx"),
            "mair_attr": w.get("mair_attr"),
            "desc_pa": w.get("desc_pa"),
            "desc": w.get("desc"),
            "tag": "PROVEN_QEMU page-table walk",
        }

    m["stage3a3"] = {
        "schema": "z8-live-af-stage3a3-slots-mmu/v1",
        "slot_map": slots,
        "z8af_binary": {
            "core_lite": "0x401A0000, 1552 B, SHA-256 bddb329f... (saved in z8af_hashes.json)",
            "arena_v35": "0x401E4000, 7600 B",
            "production_wrapper": "0x401E4000 copies result slots to 0x118-stride shadow and calls 0x401E4500",
            "tag": "PROVEN_STATIC",
        },
        "job_builder_callers": {
            "0x407C55E0": "source struct built on stack at sp+0x380; source+0 from sp+0x280 (two qwords), source+0x10 from sp+0x334; no global frame pointer at call",
            "0x407C7394": "source struct built on stack at sp+0x460; source+0 from q1 at sp+0x2a0, source+0x10 from sp+0x470, source+0x18 d0, source+0x20 w9; no global frame pointer at call",
            "conclusion": "No accessible global latest-384x256 pointer was proven at 0x40DFF680; source is caller-stack data. NEEDS_REAL_CAMERA_CHECK.",
            "tag": "PROVEN_STATIC call-site/stack offsets; semantic pointer NEEDS_REAL_CAMERA_CHECK",
        },
        "mmu": {
            "sysregs": sysregs,
            "sctlr_el1": sysregs["SCTLR_EL1"]["value"],
            "cpacr_el1": sysregs["CPACR_EL1"]["value"],
            "fpen": 3,
            "current_el": 1,
            "page_walk": mmu_table,
            "all_targets_ap_ro": all(v.get("ap_rw") is False for v in mmu_table.values() if isinstance(v, dict) and "ap_rw" in v),
            "gdb_write_note": "GDB M write-read-restore succeeded at these VAs but QEMU debug writes bypass AP; page table AP=3 proves read-only. The writes are NOT CPU0 RW proof.",
            "scratch_verdict": "NO-GO: 0x40BB9000..0x40BCC000 is a 2 MiB block with AP=3 (RO), even after the temporary loader-end extension. The loader can copy it before MMU enable, but the runtime CPU cannot write it.",
            "tag": "PROVEN_QEMU",
        },
        "go_no_go": {
            "decision": "NO-GO for Stage 3B hook (including diagnostic telemetry with static scratch).",
            "reasons": [
                "All candidate scratch ranges are AP=3 RO in the live CPU0 page table.",
                "GDB writes bypass AP and do not prove CPU0 stores.",
                "Result slot geometry/ownership is partially mapped but Safe Refine insertion is still unproven.",
                "The true hook site 0x40DFF680 is valid and conflict-free, but it cannot be backed by static scratch yet.",
            ],
            "next": "Stage 3B must first obtain a genuinely writable RAM region or an approved page-table mapping change; then test a diagnostic-only hook.",
        },
    }

    q2 = m["Q2_box_struct"]
    q2["slot_map_v3"] = slots
    q4 = m["Q4_hook"]
    q4["live_mmu_v3"] = m["stage3a3"]["mmu"]
    q4["scratch"]["status"] = "NO-GO: AP=3 RO 2MiB block; GDB writes bypass AP"
    q4["scratch"]["tag"] = "PROVEN_QEMU (RO)"
    q4["scratch"]["proposed_range"] = ["0x40BB9000", "0x40BCC000"]
    q4["scratch"]["finding"] = (
        "Page walk at target VAs shows a 2MiB block descriptor with AP=3 (RO), "
        "PXN=0, UXN=0, AF=1, SH=3, AttrIdx=3, MAIR=0xFF. The extended loader copies "
        "the bytes before MMU enable, but CPU0 runtime stores are not permitted. "
        "GDB M writes bypass AP; they are not RW proof."
    )
    q4["go_no_go"] = m["stage3a3"]["go_no_go"]

    MAP.write_text(json.dumps(m, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    lines = []
    add = lines.append
    add("# Stage 3A-3 — Slot Field Map + CPU0 MMU/RW Proof")
    add("")
    add("**Status: Stage 3A-3 complete; STOPPED for Gate 3A-3 review. No hook C code or firmware patch was written.**")
    add("")
    add("## 1. Result / slot field map")
    add("")
    add("**Firmware result object** (`x19` in `0x40E236B0`, `x20` at `0x40DFF680`):")
    add("")
    add("| region | fields |")
    add("|---|---|")
    add("| slot 0, base `+0x000` | `+0x04 u32`, `+0x18 u8`, `+0x1c u32`, `+0x2c u32`, `+0x38 u16`, `+0x3c u16`, `+0x4c u16`, `+0x9c u16` |")
    add("| subject slots 1..6, base `0x110 + 0x100*(n-1)` | `+0x08 u8 active`, `+0x14 u32 class` |")
    add("")
    add("`0x40E237EC` reads slot1 class at `+0x124`; `+0x224/+0x324/+0x424/+0x524/+0x624` repeat for slots 2..6; class is compared with **6**, matching catalog entry `0xA028133A8` (`model_id=0x2E8`, `catalog_slot=6`).")
    add("")
    add("**z8af production wrapper** (`arena_v35.bin` at `0x401E4000`) copies **7** 0x100-byte blocks from the result object to an 0x118-stride shadow (`0x000, 0x128, 0x240, 0x358, 0x470, 0x588, 0x6a0`) and calls its inner consumer at `0x401E4500`. Shadow metadata is active `+0x18`, class `+0x24`, corresponding to firmware active `+0x08`, class `+0x14`.") 
    add("")
    add("`0x40DFF6B8` is a four-u16 clamp helper (`+4/+6/+8/+0xa`), not a 6×u16 score/class record. The exact geometry-to-coordinate-domain mapping and any eye sub-field remain **NEEDS_QEMU**.")
    add("")
    add("## 2. Job-builder callers")
    add("")
    add("- `0x407C55E0`: source struct is stack-local at `sp+0x380`; source+0 comes from `sp+0x280` (two qwords), source+0x10 from `sp+0x334`.")
    add("- `0x407C7394`: source struct is stack-local at `sp+0x460`; source+0 from `q1` at `sp+0x2a0`, source+0x10 from `sp+0x470`, source+0x18 `d0`, source+0x20 `w9`.")
    add("")
    add("**No accessible global latest-384x256/IPU frame pointer was proven at `0x40DFF680`.** The source is caller-stack data; the `job+0x20` source+0 field is a pointer candidate but its target/format/stride remain **NEEDS_REAL_CAMERA_CHECK**.")
    add("")
    add("## 3. CPU0 MMU/RW proof")
    add("")
    add("**PROVEN_QEMU** live CPU0 registers:")
    add("")
    add("```")
    add(f"CurrentEL = 1")
    add(f"CPACR_EL1 = {sysregs['CPACR_EL1']['value']}  (FPEN=3)")
    add(f"SCTLR_EL1 = {sysregs['SCTLR_EL1']['value']}")
    add(f"TTBR0_EL1 = {sysregs['TTBR0_EL1']['value']}")
    add(f"TTBR1_EL1 = {sysregs['TTBR1_EL1']['value']}")
    add(f"TCR_EL1   = {sysregs['TCR_EL1']['value']}")
    add(f"MAIR_EL1  = {sysregs['MAIR_EL1']['value']}")
    add("```")
    add("")
    add("**Live TTBR0 walk** (extended-loader temporary `/tmp` boot):")
    add("")
    add("| VA | PA | block | AP | RW | PXN | UXN | AF | SH | AttrIdx | MAIR attr |")
    add("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for va, w in mmu_table.items():
        if not isinstance(w, dict) or "pa" not in w:
            add(f"| `{va}` | ERROR | | | | | | | | | |")
            continue
        add(f"| `{va}` | `{w['pa']}` | {w['page_size']} | {w['ap']} | {w['ap_rw']} | {w['pxn']} | {w['uxn']} | {w['af']} | {w['sh']} | {w['attr_idx']} | {w['mair_attr']} |")
    add("")
    add("**Decision:** every tested VA is in a **2 MiB block with AP=3 (read-only)**. The temporary loader extension to `0x40BCC000` copies the bytes before MMU enable, but the runtime CPU page is still RO. GDB `M` write-read-restore succeeded only because QEMU debug writes bypass AP; this is **not** CPU0 RW proof. Therefore `0x40BB9000..0x40BCC000` is **NO-GO** for hook static scratch.")
    add("")
    add("Cacheability: MAIR attr `0xFF` = Normal memory, inner/outer write-back read/write-allocate; SH=3 = inner shareable. PXN=0 and UXN=0 = executable. AP=3 = read-only at EL1/EL0.")
    add("")
    add("## 4. Go / No-Go")
    add("")
    add("**NO-GO for Stage 3B hook**, including diagnostic telemetry with static scratch, because no proved writable RAM region exists. The true hook site `0x40DFF680` and class-6 slot gate are good; the blocker is writable memory, not the hook instruction.")
    add("")
    add("Next Stage 3B prerequisite: obtain a genuinely writable RAM region (or an approved page-table mapping change), then test a diagnostic-only hook.")
    add("")
    add("**Stop point:** no hook C code and no firmware patch.")
    (OUT / "stage3a3_slot_mmu_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("updated map/report")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
