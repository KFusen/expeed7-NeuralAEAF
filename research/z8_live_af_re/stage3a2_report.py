#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Stage 3A-2: update hook map and write the callgraph / Go-No-Go report."""
from __future__ import annotations

import json
import pathlib
import sys

sys.dont_write_bytecode = True
OUT = pathlib.Path(__file__).resolve().parent
MAP = OUT / "stage3a_af_hook_map.json"


def main() -> int:
    m = json.loads(MAP.read_text(encoding="utf-8"))
    scan = json.loads((OUT / "stage3a2_scan.json").read_text(encoding="utf-8"))

    m["stage3a2"] = {
        "schema": "z8-live-af-stage3a2-callgraph/v1",
        "whole_eg_direct_branch_scan": scan["direct_branches"],
        "data_refs_adrp_add": scan["data_refs"],
        "true_af_consumer": {
            "call_site": "0x40DFF680: e00314aa mov x0,x20; 0x40DFF684: e10313aa mov x1,x19; 0x40DFF688: 0a900094 bl #0x40E236B0",
            "official_bl": "0x40DFF688 = 0a900094 (bl 0x40E236B0)",
            "dist_birdref_v2_v3_bl": "0x40DFF688 = 5e92cf97 (bl 0x401E4000, z8af core)",
            "function": "0x40E236B0 AF subject-detection consumer; x19 = result object, x22 = AF state, x20 = callback/context",
            "tag": "PROVEN_STATIC callgraph/call-site; box semantics still partial",
        },
        "bird_gate_candidate": {
            "field": "result+0x124 + 0x100*i for i=0..5",
            "compare": "0x40E237EC: ldr w8,[x19,#0x124]; cmp w8,#6; b.ne; repeated at +0x224/+0x324/+0x424/+0x524/+0x624",
            "catalog_cross_reference": "0xA028133A8 model_id=0x2E8, catalog_slot=6",
            "tag": "PROVEN_STATIC compare and slot-6 catalog cross-reference; exact Bird runtime value NEEDS_QEMU",
            "correction": "The earlier job+0x34 candidate is wrong: 0x407C2C48 stores w15=1 into [job+0x34]; it is not a Bird selector.",
        },
        "job_builder": {
            "function": "0x407C2AA0",
            "callers": ["0x407C55E0", "0x407C7394"],
            "facts": [
                "x20 = 0xA04760258 static job object",
                "job+0x20 = source+0x00 (x11 = qword from [source])",
                "job+0x38 = source+0x20 (x8 = [x19,#0x20])",
                "job+0x48 = computed pair (d1)",
                "job+0x50 = computed w10",
                "job+0x58 = 0xA04760360 global",
                "job+0x60 = 2",
                "job+0x34 = 1 (strb w15,[x20,#0x34], w15=1)",
                "job+0x18 and job+0x30 are not written by this builder; caller/other path remains NEEDS_QEMU",
            ],
            "tag": "PROVEN_STATIC fields written by 0x407C2AA0; +0x18/+0x30 ownership NEEDS_QEMU",
        },
        "af_box_structure": {
            "result_object": "x19 at 0x40E236B0 (x0 at 0x40DFF680)",
            "slot_array": "6 slots, stride 0x100; active flag +0x118, class/slot +0x124",
            "observed_fields": [
                "+0x04 copied to AF state +0x18c",
                "+0x18 active flag",
                "+0x1c count/mode",
                "+0x2c compared with 0x31",
                "+0x118/+0x124, +0x218/+0x224, ... +0x618/+0x624",
            ],
            "four_u16_box": "0x40DFF6B8 reads +8/+0xa/+4/+6 (4 x u16) and clamps; no score/class in that helper",
            "six_u16_record": "No target 6 x u16 (12 B) score/class record was found in the scanned regions; the e7 host record remains the only exact 6 x u16 contract.",
            "tag": "PROVEN_STATIC field accesses; geometry/ownership/mutation NEEDS_QEMU",
        },
        "true_hook_site": {
            "va": "0x40DFF680",
            "bytes": "e00314aa",
            "instruction": "mov x0,x20",
            "identical_images": scan["hook_site_bytes"]["0x40dff680"],
            "why": "8 bytes before the z8af-patched call site 0x40DFF688; executes before z8af core, with x20=result object and x19=AF state",
            "z8af_conflict": "0 bytes overlap: z8af patches 0x40DFF688 only; candidate 0x40DFF680/684 identical in all three images",
            "feature_conflict": "0 overlap with reviewed 4.52V3 feature edit ranges",
            "tag": "PROVEN_STATIC site/bytes/conflict; Safe Refine mutation not yet authorized",
        },
        "scratch": {
            "candidate": "0x40BB9000..0x40BCC000 = 77,824 B (76 KiB)",
            "zero_in_all_images": True,
            "module_end": "0x40BB8898; page end 0x40BB9000",
            "current_loader_end": "0x40BB9000",
            "proposed_loader_end": "0x40BCC000",
            "why_qtest_failed": "The qtest probe made no change at ANY of six tested addresses, including 0x45000000 and 0x40C00000; the probe is therefore inconclusive, not evidence of read-only. Separately, 0x40BB9000 is exactly the current loader end, so the current boot loader does not copy that page into RAM.",
            "static_fact": "The 76 KiB range is zero in official, dist-birdref-v2 and dist-birdref-v3. Extending loader_end to 0x40BCC000 is page-aligned and within 0x40C00000.",
            "tag": "PROVEN_STATIC zero range/proposed extension; RW/MMU NEEDS_QEMU",
            "other_zero_ranges": [
                {"range": "0x409ED000..0x409F0000", "bytes": 12288, "zero": True},
                {"range": "0x40B0E000..0x40B0F100", "bytes": 4352, "zero": True},
            ],
            "verdict": "No >=72 KiB region is proven RW. Extend loader_end to 0x40BCC000 in Stage 3B, then verify CPU0 MMU write-read-restore before allocating the 72 KiB hook state.",
        },
        "go_no_go": {
            "decision": "GO for a safe diagnostic telemetry hook at 0x40DFF680; NO-GO for live Safe Refine / Head-to-Eye mutation.",
            "reasons": [
                "True AF consumer and class-slot gate candidate are now identified (0x40DFF680 / result+0x124==6).",
                "z8af only patches 0x40DFF688; 0x40DFF680 is free and byte-identical.",
                "Box geometry/ownership and legal insertion are not proven.",
                "76 KiB scratch is statically zero but not yet proven RW; loader_end extension is required.",
            ],
            "next_stage3b": "Extend loader_end to 0x40BCC000, prove CPU0 RW, install telemetry-only hook at 0x40DFF680, capture live Bird job boxes, then decide Safe Refine.",
        },
    }

    # Update the primary answer fields in the original map.
    q1 = m["Q1_bird_744_gate"]
    q1["runtime_gate_candidate_v2"] = {
        "field": "result+0x124 (+0x100*i, i=0..5)",
        "compare": "cmp #6 at 0x40E237EC and mirrors +0x224/+0x324/+0x424/+0x524/+0x624",
        "catalog_cross_reference": "catalog_slot 6 / model_id 0x2E8",
        "tag": "PROVEN_STATIC compare + catalog cross-reference; exact Bird runtime value NEEDS_QEMU",
    }
    q1["job_0x34_correction"] = "0x407C2C48 writes w15=1 into [job+0x34]; this is not the Bird selector."
    q2 = m["Q2_box_struct"]
    q2["candidate_result_slots"] = {
        "base": "result x19 in 0x40E236B0",
        "stride": "0x100",
        "count": 6,
        "active_flag": "+0x118 + 0x100*i",
        "class_slot": "+0x124 + 0x100*i",
        "tag": "PROVEN_STATIC accesses; geometry and legal mutation NEEDS_QEMU",
    }
    q2["true_af_consumer"] = "0x40DFF688 -> 0x40E236B0; z8af patches the call at 0x40DFF688"
    q4 = m["Q4_hook"]
    q4["low_level_fallback_site"] = q4.get("candidate_site", {})
    q4["candidate_site"] = {
        "va": "0x40DFF680",
        "file_offset": "0xC9F680",
        "original_bytes_hex": "e00314aa",
        "original_instruction": "mov x0,x20",
        "tag": "PROVEN_STATIC preferred true-AF pre-consumer site; bytes identical all three images",
        "images": scan["hook_site_bytes"]["0x40dff680"],
        "function": "0x40DFF6xx pre-AF wrapper; x20 = result object, x19 = AF state; 0x40DFF688 calls 0x40E236B0",
        "gate_candidate": "result+0x124 == 6 (plus +0x224/+0x324/+0x424/+0x524/+0x624)",
        "relocation_note": "Replay mov x0,x20; the z8af core call at 0x40DFF688 remains the next instruction and is preserved; 0 overlap with z8af.",
    }
    q4["true_af_hook_site"] = {
        "va": "0x40DFF680",
        "bytes": "e00314aa",
        "identical_images": True,
        "tag": "PROVEN_STATIC; safer diagnostic telemetry site",
    }
    q4["superseded_low_level_site"] = "0x40C9B8C8 is IPU driver/state, not the AF box consumer; retain only as fallback."
    q4["scratch"]["proposed_range"] = ["0x40BB9000", "0x40BCC000"]
    q4["scratch"]["proposed_loader_end"] = "0x40BCC000"
    q4["scratch"]["tag"] = "PROVEN_STATIC zero range; RW/MMU NEEDS_QEMU"
    q4["scratch"]["finding"] = (
        "0x40BB9000 is exactly the current loader end, so it was not copied/mapped by the "
        "current boot loader; qtest writes there are not evidence of RW. The 76 KiB range is "
        "zero in all three images. Extend loader_end to 0x40BCC000 in Stage 3B and prove "
        "CPU0 MMU write-read-restore before allocating the 72 KiB hook state."
    )
    q4["go_no_go"] = m["stage3a2"]["go_no_go"]

    MAP.write_text(json.dumps(m, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    lines = []
    add = lines.append
    add("# Stage 3A-2 — Whole-EG Callgraph, True AF Consumer, and Scratch Audit")
    add("")
    add("**Status: Stage 3A-2 complete; STOPPED for Gate 3A-2 review. No hook C code or firmware patch was written.**")
    add("")
    add("## 1. Whole-EG direct callgraph")
    add("")
    add("| target | direct callers |")
    add("|---|---|")
    for target, hits in scan["direct_branches"].items():
        add(f"| `{target}` | {', '.join(h['va'] + ' (' + h['kind'] + ')' for h in hits) if hits else 'none'} |")
    add("")
    add("`ADRP+ADD` references to `0xA02813358/0xA028133A8/0xA02E902C8/0xA02E901A0/0xA02E90120/0xA02E901A8`: **none found** in this scan; the catalog is data consumed by the IPU/resource path rather than a direct ARM compare.")
    add("")
    add("## 2. True upstream AF consumer")
    add("")
    add("**PROVEN_STATIC** — the real pre-AF call is:")
    add("")
    add("```")
    add("0x40DFF680: e00314aa  mov x0,x20")
    add("0x40DFF684: e10313aa  mov x1,x19")
    add("0x40DFF688: 0a900094  bl #0x40E236B0   (official)")
    add("0x40DFF688: 5e92cf97  bl #0x401E4000   (dist-birdref-v2/v3 z8af core)")
    add("```")
    add("")
    add("Function `0x40E236B0` is the AF subject-detection consumer:")
    add("")
    add("```")
    add("x19 = result object (x0), x22 = AF state (x1), x20 = callback/context (x2)")
    add("0x40E236D4: ldrb w8,[x19,#0x18]")
    add("0x40E237EC: ldr w8,[x19,#0x124] ; cmp w8,#6 ; b.ne ...")
    add("0x40E23800: ldr w8,[x19,#0x224] ; cmp w8,#6 ...")
    add("0x40E237D4: ldr w8,[x19,#0x2c] ; cmp w8,#0x31")
    add("```")
    add("")
    add("**Q1 gate candidate:** result object `+0x124 + 0x100*i` for `i=0..5`, compared with **6**; catalog entry `0xA028133A8` is `model_id=0x2E8 (744), catalog_slot=6`. This is a strong static cross-reference, but the exact Bird runtime value still needs a live Bird job. The earlier `job+0x34` candidate is **corrected**: `0x407C2C48` stores `w15=1` into `[job+0x34]`, so it is not a bird selector.")
    add("")
    add("## 3. AF result object / box layout")
    add("")
    add("**Candidate result object:** six slots at stride `0x100`; active flag `+0x118`, class/slot `+0x124`; other observed fields `+0x04`, `+0x18`, `+0x1c`, `+0x2c`. `0x40DFF6B8` is a four-u16 box clamp helper (`+8/+0xa/+4/+6`), not the e7 6×u16 score/class record. No target 6×u16/12-byte score/class record was found in the scanned regions. **Box geometry, ownership, and legal eye insertion remain NEEDS_QEMU.**")
    add("")
    add("## 4. Job builder 0x407C2AA0")
    add("")
    add("**PROVEN_STATIC writes:**")
    add("")
    add("```")
    add("job+0x20 = source+0x00")
    add("job+0x38 = source+0x20")
    add("job+0x48 = computed pair")
    add("job+0x50 = computed w10")
    add("job+0x58 = 0xA04760360 global")
    add("job+0x60 = 2")
    add("job+0x34 = 1 (w15=1)")
    add("```")
    add("")
    add("`job+0x18` and `job+0x30` are not written by this function; their providers remain **NEEDS_QEMU**. `job+0x20 = source+0` is the best current candidate for the IPU input pointer, but the 384×256/format/stride is still unproven.")
    add("")
    add("## 5. Scratch / loader boundary")
    add("")
    add("The qtest probe made no change at **any** of the six tested addresses, including `0x45000000` and `0x40C00000`; it is therefore **inconclusive**, not proof of read-only. Separately, `0x40BB9000` is exactly the current loader end, so the current boot loader does not copy that page into RAM. The range `0x40BB9000..0x40BCC000` is **77,824 B (76 KiB) and 100% zero in official, dist-birdref-v2 and dist-birdref-v3**. Extending `loader_end` to `0x40BCC000` is page-aligned and below `0x40C00000`; RW still has to be proven after that extension.")
    add("")
    add("Other zero ranges: `0x409ED000..0x409F0000` (12,288 B), `0x40B0E000..0x40B0F100` (4,352 B). Neither is 72 KiB. **No >=72 KiB region is yet proven RW.**")
    add("")
    add("## 6. True hook site and conflict")
    add("")
    add("**Preferred diagnostic telemetry hook: `0x40DFF680`, bytes `e00314aa`**, identical in all three images; it is 8 bytes before the z8af patch at `0x40DFF688`, so **0 overlap**. It has `x20 = result object`, `x19 = AF state`, and reaches the true AF consumer. `0x40C9B8C8` is retained only as a low-level fallback; it is not the box consumer.")
    add("")
    add("## 7. Go / No-Go")
    add("")
    add("- **GO**: Stage 3B **diagnostic telemetry-only** hook at `0x40DFF680`, after extending loader_end to `0x40BCC000` and proving CPU0 MMU write-read-restore for the 76 KiB scratch.")
    add("- **NO-GO**: live Safe Refine or Head-to-Eye mutation. The result-slot geometry/ownership and legal insertion path are not proven, and scratch RW is not yet proven.")
    add("")
    add("**Stop point:** no hook C code and no firmware patch.")
    (OUT / "stage3a2_callgraph_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("updated", MAP, OUT / "stage3a2_callgraph_report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
