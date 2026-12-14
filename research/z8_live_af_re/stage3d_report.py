#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Stage 3D publish/R audit report generator."""
from __future__ import annotations

import json
import pathlib
import sys

sys.dont_write_bytecode = True
OUT = pathlib.Path(__file__).resolve().parent


def main() -> int:
    dis = json.loads((OUT / "stage3d_disasm.json").read_text(encoding="utf-8"))
    R = 0x0A03227884
    D = 0x0A0375080
    R2 = 0x0A03227C50

    data = {
        "schema": "z8-live-af-stage3d-publish/v1",
        "official_eg_sha256": dis["official_eg_sha256"],
        "addresses": {
            "R": hex(R),
            "D": hex(D),
            "R2": hex(R2),
            "R_zero_builder": "0x40384D50",
            "list_builder": "0x403805BC",
            "native_dynamic_handler": "0x403803EC",
            "southbridge_append_hook": "0x40380470",
            "publish": "0x40DB56E0",
            "prepublish": "0x40DB55C4",
            "publish_caller": "0x40DADE4C",
            "upstream_transform": "0x40DB36DC",
        },
        "R_layout": {
            "list_A": {
                "item_base": "R+0x24",
                "stride": 12,
                "count": "R+0x324 (u32)",
                "item_fields": {
                    "+0x00": "32-bit load; box x/y or packed 2x u16 (PROVEN load width; u16 split NEEDS_QEMU)",
                    "+0x04": "32-bit load; box w/h or packed 2x u16 (PROVEN load width; u16 split NEEDS_QEMU)",
                    "+0x08": "third u32 not read by 0x403805BC",
                },
                "capacity": "60 inferred from (0x324-0x24)/12; no explicit cap instruction",
            },
            "list_B_native_dynamic": {
                "item_base": "R+0x340",
                "stride": 12,
                "slots": 8,
                "active_flags": "R+0x3A4..R+0x3AB (ldrb, one per slot)",
                "evidence": "0x403803EC loop x24=0..7; x25=R+0x3A4; item base R+0x340",
            },
            "header": {
                "R+0x04": "u32 type/style, read by 0x403805BC",
                "R+0x0C": "u32, one of the two style/category sources read by 0x403805BC",
                "R+0x1C": "u32, fallback style/category source read by 0x403805BC",
                "R+0x14": "South-Bridge docs call this the category/last-item field and temporarily write 5; 0x403805BC itself reads R+0x0C not +0x14 (discrepancy; NEEDS_QEMU)",
                "R+0x18": "used by S2 AF-rect/bitmap path per external docs; not read by 0x403805BC",
                "R+0x3A4": "u32 pattern copied to UI state +0x540; overlaps active flag bytes",
                "R+0x3A8": "u32 pattern copied to UI state +0x544",
                "R+0x3AC": "8-byte tail passed to 0x403809BC",
                "R+0x3B4/0x3B6": "u16 fields passed to callback at 0x40380130",
                "R+0x3C4": "end of 0x3C4-byte zeroed R region; R2-8 = 0x0A03227C48",
            },
            "destination_record": {
                "stride": 20,
                "fields": {
                    "+0x00": "u32 store from R item +0x00",
                    "+0x04": "u32 store from R item +0x04",
                    "+0x08": "u8 type from 0x403806A4",
                    "+0x0C": "u32 mode argument (w21)",
                    "+0x10": "not written by 0x403805BC",
                },
            },
        },
        "R_writers": {
            "arm64_direct_references": [
                {
                    "va": "0x40384D50",
                    "instruction": "movz x0,#0x7884; movk #0x322; movk #0xa -> 0x0A03227884",
                    "then": "memset(R,0,0x3C4) at 0x40384D60",
                    "tag": "PROVEN_STATIC",
                }
            ],
            "R_item_or_count_writes": "No ARM64 writer of R+0x24..R+0x324 was found in the whole-EG scan. The list builder and native dynamic handler only read these fields. External South-Bridge docs attribute them to the detection engine/DSP. Tag: NEEDS_REAL_CAMERA_CHECK.",
            "raw_pointer_hits": 0,
        },
        "D_layout": {
            "base": "0x0A0375080",
            "evidence": "0x40DB5784 x24=0x0A0375080; publish writes x24 fields",
            "fields": {
                "+0x40": "u32 mode/state read, compared with context+0x8",
                "+0x44": "u32, compared <=2",
                "+0x4C": "u32, dispatch/type",
                "+0x58/+0x5A/+0x5C": "s16/u16 geometry candidate (x,y,size)",
                "+0x6C/+0x6E/+0x70": "s16/u16 geometry candidate",
                "+0x80/+0x82/+0x84": "s16/u16 geometry candidate",
                "+0x94/+0x96/+0x98": "s16/u16 geometry candidate; +0x98 also read as u16 gate",
                "+0xA8/+0xAA/+0xAC": "s16/u16 geometry; D+0xAC compared with 0x32",
                "+0xB0": "external docs name D+0xB0 as geometry, but no ARM64 read/write of D+0xB0 was found in the inspected publish path; NEEDS_REAL_CAMERA_CHECK",
                "+0x150": "u32 mode/state read",
                "+0x248/+0x24A/+0x24C/+0x24E": "s16/s16/s16/u16 screen AF rectangle",
                "+0x900": "u32 count/aux read",
            },
            "tag": "PROVEN_STATIC accesses; exact semantics of flags vs geometry NEEDS_REAL_CAMERA_CHECK",
        },
        "publish": {
            "entry": "0x40DB56E0 sub sp,sp,#0x80",
            "caller": "0x40DADE4C BL; x20=[[x19]+0x9E0] context",
            "prepublish": "0x40DB55C4 packs 4 u16 from x21 into 0x0A0375078 via bfi",
            "mode_masks": [
                {"va": "0x40DB588C", "word": "0x52870F41", "bytes": "410f8752", "mask": "0x387A"},
                {"va": "0x40DB58D0", "word": "0x52870B49", "bytes": "490b8752", "mask": "0x385A"},
                {"va": "0x40DB5C28", "word": "0x52860349", "bytes": "49038652", "mask": "0x301A"},
            ],
            "R_connection": "No direct R=0x0A03227884 read/write inside 0x40DB56E0. It writes D only. R and D are separate in the inspected ARM64 path; the DSP/other-core bridge is not proven.",
            "bird": "No 0x2E8/744/catalog-slot-6 compare in 0x40DB56E0. w25=[context+0x58] selects mode masks; Bird vs People/Animal/Vehicle is not statically proven. NEEDS_REAL_CAMERA_CHECK.",
            "head_eye": "No explicit head/eye part in D; boxes are 4x s16/u16 geometry. South-Bridge reports S/M eye-level vs L face-level (R-item 36x40 vs 100x112) as an open granularity question. No head-to-eye promotion is proven.",
        },
        "upstream": {
            "call_chain": "0x40DADE4C -> 0x40DB55C4 -> 0x40DB36DC / 0x4105665C -> 0x40DB56E0",
            "ipu_link": "No reference to 0x40C9B6B4, 0xA02E90120, 0xA02E901A0, or an IPU job/source pointer in 0x40DB36DC/0x40DB55C4/0x40DB56E0. The pixel/frame pointer remains a separate NEEDS_REAL_CAMERA_CHECK item.",
        },
        "hook_candidates": {
            "0x40380470": {
                "bytes": "880640b9",
                "instruction": "ldr w8,[x20,#4]",
                "why": "South-Bridge real-camera append hook tail; appends native dynamic list; UI only",
            },
            "0x403805BC": {
                "bytes": "fa0f1bf8",
                "instruction": "str x26,[sp,#-0x50]!",
                "why": "list builder entry; reads R+0x324/R+0x24; UI output list only",
            },
            "0x40DB56E0": {
                "bytes": "ff0302d1",
                "instruction": "sub sp,sp,#0x80",
                "why": "detection publish entry; writes D; no R",
            },
            "0x40DB5840": {
                "bytes": "005b4179",
                "instruction": "ldrh w0,[x24,#0xac]",
                "why": "D geometry gate; single-field",
            },
            "identical_images": {
                "official": True,
                "dist-v2": True,
                "dist-v3-452": True,
            },
            "z8af_conflict": "0x40DFF688 only; none of the candidates overlap.",
            "D1_D7_conflict": "D1 0x40DB588C, D2 0x40DB58D0, D3 0x40DB5C28, D4 0x40F18DE8, D5 0x40E3E698, D6 0x40F2CB34, D7 0x40E2F7D8: none at the candidate entry addresses. Exact preimages verified in official; external D1-D7 are 4-byte words.",
            "external_patches": [
                {"id": "D1", "va": "0x40DB588C", "stock_word": "0x52870F41", "stock_bytes": "410f8752"},
                {"id": "D2", "va": "0x40DB58D0", "stock_word": "0x52870B49", "stock_bytes": "490b8752"},
                {"id": "D3", "va": "0x40DB5C28", "stock_word": "0x52860349", "stock_bytes": "49038652"},
                {"id": "D4", "va": "0x40F18DE8", "stock_word": "0x52860B09", "stock_bytes": "090b8652"},
                {"id": "D5", "va": "0x40E3E698", "stock_word": "0x52860B0B", "stock_bytes": "0b0b8652"},
                {"id": "D6", "va": "0x40F2CB34", "stock_word": "0x121F006A", "stock_bytes": "6a001f12"},
                {"id": "D7", "va": "0x40E2F7D8", "stock_word": "0x360000C0", "stock_bytes": "c0000036"},
            ],
            "D1_D7_source": "https://github.com/South-Bridge/z8-single-point-subject-detection/blob/main/docs/06-dynamic-area.md",
            "best": "No single hook updates both AF focus and UI: 0x40DB56E0 is the detection publish/D path; 0x403805BC/0x40380470 is the UI list path. A dual-telemetry diagnostic is the only honest next step.",
        },
        "go_no_go": {
            "production_hook": "NO-GO until R writers, Bird mode, head/eye representation, and the R-D bridge are proven on a real camera.",
            "diagnostic": "GO for read-only telemetry at 0x40DB56E0 and 0x403805BC (or 0x40380470) with preserved registers/stack; no mutation.",
        },
    }

    (OUT / "stage3d_publish_map.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

    lines = []
    add = lines.append
    add("# Stage 3D — R=0x0A03227884 / 0x40DB56E0 Read-Only Publish Audit")
    add("")
    add("**Status: Stage 3D complete; STOPPED for Gate 3D review. No hook C code or firmware patch was written.**")
    add("")
    add("## 1. Exact R layout")
    add("")
    add("`R = 0x0A03227884`; direct ARM64 construction and zeroing is at `0x40384D50`:")
    add("")
    add("```")
    add("0x40384D50: movz x0,#0x7884")
    add("0x40384D54: movk x0,#0x322,lsl #16")
    add("0x40384D58: movk x0,#0xa,lsl #32")
    add("0x40384D60: mov w2,#0x3c4")
    add("0x40384D6c: bl 0x4127ab40        ; memset(R,0,0x3c4)")
    add("```")
    add("")
    add("### List A — detection items")
    add("")
    add("| field | proof |")
    add("|---|---|")
    add("| `R+0x324` count | `0x40380624: ldr w8,[x20,#0x324]` |")
    add("| item base `R+0x24`, stride 12 | `0x40380638: add x25,x20,#0x28`; `0x40380640: ldur w9,[x25,#-4]`; `0x40380658: ldr w9,[x25],#0xc` |")
    add("| item +0/+4 are 32-bit loads | `ldur w9` / `ldr w9`; destination stores `stur w9,[x26,#-8]` and `stur w9,[x26,#-4]` |")
    add("| item +8 is not read by builder | loop advances by `#0xc`; third word not loaded |")
    add("")
    add("Destination records are 20 B: `+0` u32, `+4` u32, `+8` u8 type, `+0xC` u32 mode, `+0x10` unwritten. `strb w0,[x26]` and `str w21,[x26,#4]` prove the last two.")
    add("")
    add("**Capacity:** `(0x324-0x24)/12 = 60`, but there is no explicit cap instruction; treat 60 as inferred.")
    add("")
    add("### List B — native dynamic assist points")
    add("")
    add("`0x403803EC` (native dynamic handler) loops 8 slots:")
    add("")
    add("```")
    add("0x40380418: add x25,x20,#0x3a4")
    add("0x40380428: ldrb w8,[x25,x24]")
    add("0x40380430: add x8,x25,x23")
    add("0x40380438: ldur w9,[x8,#-0x64]   ; R+0x340 + i*12")
    add("0x40380440: ldur w8,[x8,#-0x60]   ; R+0x344 + i*12")
    add("```")
    add("")
    add("Active flags are `R+0x3A4..R+0x3AB`; items are `R+0x340 + i*12` for 8 slots.")
    add("")
    add("### Header / discrepancy")
    add("")
    add("`0x403805BC` reads `R+0x04`, `R+0x0C`, `R+0x1C`, `R+0x324`. It does **not** read `R+0x14`. South-Bridge docs call `R+0x14` the category/last-item field and temporarily write 5; that is a real-camera observation, but the official list-builder disassembly reads `R+0x0C` instead. This discrepancy is tagged **NEEDS_REAL_CAMERA_CHECK** and is not silently reconciled.")
    add("")
    add("**No ARM64 writer of R+0x24..R+0x324 was found.** The only ARM64 direct reference constructs and zeroes R. External docs attribute the items/count to the detection engine/DSP. That remains **NEEDS_REAL_CAMERA_CHECK**.")
    add("")
    add("## 2. D and publish path")
    add("")
    add("`0x40DB56E0` uses `x24 = 0x0A0375080` (`0x40DB5784`), not R. Its caller is `0x40DADE4C`; x20 is `[[x19]+0x9E0]`. `0x40DB55C4` packs a four-u16 box into `0x0A0375078`. `0x40DB36DC` transforms boxes via `0x4105665C`/`0x41057CA0`.")
    add("")
    add("D fields read/written: `+0x40`, `+0x44`, `+0x4C`, `+0x58/5A/5C`, `+0x6C/6E/70`, `+0x80/82/84`, `+0x94/96/98`, `+0xA8/AA/AC`, `+0x150`, `+0x248/24A/24C/24E`, `+0x900`. `D+0xAC` is a u16 geometry value compared with `0x32`; `D+0xB0` is named by external docs but is not read in the inspected path (NEEDS).")
    add("")
    add("**Mode masks (exact):**")
    add("")
    add("```")
    add("0x40DB588C: 410f8752 = 0x52870F41 / 0x387A")
    add("0x40DB58D0: 490b8752 = 0x52870B49 / 0x385A")
    add("0x40DB5C28: 49038652 = 0x52860349 / 0x301A")
    add("```")
    add("")
    add("No `0x2E8`/744/catalog-slot-6 compare exists in this path; Bird vs People/Animal/Vehicle is not statically proven. No explicit head/eye part field or promotion is proven. South-Bridge's 36x40 vs 100x112 observation remains an open granularity question.")
    add("")
    add("## 3. IPU / frame-buffer link")
    add("")
    add("No reference to `0x40C9B6B4`, `0xA02E90120`, `0xA02E901A0`, or an IPU job/source pointer occurs in `0x40DB36DC`, `0x40DB55C4`, or `0x40DB56E0`. The pixel/frame pointer is still separate: **NEEDS_REAL_CAMERA_CHECK**.")
    add("")
    add("## 4. Hook candidates and conflict")
    add("")
    add("| VA | bytes | instruction | role |")
    add("|---|---|---|---|")
    add("| `0x40380470` | `880640b9` | `ldr w8,[x20,#4]` | South-Bridge real-camera append tail; UI list |")
    add("| `0x403805BC` | `fa0f1bf8` | `str x26,[sp,#-0x50]!` | list builder entry; R->UI |")
    add("| `0x40DB56E0` | `ff0302d1` | `sub sp,sp,#0x80` | detection publish entry; D |")
    add("| `0x40DB5840` | `005b4179` | `ldrh w0,[x24,#0xac]` | D geometry gate |")
    add("")
    add("All four preimages are identical in official, `dist-v2` and `dist-v3-452`. `0x40DFF688` z8af patch does not overlap. D1–D7 are at `0x40DB588C`, `0x40DB58D0`, `0x40DB5C28`, `0x40F18DE8`, `0x40E3E698`, `0x40F2CB34`, `0x40E2F7D8`; none is one of the candidate entries. Official stock words at those seven VAs are `52870F41 / 52870B49 / 52860349 / 52860B09 / 52860B0B / 121F006A / 360000C0`. External source: [South-Bridge 06-dynamic-area.md](https://github.com/South-Bridge/z8-single-point-subject-detection/blob/main/docs/06-dynamic-area.md).")
    add("")
    add("**No single hook updates both AF focus and UI.** `0x40DB56E0` is the D/publish path; `0x403805BC`/`0x40380470` is the R/UI path. A dual-telemetry diagnostic is the only honest next step.")
    add("")
    add("## 5. Go / No-Go")
    add("")
    add("- **NO-GO** for a production eye-refinement/head-to-eye hook until R writers, Bird mode, head/eye representation, and the R↔D bridge are proven on a real camera.")
    add("- **GO** for read-only dual telemetry at `0x40DB56E0` and `0x403805BC`/`0x40380470`, with full register/stack preservation and zero mutation.")
    add("")
    add("**Stop point:** no hook C code and no firmware patch.")
    (OUT / "stage3d_publish_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote stage3d_publish_map.json/stage3d_publish_report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
