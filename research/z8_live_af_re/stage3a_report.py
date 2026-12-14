#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Generate the Stage 3A hook map and engineering report from saved evidence."""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys

sys.dont_write_bytecode = True

OUT = pathlib.Path(__file__).resolve().parent
ROOT = OUT.parents[1]
BASE = 0x40160000
EG_SHA = "f85e0138e2f5e660ece8560de62e0d12cb795e0e14983e50f20b61dce906c46c"


def sha_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    data = json.loads((OUT / "data_windows.json").read_text(encoding="utf-8"))
    constants = json.loads((OUT / "constant_hits.json").read_text(encoding="utf-8"))
    scratch = json.loads((OUT / "scratch-probe.json").read_text(encoding="utf-8"))
    table_path = OUT / "resource_table_13168.bin"
    table = table_path.read_bytes()
    # The catalog entry is the second known model table in the same data area.
    model_entry = {
        "model_id": 0x2E8,
        "model_id_decimal": 744,
        "va": "0xA028133A8",
        "eg_offset": "0x4B1E3A8",
        "bytes_hex": "e802000000000000030000000600000000000000",
        "fields_u32": {"model_id": 0x2E8, "reserved_0x04": 0, "kind_0x08": 3, "catalog_slot_0x0C": 6, "reserved_0x10": 0},
        "tag": "PROVEN_STATIC",
        "evidence": "official_eg data at VA 0xA028133A8; raw little-endian u32s; table start 0xA02813358",
    }

    map_data = {
        "schema": "z8-live-af-stage3a-hook-map/v1",
        "stage": "3A",
        "generated_at": "2026-12-09",
        "base": hex(BASE),
        "data_va": "0xA02808000",
        "data_off": "0x4B13000",
        "official_eg": {
            "name": "eg2070_0311b0.bi",
            "sha256": EG_SHA,
            "bytes": 81807711,
            "tag": "PROVEN_STATIC",
        },
        "summary": {
            "bird_744_catalog_entry": "PROVEN_STATIC",
            "bird_runtime_gate": "NEEDS_QEMU / NEEDS_REAL_CAMERA_CHECK",
            "firmware_box_struct": "NEEDS_REAL_CAMERA_CHECK",
            "ipu_384x256_buffer": "PARTIAL_PROVEN_STATIC / NEEDS_QEMU",
            "live_nv12_pointer": "NEEDS_REAL_CAMERA_CHECK",
            "hook_site": "PROVISIONAL 0x40C9B8C8, bytes PROVEN identical",
            "scratch_rw": "NOT PROVEN; qtest physical write probe made no change",
            "execution_context": "task/ISR not proven; register obligations statically derived",
        },
        "Q1_bird_744_gate": {
            "question": "What exact field distinguishes a Bird/PCNNP744 job?",
            "model_catalog": {
                "table_base": "0xA02813358",
                "table_eg_offset": "0x4B1E358",
                "entry_stride": "0x14 (5 x u32)",
                "entries": [
                    {"index": 0, "model_id": "0x2D0", "kind": 3, "slot": 2},
                    {"index": 1, "model_id": "0x2E4", "kind": 3, "slot": 3},
                    {"index": 2, "model_id": "0x2EE", "kind": 3, "slot": 4},
                    {"index": 3, "model_id": "0x2F8", "kind": 3, "slot": 5},
                    {"index": 4, "model_id": "0x2E8", "kind": 3, "slot": 6},
                    {"index": 5, "model_id": "0x2F2", "kind": 3, "slot": 7},
                    {"index": 6, "model_id": "0x302", "kind": 3, "slot": 8},
                ],
                "tag": "PROVEN_STATIC",
                "evidence": "0xA02813358..0xA028133A8 raw u32 dump in resource_table_13168.bin; 0x2E8 field at entry+0",
            },
            "model_744_entry": model_entry,
            "runtime_state": {
                "ipu_shared_base_va": "0xA02E90120",
                "load_count_va": "0xA02E901A8",
                "control_block_va": "0xA02E901A0",
                "state_2c8_va": "0xA02E902C8",
                "tag": "PROVEN_STATIC address construction; runtime contents NEEDS_QEMU",
                "evidence": [
                    "0x40C9A8CC: mov x22,#0x1A8; movk #0x2E9,lsl16; movk #0xA,lsl32; ldr w23,[x22]; cmp w8,#0xE",
                    "0x40C9AF40: stores x9/x24/x19/x22 into [x21+0x7E0030/48/60/78/90/A0]",
                    "0x40C9B5A4: mov x19,#0x2C8; movk #0x2E9,lsl16; movk #0xA,lsl32 => 0xA02E902C8",
                ],
            },
            "candidate_job_field": {
                "field": "byte at job/source struct +0x34",
                "writer": "0x407C2C48: strb w15,[x20,#0x34]",
                "reader": "0x40C9B780: ldrb w10,[x21,#0x34]",
                "tag": "PROVEN_STATIC access only; semantic value for Bird is NEEDS_QEMU",
                "why_not_confirmed": "No compare/branch against 0x2E8 or against a catalog slot 6 was found in the target ranges; 0x2E8 only occurs as address high-half constants at 0x40C9A6B8/0x40C9A6D0 and as catalog data.",
            },
            "negative_finding": {
                "fact": "No immediate compare/move of 0x2E8 exists in the disassembled 0x40C9A860..0x40C9D100 or 0x402F2170..0x402F2B00 ranges.",
                "tag": "PROVEN_STATIC",
                "evidence": "constant_hits.json: only 0x2C8 state-base offsets; 0x2E8 appearances are address high-half movk at 0x40C9A6BC/0x40C9A6D4",
            },
            "gate_verdict": "NEEDS_QEMU / NEEDS_REAL_CAMERA_CHECK. The 744 catalog entry is exact, but the runtime selector/field is not proven. A production hook must pass through until this gate is proven on a live Bird-mode AF job.",
        },
        "Q2_box_struct": {
            "question": "Exact PCNNP744 decoded box struct and safe mutation support?",
            "host_reference_struct": {
                "source": "repos/e7-bird-network/wide_reference.c + consumer.py",
                "Box": {"bytes": 20, "fields": [
                    {"offset": 0, "name": "x", "type": "float32"},
                    {"offset": 4, "name": "y", "type": "float32"},
                    {"offset": 8, "name": "w", "type": "float32"},
                    {"offset": 12, "name": "h", "type": "float32"},
                    {"offset": 16, "name": "score", "type": "uint16"},
                    {"offset": 18, "name": "cls", "type": "uint16"},
                ]},
                "Report": {"bytes": 1028, "fields": [
                    {"offset": 0, "name": "visited", "type": "uint32"},
                    {"offset": 4, "name": "accepted", "type": "uint32"},
                    {"offset": 8, "name": "outputs", "type": "uint32"},
                    {"offset": 12, "name": "error_ordinal", "type": "uint32"},
                    {"offset": 16, "name": "error_field", "type": "uint32"},
                    {"offset": 20, "name": "initial", "type": "uint16[24]"},
                    {"offset": 68, "name": "ordinals", "type": "uint32[32]"},
                    {"offset": 196, "name": "candidates", "type": "Box[32]"},
                    {"offset": 836, "name": "result", "type": "uint16[16][6]"},
                ]},
                "record": {
                    "stride_bytes": 12,
                    "fields": [
                        {"offset": 0, "name": "center_x", "type": "uint16"},
                        {"offset": 2, "name": "center_y", "type": "uint16"},
                        {"offset": 4, "name": "width", "type": "uint16"},
                        {"offset": 6, "name": "height", "type": "uint16"},
                        {"offset": 8, "name": "score", "type": "uint16"},
                        {"offset": 10, "name": "class_slot", "type": "uint16"},
                    ],
                    "max_records": 16,
                    "max_candidates": 32,
                    "coordinate_domain": "384 x 256; x 0..383, y 0..255, w/h 1..384/256",
                    "score_range": "0..1000 integer",
                    "class_slots": "0..5 numeric; e7 docs explicitly say class slots remain unnamed",
                },
                "tag": "PROVEN_STATIC (host reference source, not target firmware)",
            },
            "firmware_box_struct": {
                "fact": "The inspected ARM64 target ranges do not contain the six-u16 result-record construction; 0x40C9C330 is a task-state updater (writes [x20+0x20], [x20+0x28], [x20+0x2c], [x19+0x64]), not a 12-byte box-array writer.",
                "tag": "NEEDS_REAL_CAMERA_CHECK",
                "evidence": "0x40C9C330..0x40C9C43C disassembly",
            },
            "slot1_head_slot3_eye": {
                "fact": "No document or disassembly proves that slot 1 means head and slot 3 means eye. e7-bird-network docs explicitly leave class slots unnamed.",
                "tag": "NEEDS_REAL_CAMERA_CHECK",
            },
            "safe_refine_recovery_mutation": {
                "fact": "No target-firmware box-list base/stride/count/insertion point is proven. Legal in-place eye replacement or slot1->slot3 promotion cannot be claimed.",
                "tag": "NEEDS_REAL_CAMERA_CHECK",
            },
            "verdict": "The host reference record is exact and useful for the future hook contract, but the actual Z8 AF tracker box list remains unproven. Do not write into any candidate array until a live Bird AF job is captured and its base/stride/ownership are proven.",
        },
        "Q3_frame_buffer": {
            "question": "Exact synchronized 384x256 IPU input buffer and optional Live-View NV12?",
            "network_input": {
                "fact": "e7-bird-network consumes exactly 294,912 bytes = u8 planar CHW[3,256,384]; not packed RGB888.",
                "tag": "PROVEN_STATIC (repo API)",
                "evidence": "network.py infer_planar: len(raw)==294912 and reshape(1,3,256,384); docs/03_INPUT_OUTPUT_API.txt",
            },
            "control_block_initialization": {
                "function": "0x40C9AF40",
                "facts": [
                    "0x40C9AF40 receives x21 base pointer and writes sub-buffer pointers at [x21+0x7E0014], [+0x7E0018], [+0x7E0030], [+0x7E0048], [+0x7E0060], [+0x7E0078], [+0x7E0090], [+0x7E00A0].",
                    "0x40C9B00C: str x8,[x23] with x23=0xA02E901A0 and x8=x21+0x7E0000.",
                    "x9=(x21+0x7E0B7)&~0xF; x24=x9+0x1E4; x19=x9+0x234; x22=x9+0x9D0.",
                    "0x40C9B054 and 0x40C9A8C8 branch/call 0x40D2B9C8 (DCache CleanInvalidate).",
                    "0x40D2BA24: 287e0bd5 dc civac,x8; 0x40D2BA34: dsb sy; loop covers [align64(x0), x0+len).",
                ],
                "tag": "PROVEN_STATIC instruction/address computation; live contents NEEDS_QEMU",
                "evidence": "ipu_init_af40.disasm.txt, ipu_init_tail.disasm.txt, ipu_loader_a860.disasm.txt",
            },
            "ipu_serializer": {
                "function": "0x40C0D2E8",
                "facts": [
                    "Reads source struct fields [x1], [x1+0x18], [x1+0x20], [x1+0x28], [x1+0x30], [x1+0x3c..0x4c], and writes IPU registers at x8+0x400/404/408/450/454/4b0/4c0/4c4/4c8/4cc/4d0/4d4.",
                    "0x40C0D3E0: ldr x9,[x1]; ldr x9,[x9,#0x20]; lsr #4; str w9,[x8,#0x434].",
                    "0x40C0D3EC: ldr x9,[x1,#0x30]; lsr #4; str w9,[x8,#0x440].",
                ],
                "candidate_frame_pointer": {
                    "field": "source/job struct +0x20",
                    "wiring": "0x40C0D3E0 reads [source] then [source+0x20], shifts right 4 and writes IPU register offset 0x434",
                    "other_candidates": ["+0x18 -> IPU +0x430", "+0x30 -> IPU +0x440"],
                    "tag": "PROVEN_STATIC field wiring; 384x256/format/stride NEEDS_QEMU",
                },
                "tag": "PROVEN_STATIC register field offsets; exact frame pointer/format NEEDS_QEMU",
                "evidence": "ipu_helpers.txt",
            },
            "exact_buffer_verdict": "The control block and serializer are proven, but no instruction proves which sub-buffer is the 384x256 PCNNP744 input, its stride, or its pixel format. The 294,912-byte planar CHW contract is the only proven format. Tag: NEEDS_QEMU / NEEDS_REAL_CAMERA_CHECK.",
            "live_nv12": {
                "fact": "No accessible Live-View NV12/YUV pointer or format was proven in the target ARM range or z8opengate/z8precapture sources.",
                "tag": "NEEDS_REAL_CAMERA_CHECK",
                "risk": "IPU 384x256 is frame-synchronized with the 744 boxes; a separate NV12 Live-View buffer has unknown frame phase and unknown ownership. Prefer IPU 384x256 for the first hook.",
            },
        },
        "Q4_hook": {
            "question": "Exact 1-instruction hook, conflicts, scratch RW, context?",
            "candidate_site": {
                "va": "0x40C9B8C8",
                "file_offset": "0xB3B8C8",
                "original_bytes_hex": "91c5fd97",
                "original_instruction": "bl #0x40C0CF0C",
                "tag": "PROVEN_STATIC",
                "images": {
                    "Z_8_0311.bin": "91c5fd97",
                    "dist-birdref-v2/Z_8_0452.bin": "91c5fd97",
                    "dist-birdref-v3/Z_8_0452.bin": "91c5fd97",
                },
                "function": "inside 0x40C9B6B4, after entry: x19 = caller source/job pointer; x26 = task index; x0=x22; x1=sp+0x1b0",
                "gate_candidate": "[x19+0x34] byte was read at 0x40C9B780 and is the only nearby per-job mode candidate; semantic Bird value is NEEDS_QEMU",
                "relocation_note": "A trampoline must replay the original BL target 0x40C0CF0C and return to 0x40C9B8CC; the 4-byte BL can be replaced by a BL to the trampoline.",
            },
            "conflict_audit": {
                "z8af": "0 overlap: z8af edits are UI hooks 0x401A0000/0x401E4000 core/arena and 0x403.. / 0x405.. / 0x406.. / 0x40D60EC8; candidate 0x40C9B8C8 not in af spans/hooks.",
                "feature_4_52": "0 overlap: reviewed feature edits are below 0x4E... (mostly 0x16E18C..), candidate is 0xB3B8C8.",
                "tag": "PROVEN_STATIC from dist-birdref-v2 manifest feature/model/AF ranges",
            },
            "scratch": {
                "requested_range": ["0x40BB9000", "0x40BD0000"],
                "size": 0x17000,
                "status": "NOT PROVEN",
                "qemu_probe": scratch,
                "tag": "NEEDS_QEMU / NEEDS_REAL_CAMERA_CHECK",
                "finding": "The qtest physical write probe made no change at 0x40BB9000 (before 00000000, after 00000000). The proposed range is immediately beyond the Stage-2B loader end 0x40BB9000; it is not safe to assume RW. Do not allocate the 72 KB hook state there until a live CPU0 MMU/GDB write-read-restore proves it, or choose a verified writable region.",
            },
            "execution_context": {
                "function_prologue": "0x40C9B6B4: stp x28,x27,[sp,#-0x60]!; stp x26,x25...; stp x24,x23...; stp x22,x21...; stp x20,x19...; stp x29,x30...; sub sp,#0x1d0",
                "callee_saved_gp": "x19..x28, x29/x30, SP; hook must preserve all GP registers it uses.",
                "neon": "The function prologue does not save v8..v15; AAPCS64 requires v8..v15 callee-saved and all v0..v31 should be treated as clobberable by the hook unless explicitly saved. A hook using BIRD_REFINE NEON MUST save/restore v0..v31 or at least v8..v15 plus its used volatile vectors.",
                "task_vs_isr": "NEEDS_REAL_CAMERA_CHECK: no static evidence proves task vs ISR.",
                "cpacr": "NEEDS_QEMU: CPACR_EL1.FPEN in this task is not established by the inspected code.",
                "tag": "PROVEN_STATIC prologue/ABI; NEEDS_REAL_CAMERA for task/ISR and CPACR",
            },
            "hook_verdict": "The 1-instruction site is byte-identical and conflict-free, but the Bird gate and the scratch RW region are NOT proven. Stage 3B must not install this hook until both are proven on a live Bird AF job.",
        },
        "Q5_honesty_matrix": {
            "PROVEN_STATIC": [
                "744 model catalog entry 0xA028133A8 fields",
                "0x40C9A860..0x40C9C300 instruction addresses/bytes",
                "0x40C9AF40 control-block stores",
                "0x40C0D2E8 serializer register offsets",
                "0x40D2B9C8 cache call sites",
                "e7 host record 6x u16 / 384x256 / score 0..1000",
                "hook candidate bytes identical across three images",
                "0 overlap with z8af/4.52 ranges",
            ],
            "PROVEN_QEMU": [
                "QEMU 11.1.1 full boot of Stage-2B v2 is possible (prior Stage 2B evidence)",
                "scratch qtest physical writes made no change at 0x40BB9000 (negative result)",
            ],
            "NEEDS_REAL_CAMERA_CHECK": [
                "runtime Bird/744 gate field and value",
                "firmware AF box base/stride/count/ownership",
                "slot1=head and slot3=eye semantics",
                "legal eye-box mutation/insertion",
                "exact 384x256 buffer pointer/stride/pixel format",
                "NV12 Live-View pointer/format",
                "0x40BB9000..0x40BD0000 MMU RW",
                "task vs ISR and CPACR_EL1.FPEN",
            ],
        },
        "evidence_files": {
            "ipu_loader_a860.disasm.txt": sha_file(OUT / "ipu_loader_a860.disasm.txt"),
            "ipu_init_af40.disasm.txt": sha_file(OUT / "ipu_init_af40.disasm.txt"),
            "ipu_init_tail.disasm.txt": sha_file(OUT / "ipu_init_tail.disasm.txt"),
            "ipu_state_b4c0.disasm.txt": sha_file(OUT / "ipu_state_b4c0.disasm.txt"),
            "ipu_consumer_c300.disasm.txt": sha_file(OUT / "ipu_consumer_c300.disasm.txt"),
            "ipu_submit_2f2170.disasm.txt": sha_file(OUT / "ipu_submit_2f2170.disasm.txt"),
            "resource_table_13168.bin": sha_file(table_path),
            "scratch-probe.json": sha_file(OUT / "scratch-probe.json"),
        },
    }
    (OUT / "stage3a_af_hook_map.json").write_text(
        json.dumps(map_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    lines = []
    add = lines.append
    add("# Stage 3A — Read-Only AF / IPU Hook Map and Dataflow Audit")
    add("")
    add("**Status: Stage 3A complete; STOPPED for Gate 3A review.** No hook C code, firmware patch, or `.bin` write was performed.")
    add("")
    add(f"Official EG: `eg2070_0311b0.bi`, SHA-256 `{EG_SHA}`, base `0x40160000`, data mapping `0x4B13000 -> 0xA02808000`.")
    add("")
    add("## Q1 — Bird / PCNNP 744 gate")
    add("")
    add("**PROVEN_STATIC**: the 744 model catalog entry is at `0xA028133A8` (EG offset `0x4B1E3A8`):")
    add("")
    add("```")
    add("e8 02 00 00  00 00 00 00  03 00 00 00  06 00 00 00  00 00 00 00")
    add("model_id=0x2E8 (744)   reserved=0   kind=3   catalog_slot=6   reserved=0")
    add("```")
    add("")
    add("The catalog starts at `0xA02813358`, entry stride `0x14`, and contains 7 entries (`0x2D0, 0x2E4, 0x2EE, 0x2F8, 0x2E8, 0x2F2, 0x302`).")
    add("")
    add("**PROVEN_STATIC** loader/state addresses:")
    add("")
    add("```")
    add("0x40C9A8CC: mov x22,#0x1A8 ; movk #0x2E9,lsl16 ; movk #0xA,lsl32  -> 0xA02E901A8")
    add("             ldr w23,[x22] ; cmp w8,#0xE   ; 14-resource load")
    add("0x40C9AF40: control block writes at [x21+0x7E0014/18/30/48/60/78/90/A0]")
    add("0x40C9B5A4: mov x19,#0x2C8 ; movk #0x2E9,lsl16 ; movk #0xA,lsl32 -> 0xA02E902C8")
    add("```")
    add("")
    add("**NEEDS_QEMU**: no immediate compare/move of `0x2E8` exists in the inspected target ranges. The only `0x2E8` instructions are address high-half `movk` at `0x40C9A6BC/0x40C9A6D4` (`0xA02E8...`), not a model compare. The nearby per-job byte `[x19+0x34]` is written at `0x407C2C48` (`strb w15,[x20,#0x34]`) and read at `0x40C9B780` (`ldrb w10,[x21,#0x34]`); its Bird value/semantics are **not proven**.")
    add("")
    add("**Verdict**: the 744 catalog entry is exact; the runtime Bird selector is **NEEDS_REAL_CAMERA_CHECK**. Pass-through until proven.")
    add("")
    add("## Q2 — Decoded box struct")
    add("")
    add("The only exact box/record layout proven by the available artifacts is the host reference:")
    add("")
    add("```")
    add("Report.result: 16 records x 6 uint16 = 12 B stride")
    add("  +0 center_x  u16\n  +2 center_y  u16\n  +4 width     u16\n  +6 height    u16\n  +8 score     u16 (0..1000)\n  +10 class_slot u16 (0..5)")
    add("Internal Box: 20 B {float x,y,w,h; uint16 score,cls}; max 32 candidates")
    add("Coordinates: 384x256, clipped x=0..383, y=0..255")
    add("```")
    add("")
    add("Source: `repos/e7-bird-network/wide_reference.c` and `consumer.py`; tag **PROVEN_STATIC (host reference)**.")
    add("")
    add("**NEEDS_REAL_CAMERA_CHECK**: the target ARM64 ranges do not contain this six-u16 builder. `0x40C9C330` is a task-state updater (`[x20+0x20]`, `[x20+0x28]`, `[x20+0x2c]`, `[x19+0x64]`), not a box-array writer. No firmware base/stride/count/insertion point is proven. The `e7` docs explicitly leave class slots unnamed, so **slot 1 = head / slot 3 = eye is not proven**. Safe Refine mutation and Head-to-Eye insertion cannot be claimed at this stage.")
    add("")
    add("## Q3 — Synchronized frame buffer")
    add("")
    add("**PROVEN_STATIC (e7 API)**: the 744 network consumes exactly `294,912 B` as **u8 planar CHW[3,256,384]**, not packed RGB888.")
    add("")
    add("**PROVEN_STATIC (target code)** — control block `0x40C9AF40`:")
    add("")
    add("```")
    add("0x40C9B00C: str x8,[x23]        ; x23=0xA02E901A0, x8=x21+0x7E0000")
    add("0x40C9B044: str x22,[x21,x8]    ; +0x7E0078")
    add("0x40C9B04C: str x22,[x21,x9]    ; +0x7E0090")
    add("0x40C9B050: str d0,[x21,x10]    ; +0x7E00A0")
    add("0x40C9B054: bl 0x40D2B9C8       ; DCache CleanInvalidate")
    add("```")
    add("")
    add("The cache routine at `0x40D2B9C8` contains `0x40D2BA24: 287e0bd5 dc civac,x8` followed by `0x40D2BA34: dsb sy`; it covers `[align64(x0), x0+len)`. **PROVEN_STATIC**.")
    add("")
    add("**PROVEN_STATIC (serializer `0x40C0D2E8`)** writes IPU registers from source fields:")
    add("")
    add("```")
    add("0x40C0D3E0: ldr x9,[x1] ; ldr x9,[x9,#0x20] ; lsr #4 ; str w9,[x8,#0x434]")
    add("0x40C0D3EC: ldr x9,[x1,#0x30] ; lsr #4 ; str w9,[x8,#0x440]")
    add("```")
    add("")
    add("**Candidate 384x256 frame pointer**: source/job struct `+0x20` is the field read at `0x40C0D3E0` and programmed into IPU register `+0x434` (with `+0x18 -> +0x430` and `+0x30 -> +0x440`). This is **PROVEN_STATIC field wiring**, but whether `+0x20` is specifically the 384x256 PCNNP744 input, and its format/stride, is **NEEDS_QEMU**. The e7 contract proves the value must be 294,912 B planar CHW if it is the 744 input.")
    add("")
    add("**NEEDS_QEMU**: no instruction proves which sub-buffer is the 384x256 input, its stride, or its pixel format. `0x40BB9000..0x40BD0000` is beyond the Stage-2B loader end and is **not** proven RW; a qtest write at `0x40BB9000` left the value unchanged.")
    add("")
    add("**Live-View NV12: NEEDS_REAL_CAMERA_CHECK.** No accessible NV12/YUV pointer or format was proven. Prefer the IPU 384x256 buffer for first bring-up because it is synchronized with the 744 boxes; a separate NV12 buffer has unknown frame phase.")
    add("")
    add("## Q4 — Hook site, conflicts, scratch, context")
    add("")
    add("**Provisional 1-instruction site: `0x40C9B8C8`**")
    add("")
    add("```")
    add("official / dist-birdref-v2 / dist-birdref-v3: 91 c5 fd 97  = bl #0x40C0CF0C")
    add("```")
    add("")
    add("It lies inside `0x40C9B6B4`; `x19` still points at the caller source/job, `x26` is the task index, `x0=x22`, `x1=sp+0x1b0`. The only nearby per-job mode candidate is `[x19+0x34]`; its Bird value is **NEEDS_REAL_CAMERA_CHECK**.")
    add("")
    add("**Conflict audit (PROVEN_STATIC)**: 0 overlap with the z8af UI/core/arena ranges and the reviewed 4.52V3 feature edits. The candidate is not in `z8af` spans/hooks (`0x401A0000`, `0x401E4000`, `0x403..`, `0x405..`, `0x406..`, `0x40D60EC8`) or feature edit ranges (below `0x4E...`; mostly `0x16E18C..`).")
    add("")
    add("**Scratch: NOT PROVEN.** The requested `0x40BB9000..0x40BD0000` is immediately beyond loader end `0x40BB9000`. A QEMU physical write probe at `0x40BB9000` produced `00000000` before and after; this is **not** evidence of writable RAM. Do not allocate 49,152 B scratch + 18,432 B ROI + state (~72 KB) there until a live CPU0 MMU/GDB write-read-restore proves it, or choose a verified writable region.")
    add("")
    add("**Execution context (static/ABI)**: `0x40C9B6B4` saves `x19..x28`, `x29/x30`, `SP` and allocates `0x1D0` bytes. It does **not** save `v8..v15`; a NEON hook must preserve all vectors it uses (at minimum `v8..v15`, ideally `v0..v31`). Task-vs-ISR and `CPACR_EL1.FPEN` are **NEEDS_REAL_CAMERA_CHECK**.")
    add("")
    add("## Q5 — Honesty matrix")
    add("")
    add("| Tag | Facts |")
    add("|---|---|")
    add("| PROVEN_STATIC | 744 catalog entry; target instruction bytes; control-block/serializer offsets; cache call sites; host 6×u16 record; hook bytes identical; 0 conflict |")
    add("| PROVEN_QEMU | QEMU 11.1.1 full boot (prior Stage 2B); qtest physical scratch write negative result |")
    add("| NEEDS_REAL_CAMERA_CHECK | Bird runtime gate; firmware box base/stride/count; slot1/3 semantics; legal eye insertion; exact 384×256 buffer pointer/format; NV12; 0x40BB9000 RW; task/ISR and CPACR |")
    add("")
    add("**Stop point:** no hook implementation and no firmware modification.")
    (OUT / "stage3a_af_hook_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", OUT / "stage3a_af_hook_map.json", OUT / "stage3a_af_hook_report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
