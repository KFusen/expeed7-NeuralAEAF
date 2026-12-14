# Stage 3A — Read-Only AF / IPU Hook Map and Dataflow Audit

**Status: Stage 3A complete; STOPPED for Gate 3A review.** No hook C code, firmware patch, or `.bin` write was performed.

> **Stage 3A-2 supersedes Q1/Q2/Q4 and the scratch section:** see `stage3a2_callgraph_report.md` and the `stage3a2` block in `stage3a_af_hook_map.json`. The true AF consumer is `0x40DFF680 -> 0x40E236B0`; the preferred hook is `0x40DFF680`; `0x40C9B8C8` is only a low-level fallback.

> **Stage 3A-3 update:** live CPU0 page walk proves 0x40BB9000..0x40BCC000 and all tested state/code VAs are AP=3 RO; Stage 3B is NO-GO until writable RAM is obtained. See stage3a3_slot_mmu_report.md.

Official EG: `eg2070_0311b0.bi`, SHA-256 `f85e0138e2f5e660ece8560de62e0d12cb795e0e14983e50f20b61dce906c46c`, base `0x40160000`, data mapping `0x4B13000 -> 0xA02808000`.

## Q1 — Bird / PCNNP 744 gate

**PROVEN_STATIC**: the 744 model catalog entry is at `0xA028133A8` (EG offset `0x4B1E3A8`):

```
e8 02 00 00  00 00 00 00  03 00 00 00  06 00 00 00  00 00 00 00
model_id=0x2E8 (744)   reserved=0   kind=3   catalog_slot=6   reserved=0
```

The catalog starts at `0xA02813358`, entry stride `0x14`, and contains 7 entries (`0x2D0, 0x2E4, 0x2EE, 0x2F8, 0x2E8, 0x2F2, 0x302`).

**PROVEN_STATIC** loader/state addresses:

```
0x40C9A8CC: mov x22,#0x1A8 ; movk #0x2E9,lsl16 ; movk #0xA,lsl32  -> 0xA02E901A8
             ldr w23,[x22] ; cmp w8,#0xE   ; 14-resource load
0x40C9AF40: control block writes at [x21+0x7E0014/18/30/48/60/78/90/A0]
0x40C9B5A4: mov x19,#0x2C8 ; movk #0x2E9,lsl16 ; movk #0xA,lsl32 -> 0xA02E902C8
```

**NEEDS_QEMU**: no immediate compare/move of `0x2E8` exists in the inspected target ranges. The only `0x2E8` instructions are address high-half `movk` at `0x40C9A6BC/0x40C9A6D4` (`0xA02E8...`), not a model compare. The nearby per-job byte `[x19+0x34]` is written at `0x407C2C48` (`strb w15,[x20,#0x34]`) and read at `0x40C9B780` (`ldrb w10,[x21,#0x34]`); its Bird value/semantics are **not proven**.

**Verdict**: the 744 catalog entry is exact; the runtime Bird selector is **NEEDS_REAL_CAMERA_CHECK**. Pass-through until proven.

## Q2 — Decoded box struct

The only exact box/record layout proven by the available artifacts is the host reference:

```
Report.result: 16 records x 6 uint16 = 12 B stride
  +0 center_x  u16
  +2 center_y  u16
  +4 width     u16
  +6 height    u16
  +8 score     u16 (0..1000)
  +10 class_slot u16 (0..5)
Internal Box: 20 B {float x,y,w,h; uint16 score,cls}; max 32 candidates
Coordinates: 384x256, clipped x=0..383, y=0..255
```

Source: `repos/e7-bird-network/wide_reference.c` and `consumer.py`; tag **PROVEN_STATIC (host reference)**.

**NEEDS_REAL_CAMERA_CHECK**: the target ARM64 ranges do not contain this six-u16 builder. `0x40C9C330` is a task-state updater (`[x20+0x20]`, `[x20+0x28]`, `[x20+0x2c]`, `[x19+0x64]`), not a box-array writer. No firmware base/stride/count/insertion point is proven. The `e7` docs explicitly leave class slots unnamed, so **slot 1 = head / slot 3 = eye is not proven**. Safe Refine mutation and Head-to-Eye insertion cannot be claimed at this stage.

## Q3 — Synchronized frame buffer

**PROVEN_STATIC (e7 API)**: the 744 network consumes exactly `294,912 B` as **u8 planar CHW[3,256,384]**, not packed RGB888.

**PROVEN_STATIC (target code)** — control block `0x40C9AF40`:

```
0x40C9B00C: str x8,[x23]        ; x23=0xA02E901A0, x8=x21+0x7E0000
0x40C9B044: str x22,[x21,x8]    ; +0x7E0078
0x40C9B04C: str x22,[x21,x9]    ; +0x7E0090
0x40C9B050: str d0,[x21,x10]    ; +0x7E00A0
0x40C9B054: bl 0x40D2B9C8       ; DCache CleanInvalidate
```

The cache routine at `0x40D2B9C8` contains `0x40D2BA24: 287e0bd5 dc civac,x8` followed by `0x40D2BA34: dsb sy`; it covers `[align64(x0), x0+len)`. **PROVEN_STATIC**.

**PROVEN_STATIC (serializer `0x40C0D2E8`)** writes IPU registers from source fields:

```
0x40C0D3E0: ldr x9,[x1] ; ldr x9,[x9,#0x20] ; lsr #4 ; str w9,[x8,#0x434]
0x40C0D3EC: ldr x9,[x1,#0x30] ; lsr #4 ; str w9,[x8,#0x440]
```

**Candidate 384x256 frame pointer**: source/job struct `+0x20` is the field read at `0x40C0D3E0` and programmed into IPU register `+0x434` (with `+0x18 -> +0x430` and `+0x30 -> +0x440`). This is **PROVEN_STATIC field wiring**, but whether `+0x20` is specifically the 384x256 PCNNP744 input, and its format/stride, is **NEEDS_QEMU**. The e7 contract proves the value must be 294,912 B planar CHW if it is the 744 input.

**NEEDS_QEMU**: no instruction proves which sub-buffer is the 384x256 input, its stride, or its pixel format. `0x40BB9000..0x40BD0000` is beyond the Stage-2B loader end and is **not** proven RW; a qtest write at `0x40BB9000` left the value unchanged.

**Live-View NV12: NEEDS_REAL_CAMERA_CHECK.** No accessible NV12/YUV pointer or format was proven. Prefer the IPU 384x256 buffer for first bring-up because it is synchronized with the 744 boxes; a separate NV12 buffer has unknown frame phase.

## Q4 — Hook site, conflicts, scratch, context

**Provisional 1-instruction site: `0x40C9B8C8`**

```
official / dist-birdref-v2 / dist-birdref-v3: 91 c5 fd 97  = bl #0x40C0CF0C
```

It lies inside `0x40C9B6B4`; `x19` still points at the caller source/job, `x26` is the task index, `x0=x22`, `x1=sp+0x1b0`. The only nearby per-job mode candidate is `[x19+0x34]`; its Bird value is **NEEDS_REAL_CAMERA_CHECK**.

**Conflict audit (PROVEN_STATIC)**: 0 overlap with the z8af UI/core/arena ranges and the reviewed 4.52V3 feature edits. The candidate is not in `z8af` spans/hooks (`0x401A0000`, `0x401E4000`, `0x403..`, `0x405..`, `0x406..`, `0x40D60EC8`) or feature edit ranges (below `0x4E...`; mostly `0x16E18C..`).

**Scratch: NOT PROVEN.** The requested `0x40BB9000..0x40BD0000` is immediately beyond loader end `0x40BB9000`. A QEMU physical write probe at `0x40BB9000` produced `00000000` before and after; this is **not** evidence of writable RAM. Do not allocate 49,152 B scratch + 18,432 B ROI + state (~72 KB) there until a live CPU0 MMU/GDB write-read-restore proves it, or choose a verified writable region.

**Execution context (static/ABI)**: `0x40C9B6B4` saves `x19..x28`, `x29/x30`, `SP` and allocates `0x1D0` bytes. It does **not** save `v8..v15`; a NEON hook must preserve all vectors it uses (at minimum `v8..v15`, ideally `v0..v31`). Task-vs-ISR and `CPACR_EL1.FPEN` are **NEEDS_REAL_CAMERA_CHECK**.

## Q5 — Honesty matrix

| Tag | Facts |
|---|---|
| PROVEN_STATIC | 744 catalog entry; target instruction bytes; control-block/serializer offsets; cache call sites; host 6×u16 record; hook bytes identical; 0 conflict |
| PROVEN_QEMU | QEMU 11.1.1 full boot (prior Stage 2B); qtest physical scratch write negative result |
| NEEDS_REAL_CAMERA_CHECK | Bird runtime gate; firmware box base/stride/count; slot1/3 semantics; legal eye insertion; exact 384×256 buffer pointer/format; NV12; 0x40BB9000 RW; task/ISR and CPACR |

**Stop point:** no hook implementation and no firmware modification.
