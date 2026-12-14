# Stage 3A-2 — Whole-EG Callgraph, True AF Consumer, and Scratch Audit

**Status: Stage 3A-2 complete; STOPPED for Gate 3A-2 review. No hook C code or firmware patch was written.**

> **Stage 3A-3 supersedes the scratch/Go-No-Go section:** live CPU0 page tables prove the candidate ranges are AP=3 RO; see stage3a3_slot_mmu_report.md. Stage 3B is NO-GO until writable RAM is obtained.

## 1. Whole-EG direct callgraph

| target | direct callers |
|---|---|
| `0x40c9b6b4` | 0x40c9b68c (BL), 0x40c9bfdc (BL) |
| `0x40c0d2e8` | 0x40c9bd04 (BL) |
| `0x40c0cf0c` | 0x40c9b8c8 (BL), 0x40c9bce0 (BL) |
| `0x407c2aa0` | 0x407c55e0 (BL), 0x407c7394 (BL) |
| `0x407c2c48` | none |
| `0x40dff688` | none |
| `0x40e236b0` | 0x40dff688 (BL) |
| `0x40e236b4` | none |

`ADRP+ADD` references to `0xA02813358/0xA028133A8/0xA02E902C8/0xA02E901A0/0xA02E90120/0xA02E901A8`: **none found** in this scan; the catalog is data consumed by the IPU/resource path rather than a direct ARM compare.

## 2. True upstream AF consumer

**PROVEN_STATIC** — the real pre-AF call is:

```
0x40DFF680: e00314aa  mov x0,x20
0x40DFF684: e10313aa  mov x1,x19
0x40DFF688: 0a900094  bl #0x40E236B0   (official)
0x40DFF688: 5e92cf97  bl #0x401E4000   (dist-birdref-v2/v3 z8af core)
```

Function `0x40E236B0` is the AF subject-detection consumer:

```
x19 = result object (x0), x22 = AF state (x1), x20 = callback/context (x2)
0x40E236D4: ldrb w8,[x19,#0x18]
0x40E237EC: ldr w8,[x19,#0x124] ; cmp w8,#6 ; b.ne ...
0x40E23800: ldr w8,[x19,#0x224] ; cmp w8,#6 ...
0x40E237D4: ldr w8,[x19,#0x2c] ; cmp w8,#0x31
```

**Q1 gate candidate:** result object `+0x124 + 0x100*i` for `i=0..5`, compared with **6**; catalog entry `0xA028133A8` is `model_id=0x2E8 (744), catalog_slot=6`. This is a strong static cross-reference, but the exact Bird runtime value still needs a live Bird job. The earlier `job+0x34` candidate is **corrected**: `0x407C2C48` stores `w15=1` into `[job+0x34]`, so it is not a bird selector.

## 3. AF result object / box layout

**Candidate result object:** six slots at stride `0x100`; active flag `+0x118`, class/slot `+0x124`; other observed fields `+0x04`, `+0x18`, `+0x1c`, `+0x2c`. `0x40DFF6B8` is a four-u16 box clamp helper (`+8/+0xa/+4/+6`), not the e7 6×u16 score/class record. No target 6×u16/12-byte score/class record was found in the scanned regions. **Box geometry, ownership, and legal eye insertion remain NEEDS_QEMU.**

## 4. Job builder 0x407C2AA0

**PROVEN_STATIC writes:**

```
job+0x20 = source+0x00
job+0x38 = source+0x20
job+0x48 = computed pair
job+0x50 = computed w10
job+0x58 = 0xA04760360 global
job+0x60 = 2
job+0x34 = 1 (w15=1)
```

`job+0x18` and `job+0x30` are not written by this function; their providers remain **NEEDS_QEMU**. `job+0x20 = source+0` is the best current candidate for the IPU input pointer, but the 384×256/format/stride is still unproven.

## 5. Scratch / loader boundary

The qtest probe made no change at **any** of the six tested addresses, including `0x45000000` and `0x40C00000`; it is therefore **inconclusive**, not proof of read-only. Separately, `0x40BB9000` is exactly the current loader end, so the current boot loader does not copy that page into RAM. The range `0x40BB9000..0x40BCC000` is **77,824 B (76 KiB) and 100% zero in official, dist-birdref-v2 and dist-birdref-v3**. Extending `loader_end` to `0x40BCC000` is page-aligned and below `0x40C00000`; RW still has to be proven after that extension.

Other zero ranges: `0x409ED000..0x409F0000` (12,288 B), `0x40B0E000..0x40B0F100` (4,352 B). Neither is 72 KiB. **No >=72 KiB region is yet proven RW.**

## 6. True hook site and conflict

**Preferred diagnostic telemetry hook: `0x40DFF680`, bytes `e00314aa`**, identical in all three images; it is 8 bytes before the z8af patch at `0x40DFF688`, so **0 overlap**. It has `x20 = result object`, `x19 = AF state`, and reaches the true AF consumer. `0x40C9B8C8` is retained only as a low-level fallback; it is not the box consumer.

## 7. Go / No-Go

- **GO**: Stage 3B **diagnostic telemetry-only** hook at `0x40DFF680`, after extending loader_end to `0x40BCC000` and proving CPU0 MMU write-read-restore for the 76 KiB scratch.
- **NO-GO**: live Safe Refine or Head-to-Eye mutation. The result-slot geometry/ownership and legal insertion path are not proven, and scratch RW is not yet proven.

**Stop point:** no hook C code and no firmware patch.
