# Stage 3A-3 — Slot Field Map + CPU0 MMU/RW Proof

**Status: Stage 3A-3 complete; STOPPED for Gate 3A-3 review. No hook C code or firmware patch was written.**

## 1. Result / slot field map

**Firmware result object** (`x19` in `0x40E236B0`, `x20` at `0x40DFF680`):

| region | fields |
|---|---|
| slot 0, base `+0x000` | `+0x04 u32`, `+0x18 u8`, `+0x1c u32`, `+0x2c u32`, `+0x38 u16`, `+0x3c u16`, `+0x4c u16`, `+0x9c u16` |
| subject slots 1..6, base `0x110 + 0x100*(n-1)` | `+0x08 u8 active`, `+0x14 u32 class` |

`0x40E237EC` reads slot1 class at `+0x124`; `+0x224/+0x324/+0x424/+0x524/+0x624` repeat for slots 2..6; class is compared with **6**, matching catalog entry `0xA028133A8` (`model_id=0x2E8`, `catalog_slot=6`).

**z8af production wrapper** (`arena_v35.bin` at `0x401E4000`) copies **7** 0x100-byte blocks from the result object to an 0x118-stride shadow (`0x000, 0x128, 0x240, 0x358, 0x470, 0x588, 0x6a0`) and calls its inner consumer at `0x401E4500`. Shadow metadata is active `+0x18`, class `+0x24`, corresponding to firmware active `+0x08`, class `+0x14`.

`0x40DFF6B8` is a four-u16 clamp helper (`+4/+6/+8/+0xa`), not a 6×u16 score/class record. The exact geometry-to-coordinate-domain mapping and any eye sub-field remain **NEEDS_QEMU**.

## 2. Job-builder callers

- `0x407C55E0`: source struct is stack-local at `sp+0x380`; source+0 comes from `sp+0x280` (two qwords), source+0x10 from `sp+0x334`.
- `0x407C7394`: source struct is stack-local at `sp+0x460`; source+0 from `q1` at `sp+0x2a0`, source+0x10 from `sp+0x470`, source+0x18 `d0`, source+0x20 `w9`.

**No accessible global latest-384x256/IPU frame pointer was proven at `0x40DFF680`.** The source is caller-stack data; the `job+0x20` source+0 field is a pointer candidate but its target/format/stride remain **NEEDS_REAL_CAMERA_CHECK**.

## 3. CPU0 MMU/RW proof

**PROVEN_QEMU** live CPU0 registers:

```
CurrentEL = 1
CPACR_EL1 = 0x300000  (FPEN=3)
SCTLR_EL1 = 0xc5183d
TTBR0_EL1 = 0xa04b8c000
TTBR1_EL1 = 0xa04b8d000
TCR_EL1   = 0x280193519
MAIR_EL1  = 0x44ffbb0400
```

**Live TTBR0 walk** (extended-loader temporary `/tmp` boot):

| VA | PA | block | AP | RW | PXN | UXN | AF | SH | AttrIdx | MAIR attr |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0x409ed000` | `0xa0ffed000` | 2097152 | 3 | False | 0 | 0 | 1 | 3 | 3 | 255 |
| `0x40b0e000` | `0xa1010e000` | 2097152 | 3 | False | 0 | 0 | 1 | 3 | 3 | 255 |
| `0x40ba0000` | `0xa101a0000` | 2097152 | 3 | False | 0 | 0 | 1 | 3 | 3 | 255 |
| `0x40bb9000` | `0xa101b9000` | 2097152 | 3 | False | 0 | 0 | 1 | 3 | 3 | 255 |
| `0x40bbf000` | `0xa101bf000` | 2097152 | 3 | False | 0 | 0 | 1 | 3 | 3 | 255 |
| `0x40bcb000` | `0xa101cb000` | 2097152 | 3 | False | 0 | 0 | 1 | 3 | 3 | 255 |

**Decision:** every tested VA is in a **2 MiB block with AP=3 (read-only)**. The temporary loader extension to `0x40BCC000` copies the bytes before MMU enable, but the runtime CPU page is still RO. GDB `M` write-read-restore succeeded only because QEMU debug writes bypass AP; this is **not** CPU0 RW proof. Therefore `0x40BB9000..0x40BCC000` is **NO-GO** for hook static scratch.

Cacheability: MAIR attr `0xFF` = Normal memory, inner/outer write-back read/write-allocate; SH=3 = inner shareable. PXN=0 and UXN=0 = executable. AP=3 = read-only at EL1/EL0.

## 4. Go / No-Go

**NO-GO for Stage 3B hook**, including diagnostic telemetry with static scratch, because no proved writable RAM region exists. The true hook site `0x40DFF680` and class-6 slot gate are good; the blocker is writable memory, not the hook instruction.

Next Stage 3B prerequisite: obtain a genuinely writable RAM region (or an approved page-table mapping change), then test a diagnostic-only hook.

**Stop point:** no hook C code and no firmware patch.
