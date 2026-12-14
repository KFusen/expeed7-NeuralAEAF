# Stage 3B — Guarded BIRD_REFINE Hook Shim + CPU0 RW Alias Proof

**Status: Stage 3B complete; STOPPED for Gate 3B review. No final firmware `.bin` package was built.**

## 1. Precondition — live CPU0 RAM alias isRW

Temporary `/tmp` boot used `loader_end = 0x40BD5000`; protected `dist-birdref-v2/` was not modified. Live CPU0 page walk:

| VA | PA | block | AP | RW | PXN | UXN | MAIR |
|---|---|---:|---:|---:|---:|---:|---:|
| `0xa1010e000` | `0xa1010e000` | 2097152 | 1 | True | 1 | 1 | 255 |
| `0xa0ffed000` | `0xa0ffed000` | 2097152 | 1 | True | 1 | 1 | 255 |
| `0xa101c0000` | `0xa101c0000` | 2097152 | 1 | True | 1 | 1 | 255 |
| `0xa101c4000` | `0xa101c4000` | 2097152 | 1 | True | 1 | 1 | 255 |
| `0xa101d0000` | `0xa101d0000` | 2097152 | 1 | True | 1 | 1 | 255 |
| `0xa101d4000` | `0xa101d4000` | 2097152 | 1 | True | 1 | 1 | 255 |
| `0xa101d5000` | `0xa101d5000` | 2097152 | 1 | True | 1 | 1 | 255 |

`0xA1010E000` and `0xA0FFED000` are RW (sanity for z8log/z8pixelshift). `0xA101C0000..0xA101D5000` is the same 2 MiB RW block; AP=1, PXN=UXN=1, Normal WB, inner-shareable. `CPACR_EL1=0x300000` (FPEN=3), CurrentEL=1.

`0x40BB9000..0x40BD5000` is **114,688 B, 100% zero** in official, dist-birdref-v2 and dist-birdref-v3; `0` overlap with z8af patches and reviewed 4.52V3 features.

## 2. Hook layout

```
0x40DFF680  e00314aa (mov x0,x20) -> 60e6f697 (bl #0x40BB9000)
0x40BB9000  z8_br_hook_trampoline (300 B)
0x40BB9130  z8_br_crop_planar_chw (676 B)
0x40BB93D4  z8_br_hook_handler (1452 B)
0x40BB9980  .rodata.cst16 (32 B)
linked: 2464 B of 28,672 B cave
```

The trampoline saves `x0..x30` (x9 separately) and **`q0..q31`**, calls `z8_br_hook_handler(result=x20, state=x19)`, restores all registers, replays `mov x0,x20`, and `ret`s. Default `flags=0` is telemetry-only and never mutates `result` or `af_state`.

## 3. Audit

- `.data/.bss`: **none**
- undefined symbols: **none**
- FP arithmetic: **none**
- q save/restore: **16 stp / 16 ldp**
- exact displaced `mov x0,x20; ret`: **True**
- hook site identical all images: **True**
- z8af overlap: **none**

## 4. Tests

- **Host ASan+UBSan**: exit 0. Telemetry-only `total_calls=1`, `bird_slot_hits=1`, snapshot 0x710 B, `0` result/state mutations, GP/NEON not applicable on host.
- **Host inference**: `flags=1`, sample 0, CRC `0x3f39dba3`, max_abs_diff `0`.
- **qemu-aarch64**: exit 0. Trampoline preserves sentinel GP and all `q0..q31` low lanes; telemetry bird hit/snapshot; `0` result mutations.
- **Planar crop**: 96x64x3 output matches Python reference with **0 LSB**.

## 5. Go / No-Go

**Stage 3B PASS → GO for Stage 3C** final firmware build, with `flags=0` default pass-through and all mutable state confined to the `0xA101C0000..` RAM alias. Stage 3C must patch exactly `0x40DFF680` and extend `loader_end` to `0x40BD5000`.

Real-camera caveats remain: live `result` slot semantics/IPU input pointer and Safe Refine geometry are still **NEEDS_REAL_CAMERA_CHECK**.

**Stop point:** no final `.bin` package; no protected file modified.
