# Stage 3D — R=0x0A03227884 / 0x40DB56E0 Read-Only Publish Audit

**Status: Stage 3D complete; STOPPED for Gate 3D review. No hook C code or firmware patch was written.**

## 1. Exact R layout

`R = 0x0A03227884`; direct ARM64 construction and zeroing is at `0x40384D50`:

```
0x40384D50: movz x0,#0x7884
0x40384D54: movk x0,#0x322,lsl #16
0x40384D58: movk x0,#0xa,lsl #32
0x40384D60: mov w2,#0x3c4
0x40384D6c: bl 0x4127ab40        ; memset(R,0,0x3c4)
```

### List A — detection items

| field | proof |
|---|---|
| `R+0x324` count | `0x40380624: ldr w8,[x20,#0x324]` |
| item base `R+0x24`, stride 12 | `0x40380638: add x25,x20,#0x28`; `0x40380640: ldur w9,[x25,#-4]`; `0x40380658: ldr w9,[x25],#0xc` |
| item +0/+4 are 32-bit loads | `ldur w9` / `ldr w9`; destination stores `stur w9,[x26,#-8]` and `stur w9,[x26,#-4]` |
| item +8 is not read by builder | loop advances by `#0xc`; third word not loaded |

Destination records are 20 B: `+0` u32, `+4` u32, `+8` u8 type, `+0xC` u32 mode, `+0x10` unwritten. `strb w0,[x26]` and `str w21,[x26,#4]` prove the last two.

**Capacity:** `(0x324-0x24)/12 = 60`, but there is no explicit cap instruction; treat 60 as inferred.

### List B — native dynamic assist points

`0x403803EC` (native dynamic handler) loops 8 slots:

```
0x40380418: add x25,x20,#0x3a4
0x40380428: ldrb w8,[x25,x24]
0x40380430: add x8,x25,x23
0x40380438: ldur w9,[x8,#-0x64]   ; R+0x340 + i*12
0x40380440: ldur w8,[x8,#-0x60]   ; R+0x344 + i*12
```

Active flags are `R+0x3A4..R+0x3AB`; items are `R+0x340 + i*12` for 8 slots.

### Header / discrepancy

`0x403805BC` reads `R+0x04`, `R+0x0C`, `R+0x1C`, `R+0x324`. It does **not** read `R+0x14`. South-Bridge docs call `R+0x14` the category/last-item field and temporarily write 5; that is a real-camera observation, but the official list-builder disassembly reads `R+0x0C` instead. This discrepancy is tagged **NEEDS_REAL_CAMERA_CHECK** and is not silently reconciled.

**No ARM64 writer of R+0x24..R+0x324 was found.** The only ARM64 direct reference constructs and zeroes R. External docs attribute the items/count to the detection engine/DSP. That remains **NEEDS_REAL_CAMERA_CHECK**.

## 2. D and publish path

`0x40DB56E0` uses `x24 = 0x0A0375080` (`0x40DB5784`), not R. Its caller is `0x40DADE4C`; x20 is `[[x19]+0x9E0]`. `0x40DB55C4` packs a four-u16 box into `0x0A0375078`. `0x40DB36DC` transforms boxes via `0x4105665C`/`0x41057CA0`.

D fields read/written: `+0x40`, `+0x44`, `+0x4C`, `+0x58/5A/5C`, `+0x6C/6E/70`, `+0x80/82/84`, `+0x94/96/98`, `+0xA8/AA/AC`, `+0x150`, `+0x248/24A/24C/24E`, `+0x900`. `D+0xAC` is a u16 geometry value compared with `0x32`; `D+0xB0` is named by external docs but is not read in the inspected path (NEEDS).

**Mode masks (exact):**

```
0x40DB588C: 410f8752 = 0x52870F41 / 0x387A
0x40DB58D0: 490b8752 = 0x52870B49 / 0x385A
0x40DB5C28: 49038652 = 0x52860349 / 0x301A
```

No `0x2E8`/744/catalog-slot-6 compare exists in this path; Bird vs People/Animal/Vehicle is not statically proven. No explicit head/eye part field or promotion is proven. South-Bridge's 36x40 vs 100x112 observation remains an open granularity question.

## 3. IPU / frame-buffer link

No reference to `0x40C9B6B4`, `0xA02E90120`, `0xA02E901A0`, or an IPU job/source pointer occurs in `0x40DB36DC`, `0x40DB55C4`, or `0x40DB56E0`. The pixel/frame pointer is still separate: **NEEDS_REAL_CAMERA_CHECK**.

## 4. Hook candidates and conflict

| VA | bytes | instruction | role |
|---|---|---|---|
| `0x40380470` | `880640b9` | `ldr w8,[x20,#4]` | South-Bridge real-camera append tail; UI list |
| `0x403805BC` | `fa0f1bf8` | `str x26,[sp,#-0x50]!` | list builder entry; R->UI |
| `0x40DB56E0` | `ff0302d1` | `sub sp,sp,#0x80` | detection publish entry; D |
| `0x40DB5840` | `005b4179` | `ldrh w0,[x24,#0xac]` | D geometry gate |

All four preimages are identical in official, `dist-v2` and `dist-v3-452`. `0x40DFF688` z8af patch does not overlap. D1–D7 are at `0x40DB588C`, `0x40DB58D0`, `0x40DB5C28`, `0x40F18DE8`, `0x40E3E698`, `0x40F2CB34`, `0x40E2F7D8`; none is one of the candidate entries. Official stock words at those seven VAs are `52870F41 / 52870B49 / 52860349 / 52860B09 / 52860B0B / 121F006A / 360000C0`. External source: [South-Bridge 06-dynamic-area.md](https://github.com/South-Bridge/z8-single-point-subject-detection/blob/main/docs/06-dynamic-area.md).

**No single hook updates both AF focus and UI.** `0x40DB56E0` is the D/publish path; `0x403805BC`/`0x40380470` is the R/UI path. A dual-telemetry diagnostic is the only honest next step.

## 5. Go / No-Go

- **NO-GO** for a production eye-refinement/head-to-eye hook until R writers, Bird mode, head/eye representation, and the R↔D bridge are proven on a real camera.
- **GO** for read-only dual telemetry at `0x40DB56E0` and `0x403805BC`/`0x40380470`, with full register/stack preservation and zero mutation.

**Stop point:** no hook C code and no firmware patch.
