# Nikon Z 8 Neural PDAF — Phase 1 Byte-Verified Static RE Specification

**Base Firmware:** Nikon Z 8 C 3.11 (`/tmp/eg311.bin`, `VA = file_off + 0x40160000`)  
**Status:** COMPLETE — 100% byte-verified via ARM64 disassembly + real Z 8 `PD74` telemetry cross-check.

---

## 1. Key Breakthrough: What EXPEED 7 Actually Writes to DDR

Contrary to the early hypothesis that `L[65]` / `R[65]` were raw intensity profiles, complete disassembly of `0x40DF2E18` → `0x40DF38B8` → `0x40DF4800` / `0x40DF5100` / `0x40DF5858` → `0x40DF7D70` → `0x40DF7170` → `0x40DF7450` → `0x40DF75B0` → `0x40DF4D20` → `0x40DF9538` → `0x40DF9938` proves:

1. **EXPEED 7's `PDAFDSP` computes hardware 65-lag (`-32..+32`, zero-lag center `32.5`) 1D SAD correlation curves** per line (`65 × s32 = 260 B`, stride `0x120`, payload at `+0x18`) in the per-window line pool returned by `0x40E0D9E8`.
2. **`0x40DF5C18` averages 1–4 complementary correlation lines into two scratch buffers**:
   - `L[65]` (`0xA037D2D90`, `65 × s32` + `meta0 @ +0x104`, `meta1 @ +0x108`)
   - `R[65]` (`0xA037D2EA0`, `65 × s32` + `meta0 @ +0x104`, `meta1 @ +0x108`)
3. **Every evaluated window `k` (`0 <= k < *(u16*)ctx`) permanently retains its OWN `L[65]` and `R[65]` inside `ctx` (`0xA03870C80`)!**
   - At `0x40DF3F54` → `0x40DF4188..0x40DF4234`, **ALL four modes (`0, 2, 4, 6`)** execute `memcpy(rec + 0x138, 0xA037D2D90, 0x104)` and `memcpy(rec + 0x23C, 0xA037D2EA0, 0x104)` before advancing to the next window.
   - Earlier `PD74` snapshots read `0xA037D2D90/EA0` *after* the 17×29 loop finished, capturing only the bottom-right corner window. Reading `rec = ctx + 4 + k * 0x3BC` gives the **true active-ROI 3×3 (9-window) `2 × 65` hardware correlation volume** — including failed/red-box (`state D == 3`) windows!

---

## 2. Exact Per-Window Record Layout (`rec = 0xA03870C80 + 4 + k * 0x3BC`)

| Offset | Type | Meaning | Disassembly Proof |
|---|---|---|---|
| `+0x000` | `u16` | `col` (`0..28`) | `0x40DF3230` |
| `+0x002` | `u16` | `row` (relative to `row_off`) | `0x40DF323C` |
| `+0x004` | `u32` | `mode` (`0` = fallback, `2` = dual-avg, `4` = single-pair, `6` = single-channel `<<1`) | `0x40DF3994` |
| `+0x014` | `s32` | `lin_defocus` (output `w27` of `0x40DF9938`, `INT_MAX` if invalid) | `0x40DF5008` |
| `+0x018` | `u32` | `state_D` (`0/1/2` valid, `3` invalid/red-box) | `0x40DF5008`, `0x40DF3448` |
| `+0x01C` | `s32` | `K_LR` (polynomial dual-channel sensitivity from `0x40DF9B30`) | `0x40DF9D5C` |
| `+0x020` | `s32` | `K_L` (L-only sensitivity from `0x40DF9D70`, `-1` if unavailable) | `0x40DF9EE0` |
| `+0x024` | `s32` | `K_R` (R-only sensitivity from `0x40DF9D70`, `-1` if unavailable) | `0x40DF9EE0` |
| `+0x028` | `s32` | `K_ch` (selected channel sensitivity: `K_LR`, `K_L`, or `K_R`) | `0x40DF79C0` / `7960` / `7844` |
| `+0x04C` | `s32` | `field_curv_offset` (per-window curvature offset from `0x40DB8184`) | `0x40DF500C` |
| `+0x054` | `u16` | `shift_gain_avg` | `0x40DF79DC` |
| `+0x05C` | `s32` | `contrast_meta_avg` | `0x40DF79E4` |
| `+0x088` | `s32` | `final_A` (`lin_defocus + field_curv_offset + g_off70`, also written to `ctx+0x73930+4*idx`) | `0x40DF3410..3420` |
| `+0x0C0` | `s32` | `raw_defocus` (`w24`, output of `0x40DF9538` before `0x40DF9938`) | `0x40DF5034` |
| `+0x0DC` | `s32` | `L_valley_min_val` | `0x40DF7A00` |
| `+0x0E0` | `s32` | `R_valley_min_val` | `0x40DF7A00` |
| `+0x138` | `s32[65]` | **`L[65]` hardware 65-lag SAD correlation curve A (`260 B`)** | `0x40DF4188..4220` |
| `+0x23C` | `s32[65]` | **`R[65]` hardware 65-lag SAD correlation curve B (`260 B`)** | `0x40DF4224..4230` |
| `+0x340` | `s32` | `B[idx]` (written to `ctx+0x740E4+4*idx`) | `0x40DF35A4` |
| `+0x3AA` | `u16` | `match_type` (`0`=none, `1`=L&R, `2`=L-only, `3`=R-only) | `0x40DF7A10` |
| `+0x3AC` | `s32` | `offset_10` (zero-point offset input to `0x40DF9538`) | `0x40DF4DD8` |
| `+0x3B4` | `s32` | **`disparity_q8`** (`L_q8 - R_q8` / `L_q8 - 0x2080` / `0x2080 - R_q8` / `L_q8 - 0x2000`; `0x3E700` = invalid) | `0x40DF5028` |
| `+0x3B8` | `s32` | `F[idx]` (written to `ctx+0x75428+4*idx`) | `0x40DF35AC` |

---

## 3. Exact Lens-Agnostic `disparity_q8 -> final_A` Conversion Formula

All parameters live at fixed offsets inside `ctx = 0xA03870C80`:
- `count = *(u16*)(ctx + 0x000)` (`<= 493`)
- `row_off = *(u16*)(ctx + 0x8AFA2)`
- `roi_flag = *(u32*)(ctx + 0x8AF10)`:
  - `0` → ROI `(c0, r0, c1, r1)` = `s16` at `+0x8AEE8, +0x8AEEA, +0x8AEEC, +0x8AEEE`
  - `!=0` → ROI `(c0, r0, c1, r1)` = `s16` at `+0x8AEF0, +0x8AEF2, +0x8AEF4, +0x8AEF6`
- `K_lens = *(u32*)(ctx + 0x89F2C)` (`[p20 + 0x14]`)
- `g_off70 = *(s32*)(ctx + 0x8B038)` (`[p18 + 0x70]`)
- `scale_0c = *(u16*)(ctx + 0x8AF62)` (`[x22 + 0x1122]`)
- `mode6_shift = *(u16*)(ctx + 0x8AF60)` (`[x22 + 0x1120]`)
- `w2_4e = *(u16*)(ctx + 0x89E8E)` (`[x22 + 0x4E]`)
- 493-window grid (`idx = (row + row_off) * 29 + col`):
  - `A[idx]` (`s32`) @ `ctx + 0x73930 + 4*idx`
  - `B[idx]` (`s32`) @ `ctx + 0x740E4 + 4*idx`
  - `C[idx]` (`u16`, record index `k`) @ `ctx + 0x74898 + 2*idx`
  - `D[idx]` (`u16`, state `<3` valid) @ `ctx + 0x74C72 + 2*idx`
  - `E[idx]` (`u16`, flags) @ `ctx + 0x7504C + 2*idx`
  - `F[idx]` (`s32`) @ `ctx + 0x75428 + 4*idx`

### Exact Nikon Conversion (`0x40DF9538` + `0x40DF9938` + `0x40DF3410`):
1. **Mode 2 / Mode 4**:
   ```c
   uint32_t K_eff = (uint32_t)(((uint64_t)K_lens * (uint32_t)K_ch) >> 8);
   int64_t  x12   = (int64_t)disparity_q8 * (int64_t)scale_0c + (int64_t)offset_10;
   int64_t  num   = -(x12 * (int64_t)K_eff);
   int32_t  w24   = (int32_t)((num < 0 ? num + 255 : num) >> 8);
   ```
2. **Mode 6** (`disparity_q8 = L_q8 - 0x2000`):
   ```c
   int64_t x12 = (int64_t)disparity_q8 * (int64_t)scale_0c * (int64_t)(4 * mode6_shift + 4) + (int64_t)offset_10;
   int64_t num = -(x12 * (int64_t)K_eff);
   int32_t w24 = (int32_t)((num < 0 ? num + 255 : num) >> 8);
   ```
3. **Nonlinear Large-Defocus Linearization (`0x40DF9938`)**:
   - In live Shadow/Active mode on Z 8, we can either call `0x40DF9938(w24, mode, w2_4e, scale_0c, &w27)` directly or replicate its 10-line integer formula (`w27 = (w24 << 8) / (256 + ((|w24| << 8) / (c_lin * f_w2)))`).
4. **Final Grid Defocus**:
   ```c
   final_A = w27 + rec->field_curv_4c + g_off70;
   ```
   Because `K_lens`, `K_ch`, `offset_10`, `field_curv_4c`, and `g_off70` come live from Nikon's own per-lens tables in `ctx`, a **single Z 8 Neural PDAF model predicting lens-agnostic `disparity_q8`** works natively across **every Z-mount lens** without per-lens training!

---

## 4. Exact Hook #14 Site (`0x40E2C1A4`)

- **VA:** `0x40E2C1A4` (file offset `0xCCC1A4`)
- **Stock Instruction:** `0x97FC0530` (`bl #0x40d2d664`)
- **Context:** Runs unconditionally **once per 120 Hz AF frame**, immediately after the row-by-row `0x40DF2E18` loop completes and strictly **before** `0x40E1E340` (and Hook #7) consumes `A[idx]` / `D[idx]` to drive the lens motor.
- **Live Register:** `x19 == 0xA03870C80` (`ctx`) — written once at `0x40E2BEC8..D8`, unchanged through `0x40E2C1A4`.
- **Trampoline Contract:** Save `x0..x7, x30`, pass `x0 = x19` to `z8p_npd_on_grid_done(uint64_t ctx_va)`, restore `x0..x7, x30`, tail-branch `b 0x40d2d664`. Zero impact on stock return value `w0`.
