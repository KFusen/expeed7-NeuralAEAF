# Technical Architecture (`C 5.10` / `05.10.00`)

## 1. Memory & Cave Budget (EXPEED 7 EL1)

| Region | Virtual Address | Size | Purpose |
|---|---|---|---|
| First Code Cave | `0x40BA0000 .. 0x40BBFFFF` | 128 KiB (`88,280 B` used, `42,792 B` spare) | 14 hook trampolines, UPIN/FUS1/L2/R19/R20 logic, `Z8-NPDNet-v1` Batch-8 NEON kernel + INT8 weights |
| Second Code Cave | `0x40BC0000 .. 0x40BDFFFF` | 128 KiB (`0 B` used) | Untouched (`0 B` written) |
| Private RW Scratch Window | `0xA101C0000 .. 0xA101D3FFF` | 80 KiB | `0x00000..0x03FFF` `z8_npd_workspace_t` (16 KiB, CPU0 only); `0x04000..0x13407` atomic `Z8NPDSHD.BIN` image (62,472 B); `0x13C00..0x13FFF` `z8p_npd_shadow_state_t` (<=1 KiB) |
| `0x1F` People Skeleton NPU | EG `0x1CAF7E0` | 1,083,248 B (16 convs) | Custom NeuPro-S skeleton model replacing unused animal slot |
| `0x20` Bird Skeleton NPU | EG `0x1BB0E30` | 1,042,864 B (15 convs) | Custom NeuPro-S bird skeleton model replacing unused vehicle slot |

---

## 2. Hook #14: Full Active 16-Window (`4×4`) Neural PDAF Pipeline

* **Hook Site**: `0x40E2C1A4` (displaced stock `bl 0x40d2d664` after the `0x40DF2E18` PDAF row loop completes).
* **Register Preservation**: `z8_probe_npd_trampoline` allocates a `0x260 B` (608 B, 16-byte aligned) frame saving `x0..x7`, `x30`, all 32 full 128-bit NEON registers `q0..q31`, and `fpsr`/`fpcr`, calls `z8p_npd_on_grid_done(x19 = ctx 0xA03870C80)`, restores all registers, and tail-branches `0x40d2d664`.
* **Execution Steps (per 120 Hz AF frame on CPU0)**:
  1. **Live Lens Detection (`npd_detect_lens`)**: Aperture- and alignment-checked reads of `0xA0456AAD8` (`LensMake`), `0xA0456AADE` (`LensModel`), `*(u64*)(0xA037DBA50 + 0x28)` (`mount_2c` / `prop_44`), `*(u64*)(0xA037DBA50 + 0x30) + 2` (`F_Q8`), and `*(u64*)0xA03751398` (`root_sig[0..3]`), selecting Profile `0` (NIKKOR), `1` (Viltrox AF 135/1.8 LAB Z), or `2` (3rd-Party Fast Prime).
  2. **4×4 Window Extraction + Fast Word Copy**: Selects 16 windows centered on the active AF ROI (`ctx + 0x8AEE8 / 0x8AEF0`), copying `16 × 2 × 260 B` raw `int32` SAD curves via 64/32-bit aligned word loops (`npd_cp_m`).
  3. **Bit-Exact 1-Division Normalization (`z8_npd_normalize_window_into`)**: Canonicalizes `L[0..64]` and reversed `R[64..0]` into `[4, 65]` `q7` (`0..127`) + non-zero mask channels using exact `2^40/rng` reciprocal multiply + 1 correction step.
  4. **Batch-8 NEON Inference (`z8_npd_infer_q7_neon`)**: Two 8-window batches through 8-lag zero-padded branchless layer-specialized INT8/INT16 NEON convolutions (`conv1 -> conv2 -> conv3 -> score + quality`), followed by Stage-B quality-weighted global consensus + 3×3 spatial fusion + valid head.
  5. **`mode == 2` Support-Mask Readout & Disjoint Guard (`z8_npd_apply_support_mask`)**: Restricts 5-tap quadratic centroid readout strictly to lags where `(maskL[l] | maskR[l]) != 0`, and rejects physically impossible disjoint `mode == 2` windows (`l0 > r1 + 7 || r0 > l1 + 7`).
  6. **Per-Lens Optical Phase-Center Calibration**: Applies `prof->disp_bias_q8` (`-32` NIKKOR, `-48` Viltrox 135/1.8 & fast primes) to valid windows.
  7. **Scheme-B Active Writeback (`npd_active_writeback`)**:
     * Converts calibrated `disp_q8` to Nikon `raw_c0` (`0x40DF9538` exact integer math), applies `0x40DF9938` large-defocus linearizer (`z8_npd_nikon_linearize`), and computes `final_a = lin_14 + field_curv + g_off70`.
     * Writes back per-window `rec` (`+0x004/0x014/0x018/0x088/0x08C/0x0C0/0x340/0x3AA/0x3B4`) and 493-window global grid `A` (`+0x73930`), `B` (`+0x740E4`), `D` (`+0x74C72`), `E` (`+0x7504C`, bits `[3:0] = (new_D << 2) | sub`).
     * Enforces `0.25 px` in-focus micro-deadband (`D==0`), `> 24 px` outlier clamp, standard `>= 4`-window red-box consensus, and shallow-DOF sparse red-box rescue (`gated >= 10`, `>= 2` agreeing high-conf windows) on Profile 1/2.
  8. **Lock-Free Telemetry**: Updates cumulative scorecard under seqlock (`dmb ish`) and appends compact `192 B` frame records to the 320-slot ring; CPU1 `z8p_npd_poll()` flushes `Z8NPDSHD.BIN` (`NSH1 v3`, `62,472 B`, `END5` + IEEE CRC32) every 4 s (up to 30 refreshes).

---

## 3. `Z8NPDSHD.BIN` (`NSH1 v3`) Binary Header Extensions (`0x240..0x29F`)

Total file size remains fixed at **62,472 bytes** (`1,024 B` header + `320 × 192 B` frame ring + `8 B` `END5`/CRC32 footer).

| Offset | Type | Field | Description |
|---|---|---|---|
| `0x000..0x21F` | — | `NSH1 v1` | Magic, version, timestamps, latency histograms, shoot-mode stats, clean/D3/bimodal/redbox scorecard |
| `0x220..0x23F` | `u32[8]` | `NSH1 v2` | Active writeback counters (`enabled`, `frames`, `clean_wins`, `d3_wins`, `redbox_frames`, `redbox_wins`, `deadband_kept`, `clamped_skip`) |
| `0x240` | `u32` | `lens_profile_id` | `0=NIKKOR/Default`, `1=Viltrox AF 135/1.8 LAB Z`, `2=3rd-Party Fast Prime` |
| `0x244` | `u32` | `lens_f_num_q8` | Live aperture in Q8 (e.g., `0x1CD = f/1.80`, `0x2D4 = f/2.83`) |
| `0x248` | `u32` | `lens_mount_prop` | Packed `mount_2c \| (prop_44 << 16)` |
| `0x24C` | `s32` | `lens_disp_bias_q8` | Active per-lens disparity bias applied in Q8 (`-32` or `-48`) |
| `0x250..0x25F` | `u32[4]` | `lens_root_sig` | First 16 bytes of `*(u64 *)0xA03751398` Z-mount lens root |
| `0x260` | `u32` | `active_sparse_redbox` | Count of shallow-DOF sparse red-box frames rescued |
| `0x264` | `u32` | `lens_detect_flags` | Bitmask: `0x01=LensModel`, `0x02=LensMake`, `0x04=F_Q8`, `0x08=Z_Root`, `0x10=MountProp` |
| `0x268..0x26F` | `char[8]` | `lens_make` | NUL-terminated ASCII `LensMake` |
| `0x270..0x29F` | `char[48]` | `lens_model` | NUL-terminated ASCII `LensModel` |
| `0x2A0..0x3FF` | `u8[352]` | `reserved` | Zero-filled |
