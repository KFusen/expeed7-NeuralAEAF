# Evolution & Changelog (`C 4.77` → `C 5.10`)

> 本文档完整记录从 `C 4.77` 到 `C 5.10` 的全部技术演进、实机问题定位与修复验证。  
> Full engineering changelog from `C 4.77` through `C 5.10` (`05.10.00`).

---

## Phase A: Subject Detection, Tree-Peek & H20 20fps Burst Tracking (`C 4.77` → `C 4.83`)

| Release | Core Focus | Key Technical Changes |
|---|---|---|
| **`C 4.77` (`04.77.00`)** | **60 Hz Dual-Skeleton Parallel NPU + H20 Fast Lock** | • Activated continuous hardware-native 60 Hz parallel inference on EXPEED 7 NeuPro-S NPU (`0x1F` People Skeleton + `0x20` Bird Skeleton alongside stock Stage-1).<br>• Built `UPIN` upstream head/eye/body box injection into Nikon Buckets `0/1/2/4/5` and `FUS1` 65 ms fusion guard.<br>• Bypassed slow `H13` Stage-2 eye refinement on calm/occluded frames (`16.69 ms` true 60 fps). |
| **`C 4.78` (`04.78.00`)** | **People Clean AF & H7/H9 Bypass** | • Restored clean `H4/H7/H9` stock People bypass when stock Stage-2 eye detection is already healthy.<br>• Kept continuous `0x1F` skeleton standby + `H20D` telemetry. |
| **`C 4.79` (`04.79.00`)** | **Clean Merge AF** | • Unconditional `H8` People clean merge, `H2` `skip2` + `UPIN` intact, `FUS1` Case-2 `mode=0` exact no-lead relay. |
| **`C 4.80` (`04.80.00`)** | **H20 Pressure Valve & Anti-Stall** | • Added H20 burst pressure guard (`1-on / 1-off` NPU cadence under heavy bus contention while preserving 100% `0x1F` under normal load), zero-occlusion skip guard, stale-pressure auto-recovery. |
| **`C 4.81` (`04.81.00`)** | **H20 Fast Re-Acquisition & 4th Dumb-Bird Damping** | • Fixed H20 `d0_0` dropped-skeleton relay (`same-frame relay/yield` + cross-frame isolation, `up_lock = 350 ms`).<br>• Added `Tier3-Face880` and `Tier4` 40 px confirm / 60 px reject re-lock.<br>• Closed the 4th "dumb-bird" damping path for snappy head-turn re-acquisition. |
| **`C 4.82` (`04.82.00`)** | **Bird Clean Merge** | • Removed false vehicle merge on Bird `H3` (`0x40FEEDF4`, `frame_ctx + 0x2733`), setting `H3 skip[3] = 1` unconditionally while keeping `skip[2]` untouched. |
| **`C 4.83` (`04.83.00`)** | **Clean Daily Release** | • Finalized `C 4.83` daily driver with `Z8P_NP2K_CARD_LOG_ENABLED=0` (silent card, zero `Z8BRNP2K.BIN` overhead), preserving all 13 AF/NPU/UPIN/FUS1/L2 hooks in the 128 KiB cave. |

---

## Phase B: Hardware-Native Neural PDAF & Multi-Lens Calibration (`C 4.84` → `C 5.10`)

| Release | Core Focus | Key Technical Changes & Real Z 8 Benchmarks |
|---|---|---|
| **`C 4.84` (`04.84.00`)** | **Raw PDAF Waveform Capture** | • Added Hook #14 (`0x40E2C1A4`) read-only `4×4` (16-window) `L[65]/R[65]` SAD curve collector (`Z8NPD00..23.BIN`, `74,824 B` / file, IEEE CRC32).<br>• Captured 48 NIKKOR Z 24-70mm f/2.8 S files (`6,144` windows) and reverse-engineered exact Nikon `0x40DF9538` / `0x40DF9938` integer defocus math (`docs/neural_pdaf_re_spec.md`). |
| **`C 4.85` (`04.85.00`)** | **Live 16-Window Batch-8 NEON Shadow Mode** | • Trained `Z8-NPDNet-v1` (pure INT8 QAT, `1.2 KB` weights) and wrote bit-exact ARM64 NEON Batch-8 kernel (`max_abs_diff = 0`).<br>• Added CPU1 lock-free `Z8NPDSHD.BIN` (`NSH1 v1`, `62,472 B`) scorecard + 320-slot ring.<br>• Real Z 8 + 24-70/2.8 S (`1,746` frames): `0.449 px` MAE, `99.91%` sign acc, `1.93 ms` infer / `2.31 ms` hook. |
| **`C 5.00` (`05.00.00`)** | **Full Active Neural PDAF (Scheme B) + Fast Kernel v2** | • **Fast Kernel v2**: `2^40/rng` 1-div reciprocal norm + 8-lag branchless NEON convs (**`0` FP, `0` DOT, `0 B` conv stack spill**), cutting Z 8 16-window inference **`4.14×` (`1,930 us → 467 us`)**!<br>• **Scheme-B Active Writeback**: Full per-window `rec` + 493-window grid `A/B/D/E` writeback with `0.25 px` micro-deadband, `>24 px` outlier guard, `D==3` rescue & all-red-box consensus.<br>• Real Z 8 + 24-70/2.8 S (`2,286` frames): **`0.275 px` MAE**, `760 us` H20 hook, `165` frames at 120 Hz, `601` red-box rescues.<br>• Real Z 8 + Viltrox 135/1.8 LAB Z (`915` frames): `568 us` infer / `734 us` H20 hook, uncovered `mode=2` `-35.8 px` edge peak & `+0.22 px` f/1.8 bias. |
| **`C 5.10` (`05.10.00`)** | **Multi-Lens Auto-Router + `mode=2` Support Mask + Viltrox 135/1.8** | • **`mode=2` Support-Mask Readout + Disjoint Guard**: Eliminates `-35.8 px` edge hallucinations (`Z8NPD11` `35.79 px → 0.04 px`; `0` jumps across 2,022 live Viltrox frames; `0.0000 px` regression on 2,527 clean NIKKOR windows).<br>• **Live Multi-Lens Auto-Router + `NSH1 v3` Probe**: Reads live `F_Q8`, `mount_prop`, `Z-Root`, `LensMake`, `LensModel`, routing `-32 Q8` (NIKKOR) / `-48 Q8` (Viltrox 135/1.8 & fast primes) + shallow-DOF sparse red-box rescue (`0/192` bokeh false triggers).<br>• **64/32-bit Word Copy**: Accelerates `npd_cp_m` / `npd_memcpy` / `npd_memzero`.<br>• Real Z 8 + Viltrox 135/1.8 (`2,022` frames / `32,352` wins): **`454 us` min infer**, `492` frames at 120 Hz, `0` `clamped_skip`, `0.064 px` bias, `99.67%` `<2 px`, `4,080` `D==3` + `314` red-box rescues. |
