# Nikon Z8 04.58.00 release report (People-eye anti-tree-peeking)

Date: 2026-12-13
Workspace: `C:\Users\chyfa\.gemini\antigravity\scratch\z8-311-expeed7-models`
Isolated build tree: `selftrain/rel_0458_r1/` (clean clone of the real-camera
verified `selftrain/rel_0456_r1/` 04.56.00 baseline; `rel_0457_r1` was NOT
used)

## Deliverable

- Path: `dist-release-0458-r1/Z_8_0458.bin`
- Bytes: `99,051,117`
- SHA-256: `96ead09242b2a45ccfa60a2acc37d1391a9f622645f700b3266fc5e55e6d123e`
- Identity: `04.58.00` (runtime and trailer)
- EG: `eg2070_045800.bi`, `81,807,711` B
- UI display: `C 4.58` (public words `04.58`, word `0xEB2A04 = 0x52800709`)
- `boot_edits = 0`
- Hooks: exactly `9` (identical sites to 04.56.00)
- `sizeof(z8p_control_t) == 0x2000` exact

## Probe / first cave

- Probe: `130,520` B (`0x40BA0000..0x40BBFDD8`)
- First-cave limit: `131,072` B
- Spare: `552` B (`0x228`) inside `0x40BA0000..0x40BC0000`
- Second 128 KiB `0x40BC0000..0x40BE0000`: `0` B written
- Cave tail zero after the probe: PASS
- Writable `.data` / `.bss`: `0`
- Probe SHA-256: `4843c863a7c4d2a533232a1286e214ce75999b4b60931d3052dd7fc28011fe22`
- Linked instructions: `14,955`

## Hook table (9, same sites as 04.56.00)

| # | Site | Symbol | Stock word | Patched word |
|---|------|--------|------------|--------------|
| 1 | `0x40DFF680` | `z8_probe_result_trampoline` | `e00314aa` | `17f68264` (`b 0x40BA0010`) |
| 2 | `0x40DB56E0` | `z8_probe_publish_trampoline` | `ff0302d1` | `17f7aa7c` (`b 0x40BA00D0`) |
| 3 | `0x403805BC` | `z8_probe_spawn_trampoline` | `fa0f1bf8` | `14207ef5` (`b 0x40BA0190`) |
| 4 | `0x40E0E810` | `z8_probe_static_servo_trampoline` | `3f510b71` | `17f6468c` (`b 0x40BA0240`) |
| 5 | `0x40DFF66C` | `z8_probe_mode_tap_trampoline` | `880240b9` | `17f6832d` (`b 0x40BA0320`) |
| 6 | `0x410F2F38` | `z8_probe_cand_tap_trampoline` | `08658352` | `17eab522` (`b 0x40BA03C0`) |
| 7 | `0x40E1F854` | `z8_probe_r19_vote_trampoline` | `e5b8ff97` | `17f6030b` (`b 0x40BA0480`) |
| 8 | `0x40DFFC78` | `z8_probe_r19_err_trampoline` | `400f00b9` | `17f68232` (`b 0x40BA0540`) |
| 9 | `0x40E0EB30` | `z8_probe_rev_brake_trampoline` | `6a010094` (`bl 0x40E0F0D8`) | `97f645f4` (`bl 0x40BA0300`) |

Hook #9 is byte-identical to the real-camera winning 04.56.00 crisp
1-frame reversal brake; the 04.57 Smith predictor was not carried over.

## People (`mode == 0`) upgrades

1. **Proactive No-P4 P4 synthesis (`z8_probe_b2p.c`)**
   - `b2_land5_publish` Case A: active P4 keeps the exact 04.56.00
     closer-eye + 45% clamp, flags `REFINE_P4` (1).
   - Case B: no active P4, P3 or P0 active. A pure-integer anti-tree-bark
     visibility score on the real 48x48 RGB crop picks the passing eye with
     the larger `grad_y`; neither passing => nothing published.
   - P3 active: existing 1.24x P3 ROI. P3 missing / P0 only: upper-P0 head
     band `rh=max(P0.h*45/100,160)`, `rw=max(P0.w*55/100,160)`, centre
     `cy - P0.h/4`, with a 3-zone centre/left/right counter in
     `z8p_r20_af_state_t.land5_flags[9:8]`.
   - Gate: `grad_y >= 180 && grad_y*4 >= grad_x*3` on a 5x5 patch of
     `Y=(R+2G+B)>>2`; geometry `ix in [4..43]`, `iy in [4..34]`,
     `|ix0-ix1| >= 4`.
   - CPU0 Path B writes the full 12-byte P4 (`cx|cy<<16`, `w|h<<16`,
     `max(score,400)|flag=0`), `w=h=clamp(P3?aw/4:aw/6,48,256)`.
   - `z8p_b2_people_tap` immediately re-calls `z8p_b2_vis_any()` on the same
     frame after a successful apply; People visual order is P4 > P3 > P0.
2. **Hook #7 People center-eye x3 weight (`z8_probe_r19.c`)**
   - `r19_grid_t` gains `has_center` / `center_val` (stack-only, 0 bytes in
     `z8p_control_t`).
   - People class 1: exact center cell in band gets `sup += 2` (x3 = 24
     points); non-center clusters get `score -= 8`. 2-cell eye cluster
     (`36`) beats 3-cell tree-trunk cluster (`20`). Bird class 2 and all
     other classes are bit-for-bit unchanged.
3. **Relaxed Path A (`z8p_b2_land5_apply`)**
   - `±35%` size tolerance and `2x` position drift, age `<= 150 ms`, 45%
     shift clamp, paired P4.cx/cy store only.
4. **`land5 mode1 == 0`** preserved: `mode != 0` is rejected before any
   state read; `land5_mode1` stays `0` in every suite.

## Release-only card-log dead code trimmed

The `Z8BR_B2P.BIN` serializer is compiled out in every release build
(`Z8P_RELEASE_NO_CARD_LOGS=1`). To keep the first 128 KiB cave clean while
adding the People-eye code, two diagnostic ring-buffer bodies that only fed
that serializer were trimmed in release, keeping their live counters:

- `b2_capture_people` (16-slot People diagnostic ring, 0x110-byte result
  snapshot per slot): release now increments `people_seq` / `people_count`
  only.
- `b2_cand26_record` (26-slot cand26 index/status/snapshot ring): release
  now increments `cand26_calls` only.
- `z8p_b2_build` / `b2_build_r5` are explicitly released behind
  `#if Z8P_CARD_LOGS_ENABLED` with a returning stub (GCC already eliminated
  the unreachable call in 04.56.00, so this is a hard guard, not a size
  change).

All live AF/AI logic, the `land5_rec_count` record path (read by Part B),
and all Host/Part B checks remain intact.

## Verification

| Suite | Result |
|---|---|
| Full clean build (`r20_clean_build.sh`) | exit 0 |
| Host ASan/UBSan core | `1043/1043` |
| Host ASan/UBSan AF + L2 | `1038/1038` |
| Host ASan/UBSan/LSan P0 | `143/143` |
| Host ASan/UBSan/LSan R20 | `53533/53533` |
| Host ASan/UBSan/LSan R22 reversal brake | `104/104` |
| Release host (no card logs) | `131/131` |
| Release AF | `231/231` |
| NEON host parity | 18 tiles, `max_abs_diff=0`, PASS |
| aarch64 real-NEON parity | 18 tiles, `max_abs_diff=0`, PASS |
| ASM strict audit | PASS, `14,955` instructions, 0 AT/PAR/SIMD-FP/dot/MMIO |
| Link/cave audit | PASS, `27/27` checks |
| Independent firmware verify | `152/152` |
| QEMU Part B EL1 | `203/203` |
| QEMU Part C 35 s full RTOS | `56/56` |
| Final independent checks | `83/83` |

Part B adds 9 checks over the inherited 194 (total 203) and runs the real
linked probe on ARM64 EL1: anti-bark eye gate (horizontal PASS, vertical
bark REJECT, flat REJECT), No-P4 synthesis from P3 and P0, 12-byte P4
writeback, same-frame visual-box refresh, Path A ±35%/2x acceptance and
>40% rejection, People x3 override, and Bird unchanged.

Part C was run exactly with:

```
--out /tmp/rel0458_partC_out --card /tmp/rel0458_partC_card.raw \
--fresh-card --seconds 35
```

Result: `56/56` PASS, `fsck_exit == 0`, `0` Z8BR files/bytes on the card,
0 exceptions, 3-core SMP, `p0_warm_false == 0`, `p0_dup_spawn == 0`,
`l2.buf_ptr == 0`, `b2p.file_ptr == 0`, `slim_tid` and `veto_tid` live.

## Safety invariants

- First 128 KiB only: probe `130,520 B <= 131,072 B`; second 128 KiB
  `0x40BC0000..0x40BE0000` has `0` bytes written.
- `at s1e1r = 0`, `par_el1 = 0`.
- Non-worker SIMD/FP = 0; NEON only in `z8ai_infer_neon.o` (1802 insns,
  0 FP, 0 sdot/udot).
- MMIO/PMU = 0.
- No hook reaches `z8ai_*`.
- No writable `.data` / `.bss`.
- `sdiv/udiv = 0` in R19, R20, static-AF and R22 objects.
- CPU1/CPU2 pointer isolation PASS.
- Card strings/logs = 0; Part C card has 0 Z8BR files/bytes, fsck exit 0.
- Control struct size `0x2000` and all inherited field offsets unchanged.

## Isolation

- All new source/build/test work is under `selftrain/rel_0458_r1/`.
- The final package is the only write outside that tree:
  `dist-release-0458-r1/Z_8_0458.bin` plus its manifest/sums/notes.
- `selftrain/rel_0456_r1/`, `dist-release-0456-r1/`, `selftrain/rel_0457_r1/`,
  `dist-release-0457-r1/`, `e:\3059\Z_8_0311.bin` and all other protected
  baseline/probe/capture paths were only read, never modified.
