# Nikon Z8 04.57.00 release report (R22b Hook #9 Smith settling brake)

Date: 2026-12-13
Workspace: `C:\Users\chyfa\.gemini\antigravity\scratch\z8-311-expeed7-models`
Isolated build tree: `selftrain/rel_0457_r1/` (clean clone of the verified
`selftrain/rel_0456_r1/` 04.56.00 baseline)

## Deliverable

- Path: `dist-release-0457-r1/Z_8_0457.bin`
- Bytes: `99,051,117`
- SHA-256: `8e8719efd5e1323d88197b8ab83fe8e0ea872e1843d117b6a9c5da5159c9b35c`
- Identity: `04.57.00` (runtime and trailer)
- EG: `eg2070_045700.bi`, `81,807,711` B
- UI display: `C 4.57` (public instruction word `0xEB2A04 = 0x528006E9`)
- `boot_edits = 0`
- Hooks: exactly `9` (same nine sites as 04.56.00)
- `sizeof(z8p_control_t) == 0x2000` exact

## Probe / first cave

- Probe: `130,888` B (`z8_probe_rev.o` text `736` B,
  `z8_probe_static_af.o` text `512` B)
- Range: `0x40BA0000..0x40BBFF48`
- First-cave limit: `131,072` B
- Spare: `184` B (`0xB8`) inside `0x40BA0000..0x40BC0000`
- Second 128 KiB `0x40BC0000..0x40BE0000`: `0` B written (independently
  re-derived byte count = 0)
- Cave tail zero after the probe: PASS
- Writable `.data` / `.bss`: `0`
- Probe SHA-256: `c052b64cf36aa7ad92c9201b902df465e19161b47f66d15a3dc57317393b4dfa`
- Linked instructions: `15,055`

## Hook table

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

## Hook #9 trampoline at `0x40BA0300`

```
40ba0300  a9be7bfd  stp x29, x30, [sp, #-32]!
40ba0304  f9000be0  str x0, [sp, #16]
40ba0308  94003259  bl  40bacc6c <z8p_rev_brake_hook>
40ba030c  f9400be0  ldr x0, [sp, #16]
40ba0310  a8c27bfd  ldp x29, x30, [sp], #32
40ba0314  1409bb71  b   40e0f0d8 <fw_soft_limit_clamp>
```

Exactly 24 bytes. The `BL` site preserves `x30 = 0x40E0EB34`; the
tail-called Nikon clamp returns to the stock continuation.

## R22b algorithm (pure GPR, zero division, zero FP/SIMD)

- Window widened from `350 ms` to `RB_WINDOW_MS = 500 ms` (full-stroke
  infinity-to-MOD travel).
- HOLD (`op != 2/3/4`) clears the Hook #4 single-frame flag and any active
  brake window.
- `delta == 0` clears the flag/window and leaves history untouched.
- Single-frame mutual exclusion with Hook #4 `0x40E0E810`: a Hook #4-damped
  frame is never damped twice; the flag and any active window are cleared and
  only direction/time/peak history is updated.
- A fresh reversal (`is_rev`) increments `rev_count` up to 8: first `4/8`
  (0.50x), subsequent `3/8` (0.375x).
- **Small-overshoot gate**: `mag <= prev_peak/2` or `rev_count >= 2` arms a
  `50 ms` (first) or `60 ms` (repeat) settling window.
- **Gate A**: a deliberate large reversal (`mag > prev_peak/2`, first count)
  is damped only on the reversal frame and locks no window; the next frame is
  immediately `1.0x`.
- **Smith predictor**: inside an active window, if the previous commanded
  target `u_prev` is strictly between `cur_pos` and `target_pos`, solve
  against `cur_pos + half(u_prev - cur_pos)`; otherwise use raw `cur_pos`
  (zero extra correction when the lens is already moving fast).
- **Escape Hatch B**: if `mag > init + init/4 + 16` mid-window, cancel the
  window/counts and pass `1.0x`.
- Expiry is wrap-safe via `(int32_t)(rev_brake_until_ms - cur_ms) >= 0`.
- `op == 3` kills `cmd_vel` / `hist[0]` and remaps `drive_op` to
  Native/Viltrox Z `4` or FTZ `2`.
- All state lives in the existing 104-byte `r16` tail; every pre-existing
  offset is unchanged.

Control tail layout (`r16` base + offset):

| Field | r16 offset | absolute |
|---|---:|---:|
| `static_af_sign` | 72 | 5632 |
| `static_af_damped_flag` | 73 | 5633 |
| `rev_last_dir` | 74 | 5634 |
| `rev_count` | 75 | 5635 |
| `rev_same_streak` | 76 | 5636 |
| `brake_dir` | 77 | 5637 |
| `brake_gain` | 78 | 5638 |
| `rev_pad` | 79 | 5639 |
| `static_af_ms` | 80 | 5640 |
| `rev_last_ms` | 84 | 5644 |
| `rev_run_peak` | 88 | 5648 |
| `rev_brake_until_ms` | 92 | 5652 |
| `rev_brake_init_mag` | 96 | 5656 |
| `rev_last_cmd_target` | 100 | 5660 |

## Verification

| Suite | Result |
|---|---|
| Full clean build (`r20_clean_build.sh`) | exit 0 |
| Host ASan/UBSan core | `1000/1000` |
| Host ASan/UBSan AF + L2 | `1038/1038` |
| Host ASan/UBSan/LSan P0 | `143/143` |
| Host ASan/UBSan/LSan R20 | `53533/53533` |
| Host ASan/UBSan/LSan R22b reversal brake | `203/203` |
| Release host (no card logs) | `98/98` |
| Release AF | `231/231` |
| NEON host parity | 18 tiles, `max_abs_diff=0`, PASS |
| aarch64 real-NEON parity | 18 tiles, `max_abs_diff=0`, PASS |
| ASM strict audit | PASS, `15,055` instructions, `0` AT/PAR/SIMD-FP/dot/MMIO |
| Link/cave audit | PASS, `27/27` checks |
| Independent firmware verify | `157/157` |
| QEMU Part B EL1 | `211/211` |
| QEMU Part C 35 s full RTOS | `56/56` |
| Final independent checks | `83/83` |

Part B runs the real linked `0x40E0EB30` trampoline on ARM64 EL1 with a
per-tick configurable live focus position and covers: 50 ms small-overshoot
arming, Smith predictor at `t+10/t+20/t+40 ms` (lagging and fast-moving
positions), Gate A instant release, Escape Hatch B mid-window release,
2nd-reversal `60 ms + 3/8`, `uint32_t` wraparound, HOLD/zero-delta clears,
Hook #4 mutual exclusion, NULL/magic fail-safe, and all inherited 04.56.00
checks.

Part C was run exactly with:

```
--out /tmp/rel0457_partC_out --card /tmp/rel0457_partC_card.raw \
--fresh-card --seconds 35
```

Result: `56/56` PASS, `fsck_exit == 0`, `0` Z8BR files/bytes on the card,
0 exceptions, 3-core SMP, `p0_warm_false == 0`, `p0_dup_spawn == 0`,
`l2.buf_ptr == 0`, `b2p.file_ptr == 0`, `slim_tid` and `veto_tid` live.

## Safety invariants

- First 128 KiB only: probe `130,888 B <= 131,072 B`; second 128 KiB
  `0x40BC0000..0x40BE0000` has `0` bytes written.
- `at s1e1r = 0`, `par_el1 = 0`.
- Non-worker SIMD/FP = 0; NEON only in `z8ai_infer_neon.o`.
- `sdot/udot = 0`, MMIO = 0, PMU = 0.
- No hook reaches `z8ai_*`.
- No writable `.data` / `.bss`.
- `sdiv/udiv = 0` in R19, R20, static-AF and R22 objects.
- CPU1/CPU2 pointer isolation PASS.
- Card strings/logs = 0; Part C card has `0` Z8BR files/bytes, fsck exit 0.
- Control struct size `0x2000` and all inherited field offsets unchanged.

## Isolation

- All new source/build/test work is under `selftrain/rel_0457_r1/`.
- The final package is the only write outside that tree:
  `dist-release-0457-r1/Z_8_0457.bin` (plus its manifest/sums/notes).
- `selftrain/rel_0456_r1/`, `dist-release-0456-r1/`, and all other
  protected baseline/probe/capture paths were only read, never modified.
