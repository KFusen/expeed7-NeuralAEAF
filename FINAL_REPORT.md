# Nikon Z8 04.56.00 release report (R22 Hook #9)

Date: 2026-12-13
Workspace: `C:\Users\chyfa\.gemini\antigravity\scratch\z8-311-expeed7-models`

## Deliverable

- Path: `dist-release-0456-r1/Z_8_0456.bin`
- Bytes: `99,051,117`
- SHA-256: `06237e8014fc6a8dd2d15b1b379d932fadd22a0625420af03df16ae1686da982`
- Identity: `04.56.00`
- EG: `eg2070_045600.bi`, `81,807,711` B
- UI display: `C 4.56`
- `boot_edits = 0`
- Hooks: exactly `9`

## Probe / first cave

- Probe: `130,840` B
- Range: `0x40BA0000..0x40BBFF18`
- First-cave limit: `131,072` B
- Spare: `232` B (`0xE8`)
- Second 128 KiB `0x40BC0000..0x40BE0000`: `0` B written
- `sizeof(z8p_control_t) == 0x2000` exact
- Writable `.data` / `.bss`: `0`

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
40ba0308  94003292  bl  40bacd50 <z8p_rev_brake_hook>
40ba030c  f9400be0  ldr x0, [sp, #16]
40ba0310  a8c27bfd  ldp x29, x30, [sp], #32
40ba0314  1409bb71  b   40e0f0d8 <fw_soft_limit_clamp>
```

Exactly 24 bytes plus alignment NOPs. The `BL` site preserves `x30 = 0x40E0EB34`;
the tail-called Nikon clamp returns to the stock continuation.

## Verification

| Suite | Result |
|---|---|
| Full clean build (`r20_clean_build.sh`) | exit 0 |
| Host ASan/UBSan core | `1000/1000` |
| Host ASan/UBSan AF + L2 | `1038/1038` |
| Host ASan/UBSan/LSan P0 | `143/143` |
| Host ASan/UBSan/LSan R20 | `53533/53533` |
| Host ASan/UBSan/LSan R22 reversal brake | `104/104` |
| Release host (no card logs) | `98/98` |
| Release AF | `231/231` |
| NEON host parity | 18 tiles, `max_abs_diff=0`, PASS |
| aarch64 real-NEON parity | 18 tiles, `max_abs_diff=0`, PASS |
| ASM strict audit | PASS, 15,032 instructions, 0 AT/PAR/SIMD-FP/dot/MMIO |
| Link/cave audit | PASS, 27/27 checks |
| Independent firmware verify | `152/152` |
| QEMU Part B EL1 | `194/194` |
| QEMU Part C 35 s full RTOS | `56/56` |
| Final independent checks | `83/83` |

Part C baseline had 55 checks; one extra check was added for the Hook #9 `BL`
site (`rev_brake_site_bl`). All checks pass.

## Safety invariants

- `at s1e1r = 0`, `par_el1 = 0`
- non-worker FP/SIMD = 0; NEON only in `z8ai_infer_neon.o`
- `sdot/udot = 0`, MMIO = 0
- No hook reaches `z8ai_*`
- No writable `.data` / `.bss`
- `sdiv/udiv = 0` in R19, R20, static-AF and R22 objects
- CPU1/CPU2 pointer isolation PASS
- Card strings/logs = 0; Part C card has 0 Z8BR files/bytes, fsck exit 0
