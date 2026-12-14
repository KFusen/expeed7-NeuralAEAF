# Nikon Z8 04.63.00 — People 20 fps Native-Eye Yield — final report

Workspace: `C:\Users\chyfa\.gemini\antigravity\scratch\z8-311-expeed7-models`
Working tree: `selftrain/rel_0463_p1/` (clean clone of `selftrain/rel_0462_p1/`)
Deliverable: `dist-probe-0463-p1/Z_8_0463.bin`

## Deliverable

| item | value |
|---|---|
| package path | `dist-probe-0463-p1/Z_8_0463.bin` |
| bytes | **99,051,117** |
| SHA-256 | `fe451f144eb3a8cd1420133e097dee347414e52006e499629497720fba847cf6` |
| identity (runtime + trailer) | `04.63.00` |
| EG module | `eg2070_046300.bi`, 81,807,711 B |
| public display | `C 4.63` (word `0xEB2A04 = 0x52800669` = `mov w9, #0x33`) |
| `boot_edits` | **0** |
| hooks | exactly **9** |
| `sizeof(z8p_control_t)` | **0x2000** (8,192 B) |
| writable `.data` / `.bss` | **0** |
| Z8BRPPL fw tag | `"04.63.00"` (4,096 B, magic `Z8PPL001`, CRC32 valid) |

## Cave usage (first 128 KiB only)

| item | value |
|---|---|
| probe load VA | `0x40BA0000` |
| probe bytes | **129,608** (`0x1FA48`) |
| probe end VA | `0x40BBFA48` |
| first-cave limit | 131,072 B |
| spare | **1,464 B** (`0x5B8`) |
| second cave `0x40BC0000..0x40BE0000` | **0 B written** |
| linked instructions | **14,716** |
| probe SHA-256 | `2b95e73d2c9c6c47cff18bef3e16aa44acf3f5db2ca66f6be0f6a814508a407a` |

## The Native-Eye Yield fix

1. `REFINE_P4` is disabled completely in production.
   - `b2_people_task_impl()` now returns right after `b2_g2_publish()` when
     `cls != 1` (removes the 43 wasted `mode==0, cls!=1` runs).
   - It then checks native `P4` and `P3` (`w>=24 && h>=24`,
     `max(rec_score, part_score) >= 150`). If either is active it notes the
     part telemetry, clears `land5_flags`, advances `land5_last_gen`, and
     returns **before** `z8p_crop_chain_select` / `z8p_inv_rows` /
     `z8ai_infer_guarded` (zero DDR/CPU1 work).
   - Otherwise it runs the proven P0 head / P1 upper-torso land5 crop and
     writes `c->af.last_infer_us = infer_us`.
   - `b2_land5_publish()` has no Case A; an active native P4/P3 with
     `eff >= 150` only clears `land5_flags`. Case B `SYNTH_P4` is unchanged.
   - `z8p_b2_land5_apply()` applies only `Z8P_R20_L5_FLAG_SYNTH`; a live
     P4/P3 clears the flag and returns 0, and `drift_drop` also clears the
     flag before returning.
   - `z8p_b2_land5_target()` is compiled only under
     `Z8_PROBE_HOST_TEST || Z8_PROBE_PARTB_TEST`.
2. CPU1 People cadence:
   - `Z8P_PEOPLE_ACTIVE_SLEEP_MS = 2`, `Z8P_PEOPLE_WARM_SLEEP_MS = 12`.
   - `z8p_slim_task()`: `ppl_rc == 1` (land5 ran) -> 2 ms, or 25 ms when
     `last_infer_us > 18,000`; `ppl_rc == 2` or fresh snapshot -> 12 ms;
     otherwise 100 ms.
   - `z8p_b2_people_task()`: `1` only when land5 ran, `2` for a
     `b2_g2_publish()`-only EYE update, `0` otherwise.
3. Version/probe: `Z8P_PPL_FW_TAG "04.63.00"`,
   `0x30302E33362E3430ull`, output `dist-probe-0463-p1/Z_8_0463.bin`.
   `Z8P_PPL_PROBE_ENABLED = 1`, `Z8P_CARD_LOGS_ENABLED = 0`.

## Verification

| suite | result |
|---|---|
| full clean build through compile/link/audits/host suites | PASS |
| host ASan/UBSan core | **1243/1243** |
| host ASan/UBSan AF + L2 | **1038/1038** |
| host ASan/UBSan/LSan P0 | **143/143** |
| host ASan/UBSan/LSan R20 | **53691/53691** |
| host ASan/UBSan/LSan R22 reversal | **119/119** |
| release host (no card logs) | **331/331** |
| release AF | **231/231** |
| NEON host parity | 18 tiles, `max_abs_diff=0`, PASS |
| aarch64 real-NEON parity | 18 tiles, `max_abs_diff=0`, PASS |
| ASM strict audit | PASS, 14,716 insns, 0 AT/PAR, 0 non-worker SIMD/FP, NEON only in `z8ai_infer_neon.o` |
| link/cave audit | PASS, 129,608 B, 1,464 B spare, 0 B second cave, no `.data`/`.bss`, 9 distinct trampolines |
| independent firmware verifier | **154/154** |
| QEMU Part B EL1 | **241/241** |
| QEMU Part C 35 s full RTOS | **58/58** |
| final independent checks | **87/87** |
| `parse_z8brppl.py` on Part C file | header/CRC OK, `fw=04.63.00` |

New host + Part B checks prove:

- native `P4` active OR native `P3` active -> `b2_people_task_impl` yields
  (`land5_runs == 0`) and `z8p_b2_land5_apply` changes **0 bytes**;
- no `P4`/`P3` (`P0` head-only or `P1` body-only) -> real
  `land5_real.z8ai` runs, passes `b2_l5_eye_vis`, publishes `SYNTH_P4`, and
  CPU0 synthesizes a valid P4;
- `mode==0, cls!=1` and `mode==1, cls==2` run 0 land5 inferences;
- `p4_live` recovery and `drift_drop` both clear `land5_flags = 0`;
- People burst backoff (`last_infer_us > 18000 -> 25 ms`) and warm cadence
  (`12 ms`), fast cadence `2 ms`;
- all inherited Bird, Animal, Gear 2 and Hook #4/#7/#8/#9 checks pass.

## QEMU Part C (native Linux ext4)

Command (WSL `z8build`, ext4 `/tmp`):

```
python3 r20_clean_partC_release_wsl.py \
  --out /tmp/rel0463_p1_partC_out \
  --card /tmp/rel0463_p1_partC_card.raw \
  --fresh-card --seconds 35 \
  --json r20_clean_partC_card.json
```

Result: **58/58 PASS**, `fsck_exit == 0`, 3-core SMP
(`smp_three_core`), `slim_alive_cpu1`, `veto_alive_cpu2`,
`p0_warm_false == 0`, `p0_dup_spawn == 0`, `p0_l2_buf_ptr_zero`,
`p0_b2_file_ptr_zero`, and the only added card file is `Z8BRPPL.BIN`.

Screenshots (valid 1024x682 PNGs converted from `current.ppm` /
`final.ppm`):

- `C:\Users\chyfa\.gemini\antigravity\brain\e83fa39a-f437-45a1-82e2-a1cdff079139\rel0463_p1_liveview.png`
- `C:\Users\chyfa\.gemini\antigravity\brain\e83fa39a-f437-45a1-82e2-a1cdff079139\rel0463_p1_final.png`

## Safety invariants

- First 128 KiB only: probe `129,608 B <= 131,072 B`; second 128 KiB has
  `0` bytes written; cave tail after the probe is zero.
- `at s1e1r = 0`, `par_el1 = 0`.
- Non-worker SIMD/FP = 0; NEON only in `z8ai_infer_neon.o`.
- `sdiv/udiv = 0` in `z8_probe_r19.o` and `z8_probe_r20.o`.
- No writable `.data` / `.bss`; control struct exactly `0x2000`.
- `boot_edits == 0`; exactly 9 distinct hook trampolines.
- Legacy card strings/logs = 0; only `Z8BRPPL.BIN` is written.
- `e:\3059\Z_8_0311.bin`, `/root/z8-work/main-stock.bin`, earlier
  `rel_*` trees and every pre-existing `dist-*` directory were only read.

## Changed paths

Modified firmware/test/build:

- `src/z8_probe_b2p.c`, `src/z8_probe_b2p.h`
- `src/z8_probe.c`, `src/z8_probe.h`
- `src/z8_probe_ppl.c`, `src/z8_probe_ppl.h`
- `src/test_z8_probe_host.c`, `src/test_z8_probe_r20.c`
- `r20_clean_partB_el1_stub.c`, `r20_clean_partB_el1_wsl_direct.py`
- `pack_r20_clean.py`, `verify_r20_clean_fw.py`,
  `r20_clean_final_checks.py`
- `r20_clean_build.sh` (names only), `r20_clean_partB_build_mock.sh`
- generated outputs: `r20_clean_partB_el1.json`,
  `r20_clean_partC_card.json`, `stage_rel0463_p1_verify.json`,
  `stage_rel0463_p1_final_checks.json`

New:

- `selftrain/rel_0463_p1/` (clean clone)
- `dist-probe-0463-p1/` (all files)
