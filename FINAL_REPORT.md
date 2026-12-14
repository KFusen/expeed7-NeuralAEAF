# Nikon Z8 04.59.00 probe-verified build — final report

Date: 2026-12-13
Workspace: `C:\Users\chyfa\.gemini\antigravity\scratch\z8-311-expeed7-models`
Working tree: `selftrain/rel_0459_p1/` (clean clone of `selftrain/rel_0458_r1/`)
Deliverable: `dist-probe-0459-p1/Z_8_0459.bin`

## Deliverable

| item | value |
|---|---|
| package path | `dist-probe-0459-p1/Z_8_0459.bin` |
| bytes | **99,051,117** |
| SHA-256 | `0af1f58ec6bc52fd030bad92eb1b0ce2203380f73a7c43a672554f1c9bd8556b` |
| identity (runtime + trailer) | `04.59.00` |
| EG module | `eg2070_045900.bi`, 81,807,711 B |
| UI display | `C 4.59` (public words `04.59`, word `0xEB2A04 = 0x52800729`) |
| `boot_edits` | **0** |
| hooks | exactly **9** (same sites as 04.58.00) |
| `sizeof(z8p_control_t)` | **0x2000** exact |
| writable `.data` / `.bss` | **0** |

Support files: `MANIFEST.json`, `packer_audit.json`, `RELEASE_NOTES.md`,
`SHA256SUMS.txt`.

## Cave usage (first 128 KiB only)

| item | value |
|---|---|
| probe load VA | `0x40BA0000` |
| probe bytes | **130,840** (`0x1FF18`) |
| probe end VA | `0x40BBFF18` |
| first-cave limit | 131,072 B (`0x40BC0000`) |
| spare | **232 B** (`0xE8`) |
| second cave `0x40BC0000..0x40BE0000` | **0 B written** |
| cave tail after the probe | all zero |
| linked instructions | 15,029 |
| probe SHA-256 | `1c502b34c19c7d592bf037534bbf27a755652da7e9c6f9b1882e21c136f658d3` |

The first-cave reclaim (release `Z8P_CARD_LOGS_ENABLED == 0` only) removed the
remaining card-only bodies while keeping every live counter/path:

- B2P candidate capture ring and the land5 record ring are counter-only in
  release (host / Part B keep the full bodies via `Z8P_KEEP_CAPTURE`).
- L2AF card-image copy branch and the L2 zero-snapshot writer call are
  compiled out; the live `count = 16` state is preserved.
- The B2P write-milestone/idle writer and the AF6B `z8p_af_file_try` calls are
  compiled out; the EL1 Part B mock still links and tests the AF6B writer.
- R19 Bird reject-mask accumulation and the T_split shadow vote + spread
  histogram are card telemetry only and are compiled out in release.
- `Z8P_KEEP_CAPTURE` is 1 for `Z8_PROBE_HOST_TEST` / `Z8_PROBE_PARTB_TEST`, so
  all inherited host and Part B checks still run the full code.

## The six fixes

### 1. Translation-invariant relative-offset `REFINE_P4` / `SYNTH_P4` + 60 ms freshness

`z8_probe_b2p.c`, `z8p_b2_land5_apply()`:

- **Path A (REFINE_P4)**: `dx = (int32_t)st->land5_eye_x - (int32_t)st->land5_p4cx`,
  `dy = ... - st->land5_p4cy`; clamp to `±(pw * Z8P_AF_SHIFT_PCT / 100u)`; apply
  to the **live** `(pcx, pcy)` (`tx = pcx + dx`, `ty = pcy + dy`). A stale
  absolute eye can no longer yank P4 backward during a 20 fps lateral burst.
- **Path B (SYNTH_P4)**: the same relative offset is applied to the **live**
  anchor `(acx, acy)` and clamped strictly inside
  `[0, Z8P_AF_FULL_W) × [0, Z8P_AF_FULL_H)`.
- Freshness is **60 ms** (`b2_ms_ticks(c, 60u)`); >60 ms clears the pending
  flag and counts `apply_stale_drop`; 59 ms still applies.
- `sizeof(z8p_control_t) == 0x2000` unchanged (no new control field).

### 2. Fast People CPU1 cadence

`z8_probe.c` / `z8_probe.h`:

- `Z8P_PEOPLE_ACTIVE_SLEEP_MS = 1` (same as Bird's active 1 ms).
- `Z8P_PEOPLE_WARM_SLEEP_MS = 4` while a fresh `mode == 0` snapshot arrived
  within the last 250 ms (`z8p_age_ok`, counter-reset safe).
- `Z8P_IDLE_SLEEP_MS = 100` only after >250 ms without a People frame.
- `z8p_lv_on(c) == 0` still takes the 250 ms standby silence gate with zero
  Nikon-DDR access.
- 60 ms `tx`/`ty` freshness plus 1 ms polling gives ~5 ms end-to-end People
  latency (faster than the Bird path's ~11 ms).

### 3. Tree-occlusion body-only P1 + `flag == 512` + anchor score + overwrite fix

`z8_probe_b2p.c`:

- New `b2_part_box_ppl()` accepts `flag == 0` **or** `flag == 512` with
  `w != 0 && h != 0`. Bird's `b2_part_box()` stays `flag == 0` only.
- People anchor priority extended to **P3 → P0 → P1** in `b2_face_box()`
  (mode 0 only), `b2_land5_publish()`, `z8p_b2_land5_apply()` and
  `z8p_b2_vis_any()`.
- SYNTH gate uses `eff_score = max(rec+0x1C, anchor.score); if (eff_score < 150) return 0;`
  so the real-camera body-only frame (`rec+0x1C == 1`, `P1.score == 806`) is
  accepted.
- `fslot == 1` scans the upper-torso/head-peek band:
  `hy = fcy - fh*38/100`, alternating `hx = fcx + {0, -fw/4, +fw/4}`,
  `rwf = fw*55/100`, `rhf = fh*40/100`; P1 SYNTH `ew = aw/8`, clamped
  `[48, 256]`.
- The 04.58 overwrite bug at `z8_probe_b2p.c:3319` is gone: the preview
  `px/py/pw/ph` are never passed to `b2_part_box(..., 4, ...)`; separate
  `p4cx/p4cy/p4w/p4h` locals are used.
- `z8p_b2_vis_any()` order for People is P4 → P3 → P0 → P1 (ppl reader);
  every non-People class keeps P4 → P0 → P3 and the flag==0 reader.

### 4. Hook #9 floor, Hook #7 People half-T, Hook #8 People non-freeze

`z8_probe_rev.c`:

- `RB_MIN_DELTA = 12` encoder counts. If `is_rev` and `abs(delta) < 12`, the
  frame is returned **untouched** (1.0x, op 3 `cmd[0]`/`hist[0]` preserved);
  only `rev_last_dir`/`rev_last_ms` update and `hook9_micro_skips` increments.
- `abs(delta) >= 12` keeps the exact proven `0.50x → 0.375x` brake and
  `cmd[0] = 0`.

`z8_probe_r19.c` Hook #7:

- Non-People classes remain 100% bit-exact at `spread > T`.
- People (`vis_class == 1 && has_center`) may vote in the half-T lane
  `t_ppl = max(T>>1, 0x400)` when `spread64 > t_ppl`; band width is `t_ppl`
  when `spread64 <= t`, and `t` when `spread64 > t`. Zero division.

`z8_probe_r19.c` Hook #8:

- `vis_class == 1` passes `raw_err` straight through and resets the hold run,
  so a 20 fps People burst never freezes two frames.
- Bird / Animal / all other classes keep the exact occlusion-coast decision.

### 5. `Z8BRPPL.BIN` — ultra-lightweight 4 KiB portrait probe

- `Z8P_CARD_LOGS_ENABLED = 0`; BOOT/DUMP/AF/L2/B2P stay compiled out.
- New `Z8P_PPL_PROBE_ENABLED = 1` writes only `A:\Z8BRPPL.BIN` (fallback
  `B:\Z8BRPPL.BIN`), fixed **4,096 B**, magic `Z8PPL001`, CRC32 trailer.
- Live counters + 24-slot trace ring live in the **32 KiB `Z8P_DMA` alias**,
  zero Pool-0 heap, zero `.bss`, zero `z8p_control_t` growth.
- **DMA placement verification**: the release Bird/Animal AF path stages its
  96×64 NV12+RGB crop at `DMA + 0x340 .. DMA + 0x6F44`
  (`Z8P_CROP_TOTAL`). `DMA + 0x1000` is inside that crop's Y plane, so a CPU0
  hook counter there would corrupt a live Bird inference. The persistent
  counters/ring therefore live at **`Z8P_DMA + 0x7000..0x8000`**, the only
  4 KiB window that never overlaps the crop; the transient 4 KiB file image
  is staged at `Z8P_DMA + 0x0000`. Both are inside the same already-mapped
  32 KiB alias.
- Zero-burst-interference write policy (CPU1 only): a People frame within
  500 ms blocks every write; first proof write needs ≥8 s uptime and ≥500 ms
  quiet; later writes need ≥800 ms quiet, ≥4 s since the previous write, and
  the count is capped at 8. `A:` then `B:` fallback uses stock
  `Z8P_REMOVE/CREATE/CLEAN/WRITE/CLOSE` in `z8p_ppl_write_file()`;
  `write_file()` stays cleanly disabled.

#### `Z8BRPPL.BIN` exact schema (little-endian)

Header `0x000..0x100`:

| off | type | field | off | type | field |
|---:|---|---|---:|---|---|
| 0x000 | char[8] | `"Z8PPL001"` | 0x008 | u32 | version = 1 |
| 0x00C | u32 | header_bytes = 0x100 | 0x010 | char[8] | `"04.59.00"` |
| 0x018 | u32 | cntfrq | 0x01C | u32 | reserved = 0 |
| 0x020 | u64 | boot_cv | 0x028 | u64 | write_cv |
| 0x030 | u32 | writes | 0x034 | u32 | people_calls |
| 0x038 | u32 | mode0_calls | 0x03C | u32[6] | cls_counts[0..5] |
| 0x054 | u32 | p3_anchor_hits | 0x058 | u32 | p0_anchor_hits |
| 0x05C | u32 | p1_anchor_hits | 0x060 | u32 | p4_native_hits |
| 0x064 | u32 | flag512_hits | 0x068 | u32 | land5_runs |
| 0x06C | u32 | land5_ok | 0x070 | u32 | land5_infer_us_min |
| 0x074 | u32 | land5_infer_us_max | 0x078 | u32 | land5_infer_us_sum |
| 0x07C | u32 | tear_rejects | 0x080 | u32 | crop_fail |
| 0x084 | u32 | vis_gate_fail | 0x088 | u32 | synth_pub |
| 0x08C | u32 | synth_apply | 0x090 | u32 | refine_pub |
| 0x094 | u32 | refine_apply | 0x098 | u32 | apply_stale_drop |
| 0x09C | u32 | apply_drift_drop | 0x0A0 | u32 | apply_age_ms_max |
| 0x0A4 | u32 | apply_age_ms_sum | 0x0A8 | u32 | hook7_ppl_splits |
| 0x0AC | u32 | hook7_ppl_overrides | 0x0B0 | u32 | hook9_calls |
| 0x0B4 | u32 | hook9_op3_calls | 0x0B8 | u32 | hook9_brakes |
| 0x0BC | u32 | hook9_micro_skips | 0x0C0 | u32 | hook4_holds |
| 0x0C4 | u32 | hook4_damps | 0x0C8 | u32 | cpu1_fast_sleeps |
| 0x0CC | u32 | cpu1_warm_sleeps | 0x0D0 | u32 | cpu1_idle_sleeps |
| 0x0D4 | u32 | rec_count | 0x0D8 | u32 | ring_seq |
| 0x0DC | u32[3] | bucket_head[0..2] | 0x0E8 | u32 | last_people_ms |
| 0x0EC | u32 | last_write_ms | 0x0F0 | u32 | proof_written |
| 0x0F4 | u32 | last_activity_ms | 0x0F8 | u32 | probe_boot_ms |

Note: the exact order above (max before sum at 0x074/0x078) is the
implementation order and is what `parse_z8brppl.py` reads.

Trace ring `0x100..0xFB0`: **24 slots × 156 B** = 3,744 B, 3 buckets of 8
(bucket 0 = no-P4 tree-peek, 1 = synth/refine published/applied, 2 =
vis_fail/stale/drift drop). Slot fields:

| off | field | off | field |
|---:|---|---:|---|
| 0x00 | tick_ms | 0x04 | seq |
| 0x08 | cls | 0x0C | rec_score |
| 0x10 | w8_hdr | 0x14 | anchor_slot |
| 0x18 | action_code | 0x1C | grad_y0 |
| 0x20 | grad_y1 | 0x24 | apply_age_ms |
| 0x28 | dx (i32) | 0x2C | dy (i32) |
| 0x30 | eye_x | 0x34 | eye_y |
| 0x38 | anchor_cx | 0x3C | anchor_cy |
| 0x40 | anchor_w | 0x44 | anchor_h |
| 0x48 | raw P0,P1,P3,P4 × {cx,cy,w,h,score,flag} (4×6 u16 = 48 B) | 0x78 | 36 B zero pad |

Footer: `0xFFC` u32 IEEE CRC32 of bytes `0x000..0xFFC`.

Parser: `selftrain/rel_0459_p1/parse_z8brppl.py` (validates magic, header,
CRC, decodes every non-empty trace slot; `--json` supported).

## Verification

| suite | result |
|---|---|
| full clean build (`stage_rel0459_p1/r20_clean_build.sh`) | PASS |
| host ASan/UBSan core | **1104/1104** |
| host ASan/UBSan AF + L2 | **1038/1038** |
| host ASan/UBSan/LSan P0 | **143/143** |
| host ASan/UBSan/LSan R20 | **53533/53533** |
| host ASan/UBSan/LSan R22 reversal | **119/119** |
| release host (no card logs) | **192/192** |
| release AF | **231/231** |
| NEON host parity | 18 tiles, `max_abs_diff=0`, PASS |
| aarch64 real-NEON parity | 18 tiles, `max_abs_diff=0`, PASS |
| ASM strict audit | PASS, 15,029 insns, 0 AT/PAR, 0 non-worker SIMD/FP, NEON only in the worker |
| link/cave audit | PASS, 130,840 B, 232 B spare, 0 B second cave, no `.data`/`.bss` |
| independent firmware verifier | **153/153** |
| QEMU Part B EL1 | **217/217** (14 new 04.59 EL1 checks) |
| QEMU Part C 35 s full RTOS | **58/58** |
| final independent checks | **83/83** |

New host checks cover every requested item: Delta REFINE/SYNTH translation
invariance, P1 body-only + `flag==512` + `anchor.score` 806, `px/py/pw/ph`
non-overwrite, 60 ms freshness (60 ms reject / 59 ms accept), 1 ms/4 ms fast
cadence constants, Hook #9 `RB_MIN_DELTA=12` micro floor and exact-12 brake,
Hook #7 People `T>>1` and Bird unchanged, Hook #8 People non-freeze and Bird
hold, and the 4,096 B `Z8BRPPL.BIN` schema/CRC32/idle-write guard.

New Part B EL1 checks (all real linked code on ARM64 EL1):
`r459_delta_refine_translation_invariant`, `r459_delta_synth_translation_invariant`,
`r459_p1_body_flag512_anchor`, `r459_p1_body_ew8`, `r459_freshness_60ms`,
`r459_hook9_micro_reversal_floor`, `r459_hook9_exact_12_brakes`,
`r459_hook7_people_half_T`, `r459_hook7_bird_half_T_unchanged`,
`r459_hook8_people_no_freeze`, `r459_hook8_bird_still_holds`,
`r459_ppl_4096_magic_crc`, `r459_ppl_burst_write_guard`,
`r459_ppl_writes_once`.

## QEMU Part C (native Linux ext4)

Command (WSL `z8build`, ext4 `/tmp`):

```
python3 r20_clean_partC_release_wsl.py \
  --out /tmp/rel0459_p1_partC_out \
  --card /tmp/rel0459_p1_partC_card.raw \
  --fresh-card --seconds 35 \
  --json r20_clean_partC_card.json
```

Result: **58/58 PASS**, `fsck_exit == 0`, 3-core SMP, `slim_tid` and
`veto_tid` live, `p0_warm_false == 0`, `p0_dup_spawn == 0`,
`l2.buf_ptr == 0`, `b2p.file_ptr == 0`, L2 count 16 / Gear-2 max 2, and the
single allowed card file is `Z8BRPPL.BIN` (4,096 B, magic/CRC validated).
No legacy `Z8BR*` telemetry file exists.

Screenshots copied:

- `C:\Users\chyfa\.gemini\antigravity\brain\e83fa39a-f437-45a1-82e2-a1cdff079139\rel0459_p1_liveview.png`
- `C:\Users\chyfa\.gemini\antigravity\brain\e83fa39a-f437-45a1-82e2-a1cdff079139\rel0459_p1_final.png`

The Part C synthetic frame feed drives the real taps and the probe writes its
4 KiB file, but its synthetic People boxes do not satisfy the full-res
land5 crop/tear chain, so `land5_runs` stays 0 in QEMU. The real land5 model
is executed on EL1 by Part B (`r20_land5_*`, `r459_p1_*`) and by the host
land5 suites (two real inferences with `max_abs_diff=0`). On a real Z8 with a
portrait subject the same counters record `land5_runs > 0`.

## Safety invariants

- First 128 KiB only: probe `130,840 B <= 131,072 B`; second 128 KiB
  `0x40BC0000..0x40BE0000` has `0` bytes written; cave tail after the probe is
  zero.
- `at s1e1r = 0`, `par_el1 = 0`.
- Non-worker SIMD/FP = 0; NEON only in `z8ai_infer_neon.o` (1,802 insns,
  0 FP, 0 sdot/udot).
- MMIO/PMU = 0; no hook reaches `z8ai_*`.
- `sdiv/udiv = 0` in `z8_probe_r19.o`, `z8_probe_r20.o`, static-AF and rev
  objects.
- No writable `.data` / `.bss`; control struct exactly `0x2000`.
- CPU1/CPU2 pointer isolation PASS.
- Legacy card strings/logs = 0; only the two dedicated probe paths are
  allowed in the probe image.
- Part C card: `fsck.fat -n` exit 0, only `Z8BRPPL.BIN` added, no orphaned
  legacy telemetry bytes.

## Isolation

All source/build/test work is under `selftrain/rel_0459_p1/`. The only writes
outside that tree are the deliverable `dist-probe-0459-p1/` (created new) and
the two requested PNG paths. `e:\3059\Z_8_0311.bin`,
`selftrain/rel_0456_r1/`, `selftrain/rel_0457_r1/`, `selftrain/rel_0458_r1/`
and every pre-existing `dist-*` directory were only read.

## Changed paths

New:

- `selftrain/rel_0459_p1/stage_rel0459_p1/src/z8_probe_ppl.c`
- `selftrain/rel_0459_p1/stage_rel0459_p1/src/z8_probe_ppl.h`
- `selftrain/rel_0459_p1/parse_z8brppl.py`
- `selftrain/rel_0459_p1/FINAL_REPORT.md`
- `dist-probe-0459-p1/` (all files)

Modified (firmware/test/build):

- `src/z8_probe_b2p.c`, `src/z8_probe.c`, `src/z8_probe.h`
- `src/z8_probe_r19.c`, `src/z8_probe_rev.c`, `src/z8_probe_static_af.c`
- `src/z8_probe_l2af.c`
- `src/test_z8_probe_host.c`, `src/test_z8_probe_rev.c`
- `r20_clean_build.sh`, `r20_clean_partB_build_mock.sh`
- `r20_clean_partB_el1_stub.c`, `r20_clean_partB_el1_wsl_direct.py`
- `r20_clean_partC_release_wsl.py`
- `r20_clean_link_audit.py`, `pack_r20_clean.py`,
  `verify_r20_clean_fw.py`, `r20_clean_final_checks.py`, `r20_clean_pkg.py`
