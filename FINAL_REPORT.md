# Nikon Z8 04.62.00 probe-verified build — final report

Date: 2026-12-13
Workspace: `C:\Users\chyfa\.gemini\antigravity\scratch\z8-311-expeed7-models`
Working tree: `selftrain/rel_0462_p1/` (clean clone of `selftrain/rel_0459_p1/`)
Deliverable: `dist-probe-0462-p1/Z_8_0462.bin`

## Deliverable

| item | value |
|---|---|
| package path | `dist-probe-0462-p1/Z_8_0462.bin` |
| bytes | **99,051,117** |
| SHA-256 | `897f709fe0e09e7055476af0410563fe83fe61836ff801b1ec1d4583a0a2966b` |
| identity (runtime + trailer) | `04.62.00` |
| EG module | `eg2070_046200.bi`, 81,807,711 B |
| UI display | `C 4.62` (public words `04.62`, word `0xEB2A04 = 0x52800649` = `mov w9, #0x32`) |
| `boot_edits` | **0** |
| hooks | exactly **9** (same sites as 04.59.00) |
| `sizeof(z8p_control_t)` | **0x2000** exact (8,192 B) |
| writable `.data` / `.bss` | **0** |
| Z8BRPPL fw tag | `"04.62.00"` (4,096 B, magic `Z8PPL001`, CRC32 valid) |

Support files: `MANIFEST.json`, `packer_audit.json`, `RELEASE_NOTES.md`,
`SHA256SUMS.txt`.

## Cave usage (first 128 KiB only)

| item | value |
|---|---|
| probe load VA | `0x40BA0000` |
| probe bytes | **130,888** (`0x1FF48`) |
| probe end VA | `0x40BBFF48` |
| first-cave limit | 131,072 B (`0x40BC0000`) |
| spare | **184 B** (`0xB8`) |
| second cave `0x40BC0000..0x40BE0000` | **0 B written** |
| cave tail after the probe | all zero |
| linked instructions | 15,041 |
| probe SHA-256 | `1130e1be0b9930a371aaad7bbd4b89e81db7899c6fe67372cb12522206a443a3` |

The 04.59 release had 232 B spare; the four 04.62 fixes added diagnostics and
geometry, so the release `z8_probe_b2p.c` is compiled with the same
`-fno-tree-forwprop` plus `-fno-ipa-modref` (a pure optimisation switch; no
semantic change) to keep the image inside the hard 128 KiB cap.  The final
image still has 184 B of head-room and the second cave is untouched.

## The four fixes

### 1. BUG #1 — 8× land5 preview/full-sensor scale bug

`z8_probe_r20.c` / `z8_probe_b2p.c`:

- `z8p_r20_l5_eye(qx,qy,x0,y0,rw,rh)` now treats `(x0,y0,rw,rh)` as the
  **1024×680 preview crop** actually fed to the 48×48 sampler and returns a
  **8256×5504 full-sensor** coordinate:
  - `px_q8 = (x0 << 8) + ((((uint64_t)qx * rw) >> 8) * 43691 >> 17)`
    (exact `qx*rw/768` in Q8; `py_q8` identical with `qy/rh`);
  - `x = (px_q8 * 129 + 2048) >> 12` (`8256/(1024*256) = 129/4096` exact);
  - `y = (py_q8 * 33154 + 524288) >> 20`
    (`5504/(680*256) = 0.031617647`, `33154/1048576`, error < 0.1 px);
  - rejects `qx/qy > 48*4096`, `rw/rh == 0`, `x0+rw > 1024`,
    `y0+rh > 680`, `x >= 8256`, `y >= 5504`.
  - Verified example: `x0=400, rw=100, qx=24*4096` → `ex = 3628`
    (the old code returned preview-space `450`); `y0=300, rh=100` →
    `ey = 2833`.
- `z8p_b2_test_land5_target()` now compares the clamped eye against the
  **full-sensor** crop:
  `fx0 = (x0*129)>>4`,
  `fx1 = ((x0+rw)*129 + 15)>>4`,
  `fy0 = (y0*33154)>>12`,
  `fy1 = ((y0+rh)*33154 + 4095)>>12`,
  accepted with one unsigned range test per axis.  The old code compared
  full-sensor P4 centres (~4000) with preview-space `x0+rw` (~500), which is
  why 100% of the user's 84 real runs failed (`refine_pub == 0`).

### 2. BUG #2 — real Z8 People arrive as `mode == 1, cls == 1`

`z8_probe_b2p.c` / `z8_probe.c`:

- `z8p_b2_people_tap()` runs `z8p_b2_land5_apply()` for
  `mode == 0 || mode == 1`; the callee rejects everything except class 1.
- `b2_people_snap_latch()` uses the People part reader for
  `mode == 0 || cls == 1`; `mode == 1, cls == 2` (Full-Area Animal) keeps the
  flag==0-only std reader.
- `b2_people_task_impl()` skips a mode-1 pick only when `cls != 1`; when
  `pick == 1 && cls == 1` it runs the **identical** crop/inference/store/publish
  pipeline as mode 0.
- `b2_land5_publish()` and `z8p_b2_land5_apply()` accept
  `(mode == 0 || mode == 1) && cls == 1` and reject `cls != 1` immediately, so
  `mode == 1, cls == 2` can never run or apply land5.
- `z8p_slim_task()` warm-sleep checks the newer of `people_snap[0].cv` and
  `people_snap[1].cv` when snap[1] is class 1, within the same 250 ms window
  (if either is inside the window the newer one is too).

### 3. BUG #3 — real People slot semantics, score and size gates

`z8_probe_b2p.c`:

- `b2_ppl_anchor()` and `b2_face_box()` People order is now
  **P0 head/face → P1 body/torso → P3 eye fallback** (P0 = 384..1158 px,
  P1 = 984..3282 px, P3 = 66..276 px on the real captures).
- `REFINE_P4` uses `eff_score = max(rec+0x1C, P4.score) >= 150`, so the real
  `3a6ec1c4.bin s=4` shape (`rec.sc = 1`, `P4.sc = 871`, `P0.fl = 512`,
  `P0 = 882×750`) publishes and applies.  The same effective-score gate is
  used by the CPU0 `Path A` apply.
- The preview face-size band is relaxed from `6..160` to **`6..512`**, so
  close-up portraits and P1 bodies (e.g. `P1 = 1716×2232` → preview 213;
  `1733×2232` → exactly 215) are accepted.
- `SYNTH_P4` runs whenever P4 is absent/inactive (regardless of P3), anchors
  on P0/P1/P3 in that order, and writes the synthesized P4 at the
  full-sensor eye inside the P1 upper-torso region.  The proven anti-bark
  gate (`gy >= 180 && 4*gy >= 3*gx`) is unchanged.

### 4. BUG #4 — diagnostic completeness

`z8_probe_b2p.c` / `z8_probe_ppl.c` / `z8_probe_ppl.h`:

- `b2_land5_publish()` now has one shared fail tail: every People early
  rejection records `b2_ppl_note_part()` plus one `Z8P_PPL_B_FAIL` trace slot,
  so `land5_runs > 0 && trace_slots == 0` is impossible for a real People
  frame.  Emitted `action` codes:
  - `1` P1_tree_peek, `2` synth_publish, `3` refine_publish,
    `4` synth_apply, `5` refine_apply, `6` vis_gate_fail,
    `7` stale_drop, `8` drift_drop;
  - **`11` early_gate_fail** (mode/type/cls/valid and effective-score low),
    **`13` target_fail** (land5 target/crop/eye conversion),
    **`14` anchor_fail** (no P0/P1/P3);
  - `12` (`score_low`) remains reserved in the parser; 04.62 folds the score
    rejection into `11` to save cave bytes.
- `z8p_ppl_people()` counts `mode == 1 && cls == 1` in the previously reserved
  u32 at **`0x01C`** (`mode1_ppl_calls`).  The file stays exactly **4,096 B**
  and every 04.59 offset remains valid.
- `selftrain/rel_0462_p1/parse_z8brppl.py` prints `mode1_ppl` and decodes
  actions 11–14; `0x01C` is documented as `mode1_ppl_calls`.

## `Z8BRPPL.BIN` schema delta vs 04.59

The 4,096 B layout is unchanged except the meaning of the retired reserved
word:

| off | 04.59 | 04.62 |
|---:|---|---|
| `0x010` | `"04.59.00"` | `"04.62.00"` |
| `0x01C` | reserved = 0 | **mode1_ppl_calls** |
| ring `0x100..0xFB0` | 24 × 156 B, 3 buckets | same; new actions 11/13/14 |

Part C synthetic `Z8BRPPL.BIN` (4,096 B) parses with `header_ok=True`,
`crc32_ok=True`, `fw=04.62.00`, `writes=2`, `people=3`, `cls=[3,0,0,0,0,0]`,
`trace_slots=0` (the synthetic Part C feed is class 3, not People, so land5
does not run there — same as 04.59).  A CRC-correct copy with `0x01C = 7`
parses as `mode1_ppl=7`, proving the new field/parser path.

## Verification

| suite | result |
|---|---|
| full clean build through compile/link/audits/host suites | PASS |
| host ASan/UBSan core | **1128/1128** |
| host ASan/UBSan AF + L2 | **1038/1038** |
| host ASan/UBSan/LSan P0 | **143/143** |
| host ASan/UBSan/LSan R20 | **53667/53667** |
| host ASan/UBSan/LSan R22 reversal | **119/119** |
| release host (no card logs) | **216/216** |
| release AF | **231/231** |
| NEON host parity | 18 tiles, `max_abs_diff=0`, PASS |
| aarch64 real-NEON parity | 18 tiles, `max_abs_diff=0`, PASS |
| ASM strict audit | PASS, 15,041 insns, 0 AT/PAR, 0 non-worker SIMD/FP, NEON only in the worker (1,802 insns, 0 FP, 0 sdot/udot) |
| link/cave audit | PASS, 130,888 B, 184 B spare, 0 B second cave, no `.data`/`.bss`, 9 distinct trampolines |
| independent firmware verifier | **153/153** |
| QEMU Part B EL1 | **227/227** (+10 new 04.62 checks) |
| QEMU Part C 35 s full RTOS | **58/58** |
| final independent checks | **83/83** |
| `parse_z8brppl.py` on Part C file | exit 0, header/CRC OK |

New host checks prove every requested item:

- `BUG1` exact `1024×680` preview → `8256×5504` conversion
  (`x0=400, rw=100, qx=24*4096 → 3628`; 48-point grid vs an independent
  double-precision reference within ±1 px; out-of-grid rejects);
- `REFINE_P4` on the real-Z8 s=4 shape (`mode 0/1, cls 1, rec.sc 1,
  P4.sc 871, P0.fl 512, P0 882×750`) publishes and applies;
- `P1 = 1716×2232` (preview 213) and the `fpw = 215` boundary
  (`1733×2232`) pass the relaxed `6..512` band;
- `SYNTH_P4` on the s=6 shape (`mode 1, cls 1, rec.sc 1, P1 1716×2232,
  P1.sc 806`) publishes and applies a full-sensor P4 inside the P1
  upper-torso region (`ew = aw/8 = 214`);
- `mode == 1, cls == 2` (Animal) still has **0** land5 runs and **0** applies;
- P0 head (882×750) is preferred over the active P3 eye (84×84) both as the
  land5 crop input (`land5` record face = P0) and as the SYNTH anchor;
- early rejection writes one trace slot (`action 11`) and the
  `mode1_ppl_calls` counter increments only for mode 1 / class 1.

The 10 new Part B EL1 checks are:
`r460_l5_scale_exact`, `r460_refine_p4_real_shape`, `r460_refine_p4_mode1`,
`r460_p1_preview_width_215`, `r460_synth_p4_p1_body`,
`r460_mode1_people_land5`, `r460_mode1_animal_untouched`,
`r460_p0_over_p3_crop`, `r460_early_trace_slot`,
`r460_mode1_ppl_counter`.

## QEMU Part C (native Linux ext4)

Command (WSL `z8build`, ext4 `/tmp`):

```
python3 r20_clean_partC_release_wsl.py \
  --out /tmp/rel0462_p1_partC_out \
  --card /tmp/rel0462_p1_partC_card.raw \
  --fresh-card --seconds 35 \
  --json r20_clean_partC_card.json
```

Result: **58/58 PASS**, `fsck_exit == 0`, 3-core SMP
(`smp_three_core`), `slim_alive_cpu1`, `veto_alive_cpu2`,
`p0_warm_false == 0`, `p0_dup_spawn == 0`, `p0_l2_buf_ptr_zero`,
`p0_b2_file_ptr_zero`, L2 count 16 / Gear-2 live, and the only added card
file is `Z8BRPPL.BIN` (4,096 B, magic/CRC validated).  No legacy `Z8BR*`
telemetry file exists.

Screenshots copied:

- `C:\Users\chyfa\.gemini\antigravity\brain\e83fa39a-f437-45a1-82e2-a1cdff079139\rel0462_p1_liveview.png`
- `C:\Users\chyfa\.gemini\antigravity\brain\e83fa39a-f437-45a1-82e2-a1cdff079139\rel0462_p1_final.png`

Both are valid 1024×682 PNGs converted from the Part C `current.ppm` /
`final.ppm` dumps.

## Safety invariants

- First 128 KiB only: probe `130,888 B <= 131,072 B`; second 128 KiB
  `0x40BC0000..0x40BE0000` has `0` bytes written; cave tail after the probe is
  zero.
- `at s1e1r = 0`, `par_el1 = 0`.
- Non-worker SIMD/FP = 0; NEON only in `z8ai_infer_neon.o`.
- MMIO/PMU = 0; no hook reaches `z8ai_*`.
- `sdiv/udiv = 0` in `z8_probe_r19.o` and `z8_probe_r20.o`.
- No writable `.data` / `.bss`; control struct exactly `0x2000`.
- CPU1/CPU2 pointer isolation PASS.
- Legacy card strings/logs = 0; only the dedicated `Z8BRPPL.BIN` writer is
  allowed in the probe image.
- Part C card: `fsck.fat -n` exit 0, only `Z8BRPPL.BIN` added, no orphaned
  legacy telemetry bytes.

## Isolation

All source/build/test work is under `selftrain/rel_0462_p1/`.  The only writes
outside that tree are the deliverable `dist-probe-0462-p1/` (created new) and
the two requested PNG paths.  `e:\3059\Z_8_0311.bin`,
`selftrain/rel_0459_p1/`, `selftrain/rel_0458_r1/`,
`selftrain/rel_0456_r1/` and every pre-existing `dist-*` directory were only
read.

## Changed paths

Modified (firmware/test/build):

- `src/z8_probe_r20.c`, `src/z8_probe_r20.h`
- `src/z8_probe_b2p.c`, `src/z8_probe_b2p.h`
- `src/z8_probe.c`, `src/z8_probe_ppl.c`, `src/z8_probe_ppl.h`
- `src/test_z8_probe_r20.c`, `src/test_z8_probe_host.c`
- `r20_clean_partB_el1_stub.c`, `r20_clean_partB_el1_wsl_direct.py`
- `r20_clean_build.sh`, `r20_clean_partB_build_mock.sh`
- `pack_r20_clean.py`, `verify_r20_clean_fw.py`,
  `r20_clean_final_checks.py`
- `parse_z8brppl.py`, `FINAL_REPORT.md`

New:

- `dist-probe-0462-p1/` (all files)
- `selftrain/rel_0462_p1/` working tree (clean clone, plus the small
  `_run_*` / `_collect_report*` helper scripts used to drive the WSL build,
  Part B/C runners and this report)
