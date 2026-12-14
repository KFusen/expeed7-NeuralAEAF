# 04.54.01 Clean Isolated R20 Release — build report

Status: **PASS**. Packed image:
`../../dist-release-0454-r1/Z_8_0454.bin`.

No screenshot or visual inspection was performed in this workspace;
Antigravity performs its own source/ASM/SHA-256 audit and live QEMU visual
check on completion.

The source tree is a clean clone of the real-Z8-verified **04.53.01**
base (`../z8_probe/stage_rel0453_r1/`, read-only) into new directories only:

```text
./stage_r20_clean/
./build_r20_clean/
../../dist-release-0454-r1/
```

Nothing under `../z8_probe/`, `../../dist-release-0453*`,
`../../dist-diag-0453-r2/`, `../../dist-release-0454/`,
`e:\3059\Z_8_0311.bin` or `/root/z8-work/main-stock.bin` was modified.
`../z8_probe/stage_r20/` was read only as reference for R20 constants and
thresholds; none of its unsafe P0/AT/NULL/veto-race code was copied.

## 1. Artifact identity

| Item | Value |
|---|---|
| Package | `Z_8_0454.bin` |
| Package bytes | **99,051,117** |
| Package SHA-256 | `a93afc1132765b6fac85f31f1788af1c2c5c18961fd9f6f72043fbf6882854cf` |
| Identity (runtime + trailer) | `04.54.01` |
| Public display | **`C 4.54`** (`0xEB2A04 = 0x52800689`) |
| EG module | `eg2070_045401.bi` |
| EG bytes | 81,807,711 |
| EG SHA-256 | `366524d5d76c6d87855295fb3d09ac82178c87363a4b304178133d8cfd798e21` |
| Probe bytes | **130,280** (`<= 131,072`) |
| Probe SHA-256 | `21164cce7fb5da856ce2129e13b1c4a4a542bb74e66e8cfaf16413ddd19af301` |
| First-cave spare | **792 B** |
| Second 128 KiB `0x40BC0000..0x40BE0000` | **0 B written** |
| `sizeof(z8p_control_t)` | `0x2000` |
| Writable `.data` / `.bss` | **0** |
| Boot edits | **0** |
| Hooks | **8** |
| Deterministic re-pack | byte-identical (same SHA-256) |

## 2. The four R20 features, layered cleanly

1. **All-subject `b2_vis_any()` visual sync.**
   People / Animal / Bird / Vehicle / Airplane boxes publish their centre and
   live Nikon `subject_class` (1..5) through the existing `r19.vis` seqlock.
   Hook #7 (`0x40E1F854`) 3x3 spatial depth-consistency voting and Hook #8
   (`0x40DFFC78`) `2*T` occlusion coast therefore protect every subject class.
   Every box access is zero-area guarded and uses only the proven DDR aperture
   predicate; there is **zero `AT S1E1R` / `PAR_EL1`**.
2. **Per-subject adaptive Gear 2 cap.**
   `class 1..3` (People / Animal / Bird) may use Gear 2 (`56x104`);
   `class >= 4` (Vehicle / Airplane / Train) is strictly capped at Gear 1
   (`72x104`).  The class is read from the live `r19.vis` publication.
3. **Gated `land5` `mode == 0` human-eye writeback.**
   CPU1 publishes the closer eye landmark with a 45% clamp and 150 ms
   freshness; CPU0 re-verifies the exact same gate on the live Nikon frame and
   writes only the paired `P4.cx/cy` word.  `mode == 1` (Animal) is rejected
   before any state read, so **`land5 mode1 == 0` remains an invariant**.
4. **CPU1-exclusive 1:1 `96x64` high-res small-bird rescue.**
   On a Bird NPU miss, CPU0 requests a bounded `highres_prev` window (bounded
   velocity coast) or a throttled `highres_center` scout.  CPU1 crops a 1:1
   `96x64` LiveView window (`3.2x` NPU detail), runs the embedded 2.52M Bird
   Slim, then verifies the candidate with VetoNet-64.  The whole step is gated
   by `z8p_lv_on(c)` and is a no-op in standby.

## 3. CPU1 / CPU2 isolation (the 04.54.00 real-silicon killers are gone)

- `z8p_af_r20_step()` uses **only** the CPU1-exclusive
  `Z8P_DMA_VA` (18,432 B RGB) and `Z8P_SCRATCH_VA` (48 KiB).
  VetoNet-64 runs directly on CPU1 with `scratch + 12,288` as its RGB window
  and `scratch + 12,288` as its 35,008 B inference scratch.
- It **never reads or writes** CPU2's `c->veto_rgb_ptr` or
  `c->veto_scratch_ptr`.  CPU2 (`af_veto_task`) remains the sole owner of
  those two buffers.
- A dedicated static source audit extracts the exact function body and rejects
  any `veto_rgb_ptr` / `veto_scratch_ptr` / `af.veto*` token.
- A host concurrency test runs the real `z8p_af_r20_step()` while a CPU2-like
  thread continuously verifies both CPU2-owned buffers and their pointer
  values; the test asserts zero corruption.
- All 04.53.01 P0 fixes are preserved: `ctl_init()` before the spawn CAS,
  `TCB || fresh_heartbeat` liveness, `lv_on` standby silence, `epoch` checks,
  NULL-safe `l2.buf_ptr == 0` and `b2p.file_ptr == 0`, owner-tagged
  `b2p.lock`, `seq` window `0..6`, zero-area guards, zero extra Pool-0 heap.

## 4. Verification gates

| Gate | Result | Evidence |
|---|---|---|
| Host ASan+UBSan core | **1000 / 1000 PASS** | `build_r20_clean/host_test.log` |
| Host ASan+UBSan AF + L2 | **1038 / 1038 PASS** | `build_r20_clean/af_test.log` |
| Dedicated P0 suite (LSan) | **143 / 143 PASS** | `build_r20_clean/p0_test.log` |
| Dedicated R20 suite (LSan) | **53,479 checks, 0 failures** | `build_r20_clean/r20_test.log` |
| Release no-card-log host | **98 / 98 + 231 / 231 PASS** | `rel_host_test.log`, `rel_af_test.log` |
| Host NEON parity | `max_abs_diff=0`, Slim CRC `0x084F2EA9` | `neon_host_test.log` |
| aarch64 real NEON parity | `max_abs_diff=0`, Slim CRC `0x084F2EA9` | `neon_a64_test.log` |
| CPU1/CPU2 static isolation | **PASS**, no forbidden token | `build_r20_clean/r20_static_isolation.json` |
| Strict ASM audit | **PASS**: 0 AT, 0 PAR, 0 non-worker SIMD/FP, 0 worker FP/`sdot`/`udot`/MMIO, 0 `sdiv`/`udiv` in `z8_probe_r19.o` **and** `z8_probe_r20.o` | `stage_r20_clean_asm_audit.json` |
| Link audit | **PASS**: 130,280 B, 792 B spare, second cave 0, control `0x2000`, no writable data/bss | `stage_r20_clean_link_audit.json` |
| Pack | **PASS**, 8 hooks, contract PASS | `build_r20_clean/pack.log` |
| Independent verify | **137 / 137 PASS** (03.11, 04.52.rJ, 04.53.00, 04.53.01, 04.53.02, 04.54.00 in-place compatibility) | `stage_r20_clean_verify.json` |
| QEMU Part B EL1 | **166 / 166 PASS** (real linked code) | `r20_clean_partB_el1.json` |
| QEMU Part C full RTOS (35 s) | **55 / 55 PASS** | `r20_clean_partC_card.json` |
| Final checks | **76 / 76 PASS, 0 failed** | `stage_r20_clean_final_checks.json` |

### Part B specifics

Built from the release source with `-DZ8P_L2_MOCK_DDR`,
`-DZ8P_L2_FULL_TELEMETRY`, `-DZ8P_RELEASE_NO_CARD_LOGS=1` and
`-DZ8P_PARTB_NO_REID=1`; mock probe 125,891 B.  All eight hook trampolines
execute at their real sites, including Hook #7 rank/override and Hook #8
hold/release.  The page table contains an **explicit all-invalid L2 table for
`0x0..0x3FFFFFFF`**; the final deliberate read at `0x90` records
`FAR=0x90`, `ESR=0x96000006` (synchronous Data Abort, same EL), and the runner
accepts only that expected trap.  All four R20 features execute on real EL1:
`r20_map_preview`, 1:1 geometry, strict gates, all-subject `vis_any`,
class-capped Gear 2, land5 P4 write, highres track/synth and the real CPU1
request consumer.  Card creates/writes/removes are **0**.

### Part C specifics

`--seconds 35` (below the 52 s unmodeled lab quirk), fresh 8 GiB FAT32 card,
3-core SMP.  0 exceptions, `fsck_exit == 0`.  The whole card contains stock
Nikon content only and scans **zero `Z8BR` files / zero `Z8BR` bytes**.
Live control page: `p0_warm_false=0`, `p0_dup_spawn=0`,
`p0_spawn_guard=0`, `p0_veto_guard=0`, `l2_buf_ptr=0x0`,
`b2_file_ptr=0x0`, `slim_task_id=304`, `veto_task_id=305`, both
heartbeats alive, `slim_cpu=1`, `veto_cpu=2`, `l2_max_gear=2`.

## 5. Deliverables

```text
../../dist-release-0454-r1/
  Z_8_0454.bin
  SHA256SUMS.txt
  MANIFEST.json
  packer_audit.json
  RELEASE_NOTES.md

./stage_r20_clean/
  r20_clean_build_report.md
  stage_r20_clean_final_checks.json
  stage_r20_clean_verify.json
  r20_clean_partB_el1.json
  r20_clean_partC_card.json
```

## 6. Reproduce

```bash
# full release build: host suites + P0 + R20 + audits + pack + verify
bash stage_r20_clean/r20_clean_build.sh

# Part B EL1 (release mock)
bash stage_r20_clean/r20_clean_partB_build_mock.sh
python3 stage_r20_clean/r20_clean_partB_el1_wsl_direct.py \
  --out build_r20_clean/partB_out \
  --json stage_r20_clean/r20_clean_partB_el1.json

# Part C full RTOS (release: zero card files)
python3 stage_r20_clean/r20_clean_partC_release_wsl.py \
  --card /root/z8-work/partC_r20_clean.raw --fresh-card --seconds 35 \
  --out /tmp/rel0454_r1_pc \
  --json stage_r20_clean/r20_clean_partC_card.json

# final independent checks
python3 stage_r20_clean/r20_clean_final_checks.py
```
