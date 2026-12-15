/*
 * Stage 5A-1 read-only Z8 probe: ABI, alias map, boot/dump schema (v3).
 *
 * All mutable state lives in the 2 MiB identity-mapped RW alias block proven
 * by Stage 3B (0xA101C0000..0xA101E0000 is inside the same Normal-WB,
 * inner-shareable, AP=1 2 MiB block as 0xA0FFED000).
 * The linked module itself is position-dependent at 0x40BA0000 and contains
 * only read-only sections; .data and .bss must both be empty.
 *
 * Version 3 adds:
 *   - MIDR_EL1 / ID_AA64ISAR0_EL1 / ID_AA64PFR0_EL1 / SCTLR_EL1 in the boot
 *     container, so the camera run itself proves whether FEAT_DotProd is
 *     available and whether SCTLR_EL1.A is clear (the NEON kernel relies on
 *     unaligned LDR Q being legal);
 *   - one warm-up + 10 timed benchmark runs (ticks[10]) for a median;
 *   - a live bird-box capture path: the 6-slot ring is only written while
 *     the UI detection list R.count > 0, so every Z8BR_DUMP.BIN carries real
 *     non-empty boxes instead of empty R_cnt == 0 frames.
 */
#ifndef Z8_PROBE_H
#define Z8_PROBE_H

#include <stdint.h>
#include <stddef.h>

#include "z8_probe_af.h"
#include "z8_probe_l2af.h"
#include "z8_probe_b2p.h"
#include "z8_probe_r19.h"
#include "z8_probe_ppl.h"

/* ------------------------------------------------------------------ */
/* Production release: compile out every SD/CFexpress telemetry file   */
/* ------------------------------------------------------------------ */
/* Z8P_RELEASE_NO_CARD_LOGS=1 removes ONLY the card file open/write/
 * close/remove emission.  It never removes, gates or reorders any live
 * RAM state machine: z8p_control_t, z8p_l2_init/poll/adapt_poll (Gear 2),
 * the CPU1 worker loop, CPU2 VetoNet, Hook #7, Hook #8, the R8 cand26
 * rescue and R4 Sticky ReID all execute exactly as before.  The debug
 * .BIN writers (Z8BRBOT/Z8BRAF/Z8BRL2/Z8BR_B2P and any Z8BR*) still get
 * called from the worker; they return before touching the scratch buffer
 * or the FAT32 file API, so a release camera leaves ZERO files on the
 * card and never blocks on (or retries) a card write. */
#ifndef Z8P_CARD_LOGS_ENABLED
#if defined(Z8P_RELEASE_NO_CARD_LOGS) && Z8P_RELEASE_NO_CARD_LOGS
#define Z8P_CARD_LOGS_ENABLED 0
#else
#define Z8P_CARD_LOGS_ENABLED 1
#endif
#endif

/* 04.71 Pure Hardware NPU+IPU switch: when 0 in firmware builds, ALL CPU
 * neural networks (Slim 41 KB, VetoNet-64 23 KB, land5 5.9 KB) and the NEON
 * inference engine (7.2 KB) are compiled out completely, CPU2 Z8BRveto is
 * never spawned, and 100% of People/Bird recognition runs on hardware IPU +
 * hardware NeuPro-S (0x1F / 0x20) Skeleton-Master.  Host suites keep 1. */
#ifndef Z8P_CPU_AI_ENABLED
#define Z8P_CPU_AI_ENABLED 1
#endif

/* ------------------------------------------------------------------ */
/* Stage 6G-b6 cross-core timestamp ordering                           */
/* ------------------------------------------------------------------ */
/* On real 3-core EXPEED 7 silicon the three Cortex-A53 cores read the
 * same ARMv8-A generic counter, but a reader can sample `now` a few tens
 * of nanoseconds BEFORE a concurrent writer on another core stamps `ts`.
 * A naive `now >= ts` therefore produced a false "future" record:
 *   - CPU0 result hook vs CPU1 Slim heartbeat  -> false warm boot, af wipe
 *   - CPU0 result hook vs CPU1 ff.cv          -> false reject_stale
 *   - CPU0 result hook vs CPU2 veto.cv        -> fresh veto silently dropped
 *   - CPU1/CPU2 worker vs CPU0 latest_box_cv  -> false inactive/idle
 *   - CPU1 veto spawn vs CPU2 heartbeat       -> duplicate CPU2 spawn
 *
 * Every site now (a) reads the foreign timestamp FIRST, issues dmb ish,
 * THEN samples z8p_read_cv() (causal order: now >= ts), and (b) still uses
 * this skew-tolerant age helper.  A small forward skew is a brand-new
 * record (age 0), never stale; a genuine counter reset (warm boot) is far
 * beyond 500 ms and remains detectable. */
#define Z8P_SMP_SKEW_ALLOW_MS 500u
static inline int z8p_age_ok(uint64_t now, uint64_t ts, uint64_t max_age,
                             uint64_t skew_allow)
{
    if (ts == 0ull) return 0;
    if (now >= ts) return (now - ts <= max_age) ? 1 : 0;
    /* Concurrent cross-core writer stamped ts slightly after the reader
     * sampled now: treat small forward skew as age 0 (brand-new), NOT
     * stale / warm-boot. */
    return (ts - now <= skew_allow) ? 1 : 0;
}
static inline uint64_t z8p_skew_ticks(uint64_t f)
{
    return (f / 1000ull) * (uint64_t)Z8P_SMP_SKEW_ALLOW_MS;
}

/* Private RW alias (see Stage 3B page-walk proof). */
#define Z8P_SCRATCH_VA   0xA101C0000ull   /* 48 KiB z8ai ping-pong scratch    */
#define Z8P_RING_VA      0xA101CC000ull   /* 32 KiB, 6 x 0xE00 snapshot slots */
#define Z8P_CONTROL_VA   0xA101D4000ull   /* 16 KiB control page + task block */
#define Z8P_DMA_VA       0xA101D8000ull   /* 32 KiB boot/dump staging         */

#define Z8P_SCRATCH_BYTES 49152u
#define Z8P_RING_SLOTS    6u
#define Z8P_SLOT_BYTES    0xE00u
#define Z8P_RESULT_BYTES  0x710u
#define Z8P_D_BYTES       0x300u
#define Z8P_R_BYTES       0x3C4u

/* Read-only observation points, verified live in stage4b_preflight_live.json. */
#define Z8P_D_VA          0xA03757080ull
#define Z8P_PRE_D_VA      0xA03757078ull
#define Z8P_R_VA          0xA03227884ull
#define Z8P_IPU_120       0xA02E90120ull
#define Z8P_IPU_1A0       0xA02E901A0ull
#define Z8P_IPU_1A8       0xA02E901A8ull
#define Z8P_IPU_2C8       0xA02E902C8ull
#define Z8P_TASK_REGISTRY 0xA03203E08ull

/* The AF result buffer the stock pipeline hands to the result hook.  The
 * publish path reads the same object, so this is the `result` pointer that is
 * paired with the R box list when a live slot is captured. */
#define Z8P_RESULT_BUF_VA 0x40DFF680ull

/* Offset of the UI detection list count inside R (0xA03227884). */
#define Z8P_R_COUNT_OFF   0x324u

/* result[0x100..0x710] covers the packed per-slot UI records; a nonzero byte
 * there means the firmware filled at least one slot this frame. */
#define Z8P_RESULT_SCAN_OFF 0x100u

/* Task registry: eight 0x3010-byte tables (kind 0..7), 0x300 16-byte entries
 * each (id 1..0x300): +0 u32 id, +8 task block pointer.  Kind 0 is the
 * generic task table at TASK_REGISTRY; proven by 0x40D2CAA8. */
#define Z8P_TASK_REGISTRY_STRIDE 16u
#define Z8P_TASK_ID_MAX          0x300u

/* Slim is the only active model.  The 5.70M record stays in the boot schema
 * as an all-zero, runs=0 disabled record for decoder compatibility.
 *
 * Stage B2-2 removed the 18,432 B z8_probe_tile boot benchmark image and the
 * bench_slim self-benchmark from the firmware: the linked probe must fit in
 * the first 128 KiB cave and never touch 0x40BC0000..0x40BE0000.  The boot
 * container keeps its exact schema with both bench records all-zero. */
#define Z8P_EXPECTED_SLIM_CRC 0x084F2EA9u

/* Embedded blobs (z8_probe_blobs.c). */
#define Z8P_SLIM_BYTES  41096u
/* Host/QEMU-only fixture size (z8_probe_host_tile.c, never in firmware). */
#define Z8P_TILE_BYTES  18432u
/* Stage 6F-b4 VetoNet-64 false-positive veto (64x64 RGB888, 1.46M MACs,
 * 32 KiB scratch).  SHA-256
 * 8a9b060dc662f3ed388e92dd9205949e58f6b9de61b9fe2be3b8e3c28fd4eeae. */
#define Z8P_VETO_BYTES  23488u

/* Stage 5B-2a: live 96x64 bird-head crop + NEON 2.52M Slim inference.
 *
 * The 1024x680 NV12 pointer chain is the static job-context array in the
 * official C3.11 firmware.  It is NOT an allocator guess:
 *
 *   0xA03B694D8 + 0x248*idx + 0x98        job context
 *   job + 0x48  -> ctx + 0x168            4 x u64 Y row pointers (ch1)
 *   job + 0x80  -> ctx + 0x1E8            4 x u64 UV row pointers (ch1)
 *
 * The row words are encoded as 0xC00000000..0xFFFFFFFFF for the 0xA.../0x8...
 * physical ranges (subtract 0x400000000).  Verified live against QOM
 * raw-pipeline-state in Stage 5B-2a; see stage5b2/engine1542_chain.json. */
#define Z8P_CROP_MAX        3u
#define Z8P_CROP_VERSION    4u
#define Z8P_CROP_GAP_MS     1500u
/* Stage 5B-3a: a crop may only use a box latched within this window, and the
 * result hook may latch a new box at most once per throttle interval.
 *
 * Stage 6G-b5: the box latch is now the CPU0 -> CPU1/CPU2 seqlock publish, so
 * the throttle drops from 50 ms to 8 ms (~125 Hz) and both pinned workers see
 * a fresh V3 box every frame. */
#define Z8P_BOX_FRESH_MS    500u
#define Z8P_BOX_THROTTLE_MS 8u
#define Z8P_CTX_BASE        0xA03B694D8ull
#define Z8P_CTX_STRIDE      0x248u
#define Z8P_CTX_COUNT       11u
#define Z8P_CROP_SRC_W      1024u
#define Z8P_CROP_SRC_H      680u
#define Z8P_CROP_SRC_STRIDE 1024u

/* Dump/boot file schema, version 3.  Little-endian everywhere. */
#define Z8P_VERSION      3u
#define Z8P_CTRL_MAGIC   0x5A385035u
#define Z8P_BOOT_MAGIC   "Z8BRBOOT"
#define Z8P_DUMP_MAGIC   "Z8BRDUMP"
#define Z8P_BOOT_HEADER  0x80u
/* Stage 5A-2: the dump header grows to 0x88 so both result/state pointers
 * observed by the result hook are recoverable from Z8BR_DUMP.BIN.  The boot
 * header is unchanged at 0x80, so old v2/v3 boot decoders keep working. */
#define Z8P_DUMP_HEADER  0x88u
#define Z8P_DUMP_STATE_PTR_OFF 0x80u      /* last_state_ptr                   */
#define Z8P_BOOT_CPU_OFF 0x68u            /* 4 x u64 ISA registers           */
#define Z8P_BOOT_BENCH_OFF 0x88u
#define Z8P_BOOT_BENCH_BYTES 120u         /* 0x28 header + 10 x u64 ticks     */
#define Z8P_BOOT_PREVIEW_OFF 0x178u
#define Z8P_BOOT_PREVIEW_BYTES 256u
#define Z8P_BOOT_TOTAL   0x378u           /* payload before trailing CRC      */
#define Z8P_DUMP_PREVIEW_OFF Z8P_DUMP_HEADER
#define Z8P_DUMP_SLOT_OFF (Z8P_DUMP_HEADER + 2u * 256u)
#define Z8P_DUMP_MAX_BYTES (Z8P_DUMP_SLOT_OFF + Z8P_RING_SLOTS * Z8P_SLOT_BYTES + 4u)

/* z8p_snapshot_t field offsets (asserted below). */
#define Z8P_SNAP_RESULT_OFF 0x10u
#define Z8P_SNAP_D_OFF      0x720u
#define Z8P_SNAP_PRE_D_OFF  0xA20u
#define Z8P_SNAP_R_OFF      0xA28u
#define Z8P_SNAP_BYTES      0xDF0u   /* sizeof, including 4-byte tail padding */

/* Runtime limits. */
#define Z8P_BENCH_WARMUP 1u
#define Z8P_BENCH_RUNS   10u
#define Z8P_DUMP_MAX     3u
#define Z8P_SLEEP_MS     3000u
#define Z8P_DUMP_GAP_MS  5000u
/* Stage 6C-1: one steady post-writeback DUMP only.  Writing the 3 x 28.5 KiB
 * crop containers (and repeated 100 KiB dumps) during active tracking was the
 * remaining SD-write stutter source, so the worker now captures a single dump
 * after the AF writeback has demonstrably been running. */
#define Z8P_DUMP_MAX_AFTER_APPLIED 1u
#define Z8P_DUMP_MIN_APPLIED       10u
/* Stage 6C-1: heavy 28.5 KiB x 3 Z8BR_CR*.BIN dumps are compiled out of the
 * live worker.  z8p_crop_capture() stays intact for the host suite and the
 * bare-metal Part B proof. */
#define Z8P_ENABLE_CROP_DUMPS 0u
/* Stage 6D-a3: the 22 KiB Z8BR_DUMP.BIN card write is compiled out of the
 * firmware entirely.  Only Z8BR_BOOT.BIN (892 B, once) and Z8BR_AF6B.BIN
 * (576 B, at most twice) are written while tracking, so shutter/burst
 * processing is never blocked behind a dump. */
#define Z8P_ENABLE_DUMP_WRITES 0u
/* Stage 6C-1: the eye-offset refresh runs at ~15-16 Hz instead of ~40 Hz.
 * V3 keeps driving 30-120 Hz head tracking; the zoom-invariant one-frame
 * feed-forward keeps every frame on the eye between refreshes.
 *
 * Stage 6D-a3 adaptive burst backoff: when the last inference took longer
 * than 12 ms the single Cortex-A53 core is busy (shutter/burst), so the
 * worker yields for 110 ms instead of 55 ms.  That leaves ~95% of the core
 * to the capture path while the held feed-forward record keeps AF on the
 * eye; normal tracking keeps the 55 ms cadence.
 *
 * Stage 6G-b5: these are the LEGACY (unpinned fallback) timings and stay
 * exactly as proven in 6F-b4.  The pinned Z8BRslim worker on CPU1 uses the
 * Z8P_ACTIVE_* / Z8P_IDLE_* values below instead. */
#define Z8P_LEGACY_ACTIVE_SLEEP_MS      55u
#define Z8P_LEGACY_ACTIVE_SLOW_SLEEP_MS 110u
#define Z8P_LEGACY_ACTIVE_SLOW_INFER_US 12000u
#define Z8P_LEGACY_IDLE_SLEEP_MS        200u
/* Stage 6G-b5 pinned CPU1 2.52M Slim worker.  CPU0 UI/EVF/AF is completely
 * untouched, so the worker runs at the full model cadence.
 *
 * Stage 6G-b6: real Nikon Z8 Run #9 measured steady-state CPU1 Slim inference
 * at 9.1..12.7 ms (median 9.86 ms), not the earlier 6.6 ms estimate.  The
 * burst-backoff threshold is therefore 18 ms, so every normal 10..13 ms
 * CPU1 frame keeps the 1 ms sleep (~80..90 Hz) instead of accidentally
 * tripping the 25 ms shutter/burst backoff. */
#define Z8P_ACTIVE_SLEEP_MS      1u
#define Z8P_ACTIVE_SLOW_SLEEP_MS 25u
/* 04.64.00 Native-Eye Yield #3: People cadence.  A People frame for which
 * SYNTH_P4 land5 ACTUALLY ran gets a fast 2 ms rescue cadence (and backs off
 * to 25 ms when last_infer_us > 18 ms, exactly like Bird).  When Nikon
 * already has an active native P4/P3 eye, or b2_g2_publish alone updated the
 * EYE sample, the loop uses a quiet 12 ms warm poll so EXPEED 7 burst
 * bandwidth is never starved.  The 100 ms idle sleep is used only after
 * > 250 ms with no People frame. */
#define Z8P_PEOPLE_ACTIVE_SLEEP_MS 2u
#define Z8P_PEOPLE_WARM_SLEEP_MS   12u
#define Z8P_PEOPLE_WARM_WINDOW_MS  250u
#define Z8P_ACTIVE_SLOW_INFER_US 18000u
#define Z8P_IDLE_SLEEP_MS        100u
/* Stage 6G-b5 pinned CPU2 VetoNet-64 worker. */
#define Z8P_VETO_ACTIVE_SLEEP_MS 2u
#define Z8P_VETO_SLOW_SLEEP_MS   25u
#define Z8P_VETO_SLOW_INFER_US   12000u
#define Z8P_VETO_IDLE_SLEEP_MS   80u
#define Z8P_VETO_BYPASS_SLEEP_MS 8u

/* ------------------------------------------------------------------ */
/* Stage 6G-b5 true 3-core SMP (Z8 C3.11 cre_tsk/sta_tsk ABI)          */
/* ------------------------------------------------------------------ */
/* Z8 C3.11 processor numbering is 1-based:
 *   processor=1, affinity=1 -> CPU0 (MPIDR_EL1 & 0xF == 0)
 *   processor=2, affinity=2 -> CPU1 (MPIDR_EL1 & 0xF == 1)
 *   processor=3, affinity=4 -> CPU2 (MPIDR_EL1 & 0xF == 2)
 * Verified in the base firmware at 0x40185064: "ldp w27,w28,[x19,#0x30]",
 * "cmp w27,#3 / b.hi", "lsl 1<<(processor-1) / tst affinity".  Never place
 * AI on CPU0. */
#define Z8P_SMP_SLIM_PROCESSOR   2u
#define Z8P_SMP_SLIM_AFFINITY    2u
#define Z8P_SMP_SLIM_PRIORITY    30u
#define Z8P_SMP_VETO_PROCESSOR   3u
#define Z8P_SMP_VETO_AFFINITY    4u
/* Priority 31 is LOWER than AFLENS/WTDG_C3 (30) in this RTOS (larger value =
 * lower priority), so Z8BRveto can never preempt them on CPU2. */
#define Z8P_SMP_VETO_PRIORITY    31u
#define Z8P_SMP_STACK_BYTES      16384u
#define Z8P_SMP_STACK_ALLOC      (Z8P_SMP_STACK_BYTES + 16u)
#define Z8P_VETO_SCRATCH_ALLOC   (36864u + 64u)
#define Z8P_VETO_RGB_ALLOC       (16384u + 64u)
#define Z8P_VETO_BOX_BYTES       Z8P_RESULT_BYTES
/* 64-byte-aligned inference scratch: box[0x710] + 0x30 pad = 0x740, leaving
 * 36,864 - 0x740 = 35,008 B >= VetoNet-64's 32,768 B requirement. */
#define Z8P_VETO_SCRATCH_OFF     0x740u
#define Z8P_VETO_INFER_SCRATCH   (36864u - Z8P_VETO_SCRATCH_OFF)
#define Z8P_VETO_RGB_BYTES       12288u
/* Liveness: a pinned worker writes its heartbeat every loop and during the
 * slow boot/card-mount retries.  CPU0 only re-spawns once the heartbeat has
 * been stale for this long.  15 s covers 3 s settle + 8 x 2 s BOOT retries;
 * a counter reset (warm boot) still triggers an immediate re-spawn. */
#define Z8P_SMP_ALIVE_MS         15000u
#define Z8P_SMP_START_GRACE_MS   2000u
/* Live-capture throttles: the result hook keeps the newest live frame, the
 * publish hook only pushes a ring slot when a real UI box exists. */
#define Z8P_LIVE_MS      100u
#define Z8P_RING_MS      150u
/* Stage 4C Part C: the stock box-list builder 0x403805BC never runs on a
 * headless cold boot, so the publish hook also requests one worker after the
 * RTOS UI publish path has run at least this many times.  The existing
 * 0x403805BC trampoline stays installed as the fallback. */
#define Z8P_PUBLISH_SPAWN_MIN 5u
/* Cold boot may reach publish #5 before the card task has mounted A:/B:.
 * 8 attempts x 2 s after the 3 s settle keeps the file landing well inside
 * the user's "power on, wait ~10 s" window once the volume is up. */
#define Z8P_BOOT_TRIES   8u
#define Z8P_BOOT_GAP_MS  2000u
/* A fresh FAT32 volume can take far longer than the 8 x 2 s boot burst before
 * the RTOS file service accepts the first create.  After the burst the worker
 * retries the exact same A:/B: write from its main loop at this interval so a
 * late mount still produces Z8BR_BOOT.BIN without blocking AF/L2/B2 polling. */
#define Z8P_BOOT_RETRY_MS 2000u

/* Card path names.
 *
 * The Z8 RTOS FAT32 file service creates only 8.3 directory entries; the
 * required evidence names (Z8BR_BOOT/-, Z8BR_AF6B, Z8BR_L2AF) are 9-character
 * basenames that need LFN entries the service never writes.  The production
 * firmware therefore writes the 8.3 aliases below and the Part C harness adds
 * the required LFN aliases to the same directory entries (identical clusters
 * and bytes).  Host tests keep the long-name paths so the fake card API and
 * every existing parser keep their original contract. */
#ifdef Z8P_CARD_SHORT_NAMES
#define Z8P_BOOT_PATH_A "A:\\Z8BRBOT.BIN"
#define Z8P_BOOT_PATH_B "B:\\Z8BRBOT.BIN"
#define Z8P_AF_PATH_A   "A:\\Z8BRAF.BIN"
#define Z8P_AF_PATH_B   "B:\\Z8BRAF.BIN"
#define Z8P_L2_PATH_A   "A:\\Z8BRL2.BIN"
#define Z8P_L2_PATH_B   "B:\\Z8BRL2.BIN"
#else
#define Z8P_BOOT_PATH_A "A:\\Z8BR_BOOT.BIN"
#define Z8P_BOOT_PATH_B "B:\\Z8BR_BOOT.BIN"
#define Z8P_AF_PATH_A   "A:\\Z8BR_AF6B.BIN"
#define Z8P_AF_PATH_B   "B:\\Z8BR_AF6B.BIN"
#define Z8P_L2_PATH_A   "A:\\Z8BR_L2AF.BIN"
#define Z8P_L2_PATH_B   "B:\\Z8BR_L2AF.BIN"
#endif
#define Z8P_B2P_PATH_A  "A:\\Z8BR_B2P.BIN"
#define Z8P_B2P_PATH_B  "B:\\Z8BR_B2P.BIN"

typedef struct z8p_bench_model {
    uint32_t bytes;
    uint32_t runs;
    uint32_t crc;
    uint32_t expected_crc;
    uint32_t ok;
    uint32_t parity;
    uint32_t has_bird_logit;
    int32_t  eye_x_q8;
    int32_t  eye_y_q8;
    uint32_t warmup_ok;
    uint64_t ticks[Z8P_BENCH_RUNS];
} z8p_bench_model_t;

/* ------------------------------------------------------------------ */
/* Phase R5/R6: adaptive AF-box colour indicator (Option A)            */
/* ------------------------------------------------------------------ */
/* Phase R8: the GUI theme hook is gone, so 0x4032DE68 is 100% stock and the
 * only remaining field is the read-only AF-box paint word published by the
 * L2 adaptive gear state machine.  The former 56-byte counter/LR block is
 * retired; its 48 bytes fund the R8 cand26 rescue state so the control block
 * still ends exactly at the 0x2000 task boundary.  Offsets are exported to
 * z8_probe_hooks.S by stage_r8/offsets_r8.c.
 *
 * af_color_rgba is a 0xRRGGBBAA paint word:
 *   0x00000000 -> 100% stock (pass-through, never remapped)
 *   0x00FFFFFF -> Ice Cyan  #00FFFF (PDAF Gear 2, table[09].x == 56)
 *   0xFF69B4FF -> Bright Pink #FF69B4 (PDAF Gear 0, table[09].x == 96)
 * Gear 1 (72) and every non-table09 / AF-idle state stay 0 = 100% stock.
 *
 * The publication is lock-free: one aligned 32-bit word, written by CPU1 and
 * read by the B2P builder.  No hook, no count, no caller-LR record. */
#define Z8P_R5_AF_COLOR_STOCK   0x00000000u
#define Z8P_R5_AF_COLOR_CYAN    0x00FFFFFFu  /* #00FFFF, Gear 2 = 56 */
#define Z8P_R5_AF_COLOR_PINK    0xFF69B4FFu  /* #FF69B4, Gear 0 = 96 */
#define Z8P_R5_AF_HYST_MS       500u
#define Z8P_R5_THEME_IDX0       50u
#define Z8P_R5_THEME_IDX1       54u
#define Z8P_R5_THEME_IDX2       60u
#define Z8P_R5_THEME_LR_SLOTS   4u

typedef struct z8p_r5_theme {
    volatile uint32_t af_color_rgba;          /* 0x00 */
    /* R14: 1 while AF-C is live (D2 active or inside the 500 ms hysteresis)
     * on table[09], else 0.  Read by Hook #7 (z8p_r14_gv_recolor) together
     * with the live Gear-X mirror to decide the Gear-2 Pure-Blue recolour. */
    volatile uint32_t af_live;                /* 0x04 */
} z8p_r5_theme_t;

_Static_assert(sizeof(z8p_r5_theme_t) == 0x08u, "R10 theme layout");
_Static_assert(offsetof(z8p_r5_theme_t, af_color_rgba) == 0x00u,
               "R8 theme color offset");

/* ------------------------------------------------------------------ */
/* P0 Auto-Sleep / Standby state (04.53.01)                           */
/* ------------------------------------------------------------------ */
/* The retired R16 vote/coast block is not read by any live 04.53 path (R19
 * replaced it).  Its exact 104-byte slot now carries the P0 standby
 * generation / liveness / gate state.  Every later control offset and
 * sizeof(z8p_control_t) == 0x2000 stay bit-identical.
 *
 * NO translation probe (AT S1E1R / PAR_EL1) is used anywhere: every address
 * is validated against the proven DDR aperture with a range/alignment test. */
#ifndef Z8P_TCB_ARRAY
#define Z8P_TCB_ARRAY      0xA0499E430ull
#endif
#ifndef Z8P_MAX_TSK
#define Z8P_MAX_TSK        0xA02AAAAB8ull
#endif
#define Z8P_TSK_ATTR       0x10ull
#define Z8P_TSK_ENTRY      0x10ull
#define Z8P_TCB_STATE      0x18ull
#define Z8P_LV_FRESH_MS    1000u

typedef struct z8p_p0_state {
    volatile uint64_t lv_active_cv; /* last live result/publish/B2 tap instant */
    volatile uint32_t epoch;   /* increments ONLY on a genuine kernel reset */
    volatile uint32_t lv_on;   /* 1 while LiveView/AF frames are arriving   */
    volatile uint32_t standby; /* diagnostic: worker saw lv_on == 0         */
    volatile uint32_t spawn_guard; /* CAS re-entrancy guard (CPU0 hooks)    */
    volatile uint32_t veto_guard;  /* CAS re-entrancy guard (CPU2 spawn)    */
    uint32_t alloc_magic;      /* reserved: no post-boot reuse in 04.53.01  */
    uint32_t warm_false;       /* parked-but-registered TCB observations    */
    uint32_t warm_real;        /* genuine TCB-gone resets                   */
    uint32_t dup_spawn_blocked;/* guard/CAS suppressed duplicate spawns     */
    uint32_t standby_entries;  /* worker standby-loop entries               */
    uint32_t lv_gate_skips;    /* Nikon-DDR calls skipped by the lv gate    */
    uint32_t heap_alloc_fail;  /* post-boot allocator failures              */
    uint32_t b2_reset_while_locked;
    uint32_t ff_seq_odd;       /* ff seqlock observed odd at apply          */
    uint32_t reserved0;
    uint32_t table09_writes;   /* diagnostic mirror of the L2 writer        */
    /* R21 (04.56.00): stationary AF-C zero-velocity servo state.  It lives
     * inside the former reserved[] tail so sizeof(z8p_p0_state_t) stays 104 B
     * and sizeof(z8p_control_t) stays exactly 0x2000.  ctl_init() zeroes the
     * whole control page on boot and on a genuine kernel reset. */
    volatile int8_t   static_af_sign;   /* last stationary error sign -1/0/+1 */
    /* R22 (04.56.00) Hook #9 reversal-brake state.  All fields reuse the
     * former alignment/reserved tail; sizeof(z8p_p0_state_t) stays 104 B. */
    uint8_t           static_af_damped_flag; /* Hook #4 produced a damped target */
    int8_t            rev_last_dir;     /* last drive direction -1/+1      */
    uint8_t           rev_count;        /* consecutive reversals, 0..8     */
    uint8_t           rev_same_streak;  /* consecutive same-direction frames*/
    uint8_t           static_af_reserved[3];
    volatile uint32_t static_af_ms;     /* timestamp of static_af_sign, ms */
    uint32_t          rev_last_ms;      /* timestamp of rev_last_dir, ms   */
    uint32_t reserved[4];
} z8p_p0_state_t;

typedef z8p_p0_state_t z8p_r16_state_t;

_Static_assert(sizeof(z8p_r16_state_t) == 104u,
               "P0 state must exactly replace the retired R16 block");
/* R21/R22: the stationary AF-C servo + Hook #9 reversal-brake state occupies
 * the former reserved tail.  These offsets are also exported to Part B. */
_Static_assert(offsetof(z8p_p0_state_t, static_af_sign) == 72u,
               "R21 static AF sign offset");
_Static_assert(offsetof(z8p_p0_state_t, static_af_damped_flag) == 73u,
               "R22 Hook4-damped flag offset");
_Static_assert(offsetof(z8p_p0_state_t, rev_last_dir) == 74u,
               "R22 reversal last direction offset");
_Static_assert(offsetof(z8p_p0_state_t, rev_count) == 75u,
               "R22 reversal count offset");
_Static_assert(offsetof(z8p_p0_state_t, rev_same_streak) == 76u,
               "R22 same-direction streak offset");
_Static_assert(offsetof(z8p_p0_state_t, static_af_ms) == 80u,
               "R21 static AF ms offset");
_Static_assert(offsetof(z8p_p0_state_t, rev_last_ms) == 84u,
               "R22 reversal timestamp offset");

/* ------------------------------------------------------------------ */
/* Phase R19: error-coast + shadow depth split vote + Animal Slim state */
/* ------------------------------------------------------------------ */
/* The R19 block is exactly 240 bytes and replaces the two dead 120-byte
 * boot benchmark records (bench_570/bench_slim).  Those records were already
 * always all-zero after Stage B2-2 removed the benchmark tile; the boot
 * container keeps its exact 0x378-byte schema by writing two explicit
 * all-zero 120-byte records instead of copying them from the control page.
 *
 * Replacing two 120-byte fields in place means every later control offset
 * (latest_box_*, l2, b2p, r5_theme) is bit-identical to R16 and
 * sizeof(z8p_control_t) stays exactly 0x2000.
 *
 * Layout (240 B):
 *   vis     16 B  live visual box/gear/deadband seqlock (moved from r16)
 *   vote   108 B  Hook #7 (0x40E1F854) live + shadow + grid telemetry
 *   coast   48 B  Hook #8 (0x40DFFC78) raw-error coasting + range tracking
 *   ai      36 B  Bird/Animal Slim NEON counters
 *   animal  24 B  R19 highres_body counters (P1 runs / P1 writes)
 *   mode     4 B  last published latest_box_result subject mode (1/2)
 *   reject   4 B  Bird mode-2 rejection-reason mask (Run #29 evidence)
 */
typedef struct z8p_r19_vis {
    volatile uint32_t seq;   /* odd while the writer updates, even stable  */
    uint16_t cx, cy;         /* live box centre, 1024x680 preview px       */
    uint16_t gear;           /* 2 iff the live table[09].x word == 56       */
    /* Phase R20: live Nikon subject class (0 = legacy / untagged eye path,
     * 1 People, 2 Animal, 3 Bird, 4 Vehicle, 5 Airplane).  It occupies the
     * two alignment bytes between `gear` and `db`, so the 16-byte layout,
     * every later control offset and sizeof(z8p_control_t) are unchanged. */
    uint8_t  vis_class;      /* R20: 0..5 live subject class               */
    uint8_t  vis_pad;        /* reserved, always 0                         */
    uint32_t db;             /* A[0xD0] << 4 (deadband base, 0 = invalid)  */
} z8p_r19_vis_t;             /* 16 B */

typedef struct z8p_r19_vote {
    uint32_t calls;          /* every Hook #7 vote call                    */
    uint32_t n2_calls;       /* every call with N >= 2                      */
    uint32_t splits;         /* genuine key[0]-key[N-1] > T splits          */
    uint32_t overrides;      /* live returned k != Nikon median M           */
    uint32_t max_n;          /* largest valid-cell count seen               */
    uint32_t last_n;         /* last valid-cell count                       */
    int32_t  last_t;         /* last live T band width                      */
    int32_t  t_max;          /* largest valid T seen                        */
    int32_t  prev_pos;       /* last accepted/observed key (defocus units)  */
    uint32_t prev_valid;     /* prev_pos is valid                           */
    int32_t  last_out;       /* last live returned key[k]                   */
    int32_t  max_spread;     /* largest key[0]-key[N-1] spread seen         */
    int32_t  last_spread;    /* last key[0]-key[N-1] spread                 */
    uint32_t n2_sum;         /* saturating sum of every N>=2 spread         */
    uint32_t shadow_splits;  /* spread > T_split shadow evaluations         */
    uint32_t shadow_overrides; /* shadow rank != M                          */
    int32_t  shadow_last_out;/* key[shadow_k]                               */
    uint32_t spread_hist[8]; /* 0,<=T/8,<=T/4,<=T/2,<=T,<=2T,<=4T,>4T      */
    /* R19: live 3x3 visual-box grid consensus evidence.  Appended after the
     * proven R18 fields so every existing vote offset is unchanged. */
    uint32_t vote_grid_ok;   /* split calls whose 3x3 grid had count > 0    */
    uint32_t vote_grid_cells_last; /* count | row0<<8 | col0<<16            */
} z8p_r19_vote_t;            /* 108 B */

typedef struct z8p_r19_coast {
    uint32_t calls;          /* every Hook #8 err-coast call                */
    uint32_t holds;          /* frames held at prev_err                     */
    uint32_t releases;       /* hold runs that released                     */
    uint32_t run;            /* current consecutive-hold run length          */
    int32_t  prev_err;       /* previous raw per-frame error                */
    uint32_t prev_valid;     /* prev_err is valid                           */
    uint32_t prev_xy;        /* packed previous visual centre: cx | cy<<16  */
    int32_t  min_err;        /* smallest raw error seen                     */
    int32_t  max_err;        /* largest raw error seen                      */
    int32_t  last_raw;       /* last raw error (before any hold)            */
    int32_t  last_out;       /* last returned error                         */
    int32_t  last_t;         /* clamped T_err actually used                 */
} z8p_r19_coast_t;           /* 48 B */

typedef struct z8p_r19_ai {
    uint32_t animal_mode_calls;   /* Hook #5 mode==1 results                */
    uint32_t animal_class2_calls; /* mode==1 && rec0.class==2               */
    uint32_t animal_gate_pass;    /* mode1/type2/class2/valid gate passed    */
    uint32_t animal_worker_runs;  /* CPU1 Animal NEON inferences            */
    uint32_t animal_write_p4;     /* frames that wrote only P4.cx/cy        */
    uint32_t animal_write_p0;     /* frames that wrote only P0.cx/cy        */
    uint32_t neon_runs;           /* Slim NEON inferences (Bird + Animal)   */
    uint32_t neon_last_us;        /* last inference duration, CNTVCT us     */
    uint32_t crc_skips;           /* immutable-model CRC re-hash skips      */
} z8p_r19_ai_t;                   /* 36 B */

typedef struct z8p_r19_animal {
    volatile uint32_t seq;   /* odd while CPU1 writes, even committed      */
    uint32_t valid;          /* 1 = offset below is applicable             */
    uint64_t cv;             /* cntvct_el0 after inference                 */
    /* The retired 32-byte P0-anchored eye record never had a consumer (the
     * worker publishes through z8p_af_ff_t).  Its middle 8 bytes now hold
     * the two Table-3 highres_body counters exported in the R19T block, so
     * sizeof(z8p_r19_state_t) stays exactly 240 B. */
    uint32_t p1_runs;        /* CPU1 highres_body P1 activation/inference  */
    uint32_t write_p1;       /* frames that wrote only P1.cx/cy            */
    /* The retired dx/dy/src/mode/pad tail (8 B) is removed in R19.  Its
     * bytes fund the two appended z8p_r19_vote_t grid fields, so the whole
     * state block stays exactly 240 B and every later control offset is
     * bit-identical to R16/R18. */
} z8p_r19_animal_t;          /* 24 B */

typedef struct z8p_r19_state {
    z8p_r19_vis_t    vis;
    z8p_r19_vote_t   vote;
    z8p_r19_coast_t  coast;
    z8p_r19_ai_t     ai;
    z8p_r19_animal_t animal;
    uint32_t latest_box_mode;   /* subject mode of latest_box_result        */
    uint32_t bird_reject_mask;  /* OR of Bird mode-2 reject reasons         */
} z8p_r19_state_t;              /* 240 B */

_Static_assert(sizeof(z8p_r19_vis_t) == 16u, "R19 visual seqlock layout");
_Static_assert(offsetof(z8p_r19_vis_t, gear) == 8u, "R19 gear offset");
_Static_assert(offsetof(z8p_r19_vis_t, vis_class) == 10u,
               "R20 live subject class offset");
_Static_assert(offsetof(z8p_r19_vis_t, db) == 12u, "R19 db offset");
_Static_assert(sizeof(z8p_r19_vote_t) == 108u, "R19 vote state layout");
_Static_assert(sizeof(z8p_r19_coast_t) == 48u, "R19 coast state layout");
_Static_assert(sizeof(z8p_r19_ai_t) == 36u, "R19 AI state layout");
_Static_assert(sizeof(z8p_r19_animal_t) == 24u, "R19 animal record layout");
_Static_assert(sizeof(z8p_r19_state_t) == 240u,
               "R19 state must exactly replace the two dead bench records");

/* ------------------------------------------------------------------ */
/* 04.68.00 H1/H2/H3 calibrated dual-skeleton state + diagnostics       */
/* ------------------------------------------------------------------ */
/* The 9 inherited hooks, the AF pipeline, b2p and every proven control
 * offset are kept bit-identical.  The three NP2K hooks need the full
 * 712-byte (0x2C8) legacy overlay: counters, calibrated thresholds, the
 * full 16 x 16 B 0x1F/0x20 skeleton boxes, and the 04.68 calibration
 * diagnostics discovered from the real-Z8 C 4.66 `Z8BRNP2K.BIN` dump
 * (H1 hits=533 but mode=0/ptr0=0/launch1f=0/launch20=0).  Extending the
 * struct from 0x280 to exactly 0x2C8 keeps the union size unchanged, so
 * every later control offset and sizeof(z8p_control_t) == 0x2000 stay
 * bit-identical.  `Z8P_DUAL_STATE=0` keeps the legacy host suites
 * byte-compatible; firmware and the dedicated suites set it to 1. */
#ifndef Z8P_DUAL_STATE
#define Z8P_DUAL_STATE 0
#endif

typedef struct z8p_np2k_dual {
    volatile uint64_t np2k_ptr0;         /* 0x000 cached *(u64*)NP2K       */
    volatile uint32_t h1_hits;           /* 0x008 H1 invocations           */
    volatile uint32_t h1_cmd1d_calls;    /* 0x00C 0x1D commands issued     */
    volatile uint32_t h1_launch_1f;      /* 0x010 0x1F concurrent launches */
    volatile uint32_t h1_launch_20;      /* 0x014 0x20 concurrent launches */
    volatile uint32_t h2_hits;           /* 0x018 0x1F consumer calls      */
    volatile uint32_t h2_nonzero_hits;   /* 0x01C 0x1F calls with boxes    */
    volatile uint32_t h3_hits;           /* 0x020 0x20 consumer calls      */
    volatile uint32_t h3_nonzero_hits;   /* 0x024 0x20 calls with boxes    */
    volatile uint32_t min_dt_1f;         /* 0x028 min CNTPCT dt, 0x1F      */
    volatile uint32_t min_dt_20;         /* 0x02C min CNTPCT dt, 0x20      */
    volatile uint32_t mode_2c94;         /* 0x030 last live NP2K mode      */
    volatile uint32_t mode_seen_mask;    /* 0x034 bits 0..15 of seen modes */
    volatile uint32_t ctx_mask;          /* 0x038 *(u32*)(ctx + 0x28)      */
    volatile uint32_t init_flag_1d50;    /* 0x03C *(u8*)(NP2K + 0x1D50)    */
    volatile uint32_t stream_w;          /* 0x040 active 384x256 slot W    */
    volatile uint32_t stream_h;          /* 0x044 active 384x256 slot H    */
    volatile uint32_t np2k_0x1d_loaded;  /* 0x048 persistent one-shot      */
    volatile uint32_t last_1f_count;     /* 0x04C 0x1F boxes in last frame */
    volatile uint32_t last_20_count;     /* 0x050 0x20 boxes in last frame */
    volatile uint32_t writes;            /* 0x054 Z8BRNP2K.BIN v2 writes   */
    volatile uint32_t last_written_mode; /* 0x058 mode at the last write   */
    volatile uint32_t last_write_cv_lo;  /* 0x05C last write CNTVCT[31:0]  */
    volatile uint32_t last_1f_cv_lo;     /* 0x060 last 0x1F capture tick   */
    volatile uint32_t last_20_cv_lo;     /* 0x064 last 0x20 capture tick   */
    volatile uint32_t max_1f_seen;       /* 0x068 max 0x1F n seen          */
    volatile uint32_t max_20_seen;       /* 0x06C max 0x20 n seen          */
    uint64_t desc_1f;                    /* 0x070 last validated desc 0x1F */
    uint64_t desc_20;                    /* 0x078 last validated desc 0x20 */
    uint8_t  last_1f_boxes[16][16];      /* 0x080 full 0x1F skeleton boxes */
    uint8_t  last_20_boxes[16][16];      /* 0x180 full 0x20 skeleton boxes */
    /* 04.68 real-Z8 calibration diagnostics.  H1 records the exact pointer
     * chain and a per-guard failure bitmap even when it bails out, and H2/H3
     * record true all-frame cadence, per-class hit histograms and peak box
     * scores.  All of this lives in the union's former 72-byte tail, so the
     * 712-byte overlay (and sizeof(z8p_control_t) == 0x2000) is unchanged. */
    uint64_t h1_last_ctx;                /* 0x280 last ctx argument        */
    uint64_t h1_last_frame;              /* 0x288 *(u64*)(ctx + 0x58)      */
    uint64_t h1_last_cfg;                /* 0x290 *(u64*)(frame + 0x9E0)   */
    volatile uint32_t h1_fail_mask;      /* 0x298 per-guard failure bitmap */
    volatile uint32_t min_dt_1f_all;     /* 0x29C true min dt over ALL H2  */
    volatile uint32_t min_dt_20_all;     /* 0x2A0 true min dt over ALL H3  */
    volatile uint32_t last_h2_cv_lo;     /* 0x2A4 previous H2 hit tick     */
    volatile uint32_t last_h3_cv_lo;     /* 0x2A8 previous H3 hit tick     */
    uint8_t  cls_hits_1f[10];            /* 0x2AC People class 0..9 hits   */
    uint8_t  cls_hits_20[8];             /* 0x2B6 Bird class 0..7 hits     */
    uint16_t peak_score_1f;              /* 0x2BE max 0x1F box score       */
    uint16_t peak_score_20;              /* 0x2C0 max 0x20 box score       */
    uint16_t pad_diag;                   /* 0x2C2 reserved, always 0       */
    volatile uint32_t diag_flags;        /* 0x2C4 runtime diagnostic bits  */
} z8p_np2k_dual_t;                       /* 0x2C8 = 712 B = union slot     */

_Static_assert(sizeof(z8p_np2k_dual_t) == 0x2C8u, "NP2K dual state layout");
_Static_assert(offsetof(z8p_np2k_dual_t, h1_last_ctx) == 0x280u,
               "NP2K H1 ctx diagnostic offset");
_Static_assert(offsetof(z8p_np2k_dual_t, h1_last_frame) == 0x288u,
               "NP2K H1 frame diagnostic offset");
_Static_assert(offsetof(z8p_np2k_dual_t, h1_last_cfg) == 0x290u,
               "NP2K H1 cfg diagnostic offset");
_Static_assert(offsetof(z8p_np2k_dual_t, h1_fail_mask) == 0x298u,
               "NP2K H1 failure mask offset");
_Static_assert(offsetof(z8p_np2k_dual_t, min_dt_1f_all) == 0x29Cu,
               "NP2K H2 all-frame cadence offset");
_Static_assert(offsetof(z8p_np2k_dual_t, min_dt_20_all) == 0x2A0u,
               "NP2K H3 all-frame cadence offset");
_Static_assert(offsetof(z8p_np2k_dual_t, last_h2_cv_lo) == 0x2A4u,
               "NP2K H2 last hit offset");
_Static_assert(offsetof(z8p_np2k_dual_t, last_h3_cv_lo) == 0x2A8u,
               "NP2K H3 last hit offset");
_Static_assert(offsetof(z8p_np2k_dual_t, cls_hits_1f) == 0x2ACu,
               "NP2K People class histogram offset");
_Static_assert(offsetof(z8p_np2k_dual_t, cls_hits_20) == 0x2B6u,
               "NP2K Bird class histogram offset");
_Static_assert(offsetof(z8p_np2k_dual_t, peak_score_1f) == 0x2BEu,
               "NP2K 0x1F peak score offset");
_Static_assert(offsetof(z8p_np2k_dual_t, peak_score_20) == 0x2C0u,
               "NP2K 0x20 peak score offset");
_Static_assert(offsetof(z8p_np2k_dual_t, diag_flags) == 0x2C4u,
               "NP2K diagnostic flags offset");

typedef struct z8p_control {
    uint32_t magic;
    uint32_t version;
    uint32_t flags;
    uint32_t result_calls;
    uint64_t bird_slot_hits;
    uint64_t publish_calls;
    uint64_t ui_det_hits;
    uint64_t spawn_calls;
    uint64_t worker_task;
    uint64_t worker_id;
    uint32_t worker_alive;
    uint32_t spawn_fail;
    uint32_t files_ok;
    uint32_t files_fail;
    uint32_t dumps;
    /* Phase R5: 200 ms cand26 snapshot rate limit, stored as the low 32 bits
     * of the generic-counter CV at the last successful copy.  This word was
     * the unused `reserved0` slot in every earlier stage and is repurposed in
     * place so the R5 control block still ends exactly at the 0x2000 task
     * boundary.  The 200 ms gap is compared modulo 2^32 (>= 68 s at 62.5 MHz). */
    uint32_t cand26_last_copy_cv;
    uint64_t last_result_cv;
    uint64_t last_publish_cv;
    uint64_t last_spawn_cv;
    uint64_t last_dump_cv;
    uint64_t ring_seq;
    uint32_t ring_head;
    uint32_t ring_count;
    uint64_t cntfrq;
    uint32_t current_el;
    uint64_t cpacr_el1;
    uint64_t mpidr_el1;
    /* Phase R19: 240-byte error-coast / shadow-vote / Animal-Slim state.
     * It exactly replaces the two retired 120-byte all-zero boot benchmark
     * records, so every later control offset and sizeof stay unchanged. */
    z8p_r19_state_t r19;
    uint32_t boot_ok;
    uint32_t last_error;
    union {
        /* Legacy Stage 5A boot-preview / live-result telemetry.  Kept for the
         * inherited host suites (Z8P_DUAL_STATE == 0); 04.66 firmware
         * (Z8P_DUAL_STATE == 1) reuses this exact 712-byte window for
         * `np2k_dual`, so every control offset from latest_live_result onward
         * stays bit-identical and sizeof(z8p_control_t) stays 0x2000. */
        struct {
            uint64_t ipu_120_ptr;
            uint64_t ipu_1a0_ptr;
            uint32_t ipu_preview_valid[2];
            uint8_t  ipu_120[256];
            uint8_t  ipu_1a0[256];
            uint64_t ipu_1a8;
            uint64_t ipu_2c8;
            /* Stage 4C Part C evidence: publish-hook entry context. */
            uint64_t pub_sp;
            uint64_t pub_daif;
            uint64_t pub_lr;
            uint64_t first_publish_cv;
            uint32_t spawn_trigger_publish;
            uint32_t publish_ctx_calls;
            /* Stage 5A-1: CPU ISA identification. */
            uint64_t midr_el1;
            uint64_t id_aa64isar0_el1;
            uint64_t id_aa64pfr0_el1;
            uint64_t sctlr_el1;
            /* Stage 5A-1: live bird-box capture. */
            uint64_t last_result_ptr;
            uint64_t last_state_ptr;
            uint64_t result_live_hits;
            uint64_t last_live_cv;
            uint64_t last_ring_cv;
            uint64_t result_buf_hits;
            uint64_t result_box_hits;
            uint64_t result_nonzero_hits;
            uint32_t live_result_valid;
            uint32_t live_result_seq;
            uint32_t live_result_rcount;
            uint32_t live_result_nonzero;
            uint32_t ring_skipped_empty;
            /* Stage 5A-2: published R.count > 0 frames with no live result. */
            uint32_t ring_zero_result;
        };
        z8p_np2k_dual_t np2k_dual;
    };
    /* Stage 5A-1 `latest_live_result[0x710]`: the newest frame latched by
     * z8p_result_hook, copied verbatim into the ring by z8p_publish_hook
     * so a ring slot is never synthesised and never empty. */
    uint8_t  latest_live_result[Z8P_RESULT_BYTES];
    /* Stage 5B-2a live crop dumper: written only by z8p_worker via
     * z8p_crop_capture(); the hot hooks never touch these fields. */
    uint32_t crops_done;
    uint32_t crop_attempts;
    uint32_t crop_ok;
    uint32_t crop_fail;
    uint64_t last_crop_cv;
    uint32_t crop_status[Z8P_CROP_MAX];
    uint32_t crop_chain_status[Z8P_CROP_MAX];
    uint32_t crop_idx[Z8P_CROP_MAX];
    uint32_t crop_ch[Z8P_CROP_MAX];
    uint32_t crop_row[Z8P_CROP_MAX];
    uint32_t crop_seq[Z8P_CROP_MAX];
    uint64_t crop_y_va[Z8P_CROP_MAX];
    uint64_t crop_uv_va[Z8P_CROP_MAX];
    uint64_t crop_ticks[Z8P_CROP_MAX];
    uint64_t crop_chain_crc[Z8P_CROP_MAX];
    /* Stage 5B-3a: independently latched, non-empty result box.  A later
     * nz > 0 frame whose rec0 boxes are all zero must never overwrite this
     * snapshot.  crop_diag_written bounds error diagnostics to one file. */
    uint64_t last_box_cv;
    uint64_t latest_box_cv;
    uint32_t latest_box_valid;
    uint32_t latest_box_seq;
    uint32_t crop_diag_written;
    uint32_t crop_nobox_skips;
    uint8_t  latest_box_result[Z8P_RESULT_BYTES];
    /* Stage 6B-1 AF feed-forward state and telemetry.  Appended after the
     * Stage 5B-3a latch so every earlier control offset stays unchanged. */
    z8p_af_t af;
    /* Phase R16: 104-byte depth-vote / coast / AI state.  It exactly replaces
     * the 104 bytes removed from the legacy af.trace ring above, so every
     * later control offset is unchanged. */
    z8p_r16_state_t r16;
    /* ------------------------------------------------------------------ */
    /* Stage 6G-b5 true 3-core SMP state.  Appended after every Stage 6F-b4 */
    /* field so all existing boot/dump/AF6B schemas and control offsets     */
    /* stay bit-identical.  Single-writer ownership:                        */
    /*   latest_box_seqlock / latest_box_* -> CPU0 result hook              */
    /*   slim_*                            -> CPU1 Z8BRslim                 */
    /*   veto_*                            -> CPU2 Z8BRveto                 */
    /* ------------------------------------------------------------------ */
    volatile uint32_t latest_box_seqlock; /* odd while CPU0 copies */
    volatile uint32_t slim_smp_spawned;   /* cre_tsk(CPU1) succeeded */
    volatile uint32_t slim_alive;         /* task entry reached */
    volatile uint32_t slim_task_id;       /* cre_tsk tid */
    volatile uint64_t slim_stack_raw;     /* heap_alloc base (for free) */
    volatile uint64_t slim_stack_ptr;     /* 16-byte aligned SP */
    volatile uint64_t slim_spawn_cv;      /* spawn instant */
    volatile uint64_t slim_hb_cv;         /* last heartbeat instant */
    volatile uint32_t slim_heartbeat;     /* monotonic loop counter */
    volatile uint64_t slim_mpidr;         /* CPU1 MPIDR_EL1 proof */
    volatile uint32_t veto_smp_spawned;   /* cre_tsk(CPU2) succeeded */
    volatile uint32_t veto_task_id;       /* cre_tsk tid */
    volatile uint64_t veto_stack_raw;
    volatile uint64_t veto_scratch_raw;
    volatile uint64_t veto_rgb_raw;
    volatile uint64_t veto_stack_ptr;
    volatile uint64_t veto_scratch_ptr;   /* box[0x710] + infer scratch */
    volatile uint64_t veto_rgb_ptr;       /* 64x64 RGB888 (12,288 B) */
    volatile uint64_t veto_spawn_cv;
    volatile uint64_t veto_hb_cv;
    volatile uint32_t veto_heartbeat;
    volatile uint64_t veto_mpidr;         /* CPU2 MPIDR_EL1 proof */
    /* Stage L2-P1 read-only Layer-2 AF telemetry.  Appended after every
     * Stage 6G-b6 field so all existing control/boot/AF6B offsets stay
     * bit-identical.  Sole writer: the CPU1 Z8BRslim worker (or the legacy
     * CPU0 fallback worker); the hot hooks never touch it. */
    z8p_l2_state_t l2;
    /* Stage B2-2 read-only People + 26-slot multi-bird probe.  Appended after
     * every other field so all proven boot/AF6B/L2AF offsets are unchanged.
     * Sole writer of the capture images: CPU0 taps (records) under the
     * non-blocking lock; CPU1 poll owns the file image and the SD write. */
    z8p_b2_state_t b2p;
    /* Phase R5/R6 adaptive AF-box colour indicator.  Appended after b2p so
     * every earlier boot/AF6B/L2AF/B2P offset and all existing parsers stay
     * valid.  The single R6 GUI theme trampoline reads only af_color_rgba /
     * the telemetry fields from this fixed-VA block. */
    z8p_r5_theme_t r5_theme;
} z8p_control_t;

/* R5 keeps the control page exactly at its 0x2000-byte task-block boundary:
 * 56 B of theme state + 16 B of cand26 skip counters replace the former
 * 72-byte hole below the task descriptor. */
_Static_assert(sizeof(z8p_control_t) == 0x2000u,
               "control must end exactly at the 0x2000 task boundary");

/* Stage 6G-b5: exact Z8 C3.11 cre_tsk (0x40185064) 56-byte descriptor.
 * Field order/offsets verified in the base firmware:
 *   ldp w27,w28,[x19,#0x30]   -> processor=w27, affinity=w28
 *   cmp w27,#3 / b.hi -0x12   -> processor is 1-based (1..3)
 *   lsl 1<<(processor-1)      -> affinity must contain that bit
 *   stp w27,w28,[task,#0x40]  -> scheduler-visible CPU placement */
typedef struct z8p_rtos_task {
    uint32_t attributes;
    uint32_t reserved;
    uint64_t context;
    uint64_t entry;
    uint32_t priority;
    uint32_t reserved2;
    uint64_t stack_bytes;
    uint64_t stack;
    uint32_t processor;
    uint32_t affinity;
} z8p_rtos_task_t;

_Static_assert(sizeof(z8p_rtos_task_t) == 56u, "C311 cre_tsk descriptor");
_Static_assert(offsetof(z8p_rtos_task_t, context) == 8u, "cre_tsk context");
_Static_assert(offsetof(z8p_rtos_task_t, entry) == 16u, "cre_tsk entry");
_Static_assert(offsetof(z8p_rtos_task_t, stack_bytes) == 32u, "cre_tsk stack");
_Static_assert(offsetof(z8p_rtos_task_t, processor) == 48u, "cre_tsk processor");
_Static_assert(offsetof(z8p_rtos_task_t, affinity) == 52u, "cre_tsk affinity");

typedef struct z8p_snapshot {
    uint32_t seq;
    uint32_t mode;
    uint64_t cv;
    uint8_t  result[Z8P_RESULT_BYTES];
    uint8_t  d[Z8P_D_BYTES];
    uint8_t  pre_d[8];
    uint8_t  r[Z8P_R_BYTES];
} z8p_snapshot_t;

_Static_assert(sizeof(z8p_bench_model_t) == Z8P_BOOT_BENCH_BYTES, "bench layout");
_Static_assert(offsetof(z8p_bench_model_t, ticks) == 0x28u, "bench ticks offset");
_Static_assert(sizeof(z8p_control_t) == 0x2000u, "control must end exactly at the task block");
_Static_assert(sizeof(z8p_af_trace_entry_t) == 52u, "AF trace entry layout");
_Static_assert(sizeof(z8p_af_ff_t) <= 64u, "AF feed-forward layout");
_Static_assert(offsetof(z8p_af_ff_t, src_slot) == 44u, "AF ff src_slot padding");
_Static_assert(sizeof(z8p_af_veto_t) == 32u, "AF veto record layout");
_Static_assert(offsetof(z8p_af_veto_t, cv) == 8u, "AF veto cv offset");
_Static_assert(offsetof(z8p_af_veto_t, margin) == 24u, "AF veto margin offset");
_Static_assert(Z8P_AF_FILE_CRC_OFF + 4u <= Z8P_AF_FILE_BYTES, "AF file layout");
_Static_assert(Z8P_AF_FILE_BYTES <= 0x400u, "AF file stays near 512 B");
_Static_assert(offsetof(z8p_control_t, latest_live_result) >= 0x300u, "live result slot");
_Static_assert(sizeof(z8p_snapshot_t) == Z8P_SNAP_BYTES, "snapshot layout");
_Static_assert(sizeof(z8p_snapshot_t) <= Z8P_SLOT_BYTES, "slot too large");
_Static_assert(Z8P_RING_SLOTS * Z8P_SLOT_BYTES <= 32768u, "ring too large");
_Static_assert(Z8P_RESULT_BYTES == 1808u, "result");
_Static_assert(Z8P_D_BYTES == 768u, "D");
_Static_assert(Z8P_R_BYTES == 964u, "R");
_Static_assert(offsetof(z8p_snapshot_t, result) == Z8P_SNAP_RESULT_OFF, "result off");
_Static_assert(offsetof(z8p_snapshot_t, d) == Z8P_SNAP_D_OFF, "D off");
_Static_assert(offsetof(z8p_snapshot_t, pre_d) == Z8P_SNAP_PRE_D_OFF, "pre_D off");
_Static_assert(offsetof(z8p_snapshot_t, r) == Z8P_SNAP_R_OFF, "R off");
_Static_assert(Z8P_DUMP_STATE_PTR_OFF + 8u == Z8P_DUMP_HEADER, "dump header");
_Static_assert(Z8P_DUMP_PREVIEW_OFF == Z8P_DUMP_HEADER, "dump preview off");
_Static_assert(Z8P_DUMP_SLOT_OFF == Z8P_DUMP_HEADER + 512u, "dump slot off");
_Static_assert(Z8P_DUMP_MAX_BYTES <= 0x8000u, "dump fits DMA alias");
_Static_assert(Z8P_BOOT_TOTAL < 1024u, "boot container stays below 1 KiB");
_Static_assert(Z8P_BOOT_BENCH_OFF + 2u * Z8P_BOOT_BENCH_BYTES ==
               Z8P_BOOT_PREVIEW_OFF, "boot bench/preview placement");
_Static_assert(Z8P_BOOT_PREVIEW_OFF + 2u * Z8P_BOOT_PREVIEW_BYTES ==
               Z8P_BOOT_TOTAL, "boot preview placement");

void z8p_result_hook(void *result, void *state);
void z8p_result_ctx(uint64_t sp, uint64_t daif, uint64_t lr);
/* Phase R19: single lock-free latest_box publisher used by Hook #1 (mode 2)
 * and by the Hook #5 Animal path (mode 1).  The mode word is written inside
 * the seqlock so CPU1 sees {result, cv, mode} atomically. */
int z8p_publish_latest_box(z8p_control_t *c, const uint8_t *r,
                           uint32_t mode, uint64_t cv);
void z8p_publish_hook(void *context);
void z8p_spawn_hook(void);
void z8p_publish_ctx(uint64_t sp, uint64_t daif, uint64_t lr);
void z8p_worker(void *arg);
void z8p_worker_once(void);

/* Stage 5B-2a: shared card/cache helpers and the worker-side crop entry.
 * z8p_crop_capture() performs no hot-hook work and never writes a live
 * AF/UI/image buffer; it only reads the resolved NV12 crop and writes our
 * own A:/B: Z8BR_CR<n>.BIN container. */
int z8p_card_write(const char *path, const uint8_t *buf, uint32_t len);
/* 04.64.00 dedicated-probe A:/B: emitter (PPL + NP2K only). */
int z8p_card_emit(const char *pa, const char *pb, uint8_t *buf,
                  uint32_t len);
void z8p_clean_invalidate(const void *buf, uint32_t len);
int z8p_crop_capture(uint32_t crop_no);
z8p_control_t *z8p_get_control(void);
uint8_t *z8p_get_dma(void);
uint8_t *z8p_get_scratch(void);

/* Exported only for host tests/audit; firmware uses the trampolines above. */
int z8p_task_alive(void);
int z8p_spawn_once(void);
/* Stage 6G-b6: CPU0-side liveness of the pinned CPU1 worker.  Reads the
 * heartbeat FIRST, dmb ish, then samples cntvct_el0, so a concurrent CPU1
 * heartbeat can never look like a warm-boot counter reset. */
int z8p_slim_alive(z8p_control_t *c);

/* 04.53.01 P0: freestanding CAS claim/release (no libatomic on bare metal),
 * the LiveView/standby silence gate, and authoritative Nikon kernel TCB
 * liveness.  z8p_task_registered() validates every address against the proven
 * DDR aperture; it never executes AT S1E1R / reads PAR_EL1. */
int z8p_atomic_claim(volatile uint32_t *p);
void z8p_atomic_release(volatile uint32_t *p);
void z8p_lv_touch(z8p_control_t *c);
int z8p_lv_on(const z8p_control_t *c);
int z8p_task_registered(uint32_t tid, uint64_t entry);

uint32_t z8p_crc32(const void *data, uint32_t len);
uint64_t z8p_read_cv(void);
int z8p_af_ptr_ok(uint64_t ptr);

/* Stage 6C-1: yielding millisecond sleep.  On firmware it calls the stock
 * Z8P_SLEEP(ms) so the single Cortex-A53 core is handed to the UI/AF tasks
 * (no 100% CPU spin while the tear selector waits one EVF DMA row burst).
 * Under Z8_PROBE_HOST_TEST it dispatches to z8p_test_wait_hook(ms * 1000) when
 * a tear-retry hook is installed, so the existing host unit tests stay
 * verbatim; otherwise it is a no-op. */
void z8p_sleep_ms(uint32_t ms);

/* Stage 6G-b5: set CPACR_EL1.FPEN=3 on the pinned secondary core before the
 * first NEON kernel call.  Task-init only, never on a hot hook. */
void z8p_enable_fp(void);

/* Stage 6G-b5: true when the calling context may legally call cre_tsk /
 * heap_alloc (DAIF.I clear, a valid TPIDR_EL1 PCB, preemption enabled). */
int z8p_smp_can_schedule(void);

#endif /* Z8_PROBE_H */
