/*
 * Stage L2-T1: Layer-2 precision tune + extended telemetry (Z8BR_L2AF.BIN).
 *
 * This is the proven Stage L2-P1 read-only dumper with exactly three surgical
 * additions:
 *   1. A one-shot, 7-word-guarded write of the runtime table entry 9
 *      (0xA0291FF0C): x1 96 -> 72, x2 96 -> 72, threshold 4992 -> 3744.
 *      The untouched original 32 entries are copied into the header BEFORE the
 *      patch, every snapshot re-reads table[9], and H_STATIC_FLAGS bit 0
 *      records that the patch was applied and verified.
 *   2. H_STATIC_FLAGS bit 1 records that the register-only AF-C deadband
 *      trampoline at 0x40DFBD6C (w20 = w13 * 12) is part of this image.
 *      The trampoline itself lives in z8_probe_hooks.S and touches only w20.
 *   3. A 16-slot snapshot policy that reserves ten slots for real state
 *      transitions (a3 full u32, table_idx, deadband D0/C4/C6, D[0] mode,
 *      D[2] active) and caps periodic bird-AF snapshots at six (>= 6 s apart).
 *      REC_SEQ and A+0x40/sub78 pixel jitter never consume a reserved slot.
 *
 * Every other Nikon DDR access is a direct, validated read:
 *   - pointer values are accepted only when
 *         ptr >= Z8P_L2_DDR_BASE && ptr <= Z8P_L2_DDR_END - 8 && (ptr & 3) == 0
 *     (under Z8P_L2_MOCK_DDR the same predicate also requires the pointer to
 *      fall inside the mock window, so the host/QEMU tests can never touch
 *      an unmapped byte).  A = base + 0x2A4 and B = base + 0x1404 are only
 *      4-byte aligned on real silicon; 64-bit loads at such addresses are
 *      assembled from two 32-bit loads, never issued as unaligned LDRs;
 *   - the only Nikon store in the entire module is the guarded three-word
 *     table[9] patch; there is no property getter call and no hook in
 *     AFSVC / PDAF / CONTAF / LENS.CMDS.
 *
 * The module lives in our private control page (state) plus one heap_alloc()
 * buffer (the file image itself).  The heap buffer is allocated by CPU1 once
 * and is never aliased with Z8P_DMA_VA, so an SD write cannot race the
 * boot/AF6B containers.
 *
 * File layout (little-endian, CRC32 at the very end over [0, len-4)):
 *
 *   0x000  header (0x798 B)   Z8BRL2AF, version 1
 *   0x078  runtime 0x38 table, first 32 entries (0x700 B, once, PRE-patch)
 *   0x778  bias bytes at 0xA037D1DD0 (0x20 B, once)
 *   0x798  up to 16 snapshots, 0x4A8 B each
 *   end-4  IEEE CRC32
 */
#ifndef Z8_PROBE_L2AF_H
#define Z8_PROBE_L2AF_H

#include <stdint.h>

#define Z8P_L2_MAGIC          "Z8BRL2AF"
#define Z8P_L2_VERSION        4u   /* R8: defocus telemetry at 0x7DC */
#define Z8P_L2_MAX_SNAPS      16u
#define Z8P_L2_SNAP_BYTES     0x4D8u
#define Z8P_L2_TABLE_ENTRIES  32u
#define Z8P_L2_TABLE_STRIDE   0x38u
#define Z8P_L2_TABLE_BYTES    (Z8P_L2_TABLE_ENTRIES * Z8P_L2_TABLE_STRIDE)
#define Z8P_L2_BIAS_BYTES     0x20u
#define Z8P_L2_H_ADAPT        0x798u   /* R2-Adapt header extension          */
/* R8: 0x7DC..0x820 is the read-only defocus telemetry block.  It replaces
 * the retired R7 LUT block in the SAME 68 bytes, so every snapshot and
 * every file offset below is unchanged.
 *   0x7DC magic "R8L1", 0x7E0 5 x s32 defocus words (0xA029EA0C0..+0x13),
 *   0x7F4 valid flag, 0x7F8 successful read count, 0x7FC..0x810 reserved 0,
 *   0x810 LiveView sampler frames, 0x814 last {mean | grad<<8},
 *   0x818 {eye_skips | chain_fails<<16}.
 * The five defocus words are captured read-only with the same validated DDR
 * predicate as every other L2 read; nothing in the AF/PDAF path is touched. */
#define Z8P_L2_H_R8           0x7DCu
#define Z8P_L2_H_R8_MAGIC     (Z8P_L2_H_R8 + 0x00u)
#define Z8P_L2_H_R8_DEFOCUS   (Z8P_L2_H_R8 + 0x04u)   /* 5 x s32 */
#define Z8P_L2_H_R8_VALID     (Z8P_L2_H_R8 + 0x18u)
#define Z8P_L2_H_R8_READS     (Z8P_L2_H_R8 + 0x1Cu)
#define Z8P_L2_H_R8_WORDS     5u
#define Z8P_L2_H_R8_MAGIC_VAL 0x314C3852u             /* "R8L1" */
#define Z8P_L2_H_LV_FRAMES    (Z8P_L2_H_R8 + 0x34u)   /* 0x810 */
#define Z8P_L2_H_LV_LAST      (Z8P_L2_H_R8 + 0x38u)   /* 0x814 */
#define Z8P_L2_H_LV_MISC      (Z8P_L2_H_R8 + 0x3Cu)   /* 0x818 */
#define Z8P_L2_DEFOCUS_VA     0xA029EA0C0ull
#define Z8P_L2_H_SNAPS        0x820u
#define Z8P_L2_HEADER         0x820u
#define Z8P_L2_FILE_BYTES     (Z8P_L2_HEADER + \
                               Z8P_L2_MAX_SNAPS * Z8P_L2_SNAP_BYTES + 4u)
#define Z8P_L2_POLL_MS        250u
#define Z8P_L2_ADAPT_POLL_MS  25u     /* coarse-to-fine feedback cadence    */
#define Z8P_L2_SNAP_GAP_MS    1000u   /* high-priority transition spacing  */
#define Z8P_L2_D2_GAP_MS      4000u   /* D[2] active edge rate limit       */
#define Z8P_L2_A3_GAP_MS      6000u   /* A3-alone rate limit (Run #14 fix) */
#define Z8P_L2_GEAR_GAP_MS    250u    /* mandatory adaptive-gear spacing   */
#define Z8P_L2_PERIODIC_MS    6000u   /* periodic bird-AF spacing          */
#define Z8P_L2_PERIODIC_MAX   6u      /* leave 10 slots reserved           */
#define Z8P_L2_IDLE_WRITE_MS  8000u   /* generous SD flush                  */
#define Z8P_L2_WRITE_GAP_MS   4000u   /* retry/idle write cooldown          */
#define Z8P_L2_MAX_WRITES     5u      /* 2 / 5 / 9 / 13 / 16 milestones     */

/* Coarse-to-fine adaptive PDAF window: three discrete 2-D gears.
 * Phase R14 reverts Gear 2 to the proven zero-hunting 56 x 104 height:
 * threshold 56*104/2 = 2912.  y1/y2 therefore stay stock 104 for ALL three
 * gears and are still written safely through the guarded table[9] write.
 * W = 2756 and H = 1836 (+0x24/+0x28) are the inert invalid-zone extents and
 * are NEVER touched by the guarded write. */
#define Z8P_L2_GEAR0_X        96u
#define Z8P_L2_GEAR1_X        72u
#define Z8P_L2_GEAR2_X        56u
#define Z8P_L2_GEAR0_Y        104u
#define Z8P_L2_GEAR1_Y        104u
#define Z8P_L2_GEAR2_Y        104u
#define Z8P_L2_GEAR_Y         104u   /* stock y1/y2, retained for R10 callers */
#define Z8P_L2_GEAR_W         2756u
#define Z8P_L2_GEAR_H         1836u
#define Z8P_L2_GEAR0_THR      ((Z8P_L2_GEAR0_X * Z8P_L2_GEAR0_Y) / 2u)
#define Z8P_L2_GEAR1_THR      ((Z8P_L2_GEAR1_X * Z8P_L2_GEAR1_Y) / 2u)
#define Z8P_L2_GEAR2_THR      ((Z8P_L2_GEAR2_X * Z8P_L2_GEAR2_Y) / 2u)
#define Z8P_L2_ADAPT_STABLE_MS   90u
#define Z8P_L2_ADAPT_COOLDOWN_MS 1500u
#define Z8P_L2_ADAPT_ERR_WIDEN   1800
#define Z8P_L2_ADAPT_ERR_TIGHTEN 800
#define Z8P_L2_ADAPT_STEP_MAX    900
#define Z8P_L2_FF_FRESH_MS       1000u
/* Phase R7 PDAF hold hysteresis; Phase R14 restores the proven anti-hunting
 * floor and raises the gear-change cooldown.  The camera state machine is
 * driven by the live mean_y / grad_x pair, not by a one-poll threshold:
 *   Gear 2 enter   mean >= 64 && grad >= 14 for 150 ms (Bird source only)
 *   Gear 2 hold    mean >= 48 && grad >= 8; drop only after 300 ms below
 *   Gear 0 enter   mean <  28 || grad <  4 for 300 ms (dark/plain wall)
 *   Gear 0 leave   mean >= 44 && grad >= 7 for 300 ms (never 0 -> 2)
 *   spacing        every gear change is >= 600 ms apart
 *   stale ff       age > 1000 ms -> hold the current gear
 *   instant widen  |err| > 1800 -> Gear 0 immediately (bypasses spacing, 0 ms).
 * Gear 2 is Bird-only; a full-frame (non-Bird) source is capped at Gear 1.
 * R14 Change #1 (Run #24 hunting fix): Gear 2 is 56 x 104 again (y1/y2 stay
 * at the stock 104) and the 64/48 clean indoor/forest floor replaces R12's
 * 52/40.  The 600 ms cooldown prevents the 72->56->72 ping-pong that Run #24
 * exposed while the urgent |err| > 1800 widen still fires at 0 ms. */
#define Z8P_L2_G2_ENTER_MEAN     64u
#define Z8P_L2_G2_ENTER_GRAD     14u
#define Z8P_L2_G2_ENTER_MS       150u
#define Z8P_L2_G2_HOLD_MEAN      48u
#define Z8P_L2_G2_HOLD_GRAD      8u
#define Z8P_L2_G2_HOLD_MS        300u
#define Z8P_L2_G0_ENTER_MEAN     28u
#define Z8P_L2_G0_ENTER_GRAD     4u
#define Z8P_L2_G0_ENTER_MS       300u
#define Z8P_L2_G0_LEAVE_MEAN     44u
#define Z8P_L2_G0_LEAVE_GRAD     7u
#define Z8P_L2_G0_LEAVE_MS       300u
#define Z8P_L2_GEAR_MIN_MS       600u
#define Z8P_L2_FF_EYE_GATE_MS    450u   /* R14: 200 -> 450 (Animal/People 10 Hz EYE survives 60 Hz FULL) */
#define Z8P_L2_FF_SRC_EYE        0u
#define Z8P_L2_FF_SRC_FULL       1u

/* Resolved read-only Layer-2 addresses (C3.11, verified in stage_l2_af_map). */
#define Z8P_L2_BASE_SLOT      0xA03751398ull  /* [0] = DSP-shared base       */
#define Z8P_L2_CTX_FRAME      0xA037D9650ull  /* frame ctx owning A/B        */
#define Z8P_L2_CTX_REC_SLOT   0xA034F7998ull  /* [0] = AFSVC parameter wrap  */
#define Z8P_L2_REC_BASE       0xA037513B0ull  /* 8 x 0x938 AF record table   */
#define Z8P_L2_REC_COUNT      0xA037513ACull  /* u16 slot count (mask 7)     */
#define Z8P_L2_D0             0xA03757080ull  /* D[0], 0xC0 B                */
#define Z8P_L2_D2             0xA03757280ull  /* D[2], 0x50 B                */
#define Z8P_L2_CONTAF         0xA037D3B10ull  /* AF-C / a3 controller, 0xA0  */
#define Z8P_L2_TABLE          0xA0291FD14ull  /* runtime 0x38 scaling table  */
#define Z8P_L2_TABLE09_INDEX  9u
#define Z8P_L2_TABLE09        (Z8P_L2_TABLE + \
                               (uint64_t)Z8P_L2_TABLE09_INDEX * \
                               (uint64_t)Z8P_L2_TABLE_STRIDE)
#define Z8P_L2_BIAS           0xA037D1DD0ull  /* 0x20 signed bias bytes      */
#define Z8P_L2_LENS0          0xA037D963Cull  /* s16 direct lens position    */
#define Z8P_L2_LENS1          0xA037D9640ull  /* u16 direct lens position    */
#define Z8P_L2_REC_STRIDE     0x938u
#define Z8P_L2_CTX_6D5C       0x6D5Cu
#define Z8P_L2_CTX_6A7C       0x6A7Cu
#define Z8P_L2_CTX_AF90       0x90u
#define Z8P_L2_CTX_A3         0x84u

/* Exact ARM64 hook site replaced by the L2-T1 build.  The stock instruction
 * is 0x531C6DB4 ("lsl w20, w13, #4"); the trampoline computes w13 * 12 and
 * returns to 0x40DFBD70 ("cbz w12, 0x40DFBDAC"). */
#define Z8P_L2_DEADBAND_SITE     0x40DFBD6Cull
#define Z8P_L2_DEADBAND_STOCK    0x531C6DB4u
#define Z8P_L2_DEADBAND_RESUME   0x40DFBD70ull

/* Host-test mirror of the register-only trampoline.  Never executed by the
 * firmware; the audit compares the real trampoline disassembly with this
 * exact formula.  86 * 12 = 1032; scaled by 188/288 = 673 (stock 898). */
#define Z8P_L2_DEADBAND_12X(w13) \
    ((uint32_t)(((uint32_t)(w13) << 3) + ((uint32_t)(w13) << 2)))
#define Z8P_L2_DEADBAND_STOCK_16X(w13) ((uint32_t)(w13) << 4)
#define Z8P_L2_DEADBAND_SCALED(base, d, n) \
    (((d) == 0u) ? (uint32_t)(base) : \
     ((uint32_t)((uint64_t)(uint32_t)(base) * (uint32_t)(n) / (uint32_t)(d))))

/* Real Nikon DDR window.  Every dereference must satisfy this predicate. */
#define Z8P_L2_DDR_BASE       0xA00000000ull
#define Z8P_L2_DDR_END        0xB00000000ull

/* Host / QEMU mock window: covers 0xA02900000..0xA04100000 (24 MiB), which
 * contains every fixed address above and any plausible resolved base/A/B. */
#define Z8P_L2_MOCK_BASE_VA   0xA02900000ull
#define Z8P_L2_MOCK_SPAN      0x01800000u

/* Header offsets. */
#define Z8P_L2_H_MAGIC        0x000u
#define Z8P_L2_H_VERSION      0x008u
#define Z8P_L2_H_HEADER       0x00Cu
#define Z8P_L2_H_SNAP_BYTES   0x010u
#define Z8P_L2_H_MAX_SNAPS    0x014u
#define Z8P_L2_H_COUNT        0x018u
#define Z8P_L2_H_WRITES       0x01Cu
#define Z8P_L2_H_BOOT_CNTVCT  0x020u
#define Z8P_L2_H_SMP_DIAG     0x028u
#define Z8P_L2_H_PTR_FLAGS    0x02Cu
#define Z8P_L2_H_BASE_PTR     0x030u
#define Z8P_L2_H_CTX_FRAME    0x038u
#define Z8P_L2_H_CTX_REC      0x040u
#define Z8P_L2_H_A_FRAME      0x048u
#define Z8P_L2_H_B_FRAME      0x050u
#define Z8P_L2_H_A_REC        0x058u
#define Z8P_L2_H_B_REC        0x060u
#define Z8P_L2_H_TABLE_IDX    0x068u
#define Z8P_L2_H_TABLE_VALID  0x06Cu
#define Z8P_L2_H_BIAS_VALID   0x070u
#define Z8P_L2_H_STATIC_FLAGS 0x074u
#define Z8P_L2_H_TABLE        0x078u
#define Z8P_L2_H_BIAS         0x778u
/* R2-Adapt extension at 0x798 (after the untouched table and bias). */
#define Z8P_L2_H_AD_CUR       0x798u
#define Z8P_L2_H_AD_MAX       0x79Cu
#define Z8P_L2_H_AD_TIGHTENS  0x7A0u
#define Z8P_L2_H_AD_REBOUNDS  0x7A4u
#define Z8P_L2_H_AD_DEFOCUS   0x7A8u
#define Z8P_L2_H_AD_FF_WIDENS 0x7ACu
#define Z8P_L2_H_AD_GUARD_FAIL 0x7B0u
#define Z8P_L2_H_AD_WRITES    0x7B4u
#define Z8P_L2_H_AD_MEAN_Y    0x7B8u
#define Z8P_L2_H_AD_GRAD_X    0x7BCu
#define Z8P_L2_H_AD_CV        0x7C0u
#define Z8P_L2_H_AD_FF_AGE_MS 0x7C4u
#define Z8P_L2_H_AD_OSC       0x7C8u
#define Z8P_L2_H_AD_VERSION   0x7CCu
#define Z8P_L2_H_AD_TABLE_X   0x7D0u
#define Z8P_L2_H_AD_RB_FAIL   0x7D4u
#define Z8P_L2_H_AD_TABLE_THR 0x7D8u
#define Z8P_L2_H_SNAPS        0x820u

/* H_STATIC_FLAGS bits.  Every R2-Adapt container self-documents both tunes. */
#define Z8P_L2_SF_TABLE09_PATCHED 0x00000001u  /* 7-word guard matched + R/B */
#define Z8P_L2_SF_DEADBAND_12X    0x00000002u  /* 4th hook installed          */
#define Z8P_L2_SF_ADAPTIVE_GEARS  0x00000004u  /* gear state machine live     */
#define Z8P_L2_SF_EXPECTED        0x00000007u

/* Pointer-summary flag bits (Z8P_L2_H_PTR_FLAGS). */
#define Z8P_L2_PF_CTX_MATCH   0x00000001u  /* ctx_frame == ctx_rec        */
#define Z8P_L2_PF_A_BASE      0x00000002u  /* A == base + 0x2A4           */
#define Z8P_L2_PF_B_BASE      0x00000004u  /* B == base + 0x1404          */
#define Z8P_L2_PF_A_NONNULL   0x00000008u
#define Z8P_L2_PF_B_NONNULL   0x00000010u
#define Z8P_L2_PF_A_VALID     0x00000020u  /* DDR bounds + 4-byte aligned  */
#define Z8P_L2_PF_B_VALID     0x00000040u
#define Z8P_L2_PF_BASE_VALID  0x00000080u
#define Z8P_L2_PF_CTX_VALID   0x00000100u
#define Z8P_L2_PF_REC_VALID   0x00000200u
#define Z8P_L2_PF_A_REC_EQ    0x00000400u  /* A == a_from_rec             */
#define Z8P_L2_PF_B_REC_EQ    0x00000800u  /* B == b_from_rec             */
#define Z8P_L2_PF_A_ALIGNED   0x00001000u  /* 4-byte aligned              */
#define Z8P_L2_PF_B_ALIGNED   0x00002000u

/* Snapshot reason bitmask.  BOX (0x08) and REC_SEQ (0x40) are retained for
 * parser compatibility but are NEVER trigger sources in L2-T1: pixel jitter
 * and record-slot churn must not consume the ten reserved slots. */
#define Z8P_L2_R_BOOT          0x0001u
#define Z8P_L2_R_D2_ACTIVE     0x0002u
#define Z8P_L2_R_AF_AREA       0x0004u
#define Z8P_L2_R_BOX           0x0008u
#define Z8P_L2_R_DEADBAND      0x0010u
#define Z8P_L2_R_A3            0x0020u
#define Z8P_L2_R_REC_SEQ       0x0040u
#define Z8P_L2_R_PERIODIC      0x0080u
#define Z8P_L2_R_TABLE         0x0100u
#define Z8P_L2_R_GEAR          0x0200u  /* adaptive gear change (R3)         */

/* High-priority mask: ten reserved slots (including BOOT) are only ever
 * consumed by these exact state transitions.  GEAR is mandatory in R3: any
 * 72->56 / 56->72 / 72->96 / 96->72 / 56->96 change must be logged at the
 * 250 ms spacing, not silently dropped behind the one-second generic gap. */
#define Z8P_L2_R_HIGH          (Z8P_L2_R_D2_ACTIVE | Z8P_L2_R_AF_AREA | \
                                Z8P_L2_R_DEADBAND | Z8P_L2_R_A3 | \
                                Z8P_L2_R_TABLE | Z8P_L2_R_GEAR)

/* Snapshot offsets. */
#define Z8P_L2_S_CNTVCT       0x000u
#define Z8P_L2_S_REASON       0x008u
#define Z8P_L2_S_REC_SLOT     0x00Cu  /* u16 */
#define Z8P_L2_S_FLAGS        0x00Eu  /* u16 = H_STATIC_FLAGS snapshot */
#define Z8P_L2_S_TABLE_IDX    0x010u
#define Z8P_L2_S_CTX_6D5C     0x014u
#define Z8P_L2_S_CTX_6A7C     0x018u
#define Z8P_L2_S_AF_ENABLED   0x01Cu
#define Z8P_L2_S_D0           0x020u  /* 0xC0 */
#define Z8P_L2_S_D2           0x0E0u  /* 0x50 */
#define Z8P_L2_S_A            0x130u  /* 0x160 */
#define Z8P_L2_S_B            0x290u  /* 0xC8 */
#define Z8P_L2_S_REC          0x358u  /* 0x58 slices */
#define Z8P_L2_S_CONTAF       0x3B0u  /* 0xA0 */
#define Z8P_L2_S_TABLE        0x450u  /* 0x38: runtime table[09] re-read */
#define Z8P_L2_S_AUX          0x488u  /* 0x20 direct error/lens sources */
/* R2-Adapt per-snapshot gear evidence block (snapshot = 0x4D8). */
#define Z8P_L2_SA_CUR         0x4A8u
#define Z8P_L2_SA_MAX         0x4ACu
#define Z8P_L2_SA_MEAN_Y      0x4B0u
#define Z8P_L2_SA_GRAD_X      0x4B4u
#define Z8P_L2_SA_CV          0x4B8u
#define Z8P_L2_SA_TIGHTENS    0x4BCu
#define Z8P_L2_SA_REBOUNDS    0x4C0u
#define Z8P_L2_SA_DEFOCUS     0x4C4u
#define Z8P_L2_SA_GUARD_FAIL  0x4C8u
#define Z8P_L2_SA_TABLE_X     0x4CCu
#define Z8P_L2_SA_TABLE_THR   0x4D0u
#define Z8P_L2_SA_FF_AGE_MS   0x4D4u

/* AF record slices inside Z8P_L2_S_REC. */
#define Z8P_L2_S_REC_158      0x000u  /* u64 rec+0x158 chosen stats ptr */
#define Z8P_L2_S_REC_1F0      0x008u  /* rec+0x1F0..0x208 (0x18)        */
#define Z8P_L2_S_REC_900      0x020u  /* rec+0x900..0x938 (0x38)        */

/* aux block offsets. */
#define Z8P_L2_AUX_STATE_PTR  0x00u   /* [0xA037D3B10+0x28]            */
#define Z8P_L2_AUX_STATE_14C  0x08u
#define Z8P_L2_AUX_LENS0      0x0Cu   /* s16 @0xA037963C               */
#define Z8P_L2_AUX_LENS1      0x0Eu   /* u16 @0xA0379640               */
#define Z8P_L2_AUX_A_C0       0x10u
#define Z8P_L2_AUX_A_C2       0x12u
#define Z8P_L2_AUX_A_C8       0x14u
#define Z8P_L2_AUX_STATE_3A   0x16u
#define Z8P_L2_AUX_STATE_3B   0x17u
#define Z8P_L2_AUX_FLAGS      0x18u
/* aux flag bits: which direct sources were readable. */
#define Z8P_L2_AUXF_STATE     0x00000001u
#define Z8P_L2_AUXF_LENS      0x00000002u
#define Z8P_L2_AUXF_A_C0C2    0x00000004u
#define Z8P_L2_AUXF_A_C8      0x00000008u

/* Per-controller private L2 state.  Appended to z8p_control_t.  Every
 * pre-existing field keeps its exact offset; L2-T1 fields are appended at the
 * end so the proven Part A/B/C control reads remain valid. */
typedef struct z8p_l2_state {
    uint64_t buf_raw;             /* heap_alloc base (firmware)             */
    uint64_t buf_ptr;             /* 8-byte aligned file image              */
    uint64_t mock_base;           /* host/QEMU mock DDR translation base    */
    uint64_t boot_cv;
    uint64_t last_poll_cv;
    uint64_t last_snap_cv;
    /* R11: the retired 64-bit, write-only last_write_cv slot keeps its 8-byte
     * footprint as the live Gear-X/Gear-Y mirror pair used by Hook #7.  The
     * dead low word is gone; every later offset and the 0x2000 control size
     * are unchanged. */
    struct {
        uint32_t table_x;         /* 56 = Gear 2, 72 = Gear 1, 96 = Gear 0 */
        uint32_t table_y;         /* 72 = Gear 2, 104 = Gear 0/1 (R11)    */
    } adapt;
    uint64_t last_write_try_cv;
    uint64_t r_base;
    uint64_t r_ctx_frame;
    uint64_t r_ctx_rec;
    uint64_t r_a_frame;
    uint64_t r_b_frame;
    uint64_t r_a_rec;
    uint64_t r_b_rec;
    uint32_t buf_bytes;
    uint32_t ready;
    uint32_t alloc_fail;
    uint32_t count;
    uint32_t writes;
    uint32_t last_written_count;
    uint32_t pending_reason;
    uint32_t last_reason;
    uint32_t table_done;
    uint32_t bias_done;
    uint32_t last_error;
    uint32_t r_ptr_flags;
    uint32_t r_table_idx;
    uint32_t r_ctx_6d5c;
    uint32_t r_ctx_6a7c;
    uint32_t r_af_enabled;
    uint32_t prev_d2_active;
    uint32_t prev_d0_mode;
    uint32_t prev_a3;             /* full u32 at CONTAF + 0x84               */
    uint32_t prev_rec_slot;
    uint16_t prev_78w;
    uint16_t prev_78h;
    uint16_t prev_8cw;
    uint16_t prev_8ch;
    uint16_t prev_a40[4];
    uint16_t prev_a8a[4];
    uint16_t prev_ad0;
    /* ---- Stage L2-T1 appended fields (old offsets unchanged) ---------- */
    uint32_t prev_c4;             /* A + 0xC4 deadband divisor              */
    uint32_t prev_c6;             /* A + 0xC6 deadband numerator            */
    uint32_t prev_table_idx;      /* rec + 0x1FC                            */
    uint32_t periodic_count;      /* <= Z8P_L2_PERIODIC_MAX                 */
    uint32_t static_flags;        /* H_STATIC_FLAGS                         */
    uint32_t table09_done;        /* guard evaluated exactly once           */
    uint32_t table09_patched;     /* guard matched, 3 stores verified       */
    uint32_t table09_writes;      /* exactly 3 on success, 0 otherwise      */
    uint32_t last_write_ok;       /* previous SD write succeeded            */
    uint64_t last_d2_cap_cv;      /* last D[2] edge snapshot                */
    /* ---- Phase R2-Adapt appended fields (old offsets unchanged) ------- */
    uint32_t adapt_cur_gear;      /* 0 = 96, 1 = 72, 2 = 56                */
    uint32_t adapt_max_gear;      /* coarse ceiling from the eye crop       */
    uint32_t adapt_stable_ms;     /* steady-state dwell                     */
    uint32_t adapt_last_ms;       /* previous adapt poll (ms)               */
    uint32_t adapt_last_poll_ms;  /* 25 ms gate                             */
    uint32_t adapt_init;          /* initial Gear 1 write done               */
    uint32_t adapt_tightens;      /* controlled 90 ms tighten count         */
    uint32_t adapt_rebounds;      /* oscillation rebound count              */
    uint32_t adapt_defocus_widens;/* |err| > 1800 instant widen count       */
    uint32_t adapt_ff_widens;     /* cur > max_gear feed-forward widen      */
    uint32_t adapt_guard_fail;    /* failed 7-word guard, zero writes       */
    uint32_t adapt_rb_fail;       /* readback mismatch after a guarded write*/
    uint32_t adapt_osc;           /* last oscillation verdict               */
    uint32_t adapt_writes;        /* total guarded u32 stores               */
    uint32_t adapt_ring_pos;      /* err[4] ring write index                */
    uint32_t adapt_samples;       /* valid ring samples (<= 4)              */
    int32_t  adapt_err[4];        /* CONTAF + 0x18 focus_err ring           */
    uint32_t adapt_cooldown[3];   /* cooldown_until[gear] in ms             */
    uint32_t ff_gear;             /* hysteretic Gear 0/1/2 from CPU1        */
    uint32_t ff_updates;          /* eye-crop quality publications          */
    uint32_t table_valid;         /* mirror of table_done for B2 poll       */
    uint32_t adapt_guard_block_until;
    /* Phase R5: last instant D[2]+0x44 was observed active.  This word was
     * the unused `adapt_pad` alignment filler in R4 and is repurposed in
     * place so the R5 control block still ends exactly at 0x2000. */
    uint32_t theme_last_active_ms;
    volatile uint64_t ff_pub;     /* {mean_y:8,grad_x:8,cv:16,ms:32}        */
    /* ---- Phase R3 appended fields (old offsets unchanged) ------------- */
    uint64_t last_a3_cap_cv;      /* A3-alone 6 s rate limit                */
    /* R7: source of the latest feed-forward quality sample.  Reuses the R3
     * "previous gear" word, which was only a snapshot-reason mirror; the
     * reason bit is now set directly when l2_apply_gear() succeeds. */
    uint32_t ff_src;              /* Z8P_L2_FF_SRC_EYE / _FULL              */
} z8p_l2_state_t;

struct z8p_control;

/* Firmware heap wrapper (z8_probe.c); host returns NULL and uses attach(). */
void *z8p_l2_heap_alloc(uint32_t bytes);

/* Attach a caller-owned file image (host / QEMU Part B).  The buffer must be
 * at least Z8P_L2_FILE_BYTES and 8-byte aligned; it is zeroed here.  The
 * mock_base is the host/QEMU address that aliases Z8P_L2_MOCK_BASE_VA. */
int z8p_l2_attach(struct z8p_control *c, void *buf, uint32_t bytes,
                  uint64_t mock_base);

/* Allocate the file image on CPU1 (heap_alloc) if not attached yet. */
int z8p_l2_init(struct z8p_control *c);

/* Drop all L2 state on a warm boot (never frees a previous power-on heap). */
void z8p_l2_reset(struct z8p_control *c);

/* One <=250 ms poll/capture/write opportunity.  Returns 1 when a snapshot
 * was captured or a file was written, else 0. */
int z8p_l2_poll(struct z8p_control *c);

/* One-shot table[09] 7-word guard + 3-word patch.  Public for the static
 * audit and the host guard test; only Z8P_L2_TABLE09 fields are ever stored.
 * In R2-Adapt this applies the current adaptive gear (initial Gear 1). */
int z8p_l2_table09_apply(struct z8p_control *c);

/* Coarse-to-fine adaptive PDAF window (R2-Adapt).
 * z8p_l2_adapt_poll() is called from the CPU1 worker; the gate is 25 ms and
 * every callback is non-blocking.  z8p_l2_adapt_poll_at() takes an explicit
 * millisecond clock for deterministic host/QEMU tests. */
int z8p_l2_adapt_poll(struct z8p_control *c);
int z8p_l2_adapt_poll_at(struct z8p_control *c, uint32_t now_ms);

/* Phase R20 Feature 2: class-explicit Gear 2 ceiling.  Returns 2 only for a
 * fresh EYE sample with live class 0..3; every non-eye / class>=4 source is
 * capped at 1 (72x104). */
uint32_t z8p_l2_r20_max_gear(const struct z8p_control *c, uint32_t ff_src,
                             uint32_t fresh);

/* CPU1 eye-crop quality publication (mean Y, horizontal gradient, cv).
 * Pure integer, dmb ish release, hysteretic max_gear update. */
void z8p_l2_ff_publish(struct z8p_control *c, uint32_t mean_y,
                       uint32_t grad_x, uint32_t cv, uint32_t now_ms);

/* Phase R7: full-frame LiveView source.  It is published only when the Bird
 * eye-crop source has not published within the last 200 ms.  The gear state
 * machine caps this source at Gear 1 (Gear 0 is still allowed). */
void z8p_l2_ff_publish_liveview(struct z8p_control *c, uint32_t mean_y,
                                uint32_t grad_x, uint32_t cv,
                                uint32_t now_ms);

/* Decode the last published feed-forward quality; returns 1 when fresh.  The
 * source is available separately so the caller can apply the 200 ms rule. */
int z8p_l2_ff_read(struct z8p_control *c, uint32_t now_ms,
                   uint32_t *mean_y, uint32_t *grad_x, uint32_t *cv,
                   uint32_t *age_ms);
uint32_t z8p_l2_ff_source(const struct z8p_control *c);


/* Exact gear geometry: index 0 -> 96, 1 -> 72, 2 -> 56. */
uint32_t z8p_l2_gear_x(uint32_t gear);
uint32_t z8p_l2_gear_y(uint32_t gear);
uint32_t z8p_l2_gear_thr(uint32_t gear);

/* Phase R5: pure adaptive AF-box colour mapping and the lock-free state
 * update.  z8p_r5_theme_step_at() is the exact state machine used by the
 * firmware (and by the host ASan suite) and takes an explicit millisecond
 * clock.  z8p_r5_color_for_table_x() maps the LIVE table[09].x word:
 *     56 -> Z8P_R5_AF_COLOR_CYAN, 96 -> Z8P_R5_AF_COLOR_PINK,
 *     72/anything else -> Z8P_R5_AF_COLOR_STOCK.
 * The step publishes 0 (100% stock) unless table_idx == 9, table[09] is
 * patched and D[2]+0x44 is active now or was active < 500 ms ago. */
uint32_t z8p_r5_color_for_table_x(uint32_t table_x);
void z8p_r5_theme_step_at(struct z8p_control *c, uint32_t table_idx,
                          uint32_t d2_active, uint32_t now_ms);

/* Build the header + CRC in place and write A:/B:\\Z8BR_L2AF.BIN. */
int z8p_l2_write(struct z8p_control *c);

/* Build header/CRC in place; returns the exact byte length (0 on error). */
uint32_t z8p_l2_build(struct z8p_control *c);

/* Exact pointer predicate used before every dereference. */
int z8p_l2_ptr_ok(uint64_t ptr);

#ifdef Z8_PROBE_HOST_TEST
/* Test-only: force one snapshot with the supplied reason mask. */
int z8p_l2_capture(struct z8p_control *c, uint32_t reason);

/* Verification-only: run one 25 ms adaptive step at an explicit millisecond
 * clock, then capture.  Production code never calls this. */
int z8p_l2_capture_at(struct z8p_control *c, uint32_t reason, uint32_t now_ms);
/* 04.53.01 P0: exercise the otherwise-static l2_static_capture() NULL path. */
void z8p_l2_static_capture_test(struct z8p_control *c);
#endif

#endif /* Z8_PROBE_L2AF_H */
