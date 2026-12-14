/*
 * Phase R2-Adapt (04.52.r2): 100% read-only People + live Bird multi-record
 * probe (A:\Z8BR_B2P.BIN), version 2.
 *
 * Two hot hooks feed this module:
 *
 *   #5  0x40DFF66C  stock 0x880240B9 "ldr w8, [x20]"
 *       Bird (w8 == 2) keeps the exact stock path: the fast trampoline is
 *       four instructions, zero stack and zero memory writes.
 *       People/Animal/Auto (w8 != 2) call z8p_b2_people_tap(result, af_state)
 *       and then resume at 0x40DFF69C.
 *
 *   #6  0x410F2F38  stock 0x52836508 "mov w8, #0x1B28"   (NEW in R2-Adapt)
 *       This is the live Bird mode-2 alias-record loop tail inside
 *       0x410F0BA0: at this VA x26 = Bird post-processor ctx (0xA04842B00),
 *       w20 = mode (must be 2), x24 = number of alias records just built
 *       (0..12).  The trampoline calls
 *           z8p_b2_cand_tap(ctx, count, mode, cand26, pool)
 *       only for mode 2, replays the displaced mov and resumes at
 *       0x410F2F3C.  The old 0x410FD2F4 site is restored to stock because
 *       Run #13 measured cand_calls == 0 there on 241 live Bird AF frames.
 *
 * Both taps are pure readers: they never store to the Nikon result,
 * af_state or candidate container.  They take a non-blocking try_lock and
 * drop the sample if the background SD writer is copying the image; they
 * never spin and never allocate.
 *
 * Run #13 fixes:
 *   - a part slot is active ONLY when w != 0 && h != 0 && flag == 0;
 *   - idle background placeholders (class 6, valid 0, type 7) are counted in
 *     idle_bg_skipped and never consume a People slot;
 *   - slots 0..1 = first 2 non-idle non-bird frames (>= 200 ms apart);
 *     slots 2..7 = valid/at-least-one-active-part frames (>= 250 ms apart);
 *     slots 8..15 = STRICTLY multi-part (>= 2 active parts, >= 250 ms apart),
 *     evicting only lower popcount inside 8..15;
 *   - the runtime 15-word class table at 0xA029D7230 is read from poll as
 *     soon as the L2 table is live, so class_table_valid is always captured.
 *
 * File layout (little-endian, IEEE CRC32 over [0, len-4) at the very end):
 *
 *   0x000  header              0x100
 *   0x100  16 x People rec     0x210 each (0x100 metadata + header+rec0)
 *   0x2200  8 x Bird rec       0x830 each (0x030 metadata + 8 x 0x100 raw)
 *   0x6380  R5 telemetry      0xB30 (Z8R5REID + land5 + 26-slot dump +
 *                                  0x7E0 Z8R5THM theme/cand26 block +
 *                                  0x83C R8 rescue/LiveView block +
 *                                  0x880 R9 zero-blind-spot tail +
 *                                  0x890 R14 GV380T paint-colour probe:
 *                                  32 B "GR14" header + 20 x 32 B table)
 *   0x6EB4  IEEE CRC32
 *
 * Phase R14 (04.52.rE) grows the container to exactly 28,340 B and the ReID
 * section to 0xB30.  The retired R10 Region-6 / R11 all-slot / R12 Layer-1
 * blocks are replaced by the 100% read-only GV380T paint-colour + caller-LR
 * table captured at Hook #7 (0x402115F8).  The capture-image stride is
 * 0x6F00 (28,416 B, 64-byte aligned), so RAM consumption grows by exactly
 * 1,792 B per image (two images) on the CPU1 heap.
 */
#ifndef Z8_PROBE_B2P_H
#define Z8_PROBE_B2P_H

#include <stdint.h>

#define Z8P_B2P_MAGIC          "Z8BRB2P6"
#define Z8P_B2P_VERSION        6u
#define Z8P_B2P_HEADER         0x100u
#define Z8P_B2P_PEOPLE_MAX     16u
#define Z8P_B2P_CAND_MAX       8u
#define Z8P_B2P_PEOPLE_REC     0x210u
#define Z8P_B2P_CAND_REC       0x830u
#define Z8P_B2P_PEOPLE_OFF     0x100u
#define Z8P_B2P_CAND_OFF       (Z8P_B2P_PEOPLE_OFF + \
                                Z8P_B2P_PEOPLE_MAX * Z8P_B2P_PEOPLE_REC)
/* Phase R3: one trailing telemetry section for Sticky Multi-Bird ReID and the
 * CPU1 land5 shadow record.  All pre-R3 section offsets are unchanged.
 * Phase R4 grows the same trailing section to 0x800 B: the four Run #15
 * root-cause fixes append coast_holds, the prototype histogram, the three
 * CPU1 histogram counters and the read-only upstream 26-slot candidate dump
 * (8 x 0x50 B).  No other section moves.
 * Phase R5 grows the SAME section to 0x840 B.  Every R3/R4 offset is
 * unchanged; the R5 block occupies 0x7E0..0x83C, i.e. the previous 32-byte
 * zero tail plus one 64-byte extension.  This is the smallest clean layout
 * that carries all 72 B of R5 telemetry (56 B theme + 16 B cand26 skips)
 * while keeping the file compact at 27,588 B. */
#define Z8P_B2P_REID_OFF       (Z8P_B2P_CAND_OFF + \
                                Z8P_B2P_CAND_MAX * Z8P_B2P_CAND_REC)
/* R8 appends one 0x44-byte cand26-rescue / LiveView telemetry block at 0x83C.
 * Every R3/R4/R5 offset is unchanged.  R9 appends a further 0x10 bytes at
 * 0x880 (the cand26 decode-reject breakdown).  R14 replaces the retired R10
 * Region-6 / R11 all-slot / R12 Layer-1 tails with the 0x2A0-byte "GR14"
 * GV380T paint-colour + caller-LR block at 0x890, making the section 0xB30
 * and the file 28,340 B.  The capture image stride is 0x6F00 (28,416 B),
 * 64-byte aligned and large enough for the new file. */
#define Z8P_B2P_REID_BYTES     0xB80u
#define Z8P_B2P_FILE_BYTES     (Z8P_B2P_REID_OFF + \
                                Z8P_B2P_REID_BYTES + 4u)
/* 64-byte aligned stride between the capture image and the file image.
 * Must be >= Z8P_B2P_FILE_BYTES: 0x7000 (28,672 B) fits the R15 file
 * (28,420 B) plus the 16-byte GV scratch tail. */
#define Z8P_B2P_IMAGE_STRIDE   0x7000u

/* People record: 0x100 metadata + 0x110 (result header + rec0). */
#define Z8P_B2P_P_TICK_MS       0x000u
#define Z8P_B2P_P_MODE          0x004u
#define Z8P_B2P_P_SEQ           0x008u
#define Z8P_B2P_P_PART_MASK     0x00Cu
#define Z8P_B2P_P_AF_STATUS     0x010u
#define Z8P_B2P_P_AF_VALID      0x014u
#define Z8P_B2P_P_RESULT_VA     0x018u
#define Z8P_B2P_P_AF_VA         0x020u
#define Z8P_B2P_P_REC_COUNT     0x028u
#define Z8P_B2P_P_REC_VALID     0x02Cu
#define Z8P_B2P_P_REC_CLASS     0x030u
#define Z8P_B2P_P_REC_TYPE      0x034u
#define Z8P_B2P_P_REC_SCORE     0x038u
#define Z8P_B2P_P_HEADER_SEQ    0x03Cu
#define Z8P_B2P_P_DATA          0x100u

/* Bird record: 0x30 metadata + 8 raw 0x100 source records.
 * Raw layout: raw[0x000] = rec0 (ctx+0x1B38), raw[0x100 + i*0x100] =
 * alias record i (ctx+0x1C38 + i*0x100).  Each raw record is the exact
 * Nikon Bird post-processor record (six 0x14 part descriptors at +0x20). */
#define Z8P_B2P_C_TICK_MS       0x000u
#define Z8P_B2P_C_COUNT         0x004u
#define Z8P_B2P_C_MODE          0x008u
#define Z8P_B2P_C_SEQ           0x00Cu
#define Z8P_B2P_C_ACTIVE        0x010u
#define Z8P_B2P_C_DISTINCT      0x014u
#define Z8P_B2P_C_RECORDS       0x018u
#define Z8P_B2P_C_PRIMARY       0x01Cu
#define Z8P_B2P_C_CONTAINER_VA  0x020u
#define Z8P_B2P_C_CTX_VA        0x028u
#define Z8P_B2P_C_DATA          0x030u

/* Header offsets. */
#define Z8P_B2P_H_MAGIC         0x000u
#define Z8P_B2P_H_VERSION       0x008u
#define Z8P_B2P_H_HEADER        0x00Cu
#define Z8P_B2P_H_FILE_BYTES    0x010u
#define Z8P_B2P_H_PEOPLE_REC    0x014u
#define Z8P_B2P_H_CAND_REC      0x018u
#define Z8P_B2P_H_PEOPLE_MAX    0x01Cu
#define Z8P_B2P_H_CAND_MAX      0x020u
#define Z8P_B2P_H_PEOPLE_COUNT  0x024u
#define Z8P_B2P_H_CAND_COUNT    0x028u
#define Z8P_B2P_H_PEOPLE_NZ     0x02Cu
#define Z8P_B2P_H_PEOPLE_CALLS  0x030u
#define Z8P_B2P_H_CAND_CALLS    0x038u
#define Z8P_B2P_H_MODE_COUNTS   0x040u
#define Z8P_B2P_H_CLASS_VALID   0x060u
#define Z8P_B2P_H_CLASS_TABLE   0x064u
#define Z8P_B2P_H_PEOPLE_SEQ    0x0A0u
#define Z8P_B2P_H_CAND_SEQ      0x0A4u
#define Z8P_B2P_H_IDLE_SKIPPED  0x0A8u   /* u64 */
#define Z8P_B2P_H_CAND_HOOK_VA  0x0B0u   /* u64 */
#define Z8P_B2P_H_CAND_ACTIVE   0x0B8u
#define Z8P_B2P_H_CAND_DISTINCT 0x0BCu
#define Z8P_B2P_H_CAND_RECORDS  0x0C0u
#define Z8P_B2P_H_PEOPLE_MULTI  0x0C4u
#define Z8P_B2P_H_PEOPLE_VALID  0x0C8u
#define Z8P_B2P_H_CLASS_READS   0x0CCu
#define Z8P_B2P_H_PEOPLE_USED   0x0D0u
/* R3 header counters (fits the existing 0x100-byte header). */
#define Z8P_B2P_H_REID_LOCKS    0x0D8u   /* u64 */
#define Z8P_B2P_H_REID_SWAPS    0x0E0u   /* u64 */
#define Z8P_B2P_H_REID_EYE      0x0E8u   /* u64 */
#define Z8P_B2P_H_REID_COAST    0x0F0u   /* u64 */
#define Z8P_B2P_H_REID_REJECTS  0x0F8u   /* u64 */

/* R3 trailing telemetry section (Z8P_B2P_REID_OFF).  The magic is
 * "Z8R4REID" from R4 on; every R3 field offset below is unchanged. */
#define Z8P_R3_MAGIC            0x000u   /* "Z8R4REID" */
#define Z8P_R3_VERSION          0x008u
#define Z8P_R3_BYTES            0x00Cu
#define Z8P_R3_LOCKS            0x010u   /* u64 */
#define Z8P_R3_SWAPS            0x018u   /* u64 */
#define Z8P_R3_EYE_PROMOTES     0x020u   /* u64 */
#define Z8P_R3_COAST_RECOVERIES 0x028u   /* u64 */
#define Z8P_R3_REJECTS          0x030u   /* u64 */
#define Z8P_R3_RELEASES         0x038u   /* u64 */
#define Z8P_R3_LOCK_MS          0x040u
#define Z8P_R3_LAST_K           0x044u
#define Z8P_R3_BODY_W           0x048u
#define Z8P_R3_BODY_H           0x04Cu
#define Z8P_R3_CX               0x050u   /* i32 */
#define Z8P_R3_CY               0x054u
#define Z8P_R3_VX               0x058u   /* i32 px/s */
#define Z8P_R3_VY               0x05Cu
#define Z8P_R3_HIST_VALID       0x060u
#define Z8P_R3_HIST_MS          0x064u
#define Z8P_R3_HIST_COUNT       0x068u
#define Z8P_R3_HIST_BOXES       0x06Cu   /* 4 x 4 u16 (cx,cy,w,h, post-proc) */
#define Z8P_R3_HISTS            0x08Cu   /* 4 x 24 u16, normalized to 256 */
#define Z8P_R3_COST             0x14Cu   /* dsp,scale,app,eye u16 x4 */
#define Z8P_R3_LAST_SCORE       0x154u
#define Z8P_R3_P3_PTR_BEFORE    0x158u   /* u64 */
#define Z8P_R3_P3_BOX_BEFORE    0x160u   /* 6 x u16 raw consumer P3 */
#define Z8P_R3_P3_PTR_AFTER     0x170u
#define Z8P_R3_P3_BOX_AFTER     0x178u
#define Z8P_R3_LAND5_RUNS       0x188u   /* u64 */
#define Z8P_R3_LAND5_OK         0x190u   /* u64 */
#define Z8P_R3_LAND5_MODE0      0x198u
#define Z8P_R3_LAND5_MODE1      0x19Cu
#define Z8P_R3_LAND5_COUNT      0x1A0u
#define Z8P_R3_LAND5_LAST_SEQ   0x1A4u
#define Z8P_R3_LAND5_REC        0x1B0u   /* 8 x 0x60 */
#define Z8P_R3_LAND5_REC_BYTES  0x60u
#define Z8P_R3_LAND5_MAX        8u

/* land5 shadow record. */
#define Z8P_R3_L5_SEQ           0x00u
#define Z8P_R3_L5_MODE          0x04u
#define Z8P_R3_L5_CLS           0x08u
#define Z8P_R3_L5_OK            0x0Cu
#define Z8P_R3_L5_RUNS          0x10u
#define Z8P_R3_L5_INFER_US      0x14u
#define Z8P_R3_L5_FACE          0x18u   /* cx,cy,w,h u16 */
#define Z8P_R3_L5_EXPANDED      0x20u   /* x,y,w,h u32 (preview coords) */
#define Z8P_R3_L5_PTS           0x30u   /* 10 x i32 Q12 */

/* R4 appended telemetry (inside the same 0x800-byte Z8R4REID section).
 * offset 0x4B0 is immediately after the last R3 land5 record
 * (0x1B0 + 8 * 0x60 = 0x4B0). */
#define Z8P_R4_COAST_HOLDS      0x4B0u   /* u64 active rec0 coast overwrites  */
#define Z8P_R4_AF_DROP_LIMIT_MS 0x4B8u  /* u32 == Z8P_R4_AF_DROP_MS (500)     */
#define Z8P_R4_AF_DROP_AGE_MS   0x4BCu   /* u32 ms since the last active D[2]  */
#define Z8P_R4_SAVED_VALID      0x4C0u   /* u32 saved prototype record valid   */
#define Z8P_R4_SAVED_CX         0x4C4u   /* i32 saved prototype centre         */
#define Z8P_R4_SAVED_CY         0x4C8u
#define Z8P_R4_PROTO_VALID      0x4CCu   /* u32 locked-bird prototype valid    */
#define Z8P_R4_PROTO_HIST       0x4D0u   /* 24 x u16 normalized proto histogram*/
#define Z8P_R4_PROTO_END        0x500u
#define Z8P_R4_HIST_RUNS        0x500u   /* u64 CPU1 histogram worker runs     */
#define Z8P_R4_HIST_OK          0x508u   /* u64 requests that produced bins    */
#define Z8P_R4_HIST_CHAIN_FAIL  0x510u   /* u64 crop-chain select failures     */
#define Z8P_R4_CAND26_VA        0x518u   /* u64 caller [orig_sp+0x78] pointer  */
#define Z8P_R4_CAND26_CALLS     0x520u   /* u32 read-only 26-slot inspects     */
#define Z8P_R4_CAND26_ACTIVE    0x524u   /* u32 active slots on the last call  */
#define Z8P_R4_CAND26_SLOTS     0x528u   /* u32 snapshots stored (<= 8)        */
#define Z8P_R4_CAND26_IDX       0x530u   /* 8 x u8 slot index + 8 pad          */
#define Z8P_R4_CAND26_STATUS    0x540u   /* 8 x u32 stock status word          */
#define Z8P_R4_CAND26_SNAPS     0x560u   /* 8 x 0x50 raw active slot snapshots */
#define Z8P_R4_CAND26_SNAP_BYTES 0x50u
#define Z8P_R4_CAND26_MAX       8u
#define Z8P_R4_CAND26_END       (Z8P_R4_CAND26_SNAPS + \
                                 Z8P_R4_CAND26_MAX * Z8P_R4_CAND26_SNAP_BYTES)

/* Phase R5 appended telemetry block, inside the same Z8R5REID section.
 * 0x7E0 was the 32-byte zero tail of the R4 0x800-byte section; the file
 * image carries one extra 64-byte line so every field below is 8-aligned
 * and the R5 file stays a compact 27,588 B with a CRC32 at the end. */
#define Z8P_R5_MAGIC            0x7E0u   /* "Z8R5THM" */
#define Z8P_R5_AF_COLOR         0x7E8u   /* u32 0xRRGGBBAA / 0 stock        */
#define Z8P_R5_THEME_CALLS      0x7ECu   /* u32 index 50/54/60 while active */
#define Z8P_R5_THEME_TOTAL_CALLS 0x7F0u  /* u32 EVERY type-0 colour lookup  */
#define Z8P_R5_THEME_HITS       0x7F4u   /* 3 x u32: index 50, 54, 60      */
#define Z8P_R5_THEME_LR         0x800u   /* 4 x u64 packed (idx, caller)   */
#define Z8P_R5_CAND26_RAW_VA    0x820u   /* u64 exact [orig_sp+0x78] word   */
#define Z8P_R5_CAND26_SEEN      0x828u   /* u32 every cand26 tap call       */
#define Z8P_R5_CAND26_NULL      0x82Cu   /* u32 cand26 == 0                 */
#define Z8P_R5_CAND26_BAD_PTR   0x830u   /* u32 ptr_ok() rejected           */
#define Z8P_R5_CAND26_LOCK_BUSY 0x834u   /* u32 try_lock() failed           */
#define Z8P_R5_CAND26_NO_CAP    0x838u   /* u32 cap_ptr == 0                */
#define Z8P_R5_THEME_END        0x83Cu
/* Phase R8 cand26-rescue / full-frame LiveView telemetry.  This block
 * replaces the retired R7 LUT block and carries the exact 26-slot rescue
 * evidence plus the proven LiveView sampler counters.
 *
 * Grade-A re-layout (same 0x44-byte block, file stays 27,652 B):
 *   0x848 was lv_misc in the first R8 draft; the eye-skip / chain-fail
 *   counters remain in the L2 header, so this word is now the mandatory
 *   0-ms D[0]+0x04 override counter.  cand26_rescues is u32 (a 64-bit
 *   rescue count is unreachable), which makes room for pool_va and the
 *   decoded P3/P0 boxes without growing the file.  releases/lock_ms live
 *   in the unchanged Z8R5REID block at +0x038/+0x040. */
#define Z8P_R8_MAGIC            0x83Cu   /* "R8B1"                          */
#define Z8P_R8_MAGIC_VAL        0x31423852u
#define Z8P_R8_LV_FRAMES        0x840u   /* full-frame Y sampler frames      */
#define Z8P_R8_LV_LAST          0x844u   /* mean | grad<<8                   */
#define Z8P_R8_MODE_OVERRIDES   0x848u   /* u32 0-ms D[0]+0x04 != 6 releases */
#define Z8P_R8_RESCUES          0x84Cu   /* u32 successful cand26 rescues    */
#define Z8P_R8_OBJ_OK           0x850u   /* u32 valid primary obj_va         */
#define Z8P_R8_OBJ_MULTI        0x854u   /* u32 taps with >1 distinct obj    */
#define Z8P_R8_OBJ_BAD          0x858u   /* u32 rejected primary obj_va      */
#define Z8P_R8_POOL_CAL_OK      0x85Cu   /* u32 runtime calibration agreed   */
#define Z8P_R8_DENOM_W          0x860u   /* u16 0xA04851C84+4 (s16)          */
#define Z8P_R8_DENOM_H          0x862u   /* u16 0xA04851C84+6 (s16)          */
#define Z8P_R8_POOL_VA          0x864u   /* u64 saved Hook-#6 x1 pool base   */
#define Z8P_R8_P3               0x86Cu   /* 5 x u16 mapped P3 cx,cy,w,h,score*/
#define Z8P_R8_P3_WORDS         5u
#define Z8P_R8_P0               0x876u   /* 5 x u16 mapped P0 cx,cy,w,h,score*/
#define Z8P_R8_P0_WORDS         5u
#define Z8P_R8_END              0x880u

/* Phase R9 zero-blind-spot diagnostic tail (0x880..0x890).  Every rejected
 * b2_r8_obj_box() decode is attributed to exactly one of the three predicates
 * the stock accessor applies, and the last failing object header is captured
 * verbatim so a single-run capture identifies the real-silicon bug instead of
 * requiring another firmware iteration. */
#define Z8P_R9_CAND26_BAD_CLS      0x880u  /* u32 class != 2/3 (Bird)      */
#define Z8P_R9_CAND26_BAD_POS      0x884u  /* u32 m_pos not in {0,1,2}     */
#define Z8P_R9_CAND26_BAD_SZ       0x888u  /* u32 m_sz not 1/2 or w/h == 0 */
#define Z8P_R9_CAND26_LAST_BAD_RAW 0x88Cu  /* (cls&0xFFFF)|pos<<16|sz<<24  */
#define Z8P_R9_END                 0x890u

/* Phase R19: compact 0x100-byte (64 x u32) telemetry tail at 0x890.
 *
 * The R14/R15 GR15 paint table, the R15T block and the R16T block are
 * retired.  R19T logs:
 *   - Hook #7 live + T_split shadow vote metrics and the 8-bin histogram;
 *   - Hook #8 (0x40DFFC78) raw-error coast metrics;
 *   - the live visual seqlock;
 *   - the Bird/Animal Slim NEON counters and the Bird reject mask.
 *
 * The state itself lives in z8p_control_t.r19 (240 B); this block is only the
 * read-only export image built by z8p_b2_build().  Version 4 adds the two
 * live 3x3 grid-consensus words at 0x964/0x968 and mirrors the post-boot
 * adaptive Gear state (0x96C/0x970/0x974) so a real-camera run can see Gear
 * activity after the one-shot Z8BRL2.BIN write.  Everything from 0x978 to
 * 0xB80 stays zero-filled so Z8BR_B2P.BIN is still exactly 28,420 B. */
#define Z8P_R19_T_MAGIC_OFF          0x890u
#define Z8P_R19_T_VERSION_OFF        0x894u
#define Z8P_R19_T_SIZE_OFF           0x898u
#define Z8P_R19_T_VOTE_CALLS_OFF     0x89Cu
#define Z8P_R19_T_VOTE_N2_CALLS_OFF  0x8A0u
#define Z8P_R19_T_VOTE_SPLITS_OFF    0x8A4u
#define Z8P_R19_T_VOTE_OVERRIDES_OFF 0x8A8u
#define Z8P_R19_T_VOTE_MAXN_OFF      0x8ACu
#define Z8P_R19_T_VOTE_LASTN_OFF     0x8B0u
#define Z8P_R19_T_VOTE_LAST_T_OFF    0x8B4u
#define Z8P_R19_T_VOTE_T_MAX_OFF     0x8B8u
#define Z8P_R19_T_VOTE_PREV_POS_OFF  0x8BCu
#define Z8P_R19_T_VOTE_PREV_VALID_OFF 0x8C0u
#define Z8P_R19_T_VOTE_LAST_OUT_OFF  0x8C4u
#define Z8P_R19_T_VOTE_MAX_SPREAD_OFF 0x8C8u
#define Z8P_R19_T_VOTE_LAST_SPREAD_OFF 0x8CCu
#define Z8P_R19_T_VOTE_N2_SUM_OFF    0x8D0u
#define Z8P_R19_T_VOTE_SHADOW_SPLITS_OFF 0x8D4u
#define Z8P_R19_T_VOTE_SHADOW_OVERRIDES_OFF 0x8D8u
#define Z8P_R19_T_VOTE_SHADOW_LAST_OUT_OFF 0x8DCu
#define Z8P_R19_T_VOTE_SPREAD_HIST_OFF 0x8E0u   /* 8 x u32 */
#define Z8P_R19_T_COAST_CALLS_OFF    0x900u
#define Z8P_R19_T_COAST_HOLDS_OFF    0x904u
#define Z8P_R19_T_COAST_RELEASES_OFF 0x908u
#define Z8P_R19_T_COAST_RUN_OFF      0x90Cu
#define Z8P_R19_T_COAST_MIN_ERR_OFF  0x910u
#define Z8P_R19_T_COAST_MAX_ERR_OFF  0x914u
#define Z8P_R19_T_COAST_LAST_RAW_OFF 0x918u
#define Z8P_R19_T_COAST_LAST_OUT_OFF 0x91Cu
#define Z8P_R19_T_COAST_LAST_T_OFF   0x920u
#define Z8P_R19_T_VIS_GEAR_OFF       0x924u
#define Z8P_R19_T_VIS_DB_OFF         0x928u
#define Z8P_R19_T_VIS_CX_OFF         0x92Cu
#define Z8P_R19_T_VIS_CY_OFF         0x930u
#define Z8P_R19_T_BIRD_REJECT_MASK_OFF 0x934u
#define Z8P_R19_T_ANIMAL_MODE_CALLS_OFF 0x938u
#define Z8P_R19_T_ANIMAL_CLASS2_CALLS_OFF 0x93Cu
#define Z8P_R19_T_ANIMAL_GATE_PASS_OFF 0x940u
#define Z8P_R19_T_ANIMAL_WORKER_RUNS_OFF 0x944u
#define Z8P_R19_T_ANIMAL_WRITE_P4_OFF 0x948u
#define Z8P_R19_T_ANIMAL_WRITE_P0_OFF 0x94Cu
#define Z8P_R19_T_NEON_RUNS_OFF      0x950u
#define Z8P_R19_T_NEON_LAST_US_OFF   0x954u
#define Z8P_R19_T_CRC_SKIPS_OFF      0x958u
#define Z8P_R19_T_ANIMAL_P1_RUNS_OFF 0x95Cu
#define Z8P_R19_T_ANIMAL_WRITE_P1_OFF 0x960u
#define Z8P_R19_T_VOTE_GRID_OK_OFF   0x964u
#define Z8P_R19_T_VOTE_GRID_CELLS_OFF 0x968u
#define Z8P_R19_T_L2_TIGHTENS_OFF    0x96Cu
#define Z8P_R19_T_L2_WIDENS_WRITES_OFF 0x970u
#define Z8P_R19_T_L2_STATE_FF_OFF    0x974u
#define Z8P_R19_T_RESERVED_OFF       0x978u   /* 6 x u32 reserved           */
#define Z8P_R19_T_MAGIC_VAL          0x54393152u  /* "R19T"                */
#define Z8P_R19_T_VERSION            4u
#define Z8P_R19_T_BYTES              0x100u
#define Z8P_R19_T_END                (Z8P_R19_T_MAGIC_OFF + Z8P_R19_T_BYTES)

#define Z8P_R19_SCRATCH_OFF \
    ((Z8P_B2P_FILE_BYTES + 7u) & ~7u)
#define Z8P_R19_SCRATCH_BYTES   16u
#define Z8P_B2P_CAP_BYTES \
    (Z8P_R19_SCRATCH_OFF + Z8P_R19_SCRATCH_BYTES)
#define Z8P_R11_END                0xB30u  /* retired name, new end      */
#define Z8P_R12_END                0xB30u

/* True cand26 slot header.  Grade-A disassembly of 0x410F5CB4..0x410F5CE4:
 *
 *   0x410F5CB4  madd x8, x28, #0x50, x26   ; x8 = cand26 + i*0x50
 *   0x410F5CB8  ldr  w8, [x8, #0x54]       ; status, compared with 2
 *   0x410F5CD0  add  x0, x23, #0x20        ; slot_hdr = cand26 + i*0x50 + 0x20
 *   0x410F5CE0  bl   0x410FAC20            ; consumes slot_hdr, pool in x1
 *   0x410F5CE4  ldr  w9, [x23, #0x34]      ; state, compared with 2
 *
 * Therefore `slot_hdr = cand26 + Z8P_R8_SLOT_HDR_OFF + i*0x50`, status is
 * `u32[slot_hdr + 0x34]` and state is `u32[slot_hdr + 0x14]`.  The first
 * twelve bytes of slot_hdr are LIVE int8_t sub-pool indices:
 *   [6] = P0 body, [7] = P1 head, [10] = P3 eye/AF, [11] = P4.
 * Negative means "absent".  These are NOT object pointers: the old +0x38
 * 64-bit word (0xE1A9E6540 in Runs #18/#19) is a stable id/timestamp. */
#define Z8P_R8_SLOT_HDR_OFF     0x20u
#define Z8P_R8_SLOT_STATUS_OFF  0x34u
#define Z8P_R8_SLOT_STATE_OFF   0x14u
#define Z8P_R8_SLOT_P0_IDX_OFF  6u
#define Z8P_R8_SLOT_P1_IDX_OFF  7u
#define Z8P_R8_SLOT_P3_IDX_OFF  10u
#define Z8P_R8_SLOT_P4_IDX_OFF  11u
/* Sub-pool geometry, verified at 0x410FAE70/0x410FAF14 (P3), 0x410FB0EC
 * (P4), 0x410FB110 (P0) and 0x410FB134 (P1):
 *   object = pool + base + (int8_t)slot_hdr[idx] * 0x2E0
 * and the Bird class word is exactly u32[object + 0x2B4] == 1
 * (the stock accessors load it 0x2B4 bytes after the returned object). */
#define Z8P_R8_POOL_OBJ_STRIDE  0x2E0u
#define Z8P_R8_POOL_OBJ_BYTES   0x2E0u
#define Z8P_R8_POOL_INDEX_MAX   26u
#define Z8P_R8_POOL_P0_BASE     0x1C0B0u
#define Z8P_R8_POOL_P1_BASE     0x20B78u
#define Z8P_R8_POOL_P3_BASE     0x2EBD0u
#define Z8P_R8_POOL_P4_BASE     0x33698u
#define Z8P_R8_OBJ_CLASS_OFF    0x2B4u
#define Z8P_R8_OBJ_CLASS_BIRD   1u
/* Phase R9 Grade-A Fix #1.  Disassembly of main-stock.bin at 0x410FAE70
 * (0xA029D6E90 jump table) proves the three distinct class predicates:
 *     w2 == 1 (Animal, 0x410FAEF0)  u32[obj+0x2B4] == 1
 *     w2 == 2 (Bird,   0x410FAF48, 0x410FAF94..0x410FAF9C,
 *                      0x410FB1D0..0x410FB1E0)
 *                                   (u32[obj+0x2B4] & ~1u) == 2u
 * i.e. the Bird pool accepts class 2 AND class 3.  R8 tested == 1 and
 * therefore rejected every live Bird object in Run #20. */
#define Z8P_R9_OBJ_IS_BIRD(cls) (((cls) & ~1u) == 2u)
/* 0x410FD6A0 box extraction: m_pos at +0x2A0 selects the centre pair and
 * m_sz at +0x298 selects the size/score triple. */
#define Z8P_R8_OBJ_POS_MODE_OFF 0x2A0u
#define Z8P_R8_OBJ_SIZE_MODE_OFF 0x298u
#define Z8P_R8_OBJ_SEL_SCORE    0x2ACu
#define Z8P_R8_OBJ_POS0_CX      0x234u
#define Z8P_R8_OBJ_POS0_CY      0x236u
#define Z8P_R8_OBJ_POS1_CX      0xD0u
#define Z8P_R8_OBJ_POS1_CY      0xD2u
#define Z8P_R8_OBJ_POS2_CX      0x260u
#define Z8P_R8_OBJ_POS2_CY      0x262u
#define Z8P_R8_OBJ_SIZE1_W      0xD4u
#define Z8P_R8_OBJ_SIZE1_H      0xD6u
#define Z8P_R8_OBJ_SIZE1_SCORE  0xD8u
#define Z8P_R8_OBJ_SIZE2_W      0x264u
#define Z8P_R8_OBJ_SIZE2_H      0x266u
#define Z8P_R8_OBJ_SIZE2_SCORE  0x268u
/* 0x410F3494/0x410F3BFC/0x410F3744 read the raw post-processor box; the
 * 0xA04851C84 calibration pair maps it onto the 2756x1836 result grid. */
#define Z8P_R8_SCALE_VA         0xA04851C84ull
#define Z8P_R8_SCALE_W_OFF      4u
#define Z8P_R8_SCALE_H_OFF      6u
#define Z8P_R8_DENOM_MIN        64u
#define Z8P_R8_DENOM_MAX        16384u
/* Rescue matching: distance and scale are Q8 ratios of the locked body box.
 * 384/256 = 1.5x body width.  A wider gate is deliberately refused so a
 * rescue can never latch onto an unrelated bird. */
#define Z8P_R8_RESCUE_DSP_Q8    384u
#define Z8P_R8_RESCUE_SCALE_Q8  384u
/* rec[0] counts as "jumped away" beyond 1.5 body widths from the prediction. */
#define Z8P_R8_JUMP_Q8          384u
/* Phase R9 Grade-A Fix #2.  Run #20 locked on the P3 head/eye box (71x64)
 * instead of the P0 body (~240x180), which collapsed 0.90*body_w to 64 px and
 * 1.50*body_w to 106 px even though the neighbouring birds were 450-850 px
 * away.  The spatial reference never drops below this floor: on the
 * 2756x1836 result grid the normal 0.90x gate is then >= 162 px and the
 * jump/rescue 1.50x gate >= 270 px. */
#define Z8P_R9_DSP_REF_MIN_W    180u

/* ReID geometry / policy. */
#define Z8P_R3_SRC_W            2756u
#define Z8P_R3_SRC_H            1836u
#define Z8P_R3_COAST_MS         180u
#define Z8P_R4_AF_DROP_MS       500u    /* 1-frame D[2] flicker immunity     */
#define Z8P_R5_CAND26_COPY_MS   200u    /* R5 snapshot-copy rate limit       */
#define Z8P_R3_HIST_FRESH_MS    500u
#define Z8P_R3_HIST_REQ_MS      200u
#define Z8P_R3_PEOPLE_FRESH_MS  500u
#define Z8P_R3_PEOPLE_MIN       48u
#define Z8P_R3_SWAP_MAX_K       3u
#define Z8P_R3_BIRD_SCAN        7u      /* rec[0..min(alias_count,6)] */
#define Z8P_R3_EYE_SCORE_MIN    800u
#define Z8P_R3_DSP_GATE_Q8      230u    /* 0.90 * 256 */
#define Z8P_R3_SCALE_GATE_Q8    230u
#define Z8P_R3_APP_GATE_Q8      200u    /* 0.78 * 256 */
#ifndef Z8P_LAND5_ENABLED
#define Z8P_LAND5_ENABLED       1
#endif
#define Z8P_LAND5_BYTES         5936u

/* Capture policy (exact R2-Adapt spec). */
#define Z8P_B2P_PEOPLE_BASE_GAP_MS 200u
#define Z8P_B2P_PEOPLE_GAP_MS      250u
#define Z8P_B2P_CAND_GAP_MS        400u
#define Z8P_B2P_PEOPLE_BASE_SLOTS  2u
#define Z8P_B2P_PEOPLE_INFO_SLOTS  8u   /* slots 2..7                    */
#define Z8P_B2P_PEOPLE_MULTI_SLOTS 16u  /* slots 8..15, popcount >= 2    */
#define Z8P_B2P_CAND_BASE_SLOTS    2u
#define Z8P_B2P_POLL_MS            250u
#define Z8P_B2P_IDLE_WRITE_MS      8000u
#define Z8P_B2P_WRITE_GAP_MS       4000u
#define Z8P_B2P_MAX_WRITES         5u

/* The exact verified live Bird mode-2 hook site. */
#define Z8P_B2P_CAND_HOOK_VA   0x410F2F38ull

/* Fixed runtime class table (15 u32 = 60 B). */
#define Z8P_B2P_CLASS_TABLE_VA 0xA029D7230ull
#define Z8P_B2P_CLASS_WORDS    15u
#define Z8P_B2P_SLOT_STRIDE    0x50u
#define Z8P_B2P_SLOT_COUNT     26u
/* Grade-A: the 26 slot headers consumed by 0x410FAC20 start at +0x20. */
#define Z8P_B2P_SLOT_ARRAY_OFF Z8P_R8_SLOT_HDR_OFF
#define Z8P_B2P_SLOT_ARRAY_BYTES \
    (Z8P_B2P_SLOT_ARRAY_OFF + Z8P_B2P_SLOT_COUNT * Z8P_B2P_SLOT_STRIDE)
#define Z8P_B2P_CONTAINER_BYTES Z8P_B2P_SLOT_ARRAY_BYTES

/* Live Bird record container: rec0 + 7 aliases = 8 * 0x100. */
#define Z8P_B2P_BIRD_RECORDS   8u
#define Z8P_B2P_BIRD_REC_BYTES 0x100u
#define Z8P_B2P_BIRD_BYTES     (Z8P_B2P_BIRD_RECORDS * Z8P_B2P_BIRD_REC_BYTES)
#define Z8P_B2P_BIRD_REC0_OFF  0x1B38u
#define Z8P_B2P_BIRD_ALIAS_OFF 0x1C38u
#define Z8P_B2P_BIRD_COUNT_OFF 0x8A78u
#define Z8P_B2P_BIRD_MODE_OFF  0x1B28u
#define Z8P_B2P_BIRD_SEQ_OFF   0x1B2Cu

/* Nikon DDR window.  Every dereference must satisfy z8p_b2_ptr_ok().
 *
 * Phase R6: Run #17 recorded cand26 = 0xE1A991A00 on the real camera and the
 * stock continuation dereferenced it 26 times without a fault, so the 0xE
 * aperture is genuinely mapped.  cand26/ctx are interior pointers into the
 * AF context (ctx + 0x8be0), i.e. the same object has been seen in both the
 * 0xA and the 0xE aperture across boots.  Accept either window; the
 * alignment and ptr <= end - len checks are identical for both. */
#define Z8P_B2P_DDR_BASE      0xA00000000ull
#define Z8P_B2P_DDR_END       0xB00000000ull
#define Z8P_B2P_DDR_HI_BASE   0xE00000000ull
#define Z8P_B2P_DDR_HI_END    0xF00000000ull

/* True when [ptr, ptr+len) lies inside one of the accepted Nikon apertures.
 * A helper rather than an inline expression so host tests and the firmware
 * apply byte-identical arithmetic. */
#define Z8P_B2P_DDR_IN(base, end, ptr, len)                              \
    ((ptr) >= (base) && (ptr) < (end) &&                                 \
     (ptr) <= (end) - (uint64_t)(len))
#define Z8P_B2P_PTR_IN_WINDOW(ptr, len)                                  \
    (Z8P_B2P_DDR_IN(Z8P_B2P_DDR_BASE, Z8P_B2P_DDR_END, (ptr), (len)) ||  \
     Z8P_B2P_DDR_IN(Z8P_B2P_DDR_HI_BASE, Z8P_B2P_DDR_HI_END, (ptr), (len)))

/* Control page magic (z8_probe.c Z8P_MAGIC); taps never initialise it. */
#define Z8P_B2P_CTL_MAGIC 0x5A385035u

/* CPU0 -> CPU1 histogram request.  Writer: the Bird hook (CPU0 only).
 * Reader: CPU1.  The ready flag is published last with a DMB release. */
typedef struct z8p_b2_hist_req {
    volatile uint32_t seq;
    volatile uint32_t ready;
    uint64_t cv;
    uint32_t count;                 /* 1 target + 0..3 candidates          */
    uint16_t box[4][4];             /* cx,cy,w,h in post-proc coordinates  */
} z8p_b2_hist_req_t;

/* Complete 24-bin histogram set published by CPU1.  A reader samples seq
 * before and after its copy; an odd or changed value is discarded. */
typedef struct z8p_b2_hist_out {
    volatile uint32_t seq;
    volatile uint32_t valid;
    uint32_t count;
    uint64_t cv;
    uint16_t box[4][4];
    uint16_t bins[4][24];
} z8p_b2_hist_out_t;

/* One CPU0-latched People/Animal snapshot.  The writer is CPU0 only; CPU1
 * copies it under the seqlock.  No Nikon byte is ever written. */
typedef struct z8p_b2_people_snap {
    volatile uint32_t seq;
    uint32_t valid;
    uint32_t mode;
    uint32_t gen;
    uint64_t cv;
    uint32_t face_cx;
    uint32_t face_cy;
    uint32_t face_w;
    uint32_t face_h;
    uint32_t face_slot;
    uint8_t  result[0x110];
} z8p_b2_people_snap_t;

/* Sticky Multi-Bird ReID state (CPU0 tracker + CPU1 histogram producer).
 * R4 removes the two dead R3 copies of the CPU1 histogram (hist_box/hist,
 * never read: the live bins live in z8p_b2_hist_out_t) and appends the four
 * Run #15 fix states.  The saved prototype record is the authoritative
 * "do not let Nikon jump to another bird" copy written back during coast. */
typedef struct z8p_b2_reid {
    int32_t  cx, cy;               /* post-proc pixels, centre-origin      */
    int32_t  vx, vy;               /* pixels/second, clamped integer       */
    int32_t  px, py;               /* last prediction                     */
    uint32_t body_w, body_h;
    uint64_t lock_cv;
    uint64_t seen_cv;
    uint32_t lock_ms;
    uint32_t seen_ms;
    uint32_t locked_part;          /* R9 Fix #2: 3 = P3, 0 = P0 (was lock_seq,
                                    * which was written but never read; the
                                    * in-place reuse keeps the control page at
                                    * exactly 0x2000 B with every R8 offset) */
    uint32_t locked;
    uint32_t last_k;
    uint32_t hist_ready;
    uint32_t hist_ms;
    uint32_t hist_last_req_ms;
    uint32_t last_af_active_ms;    /* R4 FIX #1: last D[2] active instant   */
    uint32_t saved_valid;          /* R4 FIX #2: saved_rec[] is valid       */
    int32_t  saved_cx;             /* R4 FIX #2: saved prototype centre     */
    int32_t  saved_cy;
    uint32_t proto_valid;          /* R4 FIX #3: proto_hist[] is valid       */
    uint16_t proto_hist[24];       /* R4 FIX #3: locked bird prototype       */
    uint64_t coast_holds;          /* R4 FIX #2: active overwrite count      */
    uint64_t locks;
    uint64_t swaps;
    uint64_t eye_promotes;
    uint64_t coast_recoveries;
    uint64_t rejects;
    uint64_t releases;
    uint64_t p3_ptr_before;
    uint64_t p3_ptr_after;
    uint16_t p3_box_before[6];
    uint16_t p3_box_after[6];
    uint16_t last_dsp;
    uint16_t last_scale;
    uint16_t last_app;
    uint16_t last_eye;
    uint32_t last_score;
    uint8_t  saved_rec[Z8P_B2P_BIRD_REC_BYTES];  /* R4 FIX #2 prototype     */
} z8p_b2_reid_t;

/* Per-controller private B2 state.  Appended to z8p_control_t so every
 * earlier boot/AF6B/L2AF offset is unchanged.  R2-Adapt fields are appended
 * AFTER the proven fields (old B2S_* offsets stay valid).
 *
 * R9 keeps the control page EXACTLY 0x2000 B (z8_probe_hooks.S asserts
 * Z8P_CTL_SIZE == 0x2000 and r5_theme ending at 0x2000).  It therefore
 * reclaims four R8 fields that were written by z8p_b2_attach() and never
 * read anywhere -- cap_raw (8 B), cap_bytes (4 B) and file_bytes (4 B) --
 * in place, so the zero-blind-spot counters add ZERO bytes and every other
 * b2p field keeps its exact R8 offset. */
typedef struct z8p_b2_state {
    uint32_t cand26_bad_cls;   /* R9: obj+0x2B4 class predicate rejects   */
    uint32_t cand26_bad_pos;   /* R9: m_pos not in {0,1,2}                */
    uint64_t cap_ptr;         /* 64-byte aligned capture image           */
    uint64_t file_ptr;        /* 64-byte aligned file image              */
    uint64_t mock_base;       /* host/QEMU mock DDR translation base     */
    uint64_t boot_cv;
    uint64_t last_poll_cv;
    uint64_t last_people_cv;
    uint64_t last_cand_cv;
    uint64_t last_snap_cv;
    uint64_t last_write_try_cv;
    uint32_t people_calls;    /* 32-bit: a 50 s run has < 2^32 calls      */
    uint32_t cand_calls;
    uint32_t people_nonzero_hits;
    uint64_t class_table_va;  /* 0xA029D7230 on silicon; mock VA in tests */
    uint32_t mode_counts[8];
    uint32_t cand26_bad_sz;   /* R9: m_sz not 1/2 or w==0 || h==0 (was cap_bytes) */
    uint32_t cand26_last_bad_raw; /* R9: last failed decode header (was file_bytes) */
    uint32_t mock_span;
    uint32_t ready;
    uint32_t people_count;
    uint32_t cand_count;
    uint32_t people_seq;
    uint32_t cand_seq;
    uint32_t writes;
    uint32_t last_written_total;
    /* R10 packs the valid flag and the read counter into one 32-bit word so
     * the Region-6 counters fit without moving any earlier field. */
    union {
        struct {
            uint32_t class_table_valid : 1;
            uint32_t class_table_reads : 31;
        };
        uint32_t class_table_pack;
    };
    uint32_t class_table[Z8P_B2P_CLASS_WORDS];
    volatile uint32_t lock;   /* non-blocking try_lock only             */
    /* ---- Phase R2-Adapt appended fields ------------------------------ */
    uint32_t people_used;     /* bitmap of occupied People slots        */
    uint64_t idle_bg_skipped; /* class 6 / valid 0 / type 7 placeholders */
    uint32_t cand_active_last;   /* records with >= 1 active part      */
    uint32_t cand_distinct_last; /* distinct active Bird boxes         */
    uint32_t cand_records_last;  /* 1 + min(alias count, 7)           */
    uint32_t people_multi;    /* captures that used slots 8..15         */
    uint32_t people_valid;    /* captures with rec_valid != 0           */
    /* ---- Phase R3 appended fields ------------------------------------ */
    uint64_t d2_va;           /* 0xA03757280 on silicon (host override) */
    uint64_t af_ctx_va;       /* 0xA037D9650 on silicon (host override) */
    z8p_b2_reid_t reid;
    z8p_b2_hist_req_t hist_req;
    z8p_b2_hist_out_t hist_out;
    z8p_b2_people_snap_t people_snap[2]; /* [0]=mode0 People, [1]=mode1   */
    uint32_t people_gen;
    uint32_t land5_last_gen;
    uint32_t land5_rec_count;
    uint32_t land5_mode0;
    uint32_t land5_mode1;
    uint32_t land5_last_seq;
    uint64_t land5_runs;
    uint64_t land5_ok;
    /* ---- Phase R4 appended fields ------------------------------------ */
    uint32_t hist_runs;         /* CPU1 histogram worker successfully ran  */
    uint32_t hist_ok;           /* requests that produced >= 1 bin row     */
    uint32_t hist_chain_fail;   /* crop-chain select failures              */
    uint64_t cand26_va;         /* caller [orig_sp + 0x78] pointer          */
    /* R5 export-contiguous block: exactly the [0x820..0x83C) file image
     * order, so z8p_b2_build() can publish it with ONE b2_copy(). */
    uint32_t cand26_seen;       /* R5: EVERY cand26 tap call               */
    uint32_t cand26_null;       /* R5: cand26 == NULL early-outs           */
    uint32_t cand26_bad_ptr;    /* R5: z8p_b2_ptr_ok() rejected            */
    uint32_t cand26_lock_busy;  /* R5: non-blocking try_lock() lost        */
    uint32_t cand26_no_cap;     /* R5: b2p.cap_ptr == 0                    */
    uint32_t cand26_calls;      /* successful 26-slot snapshot copies      */
    uint32_t cand26_active;     /* active slots on the last inspection     */
    uint32_t cand26_slots;      /* snapshots stored on the last inspection */
    /* ---- Phase R8 appended fields (old offsets unchanged) ------------- */
    uint64_t d0_va;             /* D[0] 0xA03757080 (host override)        */
    uint32_t cand26_rescues;    /* successful live-box rescues             */
    uint32_t cand26_obj_ok;     /* valid obj_va accepted across all taps   */
    uint32_t cand26_obj_multi;  /* taps that saw >1 distinct obj_va        */
    uint32_t cand26_obj_bad;    /* obj_va rejected by align/ptr predicate  */
    uint16_t cand26_p3[Z8P_R8_P3_WORDS]; /* mapped primary P3 box         */
    uint16_t cand26_p0[Z8P_R8_P0_WORDS]; /* mapped primary P0 box         */
    uint32_t mode_overrides;    /* 0-ms D[0]+0x04 != 6 releases            */
    /* Grade-A calibration / pool evidence.  scale_va is the mockable
     * 0xA04851C84 sensor-scale pair; pool_cal_ok is the runtime agreement
     * latch that alone permits b2_r8_rescue() to write rec[0..3]. */
    uint64_t scale_va;
    uint64_t pool_va;
    /* R10 packs the three small calibration words into one 32-bit unit
     * (1 + 15 + 16 bits), reclaiming 8 bytes for the Region-6 counters
     * without moving any pre-R10 field.  Anonymous members keep the existing
     * pool_cal_ok / pool_denom_w / pool_denom_h spellings. */
    union {
        struct {
            uint32_t pool_cal_ok   : 1;
            uint32_t pool_denom_w  : 15;
            uint32_t pool_denom_h  : 16;
        };
        uint32_t pool_pack;
    };
    /* ---- Phase R20 highres_prev / highres_center track ----------------
     * The eight retired R14 paint-colour words keep their exact 32-byte
     * footprint (control offsets 1924..1956) and now hold the bounded
     * velocity-coast track + request word.  sizeof(z8p_control_t) stays
     * exactly 0x2000 and every later field keeps its offset. */
    struct {
        uint32_t last_xy;       /* preview px | py<<16                   */
        uint32_t last_wh;       /* preview w  | h<<16                    */
        uint32_t last_seq;      /* Nikon result seq of the last real box */
        int32_t  vx_q4;         /* EMA velocity, preview px * 16         */
        int32_t  vy_q4;
        uint32_t last_ms;       /* last real bird frame (ms)             */
        uint32_t flags;         /* see Z8P_R20_HR_* below                */
        uint32_t req;           /* px | py<<10 | kind<<20 | valid<<22 |
                                 * (last_req_ms>>4)<<23                  */
    } r20hr;
} z8p_b2_state_t;

/* r20hr.flags bit layout. */
#define Z8P_R20_HR_SYNTH_RUN_MASK  0x00000003u
#define Z8P_R20_HR_TRACK_VALID     0x00000004u
#define Z8P_R20_HR_MODE_SHIFT      3u
#define Z8P_R20_HR_MODE_MASK       0x00000018u
#define Z8P_R20_HR_CLASS_SHIFT     5u
#define Z8P_R20_HR_CLASS_MASK      0x000000E0u
#define Z8P_R20_HR_SEQ_SHIFT       8u          /* last applied ff.seq low 24 */

/* r20hr.req bit layout. */
#define Z8P_R20_REQ_PX_MASK        0x000003FFu
#define Z8P_R20_REQ_PY_SHIFT       10u
#define Z8P_R20_REQ_PY_MASK        0x000FFC00u
#define Z8P_R20_REQ_KIND_SHIFT     20u
#define Z8P_R20_REQ_KIND_MASK      0x00300000u
#define Z8P_R20_REQ_VALID          0x00400000u
#define Z8P_R20_REQ_MS_SHIFT       23u          /* last attempt / 16 ms      */
#define Z8P_R20_REQ_MS_MASK        0xFF800000u
#define Z8P_R20_REQ_KIND_PREV      1u
#define Z8P_R20_REQ_KIND_CENTER    2u

/* Phase R20 public CPU0 entries (called from z8p_result_hook). */
void z8p_b2_vis_any(const uint8_t *result);
void z8p_b2_r20_frame(struct z8p_control *c, const uint8_t *result);
int  z8p_b2_r20_apply(struct z8p_control *c, uint8_t *result);
int  z8p_b2_land5_apply(struct z8p_control *c, uint8_t *result);

/* Test-only: deterministic land5 eye selection.  Returns 1 and the full-res
 * target when the gate and geometry pass, 0 otherwise.  Compiled only into
 * the host / Part B harnesses (0 bytes in the release cave). */
#if defined(Z8_PROBE_HOST_TEST) || defined(Z8_PROBE_PARTB_TEST)
int z8p_b2_test_land5_target(const uint8_t *snap, const int32_t *pts,
                             uint32_t x0, uint32_t y0, uint32_t rw,
                             uint32_t rh, uint32_t *tx, uint32_t *ty,
                             uint32_t *p4w, uint32_t *p4h);

struct z8p_control;
/* Test-only exports of the anti-bark visibility gate and the CPU1 publish. */
uint32_t z8p_b2_test_l5_eye_vis(const uint8_t *rgb, int32_t qx, int32_t qy,
                                int32_t *ok);
int z8p_b2_test_land5_publish(struct z8p_control *cc, const uint8_t *snap,
                              const uint8_t *rgb, const int32_t *pts,
                              uint32_t x0, uint32_t y0, uint32_t rw,
                              uint32_t rh, uint64_t cv);
#endif

struct z8p_control;

/* Attach caller-owned images (host / QEMU bare-metal).  Both buffers must be
 * at least Z8P_B2P_FILE_BYTES and 8-byte aligned; they are zeroed here.
 * mock_base/mock_span extend the pointer predicate for tests (0/0 = off). */
int z8p_b2_attach(struct z8p_control *c, void *cap, void *file,
                  uint32_t bytes, uint64_t mock_base, uint32_t mock_span);

/* Allocate both images on CPU1 (heap_alloc) if not attached yet. */
int z8p_b2_init(struct z8p_control *c);

/* Drop all B2 state on a warm boot (never frees a previous power-on heap). */
void z8p_b2_reset(struct z8p_control *c);

/* One <=250 ms SD-writer opportunity (same proven worker cadence). */
int z8p_b2_poll(struct z8p_control *c);

/* Build header/CRC in place and write A:/B:\Z8BR_B2P.BIN. */
int z8p_b2_write(struct z8p_control *c);

/* Build header/CRC in place; returns the exact byte length (0 on error). */
uint32_t z8p_b2_build(struct z8p_control *c);

/* Exact pointer predicate used before every dereference. */
int z8p_b2_ptr_ok(struct z8p_control *c, uint64_t ptr, uint32_t len);

/* The two read-only taps (called from the ARM64 trampolines). */
void z8p_b2_people_tap(const uint8_t *result, const uint8_t *af_state);
/* Hook #6 arguments, all loaded from the caller frame by the trampoline:
 *   cand26 = [orig_sp + 0x78] (stock 0x410F2F3C consumes this exact word);
 *   pool   = caller x1 at 0x410F2F38, i.e. the `mov x1, x20` at 0x410F2F30
 *            that stock 0x410F5C3C receives as its sub-pool base.
 * Both are validated before every dereference; NULL disables the dump and
 * the rescue. */
void z8p_b2_cand_tap(const uint8_t *ctx, uint32_t alias_count,
                     uint32_t mode, const uint8_t *cand26,
                     const uint8_t *pool);

/* Phase R14 Hook #7 (0x402115F8 -> z8_probe_afbox_trampoline).
 *
 * The one and only GV380T `op 0x47, reg 0xC1` solid paint-colour emitter is
 * 0x4020F3C0.  The trampoline intercepts its ring-buffer store:
 *
 *     0x402115F8  B8287934  str w20, [x9, x8, lsl #2]   <- displaced
 *     0x402115FC  B94002A1  ldr w1, [x21]               <- clean resume
 *
 * and calls this observer with the exact live register set:
 *   rgba      = w20 (0xRRGGBBAA)
 *   caller_lr = saved x30 at frame+0x58, i.e. 0x4021E17C / 0x4023AC9C /
 *               0x4023B0F8 (one of the three stock paint callers)
 *   caller_sp = frame+0x60 (the caller's pre-prologue SP)
 *   c0_mode   = w28 (reg 0xC0 paint mode: 0x10000 or 0)
 *   c0..c3    = w25, w24, w27, w26 (four live box/clip coordinates)
 *
 * R14: the function RETURNS the paint word that the trampoline stores in the
 * ring.  It is 0x0000FFFF (Pure Blue) only when ALL of these hold: rgba ==
 * 0x00FF00FF (the Real Z8 Run #25 AF-C box colour), the live table[09] X
 * mirror is 56 (Gear 2) and c->r5_theme.af_live != 0 (AF-C live).  Every other
 * paint word is returned bit-exact.  R16 RETIRES the whole observer, its
 * 0x2A0-byte GR15 paint table and the 0x40217CB4 trampoline: 0x40217CB4 is
 * restored to 100% stock 0xB8287934. */
#define Z8P_R14_AF_GREEN           0x00FF00FFu  /* Run #25 AF-C box colour */
#define Z8P_R14_AF_BLUE            0x0000FFFFu  /* Pure Blue 0,0,255,255   */

/* Exact 32-byte GR14 table entry layout (little-endian). */
typedef struct {
    uint32_t rgba;          /* 0x00 */
    uint32_t caller_lr;     /* 0x04 */
    uint32_t grand_lr;      /* 0x08 */
    uint32_t great_lr;      /* 0x0C */
    uint32_t hits;          /* 0x10 */
    uint32_t g2_hits;       /* 0x14 */
    uint32_t xy0;           /* 0x18 */
    uint32_t xy1_flags;     /* 0x1C */
} z8p_b2_gv_entry_t;

#ifdef Z8_PROBE_HOST_TEST
/* Test-only explicit capture paths (same policy as the taps). */
int z8p_b2_capture_people(struct z8p_control *c, const uint8_t *result,
                          const uint8_t *af_state);
int z8p_b2_capture_cand(struct z8p_control *c, const uint8_t *ctx,
                        uint32_t alias_count, uint32_t mode);
#endif

/* Non-blocking lock helpers (also exercised directly by the unit suite). */
int z8p_b2_try_lock(struct z8p_control *c);
void z8p_b2_unlock(struct z8p_control *c);
/* 04.53.01 P0: owner-tagged release ((epoch << 1) | 1). */
void z8p_b2_unlock_owner(struct z8p_control *c, uint32_t owner);

#ifdef Z8_PROBE_HOST_TEST
/* Test-only exact part-mask rule (w != 0 && h != 0 && flag == 0). */
uint32_t z8p_b2_test_part_mask(const uint8_t *result);
/* 04.53.01 P0: exercise the static zero-area guards directly. */
void z8p_b2_swap_repair_test(uint8_t *rec0, uint8_t *reck,
                             uint32_t header_seq);
int z8p_b2_reid_coast_test(z8p_b2_state_t *st, uint8_t *rec0,
                           uint32_t header_seq, uint32_t now_ms,
                           uint32_t predict_x, uint32_t predict_y);
#endif

/* Phase R3 Sticky Multi-Bird ReID.
 *
 * z8p_b2_reid_step() is CPU0-only, executes from the Hook #6 trampoline and
 * is the ONLY function in this module that writes Nikon Bird records.  It
 * evaluates the current rec[0..min(alias_count,6)] window, updates the sticky
 * track and performs the exact ten-rule whole-record swap.  It is deliberately
 * public so the ASan suite can drive the same code path without a trampoline.
 */
int z8p_b2_reid_step(struct z8p_control *c, const uint8_t *ctx,
                     uint32_t alias_count, uint32_t mode,
                     const uint8_t *cand26, const uint8_t *pool);

/* CPU1 histogram worker.  Non-blocking, called by Z8BRslim before its own
 * model step; it serialises on the same CPU1 and never touches Slim scratch. */
int z8p_b2_hist_task(struct z8p_control *c);

/* CPU1 People shadow worker.  active_bird != 0 means a fresh Bird frame owns
 * this iteration, so the People path must not run.  land5 inference shares
 * Z8P_SCRATCH_BYTES with Slim but never concurrently. */
int z8p_b2_people_task(struct z8p_control *c, uint32_t active_bird);

/* Pure-integer 24-bin (8 Y + 16 joint Cb/Cr) ellipse-masked NV12 histogram.
 * Counts are normalized so their sum is 256.  Used by CPU1 and by the host
 * separation test; contains no SIMD/FP instruction. */
uint32_t z8p_b2_hist24_nv12(const uint8_t *y, const uint8_t *uv,
                            uint32_t stride, uint32_t src_w, uint32_t src_h,
                            uint32_t cx, uint32_t cy, uint32_t w, uint32_t h,
                            uint16_t out[24]);

/* Test-only: read one land5 record from the capture image. */
#ifdef Z8_PROBE_HOST_TEST
int z8p_b2_test_land5_rec(const struct z8p_control *c, uint32_t idx,
                          const uint8_t **rec);
#endif

#endif /* Z8_PROBE_B2P_H */
