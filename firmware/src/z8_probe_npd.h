/* 04.85.00 Live 16-Window (4x4) Batch-8 NEON Neural PDAF Shadow Mode.
 *
 * PURE READ-ONLY Hook #14 observer.  Every dereference of live Nikon DDR is
 * aperture- and alignment-checked.  The only writable memory is the private
 * 80 KiB RW window 0xA101C0000..0xA101D3FFF (Z8P_SCRATCH_VA..Z8P_CONTROL_VA):
 *
 *   0x00000 .. 0x03FFF  16 KiB  z8_npd_workspace_t (CPU0 Hook #14 only)
 *   0x04000 .. 0x137FF  62 KiB  single atomic Z8NPDSHD.BIN image
 *       +0x00000  1,024 B  scorecard header ("NSH1", version 1)
 *       +0x00400 61,440 B  320 x 192 B frame ring
 *       +0x0F400      4 B  "END5"
 *       +0x0F404      4 B  CRC32 over bytes [0 .. 0xF403]
 *      image ends at 0xA101D3408; >1 KiB cache-line gap before state
 *   0x13C00 .. 0x13FFF   1 KiB  z8p_npd_shadow_state_t (live counters +
 *                               ring cursor + lock-free CPU0/CPU1 handshake)
 *
 * File layout (little endian, exactly 62,472 bytes):
 *   Header      1,024 B
 *   Ring       320 x 192 B  (64 B summary + 16 x 8 B window tuples)
 *   Footer        8 B  ("END5" + CRC32)
 *
 * CPU0 updates the live cumulative scorecard on EVERY AF frame under a
 * lock-free seqlock, appends compact frame records to the ring (>=100 ms
 * pacing, immediate on bimodal / red-box / H20), and never spins or blocks.
 * CPU1 snapshots the scorecard + ring into the staging image every 4 s (once
 * total_h14_frames >= 8, up to 30 refreshes), sets END5 + CRC32, and emits
 * A:\/B:\Z8NPDSHD.BIN via z8p_card_emit.  While flushing, CPU1 sets a simple
 * flag: CPU0 still performs inference + scorecard accounting but skips ring
 * appends (no blocking, no torn image).
 */
#ifndef Z8_PROBE_NPD_H
#define Z8_PROBE_NPD_H

#include <stdint.h>
#include "z8_npd_infer.h"

#ifndef Z8P_NPD_CAP_ENABLED
#define Z8P_NPD_CAP_ENABLED 1
#endif

#ifndef Z8P_NPD_ACTIVE_ENABLED
#define Z8P_NPD_ACTIVE_ENABLED 1
#endif

/* 1 (default, C 5.25): emit A:\/B:\Z8NPDSHD.BIN.  0 (C 5.26 silent daily
 * build): compile out ring append, header/CRC and card emit entirely. */
#ifndef Z8P_NPD_CARD_LOG_ENABLED
#define Z8P_NPD_CARD_LOG_ENABLED 1
#endif

/* File / ring geometry. */
#define Z8P_NPD_SHADOW_FILE_BYTES        62472u
#define Z8P_NPD_SHADOW_HEADER_BYTES      1024u
#define Z8P_NPD_SHADOW_RING_SLOTS        320u
#define Z8P_NPD_SHADOW_FRAME_BYTES       192u
#define Z8P_NPD_SHADOW_FRAME_SUMMARY     64u
#define Z8P_NPD_SHADOW_WIN_TUPLES        16u
#define Z8P_NPD_WINDOWS                  16u
#define Z8P_NPD_SHADOW_WIN_TUPLE_BYTES   8u
#define Z8P_NPD_SHADOW_RING_OFF          1024u
#define Z8P_NPD_SHADOW_RING_BYTES        (Z8P_NPD_SHADOW_RING_SLOTS * \
                                          Z8P_NPD_SHADOW_FRAME_BYTES)
#define Z8P_NPD_SHADOW_FOOTER_OFF        (Z8P_NPD_SHADOW_HEADER_BYTES + \
                                          Z8P_NPD_SHADOW_RING_BYTES)
#define Z8P_NPD_SHADOW_CRC_OFF           (Z8P_NPD_SHADOW_FOOTER_OFF + 4u)
#define Z8P_NPD_SHADOW_CRC_LEN           Z8P_NPD_SHADOW_CRC_OFF
#define Z8P_NPD_SHADOW_MAX_WRITES        30u
#define Z8P_NPD_SHADOW_MIN_FRAMES_FLUSH  8u
#define Z8P_NPD_SHADOW_FLUSH_PERIOD_MS   4000u
#define Z8P_NPD_SHADOW_RING_GAP_TICKS    (100u * 24000u) /* 100 ms @ 24 MHz */

#define Z8P_NPD_SHADOW_MAGIC             0x3148534Eu /* "NSH1" */
#define Z8P_NPD_SHADOW_END_MAGIC         0x35444E45u /* "END5" */
#define Z8P_NPD_SHADOW_FRAME_MAGIC       0x35384853u /* "SH85" */
#define Z8P_NPD_SHADOW_VERSION           6u

/* Private 80 KiB RW window offsets. */
#define Z8P_NPD_WS_OFF                   0x00000u
#define Z8P_NPD_SHADOW_OFF               0x04000u
#define Z8P_NPD_STATE_OFF                0x13C00u
#define Z8P_NPD_WINDOW_BYTES             81920u

/* Scorecard header (1,024 B) offsets. */
#define Z8P_NPD_H_MAGIC                  0x000u /* u32 "NSH1"             */
#define Z8P_NPD_H_VERSION                0x004u /* u32 = 1                */
#define Z8P_NPD_H_WRITES                 0x008u /* u32 refresh/write no.  */
#define Z8P_NPD_H_CNTFRQ                 0x00Cu /* u32 counter frequency  */
#define Z8P_NPD_H_FIRST_TS               0x010u /* u64 first Hook #14 ts  */
#define Z8P_NPD_H_LAST_TS                0x018u /* u64 last Hook #14 ts   */
#define Z8P_NPD_H_TOTAL_H14              0x020u /* u64 every Hook #14     */
#define Z8P_NPD_H_TOTAL_WINDOWS          0x028u /* u64 evaluated windows  */
#define Z8P_NPD_H_INFER_TICKS_SUM        0x030u /* u64 pure infer ticks   */
#define Z8P_NPD_H_HOOK_TICKS_SUM         0x038u /* u64 total Hook #14     */
#define Z8P_NPD_H_INFER_MIN_US           0x040u
#define Z8P_NPD_H_INFER_MAX_US           0x044u
#define Z8P_NPD_H_HOOK_MIN_US            0x048u
#define Z8P_NPD_H_HOOK_MAX_US            0x04Cu
#define Z8P_NPD_H_INFER_HIST             0x050u /* u32[16]                */
#define Z8P_NPD_H_AF_HIST                0x090u /* u32[16]                */
#define Z8P_NPD_H_MODE_BASE              0x0D0u /* 3 x 64 B shoot modes   */
#define Z8P_NPD_H_MODE_STRIDE            0x040u
#define Z8P_NPD_H_MODE_IDLE              0u
#define Z8P_NPD_H_MODE_HALF              1u
#define Z8P_NPD_H_MODE_H20               2u
#define Z8P_NPD_H_M_COUNT                0x00u
#define Z8P_NPD_H_M_INFER_TICKS          0x08u
#define Z8P_NPD_H_M_HOOK_TICKS           0x10u
#define Z8P_NPD_H_M_INFER_US_SUM         0x18u
#define Z8P_NPD_H_M_HOOK_US_SUM          0x20u
#define Z8P_NPD_H_M_INFER_MIN_US         0x28u
#define Z8P_NPD_H_M_INFER_MAX_US         0x2Cu
#define Z8P_NPD_H_M_HOOK_MIN_US          0x30u
#define Z8P_NPD_H_M_HOOK_MAX_US          0x34u
#define Z8P_NPD_H_CLEAN_CNT              0x190u
#define Z8P_NPD_H_SINGLE_ERR_SUM         0x198u
#define Z8P_NPD_H_FUSED_ERR_SUM          0x1A0u
#define Z8P_NPD_H_RAW_C0_ERR_SUM         0x1A8u
#define Z8P_NPD_H_FUSED_LT_0P5           0x1B0u
#define Z8P_NPD_H_FUSED_LT_1P0           0x1B4u
#define Z8P_NPD_H_FUSED_LT_2P0           0x1B8u
#define Z8P_NPD_H_SINGLE_SIGN_OK         0x1BCu
#define Z8P_NPD_H_FUSED_SIGN_OK          0x1C0u
#define Z8P_NPD_H_RAW_C0_CNT             0x1C4u
#define Z8P_NPD_H_FINAL_ERR_SUM          0x1C8u
#define Z8P_NPD_H_FINAL_CNT              0x1D0u
#define Z8P_NPD_H_D3_TOTAL               0x1D8u
#define Z8P_NPD_H_D3_EMPTY_GATED         0x1DCu
#define Z8P_NPD_H_D3_NONEMPTY            0x1E0u
#define Z8P_NPD_H_D3_NN_HIGHCONF         0x1E4u
#define Z8P_NPD_H_D3_NN_AGREE_LT2PX      0x1E8u
#define Z8P_NPD_H_D3_CHECKED_WITH_REF    0x1ECu
#define Z8P_NPD_H_BIMODAL_FRAMES         0x1F0u
#define Z8P_NPD_H_BIMODAL_WINDOWS        0x1F4u
#define Z8P_NPD_H_BIMODAL_TIGHTER        0x1F8u
#define Z8P_NPD_H_REDBOX_FRAMES          0x1FCu
#define Z8P_NPD_H_REDBOX_NONEMPTY        0x200u
#define Z8P_NPD_H_REDBOX_RESCUED         0x204u
#define Z8P_NPD_H_RING_HEAD              0x208u
#define Z8P_NPD_H_RING_COUNT             0x20Cu
#define Z8P_NPD_H_RING_SEQ               0x210u
#define Z8P_NPD_H_DROPPED_FLUSH          0x214u
#define Z8P_NPD_H_NORM_TICKS_SUM         0x218u
#define Z8P_NPD_H_ACTIVE_ENABLED         0x220u
#define Z8P_NPD_H_ACTIVE_FRAMES          0x224u
#define Z8P_NPD_H_ACTIVE_CLEAN_WINS      0x228u
#define Z8P_NPD_H_ACTIVE_D3_WINS         0x22Cu
#define Z8P_NPD_H_ACTIVE_REDBOX_FRAMES   0x230u
#define Z8P_NPD_H_ACTIVE_REDBOX_WINS     0x234u
#define Z8P_NPD_H_ACTIVE_DEADBAND_KEPT   0x238u
#define Z8P_NPD_H_ACTIVE_CLAMPED_SKIP    0x23Cu
/* 05.10.00 Live multi-lens identification & third-party calibration telemetry */
#define Z8P_NPD_H_LENS_PROFILE_ID        0x240u /* u32 profile enum       */
#define Z8P_NPD_H_LENS_F_NUM_Q8          0x244u /* u32 live aperture Q8   */
#define Z8P_NPD_H_LENS_MOUNT_PROP        0x248u /* u32 mount2c | prop44<<16 */
#define Z8P_NPD_H_LENS_DISP_BIAS_Q8      0x24Cu /* s32 active bias Q8     */
#define Z8P_NPD_H_LENS_ROOT_SIG          0x250u /* u32[4] Z-mount root    */
#define Z8P_NPD_H_ACTIVE_SPARSE_REDBOX   0x260u /* u32 sparse rescues     */
#define Z8P_NPD_H_LENS_DETECT_FLAGS      0x264u /* u32 source bitmask     */
#define Z8P_NPD_H_LENS_MAKE              0x268u /* char[8] EXIF LensMake  */
#define Z8P_NPD_H_LENS_MODEL             0x270u /* char[48] EXIF LensModel */
/* 05.11.00 Lead-Lag comm-delay compensator & Tier B/C rescue telemetry */
#define Z8P_NPD_H_LL_LEAD_FRAMES         0x2A0u /* u32 predictive lead    */
#define Z8P_NPD_H_LL_BRAKE_FRAMES        0x2A4u /* u32 approach braking   */
#define Z8P_NPD_H_LL_DAMP_FRAMES         0x2A8u /* u32 overshoot damping  */
#define Z8P_NPD_H_ACTIVE_TIERBC_REDBOX   0x2ACu /* u32 Tier B/C rescues   */
/* 05.14.00 IPU vs NeuPro-S hardware routing & H2/H3 guard probe */
#define Z8P_NPD_H_NP2K_MAGIC             0x2B0u /* u32 "IPU1" (0x31555049) */
#define Z8P_NPD_H_NP2K_MODE_SEEN         0x2B4u /* u32 d->mode_seen_mask   */
#define Z8P_NPD_H_NP2K_LAST_MODE         0x2B8u /* u32 d->mode_2c94        */
#define Z8P_NPD_H_NP2K_H2_IPU_PASS       0x2BCu /* u32 live->h2_ipu_pass   */
#define Z8P_NPD_H_NP2K_H2_NP2K_SKIP      0x2C0u /* u32 live->h2_np2k_skip  */
#define Z8P_NPD_H_NP2K_H3_IPU_PASS       0x2C4u /* u32 live->h3_ipu_pass   */
#define Z8P_NPD_H_NP2K_H3_NP2K_SKIP      0x2C8u /* u32 live->h3_np2k_skip  */
#define Z8P_NPD_H_NP2K_H2_IPU_MODES      0x2CCu /* u32 live->h2_ipu_mode_mask */
#define Z8P_NPD_H_NP2K_H3_IPU_MODES      0x2D0u /* u32 live->h3_ipu_mode_mask */
#define Z8P_NPD_H_NP2K_STK_1F_HITS       0x2D4u /* u32 live->h1_stock_1f_hits */
#define Z8P_NPD_H_NP2K_STK_20_HITS       0x2D8u /* u32 live->h1_stock_20_hits */
#define Z8P_NPD_H_NP2K_STK_MODES         0x2DCu /* u32 live->h1_stock_np2k_mask */
#define Z8P_NPD_H_NP2K_OUR_1F            0x2E0u /* u32 d->h1_launch_1f     */
#define Z8P_NPD_H_NP2K_OUR_20            0x2E4u /* u32 d->h1_launch_20     */
#define Z8P_NPD_H_RESERVED               0x2E8u /* ..0x2FF (+0x340..0x367, 0x3B8..0x3FF) zero */
/* v4.1 (#2 eye-guided weighting + #3 temporal prior) telemetry, 0x330..0x33F */
#define Z8P_NPD_H_P23_MAGIC              0x330u /* u32 "P23P" (0x50323350) */
#define Z8P_NPD_H_P23_EYE_GUIDED         0x334u
#define Z8P_NPD_H_P23_TEMP_PRIOR         0x338u
#define Z8P_NPD_H_P23_TEMP_RESET         0x33Cu
/* 05.29.00 S1-W Eye-Center Distance-Weighted Multi-Cell telemetry, 0x300..0x32F */
#define Z8P_NPD_H_S1_MAGIC               0x300u /* u32 "S1EY" (0x59453153) */
#define Z8P_NPD_H_S1_CALLS               0x304u
#define Z8P_NPD_H_S1_APPLIED_EYE         0x308u
#define Z8P_NPD_H_S1_APPLIED_HEAD        0x30Cu
#define Z8P_NPD_H_S1_BYP_SP              0x310u
#define Z8P_NPD_H_S1_BYP_NOBOX           0x314u
#define Z8P_NPD_H_S1_FB_ST               0x318u
#define Z8P_NPD_H_S1_FB_INV              0x31Cu
#define Z8P_NPD_H_S1_DELTA_ABS_SUM       0x320u
#define Z8P_NPD_H_S1_FUSED_MULTI         0x324u /* S1-W multi-cell fusions */
#define Z8P_NPD_H_S1_ROW_SHIFT_MASK      0x328u /* observed row_shift_64 & 7 */
#define Z8P_NPD_H_S1_F_OPEN_Q8           0x32Cu /* u32 full-open F_Q8 from lens_desc+0x04 ([0xA037DBA50+0x30]+0x04, Nikon's copy of optical_pkt+0x6b8) */
#define Z8P_NPD_S1EY_MAGIC               0x59453153u /* "S1EY" */
#define Z8P_NPD_IPU1_MAGIC               0x31555049u /* "IPU1" */
/* Rev8 3D-Tracking read-only probe, 0x368..0x3B4 (20 x u32 = 80 B). */
#define Z8P_NPD_H_TD3_MAGIC          0x368u /* u32 "3DPR" (0x52504433) */
#define Z8P_NPD_H_TD3_SAMPLES        0x36Cu
#define Z8P_NPD_H_TD3_D0_MODE_MASK   0x370u /* bits 0..30 (<31), bit 31 (>=31) */
#define Z8P_NPD_H_TD3_CFG_MODE_MASK  0x374u
#define Z8P_NPD_H_TD3_AREA_SEL_MASK  0x378u
#define Z8P_NPD_H_TD3_IDLE_ACT_HITS  0x37Cu /* lo16=idle, hi16=active (sat) */
#define Z8P_NPD_H_TD3_IDLE_MODES     0x380u /* d0|cfg<<8|area<<16|subj<<24 */
#define Z8P_NPD_H_TD3_IDLE_D0_WH     0x384u /* w | h<<16 (D[0]+0x26..0x28) */
#define Z8P_NPD_H_TD3_IDLE_D0_CXY    0x388u /* cx | cy<<16 (D[0]+0x2A..0x2C) */
#define Z8P_NPD_H_TD3_IDLE_CFG_XY1   0x38Cu /* x1 | y1<<16 (cfg+0x248..0x24A) */
#define Z8P_NPD_H_TD3_IDLE_CFG_XY2   0x390u /* x2 | y2<<16 (cfg+0x24C..0x24E) */
#define Z8P_NPD_H_TD3_ACT_MODES      0x394u /* d0|cfg<<8|area<<16|subj<<24 */
#define Z8P_NPD_H_TD3_ACT_D0_WH      0x398u
#define Z8P_NPD_H_TD3_ACT_D0_CXY     0x39Cu
#define Z8P_NPD_H_TD3_ACT_CFG_XY1    0x3A0u
#define Z8P_NPD_H_TD3_ACT_CFG_XY2    0x3A4u
#define Z8P_NPD_H_TD3_ACT_CX_MM      0x3A8u /* lo16=min, hi16=max (signed s16) */
#define Z8P_NPD_H_TD3_ACT_CY_MM      0x3ACu
#define Z8P_NPD_H_TD3_IDLE_CX_MM     0x3B0u
#define Z8P_NPD_H_TD3_IDLE_CY_MM     0x3B4u
#define Z8P_NPD_TD3_MAGIC            0x52504433u

#define Z8P_NPD_LENS_PROF_NIKKOR         0u
#define Z8P_NPD_LENS_PROF_VILTROX_135    1u
#define Z8P_NPD_LENS_PROF_3RDPARTY_FAST  2u

#define Z8P_NPD_LDET_EXIF_MODEL          0x01u
#define Z8P_NPD_LDET_EXIF_MAKE           0x02u
#define Z8P_NPD_LDET_AF_FNUM             0x04u
#define Z8P_NPD_LDET_Z_ROOT              0x08u
#define Z8P_NPD_LDET_AF_X10              0x10u
#define Z8P_NPD_LDET_OPEN_FNUM           0x20u
#define Z8P_NPD_LDET_ZMOUNT_STR          0x40u /* name from live Z-mount bank */

/* 64 B frame summary offsets (little endian). */
#define Z8P_NPD_FR_MAGIC                 0x00u
#define Z8P_NPD_FR_SEQ                   0x04u
#define Z8P_NPD_FR_TS                    0x08u
#define Z8P_NPD_FR_INFER_US              0x10u /* u16 clamped 0..65535 */
#define Z8P_NPD_FR_HOOK_US               0x12u /* u16 clamped 0..65535 */
#define Z8P_NPD_FR_LENS_POS              0x14u /* s32 live 0xA037D963C */
#define Z8P_NPD_FR_AF_PERIOD_US          0x18u
#define Z8P_NPD_FR_SHOOT_MODE            0x1Cu
#define Z8P_NPD_FR_AF_SUBJ_MODE          0x1Eu
#define Z8P_NPD_FR_K_LENS                0x20u
#define Z8P_NPD_FR_COUNT                 0x24u
#define Z8P_NPD_FR_N_WIN                 0x26u
#define Z8P_NPD_FR_N_VALID_NIKON         0x27u
#define Z8P_NPD_FR_N_HIGHCONF_NN         0x28u
#define Z8P_NPD_FR_N_GATED_EMPTY         0x29u
#define Z8P_NPD_FR_SERVO_VEL_LO          0x2Au /* u16 low 16 bits of 0xA037DB940 */
#define Z8P_NPD_FR_NIKON_MED             0x2Cu
#define Z8P_NPD_FR_NN_MED                0x30u
#define Z8P_NPD_FR_NIKON_SPREAD          0x34u /* u16 clamped 0..65535 */
#define Z8P_NPD_FR_NN_SPREAD             0x36u /* u16 clamped 0..65535 */
#define Z8P_NPD_FR_LENS_TGT              0x38u /* s32 live 0xA037D9640 */
#define Z8P_NPD_FR_INVALID_LENS          0x7FFFFFFF
#define Z8P_NPD_FR_FLAGS                 0x3Cu

#define Z8P_NPD_FR_FLAG_BIMODAL          0x01u
#define Z8P_NPD_FR_FLAG_REDBOX           0x02u
#define Z8P_NPD_FR_FLAG_H20_BURST        0x04u
#define Z8P_NPD_FR_FLAG_SPARSE_REDBOX    0x08u
#define Z8P_NPD_FR_FLAG_TIERBC_REDBOX    0x10u
#define Z8P_NPD_FR_FLAG_LL_LEAD          0x20u
#define Z8P_NPD_FR_FLAG_LL_BRAKE         0x40u
#define Z8P_NPD_FR_FLAG_LL_DAMP          0x80u
#define Z8P_NPD_FR_FLAG_STEP_MOVE        0x0100u
#define Z8P_NPD_FR_FLAG_OP_SHIFT         12u /* bits[15:12] = Hook #9 drive_op */
#define Z8P_NPD_FR_FLAG_OP_MASK          0xF000u
#define Z8P_NPD_FR_FLAG_VEL_HI_SHIFT     16u /* bits[31:16] = hi 16 bits of 0xA037DB940 */

/* 8 B per-window tuple offsets. */
#define Z8P_NPD_WT_MODE_D                0u /* u8 (mode<<4)|(state_D&0xF) */
#define Z8P_NPD_WT_NN_QUAL               1u
#define Z8P_NPD_WT_NN_VALID              2u
#define Z8P_NPD_WT_FLAGS                 3u /* bit0 = gated             */
#define Z8P_NPD_WT_NIKON_DISP_Q4         4u /* s16, 0x7FFF = invalid    */
#define Z8P_NPD_WT_NN_FUSED_Q4           6u /* s16                      */
#define Z8P_NPD_WT_FLAG_GATED            0x01u
#define Z8P_NPD_WT_INVALID_DISP_S16      0x7FFF

/* Nikon C 3.11 verified ctx/record offsets (read-only). */
#define Z8P_NPD_CTX_COUNT         0x00000u
#define Z8P_NPD_CTX_ROW_OFF       0x8AFA2u
#define Z8P_NPD_CTX_ROI_FLAG      0x8AF10u
#define Z8P_NPD_CTX_ROI0          0x8AEE8u
#define Z8P_NPD_CTX_ROI1          0x8AEF0u
#define Z8P_NPD_CTX_K_LENS        0x89F2Cu
#define Z8P_NPD_CTX_G_OFF70       0x8B038u
#define Z8P_NPD_CTX_SCALE_0C      0x8AF62u
#define Z8P_NPD_CTX_MODE6_SHIFT   0x8AF60u
#define Z8P_NPD_CTX_W2_4E         0x89E8Eu
#define Z8P_NPD_CTX_GRID_A        0x73930u
#define Z8P_NPD_CTX_GRID_B        0x740E4u
#define Z8P_NPD_CTX_GRID_C        0x74898u
#define Z8P_NPD_CTX_GRID_D        0x74C72u
#define Z8P_NPD_CTX_GRID_E        0x7504Cu
#define Z8P_NPD_CTX_REC_BASE      4u
#define Z8P_NPD_REC_STRIDE        0x3BCu
#define Z8P_NPD_CTX_SPAN          0x8B040u
#define Z8P_NPD_LIN_TBL_VA        0xA037D2FD0ull
#define Z8P_NPD_LENS_POS_VA       0xA037D963Cull
#define Z8P_NPD_LENS_TGT_VA       0xA037D9640ull
#define Z8P_NPD_LIVE_POS_VA       0xA037D1F20ull /* s32 0x40DEE2B4 cached encoder pos */
#define Z8P_NPD_AF_TGT_PTR_OFF    0x58ull        /* *(u64*)(0xA037DBA50+0x58)+0x44 = tgt */
#define Z8P_NPD_SERVO_CMD_BASE_VA        0xA037DB940ull /* s32[4]: vel, tgt, ts, op */
#define Z8P_NPD_SERVO_VEL_VA             0xA037DB940ull /* s32 commanded velocity */
#define Z8P_NPD_SERVO_TGT_VA             0xA037DB944ull /* s32 final target pos */
#define Z8P_NPD_SERVO_OP_VA              0xA037DB94Cull /* u32 final drive_op */
#define Z8P_NPD_EXIF_LENS_MAKE_VA  0xA0456AAD8ull
#define Z8P_NPD_EXIF_LENS_MODEL_VA 0xA0456AADEull
#define Z8P_NPD_AF_LENS_INFO_VA    0xA037DBA50ull
#define Z8P_NPD_AF_LENS_ROOT_VA    0xA03751398ull
/* Live Z-mount LensModel/LensMake, parsed at lens attach (double-buffered). */
#define Z8P_NPD_ZMOUNT_GEN_VA        0xA045C5704ull /* u32 Z-mount proto gen (1 or 2) */
#define Z8P_NPD_ZMOUNT_IDX_VA        0xA045B70C4ull /* u32 double-buffer active index */
#define Z8P_NPD_ZMOUNT_BANK_BASE_VA  0xA045BB100ull /* committed Z-mount lens banks   */
#define Z8P_NPD_ZMOUNT_GEN1_STRIDE   0x1FBAull
#define Z8P_NPD_ZMOUNT_GEN1_MODEL    0x12ull
#define Z8P_NPD_ZMOUNT_GEN1_MAKE     0x52ull
#define Z8P_NPD_ZMOUNT_GEN2_STRIDE   0x51E3ull
#define Z8P_NPD_ZMOUNT_GEN2_MODEL    0x76ull
#define Z8P_NPD_ZMOUNT_GEN2_MAKE     0xB6ull
/* Deprecated, not used by NPD lens detection: +0x6BA read 0x100 mid-session. */
#define Z8P_NPD_LIVE_LENS_PKT_PTR_VA 0xA038FD760ull /* u64 -> Z-mount optical packet */
#define Z8P_NPD_INVALID_DISPARITY 0x3E700

#define Z8P_NPD_STATE_MAGIC 0x5353504Eu /* "NPSS" */

/* Per shoot-mode latency accumulator. */
typedef struct z8p_npd_mode_stat {
    uint64_t count;                 /* 0x00 */
    uint64_t infer_ticks_sum;       /* 0x08 */
    uint64_t hook_ticks_sum;        /* 0x10 */
    uint64_t infer_us_sum;          /* 0x18 */
    uint64_t hook_us_sum;           /* 0x20 */
    uint32_t infer_min_us;          /* 0x28 */
    uint32_t infer_max_us;          /* 0x2C */
    uint32_t hook_min_us;           /* 0x30 */
    uint32_t hook_max_us;           /* 0x34 */
} z8p_npd_mode_stat_t;
_Static_assert(sizeof(z8p_npd_mode_stat_t) == 56u, "mode stat layout");

/* Live shadow state at 0xA101D3C00..0xA101D3FFF (<= 1 KiB).  Live cumulative
 * counters live here; CPU1 serializes the 1,024 B NSH1 header from them. */
typedef struct z8p_npd_shadow_state {
    uint32_t magic;
    volatile uint32_t flushing;
    volatile uint32_t append_busy;
    volatile uint32_t score_seq;
    volatile uint32_t writes;
    volatile uint32_t ring_head;
    volatile uint32_t ring_count;
    volatile uint32_t ring_seq;
    volatile uint32_t have_last_h14;
    volatile uint32_t have_last_append;
    volatile uint32_t dropped_flushing;
    uint32_t reserved0;
    uint64_t cntfrq;
    uint64_t total_h14_frames;
    uint64_t total_windows_eval;
    uint64_t first_ts;
    uint64_t last_ts;
    uint64_t last_h14_ts;
    uint64_t last_append_ts;
    uint64_t last_flush_ts;
    uint64_t infer_ticks_sum;
    uint64_t total_hook_ticks_sum;
    uint64_t norm_ticks_sum;
    uint32_t infer_min_us;
    uint32_t infer_max_us;
    uint32_t hook_min_us;
    uint32_t hook_max_us;
    uint32_t infer_us_hist[16];
    uint32_t af_period_us_hist[16];
    z8p_npd_mode_stat_t mode[3];
    uint64_t clean_cnt;
    uint64_t single_err_sum;
    uint64_t fused_err_sum;
    uint64_t raw_c0_err_sum;
    uint64_t final_err_sum;
    uint32_t raw_c0_cnt;
    uint32_t final_cnt;
    uint32_t fused_lt_0p5;
    uint32_t fused_lt_1p0;
    uint32_t fused_lt_2p0;
    uint32_t single_sign_ok;
    uint32_t fused_sign_ok;
    uint32_t d3_total;
    uint32_t d3_empty_gated;
    uint32_t d3_nonempty;
    uint32_t d3_nn_highconf;
    uint32_t d3_nn_agree_lt2px;
    uint32_t d3_nn_checked_with_ref;
    uint32_t bimodal_frames;
    uint32_t bimodal_windows;
    uint32_t bimodal_nn_tighter_spread;
    uint32_t redbox_frames;
    uint32_t redbox_frames_nonempty;
    uint32_t redbox_frames_nn_rescued;
    uint32_t active_frames_written;
    uint32_t active_clean_wins;
    uint32_t active_d3_rescued_wins;
    uint32_t active_redbox_frames;
    uint32_t active_redbox_wins;
    uint32_t active_deadband_kept;
    uint32_t active_clamped_skip;
    uint32_t active_sparse_redbox_frames;
    uint32_t lens_profile_id;
    uint32_t lens_f_num_q8;
    uint32_t lens_mount_prop;
    int32_t  lens_disp_bias_q8;
    uint32_t lens_detect_flags;
    uint32_t lens_root_sig[4];
    uint8_t  lens_make[8];
    uint8_t  lens_model[48];
    uint64_t ll_prev_ts;
    int32_t  ll_prev_med_q8;
    uint32_t ll_have_prev;
    uint32_t ll_lead_frames;
    uint32_t ll_brake_frames;
    uint32_t ll_damp_frames;
    uint32_t active_tierbc_redbox_frames;
    int32_t  last_lens_pos;
    int32_t  last_lens_tgt;
    uint32_t have_last_lens_pos;
    uint32_t last_h9_seq;
    uint64_t op3_rev_ts;
    uint64_t op3_last_dir_ts;
    int32_t  op3_last_dir;
    uint32_t op3_pad;
    /* 05.29.00 S1 Active Eye-Center Single-Cell Selection counters */
    uint32_t s1_calls;
    uint32_t s1_applied_eye;
    uint32_t s1_applied_head;
    uint32_t s1_byp_sp;
    uint32_t s1_byp_nobox;
    uint32_t s1_fb_st;
    uint32_t s1_fb_inv;
    uint32_t s1_delta_abs_sum;
    uint32_t s1_fused_multi;
    uint32_t s1_row_shift_mask;
    uint32_t s1_f_open_q8;
    /* Last drive_op seen/emitted by any of the 3 guarded AF-C servo exits. */
    uint64_t last_servo_ts;
    uint32_t last_servo_op;
    uint32_t last_servo_pad;
    /* Neural PDAF v4.1 (#2 Eye-Guided Weighting + #3 Temporal Prior) */
    uint64_t s1_eye_ts;
    uint8_t  s1_eye_r;
    uint8_t  s1_eye_c;
    uint8_t  s1_eye_src;       /* 0=none, 1=Eye, 2=Bird Head */
    uint8_t  s1_eye_pad;
    uint32_t npd_eye_guided_frames;
    uint64_t tp_prev_ts;
    int32_t  tp_prev_disp_q8;  /* robust lag-space Q8 median (512*(lag-32)) */
    int32_t  tp_vel_q8;        /* damped EWMA disparity velocity in Q8 */
    int32_t  tp_prev_lens_pos;
    int16_t  tp_prev_eye_r;
    int16_t  tp_prev_eye_c;
    uint8_t  tp_valid;
    uint8_t  tp_have_lens;
    uint8_t  tp_have_eye;
    uint8_t  tp_pad;
    uint32_t npd_temp_prior_frames;
    uint32_t npd_temp_reset_frames;
    /* Rev8 3D-Tracking read-only probe snapshot */
    uint32_t td3_samples;
    uint32_t td3_d0_mode_mask;
    uint32_t td3_cfg_mode_mask;
    uint32_t td3_area_sel_mask;
    uint32_t td3_idle_act_hits;
    uint32_t td3_idle_modes;
    uint32_t td3_idle_d0_wh;
    uint32_t td3_idle_d0_cxy;
    uint32_t td3_idle_cfg_xy1;
    uint32_t td3_idle_cfg_xy2;
    uint32_t td3_act_modes;
    uint32_t td3_act_d0_wh;
    uint32_t td3_act_d0_cxy;
    uint32_t td3_act_cfg_xy1;
    uint32_t td3_act_cfg_xy2;
    uint32_t td3_act_cx_mm;
    uint32_t td3_act_cy_mm;
    uint32_t td3_idle_cx_mm;
    uint32_t td3_idle_cy_mm;
} z8p_npd_shadow_state_t;

_Static_assert(sizeof(z8p_npd_shadow_state_t) <= 1024u,
               "shadow state must fit 1 KiB");
_Static_assert(Z8P_NPD_SHADOW_HEADER_BYTES +
               Z8P_NPD_SHADOW_RING_BYTES + 8u ==
               Z8P_NPD_SHADOW_FILE_BYTES, "shadow file layout");
_Static_assert(Z8P_NPD_SHADOW_FRAME_SUMMARY +
               Z8P_NPD_SHADOW_WIN_TUPLES * Z8P_NPD_SHADOW_WIN_TUPLE_BYTES ==
               Z8P_NPD_SHADOW_FRAME_BYTES, "shadow frame layout");
_Static_assert(Z8P_NPD_SHADOW_OFF + Z8P_NPD_SHADOW_FILE_BYTES <=
               Z8P_NPD_STATE_OFF, "shadow image before state");
_Static_assert(Z8P_NPD_STATE_OFF - (Z8P_NPD_SHADOW_OFF +
               Z8P_NPD_SHADOW_FILE_BYTES) >= 1024u,
               ">=1 KiB cache line separation image/state");
_Static_assert(Z8P_NPD_STATE_OFF + sizeof(z8p_npd_shadow_state_t) <=
               Z8P_NPD_WINDOW_BYTES, "shadow state fits 80 KiB window");
_Static_assert(Z8P_NPD_WS_OFF + sizeof(z8_npd_workspace_t) <=
               Z8P_NPD_SHADOW_OFF, "workspace fits 16 KiB slot");

struct z8p_control;
struct z8p_servo_out_arg;

#if Z8P_NPD_CAP_ENABLED
void z8p_npd_init(struct z8p_control *c);
void z8p_npd_on_grid_done(uint64_t ctx_va);
void z8p_servo_op3_guard_hook(struct z8p_servo_out_arg *arg);
void z8p_servo_op3_guard_e530_hook(struct z8p_servo_out_arg *arg);
void z8p_npd_poll(struct z8p_control *c);
uint8_t *z8p_npd_staging(void);
z8p_npd_shadow_state_t *z8p_npd_state(void);
z8_npd_workspace_t *z8p_npd_workspace(void);
#else
static inline void z8p_npd_init(struct z8p_control *c) { (void)c; }
static inline void z8p_npd_on_grid_done(uint64_t ctx_va) { (void)ctx_va; }
static inline void z8p_servo_op3_guard_hook(struct z8p_servo_out_arg *arg) { (void)arg; }
static inline void z8p_servo_op3_guard_e530_hook(struct z8p_servo_out_arg *arg) { (void)arg; }
static inline void z8p_npd_poll(struct z8p_control *c) { (void)c; }
static inline uint8_t *z8p_npd_staging(void) { return 0; }
static inline z8p_npd_shadow_state_t *z8p_npd_state(void) { return 0; }
static inline z8_npd_workspace_t *z8p_npd_workspace(void) { return 0; }
#endif

#endif /* Z8_PROBE_NPD_H */
