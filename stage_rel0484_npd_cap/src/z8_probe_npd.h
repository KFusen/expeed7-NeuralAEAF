/* 04.84.00 Neural PDAF 16-window (4x4) 2x65 waveform recorder (`Z8NPDxx.BIN`).
 *
 * PURE READ-ONLY Hook #14 observer.  Every dereference of live Nikon DDR is
 * aperture- and alignment-checked; the only writable memory used is the
 * private 80 KiB page-walk-proven RW window
 *     0xA101C0000 .. 0xA101D4000 (Z8P_SCRATCH_VA .. Z8P_CONTROL_VA).
 * It is backed by a static 80 KiB buffer on Z8_PROBE_HOST_TEST.
 *
 * File layout (little endian, exactly 74,824 bytes):
 *   File Header  64 B
 *   8 frames x 9,344 B = 64 B frame header + 16 x 580 B windows
 *   File Footer   8 B  ("END4", CRC32 over the first 74,820 bytes)
 *
 * Per window (580 B):
 *   60 B metadata + 260 B L[65] + 260 B R[65] (s32 LE each).
 *
 * Lock-free single-buffer state machine (FILLING=0, READY=1):
 *   CPU0 z8p_npd_on_grid_done() fills frames until n_frames == 8, then
 *        dmb ish + state = READY.
 *   CPU1 z8p_npd_poll() (called next to z8p_np2k_poll) finalizes the header
 *        and CRC32, emits A:\/B:\Z8NPD00.BIN..Z8NPD23.BIN via z8p_card_emit,
 *        and on success increments file_idx, dmb ish, resets n_frames = 0
 *        and state = FILLING.
 *
 * The recorder performs zero AF writes, zero Nikon function calls from
 * Hook #14, no SIMD/FP, no division, no `at s1e1r`/`par_el1`.
 */
#ifndef Z8_PROBE_NPD_H
#define Z8_PROBE_NPD_H

#include <stdint.h>

#ifndef Z8P_NPD_CAP_ENABLED
#define Z8P_NPD_CAP_ENABLED 1
#endif

#define Z8P_NPD_FILE_BYTES        74824u
#define Z8P_NPD_HEADER_BYTES      64u
#define Z8P_NPD_FRAMES            8u
#define Z8P_NPD_FRAME_BYTES       9344u
#define Z8P_NPD_FRAME_HEADER      64u
#define Z8P_NPD_WINDOWS           16u
#define Z8P_NPD_WIN_BYTES         580u
#define Z8P_NPD_WIN_META_BYTES    60u
#define Z8P_NPD_L_BYTES           260u
#define Z8P_NPD_R_BYTES           260u
#define Z8P_NPD_MAX_FILES         96u
#define Z8P_NPD_FRAME0_OFF        64u
#define Z8P_NPD_FOOTER_OFF        74816u
#define Z8P_NPD_CRC_OFF           74820u
#define Z8P_NPD_CRC_LEN           74820u

/* Private 80 KiB RW staging window: 0xA101C0000..0xA101D4000. */
#define Z8P_NPD_STAGING_BYTES     81920u
#define Z8P_NPD_IMG_OFF           0u
#define Z8P_NPD_STATE_OFF         0x12480u

/* File header 64 B offsets. */
#define Z8P_NPD_H_MAGIC           0u     /* "NPD1"                      */
#define Z8P_NPD_H_VERSION         4u     /* u32 = 1                     */
#define Z8P_NPD_H_FILE_IDX        8u
#define Z8P_NPD_H_N_FRAMES        12u
#define Z8P_NPD_H_FRAME_BYTES     16u    /* 9344                        */
#define Z8P_NPD_H_WIN_BYTES       20u    /* 580                         */
#define Z8P_NPD_H_CNTFRQ          24u
#define Z8P_NPD_H_TOTAL_H14       28u
#define Z8P_NPD_H_FIRST_TS        32u    /* u64                         */
#define Z8P_NPD_H_LAST_TS         40u    /* u64                         */
#define Z8P_NPD_H_TOTAL_CAPTURED  48u
#define Z8P_NPD_H_DROPPED_BUSY    52u
#define Z8P_NPD_H_RESERVED        56u    /* legacy alias (v1 u32[2] = 0) */
#define Z8P_NPD_FILE_VERSION        2u
#define Z8P_NPD_H_LENS_FNUM_FLAGS   56u  /* low16=f_num_q8, hi16=cap_flags */
#define Z8P_NPD_H_LENS_MOUNT_PROP   60u  /* mount2c | (prop44 << 16)       */

/* Frame header 64 B offsets (natural layout, all fields LE). */
#define Z8P_NPD_FH_MAGIC          0u     /* "FR84"                      */
#define Z8P_NPD_FH_SEQ            4u     /* u32                         */
#define Z8P_NPD_FH_TS             8u     /* u64                         */
#define Z8P_NPD_FH_COUNT          16u    /* u16                         */
#define Z8P_NPD_FH_ROW_OFF        18u    /* u16                         */
#define Z8P_NPD_FH_ROI_C0         20u    /* s16                         */
#define Z8P_NPD_FH_ROI_R0         22u    /* s16                         */
#define Z8P_NPD_FH_ROI_C1         24u    /* s16                         */
#define Z8P_NPD_FH_ROI_R1         26u    /* s16                         */
#define Z8P_NPD_FH_ROI_FLAG       28u    /* u32                         */
#define Z8P_NPD_FH_K_LENS         32u    /* u32                         */
#define Z8P_NPD_FH_G_OFF70        36u    /* s32                         */
#define Z8P_NPD_FH_SCALE_0C       40u    /* u16                         */
#define Z8P_NPD_FH_MODE6_SHIFT    42u    /* u16                         */
#define Z8P_NPD_FH_W2_4E          44u    /* u16                         */
#define Z8P_NPD_FH_N_WIN          46u    /* u8                          */
#define Z8P_NPD_FH_N_VALID_WIN    47u    /* u8                          */
#define Z8P_NPD_FH_LENS_POS       48u    /* s32                         */
#define Z8P_NPD_FH_LENS_TGT       52u    /* s32                         */
#define Z8P_NPD_FH_SHOOT_MODE     56u    /* u16                         */
#define Z8P_NPD_FH_AF_SUBJ_MODE   58u    /* u16                         */
#define Z8P_NPD_FH_H14_FRAME_ID   60u    /* u32                         */

/* Per window 580 B offsets: 60 B metadata + L[65] + R[65]. */
#define Z8P_NPD_W_K               0u     /* u16 record index            */
#define Z8P_NPD_W_GRID_IDX        2u     /* u16                         */
#define Z8P_NPD_W_COL             4u     /* u16                         */
#define Z8P_NPD_W_ROW             6u     /* u16                         */
#define Z8P_NPD_W_MODE            8u     /* u8                          */
#define Z8P_NPD_W_MATCH_TYPE      9u     /* u8 (rec +0x3AA)             */
#define Z8P_NPD_W_STATE_D         10u    /* u8 (rec +0x018)             */
#define Z8P_NPD_W_PAD0            11u    /* u8 = 0                      */
#define Z8P_NPD_W_E_FLAGS         12u    /* u16 ctx+0x7504C+2*grid_idx  */
#define Z8P_NPD_W_SHIFT_GAIN_54   14u    /* u16 rec+0x054               */
#define Z8P_NPD_W_K_LR            16u    /* s32 rec+0x01C               */
#define Z8P_NPD_W_K_L             20u    /* s32 rec+0x020               */
#define Z8P_NPD_W_K_R             24u    /* s32 rec+0x024               */
#define Z8P_NPD_W_K_CH            28u    /* s32 rec+0x028               */
#define Z8P_NPD_W_DISPARITY_Q8    32u    /* s32 rec+0x3B4               */
#define Z8P_NPD_W_OFFSET_10       36u    /* s32 rec+0x3AC               */
#define Z8P_NPD_W_RAW_DEFOCUS_C0  40u    /* s32 rec+0x0C0               */
#define Z8P_NPD_W_LIN_DEFOCUS_14  44u    /* s32 rec+0x014               */
#define Z8P_NPD_W_FIELD_CURV_4C   48u    /* s32 rec+0x04C               */
#define Z8P_NPD_W_FINAL_A         52u    /* s32 rec+0x088               */
#define Z8P_NPD_W_B_340           56u    /* s32 rec+0x340               */
#define Z8P_NPD_W_L               60u    /* s32[65], 260 B, rec+0x138   */
#define Z8P_NPD_W_R               320u   /* s32[65], 260 B, rec+0x23C   */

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
#define Z8P_NPD_CTX_GRID_C        0x74898u
#define Z8P_NPD_CTX_GRID_E        0x7504Cu
#define Z8P_NPD_CTX_REC_BASE      4u
#define Z8P_NPD_REC_STRIDE        0x3BCu
/* Whole ctx span needed for header fields + all 493 records + grid E. */
#define Z8P_NPD_CTX_SPAN          0x8B040u
#define Z8P_NPD_LENS_POS_VA       0xA037D963Cull
#define Z8P_NPD_LENS_TGT_VA       0xA037D9640ull
#define Z8P_NPD_LIVE_POS_VA         0xA037D1F20ull /* s32 live lens encoder pos */
#define Z8P_NPD_SERVO_TGT_VA        0xA037DB944ull /* s32 live servo target     */
#define Z8P_NPD_AF_LENS_INFO_VA     0xA037DBA50ull /* +0x28 mount_prop, +0x30 f_num_q8 */
#define Z8P_NPD_CAP_FL_LIVE_POS     0x0001u
#define Z8P_NPD_CAP_FL_LIVE_TGT     0x0002u
#define Z8P_NPD_CAP_FL_FNUM         0x0004u
#define Z8P_NPD_CAP_FL_MOUNT        0x0008u

/* Staging-only persistent state (not part of the emitted file).  It lives
 * at Z8P_NPD_STATE_OFF inside the same 80 KiB private RW window. */
typedef struct z8p_npd_state {
    uint32_t magic;                 /* 0x000 Z8P_NPD_STATE_MAGIC */
    volatile uint32_t state;        /* 0x004 FILLING=0 / READY=1 */
    volatile uint32_t file_idx;     /* 0x008 0..20               */
    volatile uint32_t n_frames;     /* 0x00C 0..14               */
    volatile uint32_t total_h14_hits; /* 0x010 every Hook #14 hit */
    volatile uint32_t dropped_busy;   /* 0x014 hit while READY     */
    volatile uint32_t total_captured; /* 0x018 frames written      */
    volatile uint32_t last_lens_pos;  /* 0x01C s32 bits            */
    volatile uint32_t have_last;      /* 0x020 1 after first frame */
    volatile uint32_t pad0;           /* 0x024 = 0                 */
    volatile uint64_t last_capture_ts;/* 0x028 CNTVCT of last cap  */
    uint32_t lens_fnum_flags;         /* 0x030 low16=f_num_q8, hi16=cap_flags */
    uint32_t lens_mount_prop;         /* 0x034 mount2c | (prop44 << 16)       */
    uint32_t reserved[2];             /* 0x038..0x03F = 0                     */
} z8p_npd_state_t;

_Static_assert(sizeof(z8p_npd_state_t) == 0x40u,
               "NPD state layout");
_Static_assert(Z8P_NPD_HEADER_BYTES + Z8P_NPD_FRAMES * Z8P_NPD_FRAME_BYTES +
               8u == Z8P_NPD_FILE_BYTES, "NPD file layout");
_Static_assert(Z8P_NPD_FRAME_HEADER + Z8P_NPD_WINDOWS * Z8P_NPD_WIN_BYTES ==
               Z8P_NPD_FRAME_BYTES, "NPD frame layout");
_Static_assert(Z8P_NPD_WIN_META_BYTES + Z8P_NPD_L_BYTES + Z8P_NPD_R_BYTES ==
               Z8P_NPD_WIN_BYTES, "NPD window layout");
_Static_assert(Z8P_NPD_FOOTER_OFF + 8u == Z8P_NPD_FILE_BYTES,
               "NPD footer offset");
_Static_assert(Z8P_NPD_IMG_OFF + Z8P_NPD_FILE_BYTES <= Z8P_NPD_STATE_OFF,
               "NPD image fits before state");
_Static_assert(Z8P_NPD_STATE_OFF + sizeof(z8p_npd_state_t) <=
               Z8P_NPD_STAGING_BYTES, "NPD state fits in 80 KiB");

#define Z8P_NPD_STATE_MAGIC 0x5344504Eu  /* "NPDS" */

#define Z8P_NPD_FILLING 0u
#define Z8P_NPD_READY   1u

struct z8p_control;

#if Z8P_NPD_CAP_ENABLED
void z8p_npd_init(struct z8p_control *c);
void z8p_npd_on_grid_done(uint64_t ctx_va);
void z8p_npd_poll(struct z8p_control *c);
uint8_t *z8p_npd_staging(void);
z8p_npd_state_t *z8p_npd_state(void);
#else
static inline void z8p_npd_init(struct z8p_control *c) { (void)c; }
static inline void z8p_npd_on_grid_done(uint64_t ctx_va) { (void)ctx_va; }
static inline void z8p_npd_poll(struct z8p_control *c) { (void)c; }
static inline uint8_t *z8p_npd_staging(void) { return 0; }
static inline z8p_npd_state_t *z8p_npd_state(void) { return 0; }
#endif

#endif /* Z8_PROBE_NPD_H */
