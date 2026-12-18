/* 04.68.00 Hardware-Parallel Dual-Skeleton Direct AF Fusion
 * (`Z8BRNP2K.BIN` v2).
 *
 * PURE DDR-ONLY, VALIDATED: every dereference is checked against one of the
 * three real-Z8 RAM apertures (low cached 0x40000000..0x80000000, primary
 * 0x840000000..0xB00000000, high cached alias 0xC40000000..0xF00000000),
 * 4-byte (or 2-byte for u16) alignment and whole-range fit.  No MMIO, no
 * `at s1e1r`, no `par_el1`, no NEON/FP, no division.
 *
 * v2 is exactly 2,048 bytes.  It carries both live skeleton box arrays
 * (16 x 16 B `0x1F` People and 16 x 16 B `0x20` Bird), the live RAM threshold
 * tables, the H1/H2/H3 counters, the mode/context telemetry, and the 04.68
 * `DIG1` calibration block at 0x300.  Files written by 04.66 have zeros at
 * 0x300 and are still accepted by the parser.
 *
 * File layout (little endian):
 *   0x000  magic "NP2K", version=2, hdr_bytes=0x40, total=2048, flags
 *   0x010  cntfrq, mode_2c94, mode_seen_mask, ctx_mask
 *   0x020  np2k_ptr0 u64, sample_ticks u64
 *   0x030  init_flag, stream_w, stream_h, writes
 *   0x040  h1_hits, h1_cmd1d_calls, h1_launch_1f, h1_launch_20   (u64)
 *   0x060  h2_hits, h2_nonzero_hits, h3_hits, h3_nonzero_hits   (u64)
 *   0x080  min_dt_1f, min_dt_20                                  (u64)
 *   0x090  last_1f_count, last_20_count                           (u32)
 *   0x098  last_1f_cv, last_20_cv                                (u64)
 *   0x0A8  np2k_0x1d_loaded, max_1f_seen, max_20_seen, reserved0 (u32)
 *   0x0B8  desc_1f, desc_20                                      (u64)
 *   0x0C8  thr_1f[10] (u16, live +0x598 copy)
 *   0x0DC  thr_20[8]  (u16, live +0x760 copy)
 *   0x0EC  reserved1
 *   0x0F0  ani_count, veh_count
 *   0x0F8  reserved2 u64
 *   0x100  ani_boxes[16][16]  (`0x1F` People skeleton keypoints)
 *   0x200  veh_boxes[16][16]  (`0x20` Bird skeleton keypoints)
 *   0x300  DIG1 diagnostic block (04.68; all zero in a 04.66 file)
 *   0x340 .. 0x7FB reserved
 *   0x7FC  IEEE CRC32 over 0x000..0x7FB
 */
#ifndef Z8_PROBE_NP2K_H
#define Z8_PROBE_NP2K_H

#include <stdint.h>

#ifndef Z8P_NP2K_ENABLED
#define Z8P_NP2K_ENABLED 1
#endif

/* 04.83.00 clean-daily: firmware builds compile the Z8BRNP2K.BIN card
 * serializer out completely (card-logged probe only in host tests). */
#ifndef Z8P_NP2K_CARD_LOG_ENABLED
#ifdef Z8_PROBE_HOST_TEST
#define Z8P_NP2K_CARD_LOG_ENABLED 1
#else
#define Z8P_NP2K_CARD_LOG_ENABLED 0
#endif
#endif

#define Z8P_NP2K_FILE_BYTES   2048u
/* 04.66: the retired PPL 4 KiB workspace at DMA+0x7000 is the only window
 * that never overlaps a live 96x64 NV12 crop (ends at 0x6F44). */
#define Z8P_NP2K_IMAGE_OFF    0x7000u  /* 2,048 B image inside Z8P_DMA */
#define Z8P_NP2K_STATE_OFF    0x7800u  /* 256 B persistent writer state */
#define Z8P_NP2K_STATE_BYTES  0x0100u
#define Z8P_NP2K_IPU_PROBE_OFF   0x78C0u  /* 64 B IPU vs NeuPro-S probe in state tail */
#define Z8P_NP2K_IPU_PROBE_BYTES 0x0040u
/* 04.68: live fresh-frame dual-skeleton buffer in the free DMA tail.  The
 * richest-frame diagnostic latch (`np2k_dual.last_1f_boxes`) deliberately
 * stays separate from this live AF fusion state. */
#define Z8P_NP2K_LIVE_OFF     0x7900u
#define Z8P_NP2K_LIVE_BYTES   0x0700u
#define Z8P_NP2K_LIVE_MAGIC   0x564C504Eu  /* "NPLV" */
#define Z8P_NP2K_FUSE_MAGIC   0x31535546u  /* "FUS1" */
#define Z8P_NP2K_SKM_MAGIC    0x314D4B53u  /* "SKM1" */
#define Z8P_NP2K_HZ60_MAGIC   0x30365A48u  /* "HZ60" */
#define Z8P_NP2K_UPIN_MAGIC   0x4E495055u  /* "UPIN" */
#define Z8P_NP2K_UP73_MAGIC   0x33375055u  /* "UP73" */
#define Z8P_NP2K_SP74_MAGIC   0x34375053u  /* "SP74" */
#define Z8P_NP2K_PD74_MAGIC   0x34374450u  /* "PD74" */
#define Z8P_NP2K_H20D_MAGIC   0x44303248u  /* "H20D" @ SP74 buf2[144] */
#define Z8P_NP2K_SP74_OFF     0x0460u
#define Z8P_NP2K_PD74_OFF     0x0560u
#define Z8P_NP2K_SP74_BYTES   0x0100u
#define Z8P_NP2K_PD74_BYTES   0x0280u
#define Z8P_NP2K_MAGIC        "NP2K"
#define Z8P_NP2K_VERSION      2u
#define Z8P_NP2K_HDR_BYTES    0x40u

#define Z8P_NP2K_PATH_A       "A:\\Z8BRNP2K.BIN"
#define Z8P_NP2K_PATH_B       "B:\\Z8BRNP2K.BIN"

/* Nikon Z8 C 3.11 verified 40-bit DDR addresses. */
#define Z8P_NP2K_CTX_VA         0xA03BD1DE8ull
#define Z8P_NP2K_STREAM_VA      0xA03BD4340ull
#define Z8P_NP2K_STREAM_STRIDE  0x1A0ull
#define Z8P_NP2K_STREAM_OFF     0x120ull
#define Z8P_NP2K_CTX_STATE_VA   0xA029463B8ull
#define Z8P_NP2K_FRAME_LO_VA    0xA03BD25D0ull
/* NeuPro-S (w2==1) vs IPU (w2==0) selector & output descriptors inside
 * 0xA03BD1DE8 (verified from 0x40FE73F4, 0x40FE76DC, 0x40FE7BB0, 0x40FE7E9C). */
#define Z8P_NP2K_IS_NP2K_1F_OFF 0x3F0u   /* u32: 1=ELF3 0x1F, 0=IPU 740/744 */
#define Z8P_NP2K_OUT_1F_OFF     0x410u   /* u64: ELF3 0x1F output desc VA   */
#define Z8P_NP2K_DESC_1F_OFF    0x438u   /* u64: IPU 740/744 desc VA        */
#define Z8P_NP2K_BOX_1F_OFF     0x490u   /* IPU 740/744 inline 16B boxes    */
#define Z8P_NP2K_THR_1F_OFF     0x598u   /* IPU 740/744 RAM thresholds (RO) */
#define Z8P_NP2K_IS_NP2K_20_OFF 0x5B8u   /* u32: 1=ELF3 0x20, 0=IPU 750/770 */
#define Z8P_NP2K_OUT_20_OFF     0x5D8u   /* u64: ELF3 0x20 output desc VA   */
#define Z8P_NP2K_DESC_20_OFF    0x600u   /* u64: IPU 750/770 desc VA        */
#define Z8P_NP2K_BOX_20_OFF     0x658u   /* IPU 750/770 inline 16B boxes    */
#define Z8P_NP2K_THR_20_OFF     0x760u   /* IPU 750/770 RAM thresholds (RO) */
#define Z8P_NP2K_DESC_COUNT     0x40u
#define Z8P_NP2K_BOOT_FLAG_OFF  5576u    /* u8 at 0xA03BD25D0+5576          */
#define Z8P_NP2K_PEND_1D_OFF    0x1D50u  /* u8 at 0xA03BD25D0+0x1D50        */
#define Z8P_NP2K_MAX_BOXES      16u

/* Writer policy: at most 30 tiny card writes per boot (3-minute capture window
 * at 6 s intervals); re-emit on a mode change or after ~5 s so the file stays
 * fresh. */
#define Z8P_NP2K_MAX_WRITES   30u
#define Z8P_NP2K_REFRESH_S    5u
#define Z8P_NP2K_H1_IDLE_HITS 30u

/* Header flags. */
#define Z8P_NP2K_FL_LIVE      0x0001u
#define Z8P_NP2K_FL_INIT      0x0002u
#define Z8P_NP2K_FL_H1        0x0004u
#define Z8P_NP2K_FL_H2        0x0008u
#define Z8P_NP2K_FL_H3        0x0010u
#define Z8P_NP2K_FL_CAP1F     0x0020u
#define Z8P_NP2K_FL_CAP20     0x0040u
#define Z8P_NP2K_FL_THR1F     0x0080u
#define Z8P_NP2K_FL_THR20     0x0100u
#define Z8P_NP2K_FL_STREAM    0x0200u

/* 04.68 `DIG1` calibration block at file offset 0x300.  The header flags and
 * every byte in 0x000..0x2FF keep their exact 04.66 meaning; the block is
 * detected by its magic, never by a new flag bit. */
#define Z8P_NP2K_DIAG_MAGIC   0x31474944u  /* "DIG1" */
#define Z8P_NP2K_DIAG_OFF     0x300u

/* H1 per-guard failure bitmap (cumulative OR in z8p_np2k_dual_t). */
#define Z8P_NP2K_H1_FAIL_CTX       0x0001u  /* ctx not in a RAM aperture    */
#define Z8P_NP2K_H1_FAIL_X21       0x0002u  /* x21 not in a RAM aperture    */
#define Z8P_NP2K_H1_FAIL_FRAME     0x0004u  /* frame invalid / not RAM      */
#define Z8P_NP2K_H1_FAIL_CFG       0x0008u  /* cfg invalid / not RAM        */
#define Z8P_NP2K_H1_FAIL_MODE      0x0010u  /* mode or mask load failed     */
#define Z8P_NP2K_H1_FAIL_LV_OFF    0x0020u  /* LiveView gate closed         */
#define Z8P_NP2K_H1_FAIL_PTR0_BAD  0x0040u  /* np2k_ptr0 outside RAM        */

/* Runtime `diag_flags` bits (RAM only; not part of the file block). */
#define Z8P_NP2K_DIAG_CTX_SEEN     0x0001u
#define Z8P_NP2K_DIAG_FRAME_SEEN   0x0002u
#define Z8P_NP2K_DIAG_CFG_SEEN     0x0004u
#define Z8P_NP2K_DIAG_H1_FAILED    0x0008u
#define Z8P_NP2K_DIAG_1F_SEEN      0x0010u
#define Z8P_NP2K_DIAG_20_SEEN      0x0020u
#define Z8P_NP2K_DIAG_H2_CADENCE   0x0040u
#define Z8P_NP2K_DIAG_H3_CADENCE   0x0080u

/* Live calibrated RAM thresholds written by H1. */
#define Z8P_NP2K_THR1F_COUNT  10u
#define Z8P_NP2K_THR20_COUNT  8u

/* 04.68 live direct-AF fusion telemetry.  Exactly 72 bytes so the FUS1
 * block at file 0x340 remains inside 0x340..0x39F. */
typedef struct z8p_np2k_fuse_stats {
    uint32_t ppl_calls;
    uint32_t ppl_fresh_1f;
    uint32_t ppl_synth_p4;
    uint32_t ppl_head_promote;
    uint32_t ppl_bridge_drop;
    uint32_t ppl_yield_native;
    uint32_t ppl_reject_gate;
    uint32_t ppl_last_eye_xy;         /* tx | (ty << 16) */
    uint32_t ppl_last_eye_score;
    uint32_t bird_calls;
    uint32_t bird_fresh_20;
    uint32_t bird_refine_p3;
    uint32_t bird_promote_p3;
    uint32_t bird_fullarea_apply;
    uint32_t bird_yield_slim;
    uint32_t bird_reject_gate;
    uint32_t bird_last_eye_xy;
    uint32_t bird_last_eye_score;
} z8p_np2k_fuse_stats_t;

_Static_assert(sizeof(z8p_np2k_fuse_stats_t) == 72u,
               "NP2K fuse stats layout");

/* 04.71 Skeleton-Master + Phase 3 telemetry block (`SKM1` at 0x3A0..0x3FF).
 * Exactly 92 bytes so magic (4 B) + stats (92 B) = 96 B (0x3A0..0x3FF). */
typedef struct z8p_np2k_skm_stats {
    uint32_t ppl_master_takeover;
    uint32_t ppl_tier2_head;
    uint32_t ppl_tier3_shldr;
    uint32_t ppl_bridge_m1;
    uint32_t ppl_cold_peek;
    uint32_t ppl_vel_lead;
    uint32_t bird_p4_synth;
    uint32_t bird_tier2_geom;
    uint32_t bird_tier3_hold;
    uint32_t bird_bridge_drop;
    uint32_t bird_wide_roi;
    uint32_t bird_vel_lead;
    uint32_t h7_depth_hold;
    uint32_t h7_depth_rack;
    int32_t  h7_depth_pos;
    uint32_t h7_depth_conf;
    uint32_t ppl_rej_mode;
    uint32_t ppl_rej_anchor;
    uint32_t ppl_rej_stale;
    uint32_t ppl_rej_roi;
    uint32_t ppl_rej_bridge;
    uint32_t last_ppl_vxy;
    uint32_t last_bird_vxy;
} z8p_np2k_skm_stats_t;

_Static_assert(sizeof(z8p_np2k_skm_stats_t) == 92u,
               "NP2K SKM1 stats layout");

/* 04.71 60 Hz People H1 alternating-IPU-skip + H20 cadence telemetry
 * (`HZ60` at 0x400..0x41F: magic 4 B + 28 B = 32 B). */
typedef struct z8p_np2k_hz60_stats {
    uint32_t h1_ppl_60hz_skips;
    uint32_t shoot_mode_last;         /* *(u32*)(*(u64*)(ctx+16)+4), 0x200.. */
    uint32_t shoot_mode_mask;         /* bit (id - 0x200) for 0x200..0x21F  */
    uint32_t sched_cfg_last;          /* [x21+0x218/21C/220/224] packed u8  */
    uint32_t sched_cfg_alt;           /* non-0x200 or changed cadence cfg   */
    uint32_t h1_ppl_60hz_elig;        /* eligible frames seen by H1 60 Hz   */
    uint32_t h1_ppl_60hz_bail;        /* frames kept full IPU+0x1F safely   */
} z8p_np2k_hz60_stats_t;

_Static_assert(sizeof(z8p_np2k_hz60_stats_t) == 28u,
               "NP2K HZ60 stats layout");

/* 04.72 upstream native IPU-700 People bucket injection telemetry
 * (`UPIN` at 0x420..0x43F: magic 4 B + 28 B = 32 B). */
typedef struct z8p_np2k_upin_stats {
    uint32_t up_calls;          /* H2 People frames evaluated for upstream   */
    uint32_t up_inject_total;   /* total frames injected into Buckets 0/1/2  */
    uint32_t up_inject_odd60;   /* injections on 60 Hz odd-skip frames       */
    uint32_t up_inject_miss;    /* injections when IPU 700 returned 0 People */
    uint32_t up_inject_promote; /* injections adding Head/Face to Body-only  */
    uint32_t up_tier_pack;      /* u8 t1 | (t2<<8) | (t3<<16) | (eyes<<24)   */
    uint32_t up_skip_pack;      /* u8 badptr|(done0_0<<8)|(ipuok<<16)|(np<<24)*/
} z8p_np2k_upin_stats_t;

_Static_assert(sizeof(z8p_np2k_upin_stats_t) == 28u,
               "NP2K UPIN stats layout");

/* 04.73 a7R6-style switching, same-source clamped motion lead & ID welding
 * (`UP73` at 0x440..0x457: magic 4 B + 20 B = 24 B). */
typedef struct z8p_np2k_up73_stats {
    uint32_t up_odd60_yield;    /* odd60 frames cleanly yielded in NATIVE_LOCK */
    uint32_t up_vel_leads;      /* upstream same-source clamped motion leads   */
    uint32_t up_tree_ext_hits;  /* Tier 3b (1-shldr+ear/elbow) + Tier 4 (2f)   */
    uint32_t up_id_welds;       /* candidates welded to IPU-700 Locked ID      */
    uint32_t up_diag_pack;      /* u8 skip0 | (scale_ok<<8) | (vx<<16)|(vy<<24)*/
} z8p_np2k_up73_stats_t;

_Static_assert(sizeof(z8p_np2k_up73_stats_t) == 20u,
               "NP2K UP73 stats layout");

/* 04.74 `SP74` one-shot Stage-2 input snapshot (`Z8BRNP2K.BIN` 0x460..0x55F).
 * Exactly 256 B: header 0x00..0x2F + raw 0xD0-byte Stage-2 buf2 copy. */
typedef struct z8p_np2k_sp74 {
    uint32_t magic;          /* 0x00 "SP74"                                  */
    uint32_t flags;          /* 0x04 bit0 latch, bit1 one-shot, bit2 p_self,
                              *      bit3 DSH-B2 buckets pointer matched     */
    uint64_t buf2_va;        /* 0x08 validated Stage-2 descriptor +0x18 VA   */
    uint64_t p_self_ptr;     /* 0x10 *(u64*)(0xA03870C80 + 0x8B178)          */
    uint16_t box[6];         /* 0x18 winning 0x1F eye (or lb[0])             */
    uint32_t s2_skip_cnt;    /* 0x24 HZ60 h1_ppl_60hz_skips                  */
    uint32_t bkt_mismatch;   /* 0x28 DSH-B2 bucket pointer mismatches        */
    uint32_t h1_vsync_saves; /* 0x2C H1 60 Hz VSync-safe 0x1F saves          */
    uint8_t  buf2[208];      /* 0x30..0xFF raw Stage-2 / CDNN tensor probe   */
} z8p_np2k_sp74_t;

_Static_assert(sizeof(z8p_np2k_sp74_t) == 256u, "NP2K SP74 layout");
_Static_assert(__builtin_offsetof(z8p_np2k_sp74_t, buf2) == 0x30u,
               "NP2K SP74 buf2 offset");

/* 04.74 `PD74` read-only phase-detect profile snapshot (0x560..0x7DF).
 * Exactly 640 B.  All source reads are guarded by np2k_ram_ok/np2k_ld* in
 * z8p_np2k_build (CPU1), so no live state is consumed. */
typedef struct z8p_np2k_pd74 {
    uint32_t magic;          /* 0x000 "PD74"                                  */
    uint32_t flags;          /* 0x004 bit0 lr_ok, bit1 pool_ok, bit2 nonzero,
                              *       bit3 grid_ok                             */
    uint64_t pool_base;      /* 0x008 *(u64*)(0xA037D2FD0 + 0x38)            */
    uint32_t l_meta0;        /* 0x010 0xA037D2D90 + 0x104                     */
    uint32_t l_meta1;        /* 0x014 0xA037D2D90 + 0x108                     */
    uint32_t r_meta0;        /* 0x018 0xA037D2EA0 + 0x104                     */
    uint32_t r_meta1;        /* 0x01C 0xA037D2EA0 + 0x108                     */
    int32_t  l_prof[65];     /* 0x020..0x123                                  */
    int32_t  r_prof[65];     /* 0x124..0x227                                  */
    uint8_t  centers[88];    /* 0x228..0x27F: 4 x 20 B + 8 B pad              */
} z8p_np2k_pd74_t;

_Static_assert(sizeof(z8p_np2k_pd74_t) == 640u, "NP2K PD74 layout");
_Static_assert(__builtin_offsetof(z8p_np2k_pd74_t, l_prof) == 0x020u,
               "NP2K PD74 L profile offset");
_Static_assert(__builtin_offsetof(z8p_np2k_pd74_t, r_prof) == 0x124u,
               "NP2K PD74 R profile offset");
_Static_assert(__builtin_offsetof(z8p_np2k_pd74_t, centers) == 0x228u,
               "NP2K PD74 center-window offset");

/* Pure-integer kinematic eye velocity tracker (sensor coords 8256x5504). */
typedef struct z8p_np2k_vel {
    uint64_t last_cv;
    uint16_t last_x;
    uint16_t last_y;
    int16_t  vx;
    int16_t  vy;
    uint32_t valid;
    uint8_t  streak_x;
    uint8_t  streak_y;
    uint16_t pad;
} z8p_np2k_vel_t;

/* ---- live fresh-frame dual-skeleton buffer (DMA + 0x7900) --------- */
typedef struct z8p_np2k_live {
    uint32_t magic;                    /* 0x000 "NPLV" */
    volatile uint32_t seq_1f;          /* 0x004 even/odd People seqlock */
    volatile uint32_t seq_20;          /* 0x008 even/odd Bird seqlock */
    uint64_t cv_1f;                    /* 0x010 z8p_read_cv() stamp */
    uint32_t n_1f;                     /* 0x018 fresh 0x1F box count */
    uint16_t boxes_1f[Z8P_NP2K_MAX_BOXES][6]; /* 0x01C {x,y,w,h,score,cls} */
    /* Low 32 bits of (cv >> 8) for fuse.ppl_last_eye_xy.  Lives in former
     * alignment padding: the struct is full (0x700), nothing can be appended.
     * Wraps after ~12 h at 24 MHz.  Valid only while the xy word != 0. */
    uint32_t ppl_last_eye_cv;          /* 0x0DC */
    uint64_t cv_20;                    /* 0x0E0 z8p_read_cv() stamp */
    uint32_t n_20;                     /* 0x0E8 fresh 0x20 box count */
    uint16_t boxes_20[Z8P_NP2K_MAX_BOXES][6]; /* 0x0EC */
    uint32_t bird_last_eye_cv;         /* 0x1AC same encoding, Bird */
    uint64_t saved_ppl_cv;             /* 0x1B0 prototype timestamp */
    uint32_t saved_ppl_valid;          /* 0x1B8 */
    uint32_t saved_ppl_bridge_run;     /* 0x1BC 0..29 used, max 30 drops */
    uint16_t saved_ppl_cx;             /* 0x1C0 */
    uint16_t saved_ppl_cy;             /* 0x1C2 */
    uint8_t  saved_ppl_rec[0x100];     /* 0x1C4 exact 256 B prototype */
    z8p_np2k_fuse_stats_t fuse;        /* 0x2C4 */
    /* 04.71 Skeleton-Master + 60 Hz live state (fits well inside 0x700). */
    uint32_t saved_ppl_has_tmpl;       /* persistent template seen in LV */
    uint32_t saved_ppl_cold_run;       /* cold peek-out consecutive run  */
    uint64_t saved_bird_cv;            /* Bird prototype timestamp       */
    uint32_t saved_bird_valid;
    uint32_t saved_bird_bridge_run;    /* 0..29 used, max 30 drops       */
    uint16_t saved_bird_cx;
    uint16_t saved_bird_cy;
    uint32_t saved_bird_mode;          /* 1 or 2                         */
    uint8_t  saved_bird_rec[0x100];    /* exact 256 B Bird prototype     */
    z8p_np2k_vel_t vel_ppl;
    z8p_np2k_vel_t vel_bird;
    uint64_t depth_cv;                 /* Hook #7 foreground depth mem   */
    int32_t  depth_pos;
    uint32_t depth_conf;
    uint32_t depth_miss;
    uint32_t depth_cls;
    z8p_np2k_skm_stats_t skm;
    z8p_np2k_hz60_stats_t hz60;
    z8p_np2k_upin_stats_t upin;
    /* 04.73 upstream 3-state switching, target-ID weld, 2-frame head confirm,
     * same-source clamped motion lead, and non-vetoing multi-person ReID tie. */
    uint8_t  up_miss_active;    /* 1 = State 1/2 (IPU missed / tree-occluded) */
    uint8_t  up_native_streak;  /* consecutive even IPU Face/Head frames      */
    uint8_t  up_lone_streak;    /* consecutive consistent lone head frames    */
    uint8_t  up_lock_valid;     /* locked target anchor valid (384x256 space) */
    uint16_t up_lone_x;
    uint16_t up_lone_y;
    uint16_t up_lock_x;
    uint16_t up_lock_y;
    uint16_t up_lock_w;
    uint16_t up_lock_h;
    uint64_t up_lone_cv;
    uint64_t up_lock_cv;
    uint64_t up_vel_cv;
    uint16_t up_vel_x;
    uint16_t up_vel_y;
    int16_t  up_vel_vx;         /* Q4 px/frame in 384x256 space (16 = 1 px)   */
    int16_t  up_vel_vy;
    uint8_t  up_vel_sx;
    uint8_t  up_vel_sy;
    uint8_t  up_vel_valid;
    uint8_t  up_cold_streak;    /* 05.29 cold-start frames within 32 px       */
    z8p_np2k_up73_stats_t up73;
    /* 04.74 smart-eye: 2-frame lone tree-peek eye confirmation, steady 0x1F
     * eye lock (Hook #13) and the one-shot Stage-2 SP74 latch. */
    uint16_t up_lone_eye_x;
    uint16_t up_lone_eye_y;
    uint64_t up_lone_eye_cv;
    uint8_t  up_lone_eye_streak;
    uint8_t  up_eye_streak;
    uint8_t  up_s2_skipped_flag;
    uint8_t  up74_pad0;
    uint64_t up_eye_cv;
    uint32_t sp74_flags;
    uint32_t sp74_bkt_mismatch;
    uint64_t sp74_buf2_va;
    uint16_t sp74_box[6];
    uint16_t up_cold_x;         /* 05.29 cold-start candidate x (384x256)     */
    uint16_t up_cold_y;         /* 05.29 cold-start candidate y (384x256)     */
    uint8_t  sp74_buf2[208];
    /* 04.76 native-fast-lock: H1 60 Hz VSync-safe multiplexing freshness + cadence.
     * Appended so every previously asserted live offset is unchanged. */
    uint64_t up_last_ok_cv;     /* last valid UPIN human pose timestamp     */
    uint64_t native_case1_cv;   /* last active IPU-700 Face/Head timestamp  */
    uint32_t sp74_h1_vsync_saves; /* frames H1 kept stock 0x703 / 0x1F-only  */
    uint8_t  h1_burst_phase;    /* 0..3 15 Hz background-scout phase        */
    uint8_t  h1_pad75[3];
    uint64_t last_case1_live_cv; /* last active FUS1 Case 1 People record cv */
    uint64_t ipu760_last_cv;     /* last H1 ctx_mask & 0x80 (IPU-760) cv     */
    /* 04.78 people-clean-af H20/shutter telemetry (appended so every
     * previously asserted live offset is unchanged). */
    uint32_t h1_mask_or;         /* OR of every H1 People-mode ctx_mask      */
    uint32_t h1_d2_on_hits;      /* H1 frames with D[2]+0x44 != 0            */
    uint32_t h1_d2_mask80_hits;  /* those with mask & 0x80 (IPU-760) set     */
    uint32_t h1_pad78;           /* Bird UPIN cold confirm / warm lock xy (384x256) */
    /* 04.79 clean-merge-af hardware latency profiling (appended so every
     * previously asserted live offset is unchanged).  All deltas are
     * zero-division 32-bit low CNTPCT ticks (24 MHz on real Z8). */
    uint32_t h1_start_cv_lo;     /* H1 People launch low tick | 1u, else 0   */
    uint32_t s1_dt_min;          /* H1 -> Hook #13 Stage-1 completion min    */
    uint32_t s1_dt_max;          /* H1 -> Hook #13 Stage-1 completion max    */
    uint32_t s1_dt_last;         /* H1 -> Hook #13 Stage-1 completion last   */
    uint32_t f1_dt_min;          /* H1 -> H2 0x1F completion min             */
    uint32_t f1_dt_max;          /* H1 -> H2 0x1F completion max             */
    uint32_t f1_dt_last;         /* H1 -> H2 0x1F completion last            */
    /* 04.80 h20-pressure-guard closed-loop silicon DDR-pressure pacing
     * (appended so every previously asserted live offset is unchanged). */
    uint64_t s1_dt_cv;           /* freshness stamp of last parallel s1_dt   */
    uint32_t h1_hp_skips;        /* high-pressure alternating 0x1F skips     */
    uint32_t s1_stk_min;         /* pure-stock 0x703 Stage-1 latency min     */
    uint32_t s1_stk_max;         /* pure-stock 0x703 Stage-1 latency max     */
    uint32_t s1_stk_last;        /* pure-stock 0x703 Stage-1 latency last    */
    uint8_t  h1_start_was_1f;    /* 1 = last H1 launch was 0x1F, 0 = stock   */
    uint8_t  h1_hp_skip_next;    /* 1 = next pressurized H20 frame -> relief */
    uint8_t  h1_pad80[2];
    /* 04.81 h20-fast-reacq deferred same-frame d0_0 0x1F relay
     * (appended so every previously asserted live offset is unchanged). */
    uint64_t up_pend_fctx;       /* exact frame_ctx of deferred 0x1F frame   */
    uint32_t up_pend_n;          /* exact box count 1..MAX of boxes_1f       */
    uint32_t up_d0_relays;       /* deferred d0_0 frames injected at H13     */
    /* 05.29 anti-FP People/Eye guard: separate native IPU-700 confirmation
     * from UPIN self-lock, plus 2-frame cold-start temporal confirmation. */
    uint64_t up_native_seen_cv;  /* last State-0 native IPU-700 Face/Head cv */
    uint64_t up_cold_cv;         /* last cold-start candidate cv             */
} z8p_np2k_live_t;

/* 05.14 IPU vs NeuPro-S hardware routing & H2/H3 guard probe
 * (DMA + Z8P_NP2K_IPU_PROBE_OFF). */
typedef struct z8p_np2k_ipu_probe {
    uint32_t h2_ipu_pass;        /* H2 is_np2k==0 (stock IPU Animal/Bird) passed untouched */
    uint32_t h2_np2k_skip;       /* H2 is_np2k==1 (our 0x1F) skip[2]=1 written */
    uint32_t h3_ipu_pass;        /* H3 is_np2k==0 (stock IPU Veh/Plane) passed untouched */
    uint32_t h3_np2k_skip;       /* H3 is_np2k==1 (our 0x20) skip[3]=1 written */
    uint32_t h2_ipu_mode_mask;   /* mode_2c94 bitmask where H2 passed stock IPU */
    uint32_t h3_ipu_mode_mask;   /* mode_2c94 bitmask where H3 passed stock IPU */
    uint32_t h1_stock_1f_hits;   /* H1 frames where stock mask already had bit 0x10 */
    uint32_t h1_stock_20_hits;   /* H1 frames where stock mask already had bit 0x04 */
    uint32_t h1_stock_np2k_mask; /* mode_2c94 bitmask where stock mask had 0x14 != 0 */
    int32_t  h9_cur_pos;         /* real RB_POS() (0x40DB3F90) from Hook #9 */
    int32_t  h9_tgt_pos;         /* real arg->cmd[1] target from Hook #9    */
    uint32_t h9_drive_op;        /* *arg->drive_op (2/3/4 drive, else hold) */
    uint32_t h9_cur_ms;          /* RB_CUR_MS at last Hook #9 sample        */
    uint32_t h9_seq;             /* monotonic Hook #9 motor-sample counter  */
} z8p_np2k_ipu_probe_t;

_Static_assert(sizeof(z8p_np2k_ipu_probe_t) <= Z8P_NP2K_IPU_PROBE_BYTES,
               "NP2K IPU probe fits 64 B tail");

_Static_assert(sizeof(z8p_np2k_live_t) <= Z8P_NP2K_LIVE_BYTES,
               "NP2K live state must fit the DMA tail");
_Static_assert(__builtin_offsetof(z8p_np2k_live_t, boxes_1f) == 0x01Cu,
               "NP2K live 0x1F boxes offset");
_Static_assert(__builtin_offsetof(z8p_np2k_live_t, boxes_20) == 0x0ECu,
               "NP2K live 0x20 boxes offset");
_Static_assert(__builtin_offsetof(z8p_np2k_live_t, saved_ppl_rec) == 0x1C4u,
               "NP2K live People prototype offset");
_Static_assert(__builtin_offsetof(z8p_np2k_live_t, fuse) == 0x2C4u,
               "NP2K live fuse telemetry offset");
_Static_assert(__builtin_offsetof(z8p_np2k_live_t, ppl_last_eye_cv) == 0x0DCu,
               "NP2K live People eye stamp offset");
_Static_assert(__builtin_offsetof(z8p_np2k_live_t, bird_last_eye_cv) == 0x1ACu,
               "NP2K live Bird eye stamp offset");

/* ---- the 2,048-byte file image (naturally aligned) ----------------- */
typedef struct z8p_np2k_file {
    uint8_t  magic[4];                    /* 0x000 */
    uint16_t version;                     /* 0x004 */
    uint16_t hdr_bytes;                   /* 0x006 */
    uint32_t total_bytes;                 /* 0x008 */
    uint32_t flags;                       /* 0x00C */
    uint32_t cntfrq;                      /* 0x010 */
    uint32_t mode_2c94;                   /* 0x014 */
    uint32_t mode_seen_mask;              /* 0x018 */
    uint32_t ctx_mask;                    /* 0x01C */
    uint64_t np2k_ptr0;                   /* 0x020 */
    uint64_t sample_ticks;                /* 0x028 */
    uint32_t init_flag_1d50;              /* 0x030 */
    uint32_t stream_w;                    /* 0x034 */
    uint32_t stream_h;                    /* 0x038 */
    uint32_t writes;                      /* 0x03C */
    uint64_t h1_hits;                     /* 0x040 */
    uint64_t h1_cmd1d_calls;              /* 0x048 */
    uint64_t h1_launch_1f;                /* 0x050 */
    uint64_t h1_launch_20;                /* 0x058 */
    uint64_t h2_hits;                     /* 0x060 */
    uint64_t h2_nonzero_hits;             /* 0x068 */
    uint64_t h3_hits;                     /* 0x070 */
    uint64_t h3_nonzero_hits;             /* 0x078 */
    uint64_t min_dt_1f;                   /* 0x080 */
    uint64_t min_dt_20;                   /* 0x088 */
    uint32_t last_1f_count;               /* 0x090 */
    uint32_t last_20_count;               /* 0x094 */
    uint64_t last_1f_cv;                  /* 0x098 */
    uint64_t last_20_cv;                  /* 0x0A0 */
    uint32_t np2k_0x1d_loaded;            /* 0x0A8 */
    uint32_t max_1f_seen;                 /* 0x0AC */
    uint32_t max_20_seen;                 /* 0x0B0 */
    uint32_t reserved0;                   /* 0x0B4 */
    uint64_t desc_1f;                     /* 0x0B8 */
    uint64_t desc_20;                     /* 0x0C0 */
    uint16_t thr_1f[Z8P_NP2K_THR1F_COUNT];/* 0x0C8 */
    uint16_t thr_20[Z8P_NP2K_THR20_COUNT];/* 0x0DC */
    uint32_t reserved1;                   /* 0x0EC */
    uint32_t ani_count;                   /* 0x0F0 */
    uint32_t veh_count;                   /* 0x0F4 */
    uint64_t reserved2;                   /* 0x0F8 */
    uint8_t  ani_boxes[Z8P_NP2K_MAX_BOXES][16]; /* 0x100 */
    uint8_t  veh_boxes[Z8P_NP2K_MAX_BOXES][16]; /* 0x200 */
    /* 04.68 DIG1 calibration block (replaces the start of reserved3).  A
     * 04.66 writer leaves this whole range zero, so the 0x000..0x2FF
     * contract and every older parser remain 100% backward compatible. */
    uint32_t diag_magic;                  /* 0x300 "DIG1"               */
    uint32_t h1_fail_mask;                /* 0x304 H1 guard bitmap      */
    uint64_t h1_last_ctx;                 /* 0x308 last ctx argument    */
    uint64_t h1_last_frame;               /* 0x310 ctx+0x58 frame       */
    uint64_t h1_last_cfg;                 /* 0x318 frame+0x9E0 cfg      */
    uint32_t min_dt_1f_all;               /* 0x320 true all-frame dt 1F */
    uint32_t min_dt_20_all;               /* 0x324 true all-frame dt 20 */
    uint16_t peak_score_1f;               /* 0x328 max 0x1F box score   */
    uint16_t peak_score_20;               /* 0x32A max 0x20 box score   */
    uint8_t  cls_hits_1f[10];             /* 0x32C People 0..9 hits     */
    uint8_t  cls_hits_20[8];              /* 0x336 Bird 0..7 hits       */
    uint8_t  pad_diag[2];                 /* 0x33E reserved, zero       */
    /* 04.68 `FUS1` live direct-AF fusion telemetry, exactly 0x340..0x39F.
     * A 04.66/04.68 writer leaves this whole range zero, so the older file
     * contracts remain 100% backward compatible. */
    uint32_t fuse_magic;                  /* 0x340 "FUS1"               */
    z8p_np2k_fuse_stats_t fuse;           /* 0x344 all live counters    */
    uint8_t  fuse_pad[0x14];              /* 0x38C..0x39F, zero         */
    /* 04.71 `SKM1` Skeleton-Master & Phase 3 telemetry, 0x3A0..0x3FF. */
    uint32_t skm_magic;                   /* 0x3A0 "SKM1"               */
    z8p_np2k_skm_stats_t skm;             /* 0x3A4..0x3FF               */
    /* 04.71 `HZ60` 60 Hz H1 & H20 cadence telemetry, 0x400..0x41F. */
    uint32_t hz60_magic;                  /* 0x400 "HZ60"               */
    z8p_np2k_hz60_stats_t hz60;           /* 0x404..0x41F               */
    /* 04.72 `UPIN` upstream IPU-700 bucket injection telemetry, 0x420..0x43F.*/
    uint32_t upin_magic;                  /* 0x420 "UPIN"               */
    z8p_np2k_upin_stats_t upin;           /* 0x424..0x43F               */
    /* 04.73 `UP73` switching/motion/welding telemetry, 0x440..0x457. */
    uint32_t up73_magic;                  /* 0x440 "UP73"               */
    z8p_np2k_up73_stats_t up73;           /* 0x444..0x457               */
    uint8_t  reserved3[0x460u - 0x458u];  /* 0x458..0x45F               */
    z8p_np2k_sp74_t sp74;                 /* 0x460..0x55F one-shot S2   */
    z8p_np2k_pd74_t pd74;                 /* 0x560..0x7DF CPU1 PD snap  */
    uint8_t  reserved4[0x7FCu - 0x7E0u];  /* 0x7E0..0x7FB               */
    uint32_t crc32;                       /* 0x7FC */
} z8p_np2k_file_t;

/* ---- persistent writer state in the DMA hole ---------------------- */
typedef struct z8p_np2k_state {
    uint32_t magic;
    uint32_t writes;
    uint32_t last_mode;
    uint32_t pad0;
    uint64_t first_live;
    uint64_t last_write_cv;
    uint64_t pad1[4];
} z8p_np2k_state_t;

/* Rev14 live Bird/People guard telemetry + atomic AF ROI word.  Lives at
 * DMA+0x7840, directly after the (now 0x40-byte) writer state and before the
 * C30 H1 ctx ring at 0x7898. */
#define Z8P_NP2K_REV14_OFF   0x7840u
#define Z8P_NP2K_REV14_BYTES 0x0058u
#define Z8P_NP2K_REV14_MAGIC 0x34315652u  /* "RV14" */

typedef struct z8p_np2k_rev14 {
    uint32_t magic;              /* +0x00: "RV14", written LAST after dmb in reset/H1 */
    uint32_t bird_last_rseq;     /* +0x04 */
    uint32_t bird_last_s20;      /* +0x08 */
    uint32_t bird_s20_reuse;     /* +0x0C */
    uint32_t ppl_last_rseq;      /* +0x10 */
    uint32_t ppl_last_s1f;       /* +0x14 */
    uint32_t ppl_s1f_reuse;      /* +0x18 */
    uint8_t  bird_s0_ver_cnt;    /* +0x1C */
    uint8_t  bird_cold_hold;     /* +0x1D */
    uint8_t  bird_cold_miss;     /* +0x1E */
    uint8_t  slave_out_nat_cnt;  /* +0x1F */
    uint16_t bird_s0_ver_x;      /* +0x20 */
    uint16_t bird_s0_ver_y;      /* +0x22 */
    uint8_t  bird_status;        /* +0x24: telemetry-only mirror */
    uint8_t  ppl_slave_out_cnt;  /* +0x25: consecutive SLAVE 3D out-of-ROI frames */
    uint8_t  pad0[2];            /* +0x26..+0x27 */
    uint64_t af_roi_pack;        /* +0x28: single 8-byte aligned atomic ROI word */
    uint64_t bird_s0_fctx;       /* +0x30: last frame_ctx advancing bird_s0_ver_cnt */
    uint64_t bird_s0_ver_cv;     /* +0x38: timestamp of bird_s0_ver_cnt */
} z8p_np2k_rev14_t;

_Static_assert(sizeof(z8p_np2k_rev14_t) <= Z8P_NP2K_REV14_BYTES,
               "NP2K Rev14 block fits 0x58 bytes");
_Static_assert((__builtin_offsetof(z8p_np2k_rev14_t, af_roi_pack) & 7u) == 0u,
               "NP2K Rev14 atomic ROI word is 8-byte aligned");

#define Z8P_NP2K_H1_RING_OFF   0x7898u  /* 40 B C30 H1 ctx ring before IPU probe */
#define Z8P_NP2K_H1_RING_BYTES 0x0028u
#define Z8P_NP2K_H1_RING_MAGIC 0x31524831u /* "1HR1" */

typedef struct z8p_np2k_h1_ring {
    uint32_t magic;
    uint32_t idx;
    uint64_t ctx[4];               /* recent H1 frame_ctx (60 Hz pipeline)  */
} z8p_np2k_h1_ring_t;

_Static_assert(sizeof(z8p_np2k_h1_ring_t) <= Z8P_NP2K_H1_RING_BYTES,
               "NP2K H1 ring size");
_Static_assert(Z8P_NP2K_STATE_OFF + sizeof(z8p_np2k_state_t) <= Z8P_NP2K_H1_RING_OFF,
               "NP2K state and H1 ring must not overlap");
_Static_assert(Z8P_NP2K_H1_RING_OFF + sizeof(z8p_np2k_h1_ring_t) <= Z8P_NP2K_IPU_PROBE_OFF,
               "NP2K H1 ring and IPU probe must not overlap");
_Static_assert(Z8P_NP2K_STATE_OFF + sizeof(z8p_np2k_state_t) <= Z8P_NP2K_REV14_OFF,
               "NP2K state and Rev14 block must not overlap");
_Static_assert(Z8P_NP2K_REV14_OFF + Z8P_NP2K_REV14_BYTES <= Z8P_NP2K_H1_RING_OFF,
               "NP2K Rev14 block and H1 ring must not overlap");

#define Z8P_NP2K_STATE_MAGIC  0x4B324E50u   /* "PN2K" */

_Static_assert(sizeof(z8p_np2k_file_t) == Z8P_NP2K_FILE_BYTES,
               "NP2K v2 file block");
_Static_assert(sizeof(z8p_np2k_state_t) <= Z8P_NP2K_STATE_BYTES,
               "NP2K v2 state block");
_Static_assert(Z8P_NP2K_STATE_OFF + sizeof(z8p_np2k_state_t) <= Z8P_NP2K_IPU_PROBE_OFF,
               "NP2K state and IPU probe must not overlap");
_Static_assert(__builtin_offsetof(z8p_np2k_file_t, h1_hits) == 0x040u,
               "NP2K v2 H1 offset");
_Static_assert(__builtin_offsetof(z8p_np2k_file_t, h2_hits) == 0x060u,
               "NP2K v2 H2 offset");
_Static_assert(__builtin_offsetof(z8p_np2k_file_t, thr_1f) == 0x0C8u,
               "NP2K v2 threshold offset");
_Static_assert(__builtin_offsetof(z8p_np2k_file_t, ani_boxes) == 0x100u,
               "NP2K v2 0x1F boxes offset");
_Static_assert(__builtin_offsetof(z8p_np2k_file_t, veh_boxes) == 0x200u,
               "NP2K v2 0x20 boxes offset");
_Static_assert(__builtin_offsetof(z8p_np2k_file_t, crc32) == 0x7FCu,
               "NP2K v2 CRC offset");
_Static_assert(__builtin_offsetof(z8p_np2k_file_t, diag_magic) == 0x300u,
               "NP2K v2 DIG1 magic offset");
_Static_assert(__builtin_offsetof(z8p_np2k_file_t, h1_fail_mask) == 0x304u,
               "NP2K v2 DIG1 fail mask offset");
_Static_assert(__builtin_offsetof(z8p_np2k_file_t, h1_last_ctx) == 0x308u,
               "NP2K v2 DIG1 ctx offset");
_Static_assert(__builtin_offsetof(z8p_np2k_file_t, h1_last_frame) == 0x310u,
               "NP2K v2 DIG1 frame offset");
_Static_assert(__builtin_offsetof(z8p_np2k_file_t, h1_last_cfg) == 0x318u,
               "NP2K v2 DIG1 cfg offset");
_Static_assert(__builtin_offsetof(z8p_np2k_file_t, min_dt_1f_all) == 0x320u,
               "NP2K v2 DIG1 1F cadence offset");
_Static_assert(__builtin_offsetof(z8p_np2k_file_t, min_dt_20_all) == 0x324u,
               "NP2K v2 DIG1 20 cadence offset");
_Static_assert(__builtin_offsetof(z8p_np2k_file_t, peak_score_1f) == 0x328u,
               "NP2K v2 DIG1 1F peak offset");
_Static_assert(__builtin_offsetof(z8p_np2k_file_t, peak_score_20) == 0x32Au,
               "NP2K v2 DIG1 20 peak offset");
_Static_assert(__builtin_offsetof(z8p_np2k_file_t, cls_hits_1f) == 0x32Cu,
               "NP2K v2 DIG1 People histogram offset");
_Static_assert(__builtin_offsetof(z8p_np2k_file_t, cls_hits_20) == 0x336u,
               "NP2K v2 DIG1 Bird histogram offset");
_Static_assert(__builtin_offsetof(z8p_np2k_file_t, pad_diag) == 0x33Eu,
               "NP2K v2 DIG1 pad offset");
_Static_assert(__builtin_offsetof(z8p_np2k_file_t, fuse_magic) == 0x340u,
               "NP2K v2 FUS1 magic offset");
_Static_assert(__builtin_offsetof(z8p_np2k_file_t, fuse) == 0x344u,
               "NP2K v2 FUS1 stats offset");
_Static_assert(__builtin_offsetof(z8p_np2k_file_t, fuse_pad) == 0x38Cu,
               "NP2K v2 FUS1 pad offset");
_Static_assert(__builtin_offsetof(z8p_np2k_file_t, skm_magic) == 0x3A0u,
               "NP2K v2 SKM1 magic offset");
_Static_assert(__builtin_offsetof(z8p_np2k_file_t, skm) == 0x3A4u,
               "NP2K v2 SKM1 stats offset");
_Static_assert(__builtin_offsetof(z8p_np2k_file_t, hz60_magic) == 0x400u,
               "NP2K v2 HZ60 magic offset");
_Static_assert(__builtin_offsetof(z8p_np2k_file_t, hz60) == 0x404u,
               "NP2K v2 HZ60 stats offset");
_Static_assert(__builtin_offsetof(z8p_np2k_file_t, upin_magic) == 0x420u,
               "NP2K v2 UPIN magic offset");
_Static_assert(__builtin_offsetof(z8p_np2k_file_t, upin) == 0x424u,
               "NP2K v2 UPIN stats offset");
_Static_assert(__builtin_offsetof(z8p_np2k_file_t, up73_magic) == 0x440u,
               "NP2K v2 UP73 magic offset");
_Static_assert(__builtin_offsetof(z8p_np2k_file_t, up73) == 0x444u,
               "NP2K v2 UP73 stats offset");
_Static_assert(__builtin_offsetof(z8p_np2k_file_t, reserved3) == 0x458u,
               "NP2K v2 reserved3 offset");
_Static_assert(__builtin_offsetof(z8p_np2k_file_t, sp74) == 0x460u,
               "NP2K v2 SP74 offset");
_Static_assert(__builtin_offsetof(z8p_np2k_file_t, pd74) == 0x560u,
               "NP2K v2 PD74 offset");
_Static_assert(__builtin_offsetof(z8p_np2k_file_t, crc32) == 0x7FCu,
               "NP2K v2 CRC32 offset after SP74/PD74");
_Static_assert(0x340u + 4u + sizeof(z8p_np2k_fuse_stats_t) + 0x14u == 0x3A0u,
               "NP2K v2 FUS1 block span");

struct z8p_control;

#if Z8P_NP2K_ENABLED
uint64_t z8p_np2k_ticks(void);
uint32_t z8p_np2k_build(uint8_t *dst, uint8_t *state);
void z8p_np2k_poll(struct z8p_control *c);
void z8p_np2k_reset(struct z8p_control *c);
z8p_np2k_live_t *z8p_np2k_live(void);
z8p_np2k_rev14_t *z8p_np2k_rev14(void);
z8p_np2k_ipu_probe_t *z8p_np2k_ipu_probe(void);
uint32_t z8p_s2_should_skip(uint64_t frame_ctx);
uint32_t z8p_np2k_map_x(uint32_t x);
uint32_t z8p_np2k_map_y(uint32_t y);
int z8p_np2k_people_fuse(struct z8p_control *c, uint8_t *result);
int z8p_np2k_bird_fuse(struct z8p_control *c, uint8_t *result);

/* 04.66.00 H2/H3 NeuPro-S consumers and H1 native-mask injector.  The three
 * assembly trampolines call exactly these functions. */
void z8p_h2_people_capture(uint64_t h2_arg);
void z8p_h3_bird_capture(uint64_t h3_arg);
void z8p_h1_safe_launch(uint64_t ctx, uint64_t x21);
#else
static inline uint64_t z8p_np2k_ticks(void) { return 0ull; }
static inline uint32_t z8p_np2k_build(uint8_t *d, uint8_t *s)
{ (void)d; (void)s; return 0u; }
static inline void z8p_np2k_poll(struct z8p_control *c) { (void)c; }
static inline void z8p_np2k_reset(struct z8p_control *c) { (void)c; }
static inline z8p_np2k_live_t *z8p_np2k_live(void) { return 0; }
static inline z8p_np2k_rev14_t *z8p_np2k_rev14(void) { return 0; }
static inline z8p_np2k_ipu_probe_t *z8p_np2k_ipu_probe(void) { return 0; }
static inline uint32_t z8p_s2_should_skip(uint64_t frame_ctx)
{ (void)frame_ctx; return 0u; }
static inline uint32_t z8p_np2k_map_x(uint32_t x) { (void)x; return 0u; }
static inline uint32_t z8p_np2k_map_y(uint32_t y) { (void)y; return 0u; }
static inline int z8p_np2k_people_fuse(struct z8p_control *c, uint8_t *r)
{ (void)c; (void)r; return 0; }
static inline int z8p_np2k_bird_fuse(struct z8p_control *c, uint8_t *r)
{ (void)c; (void)r; return 0; }
static inline void z8p_h2_people_capture(uint64_t h2_arg) { (void)h2_arg; }
static inline void z8p_h3_bird_capture(uint64_t h3_arg) { (void)h3_arg; }
static inline void z8p_h1_safe_launch(uint64_t ctx, uint64_t x21)
{ (void)ctx; (void)x21; }
#endif

#endif /* Z8_PROBE_NP2K_H */
