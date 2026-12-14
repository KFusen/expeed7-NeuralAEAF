/*
 * Stage 6D-a3 small-bird body->eye promotion + smooth async AF writeback.
 *
 * Option 2: the 0x40DFF680 hook only applies a previously published,
 * confidence-gated one-frame feed-forward record through a lock-free
 * seqlock.  The 2.52M Slim inference runs in the 16 KiB Z8BRprob worker.
 * The hook contains no NEON and no model work.
 *
 * Stage 6D-a3 source selection: P3 head first (>= 32 px), then a small P0
 * body fallback (48..700 x 48..470).  A body-only lock is promoted into P3
 * (Recipe R1) and the P0 centre is mirrored (Recipe R2) so both the
 * 0x40DB56E0 PDAF publisher and the body-first 0x40E236B0 AF grid follow
 * the eye.
 *
 * All structures live inside the private 16 KiB control page.
 */
#ifndef Z8_PROBE_AF_H
#define Z8_PROBE_AF_H

#include <stdint.h>

/* Stage 6D-a3 tuning: head records stay at the proven 45% shift bound; a
 * body-only P0 crop gets 55% because a small bird's eye can sit near the edge
 * of its body box.  The freshness/continuity gates are unchanged. */
#define Z8P_AF_FRESH_MS       300u
#define Z8P_AF_BOX_FRESH_MS   500u
#define Z8P_AF_SCORE_MIN      200u
#define Z8P_AF_BIRD_MIN       4000
#define Z8P_AF_VIS_MIN        0
#define Z8P_AF_SHIFT_PCT      45u
#define Z8P_AF_BODY_SHIFT_PCT 55u
#define Z8P_AF_CONT_PCT       150u
/* Phase R15: the legacy AF trace ring is reduced from 8 to 6 entries.  The
 * 104 bytes it frees fund the R15 occlusion-coasting / grid-probe state in the
 * fixed 0x2000 control page.  The AF6B container shrinks to 0x1C0 B and its
 * parser/Part B/Part C constants are updated in lockstep. */
#define Z8P_AF_TRACE_N        6u
#define Z8P_AF_TRACE_MS       150u
#define Z8P_AF_FILE_WRITES    2u
#define Z8P_AF_FILE_GAP_MS    10000u
/* Stage 6G-b6: real Nikon Z8 Run #9 proved that a bird appearing for only a
 * few frames can leave fewer than 15 applied frames before the subject exits.
 * The diagnostic file must still land, so 5 applied frames are enough; a
 * 60-frame fallback additionally captures a long session whose confidence or
 * continuity gates rejected every writeback (frames_seen still proves the hot
 * hook ran).  The 576 B schema, 2-write budget, 10 s gap and 0x6C smp_diag
 * word are unchanged, and frames_seen == 0 still writes nothing. */
#define Z8P_AF_FILE_MIN_FRAMES 5u
#define Z8P_AF_FILE_SEEN_FALLBACK 60u
/* Stage L2-P1: Write #1 keeps the proven early boot/SMP liveness trigger.
 * Write #2 is reserved STRICTLY for a real 3-core bird-AF session:
 * applied_frames >= 15 (or worker_runs >= 10), with a >= 5 s cooldown after
 * Write #1.  A bird that appears minutes after boot is therefore guaranteed
 * to be captured by Write #2 instead of being burned by an idle boot frame. */
#define Z8P_AF_FILE2_MIN_APPLIED 15u
#define Z8P_AF_FILE2_MIN_WORKER  10u
#define Z8P_AF_FILE2_GAP_MS      5000u

/* Stage 6D-a3 source slots.  P3 is the head/eye box at rec+0x60; P0 is the
 * small-bird body box at rec+0x24. */
#define Z8P_AF_SRC_P3         0u
#define Z8P_AF_SRC_P0         1u

/* Stage 6D-a3 P3/P0 geometry bounds. */
#define Z8P_AF_P3_MIN         32u
#define Z8P_AF_P3_MAX         4000u
#define Z8P_AF_P0_MIN         48u
#define Z8P_AF_P0_MAX_W       700u
#define Z8P_AF_P0_MAX_H       470u
/* R14 large-bird ROI recovery: a P0 body box above the 700x470 small-bird
 * bound (but up to ~67% x ~82% of the 8280x5520 frame) is refined through a
 * 3:2 ROI downscaled to the 96x64 Bird Slim input. */
#define Z8P_AF_P0_LARGE_MAX_W 5500u
#define Z8P_AF_P0_LARGE_MAX_H 4500u
#define Z8P_AF_SYN_LARGE_MIN  96u
#define Z8P_AF_SYN_LARGE_MAX  360u
#define Z8P_AF_FULL_W         8256u
#define Z8P_AF_FULL_H         5504u
#define Z8P_AF_R2_PCT         55u

#define Z8P_AF_FILE_MAGIC     "Z8BRAF6B"
#define Z8P_AF_FILE_VERSION   1u
#define Z8P_AF_FILE_HEADER    0x30u
#define Z8P_AF_FILE_BYTES     0x1C0u
#define Z8P_AF_TRACE_BYTES    (Z8P_AF_TRACE_N * 52u)
#define Z8P_AF_TRACE_OFF      0x80u
#define Z8P_AF_FILE_CRC_OFF   (Z8P_AF_TRACE_OFF + Z8P_AF_TRACE_BYTES)

typedef struct z8p_af_ff {
    volatile uint32_t seq;      /* odd while worker writes, even committed */
    uint32_t valid;
    uint64_t cv;                /* cntvct_el0 after inference */
    uint32_t result_seq;
    uint16_t head_cx, head_cy, head_w, head_h;
    int16_t  dx_eye, dy_eye;    /* eye - head, one-frame motion compensation */
    uint16_t eye_cx, eye_cy;
    int32_t  bird_logit, vis_logit;
    /* Stage 6D-a3: which box this offset was measured against.  A P3-relative
     * offset must never be applied to a P0 body box (or vice versa).  The
     * field reuses the struct's 4-byte tail padding: sizeof stays 48. */
    uint8_t  src_slot;          /* Z8P_AF_SRC_P3 (0) or Z8P_AF_SRC_P0 (1) */
    /* Phase R19: 1 = this record was measured for an Animal (mode==1,
     * class==2) P0 anchor; the P4 source slot is 2.  This byte consumes the
     * struct's retired tail padding, so sizeof(z8p_af_ff_t) stays 48. */
    uint8_t  animal;
    /* Phase R20: 1 = a highres_prev/highres_center synthetic rescue record
     * (not a real Slim eye offset).  The remaining padding byte keeps the
     * struct at exactly 48 B. */
    uint8_t  synthetic;
    uint8_t  r20_pad;
} z8p_af_ff_t;

_Static_assert(sizeof(z8p_af_ff_t) == 48u, "AF feed-forward stays 48 B");

/* Stage 6F-b4 Recipe V: on-demand VetoNet-64 false-positive suppression.
 *
 * Only boxes whose activated head score is below 925 run VetoNet-64; a
 * high-confidence bird bypasses it entirely (0.0 ms extra CPU).  A veto needs
 * K consecutive worker confirmations at the same spatial spot, and the hot
 * path applies it only while the veto record is fresh (300 ms) and spatially
 * overlapping the current box. */
#define Z8P_AF_VETO_SCORE_MAX   925u
#define Z8P_AF_VETO_MARGIN_MIN  (-2500)
#define Z8P_AF_VETO_K           2u
/* Trace flag: Recipe V suppressed this frame.  Post-publish flush stores it as
 * 0x80000400. */
#define Z8P_AF_FLAG_VETO_SUPPRESS 0x00000400u

typedef struct z8p_af_veto {
    volatile uint32_t seq;      /* odd while worker writes, even committed */
    uint32_t valid;
    uint64_t cv;                /* cntvct_el0 after the confirming inference */
    uint16_t cx, cy, w, h;      /* full-res box the veto was confirmed on */
    int32_t  margin;            /* logits[0] - logits[1] of the confirmation */
    uint8_t  src_slot;          /* Z8P_AF_SRC_P3 (0) or Z8P_AF_SRC_P0 (1) */
    uint8_t  pad[3];
} z8p_af_veto_t;

/* Stage 6G-b5: the box snapshot handed from CPU0 to the two pinned workers
 * uses the Stage 6G-b5 8 ms boxing throttle (up to ~125 Hz).  The writer is
 * z8p_result_hook on CPU0; the readers are Z8BRslim on CPU1 and Z8BRveto on
 * CPU2.  The reader never trusts a single memcpy: it samples the seqlock
 * before and after the 0x710-byte copy and retries up to four times. */
#define Z8P_BOX_SNAP_TRIES 4u

typedef struct z8p_af_trace_entry {
    uint32_t result_seq;
    uint32_t applied;           /* 1 = applied, 0 = pass-through/skip */
    uint16_t pre_cx, pre_cy, post_cx, post_cy, head_w, head_h;
    uint16_t d2_x, d2_y, d2_w, d2_h;
    uint16_t r_x, r_y, r_w, r_h;
    int32_t  bird_logit, vis_logit;
    uint32_t infer_us;
    uint32_t flags;
} z8p_af_trace_entry_t;

/* Stage 6C-1 post-publish confirmation tuple.
 *
 * The 0x40DFF680 result hook runs BEFORE the stock publisher (0x40E236B0 /
 * 0x40DB56E0), so any D[2] / R read inside the hook is still the previous
 * frame's.  Instead of adding another hook, each frame's tuple is parked here
 * and flushed at the START of the NEXT frame's hook, when D[2] and R already
 * contain the parked frame's published values.  The flushed trace entry gets
 * Z8P_AF_FLAG_POST_PUBLISH in flags. */
typedef struct z8p_af_pending {
    uint32_t valid;             /* 1 while a tuple awaits post-publish flush */
    uint32_t seq;               /* result_seq of the parked frame */
    uint32_t applied;
    uint32_t infer_us;
    uint32_t flags;
    uint16_t pre_cx, pre_cy, post_cx, post_cy;
    uint16_t head_w, head_h;
    int32_t  bird_logit, vis_logit;
    uint64_t cv;
} z8p_af_pending_t;

/* Phase R20: the R15 post-publish tuple is retired (both helpers are inlined
 * no-ops and trace_count is pinned to 0).  Its exact 48-byte slot now holds
 * the gated land5 P4 handoff plus the highres rescue counters, so the control
 * page keeps its exact 0x2000-byte size and every later offset.
 *
 * Single-writer rules:
 *   - CPU1 (Z8BRslim) publishes land5_seq/flags/eye/p4/cv and increments
 *     hp_runs/hc_runs after an inference.
 *   - CPU0 (z8p_b2_land5_apply / z8p_b2_r20_apply) only clears
 *     land5_flags and increments land5_applied/rescues.
 *   - `reserved_zero` aliases pending.valid and MUST stay 0: the R15 suite
 *     proves the retired tuple is still never parked. */
/* 04.58.00: land5_flags bit0 = a P4 target is pending (refine OR synth),
 * bit1 = this pending target is a synthetic No-P4 P4 (SYNTH_P4), and bits
 * 8..9 hold the 3-zone (center/left/right) upper-P0 peek-scan counter.  The
 * counter lives inside this exact 48-byte slot so every control-page offset
 * and sizeof(z8p_control_t) == 0x2000 stay bit-identical. */
#define Z8P_R20_L5_FLAG_PENDING  0x00000001u
#define Z8P_R20_L5_FLAG_SYNTH    0x00000002u
#define Z8P_R20_L5_FLAG_MASK     0x00000003u
#define Z8P_R20_L5_ZONE_SHIFT    8u
#define Z8P_R20_L5_ZONE_MASK     3u

typedef struct z8p_r20_af_state {
    uint32_t reserved_zero;     /* aliases pending.valid (always 0)        */
    uint32_t land5_seq;         /* Nikon result seq of the land5 snapshot  */
    uint32_t land5_flags;       /* bit0 pending, bit1 SYNTH_P4, 8..9 zone  */
    uint32_t land5_applied;     /* CPU0 applied P4 writebacks (both paths) */
    uint32_t hp_runs;           /* highres_prev confirmed rescues          */
    uint16_t land5_eye_x;       /* full-res target eye x (clamped)         */
    uint16_t land5_eye_y;       /* full-res target eye y (clamped)         */
    uint16_t land5_p4cx;        /* P4 anchor at inference time             */
    uint16_t land5_p4cy;
    uint16_t land5_p4w;
    uint16_t land5_p4h;
    int32_t  hc_runs;           /* highres_center confirmed rescues        */
    int32_t  rescues;           /* CPU0 synthetic writebacks applied       */
    uint64_t land5_cv;          /* cntvct of the land5 inference           */
} z8p_r20_af_state_t;

_Static_assert(sizeof(z8p_af_pending_t) == 48u,
               "retired R15 pending tuple layout");
_Static_assert(sizeof(z8p_r20_af_state_t) == 48u,
               "R20 AF state must replace the retired pending tuple");

#define Z8P_AF_STAT_FIELDS                       \
    uint32_t frames_seen;                       \
    uint32_t active_frames;                     \
    uint32_t worker_runs;                       \
    uint32_t worker_ok;                         \
    uint32_t applied_frames;                    \
    uint32_t reject_conf;                       \
    uint32_t reject_shift;                      \
    uint32_t reject_stale;                      \
    uint32_t reject_continuity;                 \
    uint32_t reject_tear;                       \
    uint32_t pass_through;                      \
    uint32_t tear_retries;                      \
    uint32_t max_shift_px;                      \
    uint32_t last_infer_us;                     \
    uint32_t af_file_ok;                        \
    uint64_t result_hook_sp;                    \
    uint64_t result_hook_daif;                  \
    uint32_t trace_head;                        \
    uint32_t trace_count;                       \
    z8p_af_trace_entry_t trace[Z8P_AF_TRACE_N]

typedef struct z8p_af_stats {
    Z8P_AF_STAT_FIELDS;
} z8p_af_stats_t;

typedef struct z8p_af {
    z8p_af_ff_t ff;
    union {
        z8p_af_stats_t stats;
        struct {
            Z8P_AF_STAT_FIELDS;
        };
    };
    /* Phase R16: the retired trace throttle slot is reused as the immutable
     * Bird-Slim model validation cache (blob_ptr, blob_len).  Once a full
     * z8ai_validate() succeeded for this exact (ptr,len), every later
     * inference passes flags bit 1 so the 40 KiB model CRC is not re-hashed.
     * Same size as the retired field, so every control offset is unchanged. */
    uint64_t ai_cache_ptr;      /* was trace_last_cv (retired) */
    uint64_t af_file_last_cv;   /* private file throttle */
    uint32_t af_file_writes;    /* private write budget */
    uint32_t ai_cache_len;      /* was reserved (retired) */
    /* Phase R20: the retired R15 post-publish tuple is overlaid with the
     * land5/highres state.  `pending.valid` still aliases `reserved_zero`
     * and remains 0, so every R15 "tuple retired" check keeps passing. */
    union {
        z8p_af_pending_t pending;
        z8p_r20_af_state_t r20;
    };
    /* Stage 6F-b4 Recipe V: spatially-scoped, lock-free veto record appended
     * after every existing field so all Stage 6D-a3 control offsets and the
     * 576 B Z8BR_AF6B.BIN schema stay bit-identical. */
    z8p_af_veto_t veto;
    uint32_t veto_streak;       /* consecutive same-spot confirmations */
    uint16_t veto_streak_cx, veto_streak_cy;
    uint32_t veto_runs;         /* VetoNet-64 inferences actually executed */
    uint32_t veto_triggered;    /* K confirmations reached (Slim skipped) */
    uint32_t veto_applied;      /* hot-path frames suppressed by Recipe V */
    /* Stage 6G-b5 true 3-core SMP ownership fields, appended after every
     * existing field so all earlier z8p_af_t offsets stay bit-identical.
     * Z8BRslim (CPU1) owns slim_cpu; Z8BRveto (CPU2) owns veto_cpu,
     * veto_worker_alive, veto_last_us and the private tear counters. */
    uint8_t  slim_cpu;          /* MPIDR_EL1 & 0xF of the Slim worker (1) */
    uint8_t  veto_cpu;          /* MPIDR_EL1 & 0xF of the Veto worker (2/0xF) */
    uint16_t veto_cpu_pad;
    uint32_t veto_worker_alive; /* 1 = Z8BRveto is live on CPU2 */
    uint32_t veto_last_us;      /* last VetoNet-64 inference duration */
    uint32_t veto_tear_retries; /* CPU2-private tear selector retries */
    uint32_t veto_reject_tear;  /* CPU2-private tear rejects */
} z8p_af_t;

/* Trace flags. */
#define Z8P_AF_FLAG_APPLIED     0x00000001u
#define Z8P_AF_FLAG_CONF        0x00000002u
#define Z8P_AF_FLAG_SHIFT       0x00000004u
#define Z8P_AF_FLAG_STALE       0x00000008u
#define Z8P_AF_FLAG_CONTINUITY  0x00000010u
#define Z8P_AF_FLAG_TEAR        0x00000020u
/* Stage 6D-a3: Recipe R1 promoted a body-only P0 lock into P3, and Recipe R2
 * mirrored the eye centre into P0.cx/cy for the body-first AF grid. */
#define Z8P_AF_FLAG_R1_PROMOTE  0x00000100u
#define Z8P_AF_FLAG_R2_P0       0x00000200u
/* Stage 6C-1: this entry's d2/r fields were sampled on frame N+1, i.e. after
 * frame N's publish already updated D[2] and R. */
#define Z8P_AF_FLAG_POST_PUBLISH 0x80000000u

struct z8p_control;

int z8p_af_is_active(const uint8_t *r,
                     uint16_t *cx, uint16_t *cy, uint16_t *w, uint16_t *h,
                     uint32_t *score, uint32_t *result_seq,
                     uint32_t *source_slot, uint32_t *p0_small);
int z8p_af_confidence_ok(int32_t bird_logit, int32_t vis_logit);
/* Phase R19: unified activation.  Bird mode==2 uses the proven P3->P0 gate;
 * Animal mode==1/class==2 uses the P0 anchor with the P4 eye source. */
int z8p_af_activate_box(const uint8_t *r,
                        uint16_t *cx, uint16_t *cy, uint16_t *w,
                        uint16_t *h, uint32_t *score, uint32_t *result_seq,
                        uint32_t *source_slot, uint32_t *p0_small,
                        uint32_t *animal);
int z8p_af_worker_step(struct z8p_control *c);
int z8p_af_try_apply(struct z8p_control *c, uint8_t *r);
uint32_t z8p_af_build_file(uint8_t *out, uint32_t cap,
                           const struct z8p_control *c);
int z8p_af_file_try(struct z8p_control *c);
void z8p_af_clear_ff(struct z8p_control *c);
/* Stage 6F-b4: drop the spatially-scoped veto record (never clears the
 * feed-forward eye record). */
void z8p_af_clear_veto(struct z8p_control *c);
/* Phase R7 Hook #6: full-frame 12x16 LiveView Y sampler (CPU0, 0-SIMD). */
void z8p_af_publish_liveview_quality(struct z8p_control *c);

/* Phase R11 Upgrade #1/#2 shared pure-integer eye/head sampler.
 *
 * Samples the live NV12 Y plane on a 56x72 preview crop centred on (px,py)
 * (x0 = clamp(px-28,0,968), y0 = clamp(py-36,0,608)), 14x18 points at 4 px
 * stride (one clean+invalidate per sampled row), and publishes
 * {mean_y, grad, Z8P_L2_FF_SRC_EYE} through z8p_l2_ff_publish().
 *   mean_y = sum(Y) / 252
 *   grad   = ((gx / 234) + (gy / 238)) / 2
 * Returns 1 when a valid LiveView chain was sampled and published, else 0.
 * Called by the Bird Tight-P3 yield and by z8p_b2_people_task(); no SIMD/FP. */
int z8p_af_sample_eye_56x72(struct z8p_control *c, uint32_t px, uint32_t py);

/* ------------------------------------------------------------------ */
/* Stage 6G-b5 true 3-core SMP                                        */
/* ------------------------------------------------------------------ */

/* Lock-free latest_box_result snapshot for CPU1/CPU2.  Returns 1 and fills
 * dst[Z8P_RESULT_BYTES] only when a complete, even-seqlock snapshot was
 * copied; cv_out/seq_out receive the matching latest_box_cv/seq.  Retries
 * Z8P_BOX_SNAP_TRIES times and returns 0 if every attempt was torn. */
int z8p_af_snapshot_box(const struct z8p_control *c, uint8_t *dst,
                        uint64_t *cv_out, uint32_t *seq_out);

/* CPU1 pinned 2.52M Slim step.  Takes its own seqlock snapshot, runs Slim,
 * and (only when no CPU2 veto worker is alive) the proven inline VetoNet-64
 * fallback.  Sole owner of af.ff, Z8P_SCRATCH_VA and Z8P_DMA_VA. */
int z8p_af_slim_step(struct z8p_control *c);

/* CPU2 pinned VetoNet-64 step.  Uses only the private veto snapshot /
 * scratch / RGB buffers in the control page; never touches af.ff, the
 * Z8P_SCRATCH_VA/Z8P_DMA_VA aliases or the card.  Returns:
 *   0 idle / stale / no active box, 1 score>=925 bypass (0 ms inference),
 *   2 inference ran without a K=2 confirmation, 3 K=2 veto published. */
int z8p_af_veto_step(struct z8p_control *c);

/* Exact 16-bit smp_diag word stored at Z8BR_AF6B.BIN offset 0x6C. */
uint32_t z8p_af_smp_diag(const struct z8p_control *c);

/* Spawn Z8BRveto on CPU2 (processor=3, affinity=4, priority=31) with three
 * private heap_alloc blocks.  Runs in Z8BRslim task context on CPU1. */
int z8p_af_spawn_veto(struct z8p_control *c);

/* ------------------------------------------------------------------ */
/* Phase R20: 1:1 96x64 highres_prev / highres_center rescue            */
/* ------------------------------------------------------------------ */
/* Strict guarded gates matching the offline table3.json augmented_guarded
 * result (0 new false locks on the 105-frame non-bird negative set):
 *   prev   : Slim bird/vis logits >= 0 (p >= 0.5) AND VetoNet-64 margin
 *            (bird - nonbird) >= +2500;
 *   center : the same but with a higher Slim bar (+1000) and VetoNet
 *            margin >= +3500, and only on a cold NPU miss.
 * A 96x64 crop at 1:1 preview resolution is fed directly to the embedded
 * 2.52M Slim; VetoNet-64 consumes the central 64x64 RGB window. */
#define Z8P_R20_SLIM_BIRD_MIN        0
#define Z8P_R20_SLIM_VIS_MIN         0
#define Z8P_R20_CENTER_BIRD_MIN      1000
#define Z8P_R20_CENTER_VIS_MIN       1000
#define Z8P_R20_VETO_MARGIN_MIN      2500
#define Z8P_R20_CENTER_VETO_MARGIN   3500
#define Z8P_R20_SYNTH_MAX            3u
#define Z8P_R20_CENTER_GAP_MS        150u
#define Z8P_R20_PREV_GAP_MS          150u
#define Z8P_R20_TRACK_FRESH_MS       500u
#define Z8P_R20_RESCUE_FRESH_MS      300u
#define Z8P_R20_SYNTH_MIN_SIDE       48u

/* CPU1 request consumer.  Returns 1 when a request ran (the caller should
 * skip the normal Slim/land5 work on that iteration), 0 otherwise.
 *
 * HARD THREAD-SAFETY CONTRACT: this function owns ONLY the CPU1-exclusive
 * Z8P_DMA_VA / Z8P_SCRATCH_VA windows.  It must never read or write
 * c->veto_rgb_ptr or c->veto_scratch_ptr (CPU2 / af_veto_task owns those). */
int z8p_af_r20_step(struct z8p_control *c);

/* Pure unit-testable helpers: the exact 1:1 96x64 window origin and the
 * strict guarded rescue gate (no inference).  Firmware keeps these static
 * and inlinable; the host suite exports them. */
void z8p_af_r20_geom(uint32_t px, uint32_t py, uint32_t *x0, uint32_t *y0);
int z8p_af_r20_gate(uint32_t kind, int32_t bird, int32_t vis,
                    int32_t vmargin);
/* P0 F5: accept a live 0..6-frame CPU1 inference window, reject any stale
 * pre-standby record.  Synthetic R20 rescues bypass the window. */
int z8p_af_seq_window_ok(uint32_t cur_seq, uint32_t ff_seq,
                         uint32_t synthetic);

#endif /* Z8_PROBE_AF_H */
