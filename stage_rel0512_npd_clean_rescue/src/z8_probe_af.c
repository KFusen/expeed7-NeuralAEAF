/*
 * Stage 6C-1 smooth async bird-eye AF writeback.
 *
 * Worker side: crop the current V3 head centre from a tear-checked completed
 * ring row, run the real 2.52M Slim model, apply a pure-integer 5/8 EMA on
 * consecutive same-bird locks, scale the previous offset to the current head
 * size and publish one confidence- and geometry-gated feed-forward record
 * through a seqlock.
 *
 * Hook side: z8p_af_try_apply() only reads that record, scales the offset to
 * the current head size (zoom-invariant, integer-only) and rewrites the
 * centre (cx,cy) of matching class-1 aliases.  It performs no crop, no model
 * inference and no NEON work.  It also pairs the PREVIOUS frame's tuple with
 * the D[2]/R the publisher wrote for it after 0x40DFF680 returned.
 */
#include "z8_probe.h"
#include "z8_probe_crop.h"
#include "z8ai_infer.h"

#include <stddef.h>

#if Z8P_CPU_AI_ENABLED || defined(Z8_PROBE_HOST_TEST) || defined(Z8_PROBE_PARTB_TEST)
extern int z8ai_infer_guarded(const uint8_t *model, size_t model_len,
                              const uint8_t *rgb_u8, int32_t *out_int32_q12,
                              uint8_t *scratch, size_t scratch_len,
                              z8ai_trace_t *trace, uint32_t flags);
extern const unsigned char z8_probe_slim_blob[];
extern const unsigned char z8_probe_veto_blob[];
#endif

#ifdef Z8_PROBE_HOST_TEST
extern uint8_t z8p_test_result_mem[Z8P_D_BYTES];
extern uint8_t z8p_test_r[Z8P_R_BYTES];
int32_t z8p_test_af_last_logits[82];
#define Z8P_AF_D2_PTR (z8p_test_result_mem + 0x20Cu)
#define Z8P_AF_R_PTR  (z8p_test_r + 0x24u)
#else
#define Z8P_AF_D2_PTR ((const uint8_t *)(uintptr_t)(Z8P_D_VA + 0x20Cu))
#define Z8P_AF_R_PTR  ((const uint8_t *)(uintptr_t)(Z8P_R_VA + 0x24u))
#endif

#define AF_D2_OFF 0x20Cu    /* 0xA03757280 + 0x0C */
#define AF_R_OFF  0x24u     /* 0xA03227884 + 0x24 */

/* ------------------------------------------------------------------ */
/* Little-endian / barrier / time helpers                              */
/* ------------------------------------------------------------------ */
static uint16_t af16(const void *p)
{
    const uint8_t *b = (const uint8_t *)p;
    return (uint16_t)((uint16_t)b[0] | ((uint16_t)b[1] << 8));
}

static uint32_t af32(const void *p)
{
    const uint8_t *b = (const uint8_t *)p;
    return (uint32_t)b[0] | ((uint32_t)b[1] << 8) |
           ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
}

static void afs16(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8);
}

static void afs32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8);
    p[2] = (uint8_t)(v >> 16);
    p[3] = (uint8_t)(v >> 24);
}

static void afs64(uint8_t *p, uint64_t v)
{
    afs32(p, (uint32_t)v);
    afs32(p + 4, (uint32_t)(v >> 32));
}

static void afzero(void *d, uint32_t n)
{
    uint8_t *p = (uint8_t *)d;
    while (n-- != 0u) *p++ = 0u;
}

static void afcopy(void *d, const void *s, uint32_t n)
{
    uint8_t *a = (uint8_t *)d;
    const uint8_t *b = (const uint8_t *)s;
    while (n-- != 0u) *a++ = *b++;
}

static void af_dmb(void)
{
#ifdef Z8_PROBE_HOST_TEST
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
#else
    __asm__ volatile("dmb ish" ::: "memory");
#endif
}

static uint64_t af_now(void)
{
    return z8p_read_cv();
}

#if Z8P_CPU_AI_ENABLED || defined(Z8_PROBE_HOST_TEST) || defined(Z8_PROBE_PARTB_TEST)
static uint32_t af_us(uint64_t ticks, uint64_t freq)
{
    if (freq == 0ull) freq = 62500000ull;
    return (uint32_t)((ticks * 1000000ull + freq / 2u) / freq);
}
#endif

/* ------------------------------------------------------------------ */
/* Stage 6G-b5 lock-free box snapshot (CPU0 writer -> CPU1/CPU2)       */
/* ------------------------------------------------------------------ */
/* The writer in z8p_result_hook() increments latest_box_seqlock to an odd
 * value, issues dmb ish, copies 0x710 bytes, publishes cv/valid/seq, issues
 * dmb ish and increments the seqlock back to even.  A reader that samples the
 * same even value before and after its own 0x710-byte copy therefore holds a
 * snapshot that no writer ever touched.  Four attempts bound the worst case;
 * a persistent writer can only starve this reader for ~4 * 1.8 KiB copies. */
int z8p_af_snapshot_box(const z8p_control_t *c, uint8_t *dst,
                        uint64_t *cv_out, uint32_t *seq_out)
{
    uint32_t attempt, s1, s2;

    if (c == 0 || dst == 0) return 0;
    for (attempt = 0u; attempt < Z8P_BOX_SNAP_TRIES; attempt++) {
        s1 = c->latest_box_seqlock;
        if ((s1 & 1u) != 0u) {
            af_dmb();
            continue;
        }
        af_dmb();
        afcopy(dst, c->latest_box_result, Z8P_RESULT_BYTES);
        if (cv_out) *cv_out = c->latest_box_cv;
        if (seq_out) *seq_out = c->latest_box_seq;
        af_dmb();
        s2 = c->latest_box_seqlock;
        if (s1 == s2 && (s2 & 1u) == 0u) return 1;
    }
    return 0;
}

/* ------------------------------------------------------------------ */
/* Activation and confidence gates                                     */
/* ------------------------------------------------------------------ */
/*
 * Stage 6D-a3 source selection, in exact priority order:
 *   1. P3 (+0x60) head box: 32..4000 px, in-frame, score >= 200.
 *   2. P0 (+0x24) small-bird body fallback: 48..700 x 48..470, in-frame,
 *      score >= 200.  A 96x64 crop covers 776x519 full-res px, so this bound
 *      guarantees the whole small bird (and its eye) fits one centred crop.
 * p0_small is reported independently whenever P0 itself is in the small-bird
 * range; that is the Recipe R2 eligibility flag used even when P3 wins.
 */
int z8p_af_is_active(const uint8_t *r,
                     uint16_t *cx, uint16_t *cy, uint16_t *w, uint16_t *h,
                     uint32_t *score, uint32_t *result_seq,
                     uint32_t *source_slot, uint32_t *p0_small)
{
    const uint8_t *rec0;
    uint16_t p3cx, p3cy, p3w, p3h;
    uint16_t p0cx, p0cy, p0w, p0h;
    uint32_t p3score, p0score;
    uint32_t small = 0u, large = 0u;

    if (r == 0) return 0;
    if (af32(r + 0x00u) != 2u) return 0;
    if (af32(r + 0x08u) != 0x00010101u) return 0;
    rec0 = r + 0x10u;
    if (af32(rec0 + 0x14u) != 1u) return 0;   /* class 1 only, never 6 */
    if (af32(rec0 + 0x18u) == 0u) return 0;   /* valid != 0 */
    if (af32(rec0 + 0x10u) != 2u) return 0;   /* primary subject */

    p0cx = af16(rec0 + 0x24u);
    p0cy = af16(rec0 + 0x24u + 2u);
    p0w = af16(rec0 + 0x24u + 4u);
    p0h = af16(rec0 + 0x24u + 6u);
    p0score = af16(rec0 + 0x24u + 8u);
    /* R14: one in-frame/range test.  Up to 700x470 is a SMALL bird (scaled
     * 96x64 crop); 700x470..5500x4500 is a LARGE bird refined through the
     * 3:2 ROI.  Both share the 48 px floor, the 8256x5504 frame and the
     * score>=200 gate below. */
    if (p0w >= Z8P_AF_P0_MIN && p0w <= Z8P_AF_P0_LARGE_MAX_W &&
        p0h >= Z8P_AF_P0_MIN && p0h <= Z8P_AF_P0_LARGE_MAX_H &&
        p0cx < Z8P_AF_FULL_W && p0cy < Z8P_AF_FULL_H) {
        large = 1u;
        if (p0w <= Z8P_AF_P0_MAX_W && p0h <= Z8P_AF_P0_MAX_H) small = 1u;
    }
    if (p0_small) *p0_small = small;

    /* Priority 1: P3 head box. */
    p3cx = af16(rec0 + 0x60u);
    p3cy = af16(rec0 + 0x60u + 2u);
    p3w = af16(rec0 + 0x60u + 4u);
    p3h = af16(rec0 + 0x60u + 6u);
    p3score = af16(rec0 + 0x60u + 8u);
    if (p3cx < Z8P_AF_FULL_W && p3cy < Z8P_AF_FULL_H &&
        p3w >= Z8P_AF_P3_MIN && p3h >= Z8P_AF_P3_MIN &&
        p3w <= Z8P_AF_P3_MAX && p3h <= Z8P_AF_P3_MAX &&
        p3score >= Z8P_AF_SCORE_MIN) {
        if (cx) *cx = p3cx;
        if (cy) *cy = p3cy;
        if (w) *w = p3w;
        if (h) *h = p3h;
        if (score) *score = p3score;
        if (result_seq) *result_seq = af32(r + 0x04u);
        if (source_slot) *source_slot = Z8P_AF_SRC_P3;
        return 1;
    }

    /* Priority 2: small-bird body fallback (R14: or large-bird ROI). */
    if (large != 0u && p0score >= Z8P_AF_SCORE_MIN) {
        if (cx) *cx = p0cx;
        if (cy) *cy = p0cy;
        if (w) *w = p0w;
        if (h) *h = p0h;
        if (score) *score = p0score;
        if (result_seq) *result_seq = af32(r + 0x04u);
        if (source_slot) *source_slot = Z8P_AF_SRC_P0;
        if (p0_small) *p0_small = small;
        return 1;
    }
    return 0;
}

/* Phase R19 unified activation: Bird mode==2 keeps the exact R9/R14 P3->P0
 * gate, Animal mode==1/class==2 uses the P0 anchor and the P4 eye source. */
int z8p_af_activate_box(const uint8_t *r,
                        uint16_t *cx, uint16_t *cy, uint16_t *w,
                        uint16_t *h, uint32_t *score, uint32_t *result_seq,
                        uint32_t *source_slot, uint32_t *p0_small,
                        uint32_t *animal)
{
    uint32_t mode, src = Z8P_AF_SRC_P0, seq = 0u, sc = 0u;
    uint16_t ax = 0u, ay = 0u, aw = 0u, ah = 0u;

    if (animal) *animal = 0u;
    if (r == 0) return 0;
    mode = af32(r + 0x00u);
    if (mode == 1u) {
        if (!z8p_r19_animal_is_active(r, &ax, &ay, &aw, &ah,
                                      &sc, &src, &seq)) {
            return 0;
        }
        if (cx) *cx = ax;
        if (cy) *cy = ay;
        if (w) *w = aw;
        if (h) *h = ah;
        if (score) *score = sc;
        if (result_seq) *result_seq = seq;
        if (source_slot) *source_slot = src;
        if (p0_small) {
            *p0_small = (aw >= 48u && aw <= Z8P_AF_P0_MAX_W &&
                         ah >= 48u && ah <= Z8P_AF_P0_MAX_H) ? 1u : 0u;
        }
        if (animal) *animal = 1u;
        return 1;
    }
    return z8p_af_is_active(r, cx, cy, w, h, score, result_seq,
                            source_slot, p0_small);
}

int z8p_af_confidence_ok(int32_t bird_logit, int32_t vis_logit)
{
    return (bird_logit >= Z8P_AF_BIRD_MIN && vis_logit >= Z8P_AF_VIS_MIN)
               ? 1 : 0;
}

void z8p_af_clear_ff(z8p_control_t *c)
{
    if (c == 0) return;
    c->af.ff.valid = 0u;
    c->af.ff.synthetic = 0u;
    af_dmb();
}

/* Stage 6F-b4: drop the spatially-scoped veto record.  This never touches the
 * feed-forward eye record, so a veto that stops being confirmed ages out of
 * the hot path within Z8P_AF_FRESH_MS instead of flickering. */
void z8p_af_clear_veto(z8p_control_t *c)
{
    if (c == 0) return;
    c->af.veto.valid = 0u;
    af_dmb();
}

static void af_veto_streak_clear(z8p_control_t *c)
{
    c->af.veto_streak = 0u;
    c->af.veto_streak_cx = 0u;
    c->af.veto_streak_cy = 0u;
}

#if Z8P_CPU_AI_ENABLED || defined(Z8_PROBE_HOST_TEST) || defined(Z8_PROBE_PARTB_TEST)
/* Drop both the K-streak and the published veto record.  On the legacy /
 * inline path this runs on CPU1; in true SMP it is CPU2-only. */
static void af_veto_drop(z8p_control_t *c)
{
    af_veto_streak_clear(c);
    z8p_af_clear_veto(c);
}

/* Commit the spatially-scoped veto record through the worker side of the
 * seqlock: odd, barrier, payload, barrier, even. */
static void af_veto_commit(z8p_control_t *c, uint64_t cv, uint16_t cx,
                           uint16_t cy, uint16_t w, uint16_t h, int32_t margin,
                           uint32_t src_slot)
{
    c->af.veto.seq++;
    af_dmb();
    c->af.veto.cv = cv;
    c->af.veto.cx = cx;
    c->af.veto.cy = cy;
    c->af.veto.w = w;
    c->af.veto.h = h;
    c->af.veto.margin = margin;
    c->af.veto.src_slot = (uint8_t)src_slot;
    c->af.veto.valid = 1u;
    af_dmb();
    c->af.veto.seq++;
    af_dmb();
}
#endif

/* Worker-idle veto invalidation.  z8p_af_worker_step() is only called while a
 * fresh box exists, so the per-iteration worker side (z8p_af_file_try, called
 * before every sleep, active or idle) mirrors the exact idle predicate of
 * z8p_worker(): no latched box, or a box older than 500 ms.  Cheap scalar
 * loads only; never on the result-hook path. */
static void af_veto_idle_check(z8p_control_t *c)
{
    uint64_t cv, f, fresh, skew, box_cv;

    if (c->latest_box_valid == 0u) {
        af_veto_streak_clear(c);
        z8p_af_clear_veto(c);
        return;
    }
    /* Stage 6G-b6 causal order: foreign box timestamp FIRST, dmb ish, then
     * the local generic counter.  A CPU0 latch that lands after this reader
     * sampled `now` must not clear a live veto. */
    box_cv = c->latest_box_cv;
    af_dmb();
    cv = af_now();
    f = c->cntfrq ? c->cntfrq : 62500000ull;
    fresh = (f / 1000ull) * (uint64_t)Z8P_AF_BOX_FRESH_MS;
    skew = z8p_skew_ticks(f);
    if (!z8p_age_ok(cv, box_cv, fresh, skew)) {
        af_veto_streak_clear(c);
        z8p_af_clear_veto(c);
    }
}

/* ------------------------------------------------------------------ */
/* Trace and telemetry file                                            */
/* ------------------------------------------------------------------ */
/* Phase R15 cave reclaim: the legacy AF trace-ring *stores* are retired.
 * The 6 x 52 B ring, its head/count words and the AF6B trace area stay in
 * the wire schema (zeroed) so every existing parser and CRC32 check still
 * works, but the hot path no longer pays for the entries.  The authoritative
 * per-frame evidence is the applied/reject counter block, which is unchanged.
 */

/* Stage 6C-1: the post-publish "pending tuple" existed ONLY to feed the AF
 * trace ring.  With the R15 trace-ring stores retired the whole mechanism is
 * dead weight, so both helpers are now always-inline no-ops: every call site
 * is deleted by the compiler while the z8p_af_pending_t field stays in the
 * control/wire layout for offset compatibility. */
static inline __attribute__((always_inline))
void af_pending_flush(z8p_control_t *c)
{
    (void)c;
}

static inline __attribute__((always_inline))
void af_pending_store(z8p_control_t *c, uint32_t applied,
                      uint32_t flags, uint32_t pre_cx, uint32_t pre_cy,
                      uint32_t post_cx, uint32_t post_cy,
                      uint32_t head_w, uint32_t head_h, int32_t bird,
                      int32_t vis, uint32_t infer_us,
                      uint32_t result_seq, uint64_t cv)
{
    (void)c; (void)applied; (void)flags; (void)pre_cx; (void)pre_cy;
    (void)post_cx; (void)post_cy; (void)head_w; (void)head_h;
    (void)bird; (void)vis; (void)infer_us; (void)result_seq; (void)cv;
}

static void af_file_put_counters(uint8_t *p, const z8p_control_t *c)
{
    afs32(p + 0x00u, c->af.frames_seen);
    afs32(p + 0x04u, c->af.active_frames);
    afs32(p + 0x08u, c->af.worker_runs);
    afs32(p + 0x0Cu, c->af.worker_ok);
    afs32(p + 0x10u, c->af.applied_frames);
    afs32(p + 0x14u, c->af.reject_conf);
    afs32(p + 0x18u, c->af.reject_shift);
    afs32(p + 0x1Cu, c->af.reject_stale);
    afs32(p + 0x20u, c->af.reject_continuity);
    afs32(p + 0x24u, c->af.reject_tear);
    afs32(p + 0x28u, c->af.pass_through);
    afs32(p + 0x2Cu, c->af.tear_retries);
    afs32(p + 0x30u, c->af.max_shift_px);
    afs32(p + 0x34u, c->af.last_infer_us);
    afs32(p + 0x38u, c->af.af_file_ok);
    /* Stage 6G-b5 smp_diag at file offset 0x6C (counters block +0x3C):
     *   bits  0..3  slim_cpu        (MPIDR & 0xF, expect 1)
     *   bits  4..7  veto_cpu        (expect 2; 0xF when inactive/fallback)
     *   bit   8     veto_worker_alive
     *   bit   9     slim_smp_spawned
     *   bits 10..15 min(veto_triggered, 63)
     *   bits 16..31 min(veto_runs, 65535) */
    afs32(p + 0x3Cu, z8p_af_smp_diag(c));
    afs64(p + 0x40u, c->af.result_hook_sp);
    afs64(p + 0x48u, c->af.result_hook_daif);
}

uint32_t z8p_af_build_file(uint8_t *out, uint32_t cap,
                           const z8p_control_t *c)
{
    uint32_t crc;
    uint64_t cv;

    if (out == 0 || c == 0 || cap < Z8P_AF_FILE_BYTES) return 0u;
    afzero(out, Z8P_AF_FILE_BYTES);
    afcopy(out, Z8P_AF_FILE_MAGIC, 8u);
    afs32(out + 0x08u, Z8P_AF_FILE_VERSION);
    afs32(out + 0x0Cu, Z8P_AF_FILE_HEADER);
    afs32(out + 0x10u, Z8P_AF_FILE_BYTES);
    afs32(out + 0x14u, c->af.af_file_writes + 1u);
    cv = af_now();
    afs64(out + 0x18u, cv);
    afs32(out + 0x20u, c->latest_box_seq);
    afs32(out + 0x24u, c->af.trace_head);
    afs32(out + 0x28u, c->af.trace_count);
    afs32(out + 0x2Cu, 0u);
    af_file_put_counters(out + 0x30u, c);
    /* Stage 6C-1: c->af.pending belongs to the hot result hook and is flushed
     * on the NEXT frame with that frame's post-publish D[2]/R.  If it is still
     * valid and trace_count == 0 (e.g. the first applied frame), the file
     * keeps a clean empty trace ring instead of racing the hook for a
     * half-written entry.  The schema is unchanged. */
    afcopy(out + Z8P_AF_TRACE_OFF, c->af.trace,
           (uint32_t)sizeof(c->af.trace));
    crc = z8p_crc32(out, Z8P_AF_FILE_CRC_OFF);
    afs32(out + Z8P_AF_FILE_CRC_OFF, crc);
    return Z8P_AF_FILE_BYTES;
}

int z8p_af_file_try(z8p_control_t *c)
{
    uint8_t *buf;
    uint32_t len, write_no;
    uint64_t cv, f, gap;

    if (c == 0) return 0;
    /* Stage 6G-b5: CPU2's Z8BRveto is the sole owner of the veto record in
     * true SMP, so CPU1 must not run the idle invalidation (that would be a
     * cross-core write race).  The inline fallback keeps the 6F-b4 check. */
    if (c->af.veto_worker_alive == 0u) af_veto_idle_check(c);
#if !Z8P_CARD_LOGS_ENABLED
    /* Release: the AF6B telemetry file is compiled out.  The liveness gate,
     * the veto-idle state machine above and every AF counter keep running;
     * only the serializer call and the card open/write are skipped, so no
     * DMA scratch is filled and the hot result path never stalls. */
    return 0;
#endif
    write_no = c->af.af_file_writes;
    if (write_no == 0u) {
        /* Write #1: proven early boot/SMP liveness (5 applied frames, or a
         * 60-frame session whose gates rejected every writeback). */
        if (c->af.applied_frames < Z8P_AF_FILE_MIN_FRAMES &&
            c->af.frames_seen < Z8P_AF_FILE_SEEN_FALLBACK) return 0;
    } else {
        /* Stage L2-P1 Write #2: real 3-core bird-AF telemetry only.  The old
         * shared condition let both writes fire ~12 s after boot, before a
         * bird appeared, so the second (real) capture was lost. */
        if (c->af.applied_frames < Z8P_AF_FILE2_MIN_APPLIED &&
            c->af.worker_runs < Z8P_AF_FILE2_MIN_WORKER) return 0;
    }
    if (write_no >= Z8P_AF_FILE_WRITES) return 0;
    cv = af_now();
    f = c->cntfrq ? c->cntfrq : 62500000ull;
    gap = (f / 1000ull) * (uint64_t)((write_no == 0u)
                                         ? Z8P_AF_FILE_GAP_MS
                                         : Z8P_AF_FILE2_GAP_MS);
    if (c->af.af_file_last_cv != 0ull && cv >= c->af.af_file_last_cv &&
        cv - c->af.af_file_last_cv < gap) {
        return 0;
    }
    buf = z8p_get_dma();
    len = z8p_af_build_file(buf, 0x8000u, c);
    if (len == 0u) return 0;
    if (!z8p_card_write(Z8P_AF_PATH_A, buf, len)) {
        if (!z8p_card_write(Z8P_AF_PATH_B, buf, len)) {
            /* Do not hammer the card task every 16 ms when the volume is
             * not mounted; retry no sooner than the 5 s refresh gap. */
            c->af.af_file_last_cv = cv;
            return 0;
        }
    }
    c->af.af_file_writes++;
    c->af.af_file_last_cv = cv;
    c->af.af_file_ok = 1u;
    return 1;
}

/* ------------------------------------------------------------------ */
/* Worker                                                              */
/* ------------------------------------------------------------------ */
/* Phase R2-Adapt: CPU1 feed-forward eye-crop quality                  */
/* ------------------------------------------------------------------ */
#if Z8P_CPU_AI_ENABLED || defined(Z8_PROBE_HOST_TEST) || defined(Z8_PROBE_PARTB_TEST)
/* Pure-integer square root (no FP, no libm). */
static uint32_t af_isqrt(uint32_t v)
{
    uint32_t r = 0u, bit = 1u << 30;

    while (bit > v) bit >>= 2;
    while (bit != 0u) {
        if (v >= r + bit) {
            v -= r + bit;
            r = (r >> 1) + bit;
        } else {
            r >>= 1;
        }
        bit >>= 2;
    }
    return r;
}

/* Sample the central 48x32 region of the 96x64 RGB888 eye crop:
 *   x = 24..71 step 2 (24 columns), y = 16..47 step 2 (16 rows)
 *   Y = (R + 2G + B) >> 2
 *   mean_y = sum(Y) / 384
 *   grad_x = avg(|Y(x+2,y) - Y(x,y)|) over 23*16 = 368 pairs
 *   cv     = (std(Y) * 1000) / mean_y      (integer coefficient of variation)
 * 384 + 368 samples of pure integer work: measured < 0.03 ms on the A53. */
static void af_publish_eye_quality(z8p_control_t *c, const uint8_t *rgb,
                                   uint32_t box_cx, uint32_t box_cy)
{
    uint16_t yy[16][24];
    uint32_t ry, rx, sum = 0u, gsum = 0u, var = 0u, mean, grad, cv, std;
    uint64_t f, cv_now;

    if (c == 0 || rgb == 0) return;
    /* Phase R15: publish the live visual box centre for Hook #8's occlusion
     * coasting.  The gear/deadband halves are refreshed by the L2 step. */
    z8p_r19_vis_box(c, box_cx, box_cy);
    for (ry = 0u; ry < 16u; ry++) {
        uint32_t y = 16u + 2u * ry;
        for (rx = 0u; rx < 24u; rx++) {
            uint32_t x = 24u + 2u * rx;
            const uint8_t *p = rgb +
                ((uint64_t)y * Z8P_CROP_W + (uint64_t)x) * 3u;
            uint32_t lum = ((uint32_t)p[0] + 2u * (uint32_t)p[1] +
                            (uint32_t)p[2]) >> 2;
            yy[ry][rx] = (uint16_t)lum;
            sum += lum;
        }
    }
    mean = sum / 384u;
    for (ry = 0u; ry < 16u; ry++) {
        for (rx = 0u; rx + 1u < 24u; rx++) {
            int32_t d = (int32_t)yy[ry][rx + 1u] - (int32_t)yy[ry][rx];
            gsum += (uint32_t)(d < 0 ? -d : d);
        }
    }
    grad = gsum / 368u;
    for (ry = 0u; ry < 16u; ry++) {
        for (rx = 0u; rx < 24u; rx++) {
            int32_t d = (int32_t)yy[ry][rx] - (int32_t)mean;
            var += (uint32_t)(d * d);
        }
    }
    var /= 384u;
    std = af_isqrt(var);
    cv = (mean != 0u) ? (std * 1000u) / mean : 0u;

    f = c->cntfrq ? c->cntfrq : 62500000ull;
    cv_now = af_now();
    z8p_l2_ff_publish(c, mean, grad, cv,
                      (uint32_t)((cv_now * 1000ull) / f));
}
#endif /* Z8P_CPU_AI_ENABLED */

static uint32_t af_now_ms(z8p_control_t *c)
{
    uint64_t f = (c != 0 && c->cntfrq != 0ull) ? c->cntfrq : 62500000ull;
    return (uint32_t)((af_now() * 1000ull) / f);
}

static uint32_t af_ld32(const uint8_t *p, uint32_t off)
{
    return *(const volatile uint32_t *)(const void *)(p + off);
}

static void af_st32(uint8_t *p, uint32_t off, uint32_t v)
{
    *(volatile uint32_t *)(void *)(p + off) = v;
}

/* Phase R7 Hook #6: full-frame LiveView Y sampler.
 *
 * Hook #6 (0x410F2F38) runs in the live Bird alias-record loop.  The caller
 * accepts mode == 1 (People/Animal/Auto LiveView) or mode == 2 (Bird) and
 * rejects mode 0/3 before sampling.  The Bird eye crop keeps priority: if it
 * published within 200 ms, this sampler returns without touching the chain.
 * A 12x16 grid (192 byte loads) gives mean_y and the mean horizontal gradient
 * over the resolved 1024x680 NV12 Y plane.  The chain resolver is the fast
 * (no 1 ms tear-yield) variant; a resolve/size failure increments the failure
 * counter and returns WITHOUT publishing, so (0,0) is never fabricated. */
void z8p_af_publish_liveview_quality(z8p_control_t *c)
{
    z8p_chain_t ch;
    const uint8_t *base;
    uint8_t *img;
    uint64_t pub, sum = 0ull, gsum = 0ull;
    uint32_t now, src, ms, age, row, col, w, h, stride, y, x, v, prev;
    uint32_t frames;

    if (c == 0 || c->l2.ready == 0u || c->l2.buf_ptr == 0ull) return;
    img = (uint8_t *)(uintptr_t)c->l2.buf_ptr;
    now = af_now_ms(c);
    src = z8p_l2_ff_source(c);
    pub = __atomic_load_n(&c->l2.ff_pub, __ATOMIC_ACQUIRE);
    ms = (uint32_t)(pub >> 32);
    age = now - ms;
    if (src == Z8P_L2_FF_SRC_EYE && c->l2.ff_updates != 0u &&
        age < Z8P_L2_FF_EYE_GATE_MS) {
        frames = af_ld32(img, Z8P_L2_H_LV_MISC);
        frames = (frames & 0xFFFF0000u) | (((frames & 0xFFFFu) + 1u) & 0xFFFFu);
        af_st32(img, Z8P_L2_H_LV_MISC, frames);
        return;
    }
    if (z8p_crop_full_chain(&ch) != 0) {
        frames = af_ld32(img, Z8P_L2_H_LV_MISC);
        frames = (frames & 0xFFFFu) | ((((frames >> 16) + 1u) & 0xFFFFu) << 16);
        af_st32(img, Z8P_L2_H_LV_MISC, frames);
        return;
    }
    w = ch.src_w;
    h = ch.src_h;
    stride = ch.src_stride;
    if (w < 12u || h < 16u || stride < w) return;
    base = (const uint8_t *)(uintptr_t)ch.y_va;
    for (row = 0u; row < 16u; row++) {
        y = ((2u * row + 1u) * h) / 32u;
        if (y >= h) return;
        /* One cache clean+invalidate per sampled row: the 12 points span the
         * full width, so a single row-sized range covers every load. */
        z8p_clean_invalidate(base + (uint64_t)y * stride, stride);
        prev = 0u;
        for (col = 0u; col < 12u; col++) {
            x = ((2u * col + 1u) * w) / 24u;
            if (x >= w) return;
            v = base[(uint64_t)y * stride + x];
            sum += v;
            if (col != 0u) {
                int32_t d = (int32_t)v - (int32_t)prev;
                gsum += (uint64_t)(d < 0 ? -d : d);
            }
            prev = v;
        }
    }
    z8p_l2_ff_publish_liveview(c, (uint32_t)(sum / 192ull),
                               (uint32_t)(gsum / 176ull), 0u, now);
    frames = af_ld32(img, Z8P_L2_H_LV_FRAMES);
    af_st32(img, Z8P_L2_H_LV_FRAMES, frames + 1u);
    af_st32(img, Z8P_L2_H_LV_LAST,
            (uint32_t)(sum / 192ull) |
            (((uint32_t)(gsum / 176ull) & 0xFFu) << 8));
}

/* Phase R11 shared 56x72 eye/head Y sampler.
 *
 * Pure integer, no SIMD/FP.  The crop is the 56x72 preview cell centred on
 * the selected subject (Bird P3/P4 eye, People P3/P4, Animal P4/P0 head):
 *   x0 = clamp(px-28, 0, 968)   y0 = clamp(py-36, 0, 608)
 * 14x18 = 252 samples at 4 px stride, at the centre (+2) of every 4x4 cell:
 *   mean_y = sum(Y) / 252
 *   grad_x = sum_{i=0..12,j} |Y(i+1,j)-Y(i,j)| / (13*18) = /234
 *   grad_y = sum_{i,j=0..16} |Y(i,j+1)-Y(i,j)| / (14*17) = /238
 *   grad   = (grad_x + grad_y) / 2
 * One clean+invalidate per sampled row.  Publication uses the same EYE
 * source/cap=2 path as the Bird eye crop, opening Gear 2 to People/Animal. */
int z8p_af_sample_eye_56x72(z8p_control_t *c, uint32_t px, uint32_t py)
{
    z8p_chain_t ch;
    const uint8_t *base;
    uint8_t yy[18][14];
    uint32_t x0, y0, i, j, sum = 0u, gx = 0u, gy = 0u, mean, grad;

    if (c == 0) return 0;
    if (z8p_crop_full_chain(&ch) != 0) return 0;
    if (ch.y_va == 0ull || ch.src_stride < ch.src_w ||
        ch.src_w < Z8P_CROP_SRC_W || ch.src_h < Z8P_CROP_SRC_H) {
        return 0;
    }
    x0 = (px > 28u) ? px - 28u : 0u;
    y0 = (py > 36u) ? py - 36u : 0u;
    if (x0 > Z8P_CROP_SRC_W - 56u) x0 = Z8P_CROP_SRC_W - 56u;
    if (y0 > Z8P_CROP_SRC_H - 72u) y0 = Z8P_CROP_SRC_H - 72u;

    base = (const uint8_t *)(uintptr_t)ch.y_va;
    for (j = 0u; j < 18u; j++) {
        uint32_t y = y0 + 4u * j + 2u;
        /* One clean+invalidate per sampled row covers every 4 px point. */
        z8p_clean_invalidate(base + (uint64_t)y * ch.src_stride, 56u);
        for (i = 0u; i < 14u; i++) {
            uint32_t v = base[(uint64_t)y * ch.src_stride + x0 + 4u * i + 2u];
            yy[j][i] = (uint8_t)v;
            sum += v;
        }
    }
    for (j = 0u; j < 18u; j++) {
        for (i = 0u; i < 13u; i++) {
            int32_t d = (int32_t)yy[j][i + 1u] - (int32_t)yy[j][i];
            gx += (uint32_t)(d < 0 ? -d : d);
        }
    }
    for (j = 0u; j < 17u; j++) {
        for (i = 0u; i < 14u; i++) {
            int32_t d = (int32_t)yy[j + 1u][i] - (int32_t)yy[j][i];
            gy += (uint32_t)(d < 0 ? -d : d);
        }
    }
    mean = sum / 252u;
    grad = ((gx / 234u) + (gy / 238u)) / 2u;
    z8p_l2_ff_publish(c, mean, grad, 0u, af_now_ms(c));
    return 1;
}

#if Z8P_CPU_AI_ENABLED || defined(Z8_PROBE_HOST_TEST) || defined(Z8_PROBE_PARTB_TEST)
/* ------------------------------------------------------------------ */
/* Phase R19 shared crop + Slim inference helpers                       */
/* ------------------------------------------------------------------ */
/* Resolve the exact R16 small/large crop geometry and the tear-checked
 * LiveView chain for a full-res centre-origin box (P3 head, P0 body/head or
 * P0 Animal anchor).  The chain is returned before the RGB conversion so the
 * Bird VetoNet-64 path can consume the same tear-checked row. */
static int af_box_chain(z8p_control_t *c, uint32_t bx, uint32_t by,
                        uint32_t bw, uint32_t bh, uint32_t large,
                        uint32_t *rx0, uint32_t *ry0, uint32_t *rw,
                        uint32_t *rh, uint32_t *x0_out, uint32_t *y0_out,
                        z8p_chain_t *chain)
{
    uint32_t px = 0u, py = 0u, x0, y0;

    if (large != 0u) {
        if (!z8p_crop_roi_geom(bx, by, bw, bh, rx0, ry0, rw, rh)) {
            c->af.reject_shift++;
            return 0;
        }
        x0 = (*rx0 > Z8P_CROP_SRC_W - Z8P_CROP_W) ?
                 Z8P_CROP_SRC_W - Z8P_CROP_W : *rx0;
        y0 = (*ry0 > Z8P_CROP_SRC_H - Z8P_CROP_H) ?
                 Z8P_CROP_SRC_H - Z8P_CROP_H : *ry0;
    } else if (!z8p_crop_geom(Z8P_CROP_SRC_W, Z8P_CROP_SRC_H,
                              bx, by, bw, bh, &px, &py, &x0, &y0) ||
               x0 + Z8P_CROP_W > Z8P_CROP_SRC_W ||
               y0 + Z8P_CROP_H > Z8P_CROP_SRC_H) {
        c->af.reject_shift++;
        return 0;
    } else {
        (void)px;
        (void)py;
        *rx0 = x0;
        *ry0 = y0;
        *rw = Z8P_CROP_W;
        *rh = Z8P_CROP_H;
    }
    afzero(chain, (uint32_t)sizeof(*chain));
    if (z8p_crop_chain_select(x0, y0, chain, &c->af.tear_retries,
                              &c->af.reject_tear) != 0) {
        return 0;
    }
    if (x0_out) *x0_out = x0;
    if (y0_out) *y0_out = y0;
    return 1;
}

/* Copy the resolved 96x64 window (or 3:2 ROI) into the private DMA scratch
 * and convert it to RGB888 for the Slim model. */
static int af_crop_rgb(z8p_control_t *c, const z8p_chain_t *chain,
                       uint32_t large, uint32_t x0, uint32_t y0,
                       uint32_t rx0, uint32_t ry0, uint32_t rw, uint32_t rh,
                       uint8_t *dma)
{
    uint32_t i;

    if (large != 0u) {
        z8p_inv_rows(chain->y_va, chain->src_stride, ry0, rh + 2u);
        z8p_inv_rows(chain->uv_va, chain->src_stride, ry0 / 2u, rh / 2u + 2u);
        if (z8p_crop_nv12_roi_rgb((const uint8_t *)(uintptr_t)chain->y_va,
                                  (const uint8_t *)(uintptr_t)chain->uv_va,
                                  chain->src_stride, chain->src_w,
                                  chain->src_h, rx0, ry0, rw, rh,
                                  dma + Z8P_CROP_RGB_OFF,
                                  Z8P_CROP_W, Z8P_CROP_H) != 0) {
            c->af.reject_shift++;
            return 0;
        }
    } else {
        z8p_clean_invalidate((const void *)(uintptr_t)
                             (chain->uv_va +
                              (uint64_t)(y0 / 2u) * chain->src_stride),
                             (Z8P_CROP_H / 2u) * chain->src_stride);
        for (i = 0u; i < Z8P_CROP_H; i++) {
            const uint8_t *srcp = (const uint8_t *)(uintptr_t)
                (chain->y_va + (uint64_t)(y0 + i) * chain->src_stride + x0);
            afcopy(dma + Z8P_CROP_Y_OFF + (uint64_t)i * Z8P_CROP_W, srcp,
                   Z8P_CROP_W);
        }
        for (i = 0u; i < Z8P_CROP_H / 2u; i++) {
            const uint8_t *srcp = (const uint8_t *)(uintptr_t)
                (chain->uv_va +
                 (uint64_t)(y0 / 2u + i) * chain->src_stride + x0);
            afcopy(dma + Z8P_CROP_UV_OFF + (uint64_t)i * Z8P_CROP_W, srcp,
                   Z8P_CROP_W);
        }
        z8p_crop_nv12_to_rgb(dma + Z8P_CROP_Y_OFF, dma + Z8P_CROP_UV_OFF,
                             dma + Z8P_CROP_RGB_OFF,
                             Z8P_CROP_W, Z8P_CROP_H, Z8P_CROP_W, Z8P_CROP_W);
    }
    return 1;
}

/* One immutable-model Bird-Slim inference.  neon_runs / neon_last_us /
 * crc_skips are recorded here for BOTH the Bird and Animal paths, and the
 * CRC-cache hint is republished after the first full validation. */
static int af_slim_infer(z8p_control_t *c, uint8_t *dma, uint8_t *scratch,
                         int32_t *logits, uint32_t *infer_us_out,
                         uint64_t *t1_out)
{
    uint32_t flags, model_flags;
    uint64_t t0, t1;
    int rc;

    afzero(logits, 82u * (uint32_t)sizeof(int32_t));
    flags = ((c->sctlr_el1 & (1ull << 1)) != 0ull) ? 1u : 0u;
    model_flags = flags;
    if (c->af.ai_cache_ptr == (uint64_t)(uintptr_t)z8_probe_slim_blob &&
        c->af.ai_cache_len == Z8P_SLIM_BYTES) {
        model_flags |= 2u;
        c->r19.ai.crc_skips++;
    }
    c->r19.ai.neon_runs++;
    t0 = af_now();
    rc = z8ai_infer_guarded(z8_probe_slim_blob, Z8P_SLIM_BYTES,
                            dma + Z8P_CROP_RGB_OFF, logits,
                            scratch, Z8P_SCRATCH_BYTES, 0, model_flags);
    t1 = af_now();
    if (t1_out) *t1_out = t1;
    *infer_us_out = af_us(t1 - t0, c->cntfrq);
    c->af.last_infer_us = *infer_us_out;
    c->r19.ai.neon_last_us = *infer_us_out;
    if (rc == 0 && (model_flags & 2u) == 0u) {
        c->af.ai_cache_ptr = (uint64_t)(uintptr_t)z8_probe_slim_blob;
        c->af.ai_cache_len = Z8P_SLIM_BYTES;
    }
    return rc;
}

/* ------------------------------------------------------------------ */
/* Phase R20 Feature 4: CPU1 1:1 96x64 highres rescue                  */
/* ------------------------------------------------------------------ */
/* HARD THREAD-SAFETY CONTRACT
 *
 * CPU1 (Z8BRslim) owns Z8P_SCRATCH_VA and Z8P_DMA_VA exclusively.  CPU2
 * (Z8BRveto / af_veto_task) owns c->veto_scratch_ptr and c->veto_rgb_ptr
 * exclusively.  This function therefore uses ONLY the CPU1 scratch/DMA
 * windows, even for the VetoNet-64 verifier.  It must never reference
 * `veto_rgb_ptr` or `veto_scratch_ptr` (enforced by the static source audit
 * and the dedicated host isolation test).
 */
#define AF_R20_VETO_SCR_OFF   12288u    /* 64x64 RGB at scratch + 0     */
_Static_assert(AF_R20_VETO_SCR_OFF + Z8P_VETO_INFER_SCRATCH <=
               Z8P_SCRATCH_BYTES,
               "R20 VetoNet RGB + scratch fits the CPU1 scratch window");

/* Copy the central 64x64 RGB window out of the 96x64 Slim input.  Pure
 * byte copies: no resampling, no FP.  Source and destination never overlap:
 * the destination is the separate CPU1 scratch RGB area. */
static int af_r20_veto_rgb(const uint8_t *rgb96, uint8_t *out64)
{
    uint32_t row;
    const uint8_t *src;
    uint8_t *dst;

    if (rgb96 == 0 || out64 == 0) return 0;
    for (row = 0u; row < 64u; row++) {
        src = rgb96 + (uint64_t)row * Z8P_CROP_W * 3u + 16u * 3u;
        dst = out64 + (uint64_t)row * 64u * 3u;
        afcopy(dst, src, 64u * 3u);
    }
    return 1;
}

/* Publish the synthetic rescue through the proven af.ff seqlock.  CPU0's
 * z8p_b2_r20_apply() is the only consumer; src_slot 0xFE and animal 0 keep
 * both the Bird eye writer and z8p_r19_animal_cpu0 away from it. */
static void af_r20_publish(z8p_control_t *c, uint32_t mode, uint32_t cx,
                           uint32_t cy, uint32_t w, uint32_t h,
                           uint32_t ex, uint32_t ey, int32_t bird,
                           int32_t vis, uint64_t cv)
{
    c->af.ff.seq++;
    af_dmb();
    c->af.ff.result_seq = 0u;
    c->af.ff.head_cx = (uint16_t)cx;
    c->af.ff.head_cy = (uint16_t)cy;
    c->af.ff.head_w = (uint16_t)w;
    c->af.ff.head_h = (uint16_t)h;
    c->af.ff.dx_eye = 0;
    c->af.ff.dy_eye = 0;
    c->af.ff.eye_cx = (uint16_t)ex;
    c->af.ff.eye_cy = (uint16_t)ey;
    c->af.ff.bird_logit = bird;
    c->af.ff.vis_logit = vis;
    c->af.ff.src_slot = 0xFEu;
    c->af.ff.animal = 0u;
    c->af.ff.synthetic = 1u;
    c->af.ff.cv = cv;
    c->af.ff.valid = 1u;
    af_dmb();
    c->af.ff.seq++;
    af_dmb();
    (void)mode;
}

/* Public pure geometry/gate helpers (unit-tested; no inference). */
void z8p_af_r20_geom(uint32_t px, uint32_t py,
                     uint32_t *x0, uint32_t *y0)
{
    uint32_t x, y;

    if (px > 1023u) px = 1023u;
    if (py > 679u) py = 679u;
    x = (px > 48u) ? px - 48u : 0u;
    y = (py > 32u) ? py - 32u : 0u;
    if (x > Z8P_CROP_SRC_W - Z8P_CROP_W) x = Z8P_CROP_SRC_W - Z8P_CROP_W;
    if (y > Z8P_CROP_SRC_H - Z8P_CROP_H) y = Z8P_CROP_SRC_H - Z8P_CROP_H;
    if (x0) *x0 = x;
    if (y0) *y0 = y;
}

int z8p_af_r20_gate(uint32_t kind, int32_t bird, int32_t vis,
                    int32_t vmargin)
{
    if (kind == Z8P_R20_REQ_KIND_CENTER) {
        return (bird >= Z8P_R20_CENTER_BIRD_MIN &&
                vis >= Z8P_R20_CENTER_VIS_MIN &&
                vmargin >= Z8P_R20_CENTER_VETO_MARGIN) ? 1 : 0;
    }
    return (bird >= Z8P_R20_SLIM_BIRD_MIN &&
            vis >= Z8P_R20_SLIM_VIS_MIN &&
            vmargin >= Z8P_R20_VETO_MARGIN_MIN) ? 1 : 0;
}

int z8p_af_r20_step(z8p_control_t *c)
{
    z8p_b2_state_t *st;
    uint8_t *scratch, *dma;
    uint8_t *vrgb, *vscr;
    z8p_chain_t chain;
    uint32_t req, px, py, kind, x0, y0, flags;
    uint32_t cx, cy, fw, fh, ex, ey;
    uint32_t run;
    uint64_t t1;
    int32_t logits[82];
    int32_t vlogits[2];
    int32_t vmargin;
    int rc;

    if (c == 0) return 0;
    /* Strict standby silence: zero work while LiveView is off. */
    if (!z8p_lv_on(c)) return 0;
    st = &c->b2p;
    req = st->r20hr.req;
    if ((req & Z8P_R20_REQ_VALID) == 0u) return 0;
    px = req & Z8P_R20_REQ_PX_MASK;
    py = (req & Z8P_R20_REQ_PY_MASK) >> Z8P_R20_REQ_PY_SHIFT;
    kind = (req & Z8P_R20_REQ_KIND_MASK) >> Z8P_R20_REQ_KIND_SHIFT;
    run = st->r20hr.flags & Z8P_R20_HR_SYNTH_RUN_MASK;
    /* Clear the request before any work so CPU0 cannot enqueue twice. */
    st->r20hr.req = req & ~Z8P_R20_REQ_VALID;
    af_dmb();
    if (run >= Z8P_R20_SYNTH_MAX) return 0;
    if (px > 1023u) px = 1023u;
    if (py > 679u) py = 679u;
    /* 1:1 high-resolution window (NOT a downsampled 2x crop). */
    z8p_af_r20_geom(px, py, &x0, &y0);
    scratch = z8p_get_scratch();
    dma = z8p_get_dma();
    if (scratch == 0 || dma == 0) return 0;
    /* CPU1-exclusive VetoNet windows.  NOTHING here may touch the CPU2-owned
     * c->veto_rgb_ptr / c->veto_scratch_ptr. */
    vrgb = scratch;
    vscr = scratch + AF_R20_VETO_SCR_OFF;
    afzero(&chain, (uint32_t)sizeof(chain));
    if (z8p_crop_chain_select(x0, y0, &chain, &c->af.tear_retries,
                              &c->af.reject_tear) != 0) {
        return 0;
    }
    if (!af_crop_rgb(c, &chain, 0u, x0, y0, x0, y0, Z8P_CROP_W,
                     Z8P_CROP_H, dma)) {
        return 0;
    }
    rc = af_slim_infer(c, dma, scratch, logits, &c->af.last_infer_us, &t1);
    if (rc != 0) return 0;
    /* VetoNet-64 on the central 64x64 RGB window, directly on CPU1 using the
     * CPU1 scratch.  Zero locks, zero CPU1/CPU2 shared buffer access. */
    if (!af_r20_veto_rgb(dma + Z8P_CROP_RGB_OFF, vrgb)) return 0;
    flags = ((c->sctlr_el1 & (1ull << 1)) != 0ull) ? 1u : 0u;
    vlogits[0] = 0;
    vlogits[1] = 0;
    if (z8ai_infer_guarded(z8_probe_veto_blob, Z8P_VETO_BYTES, vrgb, vlogits,
                           vscr, Z8P_VETO_INFER_SCRATCH, 0, flags) != 0) {
        return 0;
    }
    vmargin = vlogits[0] - vlogits[1];
    if (!z8p_af_r20_gate(kind, logits[0], logits[1], vmargin)) {
        return 0;
    }
    /* Back-project the predicted preview centre to the 8256x5504 grid with
     * multiply-shift (zero division) and refine the eye from Slim's Q8 peak. */
    cx = (uint32_t)(((uint64_t)px * 528384ull + 32768ull) >> 16);
    cy = (uint32_t)(((uint64_t)py * 530541ull + 32768ull) >> 16);
    fw = (uint32_t)(((uint64_t)Z8P_CROP_W * 528384ull + 32768ull) >> 16);
    fh = (uint32_t)(((uint64_t)Z8P_CROP_H * 530541ull + 32768ull) >> 16);
    if (fw < Z8P_R20_SYNTH_MIN_SIDE) fw = Z8P_R20_SYNTH_MIN_SIDE;
    if (fh < Z8P_R20_SYNTH_MIN_SIDE) fh = Z8P_R20_SYNTH_MIN_SIDE;
    if (cx >= Z8P_AF_FULL_W) cx = Z8P_AF_FULL_W - 1u;
    if (cy >= Z8P_AF_FULL_H) cy = Z8P_AF_FULL_H - 1u;
    {
        int32_t xq = 0, yq = 0;
        z8p_crop_eye_q8(logits, &xq, &yq);
        z8p_crop_roi_eye_to_full(x0, y0, Z8P_CROP_W, Z8P_CROP_H,
                                 xq, yq, &ex, &ey);
        if (ex >= Z8P_AF_FULL_W || ey >= Z8P_AF_FULL_H) {
            ex = cx;
            ey = cy;
        }
    }
    if (kind == Z8P_R20_REQ_KIND_CENTER) {
        if (c->af.r20.hc_runs < 0x7FFFFFFF) c->af.r20.hc_runs++;
    } else {
        if (c->af.r20.hp_runs != 0xFFFFFFFFu) c->af.r20.hp_runs++;
    }
    af_r20_publish(c, (kind == Z8P_R20_REQ_KIND_CENTER) ? 1u : 2u,
                   cx, cy, fw, fh, ex, ey, logits[0], logits[1], t1);
    return 1;
}

/* ------------------------------------------------------------------ */
/* ------------------------------------------------------------------ */
/* Stage 6G-b5 shared implementation.  use_snapshot == 0 is the exact
 * Stage 6F-b4 behaviour (direct c->latest_box_result copy) used by the
 * legacy fallback and by the host AF suite.  use_snapshot != 0 is the CPU1
 * Z8BRslim path: a torn-free seqlock snapshot, and the inline VetoNet-64
 * block only when allow_inline_veto says CPU2 has no live veto worker. */

static int af_worker_step_impl(z8p_control_t *c, uint32_t use_snapshot,
                               uint32_t allow_inline_veto)
{
    uint8_t *scratch, *dma;
    const uint8_t *box_snap;
    z8p_chain_t chain;
    uint16_t head_cx = 0u, head_cy = 0u, head_w = 0u, head_h = 0u;
    uint32_t head_score = 0u, res_seq = 0u;
    uint32_t src_slot = Z8P_AF_SRC_P3, p0_small = 0u, large = 0u;
    uint32_t shift_pct;
    uint32_t rx0 = 0u, ry0 = 0u, rw = 0u, rh = 0u;
    uint32_t x0 = 0u, y0 = 0u;
    uint32_t infer_us;
    uint32_t flags;
    uint32_t animal = 0u;
    uint64_t t1;
    int32_t logits[82];
    int32_t veto_logits[2];
    uint32_t veto_us = 0u, veto_ran = 0u;
    int veto_rc = -1;
    uint64_t veto_t0 = 0ull, veto_t1 = 0ull;
    uint64_t snap_cv = 0ull, snap_now = 0ull, snap_f = 0ull, snap_fresh = 0ull;
    uint64_t snap_skew = 0ull;
    int32_t xq = 0, yq = 0;
    uint32_t eye_cx = 0u, eye_cy = 0u;
    int32_t dx, dy, lim_x, lim_y;
    int32_t pdx, pdy, adx, ady;
    int rc;

    if (c == 0) return 0;
    /* Phase R20: never overwrite a synthetic highres rescue that CPU0 has
     * not consumed yet.  The record is only valid for the 300 ms rescue
     * freshness window, after which CPU1 clears it and resumes normal work
     * (a permanently blocked worker would be a hang on silicon). */
    if (c->af.ff.valid != 0u && c->af.ff.synthetic != 0u) {
        uint64_t f = c->cntfrq ? c->cntfrq : 62500000ull;
        uint64_t fresh = (f / 1000ull) * (uint64_t)Z8P_R20_RESCUE_FRESH_MS;
        if (z8p_age_ok(af_now(), c->af.ff.cv, fresh,
                       z8p_skew_ticks(f))) {
            return 0;
        }
        z8p_af_clear_ff(c);
    }
    /* Anti-flicker (Stage 6B-2): NEVER clear at entry.  The worker spends
     * ~7.5 ms of every ~23 ms inferring; blanking ff.valid here made the
     * viewfinder alternate between the V3 head centre and the refined eye
     * position on ~33% of active frames.  Only a genuine deactivation or a
     * confidence/shift failure invalidates the published record; transient
     * crop/tear retries leave it in place and the 300 ms freshness gate in
     * z8p_af_try_apply() ages it out gracefully. */
    if (c->latest_box_valid == 0u) {
        if (allow_inline_veto != 0u) af_veto_drop(c);
        z8p_af_clear_ff(c);
        return 0;
    }
    scratch = z8p_get_scratch();
    dma = z8p_get_dma();
    if (scratch == 0 || dma == 0) return 0;

    /* Snapshot before any worker write: a fresh V3 frame can land while the
     * model is running, so the box/sequence/head tuple must be private. */
    if (use_snapshot != 0u) {
        if (z8p_af_snapshot_box(c, scratch, &snap_cv, 0) == 0) {
            /* Four torn attempts: publish nothing and let the 300 ms
             * freshness gate age out the previous record. */
            return 0;
        }
        snap_now = af_now();
        snap_f = c->cntfrq ? c->cntfrq : 62500000ull;
        snap_fresh = (snap_f / 1000ull) * (uint64_t)Z8P_AF_BOX_FRESH_MS;
        snap_skew = z8p_skew_ticks(snap_f);
        /* Stage 6G-b6: snapshot cv FIRST (inside the seqlock), then sample
         * now; z8p_age_ok tolerates a CPU0 latch that lands just after. */
        if (!z8p_age_ok(snap_now, snap_cv, snap_fresh, snap_skew)) {
            if (allow_inline_veto != 0u) af_veto_drop(c);
            z8p_af_clear_ff(c);
            return 0;
        }
    } else {
        afcopy(scratch, c->latest_box_result, Z8P_RESULT_BYTES);
    }
    box_snap = scratch;
    if (!z8p_af_activate_box(box_snap, &head_cx, &head_cy, &head_w, &head_h,
                             &head_score, &res_seq, &src_slot, &p0_small,
                             &animal)) {
        if (allow_inline_veto != 0u) af_veto_drop(c);
        z8p_af_clear_ff(c);
        return 0;
    }
    if (animal != 0u) c->r19.ai.animal_worker_runs++;
    if (src_slot == Z8P_AF_SRC_P1_ANIMAL) c->r19.animal.p1_runs++;
    /* R14 large-bird ROI: P0 body above 700x470 (p0_small == 0).  The R19
     * Animal path anchors on P0, so the same small/large threshold applies.
     * Table 3 highres_body ALWAYS uses the 1024x680 ROI bilinear path: the
     * whole point of P1 is to recover the eye from the high-resolution
     * preview region around a coarse body box, even for a small body. */
    if (animal != 0u) {
        if (src_slot == Z8P_AF_SRC_P1_ANIMAL) {
            large = 1u;
        } else {
            large = (head_w > Z8P_AF_P0_MAX_W ||
                     head_h > Z8P_AF_P0_MAX_H) ? 1u : 0u;
        }
    } else {
        large = (src_slot == Z8P_AF_SRC_P0 && p0_small == 0u) ? 1u : 0u;
    }
    /* Phase R10 Upgrade #2 / R11: Bird Slim yield gate.  When the native IPU
     * P3 detector has already locked a tight, high-confidence eye/head box
     * (<= 240 px on the 8256x5504 grid, score >= 800) there is nothing left
     * for the 2.52M Slim refiner to win.  R11 additionally samples the same
     * 56x72 Y cell that the People/Animal path will use and publishes it as
     * Z8P_L2_FF_SRC_EYE before yielding, so the adaptive gear keeps a live
     * feed-forward sample.  Larger P3 boxes, lower-score P3 boxes and every
     * P0 body fallback still refine exactly as in R9. */
    if (animal == 0u && src_slot == Z8P_AF_SRC_P3 && head_score >= 800u &&
        head_w <= 240u && head_h <= 240u) {
        uint32_t epx = (uint32_t)(((uint64_t)head_cx * Z8P_CROP_SRC_W +
                                   Z8P_AF_FULL_W / 2u) / Z8P_AF_FULL_W);
        uint32_t epy = (uint32_t)(((uint64_t)head_cy * Z8P_CROP_SRC_H +
                                   Z8P_AF_FULL_H / 2u) / Z8P_AF_FULL_H);
        (void)z8p_af_sample_eye_56x72(c, epx, epy);
        z8p_af_clear_ff(c);
        return 0;
    }
    shift_pct = (src_slot == Z8P_AF_SRC_P0) ? Z8P_AF_BODY_SHIFT_PCT
                                             : Z8P_AF_SHIFT_PCT;
    c->af.worker_runs++;
    if (!af_box_chain(c, head_cx, head_cy, head_w, head_h, large,
                      &rx0, &ry0, &rw, &rh, &x0, &y0, &chain)) {
        /* Transient geometry/tear failure: keep any published record; the
         * freshness gate expires it instead of flickering the overlay. */
        return 0;
    }

    /* ------------------------------------------------------------------ */
    /* Stage 6F-b4 Recipe V: on-demand VetoNet-64                          */
    /* ------------------------------------------------------------------ */
    /* The tear-checked completed LiveView row is reused as-is: the veto crop
     * adds exactly one z8p_veto_crop_64() (12,288 B RGB) plus one 1.46M-MAC
     * inference, and only when the activated head score is below 925.  A
     * high-confidence bird pays 0.0 ms here and goes straight to Slim.
     *
     * Stage 6G-b5: when Z8BRveto is alive on CPU2 it is the sole owner of
     * every c->af.veto* field, so the CPU1 Slim worker skips this block
     * entirely.  The block remains the proven inline fallback (and the exact
     * 6F-b4 behaviour when allow_inline_veto is passed as 1). */
    if (allow_inline_veto != 0u && animal == 0u && large != 0u) {
        /* R14: VetoNet-64 is a 1:1 small-bird head net; never run it on a
         * large-bird ROI. */
        af_veto_drop(c);
    } else if (allow_inline_veto != 0u && animal == 0u) {
    if (head_score >= Z8P_AF_VETO_SCORE_MAX) {
        af_veto_streak_clear(c);
        z8p_af_clear_veto(c);
    } else {
        veto_logits[0] = 0;
        veto_logits[1] = 0;
        c->af.veto_runs++;
        veto_t0 = af_now();
        if (z8p_veto_crop_64((const uint8_t *)(uintptr_t)chain.y_va,
                             (const uint8_t *)(uintptr_t)chain.uv_va,
                             chain.src_w, chain.src_h, chain.src_stride,
                             head_cx, head_cy, head_w, head_h,
                             dma + Z8P_CROP_RGB_OFF) == 0) {
            veto_ran = 1u;
            flags = ((c->sctlr_el1 & (1ull << 1)) != 0ull) ? 1u : 0u;
            veto_rc = z8ai_infer_guarded(z8_probe_veto_blob, Z8P_VETO_BYTES,
                                         dma + Z8P_CROP_RGB_OFF, veto_logits,
                                         scratch, Z8P_SCRATCH_BYTES, 0, flags);
        }
        veto_t1 = af_now();
        veto_us = af_us(veto_t1 - veto_t0, c->cntfrq);
        if (veto_ran != 0u && veto_rc == 0) {
            int32_t vmargin = veto_logits[0] - veto_logits[1];
            if (vmargin < Z8P_AF_VETO_MARGIN_MIN) {
                int32_t adx = (int32_t)head_cx - (int32_t)c->af.veto_streak_cx;
                int32_t ady = (int32_t)head_cy - (int32_t)c->af.veto_streak_cy;
                if (adx < 0) adx = -adx;
                if (ady < 0) ady = -ady;
                if (c->af.veto_streak > 0u && adx <= (int32_t)head_w &&
                    ady <= (int32_t)head_h) {
                    c->af.veto_streak++;
                } else {
                    c->af.veto_streak = 1u;
                }
                c->af.veto_streak_cx = head_cx;
                c->af.veto_streak_cy = head_cy;
                if (c->af.veto_streak >= Z8P_AF_VETO_K) {
                    /* Confirmed false positive: publish the veto, drop the
                     * stale eye record and skip the 2.52M Slim refinement
                     * entirely (6.3 ms of the single A53 core saved). */
                    af_veto_commit(c, veto_t1, head_cx, head_cy, head_w,
                                   head_h, vmargin, src_slot);
                    z8p_af_clear_ff(c);
                    c->af.veto_triggered++;
                    c->af.last_infer_us = veto_us;
                    return 0;
                }
            } else {
                /* Confirmed bird (or safely undecided): never veto. */
                af_veto_streak_clear(c);
                z8p_af_clear_veto(c);
            }
        } else {
            /* Crop/inference failure is a safe fallback: refine the eye. */
            af_veto_streak_clear(c);
            z8p_af_clear_veto(c);
        }
    }
    }

    if (!af_crop_rgb(c, &chain, large, x0, y0, rx0, ry0, rw, rh, dma)) {
        return 0;
    }

    /* R2-Adapt feed-forward: 384-pixel central Y/gradient probe of the exact
     * RGB888 crop the 2.52M Slim model is about to consume.  Pure integer,
     * < 0.03 ms, publishes {mean_y, grad_x, cv} atomically. */
    af_publish_eye_quality(c, dma + Z8P_CROP_RGB_OFF,
                           rx0 + rw / 2u, ry0 + rh / 2u);

    rc = af_slim_infer(c, dma, scratch, logits, &infer_us, &t1);
#ifdef Z8_PROBE_HOST_TEST
    afcopy(z8p_test_af_last_logits, logits, (uint32_t)sizeof(logits));
#endif
    if (rc != 0 || !z8p_af_confidence_ok(logits[0], logits[1])) {
        c->af.reject_conf++;
        z8p_af_clear_ff(c);
        return 0;
    }

    z8p_crop_eye_q8(logits, &xq, &yq);
    z8p_crop_roi_eye_to_full(rx0, ry0, rw, rh, xq, yq, &eye_cx, &eye_cy);
    dx = (int32_t)eye_cx - (int32_t)head_cx;
    dy = (int32_t)eye_cy - (int32_t)head_cy;
    lim_x = (int32_t)(((uint32_t)head_w * shift_pct) / 100u);
    lim_y = (int32_t)(((uint32_t)head_h * shift_pct) / 100u);
    if ((dx < 0 ? -dx : dx) > lim_x || (dy < 0 ? -dy : dy) > lim_y) {
        c->af.reject_shift++;
        z8p_af_clear_ff(c);
        return 0;
    }

    /* Stage 6C-1: gentle pure-integer 5/8 EMA on consecutive locks of the
     * SAME bird.  The previous offset is first scaled to the current head
     * size, then blended: 3/8 previous + 5/8 new, rounded to nearest.  The
     * first lock (ff.valid == 0) is applied 100% raw, so there is zero
     * initial lag.  A head jump larger than the head box is a different
     * subject and also bypasses the filter.  Stage 6D-a3: a source change
     * (P0 <-> P3) also bypasses the filter completely. */
    if (c->af.ff.valid != 0u && c->af.ff.head_w != 0u &&
        c->af.ff.head_h != 0u &&
        c->af.ff.src_slot == (uint8_t)src_slot) {
        adx = (int32_t)head_cx - (int32_t)c->af.ff.head_cx;
        ady = (int32_t)head_cy - (int32_t)c->af.ff.head_cy;
        if (adx < 0) adx = -adx;
        if (ady < 0) ady = -ady;
        if (adx <= (int32_t)head_w && ady <= (int32_t)head_h) {
            pdx = ((int32_t)c->af.ff.dx_eye * (int32_t)head_w) /
                  (int32_t)c->af.ff.head_w;
            pdy = ((int32_t)c->af.ff.dy_eye * (int32_t)head_h) /
                  (int32_t)c->af.ff.head_h;
            dx = (pdx * 3 + dx * 5 + (dx >= 0 ? 4 : -4)) / 8;
            dy = (pdy * 3 + dy * 5 + (dy >= 0 ? 4 : -4)) / 8;
            if (dx > lim_x) dx = lim_x;
            else if (dx < -lim_x) dx = -lim_x;
            if (dy > lim_y) dy = lim_y;
            else if (dy < -lim_y) dy = -lim_y;
        }
    }

    /* Commit the seqlock: odd, barrier, payload, barrier, even. */
    c->af.ff.seq++;
    af_dmb();
    c->af.ff.result_seq = res_seq;
    c->af.ff.head_cx = head_cx;
    c->af.ff.head_cy = head_cy;
    c->af.ff.head_w = head_w;
    c->af.ff.head_h = head_h;
    c->af.ff.dx_eye = (int16_t)dx;
    c->af.ff.dy_eye = (int16_t)dy;
    c->af.ff.eye_cx = (uint16_t)eye_cx;
    c->af.ff.eye_cy = (uint16_t)eye_cy;
    c->af.ff.bird_logit = logits[0];
    c->af.ff.vis_logit = logits[1];
    c->af.ff.src_slot = (uint8_t)src_slot;
    c->af.ff.animal = (uint8_t)animal;
    c->af.ff.synthetic = 0u;
    c->af.ff.cv = t1;
    c->af.ff.valid = 1u;
    af_dmb();
    c->af.ff.seq++;
    af_dmb();
    c->af.worker_ok++;
    return 1;
}

/* Stage 6G-b5 public entries.  The legacy function is byte-for-byte the
 * Stage 6F-b4 behaviour (direct box copy + always-inline veto) so the proven
 * fallback and every host AF check keep their exact semantics. */
int z8p_af_worker_step(z8p_control_t *c)
{
    return af_worker_step_impl(c, 0u, 1u);
}

int z8p_af_slim_step(z8p_control_t *c)
{
    uint32_t inline_veto = 1u;

    if (c != 0 && c->af.veto_worker_alive != 0u) inline_veto = 0u;
    return af_worker_step_impl(c, 1u, inline_veto);
}

/* ------------------------------------------------------------------ */
/* Stage 6G-b5 CPU2 VetoNet-64 worker                                  */
/* ------------------------------------------------------------------ */
/* Pure scalar/integer, no NEON, no card access, and no writes outside the
 * fields explicitly owned by CPU2 (af.veto*, veto_streak*, veto_runs,
 * veto_triggered, veto_cpu, veto_last_us, private tear counters).  It never
 * touches af.ff, Z8P_SCRATCH_VA, Z8P_DMA_VA, latest_box_result or any SD
 * card path. */
int z8p_af_veto_step(z8p_control_t *c)
{
    uint8_t *box, *scratch, *rgb;
    z8p_chain_t chain;
    uint16_t head_cx = 0u, head_cy = 0u, head_w = 0u, head_h = 0u;
    uint32_t head_score = 0u, res_seq = 0u, src_slot = Z8P_AF_SRC_P3;
    uint32_t p0_small = 0u, px = 0u, py = 0u, x0 = 0u, y0 = 0u;
    uint32_t flags;
    int32_t logits[2];
    int32_t vmargin, adx, ady;
    uint64_t box_cv = 0ull, cv, f, fresh, skew, t0, t1;

    if (c == 0) return 0;
    if (c->veto_scratch_ptr == 0ull || c->veto_rgb_ptr == 0ull) return 0;
    box = (uint8_t *)(uintptr_t)c->veto_scratch_ptr;
    /* 0x740 is a multiple of 64, so the VetoNet scratch stays 64-byte aligned
     * even though the box snapshot only occupies the first 0x710 bytes. */
    scratch = box + Z8P_VETO_SCRATCH_OFF;
    rgb = (uint8_t *)(uintptr_t)c->veto_rgb_ptr;

    if (c->latest_box_valid == 0u) {
        af_veto_drop(c);
        return 0;
    }
    /* Stage 6G-b6: take the CPU0 box snapshot FIRST, then sample now. */
    if (z8p_af_snapshot_box(c, box, &box_cv, 0) == 0) return 0;
    af_dmb();
    cv = af_now();
    f = c->cntfrq ? c->cntfrq : 62500000ull;
    fresh = (f / 1000ull) * (uint64_t)Z8P_AF_BOX_FRESH_MS;
    skew = z8p_skew_ticks(f);
    if (!z8p_age_ok(cv, box_cv, fresh, skew)) {
        af_veto_drop(c);
        return 0;
    }
    if (!z8p_af_is_active(box, &head_cx, &head_cy, &head_w, &head_h,
                          &head_score, &res_seq, &src_slot, &p0_small)) {
        af_veto_drop(c);
        return 0;
    }
    (void)res_seq;
    if (src_slot == Z8P_AF_SRC_P0 && p0_small == 0u) {
        /* R14: large-bird ROI is never VetoNet-64 material. */
        af_veto_drop(c);
        return 1;
    }
    /* A high-confidence bird bypasses VetoNet-64 with 0.0 ms of work. */
    if (head_score >= Z8P_AF_VETO_SCORE_MAX) {
        af_veto_drop(c);
        return 1;
    }
    if (!z8p_crop_geom(Z8P_CROP_SRC_W, Z8P_CROP_SRC_H,
                       head_cx, head_cy, head_w, head_h,
                       &px, &py, &x0, &y0) ||
        x0 + Z8P_CROP_W > Z8P_CROP_SRC_W ||
        y0 + Z8P_CROP_H > Z8P_CROP_SRC_H) {
        return 0;
    }
    afzero(&chain, (uint32_t)sizeof(chain));
    if (z8p_crop_chain_select(x0, y0, &chain, &c->af.veto_tear_retries,
                              &c->af.veto_reject_tear) != 0) {
        return 0;
    }
    (void)px;
    (void)py;

    logits[0] = 0;
    logits[1] = 0;
    c->af.veto_runs++;
    t0 = af_now();
    if (z8p_veto_crop_64((const uint8_t *)(uintptr_t)chain.y_va,
                         (const uint8_t *)(uintptr_t)chain.uv_va,
                         chain.src_w, chain.src_h, chain.src_stride,
                         head_cx, head_cy, head_w, head_h, rgb) != 0) {
        c->af.veto_last_us = af_us(af_now() - t0, c->cntfrq);
        af_veto_drop(c);
        return 2;
    }
    flags = ((c->sctlr_el1 & (1ull << 1)) != 0ull) ? 1u : 0u;
    if (z8ai_infer_guarded(z8_probe_veto_blob, Z8P_VETO_BYTES, rgb, logits,
                           scratch, Z8P_VETO_INFER_SCRATCH, 0, flags) != 0) {
        c->af.veto_last_us = af_us(af_now() - t0, c->cntfrq);
        af_veto_drop(c);
        return 2;
    }
    t1 = af_now();
    c->af.veto_last_us = af_us(t1 - t0, c->cntfrq);

    vmargin = logits[0] - logits[1];
    if (vmargin < Z8P_AF_VETO_MARGIN_MIN) {
        adx = (int32_t)head_cx - (int32_t)c->af.veto_streak_cx;
        ady = (int32_t)head_cy - (int32_t)c->af.veto_streak_cy;
        if (adx < 0) adx = -adx;
        if (ady < 0) ady = -ady;
        if (c->af.veto_streak > 0u && adx <= (int32_t)head_w &&
            ady <= (int32_t)head_h) {
            c->af.veto_streak++;
        } else {
            c->af.veto_streak = 1u;
        }
        c->af.veto_streak_cx = head_cx;
        c->af.veto_streak_cy = head_cy;
        if (c->af.veto_streak >= Z8P_AF_VETO_K) {
            af_veto_commit(c, t1, head_cx, head_cy, head_w, head_h, vmargin,
                           src_slot);
            c->af.veto_triggered++;
            return 3;
        }
        return 2;
    }
    /* Confirmed bird (or safely undecided): never veto. */
    af_veto_drop(c);
    return 2;
}
#else
/* 04.71 Pure Hardware NPU+IPU firmware: all CPU neural networks (Slim,
 * VetoNet-64, R20 CPU rescue) are compiled out; 100% hardware IPU + NeuPro-S. */
void z8p_af_r20_geom(uint32_t px, uint32_t py, uint32_t *x0, uint32_t *y0)
{
    (void)px; (void)py;
    if (x0) *x0 = 0u;
    if (y0) *y0 = 0u;
}
int z8p_af_r20_gate(uint32_t kind, int32_t bird, int32_t vis, int32_t vmargin)
{
    (void)kind; (void)bird; (void)vis; (void)vmargin;
    return 0;
}
__attribute__((noinline)) int z8p_af_r20_step(z8p_control_t *c)
{
    (void)c;
    return 0;
}
__attribute__((noinline)) int z8p_af_worker_step(z8p_control_t *c)
{
    (void)c;
    return 0;
}
__attribute__((noinline)) int z8p_af_slim_step(z8p_control_t *c)
{
    (void)c;
    return 0;
}
__attribute__((noinline)) int z8p_af_veto_step(z8p_control_t *c)
{
    (void)c;
    return 0;
}
#endif /* Z8P_CPU_AI_ENABLED */

uint32_t z8p_af_smp_diag(const z8p_control_t *c)
{
    uint32_t d, veto_cpu, t, r;

    if (c == 0) return 0u;
    d = (uint32_t)(c->af.slim_cpu & 0xFu);
    veto_cpu = (c->af.veto_worker_alive != 0u)
                   ? (uint32_t)(c->af.veto_cpu & 0xFu) : 0xFu;
    d |= (veto_cpu & 0xFu) << 4;
    if (c->af.veto_worker_alive != 0u) d |= 1u << 8;
    if (c->slim_smp_spawned != 0u) d |= 1u << 9;
    t = c->af.veto_triggered;
    if (t > 63u) t = 63u;
    d |= (t & 0x3Fu) << 10;
    r = c->af.veto_runs;
    if (r > 65535u) r = 65535u;
    d |= (r & 0xFFFFu) << 16;
    return d;
}

/* ------------------------------------------------------------------ */
/* Stage 6G-b5 CPU2 spawn (runs in Z8BRslim task context on CPU1)      */
/* ------------------------------------------------------------------ */
#if defined(Z8_PROBE_HOST_TEST) || (!Z8P_CPU_AI_ENABLED && !defined(Z8_PROBE_PARTB_TEST))
int z8p_af_spawn_veto(z8p_control_t *c)
{
    (void)c;
    return 0;
}
#else
typedef int32_t (*af_cre_tsk_fn)(const z8p_rtos_task_t *);
typedef int32_t (*af_sta_tsk_fn)(int32_t);
typedef int32_t (*af_del_tsk_fn)(int32_t);
typedef void *(*af_heap_alloc_fn)(uint32_t, uint32_t);
typedef void (*af_heap_free_fn)(void *);

#define AF_CRE_TSK   ((af_cre_tsk_fn)(uintptr_t)0x40185064ull)
#define AF_STA_TSK   ((af_sta_tsk_fn)(uintptr_t)0x401855E0ull)
#define AF_DEL_TSK   ((af_del_tsk_fn)(uintptr_t)0x4018543Cull)
#define AF_HEAP_ALLOC ((af_heap_alloc_fn)(uintptr_t)0x40D2C408ull)
#define AF_HEAP_FREE  ((af_heap_free_fn)(uintptr_t)0x40D2C448ull)

static uint64_t af_read_mpidr(void)
{
    uint64_t v;
    __asm__ volatile("mrs %0, mpidr_el1" : "=r"(v));
    return v;
}

/* CPU2 main loop.  Never writes a card file, never touches af.ff, the
 * Z8P_SCRATCH_VA/Z8P_DMA_VA aliases or the hot-path counters. */
static void af_veto_task(void *arg)
{
    z8p_control_t *c = (z8p_control_t *)arg;
    uint64_t m;
    uint32_t sleep_ms;
    uint32_t my_epoch;
    int rc;

    z8p_enable_fp();
    my_epoch = c->r16.epoch;
    m = af_read_mpidr();
    c->veto_mpidr = m;
    c->veto_hb_cv = af_now();
    c->af.veto_cpu = (uint8_t)(m & 0xFu);
    af_dmb();
    c->af.veto_worker_alive = 1u;
    af_dmb();

    for (;;) {
        c->veto_heartbeat++;
        c->veto_hb_cv = af_now();
        if (c->r16.epoch != my_epoch) {
            z8p_sleep_ms(1000u);
            continue;
        }
        if (!z8p_lv_on(c)) {
            c->r16.standby++;
            c->r16.standby_entries++;
            c->r16.lv_gate_skips++;
            z8p_sleep_ms(250u);
            continue;
        }
        rc = z8p_af_veto_step(c);
        if (rc == 0) {
            sleep_ms = Z8P_VETO_IDLE_SLEEP_MS;
        } else if (rc == 1) {
            sleep_ms = Z8P_VETO_BYPASS_SLEEP_MS;
        } else {
            sleep_ms = (c->af.veto_last_us > Z8P_VETO_SLOW_INFER_US)
                           ? Z8P_VETO_SLOW_SLEEP_MS
                           : Z8P_VETO_ACTIVE_SLEEP_MS;
        }
        z8p_sleep_ms(sleep_ms);
    }
}

int z8p_af_spawn_veto(z8p_control_t *c)
{
    void *sraw = 0, *scraw = 0, *rgbraw = 0;
    uintptr_t sptr = 0u, scptr = 0u, rgbptr = 0u;
    z8p_rtos_task_t d;
    uint64_t cv, f, alive, grace, skew, hb, spawn;
    int32_t tid, sres;
    uint32_t guard;

    if (c == 0 || c->slim_smp_spawned == 0u) return 0;
    /* 04.53.01 P0: atomic CAS guard against a duplicate CPU2 spawn (e.g. the
     * spawn hook racing the CPU1 worker on a standby wake). */
    guard = (uint32_t)z8p_atomic_claim(&c->r16.veto_guard);
    if (guard == 0u) {
        c->r16.dup_spawn_blocked++;
        return 1;
    }
    /* Stage 6G-b6 causal order: read CPU2's heartbeat/spawn instants FIRST,
     * dmb ish, then sample this core's counter.  z8p_age_ok tolerates a CPU2
     * heartbeat that lands a few ticks after CPU1 sampled `now`. */
    hb = c->veto_hb_cv;
    spawn = c->veto_spawn_cv;
    af_dmb();
    cv = af_now();
    f = c->cntfrq ? c->cntfrq : 62500000ull;
    alive = (f / 1000ull) * (uint64_t)Z8P_SMP_ALIVE_MS;
    grace = (f / 1000ull) * (uint64_t)Z8P_SMP_START_GRACE_MS;
    skew = z8p_skew_ticks(f);
    if (c->veto_smp_spawned != 0u) {
        /* Dual guard: authoritative kernel TCB OR a fresh heartbeat. */
        if (z8p_task_registered(c->veto_task_id,
                                (uint64_t)(uintptr_t)af_veto_task) != 0) {
            z8p_atomic_release(&c->r16.veto_guard);
            return 1;
        }
        if (c->af.veto_worker_alive != 0u && hb != 0ull &&
            z8p_age_ok(cv, hb, alive, skew)) {
            z8p_atomic_release(&c->r16.veto_guard);
            return 1;
        }
        if (c->af.veto_worker_alive == 0u && spawn != 0ull &&
            z8p_age_ok(cv, spawn, grace, skew)) {
            z8p_atomic_release(&c->r16.veto_guard);
            return 1;   /* task was just created and has not run yet */
        }
    }
    if (!z8p_smp_can_schedule()) {
        z8p_atomic_release(&c->r16.veto_guard);
        return 0;
    }

    sraw = AF_HEAP_ALLOC(Z8P_SMP_STACK_ALLOC, 0u);
    scraw = AF_HEAP_ALLOC(Z8P_VETO_SCRATCH_ALLOC, 0u);
    rgbraw = AF_HEAP_ALLOC(Z8P_VETO_RGB_ALLOC, 0u);
    if (sraw == 0 || scraw == 0 || rgbraw == 0) goto fail;
    sptr = ((uintptr_t)sraw + 15u) & ~(uintptr_t)15u;
    scptr = ((uintptr_t)scraw + 63u) & ~(uintptr_t)63u;
    rgbptr = ((uintptr_t)rgbraw + 63u) & ~(uintptr_t)63u;

    afzero(&d, (uint32_t)sizeof(d));
    d.context = (uint64_t)(uintptr_t)c;
    d.entry = (uint64_t)(uintptr_t)af_veto_task;
    d.priority = Z8P_SMP_VETO_PRIORITY;
    d.stack_bytes = Z8P_SMP_STACK_BYTES;
    d.stack = (uint64_t)sptr;
    d.processor = Z8P_SMP_VETO_PROCESSOR;   /* 3 -> CPU2 */
    d.affinity = Z8P_SMP_VETO_AFFINITY;     /* 4 -> MPIDR aff0 == 2 */
    tid = AF_CRE_TSK(&d);
    if (tid <= 0) goto fail;
    /* BUG #1 (real-silicon SMP): CPU2 can wake the instant sta_tsk() posts
     * it.  Publish EVERY pointer and ownership field BEFORE the task is
     * started, so CPU2 never sees a NULL scratch/RGB buffer and can never
     * have its veto_cpu=2 / veto_worker_alive=1 overwritten by CPU1. */
    c->veto_stack_raw = (uint64_t)(uintptr_t)sraw;
    c->veto_scratch_raw = (uint64_t)(uintptr_t)scraw;
    c->veto_rgb_raw = (uint64_t)(uintptr_t)rgbraw;
    c->veto_stack_ptr = (uint64_t)sptr;
    c->veto_scratch_ptr = (uint64_t)scptr;
    c->veto_rgb_ptr = (uint64_t)rgbptr;
    c->veto_task_id = (uint32_t)tid;
    c->veto_spawn_cv = cv;
    c->veto_hb_cv = 0ull;
    c->veto_heartbeat = 0u;
    c->af.veto_cpu = 0xFu;          /* until the task records its MPIDR */
    c->af.veto_worker_alive = 0u;
    af_dmb();
    c->veto_smp_spawned = 1u;
    af_dmb();
    sres = AF_STA_TSK(tid);
    if (sres != 0) {
        (void)AF_DEL_TSK(tid);
        c->veto_smp_spawned = 0u;
        c->veto_task_id = 0u;
        c->veto_stack_raw = 0ull;
        c->veto_scratch_raw = 0ull;
        c->veto_rgb_raw = 0ull;
        c->veto_stack_ptr = 0ull;
        c->veto_scratch_ptr = 0ull;
        c->veto_rgb_ptr = 0ull;
        c->veto_spawn_cv = 0ull;
        c->veto_hb_cv = 0ull;
        c->veto_heartbeat = 0u;
        c->af.veto_worker_alive = 0u;
        c->af.veto_cpu = 0xFu;
        af_dmb();
        goto fail;
    }
    z8p_atomic_release(&c->r16.veto_guard);
    return 1;

fail:
    if (sraw != 0) AF_HEAP_FREE(sraw);
    if (scraw != 0) AF_HEAP_FREE(scraw);
    if (rgbraw != 0) AF_HEAP_FREE(rgbraw);
    c->veto_smp_spawned = 0u;
    c->af.veto_worker_alive = 0u;
    c->af.veto_cpu = 0xFu;
    z8p_atomic_release(&c->r16.veto_guard);
    return 0;
}
#endif /* Z8_PROBE_HOST_TEST */

/* ------------------------------------------------------------------ */
/* Hot-path writeback                                                  */
/* ------------------------------------------------------------------ */
int z8p_af_seq_window_ok(uint32_t cur_seq, uint32_t ff_seq, uint32_t synthetic)
{
    if (synthetic != 0u) return 1;
    if (cur_seq < ff_seq) return 0;
    return ((cur_seq - ff_seq) <= 6u) ? 1 : 0;
}

int z8p_af_try_apply(z8p_control_t *c, uint8_t *r)
{
    z8p_af_ff_t ff;
    uint32_t s1, s2, i, written = 0u;
    uint16_t cur_cx = 0u, cur_cy = 0u, cur_w = 0u, cur_h = 0u;
    uint32_t cur_score = 0u, cur_seq = 0u;
    uint32_t cur_src = Z8P_AF_SRC_P3, p0_small = 0u;
    uint32_t shift_pct, applied_flags = Z8P_AF_FLAG_APPLIED;
    uint32_t syn_w = 0u, syn_h = 0u, syn_score = 0u;
    uint64_t cv = 0ull, f, fresh, skew;
    z8p_af_veto_t vt;
    uint32_t vs1, vs2, suppressed = 0u;
    int32_t dcx, dcy;
    int32_t tx, ty, lim_x, lim_y, dx_use, dy_use;
    uint32_t dxabs, dyabs;

    if (c == 0 || r == 0) return 0;
    c->af.frames_seen++;
    /* Stage 6C-1: this hook runs BEFORE the stock publisher for the current
     * frame, so any D[2]/R read here still belongs to the PREVIOUS frame.
     * Flush the tuple parked by frame N now, after frame N's publisher
     * (0x40E236B0 / 0x40DB56E0) has updated D[2] and R.  Zero new hooks. */
    af_pending_flush(c);
    /* result_hook_sp / result_hook_daif are captured by z8p_result_ctx()
     * from the assembly trampoline immediately before this hook. */
    if (!z8p_af_is_active(r, &cur_cx, &cur_cy, &cur_w, &cur_h,
                          &cur_score, &cur_seq, &cur_src, &p0_small)) {
        c->af.pass_through++;
        return 0;
    }
    c->af.active_frames++;
    f = c->cntfrq ? c->cntfrq : 62500000ull;
    fresh = (f / 1000ull) * (uint64_t)Z8P_AF_FRESH_MS;
    skew = z8p_skew_ticks(f);

    /* Stage 6F-b4 Recipe V: spatially-scoped false-positive suppression.
     * Lock-free seqlock read of the worker's K-confirmed veto record.  The
     * record only matches the SAME box position (within the current box),
     * the same 300 ms freshness window and a head score below 925.  Recipe V
     * zeroes exactly the 12 (w,h) pairs of the six P0..P5 descriptors on
     * class-1 / subcode-1 / flags-byte0-0 records (24 B per record) and
     * returns before any eye writeback.  It contains zero FP, zero NEON and
     * zero inference, and never touches class 6 (rec4..rec6). */
    vs1 = c->af.veto.seq;
    if ((vs1 & 1u) == 0u) {
        af_dmb();
        vt.seq = c->af.veto.seq;
        vt.valid = c->af.veto.valid;
        vt.cv = c->af.veto.cv;
        vt.cx = c->af.veto.cx;
        vt.cy = c->af.veto.cy;
        vt.w = c->af.veto.w;
        vt.h = c->af.veto.h;
        vt.margin = c->af.veto.margin;
        vt.src_slot = c->af.veto.src_slot;
        af_dmb();
        vs2 = c->af.veto.seq;
        /* Stage 6G-b6: CPU2's veto timestamp has been read (vt.cv); only
         * now sample this core's counter.  z8p_age_ok handles a CPU2 stamp
         * that still lands a few ticks ahead of this read. */
        af_dmb();
        cv = af_now();
        dcx = (int32_t)cur_cx - (int32_t)vt.cx;
        dcy = (int32_t)cur_cy - (int32_t)vt.cy;
        if (dcx < 0) dcx = -dcx;
        if (dcy < 0) dcy = -dcy;
        if (vs2 == vs1 && (vs2 & 1u) == 0u && vt.seq == vs1 &&
            vt.valid != 0u && cur_score < Z8P_AF_VETO_SCORE_MAX &&
            z8p_age_ok(cv, vt.cv, fresh, skew) != 0 &&
            dcx <= (int32_t)cur_w && dcy <= (int32_t)cur_h) {
            for (i = 0u; i < 4u; i++) {
                uint8_t *rec = r + 0x10u + (uint64_t)i * 0x100u;
                if (af32(rec + 0x14u) != 1u) continue;  /* class 1 only */
                if (af32(rec + 0x0Cu) != 1u) continue;  /* subcode 1 only */
                if (rec[0x08u] != 0u) continue;         /* flags byte0 == 0 */
                /* Zero P0..P5 (w, h): 12 x u16 = 24 B/record. */
                afs16(rec + 0x28u, 0u); afs16(rec + 0x2Au, 0u);
                afs16(rec + 0x3Cu, 0u); afs16(rec + 0x3Eu, 0u);
                afs16(rec + 0x50u, 0u); afs16(rec + 0x52u, 0u);
                afs16(rec + 0x64u, 0u); afs16(rec + 0x66u, 0u);
                afs16(rec + 0x78u, 0u); afs16(rec + 0x7Au, 0u);
                afs16(rec + 0x8Cu, 0u); afs16(rec + 0x8Eu, 0u);
                suppressed += 24u;
            }
            if (suppressed > 0u) {
                af_dmb();
                c->af.veto_applied++;
                c->af.pass_through++;
                /* Phase R15 cave reclaim: the legacy *direct* trace push is
                 * retired.  The exact same tuple is still recorded by the
                 * pending post-publish flush on the next frame (with the
                 * POST_PUBLISH bit), so the AF6B evidence is unchanged. */
                af_pending_store(c, 0u, Z8P_AF_FLAG_VETO_SUPPRESS, cur_cx,
                                 cur_cy, cur_cx, cur_cy, cur_w, cur_h,
                                 vt.margin, 0, c->af.last_infer_us, cur_seq,
                                 cv);
                return 0;
            }
        }
    }

    s1 = c->af.ff.seq;
    if ((s1 & 1u) != 0u) {
        c->af.pass_through++;
        cv = af_now();
        af_pending_store(c, 0u, 0u, cur_cx, cur_cy, cur_cx, cur_cy,
                         cur_w, cur_h, 0, 0, c->af.last_infer_us,
                         cur_seq, cv);
        return 0;
    }
    af_dmb();
    ff.seq = c->af.ff.seq;
    ff.valid = c->af.ff.valid;
    ff.cv = c->af.ff.cv;
    ff.result_seq = c->af.ff.result_seq;
    ff.head_cx = c->af.ff.head_cx;
    ff.head_cy = c->af.ff.head_cy;
    ff.head_w = c->af.ff.head_w;
    ff.head_h = c->af.ff.head_h;
    ff.dx_eye = c->af.ff.dx_eye;
    ff.dy_eye = c->af.ff.dy_eye;
    ff.eye_cx = c->af.ff.eye_cx;
    ff.eye_cy = c->af.ff.eye_cy;
    ff.bird_logit = c->af.ff.bird_logit;
    ff.vis_logit = c->af.ff.vis_logit;
    ff.src_slot = c->af.ff.src_slot;
    ff.animal = c->af.ff.animal;
    ff.synthetic = c->af.ff.synthetic;
    af_dmb();
    s2 = c->af.ff.seq;
    /* Stage 6G-b6: all CPU1 ff fields have been read; sample `now` now so
     * `now >= ff.cv` is causally guaranteed, then also tolerate a small
     * forward skew from a concurrent CPU1 commit. */
    af_dmb();
    cv = af_now();
    if (s2 != s1 || (s2 & 1u) != 0u || ff.seq != s1) {
        c->af.pass_through++;
        af_pending_store(c, 0u, 0u, cur_cx, cur_cy, cur_cx, cur_cy,
                         cur_w, cur_h, 0, 0, c->af.last_infer_us,
                         cur_seq, cv);
        return 0;
    }
    if (ff.valid == 0u || ff.animal != 0u) {
        /* The R19 Animal record is applied only by
         * z8p_r19_animal_try_apply() on the Hook #5 path; a Bird frame must
         * never consume a P0-anchored Animal offset. */
        c->af.pass_through++;
        af_pending_store(c, 0u, 0u, cur_cx, cur_cy, cur_cx, cur_cy,
                         cur_w, cur_h, 0, 0, c->af.last_infer_us,
                         cur_seq, cv);
        return 0;
    }

    /* 04.53.01 P0: reject a stale pre-standby offset.  A live CPU1 inference
     * spans 0..2 frames at 60 Hz, so a <= 6-frame window accepts normal live
     * tracking while rejecting a record from before standby.  Synthetic R20
     * rescues carry result_seq 0 and are consumed by z8p_b2_r20_apply(), so
     * they bypass this frame window. */
    if (z8p_af_seq_window_ok(cur_seq, ff.result_seq,
                             ff.synthetic ? 1u : 0u) == 0) {
        c->af.reject_stale++;
        c->af.pass_through++;
        af_pending_store(c, 0u, Z8P_AF_FLAG_STALE, cur_cx, cur_cy, cur_cx,
                         cur_cy, cur_w, cur_h, ff.bird_logit, ff.vis_logit,
                         c->af.last_infer_us, cur_seq, cv);
        return 0;
    }

    if (!z8p_age_ok(cv, ff.cv, fresh, skew)) {
        c->af.reject_stale++;
        c->af.pass_through++;
        af_pending_store(c, 0u, Z8P_AF_FLAG_STALE, cur_cx, cur_cy, cur_cx,
                         cur_cy, cur_w, cur_h, ff.bird_logit, ff.vis_logit,
                         c->af.last_infer_us, cur_seq, cv);
        return 0;
    }

    /* Stage 6D-a3: a P3-relative eye offset must never be applied to a P0
     * body box or vice versa.  A source transition is a safe pass-through:
     * the worker republishes with the new source_slot on its next run. */
    if (ff.src_slot != (uint8_t)cur_src) {
        c->af.pass_through++;
        af_pending_store(c, 0u, 0u, cur_cx, cur_cy, cur_cx, cur_cy,
                         cur_w, cur_h, ff.bird_logit, ff.vis_logit,
                         c->af.last_infer_us, cur_seq, cv);
        return 0;
    }

    dxabs = (cur_cx >= ff.head_cx) ? (uint32_t)(cur_cx - ff.head_cx)
                                   : (uint32_t)(ff.head_cx - cur_cx);
    dyabs = (cur_cy >= ff.head_cy) ? (uint32_t)(cur_cy - ff.head_cy)
                                   : (uint32_t)(ff.head_cy - cur_cy);
    /* Stage 6C-1: 1.5x the head box instead of 0.5x.  Panning moves the V3
     * head box by more than half a box between eye refreshes; the old gate
     * rejected those frames and the box visibly snapped back to the head. */
    if (dxabs > (uint32_t)(((uint32_t)cur_w * Z8P_AF_CONT_PCT) / 100u) ||
        dyabs > (uint32_t)(((uint32_t)cur_h * Z8P_AF_CONT_PCT) / 100u)) {
        c->af.reject_continuity++;
        c->af.pass_through++;
        af_pending_store(c, 0u, Z8P_AF_FLAG_CONTINUITY, cur_cx, cur_cy,
                         cur_cx, cur_cy, cur_w, cur_h, ff.bird_logit,
                         ff.vis_logit, c->af.last_infer_us, cur_seq, cv);
        return 0;
    }

    /* Stage 6C-1: zoom-invariant, strictly integer scaling.  The eye offset
     * is normalized by the head size it was measured at, then applied at the
     * CURRENT head size.  No FP, no NEON, no division by zero. */
    if (ff.head_w != 0u) {
        dx_use = ((int32_t)ff.dx_eye * (int32_t)cur_w) / (int32_t)ff.head_w;
    } else {
        dx_use = (int32_t)ff.dx_eye;
    }
    if (ff.head_h != 0u) {
        dy_use = ((int32_t)ff.dy_eye * (int32_t)cur_h) / (int32_t)ff.head_h;
    } else {
        dy_use = (int32_t)ff.dy_eye;
    }
    tx = (int32_t)cur_cx + dx_use;
    ty = (int32_t)cur_cy + dy_use;
    shift_pct = (cur_src == Z8P_AF_SRC_P0) ? Z8P_AF_BODY_SHIFT_PCT
                                           : Z8P_AF_SHIFT_PCT;
    lim_x = (int32_t)(((uint32_t)cur_w * shift_pct) / 100u);
    lim_y = (int32_t)(((uint32_t)cur_h * shift_pct) / 100u);
    dxabs = (uint32_t)(dx_use < 0 ? -dx_use : dx_use);
    dyabs = (uint32_t)(dy_use < 0 ? -dy_use : dy_use);
    if (dxabs > (uint32_t)lim_x || dyabs > (uint32_t)lim_y ||
        tx < 0 || tx >= 8280 || ty < 0 || ty >= 5520) {
        c->af.reject_shift++;
        c->af.pass_through++;
        af_pending_store(c, 0u, Z8P_AF_FLAG_SHIFT, cur_cx, cur_cy, cur_cx,
                         cur_cy, cur_w, cur_h, ff.bird_logit, ff.vis_logit,
                         c->af.last_infer_us, cur_seq, cv);
        return 0;
    }

    /* Stage 6D-a3 exact safe writeback recipes.
     *
     * P3 source: write P3.cx/cy on every matching class-1 record (the proven
     * 16-byte 04.52.a2 behaviour).  On a small bird only, Recipe R2 also
     * mirrors the eye centre into P0.cx/cy so the body-first 0x40E236B0
     * 28x16 AF grid follows the eye; P0.w/h/score/flag/aux are untouched.
     *
     * P0-only source: Recipe R1 promotes a synthetic P3 head descriptor
     * (cx,cy,w,h,score,flag=0,aux=0) plus the rec+0x1C score mirror; Recipe
     * R2 shifts P0.cx/cy.  P0.w/h/score/flag/aux are untouched.
     *
     * Never touch rec+0x08/0x0C/0x10/0x14/0x18/0x04, P1/P2/P4/P5, rec4..6,
     * the AUX descriptor, the 0x7FFF sentinel or the tail. */
    if (cur_src == Z8P_AF_SRC_P3) {
        for (i = 0u; i < 4u; i++) {
            uint8_t *rec = r + 0x10u + (uint64_t)i * 0x100u;
            if (af32(rec + 0x14u) != 1u) continue;
            if (af16(rec + 0x64u) != cur_w ||
                af16(rec + 0x66u) != cur_h) continue;
            afs16(rec + 0x60u, (uint32_t)tx);
            afs16(rec + 0x62u, (uint32_t)ty);
            written += 4u;
            if (p0_small != 0u) {
                uint32_t p0cx = af16(rec + 0x24u);
                uint32_t p0cy = af16(rec + 0x26u);
                uint32_t p0w = af16(rec + 0x28u);
                uint32_t p0h = af16(rec + 0x2Au);
                uint32_t ax = (tx >= (int32_t)p0cx) ?
                    (uint32_t)(tx - (int32_t)p0cx) :
                    (uint32_t)((int32_t)p0cx - tx);
                uint32_t ay = (ty >= (int32_t)p0cy) ?
                    (uint32_t)(ty - (int32_t)p0cy) :
                    (uint32_t)((int32_t)p0cy - ty);
                if (p0w >= Z8P_AF_P0_MIN && p0w <= Z8P_AF_P0_MAX_W &&
                    p0h >= Z8P_AF_P0_MIN && p0h <= Z8P_AF_P0_MAX_H &&
                    ax <= (p0w * Z8P_AF_R2_PCT) / 100u &&
                    ay <= (p0h * Z8P_AF_R2_PCT) / 100u) {
                    afs16(rec + 0x24u, (uint32_t)tx);
                    afs16(rec + 0x26u, (uint32_t)ty);
                    written += 4u;
                    applied_flags |= Z8P_AF_FLAG_R2_P0;
                }
            }
        }
    } else {
        uint32_t r2 = (p0_small != 0u) ? 1u : 0u;
        uint32_t hi, v;

        if (r2 != 0u) {
            /* Stage 6D-a3 small P0: syn_w = clamp(round(0.45*w), 48,
             * 0.65*w); when 0.65*w < 48 the whole box is already narrower
             * than the floor, so the safe value is w itself (w >= 48 by the
             * activation gate). */
            hi = (cur_w * 65u) / 100u;
            if (hi < Z8P_AF_P0_MIN) {
                syn_w = cur_w;
            } else {
                v = (cur_w * 45u + 50u) / 100u;
                if (v < Z8P_AF_P0_MIN) v = Z8P_AF_P0_MIN;
                if (v > hi) v = hi;
                syn_w = v;
            }
            /* syn_h = clamp(round(0.50*h), 48, 0.65*h), same floor guard. */
            hi = (cur_h * 65u) / 100u;
            if (hi < Z8P_AF_P0_MIN) {
                syn_h = cur_h;
            } else {
                v = (cur_h * 50u + 50u) / 100u;
                if (v < Z8P_AF_P0_MIN) v = Z8P_AF_P0_MIN;
                if (v > hi) v = hi;
                syn_h = v;
            }
        } else {
            /* R14 large-bird P0: a tight 12%/14% eye-sized synthetic P3
             * clamped to 96..360.  The huge P0 body box is never shifted. */
            syn_w = (cur_w * 12u + 50u) / 100u;
            if (syn_w < Z8P_AF_SYN_LARGE_MIN) syn_w = Z8P_AF_SYN_LARGE_MIN;
            if (syn_w > Z8P_AF_SYN_LARGE_MAX) syn_w = Z8P_AF_SYN_LARGE_MAX;
            syn_h = (cur_h * 14u + 50u) / 100u;
            if (syn_h < Z8P_AF_SYN_LARGE_MIN) syn_h = Z8P_AF_SYN_LARGE_MIN;
            if (syn_h > Z8P_AF_SYN_LARGE_MAX) syn_h = Z8P_AF_SYN_LARGE_MAX;
        }
        syn_score = (cur_score > 1000u) ? 1000u :
                    ((cur_score == 0u) ? 1u : cur_score);

        for (i = 0u; i < 4u; i++) {
            uint8_t *rec = r + 0x10u + (uint64_t)i * 0x100u;
            if (af32(rec + 0x14u) != 1u) continue;
            if (af16(rec + 0x28u) != cur_w ||
                af16(rec + 0x2Au) != cur_h) continue;
            /* Recipe R1: 20 B/record (P3 descriptor 0x60..0x6F + score). */
            afs16(rec + 0x60u, (uint32_t)tx);
            afs16(rec + 0x62u, (uint32_t)ty);
            afs16(rec + 0x64u, syn_w);
            afs16(rec + 0x66u, syn_h);
            afs16(rec + 0x68u, syn_score);
            afs16(rec + 0x6Au, 0u);
            afs32(rec + 0x6Cu, 0u);
            afs32(rec + 0x1Cu, syn_score);
            written += 20u;
            applied_flags |= Z8P_AF_FLAG_R1_PROMOTE;
            if (r2 != 0u) {
                /* Recipe R2: 4 B/record, small-P0 centre mirror only. */
                afs16(rec + 0x24u, (uint32_t)tx);
                afs16(rec + 0x26u, (uint32_t)ty);
                written += 4u;
                applied_flags |= Z8P_AF_FLAG_R2_P0;
            }
        }
    }
    if (written == 0u) {
        c->af.pass_through++;
        af_pending_store(c, 0u, 0u, cur_cx, cur_cy, cur_cx, cur_cy,
                         cur_w, cur_h, ff.bird_logit, ff.vis_logit,
                         c->af.last_infer_us, cur_seq, cv);
        return 0;
    }
    af_dmb();
    c->af.applied_frames++;
    {
        uint32_t shift = (uint32_t)(dx_use < 0 ? -dx_use : dx_use);
        uint32_t shifty = (uint32_t)(dy_use < 0 ? -dy_use : dy_use);
        if (shifty > shift) shift = shifty;
        if (shift > c->af.max_shift_px) c->af.max_shift_px = shift;
    }
    af_pending_store(c, 1u, applied_flags, cur_cx, cur_cy,
                     (uint32_t)tx, (uint32_t)ty, cur_w, cur_h,
                     ff.bird_logit, ff.vis_logit, c->af.last_infer_us,
                     cur_seq, cv);
    return 1;
}
