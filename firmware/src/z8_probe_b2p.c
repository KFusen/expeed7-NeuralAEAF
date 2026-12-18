/*
 * Phase R8 (04.52.r8): read-only People + live Bird multi-record probe
 * (Z8BR_B2P.BIN), container version 6.  R8 adds the upstream 26-slot
 * `cand26` multi-bird rescue and the 0-ms user-override gate; the R7
 * adaptive PDAF feature set (table[09] 56/72/96, 12/16 deadband, 12x16
 * LiveView Y sampler, 300 ms hold hysteresis, instant defocus widen, 3-core
 * Slim + VetoNet) is unchanged.
 *
 * The taps never write to any Nikon buffer.  Every dereference goes through
 * z8p_b2_ptr_ok(); the only stores in this module target the probe's own
 * control page or its two heap_alloc() images.
 *
 * Phase R4 implements the four root causes measured by Real Z8 Run #15
 * (`real_z8_capture_15_r3`: reid_locks == reid_releases == 14, hist_valid 0,
 * reid_coast 5):
 *   FIX #1  500 ms D[2] hysteresis: one b2_af_active()==0 frame no longer
 *           releases the lock;
 *   FIX #2  active coast overwrite of rec[0..3] from a saved 0x100 prototype,
 *           so Nikon cannot jump the viewfinder to another bird;
 *   FIX #3  the CPU1 histogram worker is called unconditionally, its crop
 *           origin is clamped to 928/616 and every candidate is compared
 *           against the locked bird's own proto_hist[24];
 *   FIX #4  read-only inspection of the upstream 26-slot candidate array
 *           ([orig_sp + 0x78]) with up to eight 0x50-byte active snapshots.
 */
#include <stdint.h>
#include <stddef.h>

#include "z8_probe.h"
#include "z8_probe_crop.h"
#include "z8_probe_b2p.h"
#include "z8_probe_r20.h"
#include "z8_probe_np2k.h"
#include "z8ai_infer.h"

extern int z8ai_infer_guarded(const uint8_t *model, size_t model_len,
                              const uint8_t *rgb_u8, int32_t *out_int32_q12,
                              uint8_t *scratch, size_t scratch_len,
                              z8ai_trace_t *trace, uint32_t flags);
extern const unsigned char z8_probe_land5_blob[];

#ifdef Z8_PROBE_HOST_TEST
extern uint8_t z8p_test_control[];
#define Z8P_B2P_CONTROL ((z8p_control_t *)z8p_test_control)
#else
#define Z8P_B2P_CONTROL ((z8p_control_t *)(uintptr_t)Z8P_CONTROL_VA)
#endif

/* ------------------------------------------------------------------ */
/* Freestanding byte helpers (no libc, no writable statics)            */
/* ------------------------------------------------------------------ */
static uint32_t b2_load32(const void *p)
{
    const volatile uint8_t *b = (const volatile uint8_t *)p;
    return (uint32_t)b[0] | ((uint32_t)b[1] << 8) |
           ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
}

static uint16_t b2_load16(const void *p)
{
    const volatile uint8_t *b = (const volatile uint8_t *)p;
    return (uint16_t)((uint16_t)b[0] | ((uint16_t)b[1] << 8));
}

static uint64_t b2_load64(const void *p)
{
    uint64_t lo = (uint64_t)b2_load32(p);
    uint64_t hi = (uint64_t)b2_load32((const uint8_t *)p + 4);
    return lo | (hi << 32);
}

static void b2_put16(void *p, uint16_t v)
{
    uint8_t *b = (uint8_t *)p;
    b[0] = (uint8_t)(v & 0xFFu);
    b[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static void b2_put32(void *p, uint32_t v)
{
    uint8_t *b = (uint8_t *)p;
    b[0] = (uint8_t)(v & 0xFFu);
    b[1] = (uint8_t)((v >> 8) & 0xFFu);
    b[2] = (uint8_t)((v >> 16) & 0xFFu);
    b[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static void b2_put64(void *p, uint64_t v)
{
    b2_put32(p, (uint32_t)(v & 0xFFFFFFFFull));
    b2_put32((uint8_t *)p + 4, (uint32_t)(v >> 32));
}

#if Z8P_CARD_LOGS_ENABLED
static uint32_t b2_g32(const uint8_t *p, uint32_t off)
{
    return (uint32_t)p[off] |
           ((uint32_t)p[off + 1u] << 8) |
           ((uint32_t)p[off + 2u] << 16) |
           ((uint32_t)p[off + 3u] << 24);
}
#endif

/* 04.64.00 first-cave reclaim: the capture images (B2P candidate ring and
 * the land5 record ring) exist only to be serialized by the card writers.
 * With Z8P_CARD_LOGS_ENABLED == 0 they are dead weight in the firmware; the
 * host / Part B harnesses keep them so every inherited check still runs. */
#if Z8P_CARD_LOGS_ENABLED || defined(Z8_PROBE_HOST_TEST) || \
    defined(Z8_PROBE_PARTB_TEST)
#define Z8P_KEEP_CAPTURE 1
#else
#define Z8P_KEEP_CAPTURE 0
#endif

static void b2_zero(void *d, uint32_t n)
{
    uint8_t *p = (uint8_t *)d;
    while (n-- != 0u) *p++ = 0u;
}

static void b2_copy(void *d, const void *s, uint32_t n)
{
    uint8_t *dp = (uint8_t *)d;
    const uint8_t *sp = (const uint8_t *)s;
    while (n-- != 0u) *dp++ = *sp++;
}

static uint32_t b2_popcount(uint32_t v)
{
    uint32_t n = 0u;
    while (v != 0u) {
        n += (v & 1u);
        v >>= 1;
    }
    return n;
}

static void b2_dmb(void)
{
#ifdef Z8_PROBE_HOST_TEST
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
#else
    __asm__ volatile("dmb ish" ::: "memory");
#endif
}

static uint64_t b2_ms_ticks(const z8p_control_t *c, uint32_t ms)
{
    uint64_t f = c->cntfrq ? c->cntfrq : 62500000ull;
    return (f / 1000ull) * (uint64_t)ms;
}

static uint32_t b2_tick_ms(const z8p_control_t *c, uint64_t cv)
{
    uint64_t f = c->cntfrq ? c->cntfrq : 62500000ull;
    if (f == 0ull) f = 62500000ull;
    return (uint32_t)((cv * 1000ull) / f);
}

static uint8_t b2_load8(const void *p)
{
    return *(const volatile uint8_t *)p;
}

static int32_t b2_clamp32(int32_t v, int32_t lo, int32_t hi)
{
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

/* One Nikon record part descriptor: cx,cy,w,h,score,flag at rec+0x24+0x14*i
 * (the descriptor base is rec+0x20; +4 is cx). */
static int b2_part_box(const uint8_t *rec, uint32_t slot,
                       uint32_t *cx, uint32_t *cy, uint32_t *w, uint32_t *h,
                       uint32_t *score)
{
    const uint8_t *d;
    if (slot > 5u) return 0;
    d = rec + 0x24u + 0x14u * slot;
    *cx = b2_load16(d + 0x00u);
    *cy = b2_load16(d + 0x02u);
    *w = b2_load16(d + 0x04u);
    *h = b2_load16(d + 0x06u);
    if (score != 0) *score = b2_load16(d + 0x08u);
    return (b2_load16(d + 0x0Au) == 0u && *w != 0u && *h != 0u) ? 1 : 0;
}

/* 04.64.00 Fix #3: People-only part descriptor reader.
 *
 * The real Z8 `Z8BRB2P6` captures (3a6ec1c4.bin s=4, s=6) proved two
 * distinct Nikon encodings that the original flag==0-only reader rejected:
 *   - tree-occluded body-only: P0 flag==1 (inactive), P1 body flag==0 with
 *     P1.score == 806 while rec+0x1C == 1;
 *   - P4 active: P0 and P1 both carry flag==512 (0x200, valid secondary
 *     box) while flag==1 is empty/inactive.
 * Bird and every non-People class keep the exact b2_part_box() predicate
 * (flag == 0 only) so there is zero Bird regression. */
static int b2_part_box_ppl(const uint8_t *rec, uint32_t slot,
                           uint32_t *cx, uint32_t *cy, uint32_t *w,
                           uint32_t *h, uint32_t *score)
{
    const uint8_t *d;
    uint32_t flag;
    if (slot > 5u) return 0;
    d = rec + 0x24u + 0x14u * slot;
    *cx = b2_load16(d + 0x00u);
    *cy = b2_load16(d + 0x02u);
    *w = b2_load16(d + 0x04u);
    *h = b2_load16(d + 0x06u);
    if (score != 0) *score = b2_load16(d + 0x08u);
    flag = b2_load16(d + 0x0Au);
    return ((flag == 0u || flag == 512u) && *w != 0u && *h != 0u) ? 1 : 0;
}

/* People/SYNTH anchor selection: 04.64.00 BUG #3 real-Z8 slot semantics.
 * For People (cls == 1) the captures prove P0 = head/face (384..1158 px, the
 * exact crop land5 was trained on), P1 = body/torso (984..3282 px, the
 * tree-occlusion fallback) and P3/P4 = eye boxes (66..276 px).  Cropping a
 * zoomed single-eye P3 as the face input therefore starves land5, so the
 * order is P0 -> P1 -> P3.  `*slot_out` receives the accepted slot so the
 * caller can derive ew and the anchor-part confidence gate. */
static int b2_ppl_anchor(const uint8_t *rec, uint32_t *cx, uint32_t *cy,
                         uint32_t *w, uint32_t *h, uint32_t *score,
                         uint32_t *slot_out)
{
    static const uint8_t order[3] = {0u, 1u, 3u};
    uint32_t i;
    for (i = 0u; i < 3u; i++) {
        uint32_t sc = 0u;
        if (b2_part_box_ppl(rec, order[i], cx, cy, w, h, &sc) != 0) {
            if (score != 0) *score = sc;
            if (slot_out != 0) *slot_out = order[i];
            return 1;
        }
    }
    return 0;
}

/* ------------------------------------------------------------------ */
/* Phase R20 Feature 1: all-subject live visual sync                   */
/* ------------------------------------------------------------------ */
/* Map a full-sensor 8256x5504 (or 8280x5520) centre to the 1024x680
 * LiveView grid with pure integer multiply-shift (zero division):
 *   px = (cx * 127 + 512) >> 10   (127/1024 = 0.12402 vs 1024/8256)
 *   py = (cy * 253 + 1024) >> 11  (253/2048 = 0.12354 vs 680/5504)
 * Both ratios stay within one preview pixel across the whole frame. */
static void b2_preview_shift(uint32_t cx, uint32_t cy,
                             uint32_t *px, uint32_t *py)
{
    z8p_r20_map_preview(cx, cy, px, py);
}

/* rec0 when it is a real non-background subject, else the first valid
 * record in rec1..rec6.  class 6 and valid == 0 are never subjects. */
static const uint8_t *b2_first_subject_rec(const uint8_t *result)
{
    const uint8_t *rec = result + 0x10u;
    uint32_t i;

    if (b2_load32(rec + 0x18u) != 0u && b2_load32(rec + 0x14u) != 6u) {
        return rec;
    }
    for (i = 1u; i <= 6u; i++) {
        const uint8_t *r = result + 0x10u + (uint64_t)i * 0x100u;
        if (b2_load32(r + 0x18u) != 0u && b2_load32(r + 0x14u) != 6u) {
            return r;
        }
    }
    return 0;
}

/* Publish the best active Nikon box for EVERY subject class (People, Animal,
 * Bird, Vehicle, Airplane).  P4 eye wins, then P0 head/body, then P3.  The
 * live rec.class is carried in c->r19.vis.vis_class so the Gear-2 ceiling can
 * be class-gated; a car/airplane therefore feeds Hook #7 immediately and can
 * never leave a stale bird coordinate behind.
 *
 * This is the public Hook #1 mode-2 entry AND the Hook #5 non-Bird entry.
 * It performs the pointer predicate once and has zero division. */
void z8p_b2_vis_any(const uint8_t *result)
{
    z8p_control_t *c = Z8P_B2P_CONTROL;
    const uint8_t *rec;
    uint32_t cx = 0u, cy = 0u, w = 0u, h = 0u;
    uint32_t cls, px, py;
    static const uint8_t order_bird[3] = {4u, 0u, 3u};
    static const uint8_t order_people[4] = {4u, 3u, 0u, 1u};
    const uint8_t *order;
    uint32_t i, n, got = 0u;

    if (result == 0 || c->magic != Z8P_B2P_CTL_MAGIC) return;
    if (!z8p_b2_ptr_ok(c, (uint64_t)(uintptr_t)result, 0x110u)) return;
    rec = b2_first_subject_rec(result);
    if (rec == 0) return;
    cls = b2_load32(rec + 0x14u);
    /* 04.64.00 Fix #3: People (class 1) prefer the synthesized/refined P4
     * eye over P3 over P0 over P1 (body/torso, tree-occluded proof), and
     * accept Nikon's flag==512 valid-secondary encoding.  Every other class
     * keeps the exact 04.56.00 P4 -> P0 -> P3 order and the flag==0-only
     * reader, so Bird stays bit-identical. */
    order = (cls == 1u) ? order_people : order_bird;
    n = (cls == 1u) ? 4u : 3u;
    for (i = 0u; i < n; i++) {
        int ok = (cls == 1u)
                     ? b2_part_box_ppl(rec, order[i], &cx, &cy, &w, &h, 0)
                     : b2_part_box(rec, order[i], &cx, &cy, &w, &h, 0);
        if (ok != 0) {
            got = 1u;
            break;
        }
    }
    if (got == 0u) return;
    if (cls > 5u) cls = 0u;
    b2_preview_shift(cx, cy, &px, &py);
    z8p_r20_vis_box(c, px, py, cls);
}

/* P3 head/AF box first, then the proven P0 small-body fallback. */
static int b2_target_box(const uint8_t *rec, uint32_t *cx, uint32_t *cy,
                         uint32_t *w, uint32_t *h, uint32_t *slot_out)
{
    if (b2_part_box(rec, 3u, cx, cy, w, h, 0) != 0) {
        if (slot_out != 0) *slot_out = 3u;
        return 1;
    }
    if (b2_part_box(rec, 0u, cx, cy, w, h, 0) != 0) {
        if (slot_out != 0) *slot_out = 0u;
        return 1;
    }
    return 0;
}

static uint64_t b2_box_key(uint32_t cx, uint32_t cy, uint32_t w, uint32_t h)
{
    return (uint64_t)(uint16_t)cx | ((uint64_t)(uint16_t)cy << 16) |
           ((uint64_t)(uint16_t)w << 32) | ((uint64_t)(uint16_t)h << 48);
}

static int b2_record_eligible(const uint8_t *rec, uint32_t header_seq,
                              uint32_t *cx, uint32_t *cy, uint32_t *w,
                              uint32_t *h, uint32_t *score, uint32_t *part_out)
{
    uint32_t cls = b2_load32(rec + 0x14u);
    uint32_t valid = b2_load32(rec + 0x18u);
    uint32_t type = b2_load32(rec + 0x10u);
    uint32_t slot = 0u;

    if (cls != 1u || valid == 0u || (type != 2u && type != 7u)) return 0;
    if (b2_load32(rec + 0x00u) != header_seq) return 0;
    if (b2_target_box(rec, cx, cy, w, h, &slot) == 0) return 0;
    if (part_out != 0) *part_out = slot;
    *score = b2_load32(rec + 0x1Cu);
    return 1;
}

/* ------------------------------------------------------------------ */
/* 24-bin integer NV12 histogram                                       */
/* ------------------------------------------------------------------ */
/* BT.601 integer luma/chroma, 8 Y bins, a 4x4 joint Cb/Cr grid and an
 * integer ellipse mask.  The ROI is sub-sampled to at most 8192 pixels so
 * the maximum cost stays below the 0.1 ms CPU1 budget.  All arithmetic is
 * integer; no SIMD or FP instruction is emitted (the object is built with
 * -mgeneral-regs-only). */
uint32_t z8p_b2_hist24_nv12(const uint8_t *y, const uint8_t *uv,
                            uint32_t stride, uint32_t src_w, uint32_t src_h,
                            uint32_t cx, uint32_t cy, uint32_t w, uint32_t h,
                            uint16_t out[24])
{
    uint32_t i, x0, y0, x1, y1, rx, ry, step, area, total = 0u;
    int32_t cnt[24];

    if (out == 0 || y == 0 || uv == 0 || stride == 0u ||
        stride < src_w || src_w < 2u ||
        src_h < 2u || w < 4u || h < 4u) {
        return 0u;
    }
    for (i = 0u; i < 24u; i++) { cnt[i] = 0; out[i] = 0u; }
    rx = w / 2u;
    ry = h / 2u;
    if (rx == 0u) rx = 1u;
    if (ry == 0u) ry = 1u;
    x0 = (cx > w / 2u) ? cx - w / 2u : 0u;
    y0 = (cy > h / 2u) ? cy - h / 2u : 0u;
    x1 = cx + w / 2u;
    y1 = cy + h / 2u;
    if (x1 >= src_w) x1 = src_w - 1u;
    if (y1 >= src_h) y1 = src_h - 1u;
    if (x0 >= x1 || y0 >= y1) return 0u;
    area = (x1 - x0 + 1u) * (y1 - y0 + 1u);
    step = 1u + area / 8192u;
    for (i = 0u; i < 8u; i++) (void)i;

    {
        uint32_t yy;
        for (yy = y0; yy <= y1; yy += step) {
            uint32_t xx;
            int32_t dy = (int32_t)yy - (int32_t)cy;
            for (xx = x0; xx <= x1; xx += step) {
                int32_t dx = (int32_t)xx - (int32_t)cx;
                int32_t nx = (dx * 256) / (int32_t)rx;
                int32_t ny = (dy * 256) / (int32_t)ry;
                uint32_t yv, ub, vb, idx;
                if (nx * nx + ny * ny > 65536) continue;
                yv = b2_load8(y + (uint64_t)yy * stride + xx);
                ub = b2_load8(uv + (uint64_t)(yy / 2u) * stride +
                              (xx & ~1u));
                vb = b2_load8(uv + (uint64_t)(yy / 2u) * stride +
                              (xx & ~1u) + 1u);
                /* 8 pure-luma bins (0..7): the Y channel really takes part
                 * in the joint descriptor instead of being overwritten. */
                idx = yv >> 5;
                cnt[idx]++;
                total++;
                /* 4x4 Cb/Cr grid (8..23): fold U and V each into four
                 * 64-code bands.  Every masked pixel contributes one luma
                 * and one joint-chroma vote, hence total == 2 * samples. */
                idx = 8u + 4u * (ub >> 6) + (vb >> 6);
                cnt[idx]++;
                total++;
            }
        }
    }
    if (total == 0u) return 0u;
    /* Normalize all 24 bins so the complete histogram sums to exactly 256:
     * floor each bin, then hand the <24 leftover units to the largest
     * fractional remainders (lowest index wins ties). */
    {
        uint32_t sum = 0u, rem[24];
        for (i = 0u; i < 24u; i++) {
            uint32_t num = (uint32_t)cnt[i] * 256u;
            out[i] = (uint16_t)(num / total);
            rem[i] = num % total;
            sum += out[i];
        }
        while (sum < 256u) {
            uint32_t best = 0u;
            for (i = 1u; i < 24u; i++) {
                if (rem[i] > rem[best]) best = i;
            }
            out[best]++;
            rem[best] = 0u;
            sum++;
        }
    }
    return total;
}

#ifndef Z8P_PARTB_NO_REID
static uint32_t b2_hist_l1(const uint16_t *a, const uint16_t *b)
{
    uint32_t i, sum = 0u;
    for (i = 0u; i < 24u; i++) {
        sum += (a[i] > b[i]) ? (uint32_t)(a[i] - b[i])
                             : (uint32_t)(b[i] - a[i]);
    }
    return sum;
}

/* ------------------------------------------------------------------ */
/* Hook #6 consumer P3 telemetry (Rule 11)                             */
/* ------------------------------------------------------------------ */
/* 0x40E236B0 receives the consumer context pointer from [af_ctx+0x88]
 * (marked x20 in its body) and reads the P3 width at +0x80.  The six u16
 * words at +0x7C are therefore the live consumer P3 descriptor
 * {cx,cy,w,h,score,flag}. */
static void b2_sample_p3(z8p_control_t *c, uint16_t out[6], uint64_t *ptr_out)
{
#if !Z8P_KEEP_CAPTURE
    uint32_t i0;
    for (i0 = 0u; i0 < 6u; i0++) out[i0] = 0u;
    *ptr_out = 0ull;
    (void)c;
#else
    const uint8_t *af;
    uint64_t ptr = 0ull;
    uint32_t i;

    for (i = 0u; i < 6u; i++) out[i] = 0u;
    *ptr_out = 0ull;
    if (!z8p_b2_ptr_ok(c, c->b2p.af_ctx_va + 0x88u, 8u)) return;
    af = (const uint8_t *)(uintptr_t)c->b2p.af_ctx_va;
    ptr = (uint64_t)b2_load32(af + 0x88u) |
          ((uint64_t)b2_load32(af + 0x8Cu) << 32);
    *ptr_out = ptr;
    if (!z8p_b2_ptr_ok(c, ptr + 0x7Cu, 0x10u)) return;
    for (i = 0u; i < 6u; i++) {
        out[i] = b2_load16((const void *)(uintptr_t)(ptr + 0x7Cu + 2u * i));
    }
#endif
}

static int b2_af_active(z8p_control_t *c)
{
    if (!z8p_b2_ptr_ok(c, c->b2p.d2_va + 0x44u, 4u)) return 0;
    return b2_load8((const void *)(uintptr_t)(c->b2p.d2_va + 0x44u)) != 0u;
}

/* ------------------------------------------------------------------ */
/* Whole-0x100 safe swap and alias repair                              */
/* ------------------------------------------------------------------ */
static int b2_swap_rule(const uint8_t *rec0, const uint8_t *rec,
                        uint32_t header_seq)
{
    if (b2_load32(rec + 0x00u) != header_seq) return 0;
    if (b2_load32(rec + 0x14u) != 1u) return 0;
    if (b2_load32(rec + 0x18u) == 0u) return 0;
    if (b2_load32(rec + 0x10u) != 2u &&
        b2_load32(rec + 0x10u) != 7u) return 0;
    if (b2_load32(rec0 + 0x14u) != 1u) return 0;
    if (b2_load32(rec0 + 0x18u) == 0u) return 0;
    if (b2_load32(rec0 + 0x10u) != 2u) return 0;
    return 1;
}

static void b2_swap_repair(uint8_t *rec0, uint8_t *reck, uint32_t header_seq)
{
    uint32_t i;

    for (i = 0u; i < 0x100u; i++) {
        uint8_t t = rec0[i];
        rec0[i] = reck[i];
        reck[i] = t;
    }
    b2_put32(rec0 + 0x10u, 2u);
    b2_put32(reck + 0x10u, 7u);
    /* Rules 3/5: keep the new bird's real score/seq/class/valid and repair
     * every class-1 alias in rec[1..3] from the new primary.  rec[4..6] and
     * the header/summary words are never touched. */
    b2_put32(rec0 + 0x00u, header_seq);
    b2_put32(rec0 + 0x14u, 1u);
    /* 04.53.01 P0: never stamp valid=1 on a zero-area box. */
    {
        uint32_t w = b2_load16(rec0 + 0x64u);
        uint32_t h = b2_load16(rec0 + 0x66u);
        if (w == 0u || h == 0u) {
            w = b2_load16(rec0 + 0x28u);
            h = b2_load16(rec0 + 0x2Au);
        }
        b2_put32(rec0 + 0x18u, (w != 0u && h != 0u) ? 1u : 0u);
    }
    for (i = 1u; i <= Z8P_R3_SWAP_MAX_K; i++) {
        uint8_t *alias = rec0 + (uint64_t)i * Z8P_B2P_BIRD_REC_BYTES;
        b2_copy(alias, rec0, Z8P_B2P_BIRD_REC_BYTES);
        b2_put32(alias + 0x10u, 7u);
    }
}

/* 04.53.01 P0 dedicated test hooks (host only). */
#ifdef Z8_PROBE_HOST_TEST
void z8p_b2_swap_repair_test(uint8_t *rec0, uint8_t *reck,
                             uint32_t header_seq)
{
    b2_swap_repair(rec0, reck, header_seq);
}
#endif
#endif /* Z8P_PARTB_NO_REID */

/* ------------------------------------------------------------------ */
/* Non-blocking lock                                                   */
/* ------------------------------------------------------------------ */
int z8p_b2_try_lock(struct z8p_control *c)
{
    /* 04.53.01 P0: owner tag = (epoch << 1) | 1.  An old-generation task can
     * never clear the new generation's lock. */
    uint32_t owner = (c->r16.epoch << 1) | 1u;
#if defined(__aarch64__) && !defined(Z8_PROBE_HOST_TEST)
    uint32_t old, fail;
    __asm__ volatile("ldaxr %w0, [%1]"
                     : "=&r"(old)
                     : "r"(&c->b2p.lock)
                     : "memory");
    if (old != 0u) {
        __asm__ volatile("clrex" ::: "memory");
        return 0;
    }
    __asm__ volatile("stxr %w0, %w1, [%2]"
                     : "=&r"(fail)
                     : "r"(owner), "r"(&c->b2p.lock)
                     : "memory");
    if (fail != 0u) return 0;
    return 1;
#else
    {
        uint32_t expect = 0u;
        return __atomic_compare_exchange_n(&c->b2p.lock, &expect, owner, 0,
                                           __ATOMIC_ACQ_REL,
                                           __ATOMIC_ACQUIRE) ? 1 : 0;
    }
#endif
}

void z8p_b2_unlock_owner(struct z8p_control *c, uint32_t owner)
{
    if (c == 0 || owner == 0u) return;
#if defined(__aarch64__) && !defined(Z8_PROBE_HOST_TEST)
    uint32_t cur, fail;
    for (;;) {
        __asm__ volatile("ldaxr %w0, [%1]"
                         : "=&r"(cur)
                         : "r"(&c->b2p.lock)
                         : "memory");
        if (cur != owner) {
            __asm__ volatile("clrex" ::: "memory");
            return;
        }
        __asm__ volatile("stxr %w0, wzr, [%1]"
                         : "=&r"(fail)
                         : "r"(&c->b2p.lock)
                         : "memory");
        if (fail == 0u) return;
    }
#else
    if (__atomic_load_n(&c->b2p.lock, __ATOMIC_ACQUIRE) == owner) {
        __atomic_store_n(&c->b2p.lock, 0u, __ATOMIC_RELEASE);
    }
#endif
}

void z8p_b2_unlock(struct z8p_control *c)
{
    if (c == 0) return;
    z8p_b2_unlock_owner(c, (c->r16.epoch << 1) | 1u);
}

/* ------------------------------------------------------------------ */
/* Pointer predicate                                                   */
/* ------------------------------------------------------------------ */
int z8p_b2_ptr_ok(struct z8p_control *c, uint64_t ptr, uint32_t len)
{
    if (c == 0) return 0;
    if (len < 4u) len = 4u;
    if ((ptr & 3ull) != 0ull || ((uint64_t)len & 3ull) != 0ull) return 0;
    /* Phase R6: either Nikon aperture (0xA..0xB and the Run #17 real-camera
     * 0xE..0xF window) is accepted with the same bounds arithmetic. */
    if (Z8P_B2P_PTR_IN_WINDOW(ptr, len)) {
        return 1;
    }
    if (c->b2p.mock_span != 0u) {
        uint64_t lo = c->b2p.mock_base;
        uint64_t hi = lo + (uint64_t)c->b2p.mock_span;
        if (ptr >= lo && ptr < hi && ptr + (uint64_t)len >= ptr &&
            ptr + (uint64_t)len <= hi) {
            return 1;
        }
    }
    return 0;
}

/* ------------------------------------------------------------------ */
/* People capture                                                      */
/* ------------------------------------------------------------------ */
/* Run #13 fix: Nikon writes flag = 1 on empty P0..P4 slots (w=0, h=0).
 * The stock "any byte != 0" test therefore produced mask 0x3F on every idle
 * background frame.  A slot is active only with a real box and flag 0. */
static uint32_t b2_part_mask(const uint8_t *result)
{
    const uint8_t *rec = result + 0x10u;
    uint32_t mask = 0u, i;

    for (i = 0u; i < 6u; i++) {
        const uint8_t *d = rec + 0x20u + 0x14u * i;
        uint16_t w = b2_load16(d + 0x08u);
        uint16_t h = b2_load16(d + 0x0Au);
        uint16_t flag = b2_load16(d + 0x0Eu);
        if (w != 0u && h != 0u && flag == 0u) mask |= (1u << i);
    }
    return mask;
}

/* The exact Run #13 idle background placeholder: class 6, valid 0, type 7. */
static int b2_is_idle_bg(const uint8_t *result)
{
    const uint8_t *rec = result + 0x10u;
    return (b2_load32(rec + 0x14u) == 6u &&
            b2_load32(rec + 0x18u) == 0u &&
            b2_load32(rec + 0x10u) == 7u) ? 1 : 0;
}

static uint32_t b2_stored_popcount(const z8p_control_t *c, uint32_t slot)
{
    uint64_t off = (uint64_t)Z8P_B2P_PEOPLE_OFF +
                   (uint64_t)slot * Z8P_B2P_PEOPLE_REC + Z8P_B2P_P_PART_MASK;
    const uint8_t *p = (const uint8_t *)(uintptr_t)(c->b2p.cap_ptr + off);
    return b2_popcount(b2_load32(p));
}

static uint32_t b2_lowest_slot(const z8p_control_t *c, uint32_t lo,
                               uint32_t hi, uint32_t *pc_out)
{
    uint32_t i, best = lo, best_pc = b2_stored_popcount(c, lo);
    for (i = lo + 1u; i < hi; i++) {
        uint32_t pc = b2_stored_popcount(c, i);
        if (pc < best_pc) {
            best = i;
            best_pc = pc;
        }
    }
    *pc_out = best_pc;
    return best;
}

#if Z8P_CARD_LOGS_ENABLED
static int b2_capture_people(z8p_control_t *c, const uint8_t *result,
                             const uint8_t *af_state, uint32_t mode,
                             uint32_t mask)
{
    z8p_b2_state_t *st = &c->b2p;
    const uint8_t *rec;
    uint8_t *dst;
    uint64_t cv, gap;
    uint32_t slot = 0xFFFFFFFFu, gap_ms = 0u, pc, i, region = 0u;
    uint32_t count, valid, af_status = 0xFFFFFFFFu, af_valid = 0u;
    uint32_t is_valid_frame;

    if (st->ready == 0u) return 0;
    if (mode == 2u) return 0;               /* Bird is never a People slot */
    if (!z8p_b2_ptr_ok(c, (uint64_t)(uintptr_t)result, 0x110u)) return 0;
    if (!z8p_b2_try_lock(c)) return 0;

    cv = z8p_read_cv();
    rec = result + 0x10u;
    count = b2_load32(rec + 0x04u);
    valid = b2_load32(rec + 0x18u);
    pc = b2_popcount(mask);
    is_valid_frame = (valid != 0u || pc >= 1u) ? 1u : 0u;

    if (af_state != 0 &&
        z8p_b2_ptr_ok(c, (uint64_t)(uintptr_t)af_state, 4u)) {
        af_status = b2_load32(af_state);
        af_valid = 1u;
    }

    /* Exact Run #13 reservation policy. */
    if ((st->people_used & 0x1u) == 0u) {
        slot = 0u;
        gap_ms = Z8P_B2P_PEOPLE_BASE_GAP_MS;
        region = 0u;
    } else if ((st->people_used & 0x2u) == 0u) {
        slot = 1u;
        gap_ms = Z8P_B2P_PEOPLE_BASE_GAP_MS;
        region = 0u;
    } else if (pc >= 2u) {
        gap_ms = Z8P_B2P_PEOPLE_GAP_MS;
        region = 2u;
        for (i = Z8P_B2P_PEOPLE_INFO_SLOTS;
             i < Z8P_B2P_PEOPLE_MULTI_SLOTS; i++) {
            if ((st->people_used & (1u << i)) == 0u) {
                slot = i;
                break;
            }
        }
        if (slot == 0xFFFFFFFFu) {
            uint32_t minpc;
            slot = b2_lowest_slot(c, Z8P_B2P_PEOPLE_INFO_SLOTS,
                                  Z8P_B2P_PEOPLE_MULTI_SLOTS, &minpc);
            if (pc <= minpc) slot = 0xFFFFFFFFu;
        }
    } else if (is_valid_frame != 0u) {
        gap_ms = Z8P_B2P_PEOPLE_GAP_MS;
        region = 1u;
        for (i = Z8P_B2P_PEOPLE_BASE_SLOTS;
             i < Z8P_B2P_PEOPLE_INFO_SLOTS; i++) {
            if ((st->people_used & (1u << i)) == 0u) {
                slot = i;
                break;
            }
        }
        if (slot == 0xFFFFFFFFu) {
            uint32_t minpc;
            slot = b2_lowest_slot(c, Z8P_B2P_PEOPLE_BASE_SLOTS,
                                  Z8P_B2P_PEOPLE_INFO_SLOTS, &minpc);
            if (pc <= minpc) slot = 0xFFFFFFFFu;
        }
    }

    if (slot == 0xFFFFFFFFu) {
        z8p_b2_unlock(c);
        return 0;
    }

    gap = b2_ms_ticks(c, gap_ms);
    if (st->last_people_cv != 0ull && cv >= st->last_people_cv &&
        cv - st->last_people_cv < gap) {
        z8p_b2_unlock(c);
        return 0;
    }
    if (cv < st->last_people_cv) {
        /* Local counter reset: restart timing only. */
        st->last_people_cv = 0ull;
    }

    dst = (uint8_t *)(uintptr_t)(st->cap_ptr +
        (uint64_t)Z8P_B2P_PEOPLE_OFF +
        (uint64_t)slot * Z8P_B2P_PEOPLE_REC);
    b2_zero(dst, Z8P_B2P_PEOPLE_REC);
    st->people_seq++;
    b2_put32(dst + Z8P_B2P_P_TICK_MS, b2_tick_ms(c, cv));
    b2_put32(dst + Z8P_B2P_P_MODE, mode);
    b2_put32(dst + Z8P_B2P_P_SEQ, st->people_seq);
    b2_put32(dst + Z8P_B2P_P_PART_MASK, mask);
    b2_put32(dst + Z8P_B2P_P_AF_STATUS, af_status);
    b2_put32(dst + Z8P_B2P_P_AF_VALID, af_valid);
    b2_put64(dst + Z8P_B2P_P_RESULT_VA, (uint64_t)(uintptr_t)result);
    b2_put64(dst + Z8P_B2P_P_AF_VA, (uint64_t)(uintptr_t)af_state);
    b2_put32(dst + Z8P_B2P_P_REC_COUNT, count);
    b2_put32(dst + Z8P_B2P_P_REC_VALID, valid);
    b2_put32(dst + Z8P_B2P_P_REC_CLASS, b2_load32(rec + 0x14u));
    b2_put32(dst + Z8P_B2P_P_REC_TYPE, b2_load32(rec + 0x10u));
    b2_put32(dst + Z8P_B2P_P_REC_SCORE, b2_load32(rec + 0x1Cu));
    b2_put32(dst + Z8P_B2P_P_HEADER_SEQ, b2_load32(result + 0x04u));
    for (i = 0u; i < 0x110u; i++) {
        dst[Z8P_B2P_P_DATA + i] = result[i];
    }
    if ((st->people_used & (1u << slot)) == 0u) {
        st->people_used |= (1u << slot);
        if (st->people_count < Z8P_B2P_PEOPLE_MAX) st->people_count++;
    }
    if (region == 2u) st->people_multi++;
    if (valid != 0u) st->people_valid++;
    st->last_people_cv = cv;
    st->last_snap_cv = cv;
    z8p_b2_unlock(c);
    return 1;
}
#else
/* 04.64.00 release cave-budget trim: the 16-slot People diagnostic ring only
 * existed to feed the compiled-out Z8BR_B2P.BIN serializer.  Keep the live
 * counters (people_count / people_seq) and the idle/mode gating so every
 * inherited counter-based check still sees a monotonic People capture; the
 * bulky slot reservation, result copy and ring formatting are gone. */
static int b2_capture_people(z8p_control_t *c, const uint8_t *result,
                             const uint8_t *af_state, uint32_t mode,
                             uint32_t mask)
{
    (void)result;
    (void)af_state;
    (void)mask;
    if (c == 0 || c->b2p.ready == 0u) return 0;
    if (mode == 2u) return 0;
    c->b2p.people_seq++;
    if (c->b2p.people_count < Z8P_B2P_PEOPLE_MAX) c->b2p.people_count++;
    return 1;
}
#endif

/* For People the crop input is P0 head/face -> P1 body/torso -> P3 eye
 * fallback (04.64.00 BUG #3 real-Z8 slot semantics); every other class keeps
 * the exact P3 -> P0 order.  The R3 latch requires a real >=48x48 box. */
static int b2_face_box(const uint8_t *result, uint32_t ppl,
                       uint32_t *cx, uint32_t *cy,
                       uint32_t *w, uint32_t *h, uint32_t *slot)
{
    const uint8_t *rec = result + 0x10u;
    uint32_t i;
    static const uint8_t order_all[3] = {0u, 1u, 3u};
    static const uint8_t order_std[2] = {3u, 0u};
    const uint8_t *order = (ppl != 0u) ? order_all : order_std;
    uint32_t n = (ppl != 0u) ? 3u : 2u;
    for (i = 0u; i < n; i++) {
        uint32_t c, y, ww, hh;
        int ok = (ppl != 0u)
                     ? b2_part_box_ppl(rec, order[i], &c, &y, &ww, &hh, 0)
                     : b2_part_box(rec, order[i], &c, &y, &ww, &hh, 0);
        if (ok != 0 &&
            ww >= Z8P_R3_PEOPLE_MIN && hh >= Z8P_R3_PEOPLE_MIN) {
            *cx = c; *cy = y; *w = ww; *h = hh; *slot = order[i];
            return 1;
        }
    }
    return 0;
}

/* CPU0 writer, CPU1 reader: one seqlock per subject mode.  This is the only
 * People path that stores to the control page; it never stores to the Nikon
 * result, af_state or any AF/People buffer. */
static int b2_people_snap_latch(z8p_control_t *c, const uint8_t *result,
                                uint32_t mode)
{
    z8p_b2_state_t *st = &c->b2p;
    z8p_b2_people_snap_t *s;
    uint32_t cx, cy, w, h, slot, i, seq, cls;

    if (mode != 0u && mode != 1u) return 0;
    /* 04.64.00 BUG #2: real Z8 People frames are ~85-90% `mode == 1,
     * cls == 1`.  They must use the People slot reader (P0/P1/P3, flag 0 or
     * 512) exactly like mode 0.  `mode == 1, cls == 2` (Full-Area Animal) and
     * every other class keep the flag==0-only std reader. */
    cls = b2_load32(result + 0x10u + 0x14u);
    if (b2_face_box(result, (mode == 0u || cls == 1u) ? 1u : 0u,
                    &cx, &cy, &w, &h, &slot) == 0) return 0;
    s = &st->people_snap[mode];
    seq = s->seq + 1u;
    s->seq = seq;
    b2_dmb();
    s->valid = 0u;
    st->people_gen++;
    s->gen = st->people_gen;
    s->mode = mode;
    s->cv = z8p_read_cv();
    s->face_cx = cx;
    s->face_cy = cy;
    s->face_w = w;
    s->face_h = h;
    s->face_slot = slot;
    for (i = 0u; i < 0x110u; i++) s->result[i] = result[i];
    b2_dmb();
    s->valid = 1u;
    s->seq = seq + 1u;
    b2_dmb();
    return 1;
}

void z8p_b2_people_tap(const uint8_t *result, const uint8_t *af_state)
{
    z8p_control_t *c = Z8P_B2P_CONTROL;
    uint32_t mode, idx, mask;

    if (c->magic != Z8P_B2P_CTL_MAGIC) return;
    /* 04.53.01 P0: a Hook #5 mode tap is conclusive LiveView activity; stamp
     * BEFORE the NULL/invalid-result early returns. */
    z8p_lv_touch(c);
    if (result == 0) return;
    if (!z8p_b2_ptr_ok(c, (uint64_t)(uintptr_t)result, 0x110u)) {
        c->b2p.people_calls++;
        c->b2p.mode_counts[7]++;
        return;
    }
    mode = b2_load32(result);
    c->b2p.people_calls++;
    idx = (mode < 8u) ? mode : 7u;
    c->b2p.mode_counts[idx]++;
    z8p_ppl_people(result, mode);

    /* 04.68 direct People 0x1F fusion.  Runs BEFORE the idle-bg early return
     * so the Case 2 20 fps drop bridge can catch a real background frame;
     * `mode==1, cls==2` Animal/Bird is rejected inside the callee. */
    if (mode == 0u || mode == 1u) {
        if (z8p_np2k_people_fuse(c, (uint8_t *)(uintptr_t)result) == 1) {
            z8p_b2_vis_any(result);
            /* Skip the duplicate publish below only when fusion actually
             * rewrote this same frame. */
            goto np2k_people_fused;
        }
    }

    /* Phase R20 Feature 1: publish the best live box for EVERY subject class
     * before the Bird mode-2 early return. */
    z8p_b2_vis_any(result);
np2k_people_fused:

    /* Mode 2 is the Bird producer; its stock 4-instruction path is owned by
     * the mode trampoline.  Never snapshot or shadow it here. */
    if (mode == 2u) return;

    /* Phase R19: Full-Area Bird-only AF (mode==1, class==2, type==2) never
     * reaches Hook #1; it is delivered here.  Publish it as a mode==1
     * latest_box (only while no fresh Bird mode==2 box owns the slot) and
     * apply the pending CPU1 eye offset on CPU0.  The callee writes only
     * P4.cx/cy (or P0.cx/cy, or P1.cx/cy for highres_body) and contains no
     * inference. */
    if (mode == 1u) {
        int r19_applied =
            z8p_r19_animal_cpu0(c, (uint8_t *)(uintptr_t)result);
        uint32_t rcls = b2_load32(result + 0x10u + 0x14u);
        if (r19_applied == 0 && rcls == 2u &&
            z8p_np2k_bird_fuse(c, (uint8_t *)(uintptr_t)result) == 1) {
            z8p_b2_vis_any(result);
        }
    }

    /* Run #13 fix: skip the P5=684x684 / score=50 / class=6 / valid=0 /
     * type=7 background placeholder without consuming a capture slot. */
    if (b2_is_idle_bg(result)) {
        c->b2p.idle_bg_skipped++;
        return;
    }

    (void)b2_people_snap_latch(c, result, mode);
#if Z8P_KEEP_CAPTURE
    mask = b2_part_mask(result);
    if (mask != 0u) c->b2p.people_nonzero_hits++;
    (void)b2_capture_people(c, result, af_state, mode, mask);
#else
    (void)mask;
    (void)af_state;
#endif
    /* Phase R20 Feature 3: apply a CPU1-published land5 eye target on this
     * CPU0 frame.  04.64.00 BUG #2: real Z8 People arrive in BOTH mode 0 and
     * mode 1.  `mode == 1, cls == 2` is Full-Area Animal and is rejected
     * inside the callee by its cls==1 gate, so Animal/Bird stay 100%
     * untouched.  A refined OR synthesized P4 must immediately re-publish the
     * visual box on THIS SAME FRAME, otherwise Hook #7 would keep centering
     * on the old P0 tree-trunk body until the next People result arrives. */
    if (mode == 0u || mode == 1u) {
        if (z8p_b2_land5_apply(c, (uint8_t *)(uintptr_t)result) == 1) {
            z8p_b2_vis_any(result);
        }
    }
}

#ifdef Z8_PROBE_HOST_TEST
/* Host-only explicit capture path (never linked into the firmware cave). */
int z8p_b2_capture_people(struct z8p_control *c, const uint8_t *result,
                          const uint8_t *af_state)
{
    uint32_t mode, mask;
    if (c == 0 || result == 0) return 0;
    if (!z8p_b2_ptr_ok(c, (uint64_t)(uintptr_t)result, 0x110u)) return 0;
    mode = b2_load32(result);
    if (b2_is_idle_bg(result)) {
        c->b2p.idle_bg_skipped++;
        return 0;
    }
    mask = b2_part_mask(result);
    return b2_capture_people(c, result, af_state, mode, mask);
}
#endif /* Z8_PROBE_HOST_TEST */

/* ------------------------------------------------------------------ */
/* Phase R3 Sticky Multi-Bird ReID                                    */
/* ------------------------------------------------------------------ */
#ifndef Z8P_PARTB_NO_REID
static uint32_t b2_isqrt32(uint32_t v)
{
    uint32_t bit = 1u << 30, root = 0u;
    while (bit > v) bit >>= 2;
    while (bit != 0u) {
        if (v >= root + bit) {
            v -= root + bit;
            root = (root >> 1) + bit;
        } else {
            root >>= 1;
        }
        bit >>= 2;
    }
    return root;
}

static int b2_p3_active(const uint8_t *rec, uint32_t *score)
{
    uint32_t cx, cy, w, h, sc = 0u;
    if (b2_part_box(rec, 3u, &cx, &cy, &w, &h, &sc) == 0) return 0;
    (void)cx; (void)cy; (void)w; (void)h;
    if (score != 0) *score = sc;
    return 1;
}

/* Snapshot the CPU1 histogram set.  The writer publishes a new even seq only
 * after all payload stores, so an equal even seq before/after means stable. */
static int b2_hist_snapshot(z8p_control_t *c, uint16_t bins[4][24],
                            uint16_t boxes[4][4], uint32_t *count,
                            uint32_t *age_ms)
{
    z8p_b2_hist_out_t *o = &c->b2p.hist_out;
    uint32_t s1, s2, i, j;
    uint64_t cv;

    s1 = o->seq;
    if ((s1 & 1u) != 0u) return 0;
    b2_dmb();
    if (o->valid == 0u) return 0;
    *count = o->count;
    if (*count > 4u) *count = 4u;
    for (i = 0u; i < 4u; i++) {
        for (j = 0u; j < 4u; j++) boxes[i][j] = o->box[i][j];
        for (j = 0u; j < 24u; j++) bins[i][j] = o->bins[i][j];
    }
    cv = o->cv;
    b2_dmb();
    s2 = o->seq;
    if (s1 != s2 || (s2 & 1u) != 0u) return 0;
    {
        uint32_t now = b2_tick_ms(c, z8p_read_cv());
        uint32_t at = b2_tick_ms(c, cv);
        *age_ms = (now >= at) ? now - at : 0u;
    }
    return 1;
}

static int b2_hist_find(const uint16_t boxes[4][4], uint32_t count,
                        uint32_t cx, uint32_t cy, uint32_t w, uint32_t h,
                        uint32_t skip0)
{
    uint32_t i, best = 0xFFFFFFFFu, bestd = 0xFFFFFFFFu;
    for (i = skip0; i < count; i++) {
        int32_t dx = (int32_t)cx - (int32_t)boxes[i][0];
        int32_t dy = (int32_t)cy - (int32_t)boxes[i][1];
        uint32_t adx = (uint32_t)(dx < 0 ? -dx : dx);
        uint32_t ady = (uint32_t)(dy < 0 ? -dy : dy);
        uint32_t dw = (uint32_t)((int32_t)w - (int32_t)boxes[i][2]);
        uint32_t dh = (uint32_t)((int32_t)h - (int32_t)boxes[i][3]);
        uint32_t d;
        if (adx > 40u || ady > 40u) continue;
        if (dw > (w / 2u + 4u) || dh > (h / 2u + 4u)) continue;
        d = adx + ady;
        if (d < bestd) { bestd = d; best = i; }
    }
    return (best == 0xFFFFFFFFu) ? -1 : (int)best;
}

/* ------------------------------------------------------------------ */
/* R4 FIX #2: saved prototype + active coast overwrite                 */
/* ------------------------------------------------------------------ */
/* Remember the exact 0x100-byte record of the locked bird together with the
 * post-processor centre that record was actually built at.  Called on every
 * successful lock/match, so a later occlusion can be repaired from it. */
static void b2_reid_save(z8p_b2_reid_t *r, const uint8_t *rec0,
                         uint32_t cx, uint32_t cy)
{
    uint32_t i;
    for (i = 0u; i < Z8P_B2P_BIRD_REC_BYTES; i++) r->saved_rec[i] = rec0[i];
    r->saved_cx = (int32_t)cx;
    r->saved_cy = (int32_t)cy;
    r->saved_valid = 1u;
}

/* R4 FIX #2: rebuild rec[0..3] from the saved prototype at the predicted
 * centre instead of returning 0 and letting Nikon publish another bird.
 * Returns 1 when the records were overwritten, 0 when the caller still has
 * to apply the release / idle prediction policy. */
static int b2_reid_coast(z8p_b2_state_t *st, uint8_t *rec0,
                         uint32_t header_seq, uint32_t now_ms,
                         uint32_t predict_x, uint32_t predict_y)
{
    static const uint8_t part_idx[4] = {0u, 1u, 3u, 4u};
    z8p_b2_reid_t *r = &st->reid;
    int32_t dx, dy;
    uint32_t i;

    if (r->locked == 0u || r->saved_valid == 0u) return 0;
    if (now_ms - r->seen_ms > Z8P_R3_COAST_MS) return 0;
    dx = (int32_t)predict_x - r->cx;
    dy = (int32_t)predict_y - r->cy;
    for (i = 0u; i < Z8P_B2P_BIRD_REC_BYTES; i++) rec0[i] = r->saved_rec[i];
    /* 04.53.01 P0: refuse a zero-area coast stamp (never valid=1 on w/h==0). */
    if ((b2_load16(rec0 + 0x64u) == 0u || b2_load16(rec0 + 0x66u) == 0u) &&
        (b2_load16(rec0 + 0x28u) == 0u || b2_load16(rec0 + 0x2Au) == 0u)) {
        return 0;
    }
    b2_put32(rec0 + 0x00u, header_seq);      /* Rule 4: this frame's seq    */
    b2_put32(rec0 + 0x10u, 2u);              /* Rule 2: exactly one type 2  */
    b2_put32(rec0 + 0x14u, 1u);              /* Rule 3: bird class          */
    b2_put32(rec0 + 0x18u, 1u);              /* Rule 3: valid               */
    /* Shift only the four body/head descriptors.  P2/P5 stay untouched and
     * every descriptor keeps its width/height/score/flag. */
    for (i = 0u; i < 4u; i++) {
        uint8_t *d = rec0 + 0x24u + 0x14u * part_idx[i];
        uint32_t w = b2_load16(d + 0x04u);
        uint32_t h = b2_load16(d + 0x06u);
        uint32_t flag = b2_load16(d + 0x0Au);
        int32_t ncx, ncy;
        if (w == 0u || h == 0u || flag != 0u) continue;
        ncx = (int32_t)b2_load16(d + 0x00u) + dx;
        ncy = (int32_t)b2_load16(d + 0x02u) + dy;
        b2_put16(d + 0x00u, (uint16_t)b2_clamp32(
                    ncx, 0, (int32_t)Z8P_R3_SRC_W - 1));
        b2_put16(d + 0x02u, (uint16_t)b2_clamp32(
                    ncy, 0, (int32_t)Z8P_R3_SRC_H - 1));
    }
    /* Rule 5: rec1..rec3 are type-7 copies of the coasted primary.  rec[4..6]
     * (class-6 placeholders) and ctx+0x1B28/1B2C/0x4686..0x4688 are untouched. */
    for (i = 1u; i <= Z8P_R3_SWAP_MAX_K; i++) {
        uint8_t *alias = rec0 + (uint64_t)i * Z8P_B2P_BIRD_REC_BYTES;
        b2_copy(alias, rec0, Z8P_B2P_BIRD_REC_BYTES);
        b2_put32(alias + 0x10u, 7u);
    }
    r->px = (int32_t)predict_x;
    r->py = (int32_t)predict_y;
    r->coast_holds++;
    return 1;
}

#ifdef Z8_PROBE_HOST_TEST
int z8p_b2_reid_coast_test(z8p_b2_state_t *st, uint8_t *rec0,
                           uint32_t header_seq, uint32_t now_ms,
                           uint32_t predict_x, uint32_t predict_y)
{
    return b2_reid_coast(st, rec0, header_seq, now_ms, predict_x, predict_y);
}
#endif

/* R4 FIX #3: the locked bird's own 24-bin prototype.  The first valid
 * histogram row that lands within the low spatial gate of the tracked box
 * becomes the prototype; later rows of the SAME locked bird gently EMA it
 * (7/8 old + 1/8 new, rounded).  A row that does not spatially match the
 * locked bird never contaminates it. */
static int b2_proto_row(const z8p_b2_reid_t *r, const uint16_t boxes[4][4],
                        uint32_t count, uint32_t cx, uint32_t cy,
                        uint32_t w, uint32_t h)
{
    if (r->locked == 0u) return -1;
    return b2_hist_find(boxes, count, cx, cy, w, h, 0u);
}

static void b2_proto_bootstrap(z8p_b2_reid_t *r, const uint16_t bins[4][24],
                               int row)
{
    uint32_t i;
    for (i = 0u; i < 24u; i++) r->proto_hist[i] = bins[row][i];
    r->proto_valid = 1u;
}

static void b2_proto_ema(z8p_b2_reid_t *r, const uint16_t bins[4][24],
                         int row)
{
    uint32_t i;
    for (i = 0u; i < 24u; i++) {
        r->proto_hist[i] = (uint16_t)((7u * (uint32_t)r->proto_hist[i] +
                                       (uint32_t)bins[row][i] + 4u) / 8u);
    }
}

static uint32_t b2_reid_cost(uint32_t dsp, uint32_t scale, uint32_t app,
                             uint32_t score, uint32_t eye)
{
    uint32_t score_q8 = (score > 1000u) ? 0u : (1000u - score) * 256u / 1000u;
    int32_t cost = (int32_t)(179u * dsp + 26u * scale + 26u * app +
                             13u * score_q8) / 256;
    if (eye != 0u) cost -= 13;
    return (uint32_t)(cost < 0 ? 0 : cost);
}

static void b2_reid_release(z8p_b2_state_t *st)
{
    st->reid.locked = 0u;
    st->reid.hist_ready = 0u;
    st->reid.last_k = 0u;
    /* R4 FIX #2/#3: a released lock never coasts from, or matches against,
     * another bird's prototype. */
    st->reid.saved_valid = 0u;
    st->reid.proto_valid = 0u;
}

static void b2_hist_req_publish(z8p_control_t *c, const uint8_t *ctx,
                                uint32_t header_seq, uint32_t now_ms)
{
    z8p_b2_state_t *st = &c->b2p;
    z8p_b2_reid_t *r = &st->reid;
    z8p_b2_hist_req_t *q = &st->hist_req;
    uint64_t keys[4];
    uint32_t n = 0u, i, k, seq;

    if (r->locked == 0u) return;
    if (q->ready != 0u) return;
    if (r->hist_ready != 0u && now_ms - r->hist_ms < Z8P_R3_HIST_REQ_MS) {
        return;
    }
    if (r->hist_last_req_ms != 0u &&
        now_ms - r->hist_last_req_ms < Z8P_R3_HIST_REQ_MS) {
        return;
    }
    for (k = 0u; k < 4u; k++) {
        const uint8_t *rec = ctx + Z8P_B2P_BIRD_REC0_OFF +
                             (uint64_t)k * Z8P_B2P_BIRD_REC_BYTES;
        uint32_t cx, cy, w, h, score;
        uint64_t key;
        if (k != 0u) {
            if (b2_record_eligible(rec, header_seq, &cx, &cy, &w, &h,
                                   &score, 0) == 0) continue;
        } else if (b2_target_box(rec, &cx, &cy, &w, &h, 0) == 0) {
            continue;
        }
        key = b2_box_key(cx, cy, w, h);
        for (i = 0u; i < n; i++) if (keys[i] == key) break;
        if (i != n) continue;
        keys[n] = key;
        q->box[n][0] = (uint16_t)cx;
        q->box[n][1] = (uint16_t)cy;
        q->box[n][2] = (uint16_t)w;
        q->box[n][3] = (uint16_t)h;
        n++;
        if (n == 4u) break;
    }
    if (n == 0u) return;
    seq = q->seq + 1u;
    q->seq = seq;
    b2_dmb();
    q->count = n;
    q->cv = z8p_read_cv();
    b2_dmb();
    q->ready = 1u;
    q->seq = seq + 1u;
    b2_dmb();
    r->hist_last_req_ms = now_ms;
}

static int b2_reid_lock(z8p_control_t *c, const uint8_t *rec0,
                        uint32_t header_seq, uint32_t now_ms)
{
    z8p_b2_reid_t *r = &c->b2p.reid;
    uint32_t cx, cy, w, h, part = 0u;

    (void)header_seq;
    if (b2_target_box(rec0, &cx, &cy, &w, &h, &part) == 0) return 0;
    r->locked = 1u;
    r->lock_cv = z8p_read_cv();
    r->seen_cv = r->lock_cv;
    r->lock_ms = now_ms;
    r->seen_ms = now_ms;
    r->locked_part = part;   /* R9 Fix #2: 3 = P3 lock, 0 = P0 lock */
    r->cx = (int32_t)cx;
    r->cy = (int32_t)cy;
    r->vx = 0;
    r->vy = 0;
    r->px = (int32_t)cx;
    r->py = (int32_t)cy;
    r->body_w = w;
    r->body_h = h;
    r->last_k = 0u;
    r->hist_ready = 0u;
    r->last_af_active_ms = now_ms;
    r->saved_valid = 0u;
    r->proto_valid = 0u;
    r->locks++;
    return 1;
}
#endif /* Z8P_PARTB_NO_REID */

/* ------------------------------------------------------------------ */
/* Phase R8 Grade-A: cand26 slot header -> pool 0x2E0 objects -> rescue */
/* ------------------------------------------------------------------ */
/* Byte-verified against main-stock.bin:
 *   0x410F5CB4  madd  x8,  x28, #0x50, x26    ; x8 = cand26 + i*0x50
 *   0x410F5CB8  ldr   w8,  [x8, #0x54]        ; status == 2
 *   0x410F5CD0  add   x0,  x23, #0x20         ; slot_hdr
 *   0x410F5CE0  bl    0x410FAC20              ; slot_hdr + pool(x1)
 *   0x410F5CE4  ldr   w9,  [x23, #0x34]       ; state == 2
 *   0x410FAF14  slot_hdr[10] -> pool + 0x2EBD0 + idx*0x2E0 (P3)
 *   0x410FB0EC  slot_hdr[11] -> pool + 0x33698 + idx*0x2E0 (P4)
 *   0x410FB110  slot_hdr[6]  -> pool + 0x1C0B0 + idx*0x2E0 (P0)
 *   0x410FB134  slot_hdr[7]  -> pool + 0x20B78 + idx*0x2E0 (P1)
 *   every accessor returns NULL unless u32[obj + 0x2B4] == 1 (Bird).
 *   0x410FD6A0  m_pos = u32[obj+0x2A0] selects +0xD0/+0x260/+0x234,
 *               m_sz  = u32[obj+0x298] selects +0xD4 or +0x264.
 * Nothing here writes a Nikon byte: every dereference is guarded by
 * z8p_b2_ptr_ok() and every store targets rec0 (only after the runtime
 * calibration gate has agreed) or the probe's own state. */
typedef struct z8p_r8_box {
    uint32_t cx, cy, w, h, score, sel;
} z8p_r8_box_t;

typedef struct z8p_r8_parts {
    uint32_t have[6];               /* only roles 0, 1, 3 and 4 are used */
    z8p_r8_box_t box[6];
    uint64_t obj[6];
    uint32_t bad;
} z8p_r8_parts_t;

/* Explicit field copy: a plain struct assignment makes GCC -Os emit a
 * memcpy() call, which a freestanding probe cannot resolve. */
static void b2_r8_box_copy(z8p_r8_box_t *d, const z8p_r8_box_t *s)
{
    d->cx = s->cx;
    d->cy = s->cy;
    d->w = s->w;
    d->h = s->h;
    d->score = s->score;
    d->sel = s->sel;
}

static uint32_t b2_r8_part_base(uint32_t role)
{
    switch (role) {
    case 0u: return Z8P_R8_POOL_P0_BASE;
    case 1u: return Z8P_R8_POOL_P1_BASE;
    case 3u: return Z8P_R8_POOL_P3_BASE;
    case 4u: return Z8P_R8_POOL_P4_BASE;
    default: return 0u;
    }
}

static uint32_t b2_r8_part_idx_off(uint32_t role)
{
    switch (role) {
    case 0u: return Z8P_R8_SLOT_P0_IDX_OFF;
    case 1u: return Z8P_R8_SLOT_P1_IDX_OFF;
    case 3u: return Z8P_R8_SLOT_P3_IDX_OFF;
    case 4u: return Z8P_R8_SLOT_P4_IDX_OFF;
    default: return 0xFFFFFFFFu;
    }
}

/* Exact 0x410FD6A0 decode.  Returns 1 only for a Bird object (class 2 or 3,
 * the Grade-A Z8P_R9_OBJ_IS_BIRD predicate) whose m_pos and m_sz are both
 * known and whose decoded w/h are non-zero.  When st != 0 every rejection is
 * attributed to the exact failing predicate and the raw header word is saved
 * (R9 zero-blind-spot diagnostics). */
static int b2_r8_obj_box(z8p_control_t *c, uint64_t obj, z8p_r8_box_t *out,
                         z8p_b2_state_t *st)
{
    const uint8_t *o;
    uint32_t cls, pos, sz, cx = 0u, cy = 0u, w = 0u, h = 0u, raw;
    int32_t score;

    if (obj == 0ull) return 0;
    if (!z8p_b2_ptr_ok(c, obj, Z8P_R8_POOL_OBJ_BYTES)) return 0;
    o = (const uint8_t *)(uintptr_t)obj;
    /* Load all three selector words BEFORE classifying so last_bad_raw is a
     * faithful copy of the failing header even on a class reject. */
    cls = b2_load32(o + Z8P_R8_OBJ_CLASS_OFF);
    pos = b2_load32(o + Z8P_R8_OBJ_POS_MODE_OFF);
    sz = b2_load32(o + Z8P_R8_OBJ_SIZE_MODE_OFF);
    raw = (cls & 0xFFFFu) | ((pos & 0xFFu) << 16) | ((sz & 0xFFu) << 24);
    if (!Z8P_R9_OBJ_IS_BIRD(cls)) {
        if (st != 0) {
            st->cand26_bad_cls++;
            st->cand26_last_bad_raw = raw;
        }
        return 0;
    }
    switch (pos) {
    case 0u:
        cx = b2_load16(o + Z8P_R8_OBJ_POS0_CX);
        cy = b2_load16(o + Z8P_R8_OBJ_POS0_CY);
        break;
    case 1u:
        cx = b2_load16(o + Z8P_R8_OBJ_POS1_CX);
        cy = b2_load16(o + Z8P_R8_OBJ_POS1_CY);
        break;
    case 2u:
        cx = b2_load16(o + Z8P_R8_OBJ_POS2_CX);
        cy = b2_load16(o + Z8P_R8_OBJ_POS2_CY);
        break;
    default:
        if (st != 0) {
            st->cand26_bad_pos++;
            st->cand26_last_bad_raw = raw;
        }
        return 0;
    }
    switch (sz) {
    case 1u:
        w = b2_load16(o + Z8P_R8_OBJ_SIZE1_W);
        h = b2_load16(o + Z8P_R8_OBJ_SIZE1_H);
        score = (int32_t)(int16_t)b2_load16(o + Z8P_R8_OBJ_SIZE1_SCORE);
        break;
    case 2u:
        w = b2_load16(o + Z8P_R8_OBJ_SIZE2_W);
        h = b2_load16(o + Z8P_R8_OBJ_SIZE2_H);
        score = (int32_t)(int16_t)b2_load16(o + Z8P_R8_OBJ_SIZE2_SCORE);
        break;
    default:
        if (st != 0) {
            st->cand26_bad_sz++;
            st->cand26_last_bad_raw = raw;
        }
        return 0;
    }
    if (w == 0u || h == 0u) {
        if (st != 0) {
            st->cand26_bad_sz++;
            st->cand26_last_bad_raw = raw;
        }
        return 0;
    }
    if (score < 0) score = 0;
    out->cx = cx;
    out->cy = cy;
    out->w = w;
    out->h = h;
    out->score = (uint32_t)score;
    out->sel = b2_load32(o + Z8P_R8_OBJ_SEL_SCORE);
    return 1;
}

static uint64_t b2_r8_pool_obj(const uint8_t *pool, uint32_t base,
                               uint32_t idx)
{
    return (uint64_t)(uintptr_t)pool + (uint64_t)base +
           (uint64_t)idx * (uint64_t)Z8P_R8_POOL_OBJ_STRIDE;
}

/* Resolve one part role of one active slot.  Negative index = absent and is
 * not an error; a non-negative index that fails bounds/class/box validation
 * is counted in *bad. */
static int b2_r8_slot_part(z8p_control_t *c, const uint8_t *hdr,
                           const uint8_t *pool, uint32_t role,
                           z8p_r8_box_t *out, uint64_t *obj_out,
                           uint32_t *bad, z8p_b2_state_t *st)
{
    int32_t idx;
    uint64_t obj;
    uint32_t base, off;

    base = b2_r8_part_base(role);
    off = b2_r8_part_idx_off(role);
    if (off == 0xFFFFFFFFu) return 0;
    idx = (int32_t)(int8_t)hdr[off];
    if (idx < 0) return 0;
    if ((uint32_t)idx >= Z8P_R8_POOL_INDEX_MAX) {
        if (bad != 0) (*bad)++;
        return 0;
    }
    obj = b2_r8_pool_obj(pool, base, (uint32_t)idx);
    if (b2_r8_obj_box(c, obj, out, st) == 0) {
        if (bad != 0) (*bad)++;
        return 0;
    }
    if (obj_out != 0) *obj_out = obj;
    return 1;
}

#ifndef Z8P_PARTB_NO_REID
static void b2_r8_collect_parts(z8p_control_t *c, const uint8_t *hdr,
                                const uint8_t *pool, z8p_r8_parts_t *parts,
                                z8p_b2_state_t *st)
{
    uint32_t i, role;
    static const uint8_t roles[4] = {0u, 1u, 3u, 4u};

    for (i = 0u; i < 6u; i++) {
        parts->have[i] = 0u;
        parts->obj[i] = 0ull;
        b2_zero(&parts->box[i], (uint32_t)sizeof(parts->box[i]));
    }
    parts->bad = 0u;
    for (i = 0u; i < 4u; i++) {
        role = roles[i];
        parts->have[role] = (uint32_t)b2_r8_slot_part(
            c, hdr, pool, role, &parts->box[role], &parts->obj[role],
            &parts->bad, st);
    }
}
#endif /* Z8P_PARTB_NO_REID */

/* P3 (eye/AF) is preferred, P0 (body) is the proven fallback.  part_out
 * reports which role was actually decoded (3 or 0) so the tracker can tell a
 * temporary P3<->P0 transition of the SAME bird from a real scale change. */
#ifndef Z8P_PARTB_NO_REID
static int b2_r8_slot_primary(z8p_control_t *c, const uint8_t *hdr,
                              const uint8_t *pool, z8p_r8_box_t *out,
                              uint64_t *obj_out, uint32_t *bad,
                              uint32_t *part_out, z8p_b2_state_t *st)
{
    if (b2_r8_slot_part(c, hdr, pool, 3u, out, obj_out, bad, st) != 0) {
        if (part_out != 0) *part_out = 3u;
        return 1;
    }
    if (b2_r8_slot_part(c, hdr, pool, 0u, out, obj_out, bad, st) != 0) {
        if (part_out != 0) *part_out = 0u;
        return 1;
    }
    return 0;
}
#endif /* Z8P_PARTB_NO_REID */

/* 0xA04851C84 + 4/+6 is the live sensor/result scale pair.  Both are signed
 * 16-bit; the stock pipeline only maps boxes for 64..16384. */
static int b2_r8_calib(z8p_control_t *c, z8p_b2_state_t *st,
                       uint32_t *denom_w, uint32_t *denom_h)
{
    uint64_t va = st->scale_va;
    int32_t w, h;

    if (va == 0ull) return 0;
    if (!z8p_b2_ptr_ok(c, va + Z8P_R8_SCALE_W_OFF, 4u)) return 0;
    w = (int32_t)(int16_t)b2_load16(
        (const void *)(uintptr_t)(va + Z8P_R8_SCALE_W_OFF));
    h = (int32_t)(int16_t)b2_load16(
        (const void *)(uintptr_t)(va + Z8P_R8_SCALE_H_OFF));
    if (w < (int32_t)Z8P_R8_DENOM_MIN || w > (int32_t)Z8P_R8_DENOM_MAX) {
        return 0;
    }
    if (h < (int32_t)Z8P_R8_DENOM_MIN || h > (int32_t)Z8P_R8_DENOM_MAX) {
        return 0;
    }
    st->pool_denom_w = (uint16_t)w;
    st->pool_denom_h = (uint16_t)h;
    if (denom_w != 0) *denom_w = (uint32_t)w;
    if (denom_h != 0) *denom_h = (uint32_t)h;
    return 1;
}

static void b2_r8_map_box(const z8p_r8_box_t *raw, uint32_t denom_w,
                          uint32_t denom_h, z8p_r8_box_t *out)
{
    b2_r8_box_copy(out, raw);
    out->cx = (raw->cx * Z8P_R3_SRC_W + denom_w / 2u) / denom_w;
    out->cy = (raw->cy * Z8P_R3_SRC_H + denom_h / 2u) / denom_h;
    out->w = (raw->w * Z8P_R3_SRC_W + denom_w / 2u) / denom_w;
    out->h = (raw->h * Z8P_R3_SRC_H + denom_h / 2u) / denom_h;
}

/* SELF-VERIFYING CALIBRATION GATE.  Runs only on a frame where the locked
 * bird was matched normally in rec0 (not jumped).
 *
 * R9 Fix #1: a slot's PRIMARY box must be compared against rec0's box of the
 * SAME part role.  R8 compared the slot's P3-preferred primary (~72x65 head /
 * eye) against rec0's P3-preferred target 窶・but when rec0 fell back to P0
 * (~240x180 body) it compared a 240x180 P0 body against a 72x65 P3 eye and
 * never agreed.  The gate now decodes rec0's P3 and P0 independently and, for
 * every active slot, prefers the P3<->P3 comparison, else P0<->P0.  A slot
 * that shares no part role with rec0 is skipped entirely: it is NOT a
 * mismatch.  Any decoded, role-matched disagreement revokes the latch; no
 * decoded role-matched candidate leaves the previous latch alone. */
#ifndef Z8P_PARTB_NO_REID
static void b2_r8_cal_gate(z8p_control_t *c, z8p_b2_state_t *st,
                           const uint8_t *cand26, const uint8_t *pool,
                           const uint8_t *rec0)
{
    uint32_t denom_w, denom_h, i, decoded = 0u, agree = 0u;
    uint32_t ref_cx[2], ref_cy[2], ref_w[2], ref_h[2], have_ref[2];

    if (cand26 == 0 || pool == 0) return;
    if (b2_r8_calib(c, st, &denom_w, &denom_h) == 0) {
        st->pool_cal_ok = 0u;
        return;
    }
    if (!z8p_b2_ptr_ok(c, (uint64_t)(uintptr_t)cand26,
                       Z8P_B2P_SLOT_ARRAY_BYTES) ||
        !z8p_b2_ptr_ok(c, (uint64_t)(uintptr_t)pool, 0x10u)) {
        st->pool_cal_ok = 0u;
        return;
    }
    /* ref_*[0] = rec0 P3, ref_*[1] = rec0 P0. */
    have_ref[0] = (uint32_t)b2_part_box(rec0, 3u, &ref_cx[0], &ref_cy[0],
                                        &ref_w[0], &ref_h[0], 0);
    have_ref[1] = (uint32_t)b2_part_box(rec0, 0u, &ref_cx[1], &ref_cy[1],
                                        &ref_w[1], &ref_h[1], 0);
    if (have_ref[0] == 0u && have_ref[1] == 0u) return;

    for (i = 0u; i < Z8P_B2P_SLOT_COUNT; i++) {
        const uint8_t *hdr = cand26 + Z8P_B2P_SLOT_ARRAY_OFF +
                             (uint64_t)i * Z8P_B2P_SLOT_STRIDE;
        z8p_r8_box_t raw[2], mapped;
        uint32_t have_slot[2], r;
        int matched = 0;

        if (b2_load32(hdr + Z8P_R8_SLOT_STATUS_OFF) != 2u ||
            b2_load32(hdr + Z8P_R8_SLOT_STATE_OFF) != 2u) {
            continue;
        }
        have_slot[0] = (uint32_t)b2_r8_slot_part(c, hdr, pool, 3u, &raw[0],
                                                 0, 0, st);
        have_slot[1] = (uint32_t)b2_r8_slot_part(c, hdr, pool, 0u, &raw[1],
                                                 0, 0, st);
        for (r = 0u; r < 2u; r++) {
            uint32_t tol_x, tol_y;
            uint32_t dx, dy, dw;
            if (have_ref[r] == 0u || have_slot[r] == 0u) continue;
            if (matched != 0) break;
            b2_r8_map_box(&raw[r], denom_w, denom_h, &mapped);
            decoded++;
            tol_x = ref_w[r] / 4u;
            if (tol_x < 32u) tol_x = 32u;
            tol_y = ref_h[r] / 4u;
            if (tol_y < 32u) tol_y = 32u;
            dx = mapped.cx > ref_cx[r] ? mapped.cx - ref_cx[r]
                                       : ref_cx[r] - mapped.cx;
            dy = mapped.cy > ref_cy[r] ? mapped.cy - ref_cy[r]
                                       : ref_cy[r] - mapped.cy;
            dw = mapped.w > ref_w[r] ? mapped.w - ref_w[r]
                                     : ref_w[r] - mapped.w;
            if (dx <= tol_x && dy <= tol_y && dw <= tol_x) {
                agree = 1u;
            }
            matched = 1;
        }
        if (matched == 0) continue;      /* no shared part role: skip */
        if (agree != 0u) break;
    }
    if (decoded != 0u) st->pool_cal_ok = agree;
}
#endif /* Z8P_PARTB_NO_REID */

/* Read-only 26-slot / pool scan.  Runs on every tap, before the 200 ms
 * snapshot rate limit, so the obj counters and decoded boxes are live
 * evidence even when no snapshot is copied. */
static void b2_cand26_obj_scan(z8p_control_t *c, const uint8_t *cand26,
                               const uint8_t *pool)
{
    z8p_b2_state_t *st = &c->b2p;
    uint64_t seen[Z8P_B2P_SLOT_COUNT];
    uint32_t nseen = 0u, ok = 0u, bad = 0u, best_sel = 0u;
    uint32_t i, j, have_best = 0u;
    uint32_t denom_w = 0u, denom_h = 0u;
    int calibrated;

    if (cand26 == 0 || pool == 0) return;
    if (!z8p_b2_ptr_ok(c, (uint64_t)(uintptr_t)cand26,
                       Z8P_B2P_SLOT_ARRAY_BYTES)) {
        return;
    }
    if (!z8p_b2_ptr_ok(c, (uint64_t)(uintptr_t)pool, 0x10u)) return;
    calibrated = b2_r8_calib(c, st, &denom_w, &denom_h);

    for (i = 0u; i < Z8P_B2P_SLOT_COUNT; i++) {
        const uint8_t *hdr = cand26 + Z8P_B2P_SLOT_ARRAY_OFF +
                             (uint64_t)i * Z8P_B2P_SLOT_STRIDE;
        z8p_r8_box_t p3raw, p0raw, prim, mapped;
        uint32_t bad3 = 0u, bad0 = 0u, sel;
        int have3, have0, have_prim;
        uint64_t obj3 = 0ull, obj0 = 0ull, obj = 0ull;

        if (b2_load32(hdr + Z8P_R8_SLOT_STATUS_OFF) != 2u ||
            b2_load32(hdr + Z8P_R8_SLOT_STATE_OFF) != 2u) {
            continue;
        }
        have3 = b2_r8_slot_part(c, hdr, pool, 3u, &p3raw, &obj3, &bad3, st);
        have0 = b2_r8_slot_part(c, hdr, pool, 0u, &p0raw, &obj0, &bad0, st);
        bad += bad3 + bad0;
        if (have3 != 0) {
            b2_r8_box_copy(&prim, &p3raw);
            obj = obj3;
            have_prim = 1;
        } else if (have0 != 0) {
            b2_r8_box_copy(&prim, &p0raw);
            obj = obj0;
            have_prim = 1;
        } else {
            have_prim = 0;
        }
        if (have_prim == 0) continue;
        ok++;
        for (j = 0u; j < nseen; j++) {
            if (seen[j] == obj) break;
        }
        if (j == nseen && nseen < Z8P_B2P_SLOT_COUNT) seen[nseen++] = obj;
        sel = prim.sel;
        if (have_best == 0u || sel > best_sel) {
            have_best = 1u;
            best_sel = sel;
            for (j = 0u; j < Z8P_R8_P3_WORDS; j++) st->cand26_p3[j] = 0u;
            for (j = 0u; j < Z8P_R8_P0_WORDS; j++) st->cand26_p0[j] = 0u;
            if (have3 != 0) {
                if (calibrated != 0) {
                    b2_r8_map_box(&p3raw, denom_w, denom_h, &mapped);
                } else {
                    b2_r8_box_copy(&mapped, &p3raw);
                }
                st->cand26_p3[0] = (uint16_t)mapped.cx;
                st->cand26_p3[1] = (uint16_t)mapped.cy;
                st->cand26_p3[2] = (uint16_t)mapped.w;
                st->cand26_p3[3] = (uint16_t)mapped.h;
                st->cand26_p3[4] = (uint16_t)mapped.score;
            }
            if (have0 != 0) {
                if (calibrated != 0) {
                    b2_r8_map_box(&p0raw, denom_w, denom_h, &mapped);
                } else {
                    b2_r8_box_copy(&mapped, &p0raw);
                }
                st->cand26_p0[0] = (uint16_t)mapped.cx;
                st->cand26_p0[1] = (uint16_t)mapped.cy;
                st->cand26_p0[2] = (uint16_t)mapped.w;
                st->cand26_p0[3] = (uint16_t)mapped.h;
                st->cand26_p0[4] = (uint16_t)mapped.score;
            }
        }
    }
    st->cand26_obj_ok += ok;
    st->cand26_obj_bad += bad;
    if (nseen > 1u) st->cand26_obj_multi++;
}

/* Rescue the locked bird from cand26+pool.  The first byte is written only
 * after BOTH the saved prototype and the runtime calibration latch are valid.
 * rec[0] is rebuilt from the saved 0x100-byte record, so track_id (+0xB4),
 * class_id (+0xD0) and every Nikon header/trailer field survive.  Only the
 * four Bird descriptors P0/P1/P3/P4 are replaced; absent pool objects are
 * explicitly deactivated (w=0, h=0, flag=1) instead of leaving ghosts. */
#ifndef Z8P_PARTB_NO_REID
static int b2_r8_rescue(z8p_control_t *c, z8p_b2_state_t *st,
                        const uint8_t *cand26, const uint8_t *pool,
                        uint8_t *rec0, uint32_t header_seq,
                        uint32_t predict_x, uint32_t predict_y,
                        uint32_t now_ms)
{
    static const uint8_t roles[4] = {0u, 1u, 3u, 4u};
    z8p_b2_reid_t *r = &st->reid;
    z8p_r8_parts_t parts;
    const uint8_t *best_hdr = 0;
    z8p_r8_box_t best_mapped = {0u, 0u, 0u, 0u, 0u, 0u};
    uint32_t best_slot = 0xFFFFFFFFu, best_cost = 0xFFFFFFFFu;
    uint32_t best_dsp = 0u, best_scale = 0u, best_sel = 0u, best_part = 0u;
    uint32_t denom_w, denom_h, i, p, dt;

    if (cand26 == 0 || pool == 0) return 0;
    if (r->locked == 0u || r->saved_valid == 0u) return 0;
    if (st->pool_cal_ok == 0u) return 0;
    if (r->body_w == 0u || r->body_h == 0u) return 0;
    if (b2_r8_calib(c, st, &denom_w, &denom_h) == 0) {
        st->pool_cal_ok = 0u;
        return 0;
    }
    if (!z8p_b2_ptr_ok(c, (uint64_t)(uintptr_t)cand26,
                       Z8P_B2P_SLOT_ARRAY_BYTES) ||
        !z8p_b2_ptr_ok(c, (uint64_t)(uintptr_t)pool, 0x10u)) {
        return 0;
    }

    for (i = 0u; i < Z8P_B2P_SLOT_COUNT; i++) {
        const uint8_t *hdr = cand26 + Z8P_B2P_SLOT_ARRAY_OFF +
                             (uint64_t)i * Z8P_B2P_SLOT_STRIDE;
        z8p_r8_box_t raw, mapped;
        uint32_t cx, cy, w, h, cost, dsp, scale, part = 0u;
        uint32_t dsp_ref = (r->body_w < Z8P_R9_DSP_REF_MIN_W)
                               ? Z8P_R9_DSP_REF_MIN_W : r->body_w;
        int32_t dx, dy, sw, sh;
        uint32_t adx, ady, asw, ash;

        if (b2_load32(hdr + Z8P_R8_SLOT_STATUS_OFF) != 2u ||
            b2_load32(hdr + Z8P_R8_SLOT_STATE_OFF) != 2u) {
            continue;
        }
        if (b2_r8_slot_primary(c, hdr, pool, &raw, 0, 0, &part, st) == 0) {
            continue;
        }
        b2_r8_map_box(&raw, denom_w, denom_h, &mapped);
        cx = mapped.cx;
        cy = mapped.cy;
        w = mapped.w;
        h = mapped.h;
        dx = (int32_t)cx - (int32_t)predict_x;
        dy = (int32_t)cy - (int32_t)predict_y;
        adx = (uint32_t)(dx < 0 ? -dx : dx);
        ady = (uint32_t)(dy < 0 ? -dy : dy);
        /* R9 Fix #2: the spatial reference is floored at 180 px so a P3
         * head/eye lock cannot collapse the rescue gate. */
        dsp = (b2_isqrt32(adx * adx + ady * ady) * 256u) / dsp_ref;
        if (dsp > Z8P_R8_RESCUE_DSP_Q8) continue;
        sw = (int32_t)((w * 256u) / r->body_w) - 256;
        sh = (int32_t)((h * 256u) / r->body_h) - 256;
        asw = (uint32_t)(sw < 0 ? -sw : sw);
        ash = (uint32_t)(sh < 0 ? -sh : sh);
        scale = (asw + ash + 1u) / 2u;
        /* R9 Fix #2: a temporary P3<->P0 transition of the SAME bird must not
         * be rejected on scale; spatial + appearance still gate it. */
        if (part != r->locked_part) {
            scale = 0u;
        } else if (part == 3u && r->locked_part == 3u &&
                   w < 240u && r->body_w < 240u) {
            /* Bug A: P3 eye/head boxes are small in both directions; do not
             * reject the same locked P3 on its eye/head scale mismatch. */
            scale = 0u;
        } else if (scale > Z8P_R8_RESCUE_SCALE_Q8) {
            continue;
        }
        cost = dsp * 2u + scale;
        if (cost > best_cost) continue;
        if (cost == best_cost && best_slot != 0xFFFFFFFFu &&
            raw.sel <= best_sel) {
            continue;
        }
        best_cost = cost;
        best_slot = i;
        best_hdr = hdr;
        b2_r8_box_copy(&best_mapped, &mapped);
        best_dsp = dsp;
        best_scale = scale;
        best_sel = raw.sel;
        best_part = part;
    }
    if (best_slot == 0xFFFFFFFFu || best_hdr == 0) return 0;

    b2_r8_collect_parts(c, best_hdr, pool, &parts, st);

    b2_copy(rec0, r->saved_rec, Z8P_B2P_BIRD_REC_BYTES);
    b2_put32(rec0 + 0x00u, header_seq);
    b2_put32(rec0 + 0x10u, 2u);          /* exactly one type-2 record */
    b2_put32(rec0 + 0x14u, 1u);          /* bird class */
    b2_put32(rec0 + 0x18u, 1u);          /* valid */
    b2_put32(rec0 + 0x1Cu, best_mapped.score);
    for (i = 0u; i < 4u; i++) {
        uint8_t *d = rec0 + 0x20u + (uint64_t)roles[i] * 0x14u;
        if (parts.have[roles[i]] != 0u) {
            z8p_r8_box_t mapped;
            b2_r8_map_box(&parts.box[roles[i]], denom_w, denom_h, &mapped);
            b2_put16(d + 0x04u, (uint16_t)mapped.cx);
            b2_put16(d + 0x06u, (uint16_t)mapped.cy);
            b2_put16(d + 0x08u, (uint16_t)mapped.w);
            b2_put16(d + 0x0Au, (uint16_t)mapped.h);
            b2_put16(d + 0x0Cu, (uint16_t)mapped.score);
            b2_put16(d + 0x0Eu, 0u);     /* active: flag == 0 */
        } else {
            b2_put16(d + 0x04u, 0u);
            b2_put16(d + 0x06u, 0u);
            b2_put16(d + 0x08u, 0u);
            b2_put16(d + 0x0Au, 0u);
            b2_put16(d + 0x0Cu, 0u);
            b2_put16(d + 0x0Eu, 1u);     /* inactive: w=h=0, flag=1 */
        }
    }
    for (i = 1u; i <= Z8P_R3_SWAP_MAX_K; i++) {
        uint8_t *alias = rec0 + (uint64_t)i * Z8P_B2P_BIRD_REC_BYTES;
        b2_copy(alias, rec0, Z8P_B2P_BIRD_REC_BYTES);
        b2_put32(alias + 0x10u, 7u);
    }

    dt = now_ms - r->seen_ms;
    if (dt > 1000u) dt = 1000u;
    r->last_k = 0u;
    if (best_part != r->locked_part) {
        r->vx = 0;
        r->vy = 0;
        r->cx = (int32_t)best_mapped.cx;
        r->cy = (int32_t)best_mapped.cy;
        r->body_w = best_mapped.w;
        r->body_h = best_mapped.h;
        r->locked_part = best_part;
    } else {
        if (dt != 0u) {
            int32_t dx_v = (int32_t)best_mapped.cx - r->cx;
            int32_t dy_v = (int32_t)best_mapped.cy - r->cy;
            int32_t vmx = (dx_v > -12 && dx_v < 12) ? 0
                          : (dx_v * 1000 / (int32_t)dt);
            int32_t vmy = (dy_v > -12 && dy_v < 12) ? 0
                          : (dy_v * 1000 / (int32_t)dt);
            r->vx = b2_clamp32((3 * r->vx + 2 * vmx) / 5, -4000, 4000);
            r->vy = b2_clamp32((3 * r->vy + 2 * vmy) / 5, -4000, 4000);
            r->cx = b2_clamp32((3 * (int32_t)best_mapped.cx +
                                2 * (int32_t)predict_x) / 5,
                               0, (int32_t)Z8P_R3_SRC_W - 1);
            r->cy = b2_clamp32((3 * (int32_t)best_mapped.cy +
                                2 * (int32_t)predict_y) / 5,
                               0, (int32_t)Z8P_R3_SRC_H - 1);
        } else {
            r->cx = (int32_t)best_mapped.cx;
            r->cy = (int32_t)best_mapped.cy;
        }
        r->body_w = (17u * r->body_w + 3u * best_mapped.w + 10u) / 20u;
        r->body_h = (17u * r->body_h + 3u * best_mapped.h + 10u) / 20u;
    }
    r->px = (int32_t)predict_x;
    r->py = (int32_t)predict_y;
    r->seen_cv = z8p_read_cv();
    r->seen_ms = now_ms;
    r->last_dsp = (uint16_t)best_dsp;
    r->last_scale = (uint16_t)best_scale;
    r->last_app = 0u;
    r->last_eye = (parts.have[3] != 0u) ? 1u : 0u;
    r->last_score = best_mapped.score;
    b2_reid_save(r, rec0, best_mapped.cx, best_mapped.cy);
    st->cand26_rescues++;
    for (p = 0u; p < Z8P_R8_P3_WORDS; p++) st->cand26_p3[p] = 0u;
    for (p = 0u; p < Z8P_R8_P0_WORDS; p++) st->cand26_p0[p] = 0u;
    if (parts.have[3] != 0u) {
        z8p_r8_box_t m;
        b2_r8_map_box(&parts.box[3], denom_w, denom_h, &m);
        st->cand26_p3[0] = (uint16_t)m.cx;
        st->cand26_p3[1] = (uint16_t)m.cy;
        st->cand26_p3[2] = (uint16_t)m.w;
        st->cand26_p3[3] = (uint16_t)m.h;
        st->cand26_p3[4] = (uint16_t)m.score;
    }
    if (parts.have[0] != 0u) {
        z8p_r8_box_t m;
        b2_r8_map_box(&parts.box[0], denom_w, denom_h, &m);
        st->cand26_p0[0] = (uint16_t)m.cx;
        st->cand26_p0[1] = (uint16_t)m.cy;
        st->cand26_p0[2] = (uint16_t)m.w;
        st->cand26_p0[3] = (uint16_t)m.h;
        st->cand26_p0[4] = (uint16_t)m.score;
    }
    return 1;
}
#endif /* Z8P_PARTB_NO_REID */

#ifndef Z8P_PARTB_NO_REID
int z8p_b2_reid_step(struct z8p_control *c, const uint8_t *ctx,
                     uint32_t alias_count, uint32_t mode,
                     const uint8_t *cand26, const uint8_t *pool)
{
    z8p_b2_state_t *st;
    z8p_b2_reid_t *r;
    const uint8_t *raw, *rec0;
    uint8_t *recw;
    uint16_t bins[4][24], boxes[4][4];
    uint32_t header_seq, count = 0u, age = 0u, have_hist = 0u;
    uint32_t now_ms, active, k, best_k = 0xFFFFFFFFu;
    uint32_t best_cost = 0xFFFFFFFFu, best_cx = 0u, best_cy = 0u;
    uint32_t best_w = 0u, best_h = 0u, best_score = 0u;
    uint32_t best_dsp = 0u, best_scale = 0u, best_app = 0u, best_eye = 0u;
    uint32_t best_part = 0u, dsp_ref = Z8P_R9_DSP_REF_MIN_W;
    uint32_t alias_promote = 0u, cand_part = 0u;
    uint32_t dt, predict_x, predict_y, recs, p3s = 0u, valid0;
    uint64_t seen_keys[4];
    uint32_t nseen = 0u;
    int best_hi = -1;

    if (c == 0 || mode != 2u || ctx == 0) return 0;
    if (c->magic != Z8P_B2P_CTL_MAGIC) return 0;
    st = &c->b2p;
    if (st->ready == 0u) return 0;
    raw = ctx + Z8P_B2P_BIRD_REC0_OFF;
    if (!z8p_b2_ptr_ok(c, (uint64_t)(uintptr_t)raw,
                       Z8P_R3_BIRD_SCAN * Z8P_B2P_BIRD_REC_BYTES)) {
        return 0;
    }
    header_seq = b2_load32(ctx + Z8P_B2P_BIRD_SEQ_OFF);
    now_ms = b2_tick_ms(c, z8p_read_cv());
    active = (uint32_t)b2_af_active(c);
    r = &st->reid;
    rec0 = raw;

    /* R8 0-ms user override gate.  D[0]+0x04 is the live AF-area mode
     * (0xA03757084 on silicon, 6 = the Bird auto mode).  The moment Nikon
     * publishes any other mode the sticky lock is released in the SAME frame
     * and no record byte is written.  An unreadable D[0] cannot prove a mode
     * change, so the proven 500 ms D[2] policy below still governs. */
    if (st->d0_va != 0ull && z8p_b2_ptr_ok(c, st->d0_va + 4u, 4u)) {
        if (b2_load32((const void *)(uintptr_t)(st->d0_va + 4u)) != 6u) {
            if (r->locked != 0u) {
                st->mode_overrides++;
                r->releases++;
                b2_reid_release(st);
            }
            return 0;
        }
    }

    /* FIX #1 - Run #15 lost 14 locks to 14 releases, mostly on a single
     * b2_af_active(c)==0 frame (splash / grass occlusion).  Keep the sticky
     * lock alive for up to Z8P_R4_AF_DROP_MS (500 ms) of an inactive D[2] and
     * only release once the drop has really persisted. */
    if (active == 0u) {
        if (r->locked == 0u) return 0;
        if (now_ms - r->last_af_active_ms >= Z8P_R4_AF_DROP_MS) {
            r->releases++;
            b2_reid_release(st);
        } else {
            r->px = r->cx;
            r->py = r->cy;
        }
        return 0;
    }
    r->last_af_active_ms = now_ms;

    dt = now_ms - r->seen_ms;
    if (dt > 1000u) dt = 1000u;
    predict_x = (uint32_t)b2_clamp32(r->cx + (r->vx * (int32_t)dt) / 1000,
                                     0, (int32_t)Z8P_R3_SRC_W - 1);
    predict_y = (uint32_t)b2_clamp32(r->cy + (r->vy * (int32_t)dt) / 1000,
                                     0, (int32_t)Z8P_R3_SRC_H - 1);

    valid0 = (b2_load32(rec0 + 0x10u) == 2u &&
              b2_load32(rec0 + 0x14u) == 1u &&
              b2_load32(rec0 + 0x18u) != 0u &&
              b2_load32(rec0 + 0x00u) == header_seq) ? 1u : 0u;

    /* R8 Grade-A rescue.  Decide FIRST whether rec0 left the normal gate.
     * The calibration agreement check may only run while the locked bird is
     * matched normally in rec0 (a jumped/foreign rec0 would poison it).  The
     * rescue itself needs both a saved prototype and pool_cal_ok == 1; while
     * either is missing it stays read-only telemetry and the proven coast
     * path below is used unchanged.
     *
     * R9 Fix #2: the jump reference is the same 180 px-floored spatial
     * reference as the normal candidate gate, so a P3 head/eye lock can no
     * longer call a normal 120 px body move a "jump" into another bird. */
    dsp_ref = (r->body_w < Z8P_R9_DSP_REF_MIN_W) ? Z8P_R9_DSP_REF_MIN_W
                                                 : r->body_w;
    if (r->locked != 0u && cand26 != 0 && pool != 0) {
        int jumped = 0;
        if (valid0 == 0u) {
            jumped = 1;
        } else {
            uint32_t jcx, jcy, jw, jh;
            if (b2_target_box(rec0, &jcx, &jcy, &jw, &jh, 0) == 0) {
                jumped = 1;
            } else {
                int32_t jdx = (int32_t)jcx - (int32_t)predict_x;
                int32_t jdy = (int32_t)jcy - (int32_t)predict_y;
                uint32_t jadx = (uint32_t)(jdx < 0 ? -jdx : jdx);
                uint32_t jadiy = (uint32_t)(jdy < 0 ? -jdy : jdy);
                uint32_t jdist = b2_isqrt32(jadx * jadx + jadiy * jadiy);
                if (jdist * 256u > dsp_ref * Z8P_R8_JUMP_Q8) jumped = 1;
            }
        }
        if (jumped == 0 && now_ms - r->seen_ms <= Z8P_R3_COAST_MS) {
            b2_r8_cal_gate(c, st, cand26, pool, rec0);
        }
        if (jumped != 0 && now_ms - r->seen_ms <= Z8P_R3_COAST_MS &&
            b2_r8_rescue(c, st, cand26, pool, (uint8_t *)rec0, header_seq,
                         predict_x, predict_y, now_ms) != 0) {
            return 1;
        }
    }

    if (valid0 == 0u) {
        if (r->locked == 0u) return 0;
        /* R9 Fix #3: rec0 is non-bird/empty (Run #20 cand[6] had rec[0].cls=4
         * while rec[1]/rec[2] were the locked live Bird).  The cand26 rescue
         * above already failed, so do NOT coast yet: fall through into the
         * rec[1..3] alias scan below and promote a matching locked-bird alias
         * into rec[0].  b2_reid_coast() is still the fallback when neither
         * cand26 nor any alias matches. */
        alias_promote = 1u;
    } else if (r->locked == 0u) {
        /* Rule 10 eye-priority promotion before the first lock: only when
         * rec0 has no live P3 but a class-1 alias carries a strong P3. */
        if (b2_p3_active(rec0, 0) == 0) {
            for (k = 1u; k <= Z8P_R3_SWAP_MAX_K; k++) {
                recw = (uint8_t *)raw + (uint64_t)k * Z8P_B2P_BIRD_REC_BYTES;
                if (b2_p3_active(recw, &p3s) != 0 &&
                    p3s >= Z8P_R3_EYE_SCORE_MIN &&
                    b2_swap_rule(rec0, recw, header_seq) != 0) {
                    b2_sample_p3(c, r->p3_box_before, &r->p3_ptr_before);
                    b2_swap_repair((uint8_t *)rec0, recw, header_seq);
                    b2_sample_p3(c, r->p3_box_after, &r->p3_ptr_after);
                    r->eye_promotes++;
                    r->last_k = k;
                    break;
                }
            }
        }
        if (b2_reid_lock(c, rec0, header_seq, now_ms) == 0) return 0;
        /* FIX #2: the first lock is also the first saved prototype. */
        b2_reid_save(r, rec0, r->cx, r->cy);
        b2_hist_req_publish(c, ctx, header_seq, now_ms);
        return 1;
    }

    r->px = (int32_t)predict_x;
    r->py = (int32_t)predict_y;
    if (b2_hist_snapshot(c, bins, boxes, &count, &age) != 0 &&
        age <= Z8P_R3_HIST_FRESH_MS) {
        have_hist = 1u;
        r->hist_ready = 1u;
        r->hist_ms = now_ms - age;
        /* FIX #3: learn the locked bird's own prototype from the histogram
         * row that spatially matches the tracked box (box[0] on lock). */
        if (r->proto_valid == 0u) {
            int hi = b2_proto_row(r, boxes, count, (uint32_t)r->cx,
                                  (uint32_t)r->cy, r->body_w, r->body_h);
            if (hi >= 0) b2_proto_bootstrap(r, bins, hi);
        }
    }
    recs = 1u + alias_count;
    if (recs > Z8P_R3_BIRD_SCAN) recs = Z8P_R3_BIRD_SCAN;

    for (k = 0u; k < recs && k <= Z8P_R3_SWAP_MAX_K; k++) {
        const uint8_t *rec = raw + (uint64_t)k * Z8P_B2P_BIRD_REC_BYTES;
        uint32_t cx, cy, w, h, score, i, dsp, scale, app = 0u;
        uint32_t eye = 0u, cost;
        uint64_t key;
        int32_t dx, dy;
        int32_t ddx, ddy;

        /* R9 Fix #3: rec0 is a foreign record, only the aliases can carry the
         * locked bird; never treat rec0 as a candidate in that frame. */
        if (alias_promote != 0u && k == 0u) continue;
        cand_part = 0u;
        if (k == 0u) {
            if (b2_target_box(rec, &cx, &cy, &w, &h, &cand_part) == 0) {
                continue;
            }
            score = b2_load32(rec + 0x1Cu);
        } else if (b2_record_eligible(rec, header_seq, &cx, &cy, &w, &h,
                                      &score, &cand_part) == 0) {
            continue;
        }
        key = b2_box_key(cx, cy, w, h);
        for (i = 0u; i < nseen; i++) {
            if (seen_keys[i] == key) break;
        }
        if (i != nseen) continue;
        if (nseen < 4u) seen_keys[nseen++] = key;
        dx = (int32_t)cx - (int32_t)predict_x;
        dy = (int32_t)cy - (int32_t)predict_y;
        ddx = dx < 0 ? -dx : dx;
        ddy = dy < 0 ? -dy : dy;
        /* R9 Fix #2: 180 px-floored spatial reference (was body_w, which a
         * P3 head/eye lock collapsed to 71 px). */
        dsp = ((uint32_t)b2_isqrt32((uint32_t)(ddx * ddx + ddy * ddy)) *
               256u) / dsp_ref;
        if (dsp > Z8P_R3_DSP_GATE_Q8) {
            r->rejects++;
            continue;
        }
        {
            int32_t sw = (int32_t)((w * 256u) / (r->body_w ? r->body_w : 1u))
                         - 256;
            int32_t sh = (int32_t)((h * 256u) / (r->body_h ? r->body_h : 1u))
                         - 256;
            uint32_t asw = (uint32_t)(sw < 0 ? -sw : sw);
            uint32_t ash = (uint32_t)(sh < 0 ? -sh : sh);
            scale = (asw + ash + 1u) / 2u;
        }
        if (cand_part != r->locked_part) {
            /* R9 Fix #2: the same bird temporarily flipped between its P3
             * head/eye box and its P0 body box.  That is not a scale jump:
             * do not reject on scale (spatial + appearance still gate it)
             * and adopt the new part size directly below. */
            scale = 0u;
        } else if (cand_part == 3u && r->locked_part == 3u &&
                   w < 240u && r->body_w < 240u) {
            /* Bug A: a 21x22 eye and a 72x65 head are both P3, so an eye/
             * head scale mismatch must not reject the same locked P3. */
            scale = 0u;
        } else if (scale > Z8P_R3_SCALE_GATE_Q8) {
            r->rejects++;
            continue;
        }
        if (have_hist != 0u) {
            /* FIX #3: compare EVERY candidate against the locked bird's own
             * prototype histogram, never against bins[0] (rec[0] may already
             * have jumped to a different bird).  Before the first prototype
             * exists the row-0 histogram is the bootstrap reference. */
            const uint16_t *ref = (r->proto_valid != 0u)
                                      ? r->proto_hist : bins[0];
            int hi = b2_hist_find(boxes, count, cx, cy, w, h, 0u);
            if (hi >= 0) {
                app = (b2_hist_l1(ref, bins[hi]) * 256u + 256u) / 512u;
                if (app > Z8P_R3_APP_GATE_Q8) {
                    r->rejects++;
                    continue;
                }
            }
        }
        if (k == 0u) {
            if (b2_p3_active(rec, 0) != 0) eye = 1u;
        } else if (b2_p3_active(rec, 0) != 0) {
            eye = 1u;
        }
        cost = b2_reid_cost(dsp, scale, app, score, eye);
        if (cost < best_cost) {
            best_cost = cost;
            best_k = k;
            best_cx = cx; best_cy = cy; best_w = w; best_h = h;
            best_score = score; best_dsp = dsp; best_scale = scale;
            best_app = app; best_eye = eye; best_part = cand_part;
            best_hi = (have_hist != 0u)
                          ? b2_hist_find(boxes, count, cx, cy, w, h, 0u) : -1;
        }
    }
    (void)best_cost;
    if (best_k != 0xFFFFFFFFu) {
        uint32_t was_coast = (dt > 50u) ? 1u : 0u;
        if (best_k != 0u) {
            recw = (uint8_t *)raw + (uint64_t)best_k * Z8P_B2P_BIRD_REC_BYTES;
            if (alias_promote != 0u) {
                /* R9 Fix #3: rec0 is a non-bird record, so the unlocked
                 * b2_swap_rule() precondition (rec0.cls == 1) cannot apply.
                 * rec[best_k] was already validated by b2_record_eligible()
                 * (seq, cls == 1, valid != 0, type 2/7), so promote it. */
                b2_sample_p3(c, r->p3_box_before, &r->p3_ptr_before);
                b2_swap_repair((uint8_t *)rec0, recw, header_seq);
                b2_sample_p3(c, r->p3_box_after, &r->p3_ptr_after);
                r->swaps++;
                r->last_k = best_k;
            } else if (b2_swap_rule(rec0, recw, header_seq) == 0) {
                r->rejects++;
                best_k = 0xFFFFFFFFu;
            } else {
                b2_sample_p3(c, r->p3_box_before, &r->p3_ptr_before);
                b2_swap_repair((uint8_t *)rec0, recw, header_seq);
                b2_sample_p3(c, r->p3_box_after, &r->p3_ptr_after);
                r->swaps++;
                r->last_k = best_k;
            }
        } else {
            r->last_k = 0u;
        }
        if (best_k != 0xFFFFFFFFu) {
            if (was_coast != 0u && r->rejects != 0u) r->coast_recoveries++;
            if (best_part != r->locked_part) {
                /* R9 Fix #2: P3<->P0 transition of the same bird.  Zero the
                 * stale velocity and snap to the new part; never EMA a P0
                 * body size into a P3 head/eye size. */
                r->vx = 0;
                r->vy = 0;
                r->cx = (int32_t)best_cx;
                r->cy = (int32_t)best_cy;
                r->body_w = best_w;
                r->body_h = best_h;
                r->locked_part = best_part;
            } else {
                if (dt != 0u) {
                    int32_t dx_v = (int32_t)best_cx - r->cx;
                    int32_t dy_v = (int32_t)best_cy - r->cy;
                    int32_t vmx = (dx_v > -12 && dx_v < 12) ? 0
                                  : (dx_v * 1000 / (int32_t)dt);
                    int32_t vmy = (dy_v > -12 && dy_v < 12) ? 0
                                  : (dy_v * 1000 / (int32_t)dt);
                    r->vx = b2_clamp32((3 * r->vx + 2 * vmx) / 5, -4000, 4000);
                    r->vy = b2_clamp32((3 * r->vy + 2 * vmy) / 5, -4000, 4000);
                    r->cx = b2_clamp32((3 * (int32_t)best_cx +
                                        2 * (int32_t)predict_x) / 5,
                                       0, (int32_t)Z8P_R3_SRC_W - 1);
                    r->cy = b2_clamp32((3 * (int32_t)best_cy +
                                        2 * (int32_t)predict_y) / 5,
                                       0, (int32_t)Z8P_R3_SRC_H - 1);
                } else {
                    r->cx = (int32_t)best_cx;
                    r->cy = (int32_t)best_cy;
                }
                if (r->body_w == 0u || r->body_h == 0u) {
                    r->body_w = best_w;
                    r->body_h = best_h;
                } else {
                    r->body_w = (17u * r->body_w + 3u * best_w + 10u) / 20u;
                    r->body_h = (17u * r->body_h + 3u * best_h + 10u) / 20u;
                }
            }
            r->seen_cv = z8p_read_cv();
            r->seen_ms = now_ms;
            r->last_dsp = (uint16_t)best_dsp;
            r->last_scale = (uint16_t)best_scale;
            r->last_app = (uint16_t)best_app;
            r->last_eye = (uint16_t)best_eye;
            r->last_score = best_score;
            /* FIX #3: gently EMA the prototype only for a low-distance match
             * of the locked bird itself. */
            if (have_hist != 0u && best_hi >= 0) {
                if (r->proto_valid == 0u) b2_proto_bootstrap(r, bins, best_hi);
                else b2_proto_ema(r, bins, best_hi);
            }
            /* FIX #2: remember this exact matched record as the coast source. */
            b2_reid_save(r, rec0, best_cx, best_cy);
            b2_hist_req_publish(c, ctx, header_seq, now_ms);
            return 1;
        }
    }

    if (alias_promote != 0u) {
        /* R9 Fix #3 fallback: neither cand26 nor rec[1..3] matched the locked
         * bird, so apply the unchanged R8 coast policy for a foreign rec0
         * (no reject counter on the coast-success path). */
        if (b2_reid_coast(st, (uint8_t *)rec0, header_seq, now_ms,
                          predict_x, predict_y) != 0) {
            return 0;
        }
        if (now_ms - r->seen_ms > Z8P_R3_COAST_MS) {
            r->rejects++;
            r->releases++;
            b2_reid_release(st);
        } else {
            r->px = (int32_t)predict_x;
            r->py = (int32_t)predict_y;
        }
        return 0;
    }

    r->rejects++;
    /* FIX #2: no candidate matched the locked bird.  Rewrite rec[0..3] from
     * the saved prototype while the 450 ms window is open; only a real
     * timeout releases the lock. */
    if (b2_reid_coast(st, (uint8_t *)rec0, header_seq, now_ms,
                      predict_x, predict_y) != 0) {
        return 0;
    }
    if (now_ms - r->seen_ms > Z8P_R3_COAST_MS) {
        r->releases++;
        b2_reid_release(st);
    } else {
        r->px = (int32_t)predict_x;
        r->py = (int32_t)predict_y;
    }
    return 0;
}
#else
__attribute__((noipa))
int z8p_b2_reid_step(struct z8p_control *c, const uint8_t *ctx,
                     uint32_t alias_count, uint32_t mode,
                     const uint8_t *cand26, const uint8_t *pool)
{
    (void)c; (void)ctx; (void)alias_count; (void)mode;
    (void)cand26; (void)pool;
    return 0;
}
#endif

/* Map a post-processor 2756x1836 centre-origin box into the 1024x680
 * LiveView preview.  The same integer map is used by both CPU1 consumers. */
static void b2_map_preview(uint32_t cx, uint32_t cy, uint32_t w, uint32_t h,
                           uint32_t *px, uint32_t *py,
                           uint32_t *pw, uint32_t *ph)
{
    *px = (cx * Z8P_CROP_SRC_W + Z8P_R3_SRC_W / 2u) / Z8P_R3_SRC_W;
    *py = (cy * Z8P_CROP_SRC_H + Z8P_R3_SRC_H / 2u) / Z8P_R3_SRC_H;
    *pw = (w * Z8P_CROP_SRC_W + Z8P_R3_SRC_W / 2u) / Z8P_R3_SRC_W;
    *ph = (h * Z8P_CROP_SRC_H + Z8P_R3_SRC_H / 2u) / Z8P_R3_SRC_H;
    if (*pw < 2u) *pw = 2u;
    if (*ph < 2u) *ph = 2u;
}

/* Phase R10 Upgrade #4: People/Animal `land5` boxes arrive in the
 * FULL-SENSOR 8256x5504 coordinate space, not the Bird post-processor's
 * 2756x1836 grid.  Run #21 measured P0 = (5255,1930,858x666); dividing that
 * by 2756 pushed the crop origin past x0 > 928, so land5_chain_select always
 * failed and land5_runs stayed 0.  This separate mapper leaves the Bird
 * histogram path above completely untouched. */
static void b2_map_preview_full(uint32_t cx, uint32_t cy, uint32_t w,
                                uint32_t h, uint32_t *px, uint32_t *py,
                                uint32_t *pw, uint32_t *ph)
{
    *px = (uint32_t)(((uint64_t)cx * Z8P_CROP_SRC_W +
                      Z8P_AF_FULL_W / 2u) / Z8P_AF_FULL_W);
    *py = (uint32_t)(((uint64_t)cy * Z8P_CROP_SRC_H +
                      Z8P_AF_FULL_H / 2u) / Z8P_AF_FULL_H);
    *pw = (uint32_t)(((uint64_t)w * Z8P_CROP_SRC_W +
                      Z8P_AF_FULL_W / 2u) / Z8P_AF_FULL_W);
    *ph = (uint32_t)(((uint64_t)h * Z8P_CROP_SRC_H +
                      Z8P_AF_FULL_H / 2u) / Z8P_AF_FULL_H);
    if (*pw < 2u) *pw = 2u;
    if (*ph < 2u) *ph = 2u;
}


/* ------------------------------------------------------------------ */
/* Phase R20 Feature 3: gated land5 -> P4.cx/cy human-eye handoff      */
/* ------------------------------------------------------------------ */
#define B2_L5_DENOM 4096u   /* land5 normalized Q12 coords in [0,1]       */

/* Convert one normalized-Q12 [0,1] landmark to a full-res pixel strictly
 * inside the expanded face crop (the 48x48 sampler's `(x0,y0,rw,rh)` preview
 * crop is the only spatial context land5 needs). */
static int b2_l5_eye_full(int32_t qx, int32_t qy, uint32_t x0, uint32_t y0,
                          uint32_t rw, uint32_t rh, uint32_t *ex,
                          uint32_t *ey)
{
    return z8p_r20_l5_eye(qx, qy, x0, y0, rw, rh, ex, ey);
}

/* Deterministic eye selection + 25% clamp.  Returns 1 only when every R20
 * gate holds.  The chosen eye is the one CLOSER to Nikon's current P4 centre,
 * so the writeback can never jump from the left eye to the right eye.
 * `(x0,y0,rw,rh)` is the PREVIEW crop the 48x48 sampler consumed; the eye is
 * back-projected to 8256x5504 full-sensor pixels by z8p_r20_l5_eye().
 * 04.64.00 BUG #1/#3: mode 0 OR mode 1 People, effective score
 * max(rec+0x1C, P4.score), crop-input priority P0 -> P1 -> P3 and the
 * 6..512 preview size band (close-up portraits / P1 bodies).
 * Firmware keeps this static (single caller -> inlinable); the host suite
 * exports the identical body under its test name. */
#if defined(Z8_PROBE_HOST_TEST) || defined(Z8_PROBE_PARTB_TEST)
int z8p_b2_test_land5_target(const uint8_t *snap, const int32_t *pts,
                             uint32_t x0, uint32_t y0, uint32_t rw,
                             uint32_t rh, uint32_t *tx, uint32_t *ty,
                             uint32_t *p4w, uint32_t *p4h)
{
    const uint8_t *rec;
    uint32_t pcx, pcy, pw, ph, p4score = 0u, score, eff;
    uint32_t fcx, fcy, fw, fh, fpx, fpy, fpw, fph;
    uint32_t ex0 = 0u, ey0 = 0u, ex1 = 0u, ey1 = 0u;
    uint32_t ex, ey, d0, d1, lim;
    uint32_t fx0, fx1, fy0, fy1;
    int32_t dx, dy;

    if (snap == 0 || pts == 0) return 0;
    rec = snap + 0x10u;
    if (b2_load32(snap) > 1u) return 0;               /* mode 0/1 People */
    /* 04.64.00: People are type-agnostic.  The inherited Bird gate
     * (rec.type == 2) rejected 419/419 real Z8 People frames; People are now
     * identified ONLY by the live class/valid pair below.  Bird and Animal
     * keep their own strict type==2 gates. */
    if (b2_load32(rec + 0x14u) != 1u) return 0;       /* class 1 only   */
    if (b2_load32(rec + 0x18u) == 0u) return 0;       /* valid != 0     */
    if (b2_part_box_ppl(rec, 4u, &pcx, &pcy, &pw, &ph, &p4score) == 0) {
        return 0;
    }
    if (pw < 24u || ph < 24u) return 0;               /* P4 eye active  */
    /* 04.64.00 BUG #3: the real Z8 s=4 fixture has rec+0x1C == 1 while
     * P4.score == 871; the effective score is the maximum of the two. */
    score = b2_load16(rec + 0x1Cu);
    eff = (score >= p4score) ? score : p4score;
    if (eff < 150u) return 0;
    if (rw < 8u || rh < 8u || x0 + rw > Z8P_CROP_SRC_W ||
        y0 + rh > Z8P_CROP_SRC_H) return 0;
    /* A valid P0 head/P1 body/P3 eye box must map into the 6..512
     * preview-pixel band.  P0 wins whenever it is active (the People
     * selector order). */
    if (b2_part_box_ppl(rec, 0u, &fcx, &fcy, &fw, &fh, 0) == 0) {
        if (b2_part_box_ppl(rec, 1u, &fcx, &fcy, &fw, &fh, 0) == 0) {
            if (b2_part_box_ppl(rec, 3u, &fcx, &fcy, &fw, &fh, 0) == 0) {
                return 0;
            }
        }
    }
    b2_map_preview_full(fcx, fcy, fw, fh, &fpx, &fpy, &fpw, &fph);
    if (fpw < 6u || fpw > 512u || fph < 6u || fph > 512u) return 0;

    if (b2_l5_eye_full(pts[0], pts[1], x0, y0, rw, rh,
                       &ex0, &ey0) == 0) return 0;
    if (b2_l5_eye_full(pts[2], pts[3], x0, y0, rw, rh,
                       &ex1, &ey1) == 0) return 0;
    d0 = (ex0 >= pcx ? ex0 - pcx : pcx - ex0) +
         (ey0 >= pcy ? ey0 - pcy : pcy - ey0);
    d1 = (ex1 >= pcx ? ex1 - pcx : pcx - ex1) +
         (ey1 >= pcy ? ey1 - pcy : pcy - ey1);
    ex = (d0 <= d1) ? ex0 : ex1;
    ey = (d0 <= d1) ? ey0 : ey1;

    /* 04.64.00 Fix #3: gentle 25% (pw >> 2) clamp instead of 45%.  When Nikon
     * already has an ACTIVE P4 eye box, land5 only performs surgical
     * sub-eye pupil centring; it can never yank P4 off the eye during an
     * extreme head-whip.  Zero division. */
    lim = pw >> 2;
    dx = (int32_t)ex - (int32_t)pcx;
    dy = (int32_t)ey - (int32_t)pcy;
    if (dx > (int32_t)lim) dx = (int32_t)lim;
    else if (dx < -(int32_t)lim) dx = -(int32_t)lim;
    if (dy > (int32_t)lim) dy = (int32_t)lim;
    else if (dy < -(int32_t)lim) dy = -(int32_t)lim;
    dx += (int32_t)pcx;
    dy += (int32_t)pcy;
    if (dx < 0 || dy < 0 || (uint32_t)dx >= Z8P_AF_FULL_W ||
        (uint32_t)dy >= Z8P_AF_FULL_H) {
        return 0;
    }
    /* 04.64.00 BUG #1: the crop bounds are FULL-SENSOR too.  x0*129/16 and
     * y0*33154/4096 are exactly the same back-projection the eye used, with
     * floor/ceil so a landmark at the crop edge is still accepted. */
    fx0 = (x0 * 129u) >> 4;
    fx1 = ((x0 + rw) * 129u + 15u) >> 4;
    fy0 = (uint32_t)(((uint64_t)y0 * 33154ull) >> 12);
    fy1 = (uint32_t)(((uint64_t)(y0 + rh) * 33154ull + 4095ull) >> 12);
    /* One unsigned range test per axis: a value below fx0 wraps huge. */
    if ((uint32_t)(dx - (int32_t)fx0) > fx1 - fx0 ||
        (uint32_t)(dy - (int32_t)fy0) > fy1 - fy0) {
        return 0;
    }
    if (tx) *tx = (uint32_t)dx;
    if (ty) *ty = (uint32_t)dy;
    if (p4w) *p4w = pw;
    if (p4h) *p4h = ph;
    return 1;
}
#endif /* Z8_PROBE_HOST_TEST || Z8_PROBE_PARTB_TEST */

/* 04.64.00 Upgrade 1: pure-integer anti-tree-bark eye visibility score on
 * the live 48x48 RGB land5 crop.  Human eyes are a horizontal structure
 * (brow / upper lid / dark iris / sclera / lower lid) so the vertical
 * luminance gradient dominates; vertical tree-bark grooves produce the
 * opposite `grad_x >> grad_y` signature.  Zero FP/SIMD, zero division,
 * zero extra RAM.
 *
 * 04.64.00 BUG #2 (real-Z8 smoking gun): qx/qy are NORMALIZED [0,1] Q12
 * (0..4096), NOT 48x48 pixel Q12.  The old `(uint32_t)qx >> 12` turned every
 * real landmark (e.g. 1597) into pixel 0 and the `ix < 4` gate then rejected
 * 100% of no-P4 frames (`synth_pub == 0`).  The Q12 -> 48x48 index is an
 * exact round: (q * 48 + 2048) >> 12.
 *
 * Returns the computed `grad_y` even when the patch is rejected by the 5x5
 * visibility/orientation gate, so the Z8BRPPL.BIN `vis_gate_fail` trace slots
 * carry the real gradients instead of 0,0.  `*ok` is 1 only on a pass. */
static uint32_t b2_l5_eye_vis(const uint8_t *rgb, int32_t qx, int32_t qy,
                              int *ok)
{
    uint32_t ix, iy, px, py, gx = 0u, gy = 0u;

    *ok = 0;
    if (rgb == 0 || qx < 0 || qy < 0 ||
        (uint32_t)qx > B2_L5_DENOM || (uint32_t)qy > B2_L5_DENOM) {
        return 0u;
    }
    ix = (((uint32_t)qx * 48u) + 2048u) >> 12;
    iy = (((uint32_t)qy * 48u) + 2048u) >> 12;
    if (ix < 4u || ix > 43u || iy < 4u || iy > 34u) return 0u;
    for (py = iy - 2u; py <= iy + 2u; py++) {
        for (px = ix - 2u; px <= ix + 2u; px++) {
            const uint8_t *p = rgb + ((uint64_t)py * 48u + px) * 3u;
            const uint8_t *pu = p - 3u * 48u;
            const uint8_t *pd = p + 3u * 48u;
            const uint8_t *pl = p - 3u;
            const uint8_t *pr = p + 3u;
            uint32_t yu = ((uint32_t)pu[0] + 2u * pu[1] + pu[2]) >> 2;
            uint32_t yd = ((uint32_t)pd[0] + 2u * pd[1] + pd[2]) >> 2;
            uint32_t yl = ((uint32_t)pl[0] + 2u * pl[1] + pl[2]) >> 2;
            uint32_t yr = ((uint32_t)pr[0] + 2u * pr[1] + pr[2]) >> 2;
            gy += (yu >= yd) ? yu - yd : yd - yu;
            gx += (yl >= yr) ? yl - yr : yr - yl;
        }
    }
    if (gy < 180u || gy * 4u < gx * 3u) return gy;
    *ok = 1;
    return gy;
}

/* CPU1 -> CPU0 publication (single writer CPU1).
 *
 * 04.64.00 Native-Eye Yield: REFINE_P4 is retired.  If Nikon already has an
 * active native P4 (or P3 fallback eye) this function clears any stale flag
 * and returns without publishing anything.
 *
 * Case B (SYNTH_P4, no active native eye): anti-bark visibility gate on the
 * real 48x48 crop; the passing eye with the higher grad_y wins, and nothing
 * is published when both eyes fail (no false eye box on pure bark).  The
 * crop anchor is P0 head -> P1 body -> P3 eye. */
/* Descriptor flag word for a Nikon part slot (0 = active primary,
 * 512 = valid secondary, 1 = inactive/empty). */
static uint32_t b2_part_flag(const uint8_t *rec, uint32_t slot)
{
    return b2_load16(rec + 0x24u + 0x14u * slot + 0x0Au);
}

/* Anchor-part score + flag==512 evidence for the People probe. */
static void b2_ppl_note_part(const uint8_t *rec, uint32_t slot)
{
    uint32_t flag = b2_part_flag(rec, slot);
    if (flag == 512u) z8p_ppl_count(Z8P_PPLC_FLAG512);
    if (slot == 3u) z8p_ppl_count(Z8P_PPLC_P3);
    else if (slot == 0u) z8p_ppl_count(Z8P_PPLC_P0);
    else if (slot == 1u) z8p_ppl_count(Z8P_PPLC_P1);
    else if (slot == 4u) z8p_ppl_count(Z8P_PPLC_P4);
}

static void b2_land5_publish(z8p_control_t *c, const uint8_t *snap,
                             const uint8_t *rgb, const int32_t *pts,
                             uint32_t x0, uint32_t y0,
                             uint32_t rw, uint32_t rh, uint64_t cv)
{
    z8p_r20_af_state_t *st = &c->af.r20;
    const uint8_t *rec;
    uint32_t tx = 0u, ty = 0u, pw = 0u, ph = 0u;
    uint32_t pcx = 0u, pcy = 0u, p4score = 0u;
    uint32_t p3score = 0u;
    uint32_t acx = 0u, acy = 0u, aw = 0u, ah = 0u;
    uint32_t zone_bits, score, aslot = 0u, ascore = 0u, eff;
    uint32_t g0 = 0u, g1 = 0u;
    uint32_t mode, cls, fail = 0u, fslot = 0u;

    if (snap == 0 || pts == 0) return;
    rec = snap + 0x10u;
    mode = b2_load32(snap);
    cls = b2_load32(rec + 0x14u);
    score = b2_load16(rec + 0x1Cu);
    /* 04.64.00: accept the real `mode == 1, cls == 1` People frames
     * (85-90% of the real Z8 stream) and, whatever the outcome, always
     * leave one trace slot for a People frame.  People are TYPE-AGNOSTIC:
     * `cls == 1 && valid != 0` is the only admission rule.  `cls == 2`
     * (Animal) and every other class are rejected before anything is
     * published; Bird/Animal keep their own strict rec.type == 2 gates. */
    /* 04.64.00: no rec.type gate on People; class + valid decide. */
    if (mode > 1u || cls != 1u || b2_load32(rec + 0x18u) == 0u) {
        if (cls != 1u) return;
        fail = Z8P_PPL_A_EARLY;
        fslot = 4u;
        goto fail_out;
    }
    zone_bits = st->land5_flags &
                (Z8P_R20_L5_ZONE_MASK << Z8P_R20_L5_ZONE_SHIFT);

    /* 04.64.00 Native-Eye Yield: REFINE_P4 is retired in production.  When
     * Nikon already has an active native eye (P4, or P3 as the fallback eye
     * slot) there is NOTHING for CPU1 to publish: never refine a native P4,
     * because a 1.24x P0 crop saturates land5 to (+69,+69) and breaks the
     * 20 fps burst tracker association.  Clear any stale pending flag and
     * return without touching the trace ring. */
    if (b2_part_box_ppl(rec, 4u, &pcx, &pcy, &pw, &ph, &p4score) != 0 &&
        pw >= 24u && ph >= 24u) {
        eff = (score >= p4score) ? score : p4score;
        if (eff >= 150u) {
            st->land5_flags = 0u;
            return;
        }
    }
    if (b2_part_box_ppl(rec, 3u, &pcx, &pcy, &pw, &ph, &p3score) != 0 &&
        pw >= 24u && ph >= 24u) {
        eff = (score >= p3score) ? score : p3score;
        if (eff >= 150u) {
            st->land5_flags = 0u;
            return;
        }
    }

    /* Case B (SYNTH_P4).  BUG #3: real-Z8 slot semantics make P0 head the
     * crop input, P1 body the tree-occlusion fallback and P3 the last
     * resort; when P4 is absent/inactive this runs whether or not P3 is
     * active (the old code only ever anchored on P3 first).  The confidence
     * gate is max(rec+0x1C, anchor.score) so the real-camera tree-occluded
     * body-only frame (rec score == 1, P1.score == 806) is accepted. */
    if (b2_ppl_anchor(rec, &acx, &acy, &aw, &ah, &ascore, &aslot) == 0) {
        fail = Z8P_PPL_A_ANCHOR;
        fslot = 0u;
        goto fail_out;
    }
    if (aw == 0u || ah == 0u) {
        fail = Z8P_PPL_A_ANCHOR;
        fslot = aslot;
        goto fail_out;
    }
    eff = (score >= ascore) ? score : ascore;
    if (eff < 150u) {
        fail = Z8P_PPL_A_EARLY;
        fslot = aslot;
        goto fail_out;
    }
    {
        int ok0 = 0, ok1 = 0;

        g0 = b2_l5_eye_vis(rgb, pts[0], pts[1], &ok0);
        g1 = b2_l5_eye_vis(rgb, pts[2], pts[3], &ok1);
        if (ok0 == 0 && ok1 == 0) {
            z8p_ppl_count(Z8P_PPLC_VISFAIL);
            fail = Z8P_PPL_A_VIS_FAIL;
            fslot = aslot;
            goto fail_out;
        }
        if (ok0 != 0 && (ok1 == 0 || g0 >= g1)) {
            if (b2_l5_eye_full(pts[0], pts[1], x0, y0, rw, rh,
                               &tx, &ty) == 0) {
                fail = Z8P_PPL_A_TARGET;
                fslot = aslot;
                goto fail_out;
            }
        } else {
            if (b2_l5_eye_full(pts[2], pts[3], x0, y0, rw, rh,
                               &tx, &ty) == 0) {
                fail = Z8P_PPL_A_TARGET;
                fslot = aslot;
                goto fail_out;
            }
        }
    }
    if (tx >= Z8P_AF_FULL_W || ty >= Z8P_AF_FULL_H) {
        fail = Z8P_PPL_A_TARGET;
        fslot = aslot;
        goto fail_out;
    }
    b2_ppl_note_part(rec, aslot);
    st->land5_flags = 0u;
    b2_dmb();
    st->land5_seq = b2_load32(snap + 0x04u);
    st->land5_eye_x = (uint16_t)tx;
    st->land5_eye_y = (uint16_t)ty;
    st->land5_p4cx = (uint16_t)acx;
    st->land5_p4cy = (uint16_t)acy;
    st->land5_p4w = (uint16_t)aw;
    st->land5_p4h = (uint16_t)ah;
    st->land5_cv = cv;
    b2_dmb();
    st->land5_flags = Z8P_R20_L5_FLAG_SYNTH | zone_bits;
    b2_dmb();
    z8p_ppl_count(Z8P_PPLC_SYNTHPUB);
    z8p_ppl_trace(Z8P_PPL_B_APPLY, snap, Z8P_PPL_A_SYNTH_PUB, aslot,
                  score, b2_load32(snap + 0x08u), g0, g1, 0u,
                  (int32_t)tx - (int32_t)acx, (int32_t)ty - (int32_t)acy,
                  tx, ty);
    z8p_ppl_trace(Z8P_PPL_B_PEEK, snap, Z8P_PPL_A_PEEK, aslot,
                  score, b2_load32(snap + 0x08u), g0, g1, 0u,
                  (int32_t)tx - (int32_t)acx, (int32_t)ty - (int32_t)acy,
                  tx, ty);
    return;

fail_out:
    /* 04.64.00 BUG #4: one shared tail so every early rejection still
     * records part evidence + a trace slot.  `land5_runs > 0` can therefore
     * never coexist with `trace_slots == 0` on a real Z8.
     * 04.64.00 Fix #2: g0/g1 hold the REAL 5x5 gradients on the vis-gate
     * path, so a `vis_gate_fail` slot now carries grad_y0/grad_y1 instead of
     * the old hard-coded 0,0 (they stay 0 on every earlier rejection). */
    b2_ppl_note_part(rec, fslot);
    z8p_ppl_trace(Z8P_PPL_B_FAIL, snap, fail, fslot, score,
                  b2_load32(snap + 0x08u), g0, g1, 0u, 0, 0, 0u, 0u);
}

/* CPU0 apply.
 *
 * 04.64.00 Native-Eye Yield: ONLY SYNTH_P4 is ever written.  Path A
 * (REFINE_P4) is removed completely so CPU0 NEVER mutates an existing native
 * P4.  If a synthetic target is pending but EITHER P4 or P3 has become live
 * again, the flag is cleared immediately and the recovered native eye wins.
 * A drift_drop also clears the stale flag so it cannot be re-applied.
 *
 * SYNTH_P4: the relative offset from the published anchor (P0 -> P1 -> P3)
 * is applied to the LIVE anchor centre, then the synthetic P4 is written at
 * the refined eye.  The anchor confidence gate is max(rec+0x1C, anchor.score),
 * so body-only P1 with score 806 passes.
 *
 * Freshness is 60 ms: at 20 fps a 150 ms old eye is 3 frames stale. */
#if Z8P_LAND5_ENABLED || defined(Z8_PROBE_HOST_TEST) || defined(Z8_PROBE_PARTB_TEST)
int z8p_b2_land5_apply(z8p_control_t *c, uint8_t *result)
{
    z8p_r20_af_state_t *st;
    const uint8_t *rec;
    uint32_t pcx, pcy, pw, ph, tx, ty, flags;
    uint32_t acx = 0u, acy = 0u, aw = 0u, ah = 0u;
    uint32_t aslot = 0u, ascore = 0u, score, eff, ew, age_ms;
    uint64_t now, ticks;
    int32_t dx, dy;
    int32_t nx, ny;

    if (c == 0 || result == 0) return 0;
    if (b2_load32(result) > 1u) return 0;             /* mode 0/1 only  */
    if (!z8p_b2_ptr_ok(c, (uint64_t)(uintptr_t)result, 0x110u)) return 0;
    st = &c->af.r20;
    flags = st->land5_flags;
    if ((flags & Z8P_R20_L5_FLAG_MASK) == 0u) return 0;
    rec = result + 0x10u;
    /* 04.64.00: no rec.type gate on People; class + valid decide. */
    if (b2_load32(rec + 0x14u) != 1u) return 0;       /* class 1 only   */
    if (b2_load32(rec + 0x18u) == 0u) return 0;
    now = z8p_read_cv();
    ticks = b2_ms_ticks(c, 60u);
    age_ms = 0u;
    if (now >= st->land5_cv) {
        uint64_t age = now - st->land5_cv;
        if (age > ticks) {
            st->land5_flags = 0u;
            z8p_ppl_count(Z8P_PPLC_STALE);
            z8p_ppl_trace(Z8P_PPL_B_FAIL, result, Z8P_PPL_A_STALE, 0u,
                          b2_load16(rec + 0x1Cu), b2_load32(result + 0x08u),
                          0u, 0u, 0u, 0, 0, 0u, 0u);
            return 0;
        }
        age_ms = (uint32_t)((age * 1000ull) /
                            (c->cntfrq ? c->cntfrq : 62500000ull));
    }
    {
        uint8_t *ws = z8p_ppl_ws();
        if (ws != 0) {
            volatile uint32_t *am = (volatile uint32_t *)(void *)
                (ws + Z8P_PPL_H_C_AGEMAX);
            volatile uint32_t *as = (volatile uint32_t *)(void *)
                (ws + Z8P_PPL_H_C_AGESUM);
            if (age_ms > *am) *am = age_ms;
            *as += age_ms;
        }
    }

    /* 04.64.00 Native-Eye Yield: the ONLY write path is SYNTH_P4.
     * REFINE_P4 is retired completely, so CPU0 can NEVER mutate Nikon's
     * native P4 during a 20 fps RAW burst. */
    if ((flags & Z8P_R20_L5_FLAG_SYNTH) == 0u) return 0;
    {
        int p4_live, p3_live;

        p4_live = (b2_part_box_ppl(rec, 4u, &pcx, &pcy, &pw, &ph, 0) != 0 &&
                   pw >= 24u && ph >= 24u) ? 1 : 0;
        p3_live = (b2_part_box_ppl(rec, 3u, &pcx, &pcy, &pw, &ph, 0) != 0 &&
                   pw >= 24u && ph >= 24u) ? 1 : 0;
        /* A recovered native eye wins immediately: clear the stale synthetic
         * flag so it can never linger or be re-applied four times. */
        if (p4_live != 0 || p3_live != 0) {
            st->land5_flags = 0u;
            return 0;
        }
    }
    score = b2_load16(rec + 0x1Cu);
    if (b2_ppl_anchor(rec, &acx, &acy, &aw, &ah, &ascore, &aslot) == 0) {
        return 0;
    }
    eff = (score >= ascore) ? score : ascore;
    if (eff < 150u) return 0;
    if (aw == 0u || ah == 0u) return 0;
    if ((acx >= st->land5_p4cx ? acx - st->land5_p4cx :
         st->land5_p4cx - acx) > aw ||
        (acy >= st->land5_p4cy ? acy - st->land5_p4cy :
         st->land5_p4cy - acy) > ah ||
        (aw >= st->land5_p4w ? aw - st->land5_p4w :
         st->land5_p4w - aw) * 2u > st->land5_p4w) {
        z8p_ppl_count(Z8P_PPLC_DRIFT);
        z8p_ppl_trace(Z8P_PPL_B_FAIL, result, Z8P_PPL_A_DRIFT, aslot,
                      score, b2_load32(result + 0x08u), 0u, 0u, age_ms,
                      0, 0, 0u, 0u);
        /* Remove the drifted payload immediately: otherwise the same stale
         * synthetic target would produce 4x repeated drift_drop traces. */
        st->land5_flags = 0u;
        return 0;
    }
    b2_ppl_note_part(rec, aslot);
    ew = (aslot == 3u) ? (aw / 4u)
                      : ((aslot == 0u) ? (aw / 6u) : (aw / 8u));
    if (ew < 48u) ew = 48u;
    else if (ew > 256u) ew = 256u;
    /* Translation-invariant relative offset: published eye minus the
     * anchor centre that was live when land5 ran, added to the anchor
     * centre that is live on THIS frame. */
    dx = (int32_t)st->land5_eye_x - (int32_t)st->land5_p4cx;
    dy = (int32_t)st->land5_eye_y - (int32_t)st->land5_p4cy;
    nx = (int32_t)acx + dx;
    ny = (int32_t)acy + dy;
    if (nx < 0) nx = 0;
    else if (nx >= (int32_t)Z8P_AF_FULL_W) nx = (int32_t)Z8P_AF_FULL_W - 1;
    if (ny < 0) ny = 0;
    else if (ny >= (int32_t)Z8P_AF_FULL_H) ny = (int32_t)Z8P_AF_FULL_H - 1;
    tx = (uint32_t)nx;
    ty = (uint32_t)ny;
    score = b2_load16(rec + 0x1Cu);
    if (score < 400u) score = 400u;
    {
        uint32_t *p4 = (uint32_t *)(void *)(rec + 0x74u);
        if (((uintptr_t)p4 & 3ull) != 0ull) return 0;
        *(volatile uint32_t *)(void *)(p4 + 0u) = tx | (ty << 16);
        *(volatile uint32_t *)(void *)(p4 + 1u) = ew | (ew << 16);
        *(volatile uint32_t *)(void *)(p4 + 2u) = score | (0u << 16);
    }
    b2_dmb();
    st->land5_flags = 0u;
    st->land5_applied++;
    z8p_ppl_count(Z8P_PPLC_SYNTHAPP);
    z8p_ppl_trace(Z8P_PPL_B_APPLY, result, Z8P_PPL_A_SYNTH_APP, aslot,
                  b2_load16(rec + 0x1Cu), b2_load32(result + 0x08u),
                  0u, 0u, age_ms, dx, dy, tx, ty);
    return 1;
}
#else
/* Release 04.68: production NP2K 0x1F supersedes legacy land5.  Keep the
 * public symbol (link audit + callers) but compile the whole CPU1 crop/infer
 * body out of the 128 KiB cave. */
__attribute__((noinline)) int z8p_b2_land5_apply(z8p_control_t *c,
                                                 uint8_t *result)
{
    (void)c;
    (void)result;
    return 0;
}
#endif

/* Host / Part B unit-test exports.  They are compiled ONLY for the two test
 * harnesses so the production one-caller b2_land5_publish stays inlined and
 * the release cave is not perturbed. */
#if defined(Z8_PROBE_HOST_TEST) || defined(Z8_PROBE_PARTB_TEST)
uint32_t z8p_b2_test_l5_eye_vis(const uint8_t *rgb, int32_t qx, int32_t qy,
                                int32_t *ok)
{
    int o = 0;
    uint32_t gy = b2_l5_eye_vis(rgb, qx, qy, &o);

    if (ok != 0) *ok = (int32_t)o;
    return gy;
}

int z8p_b2_test_land5_publish(struct z8p_control *cc, const uint8_t *snap,
                              const uint8_t *rgb, const int32_t *pts,
                              uint32_t x0, uint32_t y0, uint32_t rw,
                              uint32_t rh, uint64_t cv)
{
    z8p_control_t *c = (z8p_control_t *)cc;

    if (c == 0) return 0;
    b2_land5_publish(c, snap, rgb, pts, x0, y0, rw, rh, cv);
    return ((c->af.r20.land5_flags & Z8P_R20_L5_FLAG_MASK) != 0u) ? 1 : 0;
}
#endif

/* ------------------------------------------------------------------ */
/* Phase R20 Feature 4: bounded velocity-coast highres track (CPU0)    */
/* ------------------------------------------------------------------ */
#define B2_R20_HR_SEQ_MASK  0xFFFFFF00u

static uint32_t b2_hr_run(const z8p_control_t *c)
{
    return c->b2p.r20hr.flags & Z8P_R20_HR_SYNTH_RUN_MASK;
}

static void b2_hr_set_flags(z8p_control_t *c, uint32_t mode, uint32_t cls,
                            uint32_t track, uint32_t run)
{
    uint32_t f = c->b2p.r20hr.flags & B2_R20_HR_SEQ_MASK;

    if (track != 0u) f |= Z8P_R20_HR_TRACK_VALID;
    f |= (run & Z8P_R20_HR_SYNTH_RUN_MASK);
    f |= ((mode & 3u) << Z8P_R20_HR_MODE_SHIFT) & Z8P_R20_HR_MODE_MASK;
    f |= ((cls & 7u) << Z8P_R20_HR_CLASS_SHIFT) & Z8P_R20_HR_CLASS_MASK;
    c->b2p.r20hr.flags = f;
}

/* Best real Bird/Animal box mapped to 1024x680 preview pixels.  mode 2 uses
 * P3 then P0; mode 1/class 2 uses P0, then P4, then P1. */
static int b2_hr_real_box(const uint8_t *result, uint32_t mode,
                          uint32_t *px, uint32_t *py,
                          uint32_t *pw, uint32_t *ph)
{
    const uint8_t *rec = result + 0x10u;
    uint32_t cx = 0u, cy = 0u, w = 0u, h = 0u;
    static const uint8_t bird[2] = {3u, 0u};
    static const uint8_t animal[3] = {0u, 4u, 1u};
    const uint8_t *order;
    uint32_t n, i;

    if (mode == 2u) {
        order = bird;
        n = 2u;
    } else if (mode == 1u) {
        order = animal;
        n = 3u;
    } else {
        return 0;
    }
    for (i = 0u; i < n; i++) {
        if (b2_part_box(rec, order[i], &cx, &cy, &w, &h, 0) != 0) {
            uint32_t fx = 0u, fy = 0u, fw = 0u, fh = 0u;
            b2_map_preview_full(cx, cy, w, h, &fx, &fy, &fw, &fh);
            if (fw < 2u) fw = 2u;
            if (fh < 2u) fh = 2u;
            *px = fx; *py = fy; *pw = fw; *ph = fh;
            return 1;
        }
    }
    return 0;
}

/* Real NPU bird frame: update the bounded EMA track and reset synth_run.
 * The EMA is zero-division: v += ((dx<<4) - v) >> 2, clamped +-24*16. */
static void b2_hr_real(z8p_control_t *c, const uint8_t *result, uint32_t mode,
                       uint32_t cls, uint32_t px, uint32_t py,
                       uint32_t pw, uint32_t ph, uint32_t now_ms)
{
    uint32_t f = c->b2p.r20hr.flags;
    int32_t vx = 0, vy = 0;

    if ((f & Z8P_R20_HR_TRACK_VALID) != 0u) {
        uint32_t lx = c->b2p.r20hr.last_xy & 0xFFFFu;
        uint32_t ly = (c->b2p.r20hr.last_xy >> 16) & 0xFFFFu;
        int32_t dx = (int32_t)px - (int32_t)lx;
        int32_t dy = (int32_t)py - (int32_t)ly;
        vx = c->b2p.r20hr.vx_q4;
        vy = c->b2p.r20hr.vy_q4;
        vx += (((dx * 16) - vx) >> 2);
        vy += (((dy * 16) - vy) >> 2);
        if (vx > 24 * 16) vx = 24 * 16;
        if (vx < -24 * 16) vx = -24 * 16;
        if (vy > 24 * 16) vy = 24 * 16;
        if (vy < -24 * 16) vy = -24 * 16;
    }
    c->b2p.r20hr.last_xy = (px & 0xFFFFu) | ((py & 0xFFFFu) << 16);
    c->b2p.r20hr.last_wh = (pw & 0xFFFFu) | ((ph & 0xFFFFu) << 16);
    c->b2p.r20hr.last_seq = b2_load32(result + 0x04u);
    c->b2p.r20hr.vx_q4 = vx;
    c->b2p.r20hr.vy_q4 = vy;
    c->b2p.r20hr.last_ms = now_ms;
    b2_hr_set_flags(c, mode, cls, 1u, 0u);
}

/* No-bird frame: publish one bounded request to CPU1.  highres_prev runs
 * only while the track is fresh (dt <= 500 ms) and synth_run < 3; a cold
 * miss falls through to the guarded 150 ms-throttled highres_center scout.
 * mode 0 (People) can never reach this function. */
static void b2_hr_miss(z8p_control_t *c, uint32_t mode, uint32_t cls,
                       uint32_t now_ms)
{
    z8p_b2_state_t *st = &c->b2p;
    uint32_t f = st->r20hr.flags;
    uint32_t req = st->r20hr.req;
    uint32_t run = f & Z8P_R20_HR_SYNTH_RUN_MASK;
    uint32_t now_div = (now_ms >> 4) & 0x1FFu;
    uint32_t last_div, px = 512u, py = 340u, kind = 0u;
    int32_t lx, ly, vx, vy;

    if (run >= Z8P_R20_SYNTH_MAX) return;
    (void)mode;
    (void)cls;
    if ((req & Z8P_R20_REQ_VALID) != 0u) return;   /* CPU1 still busy    */
    if (c->af.ff.valid != 0u && c->af.ff.synthetic != 0u) return;
    /* 150 ms throttle shared by prev + center (the request word stores
     * now_ms/16 in 9 bits; it wraps every 8.19 s, which is harmless for a
     * 150 ms gap test). */
    if (req != 0u) {
        last_div = (req & Z8P_R20_REQ_MS_MASK) >> Z8P_R20_REQ_MS_SHIFT;
        if (((now_div - last_div) & 0x1FFu) < 10u) return;
    }
    if ((f & Z8P_R20_HR_TRACK_VALID) != 0u &&
        (uint32_t)(now_ms - st->r20hr.last_ms) <= Z8P_R20_TRACK_FRESH_MS) {
        kind = Z8P_R20_REQ_KIND_PREV;
        lx = (int32_t)(st->r20hr.last_xy & 0xFFFFu);
        ly = (int32_t)((st->r20hr.last_xy >> 16) & 0xFFFFu);
        vx = st->r20hr.vx_q4;
        vy = st->r20hr.vy_q4;
        /* Velocity-coast prediction, bounded to +-96 x +-64 of the last
         * centre and to the safe [48..976] x [32..648] preview window. */
        px = (uint32_t)b2_clamp32(lx + (vx >> 4), lx - 96, lx + 96);
        py = (uint32_t)b2_clamp32(ly + (vy >> 4), ly - 64, ly + 64);
        if (px < 48u) px = 48u;
        if (px > 976u) px = 976u;
        if (py < 32u) py = 32u;
        if (py > 648u) py = 648u;
    } else {
        /* Cold NPU miss: one highres_center scout around the current frame
         * centre, or the last live visual focus when it is valid. */
        uint32_t vx2 = c->r19.vis.cx;
        uint32_t vy2 = c->r19.vis.cy;
        if ((vx2 != 0u || vy2 != 0u) && vx2 < 1024u && vy2 < 680u) {
            px = vx2; py = vy2;
            if (px < 48u) px = 48u;
            if (px > 976u) px = 976u;
            if (py < 32u) py = 32u;
            if (py > 648u) py = 648u;
        }
        kind = Z8P_R20_REQ_KIND_CENTER;
    }
    st->r20hr.req = (px & Z8P_R20_REQ_PX_MASK) |
                    ((py << Z8P_R20_REQ_PY_SHIFT) & Z8P_R20_REQ_PY_MASK) |
                    ((kind << Z8P_R20_REQ_KIND_SHIFT) &
                     Z8P_R20_REQ_KIND_MASK) |
                    Z8P_R20_REQ_VALID |
                    ((now_div << Z8P_R20_REQ_MS_SHIFT) &
                     Z8P_R20_REQ_MS_MASK);
    b2_dmb();
    (void)cls;
}

void z8p_b2_r20_frame(struct z8p_control *c, const uint8_t *result)
{
    uint32_t mode, cls, px = 0u, py = 0u, pw = 0u, ph = 0u, now_ms;

    if (c == 0 || result == 0) return;
    if (!z8p_lv_on(c)) return;                 /* zero work in standby   */
    mode = b2_load32(result);
    if (mode != 1u && mode != 2u) return;     /* NEVER during People     */
    cls = b2_load32(result + 0x10u + 0x14u);
    if ((mode == 2u && cls != 1u) || (mode == 1u && cls != 2u)) return;
    now_ms = b2_tick_ms(c, z8p_read_cv());
    if (b2_hr_real_box(result, mode, &px, &py, &pw, &ph) != 0) {
        b2_hr_real(c, result, mode, cls, px, py, pw, ph, now_ms);
        return;
    }
    b2_hr_miss(c, mode, cls, now_ms);
}

/* Fill one clean 0x100 Nikon record for a synthetic rescue.  Mode 2 writes a
 * P3 head/eye box; mode 1 writes a P0 head plus the refined P4 eye. */
static void b2_r20_make_rec(uint8_t *rec, uint32_t mode, uint32_t cx,
                            uint32_t cy, uint32_t w, uint32_t h,
                            uint32_t ex, uint32_t ey)
{
    b2_zero(rec, 0x100u);
    b2_put32(rec + 0x04u, 9u);
    b2_put32(rec + 0x0Cu, 1u);
    b2_put32(rec + 0x10u, 2u);
    b2_put32(rec + 0x14u, (mode == 2u) ? 1u : 2u);
    b2_put32(rec + 0x18u, (mode == 2u) ? 1u : 2u);
    b2_put32(rec + 0x1Cu, 799u);
    if (mode == 2u) {
        b2_put16(rec + 0x60u, (uint16_t)cx);
        b2_put16(rec + 0x62u, (uint16_t)cy);
        b2_put16(rec + 0x64u, (uint16_t)w);
        b2_put16(rec + 0x66u, (uint16_t)h);
        b2_put16(rec + 0x68u, 799u);
        b2_put16(rec + 0x6Au, 0u);
        b2_put16(rec + 0x56u, 1u);  /* P2 */
        b2_put16(rec + 0x7Eu, 1u);  /* P4 */
        b2_put16(rec + 0x92u, 1u);  /* P5 */
    } else {
        b2_put16(rec + 0x24u, (uint16_t)cx);
        b2_put16(rec + 0x26u, (uint16_t)cy);
        b2_put16(rec + 0x28u, (uint16_t)w);
        b2_put16(rec + 0x2Au, (uint16_t)h);
        b2_put16(rec + 0x2Cu, 799u);
        b2_put16(rec + 0x74u, (uint16_t)ex);
        b2_put16(rec + 0x76u, (uint16_t)ey);
        b2_put16(rec + 0x78u, (uint16_t)w);
        b2_put16(rec + 0x7Au, (uint16_t)h);
        b2_put16(rec + 0x7Cu, 799u);
        b2_put16(rec + 0x56u, 1u);  /* P2 */
        b2_put16(rec + 0x6Au, 1u);  /* P3 */
        b2_put16(rec + 0x92u, 1u);  /* P5 */
    }
}

/* CPU0 writeback of a CPU1-confirmed synthetic rescue.  The synthetic record
 * reuses the af.ff seqlock with synthetic=1 and src_slot=0xFE, so neither the
 * Bird eye writer nor z8p_r19_animal_cpu0 can consume it. */
int z8p_b2_r20_apply(struct z8p_control *c, uint8_t *result)
{
    z8p_af_ff_t ff;
    uint32_t s1, s2, mode, cls, i, run, nrec, tx, ty, tw, th;
    uint32_t px, py, pw, ph, now_ms;
    uint64_t now, ticks;

    if (c == 0 || result == 0) return 0;
    if (!z8p_b2_ptr_ok(c, (uint64_t)(uintptr_t)result, 0x110u)) return 0;
    mode = b2_load32(result);
    if (mode != 1u && mode != 2u) return 0;
    cls = b2_load32(result + 0x10u + 0x14u);
    s1 = c->af.ff.seq;
    if ((s1 & 1u) != 0u) return 0;
    b2_dmb();
    ff.seq = c->af.ff.seq;
    ff.valid = c->af.ff.valid;
    ff.cv = c->af.ff.cv;
    ff.head_cx = c->af.ff.head_cx;
    ff.head_cy = c->af.ff.head_cy;
    ff.head_w = c->af.ff.head_w;
    ff.head_h = c->af.ff.head_h;
    ff.eye_cx = c->af.ff.eye_cx;
    ff.eye_cy = c->af.ff.eye_cy;
    ff.synthetic = c->af.ff.synthetic;
    b2_dmb();
    s2 = c->af.ff.seq;
    if (s1 != s2 || (s2 & 1u) != 0u || ff.seq != s1) return 0;
    if (ff.valid == 0u || ff.synthetic == 0u) return 0;
    if ((mode == 2u && cls != 1u) || (mode == 1u && cls != 2u)) return 0;
    if (((c->b2p.r20hr.flags >> Z8P_R20_HR_SEQ_SHIFT) & 0xFFFFFFu) ==
        (ff.seq & 0xFFFFFFu)) {
        return 0;                           /* already applied */
    }
    now = z8p_read_cv();
    ticks = b2_ms_ticks(c, Z8P_R20_RESCUE_FRESH_MS);
    if (now >= ff.cv && now - ff.cv > ticks) return 0;

    tx = ff.head_cx; ty = ff.head_cy;
    tw = ff.head_w; th = ff.head_h;
    if (tw < Z8P_R20_SYNTH_MIN_SIDE) tw = Z8P_R20_SYNTH_MIN_SIDE;
    if (th < Z8P_R20_SYNTH_MIN_SIDE) th = Z8P_R20_SYNTH_MIN_SIDE;
    if (tx >= Z8P_AF_FULL_W || ty >= Z8P_AF_FULL_H) return 0;
    if (tx + tw / 2u >= Z8P_AF_FULL_W) tw = Z8P_AF_FULL_W - tx - 1u;
    if (ty + th / 2u >= Z8P_AF_FULL_H) th = Z8P_AF_FULL_H - ty - 1u;
    if (tw < Z8P_R20_SYNTH_MIN_SIDE) tw = Z8P_R20_SYNTH_MIN_SIDE;
    if (th < Z8P_R20_SYNTH_MIN_SIDE) th = Z8P_R20_SYNTH_MIN_SIDE;

    nrec = (mode == 2u) ? 4u : 1u;
    b2_r20_make_rec(result + 0x10u, mode, tx, ty, tw, th,
                    ff.eye_cx, ff.eye_cy);
    for (i = 1u; i < nrec; i++) {
        b2_copy(result + 0x10u + (uint64_t)i * 0x100u,
                result + 0x10u, 0x100u);
    }
    b2_put32(result + 0x00u, mode);
    b2_put32(result + 0x08u, 0x00010101u);
    b2_dmb();

    /* Track the rescued centre so the next miss coasts from it. */
    b2_preview_shift(tx, ty, &px, &py);
    pw = (tw * 127u + 512u) >> 10;
    ph = (th * 253u + 1024u) >> 11;
    if (pw < 2u) pw = 2u;
    if (ph < 2u) ph = 2u;
    now_ms = b2_tick_ms(c, now);
    c->b2p.r20hr.last_xy = (px & 0xFFFFu) | ((py & 0xFFFFu) << 16);
    c->b2p.r20hr.last_wh = (pw & 0xFFFFu) | ((ph & 0xFFFFu) << 16);
    c->b2p.r20hr.last_seq = b2_load32(result + 0x04u);
    c->b2p.r20hr.last_ms = now_ms;
    run = b2_hr_run(c);
    if (run < Z8P_R20_SYNTH_MAX) run++;
    c->b2p.r20hr.flags =
        (c->b2p.r20hr.flags & 0xFFu) |
        ((ff.seq & 0xFFFFFFu) << Z8P_R20_HR_SEQ_SHIFT);
    b2_hr_set_flags(c, mode, cls, 1u, run);
    c->af.r20.rescues++;
    return 1;
}


/* Phase R11 Upgrade #2: class-aware tightest eye/head selector for Gear 2.
 *
 * The CPU0 People snapshot `snap[0x110]` is the raw Nikon result:
 *   snap+0x10  rec0  (type +0x10, class +0x14, valid +0x18)
 *   rec+0x20+0x14*i  part descriptor (id, cx+4, cy+6, w+8, h+0xA,
 *                                     score+0xC, flag+0xE, aux+0x10)
 *
 * Priority (each candidate must be active: w > 0 && h > 0 && flag == 0):
 *   mode 0 People, class 1/2/3: P3 eye -> P4 eye -> P0 head
 *   mode 1 class 1 Bird      : P4 eye -> P3 head
 *   mode 1 class 2 Animal    : P4 eye -> P0 head
 *   mode 1 class 3 head-only : P0 head
 *   class 4 (body-only), class 0/5/6, idle and empty records are ineligible.
 *
 * The exact preview mapping is b2_map_preview_full() (8256x5504 -> 1024x680).
 * The eye gate is 6..32 x 6..30 with area <= 960 and centre-containment in
 * P0 when P0 is active; the head gate is 4..54 x 4..68. */
static uint32_t b2_g2_eye_ok(uint32_t w, uint32_t h, uint32_t px,
                             uint32_t py, uint32_t p0_active,
                             uint32_t p0x, uint32_t p0y,
                             uint32_t p0w, uint32_t p0h)
{
    uint32_t dx, dy;

    /* R14: close-up eyes up to 64x64 preview px (area <= 4096). */
    if (w < 6u || w > 64u || h < 6u || h > 64u) return 0u;
    if ((uint64_t)w * (uint64_t)h > 4096ull) return 0u;
    if (p0_active == 0u) return 1u;
    dx = (px > p0x) ? px - p0x : p0x - px;
    dy = (py > p0y) ? py - p0y : p0y - py;
    if (dx + w / 2u > p0w / 2u) return 0u;
    if (dy + h / 2u > p0h / 2u) return 0u;
    return 1u;
}

static uint32_t b2_g2_head_ok(uint32_t w, uint32_t h)
{
    /* R14: close-up heads up to 160x160 preview px. */
    return (w >= 4u && w <= 160u && h >= 4u && h <= 160u) ? 1u : 0u;
}

/* Map one candidate and apply its gate.  Returns 1 and the preview box. */
static uint32_t b2_g2_try_part(const uint8_t *rec, uint32_t slot,
                               uint32_t head, uint32_t p0_active,
                               uint32_t p0x, uint32_t p0y,
                               uint32_t p0w, uint32_t p0h,
                               uint32_t *px, uint32_t *py,
                               uint32_t *pw, uint32_t *ph)
{
    uint32_t cx = 0u, cy = 0u, w = 0u, h = 0u;

    if (b2_part_box(rec, slot, &cx, &cy, &w, &h, 0) == 0) return 0u;
    b2_map_preview_full(cx, cy, w, h, px, py, pw, ph);
    if (head != 0u) return b2_g2_head_ok(*pw, *ph);
    return b2_g2_eye_ok(*pw, *ph, *px, *py, p0_active,
                        p0x, p0y, p0w, p0h);
}

static int b2_g2_select(const uint8_t *snap, uint32_t mode,
                        uint32_t *px, uint32_t *py,
                        uint32_t *pw, uint32_t *ph,
                        uint32_t *slot_out, uint32_t *head_out)
{
    const uint8_t *rec = snap + 0x10u;
    uint32_t cls, p0_active = 0u, p0x = 0u, p0y = 0u, p0w = 0u, p0h = 0u;
    uint32_t cx = 0u, cy = 0u, w = 0u, h = 0u;

    if (b2_load32(rec + 0x18u) == 0u) return 0;       /* rec.valid      */
    if (b2_load32(rec + 0x10u) != 2u) return 0;       /* rec.type == 2  */
    cls = b2_load32(rec + 0x14u);
    if (mode == 0u) {
        if (cls != 1u && cls != 2u && cls != 3u) return 0;  /* no class 4+ */
    } else if (cls < 1u || cls > 3u) {
        return 0;
    }

    if (b2_part_box(rec, 0u, &cx, &cy, &w, &h, 0) != 0) {
        p0_active = 1u;
        b2_map_preview_full(cx, cy, w, h, &p0x, &p0y, &p0w, &p0h);
    }

    if (mode == 0u) {
        if (b2_g2_try_part(rec, 3u, 0u, p0_active, p0x, p0y, p0w, p0h,
                           px, py, pw, ph) != 0u) {
            if (slot_out) *slot_out = 3u;
            if (head_out) *head_out = 0u;
            return 1;
        }
        if (b2_g2_try_part(rec, 4u, 0u, p0_active, p0x, p0y, p0w, p0h,
                           px, py, pw, ph) != 0u) {
            if (slot_out) *slot_out = 4u;
            if (head_out) *head_out = 0u;
            return 1;
        }
        if (b2_g2_try_part(rec, 0u, 1u, p0_active, p0x, p0y, p0w, p0h,
                           px, py, pw, ph) != 0u) {
            if (slot_out) *slot_out = 0u;
            if (head_out) *head_out = 1u;
            return 1;
        }
        return 0;
    }
    if (cls == 1u) {                      /* Bird: P4 eye -> P3 head */
        if (b2_g2_try_part(rec, 4u, 0u, p0_active, p0x, p0y, p0w, p0h,
                           px, py, pw, ph) != 0u) {
            if (slot_out) *slot_out = 4u;
            if (head_out) *head_out = 0u;
            return 1;
        }
        if (b2_g2_try_part(rec, 3u, 1u, p0_active, p0x, p0y, p0w, p0h,
                           px, py, pw, ph) != 0u) {
            if (slot_out) *slot_out = 3u;
            if (head_out) *head_out = 1u;
            return 1;
        }
        return 0;
    }
    if (cls == 2u) {                      /* Animal: P4 eye -> P0 head */
        if (b2_g2_try_part(rec, 4u, 0u, p0_active, p0x, p0y, p0w, p0h,
                           px, py, pw, ph) != 0u) {
            if (slot_out) *slot_out = 4u;
            if (head_out) *head_out = 0u;
            return 1;
        }
        if (b2_g2_try_part(rec, 0u, 1u, p0_active, p0x, p0y, p0w, p0h,
                           px, py, pw, ph) != 0u) {
            if (slot_out) *slot_out = 0u;
            if (head_out) *head_out = 1u;
            return 1;
        }
        return 0;
    }
    /* class 3: head-only. */
    if (b2_g2_try_part(rec, 0u, 1u, p0_active, p0x, p0y, p0w, p0h,
                       px, py, pw, ph) != 0u) {
        if (slot_out) *slot_out = 0u;
        if (head_out) *head_out = 1u;
        return 1;
    }
    return 0;
}

/* Publish the shared 56x72 eye/head cell for a People/Animal Gear-2 source.
 * A fresh EYE publication (Bird eye crop / Bird Tight-P3 yield / another
 * People frame) younger than 60 ms (R14: was 100) always wins; this call
 * then does nothing. */
static void b2_g2_publish(const z8p_control_t *c, const uint8_t *snap,
                          uint32_t mode)
{
    uint32_t px = 0u, py = 0u, pw = 0u, ph = 0u, slot = 0u, head = 0u;
    uint32_t now, age, src;
    uint64_t pub;

    if (b2_g2_select(snap, mode, &px, &py, &pw, &ph, &slot, &head) == 0) {
        return;
    }
    /* Phase R15: the live People/Animal eye/head cell is the visual box that
     * Hook #8 uses for its occlusion-coasting stationarity test. */
    z8p_r19_vis_box((z8p_control_t *)(uintptr_t)c, px, py);
    (void)slot;
    (void)head;
    now = b2_tick_ms(c, z8p_read_cv());
    pub = __atomic_load_n(&c->l2.ff_pub, __ATOMIC_ACQUIRE);
    src = c->l2.ff_src;
    age = now - (uint32_t)(pub >> 32);
    if (c->l2.ff_updates != 0u && src == Z8P_L2_FF_SRC_EYE && age < 60u) {
        return;                       /* fresher Bird EYE sample wins */
    }
    (void)z8p_af_sample_eye_56x72((z8p_control_t *)c, px, py);
}

int z8p_b2_hist_task(struct z8p_control *c)
{
    z8p_b2_state_t *st;
    z8p_b2_hist_req_t q;
    z8p_b2_hist_out_t *o;
    z8p_chain_t chain;
    uint32_t s1, s2, i, j, tr = 0u, rej = 0u, seq;
    uint32_t x0, y0, cx, cy, w, h, px, py, pw, ph;
    uint16_t bins[24];

    if (c == 0) return 0;
    st = &c->b2p;
    if (st->ready == 0u || st->hist_req.ready == 0u) return 0;
    s1 = st->hist_req.seq;
    if ((s1 & 1u) != 0u) return 0;
    b2_dmb();
    q.count = st->hist_req.count;
    q.cv = st->hist_req.cv;
    for (i = 0u; i < 4u; i++) {
        for (j = 0u; j < 4u; j++) q.box[i][j] = st->hist_req.box[i][j];
    }
    b2_dmb();
    s2 = st->hist_req.seq;
    if (s1 != s2 || (s2 & 1u) != 0u) return 0;
    st->hist_req.ready = 0u;
    b2_dmb();
    if (q.count == 0u || q.count > 4u) return 0;
    st->hist_runs++;
    cx = q.box[0][0]; cy = q.box[0][1]; w = q.box[0][2]; h = q.box[0][3];
    b2_map_preview(cx, cy, w, h, &px, &py, &pw, &ph);
    x0 = (px > pw / 2u) ? px - pw / 2u : 0u;
    y0 = (py > ph / 2u) ? py - ph / 2u : 0u;
    /* FIX #3 - Run #15 had hist_valid == 0 for the whole run.  The crop chain
     * rejects any origin that leaves less than a full 96x64 crop, so clamp
     * strictly to [0 .. 928] x [0 .. 616] (NOT SRC_W/H - 8). */
    if (x0 > Z8P_CROP_SRC_W - Z8P_CROP_W) x0 = Z8P_CROP_SRC_W - Z8P_CROP_W;
    if (y0 > Z8P_CROP_SRC_H - Z8P_CROP_H) y0 = Z8P_CROP_SRC_H - Z8P_CROP_H;

    o = &st->hist_out;
    seq = o->seq + 1u;
    o->seq = seq;
    b2_dmb();
    o->count = 0u;
    o->valid = 0u;
    if (z8p_crop_chain_select(x0, y0, &chain, &tr, &rej) == 0) {
    for (i = 0u; i < q.count; i++) {
        uint32_t hx = q.box[i][0], hy = q.box[i][1];
        uint32_t hw = q.box[i][2], hh = q.box[i][3];
        uint32_t n, rows;
        b2_map_preview(hx, hy, hw, hh, &px, &py, &pw, &ph);
        y0 = (py > ph / 2u) ? py - ph / 2u : 0u;
        if (y0 > Z8P_CROP_SRC_H - 8u) y0 = Z8P_CROP_SRC_H - 8u;
        rows = ph + 2u;
        if (rows > Z8P_CROP_SRC_H - y0) rows = Z8P_CROP_SRC_H - y0;
        z8p_inv_rows(chain.y_va,
                    chain.src_stride, y0, rows);
        z8p_inv_rows(chain.uv_va,
                    chain.src_stride, y0 / 2u, rows / 2u + 2u);
        n = z8p_b2_hist24_nv12(
            (const uint8_t *)(uintptr_t)chain.y_va,
            (const uint8_t *)(uintptr_t)chain.uv_va,
            chain.src_stride, chain.src_w, chain.src_h,
            px, py, pw, ph, bins);
        if (n == 0u) continue;
        for (j = 0u; j < 4u; j++) o->box[o->count][j] = q.box[i][j];
        for (j = 0u; j < 24u; j++) o->bins[o->count][j] = bins[j];
        o->count++;
    }
    } else {
        st->hist_chain_fail++;
    }
    if (o->count != 0u) {
        o->valid = 1u;
        o->cv = q.cv;
        st->hist_ok++;
    }
    b2_dmb();
    o->seq = seq + 1u;
    b2_dmb();
    return 1;
}

/* Read one CPU0 People snapshot.  Returns 0 on a torn/too-old record. */
static int b2_people_snap_read(z8p_control_t *c, uint32_t mode,
                               uint8_t out[0x110], uint32_t *gen,
                               uint32_t *face_cx, uint32_t *face_cy,
                               uint32_t *face_w, uint32_t *face_h,
                               uint32_t *face_slot, uint32_t *mode_out)
{
    z8p_b2_people_snap_t *s = &c->b2p.people_snap[mode & 1u];
    uint32_t s1, s2, i;
    uint64_t cv, now;
    uint64_t fresh;

    s1 = s->seq;
    if ((s1 & 1u) != 0u || s->valid == 0u) return 0;
    b2_dmb();
    if (s->mode != mode) return 0;
    *gen = s->gen;
    *face_cx = s->face_cx; *face_cy = s->face_cy;
    *face_w = s->face_w; *face_h = s->face_h;
    *face_slot = s->face_slot;
    *mode_out = s->mode;
    for (i = 0u; i < 0x110u; i++) out[i] = s->result[i];
    cv = s->cv;
    b2_dmb();
    s2 = s->seq;
    if (s1 != s2 || (s2 & 1u) != 0u) return 0;
    now = z8p_read_cv();
    fresh = b2_ms_ticks(c, Z8P_R3_PEOPLE_FRESH_MS);
    if (!z8p_age_ok(now, cv, fresh, z8p_skew_ticks(c->cntfrq))) return 0;
    return 1;
}

static int b2_land5_store(z8p_control_t *c, uint32_t seq, uint32_t mode,
                          uint32_t cls, uint32_t ok, uint32_t infer_us,
                          uint32_t cx, uint32_t cy, uint32_t w, uint32_t h,
                          uint32_t ex, uint32_t ey, uint32_t ew, uint32_t eh,
                          const int32_t *pts)
{
#if !Z8P_KEEP_CAPTURE
    (void)c; (void)seq; (void)mode; (void)cls; (void)ok;
    (void)infer_us; (void)cx; (void)cy; (void)w; (void)h; (void)ex;
    (void)ey; (void)ew; (void)eh; (void)pts;
    return 0;
#else
    z8p_b2_state_t *st = &c->b2p;
    uint8_t *dst;
    uint32_t i;

    if (st->land5_rec_count >= Z8P_R3_LAND5_MAX) return 0;
    if (!z8p_b2_try_lock(c)) return 0;
    dst = (uint8_t *)(uintptr_t)(st->cap_ptr + Z8P_B2P_REID_OFF +
        Z8P_R3_LAND5_REC +
        (uint64_t)st->land5_rec_count * Z8P_R3_LAND5_REC_BYTES);
    b2_zero(dst, Z8P_R3_LAND5_REC_BYTES);
    b2_put32(dst + Z8P_R3_L5_SEQ, seq);
    b2_put32(dst + Z8P_R3_L5_MODE, mode);
    b2_put32(dst + Z8P_R3_L5_CLS, cls);
    b2_put32(dst + Z8P_R3_L5_OK, ok);
    b2_put32(dst + Z8P_R3_L5_RUNS, (uint32_t)st->land5_runs);
    b2_put32(dst + Z8P_R3_L5_INFER_US, infer_us);
    b2_put16(dst + Z8P_R3_L5_FACE + 0x0u, (uint16_t)cx);
    b2_put16(dst + Z8P_R3_L5_FACE + 0x2u, (uint16_t)cy);
    b2_put16(dst + Z8P_R3_L5_FACE + 0x4u, (uint16_t)w);
    b2_put16(dst + Z8P_R3_L5_FACE + 0x6u, (uint16_t)h);
    b2_put32(dst + Z8P_R3_L5_EXPANDED + 0x0u, ex);
    b2_put32(dst + Z8P_R3_L5_EXPANDED + 0x4u, ey);
    b2_put32(dst + Z8P_R3_L5_EXPANDED + 0x8u, ew);
    b2_put32(dst + Z8P_R3_L5_EXPANDED + 0xCu, eh);
    for (i = 0u; i < 10u; i++) {
        b2_put32(dst + Z8P_R3_L5_PTS + 4u * i,
                 (uint32_t)pts[i]);
    }
    st->land5_rec_count++;
    z8p_b2_unlock(c);
    return 1;
#endif
}

#if Z8P_LAND5_ENABLED || defined(Z8_PROBE_HOST_TEST) || defined(Z8_PROBE_PARTB_TEST)
static int b2_people_task_impl(struct z8p_control *c, uint32_t active_bird)
{
    z8p_b2_state_t *st;
    uint8_t snap[0x110];
    uint32_t mode, pick = 0xFFFFFFFFu, gen = 0u, seq, cls;
    uint32_t fcx = 0u, fcy = 0u, fw = 0u, fh = 0u, fslot = 0u;
    uint32_t px, py, pw, ph, x0, y0, rw, rh, tr = 0u, rej = 0u;
    uint32_t p4cx = 0u, p4cy = 0u, p4w = 0u, p4h = 0u;
    uint32_t p3cx = 0u, p3cy = 0u, p3w = 0u, p3h = 0u;
    uint32_t p4sc = 0u, p3sc = 0u, score = 0u;
    uint32_t sel_x0, sel_y0;
    uint32_t flags, t0_ms, infer_us, ok = 0u;
    uint64_t t0, t1;
    z8p_chain_t chain;
    uint8_t *scratch, *rgb;
    int32_t pts[10];
    int rc;

    if (c == 0 || active_bird != 0u) return 0;
    st = &c->b2p;
    if (st->ready == 0u) return 0;
    /* Preference order: fresh mode 0 (People), then mode 1 (Animal shadow). */
    for (mode = 0u; mode < 2u; mode++) {
        if (b2_people_snap_read(c, mode, snap, &gen, &fcx, &fcy, &fw, &fh,
                                &fslot, &seq) != 0 &&
            gen != st->land5_last_gen) {
            pick = mode;
            break;
        }
    }
    if (pick == 0xFFFFFFFFu) return 0;
    if (b2_load32(snap) != (pick == 0u ? 0u : 1u)) {
        st->land5_last_gen = gen;
        return 0;
    }
    cls = b2_load32(snap + 0x10u + 0x14u);
    /* Phase R11 Upgrade #2: open Gear 2 to People (mode 0) and Animal
     * (mode 1) eye/head BEFORE the land5 size gate.  The shared 14x18
     * sampler publishes Z8P_L2_FF_SRC_EYE, so the adaptive controller may
     * now reach the 56x72 Gear-2 cell for these modes. */
    b2_g2_publish(c, snap, pick);
    /* 04.64.00 Native-Eye Yield #1: only class-1 People may ever run land5.
     * This also removes the 43 wasted `mode == 0, cls != 1` land5 runs seen
     * in the real 04.64.00 burst log; `mode == 1, cls == 2` Animal keeps its
     * Gear-2 publication above and is 100% untouched below. */
    if (cls != 1u) {
        st->land5_last_gen = gen;
        return 0;
    }
    if (fw < Z8P_R3_PEOPLE_MIN || fh < Z8P_R3_PEOPLE_MIN) {
        st->land5_last_gen = gen;
        return 0;
    }
    /* 04.64.00 Native-Eye Yield #2: if Nikon ALREADY has an active native eye
     * in P4 (or the P3 fallback eye slot), there is zero CPU1/DDR land5 work
     * to do.  Running the 1.24x P0 crop here is what saturated real-Z8 land5
     * to (+69,+69) on 186/232 runs and broke the 20 fps burst association.
     * Return BEFORE z8p_crop_chain_select / z8p_inv_rows /
     * z8ai_infer_guarded, and clear any stale pending flag. */
    score = b2_load16(snap + 0x10u + 0x1Cu);
    if (b2_part_box_ppl(snap + 0x10u, 4u, &p4cx, &p4cy, &p4w, &p4h,
                        &p4sc) != 0 &&
        p4w >= 24u && p4h >= 24u &&
        ((score >= p4sc) ? score : p4sc) >= 150u) {
        b2_ppl_note_part(snap + 0x10u, 4u);
        c->af.r20.land5_flags = 0u;
        st->land5_last_gen = gen;
        return 0;
    }
    if (b2_part_box_ppl(snap + 0x10u, 3u, &p3cx, &p3cy, &p3w, &p3h,
                        &p3sc) != 0 &&
        p3w >= 24u && p3h >= 24u &&
        ((score >= p3sc) ? score : p3sc) >= 150u) {
        b2_ppl_note_part(snap + 0x10u, 3u);
        c->af.r20.land5_flags = 0u;
        st->land5_last_gen = gen;
        return 0;
    }
    b2_map_preview_full(fcx, fcy, fw, fh, &px, &py, &pw, &ph);
    if (fslot == 1u) {
        /* P1 body-only: hy = fcy - 38% fh, rh = 40% fh (tree occlusion).
         * The P4/P3 1.24x REFINE crop is retired in production: by this
         * point neither native eye slot is active. */
        uint32_t zone = (c->af.r20.land5_flags >> Z8P_R20_L5_ZONE_SHIFT) &
                        Z8P_R20_L5_ZONE_MASK;
        uint32_t rwf = (fw * 55u) / 100u;
        uint32_t rhf = (fh * 40u) / 100u;
        uint32_t hoff = (fh * 38u) / 100u;
        int32_t hx = (int32_t)fcx;
        int32_t hy;
        uint32_t nz = zone + 1u;

        hy = (int32_t)fcy - (int32_t)hoff;
        if (zone == 1u) hx -= (int32_t)(fw / 4u);
        else if (zone == 2u) hx += (int32_t)(fw / 4u);
        if (hx < 0) hx = 0;
        else if ((uint32_t)hx >= Z8P_AF_FULL_W) hx = Z8P_AF_FULL_W - 1u;
        if (hy < 0) hy = 0;
        else if ((uint32_t)hy >= Z8P_AF_FULL_H) hy = Z8P_AF_FULL_H - 1u;
        if (nz > 2u) nz = 0u;
        c->af.r20.land5_flags = (c->af.r20.land5_flags &
            ~(Z8P_R20_L5_ZONE_MASK << Z8P_R20_L5_ZONE_SHIFT)) |
            (nz << Z8P_R20_L5_ZONE_SHIFT);
        b2_map_preview_full((uint32_t)hx, (uint32_t)hy, rwf, rhf,
                            &px, &py, &pw, &ph);
        x0 = (px > pw / 2u) ? px - pw / 2u : 0u;
        y0 = (py > ph / 2u) ? py - ph / 2u : 0u;
        rw = pw;
        rh = ph;
    } else {
        /* P0 head-only: hy = fcy - 25% fh, rh = 45% fh (proven 04.58 band).
         * Alternate centre/left/right so a centre trunk cannot hide the
         * exposed shoulder/peek edges. */
        uint32_t zone = (c->af.r20.land5_flags >> Z8P_R20_L5_ZONE_SHIFT) &
                        Z8P_R20_L5_ZONE_MASK;
        uint32_t rwf = (fw * 55u) / 100u;
        uint32_t rhf = (fh * 45u) / 100u;
        uint32_t hoff = fh / 4u;
        int32_t hx = (int32_t)fcx;
        int32_t hy;
        uint32_t nz = zone + 1u;

        if (rwf < 160u) rwf = 160u;
        if (rhf < 160u) rhf = 160u;
        hy = (int32_t)fcy - (int32_t)hoff;
        if (zone == 1u) hx -= (int32_t)(fw / 4u);
        else if (zone == 2u) hx += (int32_t)(fw / 4u);
        if (hx < 0) hx = 0;
        else if ((uint32_t)hx >= Z8P_AF_FULL_W) hx = Z8P_AF_FULL_W - 1u;
        if (hy < 0) hy = 0;
        else if ((uint32_t)hy >= Z8P_AF_FULL_H) hy = Z8P_AF_FULL_H - 1u;
        if (nz > 2u) nz = 0u;
        c->af.r20.land5_flags = (c->af.r20.land5_flags &
            ~(Z8P_R20_L5_ZONE_MASK << Z8P_R20_L5_ZONE_SHIFT)) |
            (nz << Z8P_R20_L5_ZONE_SHIFT);
        b2_map_preview_full((uint32_t)hx, (uint32_t)hy, rwf, rhf,
                            &px, &py, &pw, &ph);
        x0 = (px > pw / 2u) ? px - pw / 2u : 0u;
        y0 = (py > ph / 2u) ? py - ph / 2u : 0u;
        rw = pw;
        rh = ph;
    }
    if (x0 >= Z8P_CROP_SRC_W - 8u) x0 = Z8P_CROP_SRC_W - 8u;
    if (y0 >= Z8P_CROP_SRC_H - 8u) y0 = Z8P_CROP_SRC_H - 8u;
    if (x0 + rw > Z8P_CROP_SRC_W) rw = Z8P_CROP_SRC_W - x0;
    if (y0 + rh > Z8P_CROP_SRC_H) rh = Z8P_CROP_SRC_H - y0;
    if (rw < 8u || rh < 8u) {
        st->land5_last_gen = gen;
        return 0;
    }
    /* The tear-check chain always selects a full 96x64 window, so clamp only
     * its origin.  The actual land5 ROI below still uses the unclamped
     * expanded box, which the earlier bounds check proved inside 1024x680. */
    sel_x0 = (x0 > Z8P_CROP_SRC_W - Z8P_CROP_W)
                 ? Z8P_CROP_SRC_W - Z8P_CROP_W : x0;
    sel_y0 = (y0 > Z8P_CROP_SRC_H - Z8P_CROP_H)
                 ? Z8P_CROP_SRC_H - Z8P_CROP_H : y0;
    if (z8p_crop_chain_select(sel_x0, sel_y0, &chain, &tr, &rej) != 0) {
        z8p_ppl_count(Z8P_PPLC_CROPFAIL);
        if (tr != 0u) { uint8_t *w = z8p_ppl_ws(); if (w != 0) *(volatile uint32_t *)(void *)(w + Z8P_PPL_H_C_P3 + 4u * Z8P_PPLC_TEAR) += tr; }
        st->land5_last_gen = gen;
        return 0;
    }
    z8p_inv_rows(chain.y_va, chain.src_stride,
                y0, rh + 2u);
    z8p_inv_rows(chain.uv_va, chain.src_stride,
                y0 / 2u, rh / 2u + 2u);
    scratch = z8p_get_scratch();
    rgb = scratch;                 /* land5 output goes to the SD image */
    if (scratch == 0) {
        st->land5_last_gen = gen;
        return 0;
    }
    {
        /* No extra RAM: the RGB 48x48 output is staged in the unused tail of
         * the 49,152 B CPU1 scratch after land5's 18,432 B inference need.
         * This 6,912 B tail is never live concurrently with Slim. */
        rgb = scratch + (Z8P_SCRATCH_BYTES - 8192u);
        if (z8p_crop_nv12_roi_rgb(
                (const uint8_t *)(uintptr_t)chain.y_va,
                (const uint8_t *)(uintptr_t)chain.uv_va,
                chain.src_stride, chain.src_w, chain.src_h,
                x0, y0, rw, rh, rgb, 48u, 48u) != 0) {
            z8p_ppl_count(Z8P_PPLC_CROPFAIL);
            st->land5_last_gen = gen;
            return 0;
        }
    }
    st->land5_runs++;
    if (pick == 0u) st->land5_mode0++; else st->land5_mode1++;
    flags = ((c->sctlr_el1 & (1ull << 1)) != 0ull) ? 1u : 0u;
    t0 = z8p_read_cv();
    t0_ms = b2_tick_ms(c, t0);
    (void)t0_ms;
#if Z8P_LAND5_ENABLED
    rc = z8ai_infer_guarded(z8_probe_land5_blob, Z8P_LAND5_BYTES,
                            rgb, pts, scratch, 18432u, 0, flags);
#else
    rc = 0;   /* 04.66: legacy land5 retired (NP2K 0x1F replaces it) */
#endif
    t1 = z8p_read_cv();
    infer_us = (uint32_t)(((t1 - t0) * 1000000ull) /
                           (c->cntfrq ? c->cntfrq : 62500000ull));
    ok = (rc == 0) ? 1u : 0u;
    if (ok != 0u) st->land5_ok++;
    z8p_ppl_infer(infer_us, ok);
    /* 04.64.00: expose the People inference time to the CPU1 sleep policy so
     * the >18 ms -> 25 ms RAW-burst backoff also works for People (real Z8
     * measured land5_infer_us_max = 100.3 ms at a fixed 1 ms sleep). */
    c->af.last_infer_us = infer_us;
    seq = b2_load32(snap + 0x04u);
    (void)b2_land5_store(c, seq, pick, cls, ok, infer_us,
                         fcx, fcy, fw, fh, x0, y0, rw, rh, pts);
    /* Phase R20 Feature 3: publish the gated human-eye P4 target for CPU0.
     * 04.64.00 BUG #2: both mode 0 and mode 1/class 1 reach this point; the
     * publish/apply pair re-checks cls == 1, so mode 1/class 2 Animal can
     * never write a P4. */
    if (ok != 0u) {
        b2_land5_publish(c, snap, rgb, pts, x0, y0, rw, rh, t1);
    }
    st->land5_last_gen = gen;
    st->land5_last_seq = seq;
    return 1;
}

/* 04.64.00 return contract:
 *   1 = land5 actually ran (z8ai_infer_guarded executed for a People frame);
 *   2 = b2_g2_publish() alone advanced c->l2.ff_updates (no land5 run);
 *   0 = no work (native P4/P3 yield, non-People, stale gen, or crop reject). */
int z8p_b2_people_task(struct z8p_control *c, uint32_t active_bird)
{
    uint32_t u0 = (c != 0) ? c->l2.ff_updates : 0u;
    int r = b2_people_task_impl(c, active_bird);

    if (r != 0) return 1;
    if (c != 0 && c->l2.ff_updates != u0) return 2;
    return 0;
}
#else
/* 04.68 release: legacy CPU1 land5 work is retired.  The symbol remains for
 * the worker call site and the link audit but emits no crop/inference. */
int z8p_b2_people_task(struct z8p_control *c, uint32_t active_bird)
{
    (void)c;
    (void)active_bird;
    return 0;
}
#endif

#ifdef Z8_PROBE_HOST_TEST
int z8p_b2_test_land5_rec(const struct z8p_control *c, uint32_t idx,
                          const uint8_t **rec)
{
    const z8p_control_t *cc = (const z8p_control_t *)c;
    if (cc == 0 || rec == 0 || idx >= Z8P_R3_LAND5_MAX) return 0;
    if (cc->b2p.cap_ptr == 0ull) return 0;
    *rec = (const uint8_t *)(uintptr_t)(cc->b2p.cap_ptr + Z8P_B2P_REID_OFF +
        Z8P_R3_LAND5_REC + (uint64_t)idx * Z8P_R3_LAND5_REC_BYTES);
    return 1;
}
#endif /* Z8_PROBE_HOST_TEST */

/* ------------------------------------------------------------------ */
/* Live Bird multi-record capture                                      */
/* ------------------------------------------------------------------ */
static void b2_class_table_read(z8p_control_t *c)
{
    z8p_b2_state_t *st = &c->b2p;
    const uint8_t *p;
    uint32_t i;

    if (st->class_table_valid != 0u) return;
    if (st->class_table_va == 0ull) return;
    if (!z8p_b2_ptr_ok(c, st->class_table_va,
                       Z8P_B2P_CLASS_WORDS * 4u)) {
        return;
    }
    p = (const uint8_t *)(uintptr_t)st->class_table_va;
    for (i = 0u; i < Z8P_B2P_CLASS_WORDS; i++) {
        st->class_table[i] = b2_load32(p + 4u * i);
    }
    st->class_table_valid = 1u;
    st->class_table_reads++;
}

/* Bird record +0x20 + 0x14*i descriptor activity (same exact rule). */
static uint32_t b2_rec_active_parts(const uint8_t *rec)
{
    uint32_t i, n = 0u;
    for (i = 0u; i < 6u; i++) {
        const uint8_t *d = rec + 0x20u + 0x14u * i;
        if (b2_load16(d + 0x08u) != 0u && b2_load16(d + 0x0Au) != 0u &&
            b2_load16(d + 0x0Eu) == 0u) {
            n++;
        }
    }
    return n;
}

/* Primary box key for distinct-candidate counting: P3 when active, else the
 * first active slot.  Returns 0 when the record has no active part. */
static uint64_t b2_rec_box_key(const uint8_t *rec, uint32_t *slot_out)
{
    uint32_t i, pick = 0xFFFFFFFFu;
    const uint8_t *d;
    uint64_t key;

    d = rec + 0x5Cu + 0x04u;                /* P3 box */
    if (b2_load16(rec + 0x64u) != 0u && b2_load16(rec + 0x66u) != 0u &&
        b2_load16(rec + 0x6Au) == 0u) {
        pick = 3u;
    } else {
        for (i = 0u; i < 6u; i++) {
            d = rec + 0x24u + 0x14u * i;    /* descriptor + 4 = cx */
            if (b2_load16(d + 0x04u) != 0u && b2_load16(d + 0x06u) != 0u &&
                b2_load16(d + 0x0Au) == 0u) {
                pick = i;
                break;
            }
        }
        if (pick != 0xFFFFFFFFu) d = rec + 0x24u + 0x14u * pick;
    }
    if (pick == 0xFFFFFFFFu) return 0ull;
    key = (uint64_t)b2_load16(d + 0x00u) |
          ((uint64_t)b2_load16(d + 0x02u) << 16) |
          ((uint64_t)b2_load16(d + 0x04u) << 32) |
          ((uint64_t)b2_load16(d + 0x06u) << 48);
    if (slot_out != 0) *slot_out = pick;
    return key + 1ull;                      /* 0 means "no active part" */
}

static int b2_capture_cand(z8p_control_t *c, const uint8_t *ctx,
                           uint32_t alias_count, uint32_t mode)
{
#if !Z8P_KEEP_CAPTURE
    (void)c; (void)ctx; (void)alias_count; (void)mode;
    return 0;
#else
    z8p_b2_state_t *st = &c->b2p;
    const uint8_t *raw;
    uint8_t *dst;
    uint64_t cv, gap, keys[Z8P_B2P_BIRD_RECORDS];
    uint32_t i, j, slot = 0u, records, active = 0u, distinct = 0u;
    uint32_t primary = 0xFFFFFFFFu, old_count;
    int any_active = 0;
    int rc = 0;

    if (st->ready == 0u) return 0;
    if (st->cap_ptr == 0ull) return 0;      /* R5: never deref a NULL image */
    if (mode != 2u) return 0;               /* live Bird mode-2 only */
    if (ctx == 0) return 0;
    /* Run #14 audit fix: cover the header + the full record window before any
     * dereference, exactly 0x10 + 8 * 0x100 bytes. */
    if (!z8p_b2_ptr_ok(c, (uint64_t)(uintptr_t)(ctx + 0x1B28u),
                       0x10u + Z8P_B2P_BIRD_BYTES)) {
        return 0;
    }
    raw = ctx + Z8P_B2P_BIRD_REC0_OFF;
    if (alias_count >= Z8P_B2P_BIRD_RECORDS) {
        alias_count = Z8P_B2P_BIRD_RECORDS - 1u;
    }
    records = 1u + alias_count;

    if (!z8p_b2_try_lock(c)) return 0;

    for (i = 0u; i < records; i++) {
        const uint8_t *rec = raw + (uint64_t)i * Z8P_B2P_BIRD_REC_BYTES;
        uint32_t ap = b2_rec_active_parts(rec);
        uint32_t cls = b2_load32(rec + 0x14u);
        uint32_t valid = b2_load32(rec + 0x18u);
        uint32_t type = b2_load32(rec + 0x10u);
        uint64_t key = 0ull;

        if (ap != 0u) active++;
        if (cls == 1u && valid != 0u && (type == 2u || type == 7u) &&
            ap != 0u) {
            key = b2_rec_box_key(rec, 0);
            if (key != 0ull) {
                any_active = 1;
                if (primary == 0xFFFFFFFFu) primary = i;
                for (j = 0u; j < distinct; j++) {
                    if (keys[j] == key) break;
                }
                if (j == distinct && distinct < Z8P_B2P_BIRD_RECORDS) {
                    keys[distinct++] = key;
                }
            }
        }
    }

    if (any_active == 0) {
        st->cand_active_last = active;
        st->cand_distinct_last = 0u;
        st->cand_records_last = records;
        goto out;
    }

    if (distinct >= 2u) {
        /* Slots 2..7 are strictly reserved for >= 2 distinct Bird boxes. */
        if (st->cand_count >= Z8P_B2P_CAND_MAX) goto out;
        slot = st->cand_count;
    } else if (st->cand_count < Z8P_B2P_CAND_BASE_SLOTS) {
        slot = st->cand_count;
    } else {
        goto out;
    }

    cv = z8p_read_cv();
    gap = b2_ms_ticks(c, Z8P_B2P_CAND_GAP_MS);
    if (st->last_cand_cv != 0ull && cv >= st->last_cand_cv &&
        cv - st->last_cand_cv < gap) {
        goto out;
    }
    if (cv < st->last_cand_cv) st->last_cand_cv = 0ull;

    old_count = st->cand_count;
    dst = (uint8_t *)(uintptr_t)(st->cap_ptr +
        (uint64_t)Z8P_B2P_CAND_OFF +
        (uint64_t)slot * Z8P_B2P_CAND_REC);
    b2_zero(dst, Z8P_B2P_CAND_REC);
    st->cand_seq++;
    b2_put32(dst + Z8P_B2P_C_TICK_MS, b2_tick_ms(c, cv));
    b2_put32(dst + Z8P_B2P_C_COUNT, alias_count);
    b2_put32(dst + Z8P_B2P_C_MODE, mode);
    b2_put32(dst + Z8P_B2P_C_SEQ,
             b2_load32(ctx + Z8P_B2P_BIRD_SEQ_OFF));
    b2_put32(dst + Z8P_B2P_C_ACTIVE, active);
    b2_put32(dst + Z8P_B2P_C_DISTINCT, distinct);
    b2_put32(dst + Z8P_B2P_C_RECORDS, records);
    b2_put32(dst + Z8P_B2P_C_PRIMARY, primary);
    b2_put64(dst + Z8P_B2P_C_CONTAINER_VA,
             (uint64_t)(uintptr_t)raw);
    b2_put64(dst + Z8P_B2P_C_CTX_VA, (uint64_t)(uintptr_t)ctx);
    for (i = 0u; i < records * Z8P_B2P_BIRD_REC_BYTES; i++) {
        dst[Z8P_B2P_C_DATA + i] = raw[i];
    }
    if (slot == old_count && st->cand_count < Z8P_B2P_CAND_MAX) {
        st->cand_count++;
    }
    st->cand_active_last = active;
    st->cand_distinct_last = distinct;
    st->cand_records_last = records;
    st->last_cand_cv = cv;
    st->last_snap_cv = cv;
    rc = 1;
out:
    z8p_b2_unlock(c);
    return rc;
#endif
}

/* ------------------------------------------------------------------ */
/* R4 FIX #4: read-only 26-slot candidate dump                         */
/* ------------------------------------------------------------------ */
/* cand26 is the caller's [orig_sp + 0x78] word and pool is the Hook-#6 x1
 * (the stock `mov x1, x20` at 0x410F2F30).  Nothing here ever stores to
 * either Nikon buffer; the only stores target the probe's capture image.
 * The 80-byte snapshot now starts at the TRUE slot header (+0x20), so the
 * file carries the live int8_t pool indices (+0x00..+0x0F), state (+0x14)
 * and status (+0x34), exactly what 0x410FAC20 consumes.
 *
 * Phase R5 Run #16 blind-spot fix: the three unconditional stores below
 * happen BEFORE every early return, so Run #17 can distinguish
 *   never called / NULL / bad pointer / no capture buffer / lock busy
 * even when no snapshot was copied.  The 200 ms rate limit applies only
 * after the first successful capture; it never hides the first frame. */
#if Z8P_CARD_LOGS_ENABLED
static void b2_cand26_record(z8p_control_t *c, const uint8_t *cand26,
                             const uint8_t *pool)
{
    z8p_b2_state_t *st = &c->b2p;
    uint8_t idx[Z8P_R4_CAND26_MAX];
    uint32_t status[Z8P_R4_CAND26_MAX];
    uint8_t *dst;
    uint32_t i, active = 0u, slots = 0u;
    uint64_t cv, gap;

    /* Unconditional R5 telemetry: see every call and the raw 64-bit word. */
    st->cand26_seen++;
    st->cand26_va = (uint64_t)(uintptr_t)cand26;

    if (cand26 == 0) {
        st->cand26_null++;
        return;
    }
    if (!z8p_b2_ptr_ok(c, (uint64_t)(uintptr_t)cand26,
                       Z8P_B2P_SLOT_ARRAY_BYTES)) {
        st->cand26_bad_ptr++;
        return;
    }
    /* Grade-A: resolve every active slot's P3/P0 pool objects on EVERY tap,
     * before the snapshot rate limit, so the counters are live evidence. */
    b2_cand26_obj_scan(c, cand26, pool);
    /* R5 requirement: explicit guard BEFORE try_lock or any dst write. */
    if (st->cap_ptr == 0ull) {
        st->cand26_no_cap++;
        return;
    }
    /* 200 ms rate limit on snapshot copies, expressed in CV ticks so the
     * hot path needs no 64-bit divide-by-frequency. */
    cv = z8p_read_cv();
    gap = (c->cntfrq ? c->cntfrq : 62500000ull) /
          (1000u / Z8P_R5_CAND26_COPY_MS);
    if (st->cand26_calls != 0u &&
        (uint32_t)((uint32_t)cv - c->cand26_last_copy_cv) < (uint32_t)gap) {
        return;
    }
    if (!z8p_b2_try_lock(c)) {
        st->cand26_lock_busy++;
        return;
    }
    for (i = 0u; i < Z8P_B2P_SLOT_COUNT; i++) {
        const uint8_t *s = cand26 + Z8P_B2P_SLOT_ARRAY_OFF +
                           (uint64_t)i * Z8P_B2P_SLOT_STRIDE;
        uint32_t sv = b2_load32(s + Z8P_R8_SLOT_STATUS_OFF);
        uint32_t state = b2_load32(s + Z8P_R8_SLOT_STATE_OFF);
        /* Grade-A activity rule: BOTH status (slot_hdr + 0x34) and state
         * (slot_hdr + 0x14) must be exactly 2, exactly as stock
         * 0x410F5C3C requires. */
        if (sv != 2u || state != 2u) continue;
        active++;
        if (slots < Z8P_R4_CAND26_MAX) {
            idx[slots] = (uint8_t)i;
            status[slots] = sv;
            slots++;
        }
    }
    st->cand26_calls++;
    c->cand26_last_copy_cv = (uint32_t)cv;
    st->cand26_active = active;
    st->cand26_slots = slots;
    dst = (uint8_t *)(uintptr_t)(st->cap_ptr + Z8P_B2P_REID_OFF +
                                 Z8P_R4_CAND26_IDX);
    b2_zero(dst, Z8P_R4_CAND26_END - Z8P_R4_CAND26_IDX);
    for (i = 0u; i < slots; i++) {
        dst[i] = idx[i];
        b2_put32(dst + (Z8P_R4_CAND26_STATUS - Z8P_R4_CAND26_IDX) + 4u * i,
                 status[i]);
    }
    dst += (Z8P_R4_CAND26_SNAPS - Z8P_R4_CAND26_IDX);
    for (i = 0u; i < slots; i++) {
        const uint8_t *s = cand26 + Z8P_B2P_SLOT_ARRAY_OFF +
                           (uint64_t)idx[i] * Z8P_B2P_SLOT_STRIDE;
        b2_copy(dst + (uint64_t)i * Z8P_R4_CAND26_SNAP_BYTES, s,
                Z8P_R4_CAND26_SNAP_BYTES);
    }
    z8p_b2_unlock(c);
}
#else
/* 04.64.00 release cave-budget trim: the 26-slot cand26 index/status/snapshot
 * ring only existed to feed the compiled-out Z8BR_B2P.BIN serializer.  The
 * live R8 cand26 rescue lives in z8p_b2_reid_step / b2_capture_cand and is
 * untouched; keep the inspection counter monotonic. */
static void b2_cand26_record(z8p_control_t *c, const uint8_t *cand26,
                             const uint8_t *pool)
{
    (void)cand26;
    (void)pool;
    if (c == 0) return;
    c->b2p.cand26_calls++;
}
#endif

void z8p_b2_cand_tap(const uint8_t *ctx, uint32_t alias_count,
                     uint32_t mode, const uint8_t *cand26,
                     const uint8_t *pool)
{
    z8p_control_t *c = Z8P_B2P_CONTROL;

    if (c->magic != Z8P_B2P_CTL_MAGIC) return;
    /* R7 Hook #6: the LiveView quality sampler accepts the two live-view
     * modes (1 = People/Animal/Auto, 2 = Bird).  Run #18 saw
     * mode_counts[1] = 2976; mode 0/3 are not LiveView and must not sample.
     * The candidate capture below remains strictly Bird mode 2. */
    if (mode == 1u || mode == 2u) z8p_af_publish_liveview_quality(c);
    if (mode != 2u) return;
    c->b2p.cand_calls++;
    c->b2p.pool_va = (uint64_t)(uintptr_t)pool;
    if (ctx == 0) return;
    if (!z8p_b2_ptr_ok(c, (uint64_t)(uintptr_t)(ctx + 0x1B28u),
                       0x10u + Z8P_R3_BIRD_SCAN * Z8P_B2P_BIRD_REC_BYTES)) {
        return;
    }
    (void)z8p_b2_reid_step(c, ctx, alias_count, mode, cand26, pool);
    b2_cand26_record(c, cand26, pool);
    (void)b2_capture_cand(c, ctx, alias_count, mode);
}

#ifdef Z8_PROBE_HOST_TEST
int z8p_b2_capture_cand(struct z8p_control *c, const uint8_t *ctx,
                        uint32_t alias_count, uint32_t mode)
{
    if (c == 0 || ctx == 0) return 0;
    return b2_capture_cand(c, ctx, alias_count, mode);
}

/* Test-only helper: expose the exact part-mask rule. */
uint32_t z8p_b2_test_part_mask(const uint8_t *result)
{
    return b2_part_mask(result);
}
#endif /* Z8_PROBE_HOST_TEST */

/* ------------------------------------------------------------------ */
/* Build / write                                                       */
/* ------------------------------------------------------------------ */
#if Z8P_CARD_LOGS_ENABLED
static void b2_build_r5(uint8_t *p, z8p_b2_state_t *st, z8p_control_t *c)
{
    uint8_t *r3 = p + Z8P_B2P_REID_OFF;
    z8p_b2_reid_t *r = &st->reid;
    z8p_b2_hist_out_t *ho = &st->hist_out;
    uint32_t i, j, now_ms = b2_tick_ms(c, z8p_read_cv());

    b2_zero(r3, Z8P_R3_LAND5_REC);
    b2_copy(r3 + Z8P_R3_MAGIC, "Z8R5REID", 8u);
    b2_put32(r3 + Z8P_R3_VERSION, Z8P_B2P_VERSION);
    b2_put32(r3 + Z8P_R3_BYTES, Z8P_B2P_REID_BYTES);
    b2_put64(r3 + Z8P_R3_LOCKS, r->locks);
    b2_put64(r3 + Z8P_R3_SWAPS, r->swaps);
    b2_put64(r3 + Z8P_R3_EYE_PROMOTES, r->eye_promotes);
    b2_put64(r3 + Z8P_R3_COAST_RECOVERIES, r->coast_recoveries);
    b2_put64(r3 + Z8P_R3_REJECTS, r->rejects);
    b2_put64(r3 + Z8P_R3_RELEASES, r->releases);
    b2_put32(r3 + Z8P_R3_LOCK_MS, r->lock_ms);
    b2_put32(r3 + Z8P_R3_LAST_K, r->last_k);
    b2_put32(r3 + Z8P_R3_BODY_W, r->body_w);
    b2_put32(r3 + Z8P_R3_BODY_H, r->body_h);
    b2_put32(r3 + Z8P_R3_CX, (uint32_t)r->cx);
    b2_put32(r3 + Z8P_R3_CY, (uint32_t)r->cy);
    b2_put32(r3 + Z8P_R3_VX, (uint32_t)r->vx);
    b2_put32(r3 + Z8P_R3_VY, (uint32_t)r->vy);
    b2_put32(r3 + Z8P_R3_HIST_VALID, r->hist_ready);
    b2_put32(r3 + Z8P_R3_HIST_MS,
             (r->hist_ready != 0u && now_ms >= r->hist_ms)
                 ? now_ms - r->hist_ms : 0u);
    b2_put32(r3 + Z8P_R3_HIST_COUNT,
             (r->hist_ready != 0u) ? ho->count : 0u);
    for (i = 0u; i < 4u && r->hist_ready != 0u && i < ho->count; i++) {
        for (j = 0u; j < 4u; j++) {
            b2_put16(r3 + Z8P_R3_HIST_BOXES + (i * 4u + j) * 2u,
                     ho->box[i][j]);
        }
        for (j = 0u; j < 24u; j++) {
            b2_put16(r3 + Z8P_R3_HISTS + (i * 24u + j) * 2u,
                     ho->bins[i][j]);
        }
    }
    b2_put16(r3 + Z8P_R3_COST + 0u, r->last_dsp);
    b2_put16(r3 + Z8P_R3_COST + 2u, r->last_scale);
    b2_put16(r3 + Z8P_R3_COST + 4u, r->last_app);
    b2_put16(r3 + Z8P_R3_COST + 6u, r->last_eye);
    b2_put32(r3 + Z8P_R3_LAST_SCORE, r->last_score);
    b2_put64(r3 + Z8P_R3_P3_PTR_BEFORE, r->p3_ptr_before);
    b2_put64(r3 + Z8P_R3_P3_PTR_AFTER, r->p3_ptr_after);
    for (i = 0u; i < 6u; i++) {
        b2_put16(r3 + Z8P_R3_P3_BOX_BEFORE + 2u * i, r->p3_box_before[i]);
        b2_put16(r3 + Z8P_R3_P3_BOX_AFTER + 2u * i, r->p3_box_after[i]);
    }
    b2_put64(r3 + Z8P_R3_LAND5_RUNS, st->land5_runs);
    b2_put64(r3 + Z8P_R3_LAND5_OK, st->land5_ok);
    b2_put32(r3 + Z8P_R3_LAND5_MODE0, st->land5_mode0);
    b2_put32(r3 + Z8P_R3_LAND5_MODE1, st->land5_mode1);
    b2_put32(r3 + Z8P_R3_LAND5_COUNT, st->land5_rec_count);
    b2_put32(r3 + Z8P_R3_LAND5_LAST_SEQ, st->land5_last_seq);
    /* ---- Phase R4 appended telemetry (same Z8R4REID section) -------- */
    b2_put64(r3 + Z8P_R4_COAST_HOLDS, r->coast_holds);
    b2_put32(r3 + Z8P_R4_AF_DROP_LIMIT_MS, Z8P_R4_AF_DROP_MS);
    b2_put32(r3 + Z8P_R4_AF_DROP_AGE_MS,
             (now_ms >= r->last_af_active_ms)
                 ? now_ms - r->last_af_active_ms : 0u);
    b2_put32(r3 + Z8P_R4_SAVED_VALID, r->saved_valid);
    b2_put32(r3 + Z8P_R4_SAVED_CX, (uint32_t)r->saved_cx);
    b2_put32(r3 + Z8P_R4_SAVED_CY, (uint32_t)r->saved_cy);
    b2_put32(r3 + Z8P_R4_PROTO_VALID, r->proto_valid);
    for (i = 0u; i < 24u; i++) {
        b2_put16(r3 + Z8P_R4_PROTO_HIST + 2u * i, r->proto_hist[i]);
    }
    b2_put64(r3 + Z8P_R4_HIST_RUNS, st->hist_runs);
    b2_put64(r3 + Z8P_R4_HIST_OK, st->hist_ok);
    b2_put64(r3 + Z8P_R4_HIST_CHAIN_FAIL, st->hist_chain_fail);
    b2_put64(r3 + Z8P_R4_CAND26_VA, st->cand26_va);
    b2_put32(r3 + Z8P_R4_CAND26_CALLS, st->cand26_calls);
    b2_put32(r3 + Z8P_R4_CAND26_ACTIVE, st->cand26_active);
    b2_put32(r3 + Z8P_R4_CAND26_SLOTS, st->cand26_slots);
    /* [Z8P_R4_CAND26_IDX .. Z8P_R4_CAND26_END) already holds the raw
     * snapshots captured by the tap in the image that was just copied. */
    /* ---- Phase R5 telemetry (same Z8R5REID section) ------------------ */
    b2_zero(r3 + Z8P_R5_MAGIC,
            Z8P_R19_T_MAGIC_OFF - Z8P_R5_MAGIC);
    /* The GR14 table at 0x8B0 was copied from the capture image by the
     * caller; it must survive this build pass untouched. */
    /* "Z8R5THM" as one little-endian u64: 7 chars + NUL. */
    b2_put64(r3 + Z8P_R5_MAGIC, 0x004D48543552385Aull);
    /* The control theme block is already in exact file order
     * (af_color, calls_active, total_calls, hits[3], lr[4]) and the b2p
     * cand26 block is already in exact file order, so two copies publish
     * both. */
    b2_copy(r3 + Z8P_R5_AF_COLOR,
            (const void *)(uintptr_t)&c->r5_theme,
            (uint32_t)sizeof(c->r5_theme));
    b2_copy(r3 + Z8P_R5_CAND26_RAW_VA,
            (const void *)(uintptr_t)&st->cand26_va,
            Z8P_R5_THEME_END - Z8P_R5_CAND26_RAW_VA);
    /* ---- Phase R8 cand26-rescue + LiveView telemetry ----------------- */
    b2_zero(r3 + Z8P_R8_MAGIC,
            Z8P_R19_T_MAGIC_OFF - Z8P_R8_MAGIC);
    b2_put32(r3 + Z8P_R8_MAGIC, Z8P_R8_MAGIC_VAL);
    {
        uint8_t *l2img = (uint8_t *)(uintptr_t)c->l2.buf_ptr;
        /* The L2 image is a heap buffer; only dereference it when the L2
         * owner has published a fully attached, correctly sized image. */
        if (c->l2.ready != 0u && l2img != 0 &&
            c->l2.buf_bytes >= Z8P_L2_FILE_BYTES) {
            b2_put32(r3 + Z8P_R8_LV_FRAMES,
                     b2_g32(l2img, Z8P_L2_H_LV_FRAMES));
            b2_put32(r3 + Z8P_R8_LV_LAST,
                     b2_g32(l2img, Z8P_L2_H_LV_LAST));
        }
    }
    b2_put32(r3 + Z8P_R8_RESCUES, st->cand26_rescues);
    b2_put32(r3 + Z8P_R8_OBJ_OK, st->cand26_obj_ok);
    b2_put32(r3 + Z8P_R8_OBJ_MULTI, st->cand26_obj_multi);
    b2_put32(r3 + Z8P_R8_OBJ_BAD, st->cand26_obj_bad);
    b2_put32(r3 + Z8P_R8_POOL_CAL_OK, st->pool_cal_ok);
    b2_put16(r3 + Z8P_R8_DENOM_W, st->pool_denom_w);
    b2_put16(r3 + Z8P_R8_DENOM_H, st->pool_denom_h);
    b2_put64(r3 + Z8P_R8_POOL_VA, st->pool_va);
    for (i = 0u; i < Z8P_R8_P3_WORDS; i++) {
        b2_put16(r3 + Z8P_R8_P3 + 2u * i, st->cand26_p3[i]);
    }
    for (i = 0u; i < Z8P_R8_P0_WORDS; i++) {
        b2_put16(r3 + Z8P_R8_P0 + 2u * i, st->cand26_p0[i]);
    }
    b2_put32(r3 + Z8P_R8_MODE_OVERRIDES, st->mode_overrides);
    /* ---- Phase R9 zero-blind-spot diagnostic tail ------------------- */
    b2_put32(r3 + Z8P_R9_CAND26_BAD_CLS, st->cand26_bad_cls);
    b2_put32(r3 + Z8P_R9_CAND26_BAD_POS, st->cand26_bad_pos);
    b2_put32(r3 + Z8P_R9_CAND26_BAD_SZ, st->cand26_bad_sz);
    b2_put32(r3 + Z8P_R9_CAND26_LAST_BAD_RAW, st->cand26_last_bad_raw);
    /* ---- Phase R19 compact telemetry tail (0x890, 0x100 B, "R19T") ----
     * The retired R16T 0x80-byte block is replaced by 64 x u32.  Everything
     * after the used words up to 0xB80 is zero-filled so no stale
     * capture-image bytes can leak into the 28,420-byte file. */
    b2_zero(r3 + Z8P_R19_T_MAGIC_OFF,
            Z8P_B2P_REID_BYTES - Z8P_R19_T_MAGIC_OFF);
    b2_copy(r3 + Z8P_R19_T_MAGIC_OFF, "R19T", 4u);
    b2_put32(r3 + Z8P_R19_T_VERSION_OFF, Z8P_R19_T_VERSION);
    b2_put32(r3 + Z8P_R19_T_SIZE_OFF, Z8P_R19_T_BYTES);
    b2_put32(r3 + Z8P_R19_T_VOTE_CALLS_OFF, c->r19.vote.calls);
    b2_put32(r3 + Z8P_R19_T_VOTE_N2_CALLS_OFF, c->r19.vote.n2_calls);
    b2_put32(r3 + Z8P_R19_T_VOTE_SPLITS_OFF, c->r19.vote.splits);
    b2_put32(r3 + Z8P_R19_T_VOTE_OVERRIDES_OFF, c->r19.vote.overrides);
    b2_put32(r3 + Z8P_R19_T_VOTE_MAXN_OFF, c->r19.vote.max_n);
    b2_put32(r3 + Z8P_R19_T_VOTE_LASTN_OFF, c->r19.vote.last_n);
    b2_put32(r3 + Z8P_R19_T_VOTE_LAST_T_OFF, (uint32_t)c->r19.vote.last_t);
    b2_put32(r3 + Z8P_R19_T_VOTE_T_MAX_OFF, (uint32_t)c->r19.vote.t_max);
    b2_put32(r3 + Z8P_R19_T_VOTE_PREV_POS_OFF,
             (uint32_t)c->r19.vote.prev_pos);
    b2_put32(r3 + Z8P_R19_T_VOTE_PREV_VALID_OFF, c->r19.vote.prev_valid);
    b2_put32(r3 + Z8P_R19_T_VOTE_LAST_OUT_OFF,
             (uint32_t)c->r19.vote.last_out);
    b2_put32(r3 + Z8P_R19_T_VOTE_MAX_SPREAD_OFF,
             (uint32_t)c->r19.vote.max_spread);
    b2_put32(r3 + Z8P_R19_T_VOTE_LAST_SPREAD_OFF,
             (uint32_t)c->r19.vote.last_spread);
    b2_put32(r3 + Z8P_R19_T_VOTE_N2_SUM_OFF, c->r19.vote.n2_sum);
    b2_put32(r3 + Z8P_R19_T_VOTE_SHADOW_SPLITS_OFF,
             c->r19.vote.shadow_splits);
    b2_put32(r3 + Z8P_R19_T_VOTE_SHADOW_OVERRIDES_OFF,
             c->r19.vote.shadow_overrides);
    b2_put32(r3 + Z8P_R19_T_VOTE_SHADOW_LAST_OUT_OFF,
             (uint32_t)c->r19.vote.shadow_last_out);
    for (i = 0u; i < 8u; i++) {
        b2_put32(r3 + Z8P_R19_T_VOTE_SPREAD_HIST_OFF + 4u * i,
                 c->r19.vote.spread_hist[i]);
    }
    b2_put32(r3 + Z8P_R19_T_COAST_CALLS_OFF, c->r19.coast.calls);
    b2_put32(r3 + Z8P_R19_T_COAST_HOLDS_OFF, c->r19.coast.holds);
    b2_put32(r3 + Z8P_R19_T_COAST_RELEASES_OFF, c->r19.coast.releases);
    b2_put32(r3 + Z8P_R19_T_COAST_RUN_OFF, c->r19.coast.run);
    b2_put32(r3 + Z8P_R19_T_COAST_MIN_ERR_OFF,
             (uint32_t)c->r19.coast.min_err);
    b2_put32(r3 + Z8P_R19_T_COAST_MAX_ERR_OFF,
             (uint32_t)c->r19.coast.max_err);
    b2_put32(r3 + Z8P_R19_T_COAST_LAST_RAW_OFF,
             (uint32_t)c->r19.coast.last_raw);
    b2_put32(r3 + Z8P_R19_T_COAST_LAST_OUT_OFF,
             (uint32_t)c->r19.coast.last_out);
    b2_put32(r3 + Z8P_R19_T_COAST_LAST_T_OFF,
             (uint32_t)c->r19.coast.last_t);
    b2_put32(r3 + Z8P_R19_T_VIS_GEAR_OFF, c->r19.vis.gear);
    b2_put32(r3 + Z8P_R19_T_VIS_DB_OFF, c->r19.vis.db);
    b2_put32(r3 + Z8P_R19_T_VIS_CX_OFF, c->r19.vis.cx);
    b2_put32(r3 + Z8P_R19_T_VIS_CY_OFF, c->r19.vis.cy);
    b2_put32(r3 + Z8P_R19_T_BIRD_REJECT_MASK_OFF, c->r19.bird_reject_mask);
    b2_put32(r3 + Z8P_R19_T_ANIMAL_MODE_CALLS_OFF,
             c->r19.ai.animal_mode_calls);
    b2_put32(r3 + Z8P_R19_T_ANIMAL_CLASS2_CALLS_OFF,
             c->r19.ai.animal_class2_calls);
    b2_put32(r3 + Z8P_R19_T_ANIMAL_GATE_PASS_OFF,
             c->r19.ai.animal_gate_pass);
    b2_put32(r3 + Z8P_R19_T_ANIMAL_WORKER_RUNS_OFF,
             c->r19.ai.animal_worker_runs);
    b2_put32(r3 + Z8P_R19_T_ANIMAL_WRITE_P4_OFF,
             c->r19.ai.animal_write_p4);
    b2_put32(r3 + Z8P_R19_T_ANIMAL_WRITE_P0_OFF,
             c->r19.ai.animal_write_p0);
    b2_put32(r3 + Z8P_R19_T_NEON_RUNS_OFF, c->r19.ai.neon_runs);
    b2_put32(r3 + Z8P_R19_T_NEON_LAST_US_OFF, c->r19.ai.neon_last_us);
    b2_put32(r3 + Z8P_R19_T_CRC_SKIPS_OFF, c->r19.ai.crc_skips);
    /* R19 Table-3 highres_body telemetry, reusing two reserved words. */
    b2_put64(r3 + Z8P_R19_T_ANIMAL_P1_RUNS_OFF,
             (uint64_t)c->r19.animal.p1_runs |
             ((uint64_t)c->r19.animal.write_p1 << 32));
    /* R19 live 3x3 visual-box grid-consensus evidence. */
    b2_put32(r3 + Z8P_R19_T_VOTE_GRID_OK_OFF,
             c->r19.vote.vote_grid_ok);
    b2_put32(r3 + Z8P_R19_T_VOTE_GRID_CELLS_OFF,
             c->r19.vote.vote_grid_cells_last);
    /* R19 post-boot adaptive Gear mirror.  Z8BRL2.BIN is written once at
     * boot, so these read-only words are the only real-camera view of the
     * later Gear 2 activity.  No Gear logic or SD write is changed. */
    b2_put32(r3 + Z8P_R19_T_L2_TIGHTENS_OFF, c->l2.adapt_tightens);
    b2_put32(r3 + Z8P_R19_T_L2_WIDENS_WRITES_OFF,
             (c->l2.adapt_ff_widens & 0xFFFFu) |
             ((c->l2.adapt_writes & 0xFFFFu) << 16));
    {
        uint64_t pub = __atomic_load_n(&c->l2.ff_pub, __ATOMIC_ACQUIRE);
        b2_put32(r3 + Z8P_R19_T_L2_STATE_FF_OFF,
                 (c->l2.adapt_cur_gear & 0xFFu) |
                 ((c->l2.adapt_max_gear & 0xFFu) << 8) |
                 (((uint32_t)(pub & 0xFFu)) << 16) |
                 (((uint32_t)((pub >> 8) & 0xFFu)) << 24));
    }
}

uint32_t z8p_b2_build(struct z8p_control *c)
{
    z8p_b2_state_t *st;
    uint8_t *p;
    uint32_t len, crc, i;

    if (c == 0) return 0u;
    st = &c->b2p;
    if (st->ready == 0u || st->cap_ptr == 0ull || st->file_ptr == 0ull) {
        return 0u;
    }
    if (!z8p_b2_try_lock(c)) return 0u;

    p = (uint8_t *)(uintptr_t)st->file_ptr;
    b2_copy(p, (const void *)(uintptr_t)st->cap_ptr,
            Z8P_B2P_FILE_BYTES - 4u);
    b2_copy(p + Z8P_B2P_H_MAGIC, Z8P_B2P_MAGIC, 8u);
    b2_put32(p + Z8P_B2P_H_VERSION, Z8P_B2P_VERSION);
    b2_put32(p + Z8P_B2P_H_HEADER, Z8P_B2P_HEADER);
    b2_put32(p + Z8P_B2P_H_FILE_BYTES, Z8P_B2P_FILE_BYTES);
    b2_put32(p + Z8P_B2P_H_PEOPLE_REC, Z8P_B2P_PEOPLE_REC);
    b2_put32(p + Z8P_B2P_H_CAND_REC, Z8P_B2P_CAND_REC);
    b2_put32(p + Z8P_B2P_H_PEOPLE_MAX, Z8P_B2P_PEOPLE_MAX);
    b2_put32(p + Z8P_B2P_H_CAND_MAX, Z8P_B2P_CAND_MAX);
    b2_put32(p + Z8P_B2P_H_PEOPLE_COUNT, st->people_count);
    b2_put32(p + Z8P_B2P_H_CAND_COUNT, st->cand_count);
    b2_put32(p + Z8P_B2P_H_PEOPLE_NZ,
             (uint32_t)st->people_nonzero_hits);
    b2_put64(p + Z8P_B2P_H_PEOPLE_CALLS, st->people_calls);
    b2_put64(p + Z8P_B2P_H_CAND_CALLS, st->cand_calls);
    for (i = 0u; i < 8u; i++) {
        b2_put32(p + Z8P_B2P_H_MODE_COUNTS + 4u * i, st->mode_counts[i]);
    }
    b2_put32(p + Z8P_B2P_H_CLASS_VALID, st->class_table_valid);
    for (i = 0u; i < Z8P_B2P_CLASS_WORDS; i++) {
        b2_put32(p + Z8P_B2P_H_CLASS_TABLE + 4u * i, st->class_table[i]);
    }
    b2_put32(p + Z8P_B2P_H_PEOPLE_SEQ, st->people_seq);
    b2_put32(p + Z8P_B2P_H_CAND_SEQ, st->cand_seq);
    b2_put64(p + Z8P_B2P_H_IDLE_SKIPPED, st->idle_bg_skipped);
    b2_put64(p + Z8P_B2P_H_CAND_HOOK_VA, Z8P_B2P_CAND_HOOK_VA);
    b2_put32(p + Z8P_B2P_H_CAND_ACTIVE, st->cand_active_last);
    b2_put32(p + Z8P_B2P_H_CAND_DISTINCT, st->cand_distinct_last);
    b2_put32(p + Z8P_B2P_H_CAND_RECORDS, st->cand_records_last);
    b2_put32(p + Z8P_B2P_H_PEOPLE_MULTI, st->people_multi);
    b2_put32(p + Z8P_B2P_H_PEOPLE_VALID, st->people_valid);
    b2_put32(p + Z8P_B2P_H_CLASS_READS, st->class_table_reads);
    b2_put32(p + Z8P_B2P_H_PEOPLE_USED, st->people_used);
    b2_put64(p + Z8P_B2P_H_REID_LOCKS, st->reid.locks);
    b2_put64(p + Z8P_B2P_H_REID_SWAPS, st->reid.swaps);
    b2_put64(p + Z8P_B2P_H_REID_EYE, st->reid.eye_promotes);
    b2_put64(p + Z8P_B2P_H_REID_COAST, st->reid.coast_recoveries);
    b2_put64(p + Z8P_B2P_H_REID_REJECTS, st->reid.rejects);
    b2_build_r5(p, st, c);
    z8p_b2_unlock(c);

    len = Z8P_B2P_FILE_BYTES;
    crc = z8p_crc32(p, len - 4u);
    b2_put32(p + len - 4u, crc);
    return len;
}
#else
/* 04.64.00 release cave-budget trim: Z8BR_B2P.BIN is compiled out in release
 * builds (z8p_b2_write returns before any build).  The complete 2,644-byte
 * serializer (and b2_build_r5) therefore never needs to be linked; the live
 * taps, classifiers, counters and every Part B/Host check stay identical.
 * A tiny returning stub keeps the public symbol resolvable. */
uint32_t z8p_b2_build(struct z8p_control *c)
{
    (void)c;
    return 0u;
}
#endif

static void b2_heartbeat(z8p_control_t *c)
{
    c->slim_heartbeat++;
    c->slim_hb_cv = z8p_read_cv();
    b2_dmb();
}

int z8p_b2_write(struct z8p_control *c)
{
    z8p_b2_state_t *st;
    uint32_t len;
    int ok;

    if (c == 0) return 0;
    st = &c->b2p;
    if (st->ready == 0u) return 0;
#if !Z8P_CARD_LOGS_ENABLED
    /* Release: Z8BR_B2P.BIN is compiled out.  The read-only B2 taps, the
     * class table, the histogram task and every counter keep running; only
     * the 28,420 B serializer and the A:/B: open/write are skipped. */
    return 0;
#endif
    len = z8p_b2_build(c);
    if (len == 0u) return 0;
    b2_heartbeat(c);
    ok = z8p_card_write(Z8P_B2P_PATH_A,
                        (const uint8_t *)(uintptr_t)st->file_ptr, len);
    if (ok == 0) {
        ok = z8p_card_write(Z8P_B2P_PATH_B,
                            (const uint8_t *)(uintptr_t)st->file_ptr, len);
    }
    b2_heartbeat(c);
    if (ok != 0) {
        st->writes++;
        st->last_written_total = st->people_count + st->cand_count;
        /* Publish the R20 highres rescue count that is now safely on the SD
         * card in the capture-image scratch (never exported, never CRC'd). */
        if (st->cap_ptr != 0ull) {
            uint8_t *cap = (uint8_t *)(uintptr_t)st->cap_ptr;
            b2_put32(cap + Z8P_R19_SCRATCH_OFF + 8u,
                     (uint32_t)c->af.r20.rescues);
        }
    }
    return ok;
}

/* ------------------------------------------------------------------ */
/* Lifecycle / poll                                                    */
/* ------------------------------------------------------------------ */
int z8p_b2_attach(struct z8p_control *c, void *cap, void *file,
                  uint32_t bytes, uint64_t mock_base, uint32_t mock_span)
{
    if (c == 0 || cap == 0) return 0;
    if (bytes < Z8P_B2P_CAP_BYTES) return 0;
    if (((uintptr_t)cap & 7ull) != 0ull) return 0;
    if (file != 0 && ((uintptr_t)file & 7ull) != 0ull) return 0;
    if ((mock_span & 3u) != 0u) return 0;
    b2_zero(cap, bytes);
    if (file != 0) {
        b2_zero(file, bytes);
    }
    b2_zero((void *)&c->b2p, (uint32_t)sizeof(c->b2p));
    c->b2p.cap_ptr = (uint64_t)(uintptr_t)cap;
    /* 04.53.01 P0: release mode passes file == NULL; file_ptr stays 0 and
     * every consumer guards it. */
    c->b2p.file_ptr = (file != 0) ? (uint64_t)(uintptr_t)file : 0ull;
    c->b2p.mock_base = mock_base;
    c->b2p.mock_span = mock_span;
    c->b2p.class_table_va = Z8P_B2P_CLASS_TABLE_VA;
    /* Grade-A calibration pair.  The silicon VA is only installed for the
     * silicon image; a host/QEMU mock must point it at its own alias (a 0
     * here disables calibration and therefore the rescue write).  The
     * silicon constant also falls inside the accepted 0xA aperture, so
     * leaving it set in a 64-bit host process would dereference an
     * unmapped address. */
    c->b2p.scale_va = (mock_span == 0u) ? Z8P_R8_SCALE_VA : 0ull;
    /* On silicon these two live Nikon addresses are fixed and mapped.  A
     * host/QEMU test attaches a mock window instead and must point them at
     * its own aliases; leaving the silicon VAs here would dereference
     * unmapped memory in a 64-bit host process. */
    if (mock_span == 0u) {
        c->b2p.d2_va = Z8P_L2_D2;
        c->b2p.d0_va = Z8P_L2_D0;
        c->b2p.af_ctx_va = Z8P_L2_CTX_FRAME;
    } else {
        c->b2p.d2_va = 0ull;
        c->b2p.d0_va = 0ull;
        c->b2p.af_ctx_va = 0ull;
    }
    c->b2p.boot_cv = z8p_read_cv();
    /* The GV idle detector starts at attach time.  A paint that happens
     * before attach is intentionally lost (attach zeroes the controller). */
    *(volatile uint64_t *)(uintptr_t)((uint8_t *)cap +
                                     Z8P_R19_SCRATCH_OFF) =
        c->b2p.boot_cv;
    c->b2p.ready = 1u;
    b2_dmb();
    return 1;
}

int z8p_b2_init(struct z8p_control *c)
{
    if (c == 0) return 0;
    if (c->b2p.ready != 0u) return 1;
#ifdef Z8_PROBE_HOST_TEST
    return 0;
#else
    void *raw;
    uintptr_t p;

#if !Z8P_CARD_LOGS_ENABLED
    /* 04.53.01 P0: only the live capture image is needed; the card serializer
     * image is never allocated, so file_ptr stays 0 (guarded everywhere). */
    raw = z8p_l2_heap_alloc(Z8P_B2P_IMAGE_STRIDE + 128u);
    if (raw == 0) return 0;
    p = ((uintptr_t)raw + 63u) & ~(uintptr_t)63u;
    if (!z8p_b2_attach(c, (void *)p, 0,
                       Z8P_B2P_IMAGE_STRIDE, 0ull, 0u)) {
        ((void (*)(void *))(uintptr_t)0x40D2C448ull)(raw);
        return 0;
    }
    return 1;
#else
    raw = z8p_l2_heap_alloc(2u * Z8P_B2P_IMAGE_STRIDE + 128u);
    if (raw == 0) return 0;
    p = ((uintptr_t)raw + 63u) & ~(uintptr_t)63u;
    if (!z8p_b2_attach(c, (void *)p,
                       (void *)(p + (uintptr_t)Z8P_B2P_IMAGE_STRIDE),
                       Z8P_B2P_IMAGE_STRIDE, 0ull, 0u)) {
        return 0;
    }
    return 1;
#endif
#endif
}

void z8p_b2_reset(struct z8p_control *c)
{
    uint32_t old;
    if (c == 0) return;
    old = c->b2p.lock;
    if (old != 0u) c->r16.b2_reset_while_locked++;
    /* A genuine reset starts a new owner epoch; the old task's unlock tag no
     * longer matches, so it can never clear the new owner's lock. */
    c->r16.epoch++;
    b2_zero(&c->b2p, (uint32_t)sizeof(c->b2p));
    c->b2p.lock = 0u;
}

int z8p_b2_poll(struct z8p_control *c)
{
    static const uint32_t milestones[Z8P_B2P_MAX_WRITES] =
        {2u, 6u, 12u, 18u, 24u};
    z8p_b2_state_t *st;
    uint64_t cv, gap;
    uint32_t total, milestone, idle, due;
    uint32_t idle_snap;
    int did = 0;

    if (c == 0) return 0;
    /* 04.53.01 P0: no Nikon-DDR touch while the camera is in standby. */
    if (!z8p_lv_on(c)) return 0;
    if (c->b2p.ready == 0u && !z8p_b2_init(c)) return 0;
    st = &c->b2p;

    /* Run #13 fix: read the 15-word runtime class table as soon as the L2
     * table is live, independent of any candidate hit. */
    if (c->l2.table_done != 0u && st->class_table_valid == 0u) {
        b2_class_table_read(c);
    }

    cv = z8p_read_cv();
    if (st->boot_cv == 0ull) st->boot_cv = cv;
    gap = b2_ms_ticks(c, Z8P_B2P_POLL_MS);
    if (st->last_poll_cv != 0ull && cv >= st->last_poll_cv &&
        cv - st->last_poll_cv < gap) {
        return 0;
    }
    if (st->last_poll_cv != 0ull && cv < st->last_poll_cv) {
        st->last_poll_cv = cv;
        st->last_write_try_cv = 0ull;
    }
    st->last_poll_cv = cv;

    if (st->class_table_valid == 0u && c->l2.table_done != 0u) {
        b2_class_table_read(c);
    }

    total = st->people_count + st->cand_count;
    /* R19: the retired R6 GV380T paint observer no longer has any writer, so
     * its dirty-trigger words and idle flush are dead code and are removed. */
#if Z8P_KEEP_CAPTURE
    /* The milestone writer only feeds the compiled-out Z8BR_B2P.BIN. */
    if (st->writes < Z8P_B2P_MAX_WRITES && total > st->last_written_total) {
        milestone = (total > st->last_written_total &&
                     total >= milestones[st->writes]) ? 1u : 0u;
        idle_snap = (st->last_snap_cv != 0ull && cv >= st->last_snap_cv &&
                     cv - st->last_snap_cv >=
                         b2_ms_ticks(c, Z8P_B2P_IDLE_WRITE_MS)) ? 1u : 0u;
        idle = idle_snap;
        due = (milestone != 0u || idle != 0u) ? 1u : 0u;
        if (due != 0u && st->last_write_try_cv != 0ull &&
            cv >= st->last_write_try_cv &&
            cv - st->last_write_try_cv <
                b2_ms_ticks(c, Z8P_B2P_WRITE_GAP_MS)) {
            due = 0u;
        }
        if (due != 0u) {
            /* Best-effort lock probe: never spin, and never burn the 4 s
             * cooldown because a hot tap happened to hold the lock. */
            if (z8p_b2_try_lock(c)) {
                z8p_b2_unlock(c);
                st->last_write_try_cv = cv;
                if (z8p_b2_write(c) != 0) did = 1;
            }
        }
    }
#else
    (void)total; (void)milestone; (void)idle; (void)due;
    (void)idle_snap;
#endif
    return did;
}

