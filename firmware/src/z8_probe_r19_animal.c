/*
 * Phase R19 (04.52.rJ) -- Animal (mode==1, class==2) activation, P4/P0/P1
 * eye-offset writeback and the CPU0 Hook #5 entry.
 *
 * This translation unit is split out of z8_probe_r19.c so the hot Hook #7
 * vote object carries ZERO integer division instructions (the stage_r19
 * asm audit gates that explicitly).  The Animal zoom scaling below is a
 * runtime divisor and therefore lives here, byte-for-byte identical to the
 * proven R18 behaviour.
 */
#include "z8_probe.h"
#include "z8_probe_r19.h"

#define R19A_AF_FULL_W   8256u
#define R19A_AF_FULL_H   5504u

static void r19a_dmb(void)
{
#ifdef Z8_PROBE_HOST_TEST
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
#else
    __asm__ volatile("dmb ish" ::: "memory");
#endif
}

static uint16_t r19a_ld16(const void *p)
{
    return *(const volatile uint16_t *)p;
}

static uint32_t r19a_ld32(const void *p)
{
    return *(const volatile uint32_t *)p;
}

static void r19a_st16(void *p, uint32_t v)
{
    *(volatile uint16_t *)p = (uint16_t)v;
}

/* ------------------------------------------------------------------ */
/* Animal (mode==1, class==2) activation / writeback                   */
/* ------------------------------------------------------------------ */
/* A localised descriptor: in-frame, 48..5500 x 48..4500, score >= min. */
static int r19_desc_geom_ok(uint32_t cx, uint32_t cy, uint32_t w, uint32_t h,
                            uint32_t score, uint32_t min_score)
{
    /* Unsigned range tricks keep this to four comparisons. */
    return (cx < R19A_AF_FULL_W && cy < R19A_AF_FULL_H &&
            (w - 48u) <= (5500u - 48u) &&
            (h - 48u) <= (4500u - 48u) &&
            score >= min_score) ? 1 : 0;
}

int z8p_r19_animal_is_active(const uint8_t *r,
                             uint16_t *p0cx, uint16_t *p0cy,
                             uint16_t *p0w, uint16_t *p0h,
                             uint32_t *p0_score, uint32_t *src,
                             uint32_t *result_seq)
{
    const uint8_t *rec0;
    uint32_t cx, cy, w, h, score;
    uint32_t ex, ey, ew, eh, es, ef;
    int p0_ok, p4_ok;

    if (r == 0) return 0;
    if (r19a_ld32(r + 0x00u) != 1u) return 0;          /* mode 1 only */
    if (r19a_ld32(r + 0x08u) != 0x00010101u) return 0; /* exact header */
    rec0 = r + 0x10u;
    if (r19a_ld32(rec0 + 0x10u) != 2u) return 0;       /* type 2 */
    if (r19a_ld32(rec0 + 0x14u) != 2u) return 0;       /* class 2 */
    if (r19a_ld32(rec0 + 0x18u) == 0u) return 0;       /* valid != 0 */

    /* P0 head/body (rec+0x24, flag at rec+0x2E). */
    cx = r19a_ld16(rec0 + 0x24u);
    cy = r19a_ld16(rec0 + 0x26u);
    w = r19a_ld16(rec0 + 0x28u);
    h = r19a_ld16(rec0 + 0x2Au);
    score = r19a_ld16(rec0 + 0x2Cu);
    p0_ok = (r19a_ld16(rec0 + 0x2Eu) == 0u &&
             r19_desc_geom_ok(cx, cy, w, h, score, Z8P_AF_SCORE_MIN)) ? 1 : 0;

    /* P4 eye (rec+0x74, flag at rec+0x7E). */
    ex = r19a_ld16(rec0 + 0x74u);
    ey = r19a_ld16(rec0 + 0x76u);
    ew = r19a_ld16(rec0 + 0x78u);
    eh = r19a_ld16(rec0 + 0x7Au);
    es = r19a_ld16(rec0 + 0x7Cu);
    ef = r19a_ld16(rec0 + 0x7Eu);
    p4_ok = (ew != 0u && eh != 0u && ew <= 4000u && eh <= 4000u &&
             ex < R19A_AF_FULL_W && ey < R19A_AF_FULL_H &&
             ef == 0u && es >= Z8P_AF_SCORE_MIN) ? 1 : 0;

    if (p0_ok != 0) {
        /* Priority 1: P4 eye with the P0 head as crop anchor.
         * Priority 2: P0 head/body. */
        if (src) *src = (p4_ok != 0) ? Z8P_AF_SRC_P4 : Z8P_AF_SRC_P0;
    } else {
        if (p4_ok != 0) return 0;   /* an eye without a head anchor */
        /* Priority 3: highres_body.  P0 and P4 are both inactive, so the
         * P1 body box (rec+0x38, flag at +0x42) becomes the crop anchor.
         * That descriptor is never written back. */
        cx = r19a_ld16(rec0 + 0x38u);
        cy = r19a_ld16(rec0 + 0x3Au);
        w = r19a_ld16(rec0 + 0x3Cu);
        h = r19a_ld16(rec0 + 0x3Eu);
        score = r19a_ld16(rec0 + 0x40u);
        if (r19a_ld16(rec0 + 0x42u) != 0u ||
            r19_desc_geom_ok(cx, cy, w, h, score,
                             Z8P_AF_P1_SCORE_MIN) == 0) {
            return 0;
        }
        if (src) *src = Z8P_AF_SRC_P1_ANIMAL;
    }

    if (p0cx) *p0cx = (uint16_t)cx;
    if (p0cy) *p0cy = (uint16_t)cy;
    if (p0w) *p0w = (uint16_t)w;
    if (p0h) *p0h = (uint16_t)h;
    if (p0_score) *p0_score = score;
    if (result_seq) *result_seq = r19a_ld32(r + 0x04u);
    return 1;
}

/* The Animal eye offset reuses the proven z8p_af_ff_t seqlock slot.  The
 * worker tags it with ff.animal = 1 and src_slot = P4 (2) or P0 (1); the
 * Bird Hook #1 writeback rejects every ff.animal != 0 record. */
int z8p_r19_animal_try_apply(z8p_control_t *c, uint8_t *r, uint64_t now)
{
    z8p_af_ff_t ff;
    uint16_t p0cx, p0cy, p0w, p0h;
    uint32_t p0score, src, rseq;
    uint32_t s1, s2, wrote_src = Z8P_AF_SRC_P0;
    uint64_t f, fresh, skew;
    int32_t dx, dy, tx, ty, lim_x, lim_y;

    if (c == 0 || r == 0) return 0;
    /* LAYER 1 of the Human immunity: mode==0 can never even be read below. */
    if (r19a_ld32(r + 0x00u) != 1u) return 0;
    if ((c->flags & Z8P_R19_DISABLE) != 0u) return 0;
    if (!z8p_r19_animal_is_active(r, &p0cx, &p0cy, &p0w, &p0h,
                                  &p0score, &src, &rseq)) return 0;
    (void)p0score;
    (void)rseq;
    /* The activation gate above proves a 48..5500 x 48..4500 anchor, so no
     * separate zero-size test is needed. */

    s1 = c->af.ff.seq;
    if ((s1 & 1u) != 0u) return 0;
    r19a_dmb();
    ff.seq = c->af.ff.seq;
    ff.valid = c->af.ff.valid;
    ff.cv = c->af.ff.cv;
    ff.head_w = c->af.ff.head_w;
    ff.head_h = c->af.ff.head_h;
    ff.dx_eye = c->af.ff.dx_eye;
    ff.dy_eye = c->af.ff.dy_eye;
    ff.src_slot = c->af.ff.src_slot;
    ff.animal = c->af.ff.animal;
    r19a_dmb();
    s2 = c->af.ff.seq;
    if (s1 != s2 || (s2 & 1u) != 0u || ff.seq != s1) return 0;
    if (ff.valid == 0u || ff.animal != 1u || ff.src_slot != (uint8_t)src ||
        ff.head_w == 0u || ff.head_h == 0u) return 0;
    f = c->cntfrq ? c->cntfrq : 62500000ull;
    fresh = (f / 1000ull) * (uint64_t)Z8P_AF_FRESH_MS;
    skew = z8p_skew_ticks(f);
    if (!z8p_age_ok(now, ff.cv, fresh, skew)) return 0;

    /* Zoom-invariant, strictly integer scaling of the P0-anchored offset. */
    dx = ((int32_t)ff.dx_eye * (int32_t)p0w) / (int32_t)ff.head_w;
    dy = ((int32_t)ff.dy_eye * (int32_t)p0h) / (int32_t)ff.head_h;
    tx = (int32_t)p0cx + dx;
    ty = (int32_t)p0cy + dy;
    if (tx < 0 || tx >= 8280 || ty < 0 || ty >= 5520) return 0;

    if (src == Z8P_AF_SRC_P4) {
        uint32_t ew = r19a_ld16(r + 0x10u + 0x78u);
        uint32_t eh = r19a_ld16(r + 0x10u + 0x7Au);
        if (ew == 0u || eh == 0u) return 0;
        lim_x = (int32_t)((ew * Z8P_AF_SHIFT_PCT) / 100u);
        lim_y = (int32_t)((eh * Z8P_AF_SHIFT_PCT) / 100u);
    } else {
        lim_x = (int32_t)((p0w * Z8P_AF_SHIFT_PCT) / 100u);
        lim_y = (int32_t)((p0h * Z8P_AF_SHIFT_PCT) / 100u);
    }
    if ((dx < 0 ? -dx : dx) > lim_x || (dy < 0 ? -dy : dy) > lim_y) {
        return 0;
    }

    /* Apply to the primary record only.  Animal subjects are carried in
     * rec0; aliases are never rewritten, so the writeback surface stays the
     * smallest possible (P4.cx/cy, P0.cx/cy or P1.cx/cy, nothing else).
     * The exact type==2/class==2/valid!=0 gate was just re-proven by
     * z8p_r19_animal_is_active() on this same record above. */
    {
        uint8_t *rec = r + 0x10u;
        uint32_t rw, rh;
        if (src == Z8P_AF_SRC_P1_ANIMAL) {
            /* P1 highres_body.  z8p_r19_animal_is_active() above just
             * re-evaluated this exact record and returned P1 only because
             * P0 and P4 were inactive and P1 was active, so no further
             * activation scan is needed here.  Pin the anchor geometry and
             * the P1 flag, then write ONLY P1.cx/cy. */
            if (r19a_ld16(rec + 0x42u) != 0u) return 0;
            rw = r19a_ld16(rec + 0x3Cu);
            rh = r19a_ld16(rec + 0x3Eu);
            if (rw != p0w || rh != p0h) return 0;
            /* The inference-time P1 anchor must still be this exact box. */
            if ((uint32_t)ff.head_w != p0w ||
                (uint32_t)ff.head_h != p0h) return 0;
            r19a_st16(rec + 0x38u, (uint32_t)tx);
            r19a_st16(rec + 0x3Au, (uint32_t)ty);
            wrote_src = Z8P_AF_SRC_P1_ANIMAL;
        } else {
            rw = r19a_ld16(rec + 0x28u);
            rh = r19a_ld16(rec + 0x2Au);
            if (rw != p0w || rh != p0h) return 0;
            if (src == Z8P_AF_SRC_P4) {
                uint32_t ew = r19a_ld16(rec + 0x78u);
                uint32_t eh = r19a_ld16(rec + 0x7Au);
                uint32_t ef = r19a_ld16(rec + 0x7Eu);
                if (ew == 0u || eh == 0u || ef != 0u) return 0;
                r19a_st16(rec + 0x74u, (uint32_t)tx);
                r19a_st16(rec + 0x76u, (uint32_t)ty);
                wrote_src = Z8P_AF_SRC_P4;
            } else {
                r19a_st16(rec + 0x24u, (uint32_t)tx);
                r19a_st16(rec + 0x26u, (uint32_t)ty);
            }
        }
    }
    r19a_dmb();
    if (wrote_src == Z8P_AF_SRC_P4) {
        c->r19.ai.animal_write_p4++;
    } else if (wrote_src == Z8P_AF_SRC_P1_ANIMAL) {
        c->r19.animal.write_p1++;
    } else {
        c->r19.ai.animal_write_p0++;
    }
    return 1;
}

int z8p_r19_animal_cpu0(z8p_control_t *c, uint8_t *r)
{
    uint32_t cls, bird_prio = 0u;
    uint64_t now, f, fresh, skew;
    int applied;

    if (c == 0 || r == 0) return 0;
    if (r19a_ld32(r + 0x00u) != 1u) return 0;
    c->r19.ai.animal_mode_calls++;
    cls = r19a_ld32(r + 0x10u + 0x14u);
    if (cls != 2u) return 0;
    c->r19.ai.animal_class2_calls++;

    /* Gate: exact header, type 2, valid != 0 (mode and class proven above). */
    if (r19a_ld32(r + 0x08u) != 0x00010101u) return 0;
    if (r19a_ld32(r + 0x10u + 0x10u) != 2u) return 0;
    if (r19a_ld32(r + 0x10u + 0x18u) == 0u) return 0;
    c->r19.ai.animal_gate_pass++;

    now = z8p_read_cv();
    f = c->cntfrq ? c->cntfrq : 62500000ull;
    fresh = (f / 1000ull) * (uint64_t)Z8P_R19_BIRD_PRIORITY_MS;
    skew = z8p_skew_ticks(f);
    if (c->r19.latest_box_mode == 2u && c->latest_box_valid != 0u &&
        c->latest_box_cv != 0ull &&
        z8p_age_ok(now, c->latest_box_cv, fresh, skew)) {
        bird_prio = 1u;
    }
    if (bird_prio == 0u) {
        (void)z8p_publish_latest_box(c, r, 1u, now);
    }
    applied = z8p_r19_animal_try_apply(c, r, now);
    return (applied != 0) ? 1 : 0;
}
