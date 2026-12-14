/*
 * Phase R19 (04.52.rJ) -- live visual-box 3x3 spatial depth-consensus voting
 * on Hook #7 plus raw per-frame error coasting on Hook #8.
 *
 * The R18 bug was exact: r18_grid_prepare() read ctx+0x73930 as a cell index
 * (it is the s32 defocus[493] array), so g->have was always 0 and every split
 * decision fell back to Nikon.  R19 maps the live visual box onto the 17x29
 * grid with zero division and scores each key cluster against the real live
 * depths in its 3x3 neighbourhood.
 *
 * Design constraints (enforced by the stage_r19 asm audit):
 *   - GPR only: no SIMD/FP, compiled -mgeneral-regs-only -march=armv8-a.
 *   - ZERO integer division in this object: only shifts, multiplies, adds,
 *     compares and absolute differences.  The Animal runtime-divisor math
 *     lives in z8_probe_r19_animal.c.
 *   - no writable .bss: every byte of state lives in z8p_control_t.r19.
 *   - every pointer read is guarded by the two live DDR apertures.
 */
#include "z8_probe.h"
#include "z8_probe_np2k.h"
#include "z8_probe_r19.h"

#define R19_GRID_POINTS 493u
#define R19_GRID_COLS   29u
#define R19_GRID_ROWS   17u

#define R19_STACK_A_LO  0xA00000000ull
#define R19_STACK_A_HI  0xC00000000ull
#define R19_STACK_L_LO  0x40000000ull
#define R19_STACK_L_HI  0x80000000ull

#define R19_AF_FULL_W   8256u
#define R19_AF_FULL_H   5504u

static void r19_dmb(void)
{
#ifdef Z8_PROBE_HOST_TEST
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
#else
    __asm__ volatile("dmb ish" ::: "memory");
#endif
}

/* True only for a canonical live DDR address in one of the two apertures. */
static int r19_ptr_ok(uint64_t p)
{
#ifdef Z8_PROBE_HOST_TEST
    /* Host unit tests exercise the identical algorithm on ordinary userspace
     * buffers; the strict aperture check is proven on real EL1 by Part B. */
    if (p >= 0x10000ull) return 1;
#endif
    return ((p >= R19_STACK_A_LO && p < R19_STACK_A_HI) ||
            (p >= R19_STACK_L_LO && p < R19_STACK_L_HI)) ? 1 : 0;
}

static uint16_t r19_ld16(const void *p)
{
    return *(const volatile uint16_t *)p;
}

static uint32_t r19_ld32(const void *p)
{
    return *(const volatile uint32_t *)p;
}

static void r19_st16(void *p, uint32_t v)
{
    *(volatile uint16_t *)p = (uint16_t)v;
}

/* ------------------------------------------------------------------ */
/* Visual box / gear seqlock (single writer per field group)           */
/* ------------------------------------------------------------------ */
static int r19_vis_read(const z8p_control_t *c, uint32_t *cx, uint32_t *cy,
                        uint32_t *gear, uint32_t *db)
{
    const z8p_r19_vis_t *v = &c->r19.vis;
    uint32_t s1, s2, vcx, vcy, vgear, vdb;

    s1 = v->seq;
    if ((s1 & 1u) != 0u) return 0;
    r19_dmb();
    vcx = v->cx;
    vcy = v->cy;
    vgear = v->gear;
    vdb = v->db;
    r19_dmb();
    s2 = v->seq;
    if (s1 != s2 || (s2 & 1u) != 0u) return 0;
    if (vdb == 0u) return 0;
    *cx = vcx;
    *cy = vcy;
    *gear = vgear;
    *db = vdb;
    return 1;
}

static void r19_vis_open(z8p_r19_vis_t *v)
{
    uint32_t s = v->seq;
    v->seq = s + 1u;                 /* odd: update in progress */
    r19_dmb();
}

static void r19_vis_close(z8p_r19_vis_t *v)
{
    r19_dmb();
    v->seq = v->seq + 1u;            /* even: stable */
}

void z8p_r19_vis_box(z8p_control_t *c, uint32_t cx, uint32_t cy)
{
    z8p_r19_vis_t *v;

    if (c == 0 || c->magic != Z8P_B2P_CTL_MAGIC) return;
    if (cx > 1023u) cx = 1023u;
    if (cy > 679u) cy = 679u;
    v = &c->r19.vis;
    r19_vis_open(v);
    v->cx = (uint16_t)cx;
    v->cy = (uint16_t)cy;
    /* A generic eye crop carries no Nikon class tag: 0 is the legacy /
     * untagged eye path and remains Gear-2 eligible in R20. */
    v->vis_class = 0u;
    v->vis_pad = 0u;
    r19_vis_close(v);
}

/* Phase R20: all-subject visual publication.  The caller (b2_vis_any) has
 * already mapped the full-res Nikon box to 1024x680 preview pixels with
 * pure integer multiply-shift; cls is the live rec.class (0..5). */
void z8p_r20_vis_box(z8p_control_t *c, uint32_t cx, uint32_t cy,
                     uint32_t cls)
{
    z8p_r19_vis_t *v;

    if (c == 0 || c->magic != Z8P_B2P_CTL_MAGIC) return;
    if (cx > 1023u) cx = 1023u;
    if (cy > 679u) cy = 679u;
    if (cls > 5u) cls = 0u;
    v = &c->r19.vis;
    r19_vis_open(v);
    v->cx = (uint16_t)cx;
    v->cy = (uint16_t)cy;
    v->vis_class = (uint8_t)cls;
    v->vis_pad = 0u;
    r19_vis_close(v);
}

uint32_t z8p_r20_vis_class(const z8p_control_t *c)
{
    uint32_t cls;

    if (c == 0) return 0u;
    cls = c->r19.vis.vis_class;
    return (cls <= 5u) ? cls : 0u;
}

void z8p_r19_vis_gear_db(z8p_control_t *c, uint32_t table_x, uint32_t db)
{
    z8p_r19_vis_t *v;

    if (c == 0 || c->magic != Z8P_B2P_CTL_MAGIC) return;
    v = &c->r19.vis;
    r19_vis_open(v);
    v->gear = (uint16_t)((table_x == 56u) ? 2u
                         : ((table_x == 72u) ? 1u : 0u));
    v->db = db;
    r19_vis_close(v);
}

/* ------------------------------------------------------------------ */
/* Hook #7: live T vote + T_split shadow vote + spread histogram       */
/* ------------------------------------------------------------------ */
/* Live visual box under the same seqlock.  Unlike the Gear-1/2 coast
 * reader below, the grid mapper accepts the box as soon as either centre
 * coordinate is non-zero: the 3x3 depth consensus must work before the
 * deadband/gear word is published. */
static int r19_vis_box_read(const z8p_control_t *c, uint32_t *cx,
                            uint32_t *cy)
{
    const z8p_r19_vis_t *v;
    uint32_t s1, s2, vcx, vcy;

    if (c == 0) return 0;
    v = &c->r19.vis;
    s1 = v->seq;
    if ((s1 & 1u) != 0u) return 0;
    r19_dmb();
    vcx = v->cx;
    vcy = v->cy;
    r19_dmb();
    s2 = v->seq;
    if (s1 != s2 || (s2 & 1u) != 0u) return 0;
    if (vcx == 0u && vcy == 0u) return 0;
    *cx = vcx;
    *cy = vcy;
    return 1;
}

static int32_t r19_key(const uint8_t *buf, uint32_t i)
{
    return *(const volatile int32_t *)(const void *)
        (buf + 8u + (uint64_t)i * 8u);
}

typedef struct r19_grid {
    uint32_t count;      /* valid live depth cells in the 3x3 window       */
    uint32_t row0;       /* visual-box grid row 0..16                      */
    uint32_t col0;       /* visual-box grid col 0..28                      */
    int32_t  vals[9];    /* live ctx+0x73930 defocus values, valid cells   */
    uint8_t  has_center; /* 04.64.00: exact (dr==0,dc==0) cell is valid     */
    int32_t  center_val; /* 04.64.00: its live defocus value               */
} r19_grid_t;

/* Map (cx,cy) in 1024x680 preview pixels onto the 17x29 Nikon grid with
 * zero division instructions:
 *   col0 = (cx * 29) >> 10        (29/1024 = 0.028320 vs 29/1024 exact)
 *   row0 = (cy * 1638 + 32768) >> 16
 *          (1638/65536 = 0.024994 vs 17/680 = 0.025000)
 * then clamp to the 0..28 x 0..16 grid.  The 3x3 window is read from the
 * live s16 depth-state array at ctx+0x74C72 and the live s32 defocus array
 * at ctx+0x73930.  A cell is usable only when its state is < 3 and its
 * defocus value is neither INT32_MAX nor INT32_MIN. */
static void r19_grid_prepare(const z8p_control_t *c, uint64_t ctx,
                             r19_grid_t *g)
{
    uint32_t cx = 0u, cy = 0u, row0, col0;
    int32_t dr, dc;

    g->count = 0u;
    g->row0 = 0u;
    g->col0 = 0u;
    g->has_center = 0u;
    g->center_val = 0;
    if (!r19_ptr_ok(ctx) || !r19_ptr_ok(ctx + 0x75000u)) return;
    if (r19_vis_box_read(c, &cx, &cy) == 0) return;

    col0 = (cx * 29u) >> 10;
    if (col0 > (R19_GRID_COLS - 1u)) col0 = R19_GRID_COLS - 1u;
    row0 = (cy * 1638u + 32768u) >> 16;
    if (row0 > (R19_GRID_ROWS - 1u)) row0 = R19_GRID_ROWS - 1u;
    g->row0 = row0;
    g->col0 = col0;

    for (dr = -1; dr <= 1; dr++) {
        int32_t r = (int32_t)row0 + dr;
        if (r < 0 || r >= (int32_t)R19_GRID_ROWS) continue;
        for (dc = -1; dc <= 1; dc++) {
            int32_t cc = (int32_t)col0 + dc;
            uint32_t gi;
            uint16_t st;
            int32_t dv;

            if (cc < 0 || cc >= (int32_t)R19_GRID_COLS) continue;
            gi = (uint32_t)r * R19_GRID_COLS + (uint32_t)cc;
            st = *(const volatile uint16_t *)(const void *)
                (ctx + 0x74C72u + 2u * gi);
            dv = *(const volatile int32_t *)(const void *)
                (ctx + 0x73930u + 4u * gi);
            if (st < 3u && dv != 0x7FFFFFFF &&
                dv != (-2147483647 - 1)) {
                if (dr == 0 && dc == 0) {
                    g->has_center = 1u;
                    g->center_val = dv;
                }
                g->vals[g->count++] = dv;
            }
        }
    }
}

/* ------------------------------------------------------------------ */
/* 04.70 Hook #7 foreground depth memory (zero integer division)       */
/* ------------------------------------------------------------------ */
#define R19_DM_CONF_MAX 8u
#define R19_DM_MISS_MAX 6u

static z8p_np2k_live_t *r19_dm_live(uint32_t *cls)
{
    z8p_np2k_live_t *live = z8p_np2k_live();
    uint32_t c;
    if (live == 0 || live->magic != Z8P_NP2K_LIVE_MAGIC) return 0;
    c = z8p_r20_vis_class(z8p_get_control());
    if (c != 1u && c != 2u) return 0;
    *cls = c;
    return live;
}

static uint64_t r19_dm_fresh_ticks(const z8p_control_t *c)
{
    uint64_t f = (c != 0 && c->cntfrq != 0ull) ? c->cntfrq : 62500000ull;
    return (((f * 4294967ull) + 2147483648ull) >> 32) * 600ull;
}

static void r19_dm_sync(z8p_np2k_live_t *live)
{
    if (live == 0) return;
    live->skm.h7_depth_pos = live->depth_pos;
    live->skm.h7_depth_conf = live->depth_conf;
}

static int32_t r19_dm_ema(int32_t prev, int32_t out)
{
    int64_t v = 3ll * (int64_t)prev + (int64_t)out + 2ll;
    return (int32_t)(v >> 2);
}

/* Non-split pass-through: build / refresh the foreground depth memory. */
static void r19_dm_pass(z8p_control_t *c, z8p_np2k_live_t *live, uint32_t cls,
                        int32_t out, int32_t t, uint64_t now)
{
    int64_t d;
    int fresh;

    if (live == 0) return;
    d = (int64_t)out - (int64_t)live->depth_pos;
    if (d < 0) d = -d;
    fresh = (live->depth_cv != 0ull && now >= live->depth_cv &&
             now - live->depth_cv <= r19_dm_fresh_ticks(c)) ? 1 : 0;
    if (live->depth_conf != 0u && live->depth_cls == cls && fresh != 0 &&
        d <= 2ll * (int64_t)t) {
        live->depth_pos = r19_dm_ema(live->depth_pos, out);
        if (live->depth_conf < R19_DM_CONF_MAX) live->depth_conf++;
        live->depth_miss = 0u;
    } else {
        live->depth_pos = out;
        live->depth_conf = 1u;
        live->depth_miss = 0u;
    }
    live->depth_cls = cls;
    live->depth_cv = now;
    r19_dm_sync(live);
}

/* Split-frame post-vote: hold the foreground depth only while the winning
 * band still contains it; after six consecutive misses the lens is deemed to
 * have racked onto a new subject and the memory resets. */
static void r19_dm_split_result(z8p_control_t *c, z8p_np2k_live_t *live,
                                uint32_t cls, int32_t out, int32_t t,
                                uint64_t now)
{
    int64_t d;

    if (live == 0) return;
    d = (int64_t)out - (int64_t)live->depth_pos;
    if (d < 0) d = -d;
    if (d <= (int64_t)t) {
        live->depth_pos = r19_dm_ema(live->depth_pos, out);
        live->depth_miss = 0u;
        live->skm.h7_depth_hold++;
    } else {
        if (live->depth_miss < 0xFFFFFFFFu) live->depth_miss++;
        if (live->depth_miss >= R19_DM_MISS_MAX) {
            live->depth_pos = out;
            live->depth_conf = 1u;
            live->depth_miss = 0u;
            live->skm.h7_depth_rack++;
        }
    }
    (void)c;
    live->depth_cls = cls;
    live->depth_cv = now;
    r19_dm_sync(live);
}

/* Real 3x3 spatial depth-consensus scoring.  Each ascending key cluster
 * [start..end] owns the band [key[start]-t, key[end]+t]; support is the
 * number of live 3x3 grid depth values inside that band.  Temporal
 * continuity (prev_pos inside the band) adds 4 and wins distance ties.
 * An exact score+dist tie, or a winner with neither grid support nor
 * temporal continuity, falls back to Nikon's exact lower median m (the
 * anti-twig safety rule).  Returns the chosen index 0..n-1 or m. */
static int32_t r19_vote_core(uint32_t n, const uint8_t *buf, int32_t m,
                             int32_t t, const r19_grid_t *g,
                             int32_t prev_pos, uint32_t prev_valid,
                             uint32_t people_center_mode,
                             uint32_t dm_active, int32_t dm_pos)
{
    uint32_t i, start, end;
    uint32_t win_s = 0u, win_e = 0u, win_len = 0u, win_sup = 0u;
    uint32_t win_prev = 0u, ambiguous = 0u, win_dm = 0u;
    int32_t best_score = -1, best_dist = 0x7FFFFFFF;

    start = 0u;
    while (start < n) {
        uint32_t len, sup = 0u, prev_in_band = 0u, dm_in_band = 0u;
        uint32_t center_pen = 0u;
        int32_t score, dist;
        int64_t band_lo, band_hi, dlo, dhi;

        /* Nikon 0x40E0DBE8 sorts ASCENDING (`cmp w17,w18; b.le` at
         * 0x40E0DC5C), so a cluster is [key_i .. key_j] with
         * key_j - key_i <= T.  absdiff keeps an unexpectedly unsorted
         * record from ever forming a bogus negative-width cluster. */
        end = start;
        while (end + 1u < n) {
            int32_t d = r19_key(buf, end + 1u) - r19_key(buf, start);
            if (d < 0) d = -d;
            if (d > t) break;
            end++;
        }
        len = end - start + 1u;

        band_lo = (int64_t)r19_key(buf, start) - (int64_t)t;
        band_hi = (int64_t)r19_key(buf, end) + (int64_t)t;
        for (i = 0u; i < g->count; i++) {
            int64_t v = (int64_t)g->vals[i];
            if (v >= band_lo && v <= band_hi) sup++;
        }
        if (people_center_mode != 0u) {
            /* 04.64.00 Upgrade 2: the exact center eye cell carries x3
             * weight (its 8 points plus +2 support = +24); any other
             * cluster in the same People frame is a neighbouring
             * tree-trunk / off-eye cluster and pays -8. */
            if ((int64_t)g->center_val >= band_lo &&
                (int64_t)g->center_val <= band_hi) {
                sup += 2u;
            } else {
                center_pen = 8u;
            }
        }
        if (prev_valid != 0u && (int64_t)prev_pos >= band_lo &&
            (int64_t)prev_pos <= band_hi) {
            prev_in_band = 1u;
        }
        if (dm_active != 0u && (int64_t)dm_pos >= band_lo &&
            (int64_t)dm_pos <= band_hi) {
            dm_in_band = 1u;
        }
        score = 8 * (int32_t)sup + 4 * (int32_t)len +
                ((prev_in_band != 0u) ? 4 : 0) +
                ((dm_in_band != 0u) ? 12 : 0);
        if (center_pen != 0u) score = (score >= 8) ? (score - 8) : 0;
        if (prev_in_band != 0u) {
            dist = 0;
        } else if (prev_valid == 0u) {
            dist = 0x7FFFFFFF;
        } else {
            dlo = (int64_t)prev_pos - band_lo;
            dhi = band_hi - (int64_t)prev_pos;
            if (dlo < 0) dlo = -dlo;
            if (dhi < 0) dhi = -dhi;
            if (dlo > dhi) dlo = dhi;
            dist = (dlo > 0x7FFFFFFFll) ? 0x7FFFFFFF : (int32_t)dlo;
        }

        if (score > best_score ||
            (score == best_score && dist < best_dist)) {
            best_score = score;
            best_dist = dist;
            win_len = len;
            win_s = start;
            win_e = end;
            win_sup = sup;
            win_prev = prev_in_band;
            win_dm = dm_in_band;
            ambiguous = 0u;
        } else if (score == best_score && dist == best_dist) {
            /* Anti-twig: an unresolved tie never prefers the foreground. */
            ambiguous = 1u;
        }
        start = end + 1u;
    }

    /* Clean fallback to Nikon's exact lower median. */
    if (ambiguous != 0u ||
        (win_sup == 0u && win_prev == 0u && win_dm == 0u)) return m;

    {
        uint32_t k;
        if (prev_valid != 0u) {
            int32_t bd = 0x7FFFFFFF;
            k = win_s;
            for (i = win_s; i <= win_e; i++) {
                int32_t d = r19_key(buf, i) - prev_pos;
                if (d < 0) d = -d;
                if (d < bd) {
                    bd = d;
                    k = i;
                }
            }
        } else {
            k = win_s + (win_len >> 1);
        }
        if (k >= n) k = n - 1u;
        return (int32_t)k;
    }
}

static int32_t r19_vote_pass(z8p_r19_vote_t *v, const uint8_t *buf, uint32_t m)
{
    int32_t k = r19_key(buf, m);
    v->prev_pos = k;
    v->prev_valid = 1u;
    v->last_out = k;
    return (int32_t)m;
}

static int32_t r19_pass_dm(z8p_r19_vote_t *v, const uint8_t *buf, uint32_t m,
                           z8p_control_t *c, z8p_np2k_live_t *live,
                           uint32_t dm_cls, int32_t t, uint64_t now)
{
    int32_t k = r19_vote_pass(v, buf, m);
    if (live != 0 && t > 0) {
        r19_dm_pass(c, live, dm_cls, r19_key(buf, (uint32_t)k), t, now);
    }
    return k;
}

static int r19_dm_ready(z8p_control_t *c, z8p_np2k_live_t *live,
                        uint32_t dm_cls, uint64_t now)
{
    if (live == 0 || live->depth_conf < 3u) return 0;
    if (live->depth_cls != dm_cls) return 0;
    if (live->depth_cv == 0ull || now < live->depth_cv) return 0;
    return (now - live->depth_cv <= r19_dm_fresh_ticks(c)) ? 1 : 0;
}

int32_t z8p_r19_grid_vote(uint32_t n, const uint8_t *buf, int32_t m,
                          uint64_t ctx, uint64_t outer_sp)
{
    z8p_control_t *c = z8p_get_control();
    z8p_r19_vote_t *v;
    int32_t key0, keyn, t = 0, t_ppl = 0, t_use = 0;
    int64_t spread64;
    uint32_t spread, m_u, have_g = 0u, pcm = 0u, ppl_now = 0u;
    uint32_t ppl_lane = 0u;
    z8p_np2k_live_t *dm_live = 0;
    uint32_t dm_cls = 0u, dm_active = 0u;
    int32_t dm_pos = 0;
    uint64_t dm_now = 0ull;
    r19_grid_t g;

    if (c == 0 || c->magic != Z8P_B2P_CTL_MAGIC) return m;
    v = &c->r19.vote;
    v->calls++;

    if (n > R19_GRID_POINTS) n = R19_GRID_POINTS;
    if (n > v->max_n) v->max_n = n;
    v->last_n = n;

    if (buf == 0 || n <= 1u) {
        if (buf != 0 && n == 1u) {
            v->prev_pos = r19_key(buf, 0u);
            v->prev_valid = 1u;
            v->last_out = v->prev_pos;
            return 0;
        }
        return m;
    }

    if (m < 0) m = 0;
    if ((uint32_t)m >= n) m = (int32_t)(n >> 1);
    m_u = (uint32_t)m;

    if (!r19_ptr_ok((uint64_t)(uintptr_t)buf) ||
        !r19_ptr_ok((uint64_t)(uintptr_t)buf + 8u + 8ull * (uint64_t)n)) {
        return m;
    }

    /* Nikon's live band width: [*(u64*)(outer_sp+0x98) + 4]. */
    if (r19_ptr_ok(outer_sp) && r19_ptr_ok(outer_sp + 0xA0u)) {
        uint64_t tp = *(const volatile uint64_t *)(const void *)
            (outer_sp + 0x98u);
        if (r19_ptr_ok(tp) && r19_ptr_ok(tp + 8u)) {
            t = *(const volatile int32_t *)(const void *)(tp + 4u);
        }
    }
    v->last_t = t;
    dm_live = r19_dm_live(&dm_cls);
    dm_now = z8p_read_cv();

    /* Nikon's live grid sort is ASCENDING (proven at stock 0x40E0DC5C:
     * `cmp w17,w18; b.le`), so key[0] is the minimum and key[N-1] the
     * maximum. */
    key0 = r19_key(buf, 0u);
    keyn = r19_key(buf, n - 1u);
    spread64 = (int64_t)keyn - (int64_t)key0;
    if (spread64 < 0) spread64 = -spread64;
    spread = (spread64 > 0x7FFFFFFFll) ? 0x7FFFFFFFu : (uint32_t)spread64;

    /* Every N >= 2 call contributes to the empirical spread histogram. */
    v->n2_calls++;
    if ((int32_t)spread > v->max_spread) v->max_spread = (int32_t)spread;
    v->last_spread = (int32_t)spread;
    if (spread > 0xFFFFFFFFu - v->n2_sum) {
        v->n2_sum = 0xFFFFFFFFu;
    } else {
        v->n2_sum += spread;
    }

#if Z8P_CARD_LOGS_ENABLED || defined(Z8_PROBE_HOST_TEST) || \
    defined(Z8_PROBE_PARTB_TEST)
    /* 04.64.00 first-cave reclaim: T_split shadow vote + spread
     * histogram are card telemetry.  Release keeps the exact live
     * T (and the new People half-T) vote, which prepares the grid
     * on demand below. */
    if (t > 0 && t != 0x7FFFFFFF) {
        uint32_t bin;
        int32_t t_split;

        if (t > v->t_max) v->t_max = t;
        if (spread == 0u) {
            bin = 0u;
        } else if (spread64 <= (int64_t)t / 8) {
            bin = 1u;
        } else if (spread64 <= (int64_t)t / 4) {
            bin = 2u;
        } else if (spread64 <= (int64_t)t / 2) {
            bin = 3u;
        } else if (spread64 <= (int64_t)t) {
            bin = 4u;
        } else if (spread64 <= (int64_t)t * 2) {
            bin = 5u;
        } else if (spread64 <= (int64_t)t * 4) {
            bin = 6u;
        } else {
            bin = 7u;
        }
        v->spread_hist[bin]++;

        t_split = t >> 3;
        if (t_split < 0x200) t_split = 0x200;
        if (t_split > 0x3200) t_split = 0x3200;
        if (spread64 > (int64_t)t_split) {
            int32_t sk;

            /* Exactly one live 3x3 grid read per split invocation; the same
             * snapshot feeds both the shadow (T_split) and live (T) vote. */
            r19_grid_prepare(c, ctx, &g);
            have_g = 1u;
            v->vote_grid_cells_last =
                (g.count & 0xFFu) | ((g.row0 & 0xFFu) << 8) |
                ((g.col0 & 0xFFu) << 16);
            if (g.count > 0u) v->vote_grid_ok++;
            pcm = ((z8p_r20_vis_class(c) == 1u) &&
                   (g.has_center != 0u)) ? 1u : 0u;
            sk = r19_vote_core(n, buf, m, t_split, &g,
                               v->prev_pos, v->prev_valid, pcm, 0u, 0);
            v->shadow_splits++;
            v->shadow_last_out = r19_key(buf, (uint32_t)sk);
            if (sk != m) v->shadow_overrides++;
        }
    }

#endif
    /* Live rank override: stock T for Bird and every non-People class
     * (100% bit-exact).  04.64.00 Fix #4 adds a People-only half-T lane:
     * when the live class is People (1) and the exact center grid cell is
     * valid, a spread in (T/2, T] is voted with band t_ppl = max(T>>1,0x400)
     * instead of being passed through to Nikon.  A spread > T keeps the
     * proven full-T band.  No division anywhere. */
    if (t <= 0 || t == 0x7FFFFFFF ||
        (c->flags & Z8P_R19_DISABLE) != 0u) {
        return r19_vote_pass(v, buf, m_u);
    }
    t_ppl = t >> 1;
    if (t_ppl < 0x400) t_ppl = 0x400;
    ppl_now = (z8p_r20_vis_class(c) == 1u) ? 1u : 0u;
    if (spread64 <= (int64_t)t) {
        /* Only the People half-T lane can vote here. */
        if (ppl_now == 0u || spread64 <= (int64_t)t_ppl) {
            return r19_pass_dm(v, buf, m_u, c, dm_live, dm_cls,
                               (ppl_now != 0u) ? t_ppl : t, dm_now);
        }
        t_use = t_ppl;
        ppl_lane = 1u;
    } else {
        t_use = t;
        v->splits++;
    }
    if (have_g == 0u) {
        r19_grid_prepare(c, ctx, &g);
        v->vote_grid_cells_last =
            (g.count & 0xFFu) | ((g.row0 & 0xFFu) << 8) |
            ((g.col0 & 0xFFu) << 16);
        if (g.count > 0u) v->vote_grid_ok++;
    }
    pcm = (ppl_now != 0u && g.has_center != 0u) ? 1u : 0u;
    if (ppl_lane != 0u && pcm == 0u) {
        return r19_pass_dm(v, buf, m_u, c, dm_live, dm_cls,
                           t_ppl, dm_now);
    }
    if (r19_dm_ready(c, dm_live, dm_cls, dm_now) != 0) {
        dm_active = 1u;
        dm_pos = dm_live->depth_pos;
    }
    {
        int32_t k = r19_vote_core(n, buf, m, t_use, &g,
                                  v->prev_pos, v->prev_valid, pcm,
                                  dm_active, dm_pos);
        int32_t out = r19_key(buf, (uint32_t)k);
        if (ppl_lane != 0u) z8p_ppl_count(Z8P_PPLC_H7SPLIT);
        if (k != m) {
            v->overrides++;
            if (ppl_lane != 0u) z8p_ppl_count(Z8P_PPLC_H7OVER);
        }
        if (dm_active != 0u) {
            r19_dm_split_result(c, dm_live, dm_cls, out, t_use, dm_now);
        }
        v->prev_pos = out;
        v->prev_valid = 1u;
        v->last_out = out;
        return k;
    }
}

/* ------------------------------------------------------------------ */
/* Hook #8: raw per-frame error occlusion coasting                     */
/* ------------------------------------------------------------------ */
int32_t z8p_r19_err_coast(int32_t raw_err, uint64_t g)
{
    z8p_control_t *c = z8p_get_control();
    z8p_r19_coast_t *st;
    int32_t raw_t = 0, t;
    int32_t out;
    int64_t diff;
    uint32_t cx = 0u, cy = 0u, gear = 0u, db = 0u, moving = 1u;
    int vis;

    if (c == 0 || c->magic != Z8P_B2P_CTL_MAGIC) return raw_err;
    st = &c->r19.coast;
    st->calls++;

    if (r19_ptr_ok(g) && r19_ptr_ok(g + 0x60u)) {
        raw_t = *(const volatile int32_t *)(const void *)(g + 0x5Cu);
    }
    if (raw_t <= 0) {
        t = 0x640;
    } else {
        t = raw_t >> 3;
        if (t < 0x200) t = 0x200;
        if (t > 0x3200) t = 0x3200;
    }
    st->last_raw = raw_err;
    st->last_t = t;
    if (st->calls == 1u) {
        st->min_err = raw_err;
        st->max_err = raw_err;
    } else {
        if (raw_err < st->min_err) st->min_err = raw_err;
        if (raw_err > st->max_err) st->max_err = raw_err;
    }

    /* 04.64.00 Fix #4: People burst must never freeze two frames.  During a
     * 20 fps People burst a 2-frame hold is 100 ms of stale error, so class 1
     * takes raw_err straight through.  Bird / Animal / every other class keep
     * the exact proven occlusion-coast decision below. */
    if (z8p_r20_vis_class(c) == 1u) {
        if (st->run > 0u) st->releases++;
        st->run = 0u;
        st->prev_err = raw_err;
        st->prev_valid = 1u;
        st->last_out = raw_err;
        return raw_err;
    }

    /* Live visual box via the proven seqlock.  Missing or first-frame data
     * marks the subject as moving so the filter always passes Nikon. */
    vis = r19_vis_read(c, &cx, &cy, &gear, &db);
    if (vis != 0 && st->prev_valid != 0u) {
        uint32_t px = st->prev_xy & 0xFFFFu;
        uint32_t py = (st->prev_xy >> 16) & 0xFFFFu;
        uint32_t dx = (cx > px) ? cx - px : px - cx;
        uint32_t dy = (cy > py) ? cy - py : py - cy;
        moving = ((dx + dy) >= 8u) ? 1u : 0u;
    }
    if (vis != 0) {
        st->prev_xy = (cx & 0xFFFFu) | ((cy & 0xFFFFu) << 16);
    }
    (void)gear;
    (void)db;

    diff = (int64_t)raw_err - (int64_t)st->prev_err;
    if (diff < 0) diff = -diff;

    if ((c->flags & Z8P_R19_DISABLE) == 0u && st->prev_valid != 0u &&
        moving == 0u && diff > (int64_t)(t << 1) && st->run < 2u) {
        st->run++;
        st->holds++;
        out = st->prev_err;
    } else {
        out = raw_err;
        st->prev_err = raw_err;
        st->prev_valid = 1u;
        if (st->run > 0u) {
            st->releases++;
            st->run = 0u;
        }
    }
    st->last_out = out;
    return out;
}



/* ------------------------------------------------------------------ */
/* Bird mode-2 rejection-reason mask (Hook #1 / 0x40DFF680)            */
/* ------------------------------------------------------------------ */
static int r19_bird_geom_ok(const uint8_t *rec)
{
    uint32_t cx, cy, w, h, sc;
    int p3 = 0, p0 = 0;

    cx = r19_ld16(rec + 0x60u);
    cy = r19_ld16(rec + 0x62u);
    w = r19_ld16(rec + 0x64u);
    h = r19_ld16(rec + 0x66u);
    sc = r19_ld16(rec + 0x68u);
    if (cx < R19_AF_FULL_W && cy < R19_AF_FULL_H &&
        w >= 32u && h >= 32u && w <= 4000u && h <= 4000u &&
        sc >= Z8P_AF_SCORE_MIN) {
        p3 = 1;
    }
    cx = r19_ld16(rec + 0x24u);
    cy = r19_ld16(rec + 0x26u);
    w = r19_ld16(rec + 0x28u);
    h = r19_ld16(rec + 0x2Au);
    sc = r19_ld16(rec + 0x2Cu);
    if (cx < R19_AF_FULL_W && cy < R19_AF_FULL_H &&
        w >= 48u && h >= 48u && w <= 5500u && h <= 4500u &&
        sc >= Z8P_AF_SCORE_MIN) {
        p0 = 1;
    }
    return (p3 != 0 || p0 != 0) ? 1 : 0;
}

void z8p_r19_bird_note(z8p_control_t *c, const uint8_t *r)
{
#if !Z8P_CARD_LOGS_ENABLED && !defined(Z8_PROBE_HOST_TEST) && \
    !defined(Z8_PROBE_PARTB_TEST)
    /* 04.64.00 first-cave reclaim: the Bird mode-2 reject-reason mask is
     * pure card telemetry.  Its consumer is the compiled-out B2P file;
     * the firmware keeps the zero-initialised field and nothing else. */
    (void)c; (void)r;
    return;
#else
    uint32_t mode, mask = 0u;
    const uint8_t *rec0;

    if (c == 0 || r == 0) return;
    mode = r19_ld32(r + 0x00u);
    if (mode != 2u) {
        c->r19.bird_reject_mask |= 1u;   /* bit0: not a Bird result */
        return;
    }
    rec0 = r + 0x10u;
    if (r19_ld32(r + 0x08u) != 0x00010101u) mask |= 1u << 1;
    if (r19_ld32(rec0 + 0x14u) != 1u) mask |= 1u << 2;
    if (r19_ld32(rec0 + 0x18u) == 0u) mask |= 1u << 3;
    if (r19_ld32(rec0 + 0x10u) != 2u) mask |= 1u << 4;
    if (r19_bird_geom_ok(rec0) == 0) mask |= 1u << 5;
    if (mask != 0u) c->r19.bird_reject_mask |= mask;
#endif
}

/* ------------------------------------------------------------------ */
/* Reset / host helpers                                                */
/* ------------------------------------------------------------------ */
void z8p_r19_reset(z8p_control_t *c)
{
    volatile uint8_t *p;
    uint32_t i;

    if (c == 0) return;
    p = (volatile uint8_t *)(void *)&c->r19;
    for (i = 0u; i < (uint32_t)sizeof(c->r19); i++) p[i] = 0u;
    r19_dmb();
}

#ifdef Z8_PROBE_HOST_TEST
int z8p_r19_test_vis_read(const struct z8p_control *cc, uint32_t *cx,
                          uint32_t *cy, uint32_t *gear, uint32_t *db)
{
    const z8p_control_t *c = cc;

    if (c == 0) return 0;
    return r19_vis_read(c, cx, cy, gear, db);
}

int z8p_r19_test_vis_box_read(const struct z8p_control *cc, uint32_t *cx,
                              uint32_t *cy)
{
    const z8p_control_t *c = cc;

    if (c == 0) return 0;
    return r19_vis_box_read(c, cx, cy);
}
#endif
