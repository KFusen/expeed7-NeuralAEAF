/* C 5.29 / C 5.30 Active Eye-Center Distance-Weighted Multi-Cell Fusion
 * (S1-W) @ 0x40E15FBC.
 *
 * Reference: The 0x40E15FBC T_raw finalizer hook site and unpooled 29x17
 * Grid-A eye-center cell selection (Shadow-S1) analysis are referenced from
 * https://github.com/Tony-Liu217/Nikon-Z8-Expeed7-AF-Research-and-Optimization .
 * This module extends that foundation with pure-integer GPR distance-weighted
 * 3x3 multi-cell fusion across People, Bird, and Animal eyes.
 *
 * Replaces the stock T_raw of the primary Candidate A with the fused defocus
 * of up to 3x3 unpooled Grid-A cells around the Eye (or compact Bird Head)
 * centre (spatial x quality x depth-consistency weights, per-cell ch bias):
 *     t_raw_eye = H_cap - trunc0((conv(def_fused) + lead)/256)
 * Single-Point AF (area_sel 0 or > 7) is never touched.
 *
 * Every dereferenced pointer is DDR-window and alignment checked.  Zero FP,
 * zero SIMD, zero libc.
 */
#include "z8_probe_s1.h"
#include "z8_probe.h"
#include "z8_probe_npd.h"

#define S1_RAM_LOW_LO    0x40000000ull
#define S1_RAM_LOW_HI    0x80000000ull
#define S1_RAM_PRI_LO    0x840000000ull
#define S1_RAM_PRI_HI    0xB00000000ull
#define S1_RAM_CACHE_LO  0xC40000000ull
#define S1_RAM_CACHE_HI  0xF00000000ull

#ifdef Z8_PROBE_HOST_TEST
z8p_s1_conv_fn_t z8p_s1_conv_defocus_q8;
static z8p_s1_host_env_t g_s1_env;

void z8p_s1_set_host_env(const z8p_s1_host_env_t *env)
{
    if (env == 0) {
        g_s1_env.spatial_ctx_va = 0ull;
        g_s1_env.u_cand_a_va = 0ull;
        g_s1_env.cand_b_pkt_va = 0ull;
        g_s1_env.conv = 0;
        g_s1_env.map = 0;
        g_s1_env.bounds_bypass = 0;
        z8p_s1_conv_defocus_q8 = 0;
        return;
    }
    g_s1_env = *env;
    z8p_s1_conv_defocus_q8 = env->conv;
}

static uint64_t s1_sctx_va(void)
{
    return (g_s1_env.spatial_ctx_va != 0ull) ? g_s1_env.spatial_ctx_va
                                             : Z8P_S1_SPATIAL_CTX_VA;
}
static uint64_t s1_ucand_va(void)
{
    return (g_s1_env.u_cand_a_va != 0ull) ? g_s1_env.u_cand_a_va
                                          : Z8P_S1_U_CAND_A_VA;
}
static uint64_t s1_candb_va(void)
{
    return (g_s1_env.cand_b_pkt_va != 0ull) ? g_s1_env.cand_b_pkt_va
                                            : Z8P_S1_CAND_B_PKT_VA;
}
#define S1_CONV_AVAIL (z8p_s1_conv_defocus_q8 != 0)
#else
#define z8p_s1_conv_defocus_q8 fw_conv_defocus_q8
#define S1_CONV_AVAIL 1
static inline uint64_t s1_sctx_va(void)  { return Z8P_S1_SPATIAL_CTX_VA; }
static inline uint64_t s1_ucand_va(void) { return Z8P_S1_U_CAND_A_VA; }
static inline uint64_t s1_candb_va(void) { return Z8P_S1_CAND_B_PKT_VA; }
#endif

/* Strict 3-window DDR + alignment check (matches z8_probe_npd.c). */
static int s1_ram_ok(uint64_t p, uint32_t n, uint64_t mask)
{
    uint64_t hi;

    if ((p & mask) != 0ull) return 0;
    if (p >= S1_RAM_LOW_LO && p < S1_RAM_LOW_HI) {
        hi = S1_RAM_LOW_HI;
    } else if (p >= S1_RAM_PRI_LO && p < S1_RAM_PRI_HI) {
        hi = S1_RAM_PRI_HI;
    } else if (p >= S1_RAM_CACHE_LO && p < S1_RAM_CACHE_HI) {
        hi = S1_RAM_CACHE_HI;
    } else {
        return 0;
    }
    return (uint64_t)n <= (hi - p);
}

static volatile uint8_t *s1_ptr(uint64_t va, uint32_t n, uint64_t mask)
{
#ifdef Z8_PROBE_HOST_TEST
    volatile uint8_t *p;

    if (g_s1_env.bounds_bypass != 0) {
        if ((va & mask) != 0ull) return 0;
    } else if (s1_ram_ok(va, n, mask) == 0) {
        return 0;
    }
    if (g_s1_env.map == 0) return 0;
    p = (volatile uint8_t *)g_s1_env.map(va);
    if (p == 0) return 0;
    if (n > 1u && g_s1_env.map(va + (uint64_t)n - 1ull) == 0) return 0;
    return p;
#else
    if (s1_ram_ok(va, n, mask) == 0) return 0;
    return (volatile uint8_t *)(uintptr_t)va;
#endif
}

static int s1_ok(uint64_t va, uint32_t n, uint64_t mask)
{
    return s1_ptr(va, n, mask) != 0;
}

static int s1_ld64(uint64_t va, uint64_t *o)
{
    const volatile uint64_t *p = (const volatile uint64_t *)(volatile void *)s1_ptr(va, 8u, 7ull);
    if (p == 0) return 0;
    *o = *p;
    return 1;
}

static int s1_ld32(uint64_t va, uint32_t *o)
{
    const volatile uint32_t *p = (const volatile uint32_t *)(volatile void *)s1_ptr(va, 4u, 3ull);
    if (p == 0) return 0;
    *o = *p;
    return 1;
}

static int s1_ld16(uint64_t va, uint16_t *o)
{
    const volatile uint16_t *p = (const volatile uint16_t *)(volatile void *)s1_ptr(va, 2u, 1ull);
    if (p == 0) return 0;
    *o = *p;
    return 1;
}

static int s1_st32(uint64_t va, uint32_t v)
{
    volatile uint32_t *p = (volatile uint32_t *)(volatile void *)s1_ptr(va, 4u, 3ull);
    if (p == 0) return 0;
    *p = v;
    return 1;
}

typedef struct s1_cand {
    int32_t  cal;
    uint32_t d2;
    uint32_t st;
    uint32_t aey;
    uint32_t aex;
} s1_cand_t;

void z8p_s1_on_traw_done(uint64_t pkt_va, uint64_t lens_desc_va,
                         uint64_t ctx24_va, int32_t lead_q8)
{
    z8p_npd_shadow_state_t *st = z8p_npd_state();
    uint64_t sctx, u_va, x_opt, x_ipu, box_va = 0ull;
    uint64_t grid_a_def, grid_a_st, grid_a_ch, p90, ch_tbl = 0ull;
    uint32_t v32, area_sel, subj_det, eye_idx;
    uint16_t v16;
    int32_t stock_traw, col_pitch, col_w, x0, y0, row_shift_64;
    int32_t cx, cy, w = 0, h = 0, dx, dy, c_A_eye, r_eye;
    int32_t y0_shift, y0_eff, pkt_ch_bias, d_ku;
    int32_t steps_q8 = 0, total_q8, steps, h_cap, t_raw_eye, ok, diff;
    int32_t rx, ry, r_lo, r_hi, c_lo, c_hi, r, c;
    int32_t anchor_cal, fused_cal;
    uint32_t adiff, n_cand = 0u, anc = 0u, i, fused_cnt = 0u;
    uint32_t max_cnt = 0u;
    int seen_inv = 0, seen_st_hi = 0, ch_ready = 0, cell_only = 0;
    int64_t num = 0, den = 0;
    s1_cand_t cand[9];
    int src = 0;

    if (st != 0 && st->magic != Z8P_NPD_STATE_MAGIC) st = 0;
    if (st != 0) st->s1_calls++;

    if (s1_ok(pkt_va, 0x10u, 3ull) == 0) return;
    if (s1_ok(lens_desc_va, 8u, 3ull) == 0) return;
    if (s1_ok(ctx24_va, 0x58u, 7ull) == 0) return;

    if (s1_ld64(ctx24_va + 0x50ull, &u_va) == 0) return;
    if (u_va != s1_ucand_va() || pkt_va == s1_candb_va()) return;
    if (s1_ok(u_va, 0x10u, 3ull) == 0) return;

    if (s1_ld32(u_va + 0x08ull, &v32) == 0) return;
    stock_traw = (int32_t)v32;
    /* Red box: still publish the eye cell below, never touch u_va+0x08. */
    if (stock_traw == 0x7FFFFFFF && st != 0) st->s1_fb_inv++;

    sctx = s1_sctx_va();
    if (s1_ok(sctx, 0x100u, 7ull) == 0) return;

    /* Single-Point exclusion (0x40E002D8 -> 0xA029EA8C8). */
    if (s1_ld32(sctx + 0x10ull, &area_sel) == 0) return;
    if (area_sel == 0u || area_sel > 7u) {
        if (st != 0) st->s1_byp_sp++;
        if (st != 0) st->s1_eye_src = 0u;
        return;
    }

    if (s1_ld32(sctx + 0x40ull, &v32) == 0) return;
    col_pitch = (int32_t)v32;
    if (s1_ld32(sctx + 0x44ull, &v32) == 0) return;
    col_w = (int32_t)v32;
    if (s1_ld32(sctx + 0x48ull, &v32) == 0) return;
    x0 = (int32_t)v32;
    if (s1_ld32(sctx + 0x4Cull, &v32) == 0) return;
    y0 = (int32_t)v32;
    if (col_pitch <= 0) {
        if (st != 0) st->s1_byp_nobox++;
        return;
    }

    if (s1_ld64(sctx + 0x88ull, &x_opt) == 0) return;
    if (s1_ok(x_opt, 0x150u, 3ull) == 0) return;
    if (s1_ld32(x_opt + 0x148ull, &subj_det) == 0) return;
    if (s1_ld32(x_opt + 0x64ull, &v32) == 0) return;
    row_shift_64 = (int32_t)v32;
    if (st != 0) st->s1_row_shift_mask |= (1u << ((uint32_t)row_shift_64 & 7u));

    if (s1_ld64(sctx + 0xA0ull, &x_ipu) == 0) return;
    if (s1_ok(x_ipu, 0x90u, 3ull) == 0) return;
    if (s1_ld16(x_ipu + 0x8Cull, &v16) == 0) return;
    if (v16 != 0u) {
        if (st != 0) st->s1_byp_nobox++;
        return;
    }

    /* Sub-box selection (0x40E0947C..0x40E09870). */
    if (s1_ld32(x_ipu + 0x14ull, &eye_idx) == 0) return;
    if (eye_idx == 1u) {
        if (s1_ld16(x_ipu + 0x64ull, &v16) != 0) {
            w = (int32_t)(int16_t)v16;
            if (s1_ld16(x_ipu + 0x66ull, &v16) != 0) {
                h = (int32_t)(int16_t)v16;
                if (w > 0 && h > 0 && w <= 0x240 && h <= 0x240) {
                    box_va = x_ipu + 0x60ull;
                    src = 1;
                }
            }
        }
    } else if (eye_idx == 2u) {
        if (s1_ld16(x_ipu + 0x78ull, &v16) != 0) {
            w = (int32_t)(int16_t)v16;
            if (s1_ld16(x_ipu + 0x7Aull, &v16) != 0) {
                h = (int32_t)(int16_t)v16;
                if (w > 0 && h > 0 && w <= 0x240 && h <= 0x240) {
                    box_va = x_ipu + 0x74ull;
                    src = 1;
                }
            }
        }
    }
    /* Eye sub-boxes apply to ALL subject modes; Bird falls through to the
     * compact Bird Head box when no valid eye box was selected. */
    if (src == 0 && subj_det == 5u) {
        if (s1_ld16(x_ipu + 0x28ull, &v16) != 0) {
            w = (int32_t)(int16_t)v16;
            if (s1_ld16(x_ipu + 0x2Aull, &v16) != 0) {
                h = (int32_t)(int16_t)v16;
                if (w > 0 && h > 0 && w <= 0x160) {
                    box_va = x_ipu + 0x24ull;
                    src = 2;
                }
            }
        }
    }
    /* Compact People (P0) head with no eye box (e.g. back-turned spine lock)
     * publishes the head cell for Neural PDAF #2.  It never writes T_raw. */
    if (src == 0 && subj_det == 2u) {
        if (s1_ld16(x_ipu + 0x28ull, &v16) != 0) {
            w = (int32_t)(int16_t)v16;
            if (s1_ld16(x_ipu + 0x2Aull, &v16) != 0) {
                h = (int32_t)(int16_t)v16;
                if (w > 0 && h > 0 && w <= 0x1E0) {
                    box_va = x_ipu + 0x24ull;
                    src = 2;
                    cell_only = 1;
                }
            }
        }
    }
    if (src == 0) {
        if (st != 0) st->s1_byp_nobox++;
        return;
    }

    if (s1_ld16(box_va + 0x00ull, &v16) == 0) return;
    cx = (int32_t)(int16_t)v16;
    if (s1_ld16(box_va + 0x02ull, &v16) == 0) return;
    cy = (int32_t)(int16_t)v16;

    /* cx -> column 0..28 */
    dx = (int32_t)((uint32_t)cx - (uint32_t)x0 - (uint32_t)(col_w >> 1) +
                   (uint32_t)(col_pitch >> 1));
    c_A_eye = (dx <= 0) ? 0 : (dx / col_pitch);
    if (c_A_eye > 28) c_A_eye = 28;

    /* cy -> row 0..16 (0x40E0A3D0..0x40E0A3D8) */
    y0_shift = (int32_t)((uint32_t)((uint32_t)row_shift_64 * 3u) << 21) >> 16;
    y0_eff = (int32_t)((uint32_t)y0 + (uint32_t)y0_shift);
    dy = (int32_t)((uint32_t)cy - (uint32_t)y0_eff + 0x60u);
    r_eye = (dy <= 0) ? 0 : (dy / 0x120);
    if (r_eye > 16) r_eye = 16;

    /* Publish the eye/head cell for Hook #14 window weighting. */
    if (st != 0) {
        st->s1_eye_r = (uint8_t)r_eye;
        st->s1_eye_c = (uint8_t)c_A_eye;
        st->s1_eye_src = (uint8_t)src;
        st->s1_eye_ts = z8p_read_cv();
    }
    if (stock_traw == 0x7FFFFFFF) return;
    if (cell_only != 0) {
        /* T_raw writeback stays bypassed, counted exactly as before. */
        if (st != 0) st->s1_byp_nobox++;
        return;
    }

    if (s1_ld64(sctx + 0xE8ull, &grid_a_def) == 0) return;
    if (s1_ld64(sctx + 0xF0ull, &grid_a_st) == 0) return;
    if (s1_ld64(sctx + 0xF8ull, &grid_a_ch) == 0) return;
    if (s1_ok(grid_a_def, Z8P_S1_GRID_CELLS * 4u, 3ull) == 0 ||
        s1_ok(grid_a_st, Z8P_S1_GRID_CELLS * 2u, 1ull) == 0) {
        if (st != 0) st->s1_fb_inv++;
        return;
    }

    /* Bank-0 ch_best_focus calibration (0x40E1ED20 -> 0x40E09DB0 ->
     * 0x40E04840 -> 0x40E15F64): packet bias is the per-cell fallback. */
    if (s1_ld32(pkt_va + 0x08ull, &v32) == 0) return;
    pkt_ch_bias = (int32_t)v32;
    if (pkt_ch_bias == 0x7FFFFFFF) pkt_ch_bias = 0;
    if (s1_ld64(sctx + 0x90ull, &p90) != 0 &&
        s1_ok(grid_a_ch, Z8P_S1_GRID_CELLS * 2u, 1ull) != 0 &&
        s1_ld64(p90 + 0x00ull, &ch_tbl) != 0 &&
        s1_ok(ch_tbl, 4u, 3ull) != 0) {
        uint16_t live_cnt = 0u;
        if (s1_ld16(ch_tbl + 0x00ull, &live_cnt) != 0) {
            max_cnt = (live_cnt < 493u) ? (uint32_t)live_cnt : 493u;
            ch_ready = 1;
        }
    }

    /* S1-W: spatial reach around the eye centre (tight: keeps chest / nose /
     * glasses / twig cells out). */
    rx = ((w >> 1) > col_pitch) ? (w >> 1) : col_pitch;
    if (rx > col_pitch + (col_pitch >> 1)) rx = col_pitch + (col_pitch >> 1);
    ry = ((h >> 1) > 0xF0) ? (h >> 1) : 0xF0;
    if (ry > 0x130) ry = 0x130;

    r_lo = (r_eye - 1 > 0) ? (r_eye - 1) : 0;
    r_hi = (r_eye + 1 < 16) ? (r_eye + 1) : 16;
    c_lo = (c_A_eye - 1 > 0) ? (c_A_eye - 1) : 0;
    c_hi = (c_A_eye + 1 < 28) ? (c_A_eye + 1) : 28;

    for (r = r_lo; r <= r_hi; r++) {
        for (c = c_lo; c <= c_hi; c++) {
            uint32_t idx = (uint32_t)(r * 29 + c);
            int32_t x_c, y_r, ex, ey, cell_bias = pkt_ch_bias, def_cell;
            uint32_t aex, aey, nx, ny, d2;
            uint16_t st_cell = 0u, ch_idx = 0u;

            x_c = (int32_t)((uint32_t)x0 + (uint32_t)c * (uint32_t)col_pitch +
                            (uint32_t)(col_w >> 1));
            y_r = (int32_t)((uint32_t)y0_eff + (uint32_t)r * 0x120u + 0x30u);
            ex = (int32_t)((uint32_t)x_c - (uint32_t)cx);
            ey = (int32_t)((uint32_t)y_r - (uint32_t)cy);
            aex = (ex < 0) ? (0u - (uint32_t)ex) : (uint32_t)ex;
            aey = (ey < 0) ? (0u - (uint32_t)ey) : (uint32_t)ey;
            if ((c != c_A_eye || r != r_eye) &&
                (aex > (uint32_t)rx || aey > (uint32_t)ry)) continue;

            if (s1_ld16(grid_a_st + (uint64_t)idx * 2ull, &st_cell) == 0) return;
            if (s1_ld32(grid_a_def + (uint64_t)idx * 4ull, &v32) == 0) return;
            def_cell = (int32_t)v32;
            if (def_cell == 0x7FFFFFFF) {
                seen_inv = 1;
                continue;
            }
            if (st_cell > 1u) {
                seen_st_hi = 1;
                continue;
            }
            if (ch_ready != 0 &&
                s1_ld16(grid_a_ch + (uint64_t)idx * 2ull, &ch_idx) != 0 &&
                (uint32_t)ch_idx < max_cnt &&
                s1_ld32(ch_tbl + (uint64_t)ch_idx * 0x3BCull + 0x50ull,
                        &v32) != 0) {
                cell_bias = (int32_t)v32;
            }

            nx = (uint32_t)(((uint64_t)aex << 7) / (uint32_t)col_pitch);
            if (nx > 512u) nx = 512u;
            ny = (uint32_t)(((uint64_t)aey << 7) / 0x120u);
            if (ny > 512u) ny = 512u;
            d2 = nx * nx + ny * ny;

            cand[n_cand].cal = (int32_t)((uint32_t)def_cell - (uint32_t)cell_bias);
            cand[n_cand].d2 = d2;
            cand[n_cand].st = (uint32_t)st_cell;
            cand[n_cand].aey = aey;
            cand[n_cand].aex = aex;
            n_cand++;
        }
    }
    (void)seen_inv;

    if (n_cand == 0u) {
        if (st != 0) {
            if (seen_st_hi != 0) st->s1_fb_st++;
            else st->s1_fb_inv++;
        }
        return;
    }

    /* Spatial anchor: min d2, ties -> smaller st, smaller aey, smaller aex. */
    for (i = 1u; i < n_cand; i++) {
        if (cand[i].d2 < cand[anc].d2 ||
            (cand[i].d2 == cand[anc].d2 &&
             (cand[i].st < cand[anc].st ||
              (cand[i].st == cand[anc].st &&
               (cand[i].aey < cand[anc].aey ||
                (cand[i].aey == cand[anc].aey &&
                 cand[i].aex < cand[anc].aex)))))) {
            anc = i;
        }
    }
    anchor_cal = cand[anc].cal;

    /* Bilateral spatial x quality x depth-consistency fusion. */
    for (i = 0u; i < n_cand; i++) {
        uint32_t w_spatial = 262144u / (4096u + cand[i].d2);
        uint32_t q_mult = (cand[i].st == 0u) ? 4u : 3u;
        int64_t dd = (int64_t)cand[i].cal - (int64_t)anchor_cal;
        uint32_t delta = (uint32_t)((dd < 0) ? -dd : dd);
        uint32_t w_depth, w_i;

        if (delta <= 12000u) w_depth = 4u;
        else if (delta <= 24000u) w_depth = 1u;
        else w_depth = 0u;
        w_i = w_spatial * q_mult * w_depth;
        if (w_i > 0u) {
            num += (int64_t)cand[i].cal * (int64_t)w_i;
            den += (int64_t)w_i;
            fused_cnt++;
        }
    }
    if (den <= 0) {
        if (st != 0) st->s1_fb_inv++;
        return;
    }
    fused_cal = (int32_t)(num / den);

    d_ku = fused_cal / 1000;
    ok = 0;
    if (S1_CONV_AVAIL) {
        ok = z8p_s1_conv_defocus_q8(lens_desc_va, d_ku, &steps_q8);
    }
    if (ok == 0) {
        if (st != 0) st->s1_fb_inv++;
        return;
    }
    total_q8 = (int32_t)((uint32_t)steps_q8 + (uint32_t)lead_q8);
    steps = (total_q8 < 0) ? ((total_q8 + 0xFF) >> 8) : (total_q8 >> 8);
    if (s1_ld32(pkt_va + 0x0Cull, &v32) == 0) return;
    h_cap = (int32_t)v32;
    t_raw_eye = (int32_t)((uint32_t)h_cap - (uint32_t)steps);

    if (s1_st32(u_va + 0x04ull, (uint32_t)t_raw_eye) == 0) return;
    if (s1_st32(u_va + 0x08ull, (uint32_t)t_raw_eye) == 0) return;

    if (st != 0) {
        if (src == 1) st->s1_applied_eye++;
        else st->s1_applied_head++;
        if (fused_cnt >= 2u) st->s1_fused_multi++;
        diff = (int32_t)((uint32_t)t_raw_eye - (uint32_t)stock_traw);
        adiff = (diff < 0) ? (0u - (uint32_t)diff) : (uint32_t)diff;
        st->s1_delta_abs_sum += adiff;
    }
}
