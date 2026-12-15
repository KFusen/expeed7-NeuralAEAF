/* 04.84.00 Neural PDAF 16-window (4x4) 2x65 waveform recorder.
 *
 * Hook #14 read-only observer.  Runs once per 120 Hz AF frame on CPU0 after
 * the 0x40DF2E18 row loop completes (trampoline preserves x0..x7/x30 and
 * tail-branches the displaced stock `bl 0x40d2d664`).  CPU1 flushes a full
 * 8-frame capture to A:\/B:\Z8NPD00.BIN..Z8NPD95.BIN from z8p_npd_poll().
 *
 * Safety contract:
 *   - every Nikon DDR dereference is aperture- and alignment-checked
 *     (np2k_ram_ok / np2k_ram_ok2 style);
 *   - no Nikon function calls from Hook #14;
 *   - no SIMD/FP, no integer division, no `at s1e1r`/`par_el1`;
 *   - zero AF/UI state writes; all mutable state lives in the private 80 KiB
 *     RW window at Z8P_SCRATCH_VA (host tests back it with a static buffer).
 */
#include "z8_probe.h"
#include "z8_probe_np2k.h"
#include "z8_probe_npd.h"

#if Z8P_NPD_CAP_ENABLED

#ifdef Z8_PROBE_HOST_TEST
const uint8_t *z8p_test_np2k_map(uint64_t va);
_Alignas(64) static uint8_t g_npd_host_staging[Z8P_NPD_STAGING_BYTES];
#define NPD_STAGING_BASE ((uint8_t *)g_npd_host_staging)
#else
#define NPD_STAGING_BASE ((uint8_t *)(uintptr_t)Z8P_SCRATCH_VA)
#endif

/* Path templates; digits at index 8/9 are patched without division. */
static const char npd_path_a[15] = "A:\\Z8NPD00.BIN";
static const char npd_path_b[15] = "B:\\Z8NPD00.BIN";

/* 4x4 probe order: (dr, dc) row-major relative to (r_base, c_base). */
static const int8_t npd_offs[16][2] = {
    {0, 0}, {0, 1}, {0, 2}, {0, 3},
    {1, 0}, {1, 1}, {1, 2}, {1, 3},
    {2, 0}, {2, 1}, {2, 2}, {2, 3},
    {3, 0}, {3, 1}, {3, 2}, {3, 3}
};

static inline void npd_dmb(void)
{
#ifdef Z8_PROBE_HOST_TEST
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
#else
    __asm__ volatile("dmb ish" ::: "memory");
#endif
}

__attribute__((noinline))
static void npd_memzero(void *dst, uint32_t n)
{
    uint8_t *p = (uint8_t *)dst;
    while (n-- != 0u) *p++ = 0u;
}

__attribute__((noinline))
static void npd_memcpy(void *dst, const void *src, uint32_t n)
{
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    while (n-- != 0u) *d++ = *s++;
}

static inline void npd_put16(uint8_t *p, uint16_t v)
{
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8);
}

static inline void npd_put32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8);
    p[2] = (uint8_t)(v >> 16);
    p[3] = (uint8_t)(v >> 24);
}

static inline void npd_put64(uint8_t *p, uint64_t v)
{
    npd_put32(p, (uint32_t)v);
    npd_put32(p + 4u, (uint32_t)(v >> 32));
}

static inline uint32_t npd_get32(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static inline uint64_t npd_get64(const uint8_t *p)
{
    return (uint64_t)npd_get32(p) | ((uint64_t)npd_get32(p + 4u) << 32);
}

/* ------------------------------------------------------------------ */
/* DDR aperture + safe loaders (byte-wise, LE)                        */
/* ------------------------------------------------------------------ */
#define NPD_RAM_LOW_LO    0x40000000ull
#define NPD_RAM_LOW_HI    0x80000000ull
#define NPD_RAM_PRI_LO    0x840000000ull
#define NPD_RAM_PRI_HI    0xB00000000ull
#define NPD_RAM_CACHE_LO  0xC40000000ull
#define NPD_RAM_CACHE_HI  0xF00000000ull

__attribute__((noinline))
static int npd_ram_ok_m(uint64_t p, uint32_t n, uint64_t mask)
{
    uint64_t hi;

    if ((p & mask) != 0ull) return 0;
    if (p >= NPD_RAM_LOW_LO && p < NPD_RAM_LOW_HI) {
        hi = NPD_RAM_LOW_HI;
    } else if (p >= NPD_RAM_PRI_LO && p < NPD_RAM_PRI_HI) {
        hi = NPD_RAM_PRI_HI;
    } else if (p >= NPD_RAM_CACHE_LO && p < NPD_RAM_CACHE_HI) {
        hi = NPD_RAM_CACHE_HI;
    } else {
        return 0;
    }
    return (uint64_t)n <= (hi - p);
}

static int npd_ram_ok(uint64_t p, uint32_t n)
{
    return npd_ram_ok_m(p, n, 3ull);
}

static int npd_ram_ok2(uint64_t p, uint32_t n)
{
    return npd_ram_ok_m(p, n, 1ull);
}

__attribute__((noinline))
static int npd_cp_m(uint8_t *d, uint64_t va, uint32_t n, uint64_t mask)
{
    const uint8_t *s;
    uint32_t i;

    if (npd_ram_ok_m(va, n, mask) == 0) return 0;
    if (n == 0u) return 1;
#ifdef Z8_PROBE_HOST_TEST
    s = z8p_test_np2k_map(va);
    if (s == 0) return 0;
    if (n > 1u && z8p_test_np2k_map(va + (uint64_t)n - 1ull) == 0) return 0;
#else
    s = (const uint8_t *)(uintptr_t)va;
#endif
    for (i = 0u; i < n; i++) d[i] = s[i];
    return 1;
}

static int npd_cp(uint8_t *d, uint64_t va, uint32_t n)
{
    return npd_cp_m(d, va, n, 3ull);
}

static int npd_ld16(uint64_t va, uint16_t *out)
{
    uint8_t b[2];
    if (npd_ram_ok2(va, 2u) == 0) return 0;
    if (npd_cp_m(b, va, 2u, 1ull) == 0) return 0;
    *out = (uint16_t)((uint16_t)b[0] | ((uint16_t)b[1] << 8));
    return 1;
}

static int npd_ld32(uint64_t va, uint32_t *out)
{
    uint8_t b[4];
    if (npd_cp(b, va, 4u) == 0) return 0;
    *out = npd_get32(b);
    return 1;
}

static int npd_ld64(uint64_t va, uint64_t *out)
{
    uint8_t b[8];
    if (npd_cp_m(b, va, 8u, 7ull) == 0) return 0;
    *out = npd_get64(b);
    return 1;
}

/* ------------------------------------------------------------------ */
/* Context header + window selection                                */
/* ------------------------------------------------------------------ */
typedef struct npd_ctx_info {
    uint16_t count;
    uint16_t row_off;
    uint32_t roi_flag;
    int16_t  roi[4];
    uint32_t K_lens;
    int32_t  g_off70;
    uint16_t scale_0c;
    uint16_t mode6_shift;
    uint16_t w2_4e;
} npd_ctx_info_t;

static int npd_ctx_read(uint64_t ctx, npd_ctx_info_t *ci)
{
    uint16_t u16v;
    uint32_t u32v;
    uint64_t roiva;
    uint32_t i;

    /* Whole span aperture + 4-byte alignment proof. */
    if (npd_ram_ok(ctx, Z8P_NPD_CTX_SPAN) == 0) return 0;
    if (npd_ld16(ctx + Z8P_NPD_CTX_COUNT, &u16v) == 0) return 0;
    if (u16v == 0u || u16v > 493u) return 0;
    ci->count = u16v;
    if (npd_ld16(ctx + Z8P_NPD_CTX_ROW_OFF, &ci->row_off) == 0) return 0;
    if (npd_ld32(ctx + Z8P_NPD_CTX_ROI_FLAG, &ci->roi_flag) == 0) return 0;
    roiva = ctx + ((ci->roi_flag != 0u) ? Z8P_NPD_CTX_ROI1 : Z8P_NPD_CTX_ROI0);
    for (i = 0u; i < 4u; i++) {
        uint16_t rb;
        if (npd_ld16(roiva + 2ull * (uint64_t)i, &rb) == 0) return 0;
        ci->roi[i] = (int16_t)rb;
    }
    if (npd_ld32(ctx + Z8P_NPD_CTX_K_LENS, &u32v) == 0) return 0;
    ci->K_lens = u32v;
    if (npd_ld32(ctx + Z8P_NPD_CTX_G_OFF70, &u32v) == 0) return 0;
    ci->g_off70 = (int32_t)u32v;
    if (npd_ld16(ctx + Z8P_NPD_CTX_SCALE_0C, &ci->scale_0c) == 0) return 0;
    if (npd_ld16(ctx + Z8P_NPD_CTX_MODE6_SHIFT, &ci->mode6_shift) == 0)
        return 0;
    if (npd_ld16(ctx + Z8P_NPD_CTX_W2_4E, &ci->w2_4e) == 0) return 0;
    return 1;
}

static int npd_sel_has(const uint16_t *sel, uint32_t n, uint16_t k)
{
    uint32_t i;
    for (i = 0u; i < n; i++) {
        if (sel[i] == k) return 1;
    }
    return 0;
}

static int npd_select_windows(uint64_t ctx, const npd_ctx_info_t *ci,
                              uint16_t sel_k[16], uint16_t sel_g[16],
                              uint32_t *out_n_win, uint32_t *out_n_valid)
{
    int32_t c_mid = ((int32_t)ci->roi[0] + (int32_t)ci->roi[2] - 1) >> 1;
    int32_t r_mid = ((int32_t)ci->roi[1] + (int32_t)ci->roi[3] - 1) >> 1;
    int32_t r_base = r_mid - 1;
    int32_t c_base = c_mid - 1;
    uint32_t n = 0u;
    uint32_t nmax;
    uint32_t nvalid = 0u;
    uint32_t i;

    if (r_base < 0) r_base = 0;
    else if (r_base > 13) r_base = 13;
    if (c_base < 0) c_base = 0;
    else if (c_base > 25) c_base = 25;

    /* 4x4 native block probe in row-major order. */
    for (i = 0u; i < 16u; i++) {
        int32_t c = c_base + (int32_t)npd_offs[i][1];
        int32_t r = r_base + (int32_t)npd_offs[i][0];
        uint32_t gr, gidx;
        uint16_t k, rc, rr;
        uint64_t rec;

        if (c < 0 || c > 28 || r < 0 || r > 16) continue;
        gr = (uint32_t)r + (uint32_t)ci->row_off;
        if (gr > 16u) continue;
        gidx = gr * 29u + (uint32_t)c;
        if (gidx >= 493u) continue;
        if (npd_ld16(ctx + Z8P_NPD_CTX_GRID_C + 2ull * (uint64_t)gidx,
                     &k) == 0) return 0;
        if ((uint32_t)k >= (uint32_t)ci->count) continue;
        if (npd_sel_has(sel_k, n, k) != 0) continue;
        rec = ctx + Z8P_NPD_CTX_REC_BASE +
              (uint64_t)k * Z8P_NPD_REC_STRIDE;
        if (npd_ld16(rec, &rc) == 0 || npd_ld16(rec + 2ull, &rr) == 0)
            return 0;
        if (rc != (uint16_t)c || rr != (uint16_t)r) continue;
        sel_k[n] = k;
        sel_g[n] = (uint16_t)gidx;
        n++;
    }

    /* Fallback: closest unique remaining evaluated records up to min(16,count). */
    nmax = (ci->count < Z8P_NPD_WINDOWS) ? (uint32_t)ci->count
                                         : Z8P_NPD_WINDOWS;
    while (n < nmax) {
        uint32_t best_dist = 0xFFFFFFFFu;
        uint16_t best_k = 0u, best_g = 0u;
        int found = 0;
        uint32_t kk;

        for (kk = 0u; kk < (uint32_t)ci->count; kk++) {
            uint64_t rec;
            uint16_t rc, rr;
            uint32_t gr, gidx;
            int32_t dc, dr;
            uint32_t dist;

            if (npd_sel_has(sel_k, n, (uint16_t)kk) != 0) continue;
            rec = ctx + Z8P_NPD_CTX_REC_BASE +
                  (uint64_t)kk * Z8P_NPD_REC_STRIDE;
            if (npd_ld16(rec, &rc) == 0 || npd_ld16(rec + 2ull, &rr) == 0)
                return 0;
            if (rc > 28u) continue;
            gr = (uint32_t)rr + (uint32_t)ci->row_off;
            if (gr > 16u) continue;
            gidx = gr * 29u + (uint32_t)rc;
            if (gidx >= 493u) continue;
            dc = (int32_t)rc - c_mid;
            if (dc < 0) dc = -dc;
            dr = (int32_t)rr - r_mid;
            if (dr < 0) dr = -dr;
            dist = (uint32_t)(dc + dr);
            if (found == 0 || dist < best_dist) {
                found = 1;
                best_dist = dist;
                best_k = (uint16_t)kk;
                best_g = (uint16_t)gidx;
            }
        }
        if (found == 0) break;
        sel_k[n] = best_k;
        sel_g[n] = best_g;
        n++;
    }

    for (i = 0u; i < n; i++) {
        uint32_t sd;
        uint64_t rec = ctx + Z8P_NPD_CTX_REC_BASE +
                       (uint64_t)sel_k[i] * Z8P_NPD_REC_STRIDE;
        if (npd_ld32(rec + 0x18ull, &sd) == 0) return 0;
        if ((uint8_t)sd < 3u) nvalid++;
    }
    *out_n_win = n;
    *out_n_valid = nvalid;
    return 1;
}

/* ------------------------------------------------------------------ */
/* Frame capture into the private staging image                       */
/* ------------------------------------------------------------------ */
static int npd_capture_frame(uint8_t *img, uint32_t seq, uint64_t ctx,
                             const npd_ctx_info_t *ci,
                             const uint16_t sel_k[16], const uint16_t sel_g[16],
                             uint32_t n_win, uint32_t n_valid,
                             uint64_t ts, int32_t lens_pos, int32_t lens_tgt,
                             uint32_t shoot_mode, uint32_t af_subject_mode,
                             uint32_t h14_frame_id)
{
    uint32_t fo;
    uint32_t i;

    if (seq >= Z8P_NPD_FRAMES) return 0;
    fo = Z8P_NPD_FRAME0_OFF + seq * Z8P_NPD_FRAME_BYTES;
    npd_memzero(img + fo, Z8P_NPD_FRAME_HEADER);
    npd_put32(img + fo + Z8P_NPD_FH_MAGIC, 0x34385246u); /* "FR84" */
    npd_put32(img + fo + Z8P_NPD_FH_SEQ, seq);
    npd_put64(img + fo + Z8P_NPD_FH_TS, ts);
    npd_put16(img + fo + Z8P_NPD_FH_COUNT, ci->count);
    npd_put16(img + fo + Z8P_NPD_FH_ROW_OFF, ci->row_off);
    npd_put16(img + fo + Z8P_NPD_FH_ROI_C0, (uint16_t)ci->roi[0]);
    npd_put16(img + fo + Z8P_NPD_FH_ROI_R0, (uint16_t)ci->roi[1]);
    npd_put16(img + fo + Z8P_NPD_FH_ROI_C1, (uint16_t)ci->roi[2]);
    npd_put16(img + fo + Z8P_NPD_FH_ROI_R1, (uint16_t)ci->roi[3]);
    npd_put32(img + fo + Z8P_NPD_FH_ROI_FLAG, ci->roi_flag);
    npd_put32(img + fo + Z8P_NPD_FH_K_LENS, ci->K_lens);
    npd_put32(img + fo + Z8P_NPD_FH_G_OFF70, (uint32_t)ci->g_off70);
    npd_put16(img + fo + Z8P_NPD_FH_SCALE_0C, ci->scale_0c);
    npd_put16(img + fo + Z8P_NPD_FH_MODE6_SHIFT, ci->mode6_shift);
    npd_put16(img + fo + Z8P_NPD_FH_W2_4E, ci->w2_4e);
    img[fo + Z8P_NPD_FH_N_WIN] = (uint8_t)n_win;
    img[fo + Z8P_NPD_FH_N_VALID_WIN] = (uint8_t)n_valid;
    npd_put32(img + fo + Z8P_NPD_FH_LENS_POS, (uint32_t)lens_pos);
    npd_put32(img + fo + Z8P_NPD_FH_LENS_TGT, (uint32_t)lens_tgt);
    npd_put16(img + fo + Z8P_NPD_FH_SHOOT_MODE, (uint16_t)shoot_mode);
    npd_put16(img + fo + Z8P_NPD_FH_AF_SUBJ_MODE,
              (uint16_t)af_subject_mode);
    npd_put32(img + fo + Z8P_NPD_FH_H14_FRAME_ID, h14_frame_id);

    for (i = 0u; i < Z8P_NPD_WINDOWS; i++) {
        uint8_t *w = img + fo + Z8P_NPD_FRAME_HEADER +
                     i * Z8P_NPD_WIN_BYTES;
        uint16_t k, g, col, row, mt, sg, e;
        uint32_t mode_u, state_u;
        uint32_t v_klr, v_kl, v_kr, v_kch, v_disp, v_off;
        uint32_t v_raw, v_lin, v_fc, v_final, v_b;
        uint64_t rec;

        if (i >= n_win) {
            npd_memzero(w, Z8P_NPD_WIN_BYTES);
            continue;
        }
        k = sel_k[i];
        g = sel_g[i];
        rec = ctx + Z8P_NPD_CTX_REC_BASE +
              (uint64_t)k * Z8P_NPD_REC_STRIDE;
        npd_put16(w + Z8P_NPD_W_K, k);
        npd_put16(w + Z8P_NPD_W_GRID_IDX, g);
        if (npd_ld16(rec, &col) == 0 || npd_ld16(rec + 2ull, &row) == 0)
            return 0;
        npd_put16(w + Z8P_NPD_W_COL, col);
        npd_put16(w + Z8P_NPD_W_ROW, row);
        if (npd_ld32(rec + 4ull, &mode_u) == 0) return 0;
        w[Z8P_NPD_W_MODE] = (uint8_t)(mode_u & 0xFFu);
        if (npd_ld16(rec + 0x3AAull, &mt) == 0) return 0;
        w[Z8P_NPD_W_MATCH_TYPE] = (uint8_t)(mt & 0xFFu);
        if (npd_ld32(rec + 0x18ull, &state_u) == 0) return 0;
        w[Z8P_NPD_W_STATE_D] = (uint8_t)(state_u & 0xFFu);
        w[Z8P_NPD_W_PAD0] = 0u;
        if (npd_ld16(ctx + Z8P_NPD_CTX_GRID_E +
                     2ull * (uint64_t)g, &e) == 0) return 0;
        npd_put16(w + Z8P_NPD_W_E_FLAGS, e);
        if (npd_ld16(rec + 0x54ull, &sg) == 0) return 0;
        npd_put16(w + Z8P_NPD_W_SHIFT_GAIN_54, sg);
        if (npd_ld32(rec + 0x1Cull, &v_klr) == 0) return 0;
        npd_put32(w + Z8P_NPD_W_K_LR, v_klr);
        if (npd_ld32(rec + 0x20ull, &v_kl) == 0) return 0;
        npd_put32(w + Z8P_NPD_W_K_L, v_kl);
        if (npd_ld32(rec + 0x24ull, &v_kr) == 0) return 0;
        npd_put32(w + Z8P_NPD_W_K_R, v_kr);
        if (npd_ld32(rec + 0x28ull, &v_kch) == 0) return 0;
        npd_put32(w + Z8P_NPD_W_K_CH, v_kch);
        if (npd_ld32(rec + 0x3B4ull, &v_disp) == 0) return 0;
        npd_put32(w + Z8P_NPD_W_DISPARITY_Q8, v_disp);
        if (npd_ld32(rec + 0x3ACull, &v_off) == 0) return 0;
        npd_put32(w + Z8P_NPD_W_OFFSET_10, v_off);
        if (npd_ld32(rec + 0x0C0ull, &v_raw) == 0) return 0;
        npd_put32(w + Z8P_NPD_W_RAW_DEFOCUS_C0, v_raw);
        if (npd_ld32(rec + 0x014ull, &v_lin) == 0) return 0;
        npd_put32(w + Z8P_NPD_W_LIN_DEFOCUS_14, v_lin);
        if (npd_ld32(rec + 0x04Cull, &v_fc) == 0) return 0;
        npd_put32(w + Z8P_NPD_W_FIELD_CURV_4C, v_fc);
        if (npd_ld32(rec + 0x088ull, &v_final) == 0) return 0;
        npd_put32(w + Z8P_NPD_W_FINAL_A, v_final);
        if (npd_ld32(rec + 0x340ull, &v_b) == 0) return 0;
        npd_put32(w + Z8P_NPD_W_B_340, v_b);
        if (npd_cp(w + Z8P_NPD_W_L, rec + 0x138ull,
                   Z8P_NPD_L_BYTES) == 0) return 0;
        if (npd_cp(w + Z8P_NPD_W_R, rec + 0x23Cull,
                   Z8P_NPD_R_BYTES) == 0) return 0;
    }
    return 1;
}

/* ------------------------------------------------------------------ */
/* Public API                                                         */
/* ------------------------------------------------------------------ */
uint8_t *z8p_npd_staging(void)
{
    return NPD_STAGING_BASE;
}

z8p_npd_state_t *z8p_npd_state(void)
{
    return (z8p_npd_state_t *)(void *)(NPD_STAGING_BASE + Z8P_NPD_STATE_OFF);
}

void z8p_npd_init(struct z8p_control *c)
{
    z8p_npd_state_t *st = z8p_npd_state();

    (void)c;
    if (st == 0) return;
    npd_memzero(st, (uint32_t)sizeof(*st));
    npd_dmb();
    st->magic = Z8P_NPD_STATE_MAGIC;
    npd_dmb();
}

static uint64_t npd_ms_ticks(uint64_t f, uint32_t ms)
{
    uint64_t per_s;

    /* Division-free exact f/1000 for every cntfrq <= 4.29 GHz:
     * 4294967 / 2^32 (same reciprocal shape as np2k_ms_ticks). */
    if (f == 0ull || f > 0xFFFFFFFFull) f = 24000000ull;
    per_s = (f * 4294967ull + 2147483648ull) >> 32;
    return per_s * (uint64_t)ms;
}

void z8p_npd_on_grid_done(uint64_t ctx_va)
{
    z8p_npd_state_t *st = z8p_npd_state();
    z8p_control_t *c;
    uint64_t now, f, elapsed = 0ull, t60, t140;
    uint32_t lp_bits, lt_bits;
    int32_t lens_pos, lens_tgt;
    uint16_t sel_k[16], sel_g[16];
    uint32_t n_win = 0u, n_valid = 0u;
    npd_ctx_info_t ci;
    int have_info = 0;
    int eligible = 0;
    uint32_t cap_fl = 0u;
    uint64_t p_x9 = 0ull, p_x10 = 0ull;
    uint32_t fnum_q8 = 0u, mount_prop = 0u;

    if (st == 0) return;
    if (st->magic != Z8P_NPD_STATE_MAGIC) return;
    st->total_h14_hits = st->total_h14_hits + 1u;
    if (st->state != Z8P_NPD_FILLING) {
        st->dropped_busy = st->dropped_busy + 1u;
        return;
    }
    if (st->file_idx >= Z8P_NPD_MAX_FILES) return;
    if (st->n_frames >= Z8P_NPD_FRAMES) return;
    npd_dmb();

    c = z8p_get_control();
    now = z8p_read_cv();
    f = (c != 0 && c->cntfrq != 0ull) ? c->cntfrq : 24000000ull;
    t60 = npd_ms_ticks(f, 60u);
    t140 = npd_ms_ticks(f, 140u);
    if (st->have_last != 0u) {
        if (now >= st->last_capture_ts) elapsed = now - st->last_capture_ts;
        else elapsed = 0ull;
        if (elapsed < t60) return;
    }
    if (npd_ld32(Z8P_NPD_LIVE_POS_VA, &lp_bits) != 0) {
        cap_fl |= Z8P_NPD_CAP_FL_LIVE_POS;
    } else if (npd_ld32(Z8P_NPD_LENS_POS_VA, &lp_bits) == 0) {
        return;
    }
    lens_pos = (int32_t)lp_bits;
    if (st->have_last == 0u || elapsed >= t140) {
        eligible = 1;
    } else {
        int64_t d = (int64_t)lens_pos -
                    (int64_t)(int32_t)st->last_lens_pos;
        if (d < 0) d = -d;
        if (d >= 50) eligible = 1;
    }
    if (eligible == 0) {
        /* elapsed in [60 ms, 140 ms) and lens is steady: fast capture only
         * when at least one selected window is invalid (state D == 3). */
        if (npd_ctx_read(ctx_va, &ci) == 0) return;
        have_info = 1;
        if (npd_select_windows(ctx_va, &ci, sel_k, sel_g,
                               &n_win, &n_valid) == 0) return;
        if (n_valid < n_win) eligible = 1;
    }
    if (eligible == 0) return;
    if (have_info == 0) {
        if (npd_ctx_read(ctx_va, &ci) == 0) return;
        if (npd_select_windows(ctx_va, &ci, sel_k, sel_g,
                               &n_win, &n_valid) == 0) return;
    }
    if (npd_ld32(Z8P_NPD_SERVO_TGT_VA, &lt_bits) != 0) {
        cap_fl |= Z8P_NPD_CAP_FL_LIVE_TGT;
    } else if (npd_ld32(Z8P_NPD_LENS_TGT_VA, &lt_bits) == 0) {
        return;
    }
    lens_tgt = (int32_t)lt_bits;
    if (npd_ld64(Z8P_NPD_AF_LENS_INFO_VA + 0x30ull, &p_x9) != 0 &&
        p_x9 != 0ull) {
        uint16_t fq8 = 0u;
        if (npd_ld16(p_x9 + 0x02ull, &fq8) != 0) {
            fnum_q8 = (uint32_t)fq8;
            cap_fl |= Z8P_NPD_CAP_FL_FNUM;
        }
    }
    if (npd_ld64(Z8P_NPD_AF_LENS_INFO_VA + 0x28ull, &p_x10) != 0 &&
        p_x10 != 0ull) {
        uint32_t m2c = 0u;
        uint16_t p44 = 0u;
        if (npd_ld32(p_x10 + 0x2Cull, &m2c) != 0 &&
            npd_ld16(p_x10 + 0x44ull, &p44) != 0) {
            mount_prop = (m2c & 0xFFFFu) | ((uint32_t)p44 << 16);
            cap_fl |= Z8P_NPD_CAP_FL_MOUNT;
        }
    }
    {
        uint32_t seq = st->n_frames;
        uint32_t shoot_mode = 0u;
        uint32_t af_mode = (c != 0) ? c->np2k_dual.mode_2c94 : 0u;
        uint32_t frame_id = st->total_captured;
        z8p_np2k_live_t *live = z8p_np2k_live();

        if (live != 0 && live->magic == Z8P_NP2K_LIVE_MAGIC) {
            shoot_mode = live->hz60.shoot_mode_last;
        }
        if (npd_capture_frame(NPD_STAGING_BASE, seq, ctx_va, &ci,
                              sel_k, sel_g, n_win, n_valid, now,
                              lens_pos, lens_tgt, shoot_mode, af_mode,
                              frame_id) == 0) return;
        st->lens_fnum_flags = (fnum_q8 & 0xFFFFu) | ((cap_fl & 0xFFFFu) << 16);
        st->lens_mount_prop = mount_prop;
        st->last_capture_ts = now;
        st->last_lens_pos = (uint32_t)lens_pos;
        st->have_last = 1u;
        st->total_captured = st->total_captured + 1u;
        seq = seq + 1u;
        st->n_frames = seq;
        if (seq >= Z8P_NPD_FRAMES) {
            npd_dmb();
            st->state = Z8P_NPD_READY;
        }
    }
}

static void npd_finalize_file(uint8_t *img, const z8p_npd_state_t *st,
                              struct z8p_control *c)
{
    uint32_t nf = st->n_frames;
    uint64_t first_ts = 0ull, last_ts = 0ull;

    if (nf > Z8P_NPD_FRAMES) nf = Z8P_NPD_FRAMES;
    npd_memzero(img, Z8P_NPD_HEADER_BYTES);
    npd_put32(img + Z8P_NPD_H_MAGIC, 0x3144504Eu); /* "NPD1" */
    npd_put32(img + Z8P_NPD_H_VERSION, Z8P_NPD_FILE_VERSION);
    npd_put32(img + Z8P_NPD_H_FILE_IDX, st->file_idx);
    npd_put32(img + Z8P_NPD_H_N_FRAMES, nf);
    npd_put32(img + Z8P_NPD_H_FRAME_BYTES, Z8P_NPD_FRAME_BYTES);
    npd_put32(img + Z8P_NPD_H_WIN_BYTES, Z8P_NPD_WIN_BYTES);
    npd_put32(img + Z8P_NPD_H_CNTFRQ,
              (c != 0) ? (uint32_t)c->cntfrq : 0u);
    npd_put32(img + Z8P_NPD_H_TOTAL_H14, st->total_h14_hits);
    if (nf > 0u) {
        first_ts = npd_get64(img + Z8P_NPD_FRAME0_OFF + Z8P_NPD_FH_TS);
        last_ts = npd_get64(img + Z8P_NPD_FRAME0_OFF +
                            (uint64_t)(nf - 1u) * Z8P_NPD_FRAME_BYTES +
                            Z8P_NPD_FH_TS);
    }
    npd_put64(img + Z8P_NPD_H_FIRST_TS, first_ts);
    npd_put64(img + Z8P_NPD_H_LAST_TS, last_ts);
    npd_put32(img + Z8P_NPD_H_TOTAL_CAPTURED, st->total_captured);
    npd_put32(img + Z8P_NPD_H_DROPPED_BUSY, st->dropped_busy);
    npd_put32(img + Z8P_NPD_H_LENS_FNUM_FLAGS, st->lens_fnum_flags);
    npd_put32(img + Z8P_NPD_H_LENS_MOUNT_PROP, st->lens_mount_prop);
    npd_put32(img + Z8P_NPD_FOOTER_OFF, 0x34444E45u); /* "END4" */
    npd_put32(img + Z8P_NPD_CRC_OFF,
              z8p_crc32(img, Z8P_NPD_CRC_LEN));
}

void z8p_npd_poll(struct z8p_control *c)
{
    z8p_npd_state_t *st = z8p_npd_state();
    uint8_t *img = z8p_npd_staging();
    char pa[15], pb[15];
    uint32_t idx, ten, one;

    if (st == 0 || img == 0) return;
    if (st->magic != Z8P_NPD_STATE_MAGIC) {
        z8p_npd_init(c);
        return;
    }
    if (st->state != Z8P_NPD_READY) return;
    if (st->file_idx >= Z8P_NPD_MAX_FILES) return;
    npd_dmb();
    npd_finalize_file(img, st, c);
    idx = st->file_idx;
    ten = 0u;
    one = idx;
    while (one >= 10u) {
        one -= 10u;
        ten++;
    }
    npd_memcpy(pa, npd_path_a, 15u);
    npd_memcpy(pb, npd_path_b, 15u);
    pa[8] = (char)('0' + ten);
    pa[9] = (char)('0' + one);
    pb[8] = (char)('0' + ten);
    pb[9] = (char)('0' + one);
    if (z8p_card_emit(pa, pb, img, Z8P_NPD_FILE_BYTES) != 0) {
        st->file_idx = idx + 1u;
        st->n_frames = 0u;
        npd_dmb();
        st->state = Z8P_NPD_FILLING;
    }
}

#endif /* Z8P_NPD_CAP_ENABLED */
