/* Z8-NPDNet-v1: integer-only inference API + shared exact integer helpers.
 *
 * All arithmetic is integer only (zero float anywhere).  Weights/constants are
 * in z8_npd_weights_int8.h.  Both the scalar C kernel and the ARM64 NEON
 * Batch-8 kernel implement the same integer math bit-for-bit.
 */
#ifndef Z8_NPD_INFER_H
#define Z8_NPD_INFER_H

#include <stdint.h>
#include "z8_npd_weights_int8.h"

#define Z8_NPD_N_WIN 16
#define Z8_NPD_N_LAG 65
#define Z8_NPD_N_FEAT 4

typedef struct {
    uint8_t score_single[16][65];
    uint8_t quality[16];
    uint8_t score_fused[16][65];
    uint8_t valid[16];
    int32_t disp_single_q8[16];
    int32_t disp_fused_q8[16];
} z8_npd_frame_out_t;

/* Caller-provided workspace (04.85.00).  Z 8 RTOS AF task stacks are only
 * 8-16 KiB, so EVERY large buffer used by normalization / Batch-8 NEON /
 * scalar inference lives here instead of on the stack.  The caller places
 * this struct inside the private 16 KiB CPU0 RW window at 0xA101C0000.
 *
 * Layout:
 *   q7[16][4][65]       4,160 B  canonical normalized features
 *   out                 2,240 B  inference output frame
 *   scratch union       8,320 B  phase-exclusive scratch:
 *       neon  : two packed [6,81,8] uint8 ping-pong activations (7,776 B),
 *               81 = 8 zero guard lags + 65 lags + 8 zero guard lags.
 *               0..255 requantized values are exact in uint8 and are widened
 *               to int16 lanes before vmlal_s16.
 *       scalar: per-window int32 activation buffers (5,460 B)
 *       stageb: S[16][65] + S3[16][65] int32 spatial/consensus scratch
 *       norm  : temp L[65] + R[65] int32 raw curves for one window
 *   aux                 1,024 B  Hook #14 probe-only scratch (zero stack)
 */
#define Z8_NPD_WS_BYTES 16384u
#define Z8_NPD_PACK_CH 6
#define Z8_NPD_PACK_LANES 8
#define Z8_NPD_PAD_MAX 8
#define Z8_NPD_PADDED_LAG (Z8_NPD_N_LAG + 2 * Z8_NPD_PAD_MAX)
#define Z8_NPD_PACK_BYTES \
    (Z8_NPD_PACK_CH * Z8_NPD_PADDED_LAG * Z8_NPD_PACK_LANES)

/* v4.1 optional Stage-B guidance (#2 eye/head window weights, #3 temporal
 * soft prior).  One-shot: the q7 inference entry points clear `magic`. */
#define Z8_NPD_PRIOR_MAGIC 0x50323350u /* "P23P" */

typedef struct {
    uint32_t magic;            /* Z8_NPD_PRIOR_MAGIC when active; cleared by infer */
    uint8_t  win_weight_q7[16];/* #2: Q7 spatial weight (128 = 1.0x), 0 -> 128 */
    uint8_t  use_win_weight;   /* 1 = apply win_weight_q7 to Stage-B Q_eff */
    uint8_t  use_temp_prior;   /* #3: 1 = apply soft triangular prior to G0 */
    uint8_t  temp_lag_idx;     /* predicted lag center in [0..64] */
    uint8_t  temp_strength;    /* peak bonus on G0 [0..40], default 24 */
    uint8_t  temp_halfwidth;   /* triangular half-width in lags, default 6 */
    uint8_t  temp_bypassed;    /* set to 1 if unanimous-peak override skipped prior */
    uint8_t  pad[2];
} z8_npd_prior_t;
_Static_assert(sizeof(z8_npd_prior_t) == 28u, "npd prior layout");

typedef struct z8_npd_workspace {
    uint8_t q7[16][4][65];
    z8_npd_frame_out_t out;
    union {
        struct {
            uint8_t a[Z8_NPD_PACK_BYTES];
            uint8_t b[Z8_NPD_PACK_BYTES];
        } neon;
        struct {
            int32_t x[4 * 65];
            int32_t a1[6 * 65];
            int32_t a2[6 * 65];
            int32_t a3[4 * 65];
            int32_t sc[65];
        } scalar;
        struct {
            int32_t S[16][65];
            int32_t S3[16][65];
            int32_t Q[16];
            int32_t w_i[16];
            uint8_t G[65];
            uint8_t padG[3];
            int32_t S3q[16];
        } stageb;
        struct {
            int32_t L[65];
            int32_t R[65];
        } norm;
    } scratch;
    uint8_t aux[1024];
    z8_npd_prior_t prior;      /* outside the scratch union: survives infer */
} z8_npd_workspace_t;

_Static_assert(sizeof(z8_npd_workspace_t) <= Z8_NPD_WS_BYTES,
               "Z8-NPDNet workspace exceeds 16 KiB CPU0 window");

void z8_npd_infer_q7_scalar(const uint8_t q7[16][4][65],
                            z8_npd_frame_out_t *out,
                            z8_npd_workspace_t *ws);
void z8_npd_infer_q7_neon(const uint8_t q7[16][4][65],
                          z8_npd_frame_out_t *out,
                          z8_npd_workspace_t *ws);

/* Convenience wrappers: raw int32 hardware curves -> q7 -> inference */
void z8_npd_infer_raw_scalar(const int32_t L[16][65], const int32_t R[16][65],
                             z8_npd_frame_out_t *out,
                             z8_npd_workspace_t *ws);
void z8_npd_infer_raw_neon(const int32_t L[16][65], const int32_t R[16][65],
                           z8_npd_frame_out_t *out,
                           z8_npd_workspace_t *ws);

/* Non-inline normalization entry point used by Hook #14 so the probe object
 * itself stays division-free (the integer /rng lives in the NEON object). */
void z8_npd_normalize_window_into(const int32_t L[65], const int32_t R[65],
                                  uint8_t q7[4][65]);

/* Exact Phase-1 0x40DF9938 integer large-defocus linearization (kept in the
 * NEON object so z8_probe_npd.c remains 100% division-free). */
int32_t z8_npd_nikon_linearize(int32_t raw_c0, uint32_t w2_4e, int32_t c_lin);

/* 05.10.00 mode==2 non-zero support-mask readout & disjoint-support guard
 * (implemented in NEON/scalar inference objects so z8_probe_npd.c stays
 * 100% division-free while eliminating zero-pad edge peak hallucinations). */
void z8_npd_apply_support_mask(const uint8_t q7[16][4][65],
                               z8_npd_frame_out_t *out);

/* ------------------------------------------------------------------ */
/* Shared exact integer helpers (static inline, single definition)     */
/* ------------------------------------------------------------------ */

/* Requantization matching Python:
 *   half = 1<<(shift-1) if shift>0 else 0
 *   v = acc + bias + half
 *   out = clip(v >> shift, 0, 255)   (arithmetic/floor for negative -> clipped 0)
 * Since negative v always clips to 0, we clamp v<=0 to 0 first and use an
 * unsigned right shift (no implementation-defined signed shift).
 */
static inline int32_t z8_npd_requant(int32_t acc, int32_t bias, uint32_t shift)
{
    int32_t half = (shift > 0u) ? (int32_t)(1u << (shift - 1u)) : 0;
    int32_t v = acc + bias + half;
    if (v <= 0) {
        return 0;
    }
    uint32_t r = ((uint32_t)v) >> shift;
    return (r > 255u) ? 255 : (int32_t)r;
}

/* floor(v / 2^shift) for signed int64, matching Python's >> floor semantics */
static inline int64_t z8_npd_floor_shift64(int64_t v, unsigned shift)
{
    if (shift == 0u) {
        return v;
    }
    if (v >= 0) {
        return v >> shift;
    }
    return -(((-v) + (((int64_t)1 << shift) - 1)) >> shift);
}

/* Integer-only SAD-curve normalization:
 *   q7 = ((v - min_nz)*127 + rng/2) / rng inside non-zero support, else 0
 *   mask = 127 where raw != 0 else 0
 * Uses int64 so 55M-scale Z 8 SAD values never overflow.
 */
static inline void z8_npd_norm_curve_dir(const int32_t *C, int rev,
                                         uint8_t q7[65], uint8_t mask[65])
{
    int64_t mn = 0, mx = 0;
    int any = 0;
    for (int i = 0; i < 65; i++) {
        q7[i] = 0;
        mask[i] = 0;
        int32_t v = C[rev ? (64 - i) : i];
        if (v != 0) {
            if (!any) {
                mn = (int64_t)v;
                mx = (int64_t)v;
                any = 1;
            } else {
                if ((int64_t)v < mn) mn = (int64_t)v;
                if ((int64_t)v > mx) mx = (int64_t)v;
            }
        }
    }
    if (!any) {
        return;
    }
    int64_t rng = mx - mn;
    if (rng < 1) {
        rng = 1;
    }
    /* One reciprocal per curve.  For rng <= 2^31-1: num <= 127.5*rng < 2^38
     * and inv = floor(2^40/rng), so num*inv < 2^47 (no overflow) and
     * num/rng - num*inv/2^40 < num/2^40 < 0.25.  The estimate is therefore
     * exact or 1 too small; one compare makes it bit-exact. */
    const uint64_t ur = (uint64_t)rng;
    const uint64_t half = ur >> 1;
    const int fast = (ur <= 0x7FFFFFFFull);
    const uint64_t inv = fast ? ((1ull << 40) / ur) : 0u;
    for (int i = 0; i < 65; i++) {
        int32_t v = C[rev ? (64 - i) : i];
        if (v != 0) {
            uint64_t num = (uint64_t)((int64_t)v - mn) * 127u + half;
            uint64_t q;
            if (fast) {
                q = (num * inv) >> 40;
                if ((q + 1u) * ur <= num) q++;
            } else {
                q = num / ur;
            }
            if (q > 127u) q = 127u;
            q7[i] = (uint8_t)q;
            mask[i] = 127;
        }
    }
}

static inline void z8_npd_norm_curve(const int32_t *C,
                                     uint8_t q7[65], uint8_t mask[65])
{
    z8_npd_norm_curve_dir(C, 0, q7, mask);
}

/* Exact normalization with no stack Rrev array: R is canonicalized in
 * reverse lag order directly into channel 1 / mask channel 3. */
static inline void z8_npd_normalize_window(const int32_t L[65],
                                           const int32_t R[65],
                                           uint8_t q7[4][65])
{
    z8_npd_norm_curve_dir(L, 0, q7[0], q7[2]);
    z8_npd_norm_curve_dir(R, 1, q7[1], q7[3]);
}

/* Empty/degenerate curve zero-signal gate:
 * if either mask channel has fewer than 3 non-zero lags, gate the window.
 */
static inline void z8_npd_compute_gate(const uint8_t q7[16][4][65],
                                       uint8_t gated[16])
{
    for (int w = 0; w < 16; w++) {
        int cL = 0, cR = 0;
        for (int i = 0; i < 65; i++) {
            if (q7[w][2][i] != 0) cL++;
            if (q7[w][3][i] != 0) cR++;
        }
        gated[w] = (uint8_t)((cL < 3 || cR < 3) ? 1 : 0);
    }
}

/* q7 (0..127) -> first-layer uint8 grid: (q7*255 + 63) / 127 */
static inline uint8_t z8_npd_q7_to_u8(uint8_t q)
{
    return (uint8_t)(((uint32_t)q * 255u + 63u) / 127u);
}

/* Local 5-tap nonnegative quadratic centroid readout -> disp_q8 */
static inline int32_t z8_npd_readout_q8(const uint8_t score[65])
{
    int i0 = 0;
    uint8_t best = score[0];
    for (int l = 1; l < 65; l++) {
        if (score[l] > best) {
            best = score[l];
            i0 = l;
        }
    }
    if (i0 < 1) i0 = 1;
    if (i0 > 63) i0 = 63;

    int idx[5];
    int vals[5];
    for (int k = 0; k < 5; k++) {
        int j = i0 + (k - 2);
        if (j < 0) j = 0;
        if (j > 64) j = 64;
        idx[k] = j;
        vals[k] = (int)score[j];
    }
    int smin = vals[0];
    for (int k = 1; k < 5; k++) {
        if (vals[k] < smin) smin = vals[k];
    }
    int64_t w2[5];
    int64_t W = 0;
    for (int k = 0; k < 5; k++) {
        int d = vals[k] - smin;
        w2[k] = (int64_t)d * (int64_t)d;
        W += w2[k];
    }
    int64_t iso;
    if (W == 0) {
        iso = (int64_t)i0 * 256;
    } else {
        int64_t num = 0;
        for (int k = 0; k < 5; k++) {
            num += w2[k] * (int64_t)idx[k] * 256;
        }
        iso = (num + (W >> 1)) / W;
    }
    return (int32_t)(2 * iso - 16384);
}

/* Support-masked 5-tap nonnegative quadratic centroid readout -> disp_q8.
 * Restricts peak selection and 5-tap weights strictly to lags where
 * (maskL[l] | maskR[l]) != 0, preventing mode==2 zero-padded edge/void peaks
 * (e.g., lag 14 = -35.8 px outside [22..42]).  Bit-identical to
 * z8_npd_readout_q8 whenever all 65 lags are non-zero. */
static inline int32_t z8_npd_readout_masked_q8(const uint8_t score[65],
                                               const uint8_t maskL[65],
                                               const uint8_t maskR[65])
{
    int i0 = -1;
    uint8_t best = 0;
    for (int l = 0; l < 65; l++) {
        if ((maskL[l] | maskR[l]) == 0u) continue;
        if (i0 < 0 || score[l] > best) {
            best = score[l];
            i0 = l;
        }
    }
    if (i0 < 0) return z8_npd_readout_q8(score);
    if (i0 < 1) i0 = 1;
    if (i0 > 63) i0 = 63;

    int idx[5];
    int vals[5];
    for (int k = 0; k < 5; k++) {
        int j = i0 + (k - 2);
        if (j < 0) j = 0;
        if (j > 64) j = 64;
        idx[k] = j;
        vals[k] = ((maskL[j] | maskR[j]) != 0u) ? (int)score[j] : 0;
    }
    int smin = vals[0];
    for (int k = 1; k < 5; k++) {
        if (vals[k] < smin) smin = vals[k];
    }
    int64_t w2[5];
    int64_t W = 0;
    for (int k = 0; k < 5; k++) {
        int d = vals[k] - smin;
        w2[k] = (int64_t)d * (int64_t)d;
        W += w2[k];
    }
    int64_t iso;
    if (W == 0) {
        iso = (int64_t)i0 * 256;
    } else {
        int64_t num = 0;
        for (int k = 0; k < 5; k++) {
            num += w2[k] * (int64_t)idx[k] * 256;
        }
        iso = (num + (W >> 1)) / W;
    }
    return (int32_t)(2 * iso - 16384);
}

static inline void z8_npd_apply_support_mask_impl(const uint8_t q7[16][4][65],
                                                  z8_npd_frame_out_t *out)
{
    for (int w = 0; w < 16; w++) {
        int l0 = 65, l1 = -1, r0 = 65, r1 = -1;
        int n_zero = 0;
        for (int l = 0; l < 65; l++) {
            uint8_t ml = q7[w][2][l];
            uint8_t mr = q7[w][3][l];
            if (ml != 0u) {
                if (l < l0) l0 = l;
                l1 = l;
            }
            if (mr != 0u) {
                if (l < r0) r0 = l;
                r1 = l;
            }
            if ((ml | mr) == 0u) n_zero++;
        }
        /* Full 65-lag curve (mode 0/4) or empty curve: nothing to mask. */
        if (n_zero == 0 || l1 < 0 || r1 < 0) continue;

        /* Severely disjoint mode==2 L/R_rev support (>7 lag gap, vs real clean
         * worst-case 4 lag gap): binocular match is physically impossible. */
        if (l0 > r1 + 7 || r0 > l1 + 7) {
            out->valid[w] = 0u;
            out->quality[w] = 0u;
            out->disp_single_q8[w] = 0;
            out->disp_fused_q8[w] = 0;
            continue;
        }

        out->disp_single_q8[w] = z8_npd_readout_masked_q8(
            out->score_single[w], q7[w][2], q7[w][3]);
        out->disp_fused_q8[w] = z8_npd_readout_masked_q8(
            out->score_fused[w], q7[w][2], q7[w][3]);
    }
}

#ifdef Z8_NPD_MODEL_V4
/* ------------------------------------------------------------------ */
/* Stage B-v4: attention (B1..B3), residual refinement, valid head     */
/* ------------------------------------------------------------------ */
#ifndef Z8_NPD_ATT_BASE
#define Z8_NPD_ATT_BASE 64
#endif

/* B1..B3.  Does NOT touch ws->scratch (only ~330 B of stack).  Writes
 * S3_att[w][l] directly into out->score_fused, G_att[65] and agr[16].
 * `prior` may be 0 (unguided).  out->quality is never modified. */
static inline void z8_npd_stage_b_v4_prepare_guided(z8_npd_frame_out_t *out,
                                                    uint8_t G_att[65],
                                                    uint8_t agr[16],
                                                    z8_npd_prior_t *prior)
{
    uint8_t G0[65];
    uint8_t gc[65];
    int32_t Q[16];
    int32_t w_i[16];
    int32_t aw[16];
    int32_t qsum = 0;
    int64_t gn = 0;

    const int guided = (prior != 0 && prior->magic == Z8_NPD_PRIOR_MAGIC);

    /* Q = Q_eff: quality, optionally reweighted by the eye/head prior (#2). */
    for (int w = 0; w < 16; w++) {
        Q[w] = (int32_t)out->quality[w];
        if (guided && prior->use_win_weight != 0u) {
            int32_t wt = (prior->win_weight_q7[w] != 0u)
                             ? (int32_t)prior->win_weight_q7[w] : 128;
            int32_t qe = (Q[w] * wt + 64) >> 7;
            Q[w] = (qe > 255) ? 255 : qe;
        }
        qsum += Q[w];
    }

    /* B1 */
    {
        int32_t inv_q = (65536 + (qsum >> 1)) / ((qsum > 0) ? qsum : 1);
        for (int w = 0; w < 16; w++) {
            w_i[w] = Q[w] * inv_q;
        }
        for (int l = 0; l < 65; l++) {
            int64_t sum = 0;
            for (int w = 0; w < 16; w++) {
                sum += (int64_t)w_i[w] * (int64_t)out->score_single[w][l];
            }
            int64_t g = (sum + 32768) >> 16;
            if (g < 0) g = 0;
            if (g > 255) g = 255;
            G0[l] = (uint8_t)g;
        }
    }

    /* #3: soft triangular temporal prior on G0, with a unanimous-peak
     * override so a real target switch is never held back. */
    if (guided && prior->use_temp_prior != 0u && prior->temp_strength > 0u &&
        prior->temp_halfwidth > 0u && prior->temp_lag_idx < 65u) {
        const int32_t center = (int32_t)prior->temp_lag_idx;
        const int32_t hw = (int32_t)prior->temp_halfwidth;
        int32_t max_g0 = 0, arg_g0 = 0, local_max = 0;
        for (int l = 0; l < 65; l++) {
            int32_t g = (int32_t)G0[l];
            if (g > max_g0) {
                max_g0 = g;
                arg_g0 = l;
            }
            if (l >= center - 2 && l <= center + 2 && g > local_max) {
                local_max = g;
            }
        }
        const int32_t dist = (arg_g0 > center) ? (arg_g0 - center)
                                               : (center - arg_g0);
        if (max_g0 >= 140 && dist > hw + 2 &&
            local_max <= Z8_NPD_ATT_BASE + 24 &&
            (max_g0 - local_max) >= 64) {
            prior->temp_bypassed = 1u;
        } else {
            const int32_t l0 = (center - hw > 0) ? (center - hw) : 0;
            const int32_t l1 = (center + hw < 64) ? (center + hw) : 64;
            prior->temp_bypassed = 0u;
            for (int32_t l = l0; l <= l1; l++) {
                int32_t d = (l > center) ? (l - center) : (center - l);
                int32_t bonus = ((int32_t)prior->temp_strength * (hw - d) +
                                 (hw >> 1)) / hw;
                int32_t v = (int32_t)G0[l] + bonus;
                G0[l] = (v > 255) ? 255 : (uint8_t)v;
            }
        }
    }

    /* B2 */
    for (int l = 0; l < 65; l++) {
        int32_t g = (int32_t)G0[l];
        int32_t c = (g > Z8_NPD_ATT_BASE) ? (g - Z8_NPD_ATT_BASE) : 0;
        gc[l] = (uint8_t)c;
        gn += (int64_t)c * (int64_t)c;
    }
    for (int w = 0; w < 16; w++) {
        int64_t dot = 0, sn = 0;
        const uint8_t *s = out->score_single[w];
        for (int l = 0; l < 65; l++) {
            int32_t sv = (int32_t)s[l];
            int32_t sc = (sv > Z8_NPD_ATT_BASE) ? (sv - Z8_NPD_ATT_BASE) : 0;
            dot += (int64_t)sc * (int64_t)gc[l];
            sn += (int64_t)sc * (int64_t)sc;
        }
        int64_t denom = sn * gn;
        int64_t a;
        if (denom > 0) {
            a = (255ll * dot * dot + (denom >> 1)) / denom;
            if (a < 0) a = 0;
            if (a > 255) a = 255;
        } else {
            a = (out->quality[w] >= 32u) ? 128 : 0;
        }
        agr[w] = (uint8_t)a;
    }

    /* B3 */
    int32_t asum = 0;
    for (int w = 0; w < 16; w++) {
        aw[w] = (Q[w] * (int32_t)agr[w] + 128) >> 8;
        asum += aw[w];
    }
    if (asum == 0) {
        for (int l = 0; l < 65; l++) {
            G_att[l] = G0[l];
        }
    } else {
        int32_t inv_a = (65536 + (asum >> 1)) / asum;
        for (int w = 0; w < 16; w++) {
            w_i[w] = aw[w] * inv_a;
        }
        for (int l = 0; l < 65; l++) {
            int64_t sum = 0;
            for (int w = 0; w < 16; w++) {
                sum += (int64_t)w_i[w] * (int64_t)out->score_single[w][l];
            }
            int64_t g = (sum + 32768) >> 16;
            if (g < 0) g = 0;
            if (g > 255) g = 255;
            G_att[l] = (uint8_t)g;
        }
    }

    /* S3_att: aw-weighted zero-padded 3x3 consensus -> out->score_fused */
    for (int r = 0; r < 4; r++) {
        const int r0 = (r > 0) ? r - 1 : 0;
        const int r1 = (r < 3) ? r + 1 : 3;
        for (int c = 0; c < 4; c++) {
            const int c0 = (c > 0) ? c - 1 : 0;
            const int c1 = (c < 3) ? c + 1 : 3;
            const int w = r * 4 + c;
            int32_t nsum = 0;
            for (int rr = r0; rr <= r1; rr++) {
                for (int cc = c0; cc <= c1; cc++) {
                    nsum += aw[rr * 4 + cc];
                }
            }
            if (nsum == 0) {
                for (int l = 0; l < 65; l++) {
                    out->score_fused[w][l] = G_att[l];
                }
                continue;
            }
            int64_t inv_n = (65536 + (nsum >> 1)) / nsum;
            for (int l = 0; l < 65; l++) {
                int64_t num = 0;
                for (int rr = r0; rr <= r1; rr++) {
                    for (int cc = c0; cc <= c1; cc++) {
                        const int nw = rr * 4 + cc;
                        num += (int64_t)aw[nw] *
                               (int64_t)out->score_single[nw][l];
                    }
                }
                int64_t val = (num * inv_n + 32768) >> 16;
                if (val < 0) val = 0;
                if (val > 255) val = 255;
                out->score_fused[w][l] = (uint8_t)val;
            }
        }
    }
}

static inline void z8_npd_stage_b_v4_prepare(z8_npd_frame_out_t *out,
                                             uint8_t G_att[65],
                                             uint8_t agr[16])
{
    z8_npd_stage_b_v4_prepare_guided(out, G_att, agr, 0);
}

/* On entry score_fused_w[l] holds R_u8[l]; on exit the fused score. */
static inline void z8_npd_stage_b_v4_apply_residual(
    uint8_t score_fused_w[65], const uint8_t score_single_w[65],
    uint8_t quality_w)
{
    int32_t gate = (Z8_NPD_V4_Q_GATE_THRESH - (int32_t)quality_w) * 2;
    if (gate < 0) gate = 0;
    if (gate > 255) gate = 255;
    for (int l = 0; l < 65; l++) {
        int64_t delta = z8_npd_floor_shift64(
            (int64_t)gate * 2ll * ((int64_t)score_fused_w[l] - 128ll) + 128ll,
            8u);
        int64_t val = (int64_t)score_single_w[l] + delta;
        if (val < 0) val = 0;
        if (val > 255) val = 255;
        score_fused_w[l] = (uint8_t)val;
    }
}

/* valid head (5 inputs) + integer readouts, after score_fused is final. */
static inline void z8_npd_stage_b_v4_finish(z8_npd_frame_out_t *out,
                                            const uint8_t gated[16],
                                            const uint8_t agr[16])
{
    int32_t Q[16];
    int32_t S3q[16];
    int32_t qsum = 0;
    for (int w = 0; w < 16; w++) {
        Q[w] = (int32_t)out->quality[w];
        qsum += Q[w];
    }
    for (int r = 0; r < 4; r++) {
        const int r0 = (r > 0) ? r - 1 : 0;
        const int r1 = (r < 3) ? r + 1 : 3;
        for (int c = 0; c < 4; c++) {
            const int c0 = (c > 0) ? c - 1 : 0;
            const int c1 = (c < 3) ? c + 1 : 3;
            int32_t s = 0;
            for (int rr = r0; rr <= r1; rr++) {
                for (int cc = c0; cc <= c1; cc++) {
                    s += Q[rr * 4 + cc];
                }
            }
            S3q[r * 4 + c] = s;
        }
    }
    const int32_t f3 = (qsum + 8) / 16;
    for (int w = 0; w < 16; w++) {
        int arg_s = 0, arg_f = 0;
        uint8_t best_s = out->score_single[w][0];
        uint8_t best_f = out->score_fused[w][0];
        for (int l = 1; l < 65; l++) {
            if (out->score_single[w][l] > best_s) {
                best_s = out->score_single[w][l];
                arg_s = l;
            }
            if (out->score_fused[w][l] > best_f) {
                best_f = out->score_fused[w][l];
                arg_f = l;
            }
        }
        int32_t delta = (arg_s > arg_f ? (arg_s - arg_f) : (arg_f - arg_s)) * 4;
        if (delta > 255) delta = 255;
        int32_t f[5];
        f[0] = Q[w];
        f[1] = (S3q[w] + 4) / 9;
        f[2] = delta;
        f[3] = f3;
        f[4] = (int32_t)agr[w];
        int32_t acc = 0;
        for (int j = 0; j < 5; j++) {
            acc += f[j] * (int32_t)z8_valid_w[j];
        }
        int32_t vv = z8_npd_requant(acc, z8_valid_b[0],
                                    (uint32_t)z8_valid_s[0]);
        if (gated[w]) {
            vv = 0;
        }
        out->valid[w] = (uint8_t)vv;
        out->disp_single_q8[w] = z8_npd_readout_q8(out->score_single[w]);
        out->disp_fused_q8[w] = z8_npd_readout_q8(out->score_fused[w]);
    }
}

#else /* !Z8_NPD_MODEL_V4 */

/* Stage B: quality-weighted global consensus + 3x3 spatial fusion + valid
 * head + integer readout.  Inputs out->score_single and out->quality must
 * already have gated windows zeroed (quality=0, score_single=0).
 */
static inline void z8_npd_stage_b(z8_npd_frame_out_t *out,
                                  const uint8_t gated[16],
                                  z8_npd_workspace_t *ws)
{
    int32_t (*S)[65] = ws->scratch.stageb.S;
    int32_t (*S3)[65] = ws->scratch.stageb.S3;
    int32_t *Q = ws->scratch.stageb.Q;
    int32_t *w_i = ws->scratch.stageb.w_i;
    uint8_t *G = ws->scratch.stageb.G;
    int32_t *S3q = ws->scratch.stageb.S3q;
    int32_t qsum = 0;
    for (int w = 0; w < 16; w++) {
        Q[w] = (int32_t)out->quality[w];
        qsum += Q[w];
        for (int l = 0; l < 65; l++) {
            S[w][l] = (int32_t)out->score_single[w][l];
        }
    }

    /* quality-weighted global consensus G[65] */
    int32_t inv_q = (65536 + (qsum >> 1)) / ((qsum > 0) ? qsum : 1);
    for (int w = 0; w < 16; w++) {
        w_i[w] = Q[w] * inv_q;
    }
    for (int l = 0; l < 65; l++) {
        int64_t sum = 0;
        for (int w = 0; w < 16; w++) {
            sum += (int64_t)w_i[w] * (int64_t)S[w][l];
        }
        int64_t gg = (sum + 32768) >> 16;
        if (gg < 0) gg = 0;
        if (gg > 255) gg = 255;
        G[l] = (uint8_t)gg;
    }

    /* zero-padded 3x3 spatial sum over the 4x4 score map */
    for (int r = 0; r < 4; r++) {
        const int r0 = (r > 0) ? r - 1 : 0;
        const int r1 = (r < 3) ? r + 1 : 3;
        for (int c = 0; c < 4; c++) {
            const int c0 = (c > 0) ? c - 1 : 0;
            const int c1 = (c < 3) ? c + 1 : 3;
            int32_t *dst = S3[r * 4 + c];
            for (int l = 0; l < 65; l++) {
                dst[l] = 0;
            }
            for (int rr = r0; rr <= r1; rr++) {
                for (int cc = c0; cc <= c1; cc++) {
                    const int32_t *src = S[rr * 4 + cc];
                    for (int l = 0; l < 65; l++) {
                        dst[l] += src[l];
                    }
                }
            }
        }
    }

    /* fused score map */
    for (int w = 0; w < 16; w++) {
        int32_t ai = (int32_t)z8_alpha_lut_q15[Q[w]];
        int32_t bi = (int32_t)z8_beta_lut_q15[Q[w]];
        for (int l = 0; l < 65; l++) {
            int32_t s = S[w][l];
            int64_t num = (int64_t)ai * ((int32_t)G[l] - s)
                        + (int64_t)bi * ((int64_t)S3[w][l] - (int64_t)9 * s);
            int64_t val = (int64_t)s + z8_npd_floor_shift64(num + 16384, 15);
            if (val < 0) val = 0;
            if (val > 255) val = 255;
            out->score_fused[w][l] = (uint8_t)val;
        }
    }

    /* valid head features from integer-defined signals */
    for (int r = 0; r < 4; r++) {
        for (int c = 0; c < 4; c++) {
            int w = r * 4 + c;
            int32_t s = 0;
            for (int dr = -1; dr <= 1; dr++) {
                int rr = r + dr;
                if (rr < 0 || rr > 3) continue;
                for (int dc = -1; dc <= 1; dc++) {
                    int cc = c + dc;
                    if (cc < 0 || cc > 3) continue;
                    s += Q[rr * 4 + cc];
                }
            }
            S3q[w] = s;
        }
    }
    int32_t f3 = (qsum + 8) / 16;
    for (int w = 0; w < 16; w++) {
        int arg_s = 0;
        int arg_f = 0;
        uint8_t best_s = out->score_single[w][0];
        uint8_t best_f = out->score_fused[w][0];
        for (int l = 1; l < 65; l++) {
            if (out->score_single[w][l] > best_s) {
                best_s = out->score_single[w][l];
                arg_s = l;
            }
            if (out->score_fused[w][l] > best_f) {
                best_f = out->score_fused[w][l];
                arg_f = l;
            }
        }
        int32_t delta = (arg_s > arg_f ? (arg_s - arg_f) : (arg_f - arg_s)) * 4;
        if (delta > 255) delta = 255;
        int32_t f[4];
        f[0] = Q[w];
        f[1] = (S3q[w] + 4) / 9;
        f[2] = delta;
        f[3] = f3;
        int32_t acc = 0;
        for (int j = 0; j < 4; j++) {
            acc += f[j] * (int32_t)z8_valid_w[j];
        }
        int32_t vv = z8_npd_requant(acc, z8_valid_b[0],
                                    (uint32_t)z8_valid_s[0]);
        if (gated[w]) {
            vv = 0;
        }
        out->valid[w] = (uint8_t)vv;
        out->disp_single_q8[w] = z8_npd_readout_q8(out->score_single[w]);
        out->disp_fused_q8[w] = z8_npd_readout_q8(out->score_fused[w]);
    }
    (void)ws; /* ws is used through S/S3 aliases above */
}

#endif /* Z8_NPD_MODEL_V4 */

#endif /* Z8_NPD_INFER_H */
