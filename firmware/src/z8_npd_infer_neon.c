/* Z8-NPDNet-v1 ARM64 NEON Batch-8 (2 x 8 = 16 windows) integer inference.
 * 04.85.00 workspace edition:
 *   - packed Batch-8 ping-pong activations live in z8_npd_workspace_t
 *     (two [6,81,8] uint8 buffers = 7,776 B; uint8 is exact for 0..255
 *     post-requant values and is widened to int16x8 before vmlal_s16);
 *   - Stage B S/S3 scratch lives in the same workspace union;
 *   - stack frames stay well below 1 KiB;
 *   - ZERO floating-point instructions anywhere (integer NEON only).
 * Layout: packed [C, 8+65+8, 8] activations (8 zero guard lags per side, so
 * the convolutions need no boundary branches), 8 windows in parallel per
 * vector lane; 16 windows are processed in two Batch-8 passes, followed by
 * exact shared integer Stage B / readout helpers.
 */
#include "z8_npd_infer.h"

/* Non-inline normalization entry point for Hook #14 (keeps the probe object
 * division-free while sharing the exact same integer math). */
void z8_npd_normalize_window_into(const int32_t L[65], const int32_t R[65],
                                  uint8_t q7[4][65])
{
    z8_npd_normalize_window(L, R, q7);
}

int32_t z8_npd_nikon_linearize(int32_t raw_c0, uint32_t w2_4e, int32_t c_lin)
{
    uint32_t w2, w9;
    int32_t denom32;
    int64_t abs_w, corr, d2;

    if (raw_c0 == 0 || (w2_4e & 0xFFFFu) == 0u || c_lin == 0) return raw_c0;
    w2 = w2_4e & 0xFFFFu;
    w9 = (w2 + (w2 << 2)) >> 1;
    w9 = (uint32_t)(((uint64_t)w9 * 0x24924925ull) >> 32);
    denom32 = (int32_t)((uint32_t)c_lin * w9);
    if (denom32 == 0) return raw_c0;
    abs_w = (raw_c0 < 0) ? -(int64_t)raw_c0 : (int64_t)raw_c0;
    corr = (abs_w << 8) / (int64_t)denom32;
    d2 = (int64_t)(int32_t)(256 + (int32_t)corr);
    if (d2 == 0) return raw_c0;
    return (int32_t)(((int64_t)raw_c0 * 256ll) / d2);
}

#if defined(__aarch64__)
#include <arm_neon.h>

/* Precomputed negative shift vectors so requantization never asks GCC to
 * synthesize a vector constant from a GPR (which emitted an FP fmov). */
static const int32_t npd_vshift_tab[32][4] = {
    {  0,   0,   0,   0}, { -1,  -1,  -1,  -1},
    { -2,  -2,  -2,  -2}, { -3,  -3,  -3,  -3},
    { -4,  -4,  -4,  -4}, { -5,  -5,  -5,  -5},
    { -6,  -6,  -6,  -6}, { -7,  -7,  -7,  -7},
    { -8,  -8,  -8,  -8}, { -9,  -9,  -9,  -9},
    {-10, -10, -10, -10}, {-11, -11, -11, -11},
    {-12, -12, -12, -12}, {-13, -13, -13, -13},
    {-14, -14, -14, -14}, {-15, -15, -15, -15},
    {-16, -16, -16, -16}, {-17, -17, -17, -17},
    {-18, -18, -18, -18}, {-19, -19, -19, -19},
    {-20, -20, -20, -20}, {-21, -21, -21, -21},
    {-22, -22, -22, -22}, {-23, -23, -23, -23},
    {-24, -24, -24, -24}, {-25, -25, -25, -25},
    {-26, -26, -26, -26}, {-27, -27, -27, -27},
    {-28, -28, -28, -28}, {-29, -29, -29, -29},
    {-30, -30, -30, -30}, {-31, -31, -31, -31},
};

/* The conv kernels below assume exactly these shapes. */
_Static_assert(Z8_CONV1_IN == 4 && Z8_CONV1_OUT == 6 && Z8_CONV1_K == 7 &&
               Z8_CONV1_PAD == 3 && Z8_CONV1_DIL == 1, "conv1 shape");
_Static_assert(Z8_CONV2_IN == 6 && Z8_CONV2_OUT == 6 && Z8_CONV2_K == 7 &&
               Z8_CONV2_PAD == 6 && Z8_CONV2_DIL == 2, "conv2 shape");
_Static_assert(Z8_CONV3_IN == 6 && Z8_CONV3_OUT == 4 && Z8_CONV3_K == 5 &&
               Z8_CONV3_PAD == 8 && Z8_CONV3_DIL == 4, "conv3 shape");
_Static_assert(Z8_SCORE_IN == 4 && Z8_SCORE_OUT == 1 && Z8_SCORE_K == 1 &&
               Z8_SCORE_PAD == 0, "score shape");

#ifdef Z8_NPD_MODEL_V4
_Static_assert(Z8_FUSE1_IN == 4 && Z8_FUSE1_OUT == 6 && Z8_FUSE1_K == 5 &&
               Z8_FUSE1_PAD == 2 && Z8_FUSE1_DIL == 1, "fuse1 shape");
_Static_assert(Z8_FUSE2_IN == 6 && Z8_FUSE2_OUT == 1 && Z8_FUSE2_K == 3 &&
               Z8_FUSE2_PAD == 1 && Z8_FUSE2_DIL == 1, "fuse2 shape");
#endif

#define NPD_CH_BYTES (Z8_NPD_PADDED_LAG * Z8_NPD_PACK_LANES)
#define NPD_DATA_OFF (Z8_NPD_PAD_MAX * Z8_NPD_PACK_LANES)
#define NPD_INLINE static inline __attribute__((always_inline))

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize ("O3")
#endif

/* Up to 8 int8 taps -> int16x8 lanes, without reading past the weight array
 * or triggering GCC's GPR->FP `fmov d0, xN` synthesis. */
NPD_INLINE int16x8_t npd_load_w(const int8_t *w, int k)
{
    int8_t tmp[8] = {0};
    for (int i = 0; i < k; i++) {
        tmp[i] = w[i];
    }
    __asm__ volatile("" : "+m"(tmp));
    return vmovl_s8(vld1_s8(tmp));
}

/* bias + rounding half */
NPD_INLINE int32x4_t npd_bias_vec(int32_t bias, uint32_t sh)
{
    int32_t half = (sh > 0u) ? (int32_t)(1u << (sh - 1u)) : 0;
    return vdupq_n_s32(bias + half);
}

/* floor shift, then saturate to 0..255: identical to z8_npd_requant */
NPD_INLINE uint8x8_t npd_requant_vec(int32x4_t lo, int32x4_t hi,
                                     int32x4_t vshift)
{
    uint16x4_t a = vqmovun_s32(vshlq_s32(lo, vshift));
    uint16x4_t b = vqmovun_s32(vshlq_s32(hi, vshift));
    return vqmovn_u16(vcombine_u16(a, b));
}

/* The lane index must be a literal, hence macros instead of a tap loop.
 * cin, k, nco are compile-time constants, so dead terms vanish. */
#define NPD_MAC(co, ci, t)                                                  \
    if ((co) < nco) {                                                       \
        lo[co] = vmlal_laneq_s16(lo[co], vget_low_s16(a), vw[co][ci], t);   \
        hi[co] = vmlal_high_laneq_s16(hi[co], a, vw[co][ci], t);            \
    }
#define NPD_TAP(ci, t)                                                      \
    if ((ci) < cin && (t) < k) {                                            \
        int16x8_t a = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(              \
            p + (ci) * NPD_CH_BYTES + (t) * dil * Z8_NPD_PACK_LANES)));     \
        NPD_MAC(0, ci, t)                                                   \
        NPD_MAC(1, ci, t)                                                   \
    }
#define NPD_CIN(ci)                                                         \
    NPD_TAP(ci, 0) NPD_TAP(ci, 1) NPD_TAP(ci, 2) NPD_TAP(ci, 3)             \
    NPD_TAP(ci, 4) NPD_TAP(ci, 5) NPD_TAP(ci, 6)

/* Conv1d producing nco (<= 2) output channels together: the weights stay in
 * vector registers over all 65 lags with zero register spills and each input
 * vector is loaded once per block.  cin <= 6, k <= 7, pad <= Z8_NPD_PAD_MAX. */
NPD_INLINE void npd_conv_block(const uint8_t *in, uint8_t *out,
                               const int8_t *w, const int32_t *bias,
                               const uint8_t *shift, int co0,
                               const int nco, const int cin,
                               const int k, const int pad, const int dil)
{
    int16x8_t vw[2][6];
    int32x4_t add[2], vsh[2];
#pragma GCC unroll 2
    for (int c = 0; c < nco; c++) {
        const int co = co0 + c;
        const uint32_t sh = shift[co];
#pragma GCC unroll 6
        for (int ci = 0; ci < cin; ci++) {
            vw[c][ci] = npd_load_w(w + (co * cin + ci) * k, k);
        }
        add[c] = npd_bias_vec(bias[co], sh);
        vsh[c] = vld1q_s32(npd_vshift_tab[sh & 31u]);
    }

    const uint8_t *src = in + (Z8_NPD_PAD_MAX - pad) * Z8_NPD_PACK_LANES;
    uint8_t *dst = out + co0 * NPD_CH_BYTES + NPD_DATA_OFF;
    for (int l = 0; l < 65; l++) {
        const uint8_t *p = src + l * Z8_NPD_PACK_LANES;
        int32x4_t lo[2], hi[2];
#pragma GCC unroll 2
        for (int c = 0; c < nco; c++) {
            lo[c] = add[c];
            hi[c] = add[c];
        }
        NPD_CIN(0) NPD_CIN(1) NPD_CIN(2) NPD_CIN(3) NPD_CIN(4) NPD_CIN(5)
#pragma GCC unroll 2
        for (int c = 0; c < nco; c++) {
            vst1_u8(dst + c * NPD_CH_BYTES + l * Z8_NPD_PACK_LANES,
                    npd_requant_vec(lo[c], hi[c], vsh[c]));
        }
    }
}

#undef NPD_CIN
#undef NPD_TAP
#undef NPD_MAC

/* noinline: keeps every stack frame small and separate. */
static __attribute__((noinline)) void npd_conv1(const uint8_t *in,
                                                uint8_t *out)
{
    for (int co = 0; co < Z8_CONV1_OUT; co += 2) {
        npd_conv_block(in, out, z8_conv1_w, z8_conv1_b, z8_conv1_s, co, 2,
                       Z8_CONV1_IN, Z8_CONV1_K, Z8_CONV1_PAD, Z8_CONV1_DIL);
    }
}

static __attribute__((noinline)) void npd_conv2(const uint8_t *in,
                                                uint8_t *out)
{
    for (int co = 0; co < Z8_CONV2_OUT; co += 2) {
        npd_conv_block(in, out, z8_conv2_w, z8_conv2_b, z8_conv2_s, co, 2,
                       Z8_CONV2_IN, Z8_CONV2_K, Z8_CONV2_PAD, Z8_CONV2_DIL);
    }
}

static __attribute__((noinline)) void npd_conv3(const uint8_t *in,
                                                uint8_t *out)
{
    for (int co = 0; co < Z8_CONV3_OUT; co += 2) {
        npd_conv_block(in, out, z8_conv3_w, z8_conv3_b, z8_conv3_s, co, 2,
                       Z8_CONV3_IN, Z8_CONV3_K, Z8_CONV3_PAD, Z8_CONV3_DIL);
    }
}

/* Conv1d(4->1, k=1); writes [65 lags, 8 windows] contiguously to out. */
static __attribute__((noinline)) void npd_score(const uint8_t *in,
                                                uint8_t *out)
{
    int16_t tmp[4];
    for (int ci = 0; ci < 4; ci++) {
        tmp[ci] = z8_score_w[ci];
    }
    const int16x4_t vw = vld1_s16(tmp);
    const uint32_t sh = z8_score_s[0];
    const int32x4_t add = npd_bias_vec(z8_score_b[0], sh);
    const int32x4_t vsh = vld1q_s32(npd_vshift_tab[sh & 31u]);
    in += NPD_DATA_OFF;

#define NPD_SCORE_CI(ci)                                                    \
    do {                                                                    \
        int16x8_t a = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(              \
            in + (ci) * NPD_CH_BYTES + l * Z8_NPD_PACK_LANES)));            \
        lo = vmlal_lane_s16(lo, vget_low_s16(a), vw, ci);                   \
        hi = vmlal_lane_s16(hi, vget_high_s16(a), vw, ci);                  \
    } while (0)

    for (int l = 0; l < 65; l++) {
        int32x4_t lo = add;
        int32x4_t hi = add;
        NPD_SCORE_CI(0);
        NPD_SCORE_CI(1);
        NPD_SCORE_CI(2);
        NPD_SCORE_CI(3);
        vst1_u8(out + l * Z8_NPD_PACK_LANES, npd_requant_vec(lo, hi, vsh));
    }
#undef NPD_SCORE_CI
}

NPD_INLINE void npd_transpose8x8(uint8x8_t r[8])
{
    uint16x4_t t[8];
    uint32x2_t u[8];
#pragma GCC unroll 4
    for (int i = 0; i < 8; i += 2) {
        t[i] = vreinterpret_u16_u8(vtrn1_u8(r[i], r[i + 1]));
        t[i + 1] = vreinterpret_u16_u8(vtrn2_u8(r[i], r[i + 1]));
    }
#pragma GCC unroll 2
    for (int i = 0; i < 8; i += 4) {
        u[i] = vreinterpret_u32_u16(vtrn1_u16(t[i], t[i + 2]));
        u[i + 1] = vreinterpret_u32_u16(vtrn1_u16(t[i + 1], t[i + 3]));
        u[i + 2] = vreinterpret_u32_u16(vtrn2_u16(t[i], t[i + 2]));
        u[i + 3] = vreinterpret_u32_u16(vtrn2_u16(t[i + 1], t[i + 3]));
    }
#pragma GCC unroll 4
    for (int i = 0; i < 4; i++) {
        r[i] = vreinterpret_u8_u32(vtrn1_u32(u[i], u[i + 4]));
        r[i + 4] = vreinterpret_u8_u32(vtrn2_u32(u[i], u[i + 4]));
    }
}

/* q7[8 windows][4][65] -> u8 packed [ch, lag, window], interior lags only.
 * For q7 in 0..127: (q*255 + 63)/127 == 2q + (q >> 6), so no LUT/division.
 * The last 8-lag block starts at 57 and overlaps the previous one. */
static __attribute__((noinline)) void npd_pack(const uint8_t q7[8][4][65],
                                               uint8_t *buf)
{
    for (int ch = 0; ch < 4; ch++) {
        uint8_t *dst = buf + ch * NPD_CH_BYTES + NPD_DATA_OFF;
        for (int i = 0; i < 9; i++) {
            const int l = (i < 8) ? i * 8 : 57;
            uint8x8_t r[8];
#pragma GCC unroll 8
            for (int j = 0; j < 8; j++) {
                r[j] = vld1_u8(q7[j][ch] + l);
            }
            npd_transpose8x8(r);
#pragma GCC unroll 8
            for (int n = 0; n < 8; n++) {
                uint8x8_t v = vadd_u8(vadd_u8(r[n], r[n]),
                                      vshr_n_u8(r[n], 6));
                vst1_u8(dst + (l + n) * Z8_NPD_PACK_LANES, v);
            }
        }
    }
}

/* packed [lag, window] scores -> score_single[8 windows][65] */
static __attribute__((noinline)) void npd_unpack(const uint8_t *score8,
                                                 uint8_t out[8][65])
{
    for (int i = 0; i < 9; i++) {
        const int l = (i < 8) ? i * 8 : 57;
        uint8x8_t r[8];
#pragma GCC unroll 8
        for (int n = 0; n < 8; n++) {
            r[n] = vld1_u8(score8 + (l + n) * Z8_NPD_PACK_LANES);
        }
        npd_transpose8x8(r);
#pragma GCC unroll 8
        for (int j = 0; j < 8; j++) {
            vst1_u8(out[j] + l, r[j]);
        }
    }
}

#ifdef Z8_NPD_MODEL_V4
/* src[8 windows][65] -> u8 packed [lag, window] for one channel, unscaled. */
static __attribute__((noinline)) void npd_pack_u8_ch(const uint8_t src[8][65],
                                                     uint8_t *dst_ch)
{
    for (int i = 0; i < 9; i++) {
        const int l = (i < 8) ? i * 8 : 57;
        uint8x8_t r[8];
#pragma GCC unroll 8
        for (int j = 0; j < 8; j++) {
            r[j] = vld1_u8(src[j] + l);
        }
        npd_transpose8x8(r);
#pragma GCC unroll 8
        for (int n = 0; n < 8; n++) {
            vst1_u8(dst_ch + (l + n) * Z8_NPD_PACK_LANES, r[n]);
        }
    }
}

/* J[w] = [S[w], G_att (broadcast), S3_att[w], agr[w] (broadcast)] */
static __attribute__((noinline)) void npd_pack_v4(const uint8_t S8[8][65],
                                                  const uint8_t G_att[65],
                                                  const uint8_t S3_8[8][65],
                                                  const uint8_t agr8[8],
                                                  uint8_t *buf)
{
    npd_pack_u8_ch(S8, buf + 0 * NPD_CH_BYTES + NPD_DATA_OFF);
    uint8_t *dst1 = buf + 1 * NPD_CH_BYTES + NPD_DATA_OFF;
    for (int l = 0; l < 65; l++) {
        vst1_u8(dst1 + l * Z8_NPD_PACK_LANES, vld1_dup_u8(G_att + l));
    }
    npd_pack_u8_ch(S3_8, buf + 2 * NPD_CH_BYTES + NPD_DATA_OFF);
    uint8x8_t vagr = vld1_u8(agr8);
    uint8_t *dst3 = buf + 3 * NPD_CH_BYTES + NPD_DATA_OFF;
    for (int l = 0; l < 65; l++) {
        vst1_u8(dst3 + l * Z8_NPD_PACK_LANES, vagr);
    }
}

static __attribute__((noinline)) void npd_fuse1(const uint8_t *in,
                                                uint8_t *out)
{
    for (int co = 0; co < Z8_FUSE1_OUT; co += 2) {
        npd_conv_block(in, out, z8_fuse1_w, z8_fuse1_b, z8_fuse1_s, co, 2,
                       Z8_FUSE1_IN, Z8_FUSE1_K, Z8_FUSE1_PAD, Z8_FUSE1_DIL);
    }
}

static __attribute__((noinline)) void npd_fuse2(const uint8_t *in,
                                                uint8_t *out)
{
    npd_conv_block(in, out, z8_fuse2_w, z8_fuse2_b, z8_fuse2_s, 0, 1,
                   Z8_FUSE2_IN, Z8_FUSE2_K, Z8_FUSE2_PAD, Z8_FUSE2_DIL);
}

/* noinline wrappers keep z8_npd_infer_q7_neon's own frame tiny. */
#endif /* Z8_NPD_MODEL_V4 */

/* quality head: channel sums over 65 lags for 8 windows at once (at most
 * 65*255, fits uint16), rounded mean, then Linear(4->1). */
static __attribute__((noinline)) void npd_quality(const uint8_t *feat,
                                                  uint8_t quality[8])
{
    uint16_t sums[4][8];
    for (int c = 0; c < 4; c++) {
        const uint8_t *fb = feat + c * NPD_CH_BYTES + NPD_DATA_OFF;
        uint16x8_t sum = vdupq_n_u16(0);
        for (int l = 0; l < 65; l++) {
            sum = vaddw_u8(sum, vld1_u8(fb + l * Z8_NPD_PACK_LANES));
        }
        vst1q_u16(sums[c], sum);
    }
    for (int j = 0; j < 8; j++) {
        int32_t acc = 0;
        for (int c = 0; c < 4; c++) {
            int32_t mean = (int32_t)(((uint32_t)sums[c][j] + 32u) / 65u);
            acc += mean * (int32_t)z8_qual_w[c];
        }
        quality[j] = (uint8_t)z8_npd_requant(acc, z8_qual_b[0],
                                             (uint32_t)z8_qual_s[0]);
    }
}

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif

#ifdef Z8_NPD_MODEL_V4
static __attribute__((noinline)) void npd_stage_b_v4_prepare_ni(
    z8_npd_frame_out_t *out, uint8_t G_att[65], uint8_t agr[16],
    z8_npd_prior_t *prior)
{
    z8_npd_stage_b_v4_prepare_guided(out, G_att, agr, prior);
}

static __attribute__((noinline)) void npd_stage_b_v4_finish_ni(
    z8_npd_frame_out_t *out, const uint8_t gated[16], const uint8_t agr[16])
{
    z8_npd_stage_b_v4_finish(out, gated, agr);
}
#endif /* Z8_NPD_MODEL_V4 */

void z8_npd_infer_q7_neon(const uint8_t q7[16][4][65],
                          z8_npd_frame_out_t *out,
                          z8_npd_workspace_t *ws)
{
    uint8_t gated[16];
    z8_npd_compute_gate(q7, gated);

    uint8_t *bufA = ws->scratch.neon.a;
    uint8_t *bufB = ws->scratch.neon.b;
    /* The score output reuses bufA after conv3 has consumed it. */
    uint8_t *score8 = bufA + NPD_DATA_OFF;

    /* Zero the guard lags of all 6 channels.  Nothing below writes them, so
     * once per call covers both batches.  The workspace union is dirty on
     * entry (norm / scalar / Stage B), so this is needed on every call. */
    for (int ch = 0; ch < Z8_NPD_PACK_CH; ch++) {
        const int left = ch * NPD_CH_BYTES;
        const int right = left + NPD_DATA_OFF + 65 * Z8_NPD_PACK_LANES;
        for (int i = 0; i < NPD_DATA_OFF; i += 8) {
            vst1_u8(bufA + left + i, vdup_n_u8(0));
            vst1_u8(bufA + right + i, vdup_n_u8(0));
            vst1_u8(bufB + left + i, vdup_n_u8(0));
            vst1_u8(bufB + right + i, vdup_n_u8(0));
        }
    }

    for (int b = 0; b < 2; b++) {
        int base = b * 8;
        npd_pack(q7 + base, bufA);
        /* Stage A: conv1 (A->B), conv2 (B->A), conv3 (A->B),
         * score (B->A reused as score8). */
        npd_conv1(bufA, bufB);
        npd_conv2(bufB, bufA);
        npd_conv3(bufA, bufB);
        npd_score(bufB, score8);
        npd_unpack(score8, out->score_single + base);
        npd_quality(bufB, out->quality + base);
    }

    /* empty/degenerate zero-signal gate BEFORE Stage B fusion */
    for (int w = 0; w < 16; w++) {
        if (gated[w]) {
            out->quality[w] = 0;
            for (int l = 0; l < 65; l++) {
                out->score_single[w][l] = 0;
            }
        }
    }

#ifdef Z8_NPD_MODEL_V4
    {
        uint8_t G_att[65];
        uint8_t agr[16];
        /* B1..B3: S3_att lands in out->score_fused; bufA/bufB guards intact */
        npd_stage_b_v4_prepare_ni(out, G_att, agr,
            (ws->prior.magic == Z8_NPD_PRIOR_MAGIC) ? &ws->prior : 0);
        for (int b = 0; b < 2; b++) {
            const int base = b * 8;
            npd_pack_v4(out->score_single + base, G_att,
                        out->score_fused + base, agr + base, bufA);
            npd_fuse1(bufA, bufB);
            npd_fuse2(bufB, bufA); /* lands at bufA + NPD_DATA_OFF == score8 */
            npd_unpack(score8, out->score_fused + base); /* S3_att -> R_u8 */
            for (int j = 0; j < 8; j++) {
                z8_npd_stage_b_v4_apply_residual(out->score_fused[base + j],
                                                 out->score_single[base + j],
                                                 out->quality[base + j]);
            }
        }
        npd_stage_b_v4_finish_ni(out, gated, agr);
    }
#else
    /* Stage B 4x4 spatial fusion + valid head + local 5-tap readout */
    z8_npd_stage_b(out, gated, ws);
#endif
    ws->prior.magic = 0u; /* one-shot; temp_bypassed stays readable */
}

void z8_npd_infer_raw_neon(const int32_t L[16][65],
                           const int32_t R[16][65],
                           z8_npd_frame_out_t *out,
                           z8_npd_workspace_t *ws)
{
    for (int w = 0; w < 16; w++) {
        z8_npd_normalize_window(L[w], R[w], ws->q7[w]);
    }
    z8_npd_infer_q7_neon(ws->q7, out, ws);
}

void z8_npd_apply_support_mask(const uint8_t q7[16][4][65],
                               z8_npd_frame_out_t *out)
{
    z8_npd_apply_support_mask_impl(q7, out);
}

#else /* non-ARM64 host: provide scalar fallback symbol for linking */

void z8_npd_infer_q7_neon(const uint8_t q7[16][4][65],
                          z8_npd_frame_out_t *out,
                          z8_npd_workspace_t *ws)
{
    z8_npd_infer_q7_scalar(q7, out, ws);
}

void z8_npd_infer_raw_neon(const int32_t L[16][65],
                           const int32_t R[16][65],
                           z8_npd_frame_out_t *out,
                           z8_npd_workspace_t *ws)
{
    z8_npd_infer_raw_scalar(L, R, out, ws);
}

void z8_npd_apply_support_mask(const uint8_t q7[16][4][65],
                               z8_npd_frame_out_t *out)
{
    z8_npd_apply_support_mask_impl(q7, out);
}

#endif
