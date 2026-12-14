/* Z8-NPDNet-v1 ARM64 NEON Batch-8 (2 x 8 = 16 windows) integer inference.
 * 04.85.00 workspace edition:
 *   - packed Batch-8 ping-pong activations live in z8_npd_workspace_t
 *     (two [6,65,8] uint8 buffers = 6,240 B; uint8 is exact for 0..255
 *     post-requant values and is widened to int16x8 before vmlal_s16);
 *   - Stage B S/S3 scratch lives in the same workspace union;
 *   - stack frames stay well below 1 KiB;
 *   - ZERO floating-point instructions anywhere (integer NEON only).
 * Layout: packed [C, 65, 8] activations, 8 windows in parallel per vector
 * lane; 16 windows are processed in two Batch-8 passes, followed by exact
 * shared integer Stage B / readout helpers.
 */
#include "z8_npd_infer.h"

/* Non-inline normalization entry point for Hook #14 (keeps the probe object
 * division-free while sharing the exact same integer math). */
void z8_npd_normalize_window_into(const int32_t L[65], const int32_t R[65],
                                  uint8_t q7[4][65])
{
    z8_npd_normalize_window(L, R, q7);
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

/* Generic integer Conv1d over packed [cin, 65, 8] uint8 -> [cout, 65, 8]
 * uint8.  weights[(co*cin + ci)*k + tap], zero padding, dilation, per-out
 * channel power-of-two shift requantization.  All arithmetic is integer and
 * matches z8_npd_requant / scalar kernel bit-for-bit.
 */
static void z8_neon_conv(const uint8_t *in, int cin,
                         uint8_t *out, int cout,
                         const int8_t *w, const int32_t *bias,
                         const uint8_t *shift,
                         int k, int pad, int dilation)
{
    for (int co = 0; co < cout; co++) {
        int32_t b = bias[co];
        uint32_t sh = (uint32_t)shift[co];
        int32_t half = (sh > 0u) ? (int32_t)(1u << (sh - 1u)) : 0;
        int32_t add = b + half;
        int32x4_t vadd = vdupq_n_s32(add);
        int32x4_t vzero = vdupq_n_s32(0);
        int32x4_t vmax = vdupq_n_s32(255);
        uint32_t shx = (sh > 31u) ? 31u : sh;
        int32x4_t vshift = vld1q_s32(npd_vshift_tab[shx]);
        uint8_t *ob = out + co * 65 * 8;
        for (int l = 0; l < 65; l++) {
            int32x4_t acc0 = vadd;
            int32x4_t acc1 = vadd;
            for (int ci = 0; ci < cin; ci++) {
                const uint8_t *ib = in + ci * 65 * 8;
                const int8_t *wb = w + (co * cin + ci) * k;
                for (int tap = 0; tap < k; tap++) {
                    int src = l - pad + tap * dilation;
                    int16x8_t a;
                    if (src >= 0 && src < 65) {
                        uint8x8_t u8 = vld1_u8(ib + src * 8);
                        a = vreinterpretq_s16_u16(vmovl_u8(u8));
                    } else {
                        a = vdupq_n_s16(0);
                    }
                    int16_t wv = (int16_t)wb[tap];
                    int16x4_t vw = vdup_n_s16(wv);
                    acc0 = vmlal_s16(acc0, vget_low_s16(a), vw);
                    acc1 = vmlal_s16(acc1, vget_high_s16(a), vw);
                }
            }
            /* Clamp negative accumulators to 0 before shift (equivalent to
             * floor-shift then clamp to 0 for every v). */
            acc0 = vmaxq_s32(acc0, vzero);
            acc1 = vmaxq_s32(acc1, vzero);
            acc0 = vshlq_s32(acc0, vshift);
            acc1 = vshlq_s32(acc1, vshift);
            acc0 = vminq_s32(acc0, vmax);
            acc1 = vminq_s32(acc1, vmax);
            uint16x8_t r16 = vreinterpretq_u16_s16(
                vcombine_s16(vmovn_s32(acc0), vmovn_s32(acc1)));
            uint8x8_t r8 = vmovn_u16(r16);
            vst1_u8(ob + l * 8, r8);
        }
    }
}

void z8_npd_infer_q7_neon(const uint8_t q7[16][4][65],
                          z8_npd_frame_out_t *out,
                          z8_npd_workspace_t *ws)
{
    uint8_t gated[16];
    z8_npd_compute_gate(q7, gated);

    uint8_t *bufA = ws->scratch.neon.a;
    uint8_t *bufB = ws->scratch.neon.b;
    /* The score output reuses bufA after conv3 has consumed it. */
    uint8_t *score8 = bufA;

    for (int b = 0; b < 2; b++) {
        int base = b * 8;
        /* q7 -> u8 exact integer conversion, packed [ch, lag, lane=window] */
        for (int ch = 0; ch < 4; ch++) {
            for (int l = 0; l < 65; l++) {
                uint8_t *dst = bufA + (ch * 65 + l) * 8;
                for (int j = 0; j < 8; j++) {
                    dst[j] = z8_npd_q7_to_u8(q7[base + j][ch][l]);
                }
            }
        }
        /* Stage A: conv1 (A->B), conv2 (B->A), conv3 (A->B),
         * score (B->A reused as score8). */
        z8_neon_conv(bufA, Z8_CONV1_IN, bufB, Z8_CONV1_OUT,
                     z8_conv1_w, z8_conv1_b, z8_conv1_s,
                     Z8_CONV1_K, Z8_CONV1_PAD, Z8_CONV1_DIL);
        z8_neon_conv(bufB, Z8_CONV2_IN, bufA, Z8_CONV2_OUT,
                     z8_conv2_w, z8_conv2_b, z8_conv2_s,
                     Z8_CONV2_K, Z8_CONV2_PAD, Z8_CONV2_DIL);
        z8_neon_conv(bufA, Z8_CONV3_IN, bufB, Z8_CONV3_OUT,
                     z8_conv3_w, z8_conv3_b, z8_conv3_s,
                     Z8_CONV3_K, Z8_CONV3_PAD, Z8_CONV3_DIL);
        z8_neon_conv(bufB, Z8_SCORE_IN, score8, Z8_SCORE_OUT,
                     z8_score_w, z8_score_b, z8_score_s,
                     Z8_SCORE_K, Z8_SCORE_PAD, Z8_SCORE_DIL);

        /* score_single output transpose [lag][8] -> [16][65] */
        for (int l = 0; l < 65; l++) {
            for (int j = 0; j < 8; j++) {
                out->score_single[base + j][l] = score8[l * 8 + j];
            }
        }

        /* quality head: integer channel means over 65 lags, then Linear(4->1) */
        for (int j = 0; j < 8; j++) {
            int32_t means[4];
            for (int c = 0; c < 4; c++) {
                const uint8_t *fb = bufB + c * 65 * 8;
                int32_t sum = 0;
                for (int l = 0; l < 65; l++) {
                    sum += (int32_t)fb[l * 8 + j];
                }
                means[c] = (sum + 32) / 65;
            }
            int32_t acc = 0;
            for (int c = 0; c < 4; c++) {
                acc += means[c] * (int32_t)z8_qual_w[c];
            }
            int32_t q = z8_npd_requant(acc, z8_qual_b[0],
                                       (uint32_t)z8_qual_s[0]);
            out->quality[base + j] = (uint8_t)q;
        }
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

    /* Stage B 4x4 spatial fusion + valid head + local 5-tap readout */
    z8_npd_stage_b(out, gated, ws);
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

#endif
