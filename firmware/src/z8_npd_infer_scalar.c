/* Z8-NPDNet-v1 bit-exact integer scalar C inference kernel (no float).
 * Matches Python exact-integer reference and ARM64 NEON Batch-8 kernel.
 * 04.85.00: all large buffers live in the caller-provided workspace so the
 * scalar path stack frame stays tiny too.
 */
#include "z8_npd_infer.h"

/* Generic integer 1D convolution, layout in[ci][65], out[co][65],
 * weight[(co*cin + ci)*k + tap], zero padding, dilation, per-out-channel
 * power-of-two right-shift requantization.  No division inside convs.
 */
static void z8_scalar_conv(const int32_t *in, int cin,
                           int32_t *out, int cout,
                           const int8_t *w, const int32_t *bias,
                           const uint8_t *shift,
                           int k, int pad, int dilation)
{
    for (int co = 0; co < cout; co++) {
        int32_t b = bias[co];
        uint32_t sh = (uint32_t)shift[co];
        for (int l = 0; l < 65; l++) {
            int32_t acc = 0;
            for (int ci = 0; ci < cin; ci++) {
                const int32_t *ib = in + ci * 65;
                const int8_t *wb = w + (co * cin + ci) * k;
                for (int tap = 0; tap < k; tap++) {
                    int src = l - pad + tap * dilation;
                    if (src >= 0 && src < 65) {
                        acc += ib[src] * (int32_t)wb[tap];
                    }
                }
            }
            out[co * 65 + l] = z8_npd_requant(acc, b, sh);
        }
    }
}

void z8_npd_infer_q7_scalar(const uint8_t q7[16][4][65],
                            z8_npd_frame_out_t *out,
                            z8_npd_workspace_t *ws)
{
    uint8_t gated[16];
    z8_npd_compute_gate(q7, gated);

    int32_t *x = ws->scratch.scalar.x;
    int32_t *a1 = ws->scratch.scalar.a1;
    int32_t *a2 = ws->scratch.scalar.a2;
    int32_t *a3 = ws->scratch.scalar.a3;
    int32_t *sc = ws->scratch.scalar.sc;

    for (int w = 0; w < 16; w++) {
        /* q7 -> first-layer u8 grid (exact integer conversion) */
        for (int ch = 0; ch < 4; ch++) {
            for (int l = 0; l < 65; l++) {
                x[ch * 65 + l] = (int32_t)z8_npd_q7_to_u8(q7[w][ch][l]);
            }
        }
        /* Stage A: Conv1d layers */
        z8_scalar_conv(x, Z8_CONV1_IN, a1, Z8_CONV1_OUT,
                       z8_conv1_w, z8_conv1_b, z8_conv1_s,
                       Z8_CONV1_K, Z8_CONV1_PAD, Z8_CONV1_DIL);
        z8_scalar_conv(a1, Z8_CONV2_IN, a2, Z8_CONV2_OUT,
                       z8_conv2_w, z8_conv2_b, z8_conv2_s,
                       Z8_CONV2_K, Z8_CONV2_PAD, Z8_CONV2_DIL);
        z8_scalar_conv(a2, Z8_CONV3_IN, a3, Z8_CONV3_OUT,
                       z8_conv3_w, z8_conv3_b, z8_conv3_s,
                       Z8_CONV3_K, Z8_CONV3_PAD, Z8_CONV3_DIL);
        /* score head Conv1d(4->1,k=1) */
        z8_scalar_conv(a3, Z8_SCORE_IN, sc, Z8_SCORE_OUT,
                       z8_score_w, z8_score_b, z8_score_s,
                       Z8_SCORE_K, Z8_SCORE_PAD, Z8_SCORE_DIL);
        for (int l = 0; l < 65; l++) {
            out->score_single[w][l] = (uint8_t)sc[l];
        }

        /* quality head: integer channel means -> Linear(4->1) */
        int32_t means[4];
        for (int c = 0; c < 4; c++) {
            int32_t sum = 0;
            for (int l = 0; l < 65; l++) {
                sum += a3[c * 65 + l];
            }
            means[c] = (sum + 32) / 65;
        }
        int32_t acc = 0;
        for (int c = 0; c < 4; c++) {
            acc += means[c] * (int32_t)z8_qual_w[c];
        }
        out->quality[w] = (uint8_t)z8_npd_requant(
            acc, z8_qual_b[0], (uint32_t)z8_qual_s[0]);

        /* empty/degenerate curve zero-signal gate BEFORE Stage B */
        if (gated[w]) {
            out->quality[w] = 0;
            for (int l = 0; l < 65; l++) {
                out->score_single[w][l] = 0;
            }
        }
    }

#ifdef Z8_NPD_MODEL_V4
    {
        /* Stage B-v4: attention B1..B3 -> fuse1 -> fuse2 -> residual */
        uint8_t G_att[65];
        uint8_t agr[16];
        z8_npd_stage_b_v4_prepare_guided(out, G_att, agr,
            (ws->prior.magic == Z8_NPD_PRIOR_MAGIC) ? &ws->prior : 0);
        for (int w = 0; w < 16; w++) {
            for (int l = 0; l < 65; l++) {
                x[0 * 65 + l] = (int32_t)out->score_single[w][l];
                x[1 * 65 + l] = (int32_t)G_att[l];
                x[2 * 65 + l] = (int32_t)out->score_fused[w][l]; /* S3_att */
                x[3 * 65 + l] = (int32_t)agr[w];
            }
            z8_scalar_conv(x, Z8_FUSE1_IN, a1, Z8_FUSE1_OUT,
                           z8_fuse1_w, z8_fuse1_b, z8_fuse1_s,
                           Z8_FUSE1_K, Z8_FUSE1_PAD, Z8_FUSE1_DIL);
            z8_scalar_conv(a1, Z8_FUSE2_IN, sc, Z8_FUSE2_OUT,
                           z8_fuse2_w, z8_fuse2_b, z8_fuse2_s,
                           Z8_FUSE2_K, Z8_FUSE2_PAD, Z8_FUSE2_DIL);
            for (int l = 0; l < 65; l++) {
                out->score_fused[w][l] = (uint8_t)sc[l];
            }
            z8_npd_stage_b_v4_apply_residual(out->score_fused[w],
                                             out->score_single[w],
                                             out->quality[w]);
        }
        z8_npd_stage_b_v4_finish(out, gated, agr);
    }
#else
    /* Stage B (4x4 spatial fusion + valid head) + integer readout */
    z8_npd_stage_b(out, gated, ws);
#endif
    ws->prior.magic = 0u; /* one-shot; temp_bypassed stays readable */
}

void z8_npd_infer_raw_scalar(const int32_t L[16][65],
                             const int32_t R[16][65],
                             z8_npd_frame_out_t *out,
                             z8_npd_workspace_t *ws)
{
    for (int w = 0; w < 16; w++) {
        z8_npd_normalize_window(L[w], R[w], ws->q7[w]);
    }
    z8_npd_infer_q7_scalar(ws->q7, out, ws);
}

/* Provide z8_npd_apply_support_mask when scalar is linked without neon. */
#if !defined(__aarch64__) && !defined(Z8_NPD_LINK_WITH_NEON)
__attribute__((weak))
void z8_npd_apply_support_mask(const uint8_t q7[16][4][65],
                               z8_npd_frame_out_t *out)
{
    z8_npd_apply_support_mask_impl(q7, out);
}
#endif
