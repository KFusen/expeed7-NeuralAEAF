/*
 * Z8AI v1 freestanding integer inference engine.
 *
 * See z8ai_infer.h for the contract.  This translation unit contains no
 * writable global/static state, performs no allocation, includes no libc I/O
 * and uses integer arithmetic only.  The optional NEON dot product uses
 * integer SIMD instructions exclusively.
 */

#include "z8ai_infer.h"

#if defined(Z8AI_ENABLE_NEON) && defined(__ARM_NEON)
#include <arm_neon.h>
#define Z8AI_HAVE_NEON 1
#else
#define Z8AI_HAVE_NEON 0
#endif

/* ------------------------------------------------------------------ */
/* Little-endian payload loads and CRC32                              */
/* ------------------------------------------------------------------ */

static uint32_t z8ai_load_u32(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static int32_t z8ai_load_i32(const uint8_t *p)
{
    return (int32_t)z8ai_load_u32(p);
}

static uint32_t z8ai_crc_add(uint32_t crc, uint8_t byte)
{
    uint32_t i;
    crc ^= (uint32_t)byte;
    for (i = 0; i < 8u; ++i) {
        uint32_t mask = 0u - (crc & 1u);
        crc = (crc >> 1) ^ (0xEDB88320u & mask);
    }
    return crc;
}

static uint32_t z8ai_crc32(const uint8_t *data, size_t len)
{
    uint32_t crc = 0xFFFFFFFFu;
    size_t i;
    for (i = 0; i < len; ++i) {
        crc = z8ai_crc_add(crc, data[i]);
    }
    return crc ^ 0xFFFFFFFFu;
}

static uint32_t z8ai_crc32_i32(const int32_t *values, size_t count)
{
    uint32_t crc = 0xFFFFFFFFu;
    size_t i;
    for (i = 0; i < count; ++i) {
        uint32_t v = (uint32_t)values[i];
        crc = z8ai_crc_add(crc, (uint8_t)(v & 0xFFu));
        crc = z8ai_crc_add(crc, (uint8_t)((v >> 8) & 0xFFu));
        crc = z8ai_crc_add(crc, (uint8_t)((v >> 16) & 0xFFu));
        crc = z8ai_crc_add(crc, (uint8_t)((v >> 24) & 0xFFu));
    }
    return crc ^ 0xFFFFFFFFu;
}

/* ------------------------------------------------------------------ */
/* Integer arithmetic helpers                                         */
/* ------------------------------------------------------------------ */

static int64_t z8ai_round_shift(int64_t value, int32_t shift)
{
    uint64_t magnitude;
    uint64_t half;
    if (shift <= 0) {
        return value;
    }
    half = (uint64_t)1u << (uint32_t)(shift - 1);
    magnitude = (value >= 0) ? (uint64_t)value : (uint64_t)(-value);
    magnitude = (magnitude + half) >> (uint32_t)shift;
    return (value >= 0) ? (int64_t)magnitude : -(int64_t)magnitude;
}

static int8_t z8ai_clamp_activation(int64_t value, int32_t out_zp,
                                    uint16_t activation)
{
    int64_t low = (activation == Z8AI_ACT_RELU6_Q) ? (int64_t)out_zp : -128;
    if (value < low) {
        value = low;
    }
    if (value > 127) {
        value = 127;
    }
    return (int8_t)value;
}

static int32_t z8ai_saturate_i32(int64_t value)
{
    if (value > (int64_t)INT32_MAX) {
        return INT32_MAX;
    }
    if (value < (int64_t)INT32_MIN) {
        return INT32_MIN;
    }
    return (int32_t)value;
}

static int32_t z8ai_quantize_input(uint8_t value, int32_t scale_q16,
                                   int32_t zero_point)
{
    int64_t den = 255LL * (int64_t)scale_q16;
    int64_t num = (int64_t)value * 65536LL;
    int64_t q;
    if (den <= 0) {
        return 0;
    }
    q = (num + den / 2) / den + (int64_t)zero_point;
    if (q < -128) {
        q = -128;
    }
    if (q > 127) {
        q = 127;
    }
    return (int32_t)q;
}

static int z8ai_spatial(int size, int k, int stride, int pad, int *out)
{
    int numerator;
    int value;
    if (k <= 0 || stride <= 0 || pad < 0) {
        return 0;
    }
    numerator = size + 2 * pad - k;
    if (numerator < 0) {
        return 0;
    }
    value = numerator / stride + 1;
    if (value <= 0 || value > (int)Z8AI_MAX_DIM) {
        return 0;
    }
    *out = value;
    return 1;
}

/*
 * Decode and strictly validate the rectangular kernel field.  Rejects
 * non-canonical encodings so a container has exactly one representation
 * for a given (kh, kw) pair.
 */
static int z8ai_decode_kernel(uint16_t k, int *kh, int *kw)
{
    int h = Z8AI_KERNEL_KH(k);
    int w = Z8AI_KERNEL_KW(k);
    if (h < 1 || h > (int)Z8AI_MAX_KERNEL || w < 1 ||
        w > (int)Z8AI_MAX_KERNEL) {
        return 0;
    }
    if (k != Z8AI_KERNEL_ENCODE(h, w)) {
        return 0;
    }
    *kh = h;
    *kw = w;
    return 1;
}

#if Z8AI_HAVE_NEON
/*
 * Exact int8 dot product.  The scalar reference accumulates into one int64.
 * The NEON version accumulates each group of four products into int32 lanes
 * and adds the four exact partial sums.  Because integer addition is exact
 * (and the lane values are far below int32 overflow for Z8AI tensors), the
 * final integer is identical for both paths.
 */
static int64_t z8ai_dot_s8(const int8_t *a, const int8_t *b, int n,
                           int32_t in_zp)
{
    int64_t total = 0;
    int32x4_t acc0 = vdupq_n_s32(0);
    int32x4_t acc1 = vdupq_n_s32(0);
    int32x4_t acc2 = vdupq_n_s32(0);
    int32x4_t acc3 = vdupq_n_s32(0);
    int16x8_t zpv = vdupq_n_s16((int16_t)in_zp);
    int i = 0;

    for (; i + 16 <= n; i += 16) {
        int8x16_t va = vld1q_s8(a + i);
        int8x16_t vb = vld1q_s8(b + i);
        int16x8_t alo = vmovl_s8(vget_low_s8(va));
        int16x8_t ahi = vmovl_s8(vget_high_s8(va));
        int16x8_t blo = vmovl_s8(vget_low_s8(vb));
        int16x8_t bhi = vmovl_s8(vget_high_s8(vb));
        alo = vsubq_s16(alo, zpv);
        ahi = vsubq_s16(ahi, zpv);
        acc0 = vmlal_s16(acc0, vget_low_s16(alo), vget_low_s16(blo));
        acc1 = vmlal_s16(acc1, vget_high_s16(alo), vget_high_s16(blo));
        acc2 = vmlal_s16(acc2, vget_low_s16(ahi), vget_low_s16(bhi));
        acc3 = vmlal_s16(acc3, vget_high_s16(ahi), vget_high_s16(bhi));
    }

    {
        int32x4_t sum = vaddq_s32(vaddq_s32(acc0, acc1), vaddq_s32(acc2, acc3));
        int32x2_t pair = vadd_s32(vget_low_s32(sum), vget_high_s32(sum));
        /* Unsigned lane extraction gives integer `smov`/`mov` instructions
         * instead of the cross-domain `fmov x, d` form, keeping the NEON
         * object free of floating-point mnemonics too. */
        uint32x2_t bits = vreinterpret_u32_s32(pair);
        total = (int64_t)(int32_t)vget_lane_u32(bits, 0) +
                (int64_t)(int32_t)vget_lane_u32(bits, 1);
    }
    for (; i < n; ++i) {
        total += ((int64_t)a[i] - (int64_t)in_zp) * (int64_t)b[i];
    }
    return total;
}
#else
static int64_t z8ai_dot_s8(const int8_t *a, const int8_t *b, int n,
                           int32_t in_zp)
{
    int64_t total = 0;
    int i;
    for (i = 0; i < n; ++i) {
        total += ((int64_t)a[i] - (int64_t)in_zp) * (int64_t)b[i];
    }
    return total;
}
#endif

/* ------------------------------------------------------------------ */
/* Kernels                                                            */
/* ------------------------------------------------------------------ */

static void z8ai_conv2d(const int8_t *src, int in_h, int in_w, int in_c,
                        const z8ai_layer_t *layer, const uint8_t *payload,
                        int8_t *dst)
{
    const int8_t *weights = (const int8_t *)(payload + layer->weight_off);
    const uint8_t *biases = payload + layer->bias_off;
    const uint8_t *mults = payload + layer->mult_off;
    const uint8_t *shifts = payload + layer->shift_off;
    int kh = Z8AI_KERNEL_KH(layer->k);
    int kw = Z8AI_KERNEL_KW(layer->k);
    int stride = (int)layer->stride;
    int pad = (int)layer->pad;
    int out_c = (int)layer->out_c;
    int in_zp = (int)layer->in_zp;
    int out_zp = (int)layer->out_zp;
    uint16_t activation = layer->activation;
    int out_h = 0;
    int out_w = 0;
    int oy;
    int ox;
    int oc;

    (void)z8ai_spatial(in_h, kh, stride, pad, &out_h);
    (void)z8ai_spatial(in_w, kw, stride, pad, &out_w);

    for (oy = 0; oy < out_h; ++oy) {
        for (ox = 0; ox < out_w; ++ox) {
            int8_t *out_px = dst + ((size_t)oy * (size_t)out_w + (size_t)ox) *
                                       (size_t)out_c;
            for (oc = 0; oc < out_c; ++oc) {
                int64_t acc = (int64_t)z8ai_load_i32(biases + (size_t)oc * 4u);
                int ky;
                int kx;
                const int8_t *w_oc =
                    weights + (size_t)oc * (size_t)kh * (size_t)kw * (size_t)in_c;
                for (ky = 0; ky < kh; ++ky) {
                    int iy = oy * stride - pad + ky;
                    if (iy < 0 || iy >= in_h) {
                        continue;
                    }
                    for (kx = 0; kx < kw; ++kx) {
                        int ix = ox * stride - pad + kx;
                        const int8_t *in_px;
                        const int8_t *w_px;
                        if (ix < 0 || ix >= in_w) {
                            continue;
                        }
                        in_px = src + ((size_t)iy * (size_t)in_w + (size_t)ix) *
                                          (size_t)in_c;
                        w_px = w_oc + ((size_t)ky * (size_t)kw + (size_t)kx) *
                                          (size_t)in_c;
                        acc += z8ai_dot_s8(in_px, w_px, in_c, in_zp);
                    }
                }
                {
                    int32_t mult = z8ai_load_i32(mults + (size_t)oc * 4u);
                    int32_t shift = z8ai_load_i32(shifts + (size_t)oc * 4u);
                    int64_t scaled =
                        (int64_t)z8ai_round_shift(acc * (int64_t)mult, shift) +
                        (int64_t)out_zp;
                    out_px[oc] = z8ai_clamp_activation(scaled, out_zp, activation);
                }
            }
        }
    }
}

static void z8ai_dwconv2d(const int8_t *src, int in_h, int in_w, int in_c,
                          const z8ai_layer_t *layer, const uint8_t *payload,
                          int8_t *dst)
{
    const int8_t *weights = (const int8_t *)(payload + layer->weight_off);
    const uint8_t *biases = payload + layer->bias_off;
    const uint8_t *mults = payload + layer->mult_off;
    const uint8_t *shifts = payload + layer->shift_off;
    int kh = Z8AI_KERNEL_KH(layer->k);
    int kw = Z8AI_KERNEL_KW(layer->k);
    int stride = (int)layer->stride;
    int pad = (int)layer->pad;
    int channels = (int)layer->out_c;
    int in_zp = (int)layer->in_zp;
    int out_zp = (int)layer->out_zp;
    uint16_t activation = layer->activation;
    int out_h = 0;
    int out_w = 0;
    int oy;
    int ox;
    int oc;

    (void)z8ai_spatial(in_h, kh, stride, pad, &out_h);
    (void)z8ai_spatial(in_w, kw, stride, pad, &out_w);

    /*
     * DWCONV2D weights are laid out [oc][kh][kw], so a channel-vectorised
     * NEON reduction would need a strided gather.  This exact integer loop
     * is shared by the scalar and NEON builds and supports arbitrary
     * rectangular (kh, kw) kernels, including the GDConv 8x12 case.
     */
    for (oy = 0; oy < out_h; ++oy) {
        for (ox = 0; ox < out_w; ++ox) {
            int8_t *out_px = dst + ((size_t)oy * (size_t)out_w + (size_t)ox) *
                                       (size_t)channels;
            for (oc = 0; oc < channels; ++oc) {
                int64_t acc = (int64_t)z8ai_load_i32(biases + (size_t)oc * 4u);
                int ky;
                int kx;
                const int8_t *w_oc = weights + (size_t)oc * (size_t)kh *
                                                  (size_t)kw;
                for (ky = 0; ky < kh; ++ky) {
                    int iy = oy * stride - pad + ky;
                    if (iy < 0 || iy >= in_h) {
                        continue;
                    }
                    for (kx = 0; kx < kw; ++kx) {
                        int ix = ox * stride - pad + kx;
                        if (ix < 0 || ix >= in_w) {
                            continue;
                        }
                        acc += ((int64_t)src[((size_t)iy * (size_t)in_w +
                                              (size_t)ix) *
                                                 (size_t)in_c +
                                             (size_t)oc] -
                                (int64_t)in_zp) *
                               (int64_t)w_oc[(size_t)ky * (size_t)kw +
                                             (size_t)kx];
                    }
                }
                {
                    int32_t mult = z8ai_load_i32(mults + (size_t)oc * 4u);
                    int32_t shift = z8ai_load_i32(shifts + (size_t)oc * 4u);
                    int64_t scaled =
                        (int64_t)z8ai_round_shift(acc * (int64_t)mult, shift) +
                        (int64_t)out_zp;
                    out_px[oc] = z8ai_clamp_activation(scaled, out_zp, activation);
                }
            }
        }
    }
}

static void z8ai_gap(const int8_t *src, int in_h, int in_w, int channels,
                     const z8ai_layer_t *layer, const uint8_t *payload,
                     int8_t *dst)
{
    const uint8_t *mults = payload + layer->mult_off;
    const uint8_t *shifts = payload + layer->shift_off;
    int in_zp = (int)layer->in_zp;
    int out_zp = (int)layer->out_zp;
    uint16_t activation = layer->activation;
    int64_t count = (int64_t)in_h * (int64_t)in_w;
    int c;

    for (c = 0; c < channels; ++c) {
        int64_t acc = 0;
        int64_t i;
        int32_t mult;
        int32_t shift;
        int64_t scaled;
        for (i = 0; i < count; ++i) {
            acc += (int64_t)src[(size_t)i * (size_t)channels + (size_t)c] -
                   (int64_t)in_zp;
        }
        mult = z8ai_load_i32(mults + (size_t)c * 4u);
        shift = z8ai_load_i32(shifts + (size_t)c * 4u);
        scaled = (int64_t)z8ai_round_shift(acc * (int64_t)mult, shift) +
                 (int64_t)out_zp;
        dst[c] = z8ai_clamp_activation(scaled, out_zp, activation);
    }
}

static void z8ai_linear_int8(const int8_t *src, const z8ai_layer_t *layer,
                             const uint8_t *payload, int8_t *dst)
{
    int in_c = (int)layer->in_c;
    int out_c = (int)layer->out_c;
    int in_zp = (int)layer->in_zp;
    int out_zp = (int)layer->out_zp;
    uint16_t activation = layer->activation;
    const int8_t *weights = (const int8_t *)(payload + layer->weight_off);
    const uint8_t *biases = payload + layer->bias_off;
    const uint8_t *mults = payload + layer->mult_off;
    const uint8_t *shifts = payload + layer->shift_off;
    int oc;

    for (oc = 0; oc < out_c; ++oc) {
        int64_t acc = (int64_t)z8ai_load_i32(biases + (size_t)oc * 4u);
        const int8_t *w = weights + (size_t)oc * (size_t)in_c;
        int32_t mult = z8ai_load_i32(mults + (size_t)oc * 4u);
        int32_t shift = z8ai_load_i32(shifts + (size_t)oc * 4u);
        int64_t scaled;
        acc += z8ai_dot_s8(src, w, in_c, in_zp);
        scaled = (int64_t)z8ai_round_shift(acc * (int64_t)mult, shift) +
                 (int64_t)out_zp;
        dst[oc] = z8ai_clamp_activation(scaled, out_zp, activation);
    }
}

static void z8ai_linear_q12(const int8_t *src, const z8ai_layer_t *layer,
                            const uint8_t *payload, int32_t *dst)
{
    int in_c = (int)layer->in_c;
    int out_c = (int)layer->out_c;
    int in_zp = (int)layer->in_zp;
    int out_zp = (int)layer->out_zp;
    const int8_t *weights = (const int8_t *)(payload + layer->weight_off);
    const uint8_t *biases = payload + layer->bias_off;
    const uint8_t *mults = payload + layer->mult_off;
    const uint8_t *shifts = payload + layer->shift_off;
    int oc;

    for (oc = 0; oc < out_c; ++oc) {
        int64_t acc = (int64_t)z8ai_load_i32(biases + (size_t)oc * 4u);
        const int8_t *w = weights + (size_t)oc * (size_t)in_c;
        int32_t mult = z8ai_load_i32(mults + (size_t)oc * 4u);
        int32_t shift = z8ai_load_i32(shifts + (size_t)oc * 4u);
        acc += z8ai_dot_s8(src, w, in_c, in_zp);
        dst[oc] = z8ai_saturate_i32(
            (int64_t)z8ai_round_shift(acc * (int64_t)mult, shift) +
            (int64_t)out_zp);
    }
}

/* ------------------------------------------------------------------ */
/* Validation                                                         */
/* ------------------------------------------------------------------ */

int z8ai_validate(const uint8_t *model, size_t model_len, z8ai_info_t *info)
{
    const z8ai_header_t *h;
    const uint8_t *payload;
    size_t payload_off;
    size_t max_tensor;
    uint32_t layer_count;
    int cur_h;
    int cur_w;
    int cur_c;
    int32_t prev_out_zp;
    uint32_t i;

    if (model == NULL) {
        return Z8AI_ERR_ARG;
    }
    if (model_len < (size_t)Z8AI_HEADER_SIZE) {
        return Z8AI_ERR_LENGTH;
    }

    h = (const z8ai_header_t *)(const void *)model;
    if (h->magic[0] != (uint8_t)Z8AI_MAGIC0 ||
        h->magic[1] != (uint8_t)Z8AI_MAGIC1 ||
        h->magic[2] != (uint8_t)Z8AI_MAGIC2 ||
        h->magic[3] != (uint8_t)Z8AI_MAGIC3) {
        return Z8AI_ERR_MAGIC;
    }
    if (h->version != Z8AI_VERSION) {
        return Z8AI_ERR_VERSION;
    }
    if (z8ai_crc32(model, Z8AI_HEADER_CRC_OFFSET) != h->header_crc32) {
        return Z8AI_ERR_HEADER_CRC;
    }
    if (h->model_kind < Z8AI_MODEL_BIRD_REFINE ||
        h->model_kind > Z8AI_MODEL_FACE_VIP_DUAL) {
        return Z8AI_ERR_LAYER;
    }
    if (h->flags != 0u) {
        return Z8AI_ERR_LAYER;
    }
    layer_count = (uint32_t)h->num_layers;
    if (layer_count < 1u || layer_count > Z8AI_MAX_LAYERS) {
        return Z8AI_ERR_LIMIT;
    }
    payload_off = (size_t)Z8AI_HEADER_SIZE +
                  (size_t)layer_count * (size_t)Z8AI_LAYER_SIZE;
    if (payload_off > model_len) {
        return Z8AI_ERR_LENGTH;
    }
    if ((size_t)h->payload_bytes != model_len - payload_off) {
        return Z8AI_ERR_LENGTH;
    }
    payload = model + payload_off;
    if (z8ai_crc32(payload, (size_t)h->payload_bytes) != h->payload_crc32) {
        return Z8AI_ERR_PAYLOAD_CRC;
    }

    if (h->in_w < 1u || h->in_w > Z8AI_MAX_DIM || h->in_h < 1u ||
        h->in_h > Z8AI_MAX_DIM) {
        return Z8AI_ERR_LIMIT;
    }
    if (h->in_c < 1u || h->in_c > 512u) {
        return Z8AI_ERR_LIMIT;
    }
    if (h->out_dim < 1u || h->out_dim > Z8AI_MAX_DIM) {
        return Z8AI_ERR_LIMIT;
    }
    if (h->in_scale_q16 <= 0 || h->out_scale_q16 <= 0) {
        return Z8AI_ERR_QUANT;
    }
    if (h->in_zp < -128 || h->in_zp > 127) {
        return Z8AI_ERR_QUANT;
    }
    if (h->head2_dim != 0u) {
        if ((uint32_t)h->head1_dim + (uint32_t)h->head2_dim !=
            (uint32_t)h->out_dim) {
            return Z8AI_ERR_LAYER;
        }
    } else if (h->head1_dim != h->out_dim) {
        return Z8AI_ERR_LAYER;
    }

    cur_h = (int)h->in_h;
    cur_w = (int)h->in_w;
    cur_c = (int)h->in_c;
    max_tensor = (size_t)cur_h * (size_t)cur_w * (size_t)cur_c;
    if (max_tensor > (size_t)UINT32_MAX) {
        return Z8AI_ERR_SPACE;
    }
    prev_out_zp = h->in_zp;

    for (i = 0; i < layer_count; ++i) {
        const z8ai_layer_t *l = (const z8ai_layer_t *)(const void *)(
            model + (size_t)Z8AI_HEADER_SIZE + (size_t)i * (size_t)Z8AI_LAYER_SIZE);
        int out_h = cur_h;
        int out_w = cur_w;
        int out_c = (int)l->out_c;
        uint64_t weight_elems;
        uint32_t bias_bytes;
        uint32_t io_bytes;
        int k;
        int stride;
        int pad;
        int kh = 0;
        int kw = 0;

        if (l->op < Z8AI_OP_CONV2D || l->op > Z8AI_OP_LINEAR) {
            return Z8AI_ERR_LAYER;
        }
        if (l->activation > Z8AI_ACT_RELU6_Q) {
            return Z8AI_ERR_LAYER;
        }
        if ((l->flags & (uint16_t)~Z8AI_LAYER_FLAG_OUT_Q12) != 0u) {
            return Z8AI_ERR_LAYER;
        }
        if (l->in_c < 1u || l->in_c > 512u || l->out_c < 1u ||
            l->out_c > Z8AI_MAX_DIM) {
            return Z8AI_ERR_LAYER;
        }
        if ((int)l->in_c != cur_c) {
            return Z8AI_ERR_LAYER;
        }
        if ((int32_t)l->in_zp != prev_out_zp) {
            return Z8AI_ERR_QUANT;
        }
        if ((l->flags & Z8AI_LAYER_FLAG_OUT_Q12) != 0u &&
            i + 1u != layer_count) {
            return Z8AI_ERR_LAYER;
        }
        if ((l->flags & Z8AI_LAYER_FLAG_OUT_Q12) == 0u &&
            ((int32_t)l->out_zp < -128 || (int32_t)l->out_zp > 127)) {
            return Z8AI_ERR_QUANT;
        }

        k = (int)l->k;
        stride = (int)l->stride;
        pad = (int)l->pad;

        if (l->op == Z8AI_OP_CONV2D || l->op == Z8AI_OP_DWCONV2D) {
            if (!z8ai_decode_kernel(l->k, &kh, &kw)) {
                return Z8AI_ERR_LAYER;
            }
            if (stride < 1 || stride > 4 || pad < 0 ||
                pad > (int)Z8AI_MAX_KERNEL) {
                return Z8AI_ERR_LAYER;
            }
            if (l->op == Z8AI_OP_DWCONV2D && l->in_c != l->out_c) {
                return Z8AI_ERR_LAYER;
            }
            if (!z8ai_spatial(cur_h, kh, stride, pad, &out_h) ||
                !z8ai_spatial(cur_w, kw, stride, pad, &out_w)) {
                return Z8AI_ERR_SPACE;
            }
            weight_elems = (uint64_t)l->out_c * (uint64_t)kh * (uint64_t)kw;
            if (l->op == Z8AI_OP_CONV2D) {
                weight_elems *= (uint64_t)l->in_c;
            }
        } else if (l->op == Z8AI_OP_GAP) {
            if (l->in_c != l->out_c || k != 0 || stride != 1 || pad != 0) {
                return Z8AI_ERR_LAYER;
            }
            out_h = 1;
            out_w = 1;
            weight_elems = 0u;
        } else { /* LINEAR */
            if (k != 1 || stride != 1 || pad != 0) {
                return Z8AI_ERR_LAYER;
            }
            if (cur_h != 1 || cur_w != 1) {
                return Z8AI_ERR_LAYER;
            }
            out_h = 1;
            out_w = 1;
            weight_elems = (uint64_t)l->out_c * (uint64_t)l->in_c;
        }
        out_c = (int)l->out_c;
        if (weight_elems > (uint64_t)UINT32_MAX ||
            l->weight_bytes != (uint32_t)weight_elems) {
            return Z8AI_ERR_LAYER;
        }
        if (l->weight_bytes != 0u) {
            if ((uint64_t)l->weight_off + (uint64_t)l->weight_bytes >
                (uint64_t)h->payload_bytes) {
                return Z8AI_ERR_BOUNDS;
            }
            if ((l->weight_off & 3u) != 0u) {
                return Z8AI_ERR_ALIGN;
            }
        }
        bias_bytes = (l->op == Z8AI_OP_GAP) ? 0u
                                            : (uint32_t)l->out_c * 4u;
        if (l->bias_bytes != bias_bytes) {
            return Z8AI_ERR_LAYER;
        }
        if (bias_bytes != 0u) {
            if ((uint64_t)l->bias_off + (uint64_t)bias_bytes >
                (uint64_t)h->payload_bytes) {
                return Z8AI_ERR_BOUNDS;
            }
            if ((l->bias_off & 3u) != 0u) {
                return Z8AI_ERR_ALIGN;
            }
        }
        io_bytes = (uint32_t)l->out_c * 4u;
        if ((uint64_t)l->mult_off + (uint64_t)io_bytes >
                (uint64_t)h->payload_bytes ||
            (uint64_t)l->shift_off + (uint64_t)io_bytes >
                (uint64_t)h->payload_bytes) {
            return Z8AI_ERR_BOUNDS;
        }
        if ((l->mult_off & 3u) != 0u || (l->shift_off & 3u) != 0u) {
            return Z8AI_ERR_ALIGN;
        }
        {
            int c;
            for (c = 0; c < (int)l->out_c; ++c) {
                int32_t mult =
                    z8ai_load_i32(payload + l->mult_off + (size_t)c * 4u);
                int32_t shift =
                    z8ai_load_i32(payload + l->shift_off + (size_t)c * 4u);
                if (mult <= 0) {
                    return Z8AI_ERR_QUANT;
                }
                if (shift < 0 || shift > 62) {
                    return Z8AI_ERR_QUANT;
                }
            }
        }

        cur_h = out_h;
        cur_w = out_w;
        cur_c = out_c;
        prev_out_zp = l->out_zp;

        if (i + 1u == layer_count) {
            if (l->op != Z8AI_OP_LINEAR ||
                (l->flags & Z8AI_LAYER_FLAG_OUT_Q12) == 0u ||
                l->out_c != h->out_dim) {
                return Z8AI_ERR_LAYER;
            }
        } else if ((uint64_t)out_h * (uint64_t)out_w * (uint64_t)out_c >
                   (uint64_t)UINT32_MAX) {
            return Z8AI_ERR_SPACE;
        } else {
            size_t tensor_bytes =
                (size_t)out_h * (size_t)out_w * (size_t)out_c;
            if (tensor_bytes > max_tensor) {
                max_tensor = tensor_bytes;
            }
        }
    }

    if (max_tensor > (size_t)UINT32_MAX / 2u) {
        return Z8AI_ERR_SPACE;
    }
    if (h->scratch_bytes != (uint32_t)(max_tensor * 2u)) {
        return Z8AI_ERR_SCRATCH;
    }

    if (info != NULL) {
        info->version = h->version;
        info->model_kind = h->model_kind;
        info->in_w = h->in_w;
        info->in_h = h->in_h;
        info->in_c = h->in_c;
        info->out_dim = h->out_dim;
        info->head1_dim = h->head1_dim;
        info->head2_dim = h->head2_dim;
        info->num_layers = layer_count;
        info->scratch_bytes = h->scratch_bytes;
        info->max_tensor_bytes = (uint32_t)max_tensor;
        info->payload_bytes = h->payload_bytes;
    }
    return Z8AI_OK;
}

/* ------------------------------------------------------------------ */
/* Inference                                                          */
/* ------------------------------------------------------------------ */

int z8ai_infer(const uint8_t *model, size_t model_len, const uint8_t *rgb_u8,
               int32_t *out_int32_q12, uint8_t *scratch, size_t scratch_len,
               z8ai_trace_t *trace)
{
    z8ai_info_t info;
    const z8ai_header_t *h;
    const uint8_t *payload;
    size_t payload_off;
    size_t input_bytes;
    int8_t *buf0;
    int8_t *buf1;
    int8_t *cur;
    int cur_h;
    int cur_w;
    int cur_c;
    uint32_t i;
    int rc;

    if (rgb_u8 == NULL || out_int32_q12 == NULL) {
        return Z8AI_ERR_ARG;
    }
    rc = z8ai_validate(model, model_len, &info);
    if (rc != Z8AI_OK) {
        return rc;
    }
    if (scratch == NULL || scratch_len < (size_t)info.scratch_bytes) {
        return Z8AI_ERR_SCRATCH;
    }

    h = (const z8ai_header_t *)(const void *)model;
    payload_off = (size_t)Z8AI_HEADER_SIZE +
                  (size_t)h->num_layers * (size_t)Z8AI_LAYER_SIZE;
    payload = model + payload_off;
    input_bytes = (size_t)h->in_h * (size_t)h->in_w * (size_t)h->in_c;

    buf0 = (int8_t *)(void *)scratch;
    buf1 = (int8_t *)(void *)(scratch + (size_t)info.max_tensor_bytes);
    for (i = 0; i < (uint32_t)input_bytes; ++i) {
        buf0[i] = (int8_t)z8ai_quantize_input(rgb_u8[i], h->in_scale_q16,
                                             h->in_zp);
    }
    cur = buf0;
    cur_h = (int)h->in_h;
    cur_w = (int)h->in_w;
    cur_c = (int)h->in_c;

    if (trace != NULL) {
        trace->num_layers = 0u;
        trace->out_bytes = (uint32_t)h->out_dim * 4u;
        trace->output_checksum = 0u;
    }

    for (i = 0; i < (uint32_t)h->num_layers; ++i) {
        const z8ai_layer_t *l = (const z8ai_layer_t *)(const void *)(
            model + (size_t)Z8AI_HEADER_SIZE + (size_t)i * (size_t)Z8AI_LAYER_SIZE);
        int8_t *dst = (cur == buf0) ? buf1 : buf0;
        int out_h = cur_h;
        int out_w = cur_w;
        int out_c = (int)l->out_c;
        int is_q12 = (l->flags & Z8AI_LAYER_FLAG_OUT_Q12) != 0u;
        int kh = Z8AI_KERNEL_KH(l->k);
        int kw = Z8AI_KERNEL_KW(l->k);

        if (l->op == Z8AI_OP_CONV2D) {
            (void)z8ai_spatial(cur_h, kh, (int)l->stride, (int)l->pad, &out_h);
            (void)z8ai_spatial(cur_w, kw, (int)l->stride, (int)l->pad, &out_w);
            z8ai_conv2d(cur, cur_h, cur_w, cur_c, l, payload, dst);
        } else if (l->op == Z8AI_OP_DWCONV2D) {
            (void)z8ai_spatial(cur_h, kh, (int)l->stride, (int)l->pad, &out_h);
            (void)z8ai_spatial(cur_w, kw, (int)l->stride, (int)l->pad, &out_w);
            z8ai_dwconv2d(cur, cur_h, cur_w, cur_c, l, payload, dst);
        } else if (l->op == Z8AI_OP_GAP) {
            out_h = 1;
            out_w = 1;
            z8ai_gap(cur, cur_h, cur_w, cur_c, l, payload, dst);
        } else { /* LINEAR */
            out_h = 1;
            out_w = 1;
            if (is_q12) {
                z8ai_linear_q12(cur, l, payload, out_int32_q12);
            } else {
                z8ai_linear_int8(cur, l, payload, dst);
            }
        }

        if (trace != NULL) {
            z8ai_layer_trace_t *entry = &trace->layers[i];
            entry->op = (uint32_t)l->op;
            if (is_q12) {
                entry->out_bytes = (uint32_t)h->out_dim * 4u;
                entry->checksum =
                    z8ai_crc32_i32(out_int32_q12, (size_t)h->out_dim);
            } else {
                entry->out_bytes =
                    (uint32_t)((size_t)out_h * (size_t)out_w * (size_t)out_c);
                entry->checksum = z8ai_crc32(
                    (const uint8_t *)(const void *)dst, (size_t)entry->out_bytes);
            }
            trace->num_layers = i + 1u;
        }

        cur = dst;
        cur_h = out_h;
        cur_w = out_w;
        cur_c = out_c;
    }

    if (trace != NULL) {
        trace->output_checksum =
            z8ai_crc32_i32(out_int32_q12, (size_t)h->out_dim);
    }
    return Z8AI_OK;
}
