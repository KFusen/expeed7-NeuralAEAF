/*
 * Z8AI v1 inference engine: ARMv8.0 pure-integer NEON build.
 *
 * This translation unit exports the exact same ``z8ai_validate()`` /
 * ``z8ai_infer()`` contract as ``selftrain/c_engine/z8ai_infer.c`` and is
 * bit-exact with it (``max_abs_diff == 0``) on every input.
 *
 * Design notes
 * ------------
 * The compiled .z8ai container is validated by the same strict parser; only
 * the arithmetic kernels differ.  The 2.52M "Slim" model is
 *
 *   #   op        kernel  s  in            out           MACs     share
 *   0   CONV2D    3x3     2  64x96x3   -> 32x48x16      663552   26.3%
 *   1   DWCONV2D  3x3     2  32x48x16  -> 16x24x16       55296    2.2%
 *   2   CONV2D    1x1     1  16x24x16  -> 16x24x32      196608    7.8%
 *   3   DWCONV2D  3x3     1  16x24x32  -> 16x24x32      110592    4.4%
 *   4   CONV2D    1x1     1  16x24x32  -> 16x24x48      589824   23.4%
 *   5   DWCONV2D  3x3     2  16x24x48  -> 8x12x48        41472    1.6%
 *   6   CONV2D    1x1     1  8x12x48   -> 8x12x64       294912   11.7%
 *   7   DWCONV2D  3x3     1  8x12x64   -> 8x12x64        55296    2.2%
 *   8   CONV2D    1x1     1  8x12x64   -> 8x12x80       491520   19.5%
 *   9   DWCONV2D  8x12    1  8x12x80   -> 1x1x80          7680    0.3%
 *  10   CONV2D    1x1     1  1x1x80    -> 1x1x80           6400    0.3%
 *  11   LINEAR    1x1     1  1x1x80    -> 1x1x82           6560    0.3%
 *                                     total            2519712
 *
 * 88% of the MACs are pointwise 1x1 convolutions, 26% are in the stride-2
 * RGB stem and 12% in depthwise 3x3.  Those three shapes get dedicated
 * kernels; everything else falls back to the exact scalar reference code
 * that is also compiled in this file (so the object stays a drop-in
 * replacement for z8ai_infer.c and works unchanged on x86_64 hosts).
 *
 * Exactness argument
 * ------------------
 * The scalar reference computes, per output element,
 *
 *     acc  = bias + sum_i (a[i] - in_zp) * w[i]            (int64, exact)
 *     out  = clamp( round_shift(acc * mult, shift) + out_zp )
 *
 * The NEON path uses
 *
 *     dot  = sum_i a[i] * w[i]                             (int32, exact*)
 *     corr = dot - in_zp * sum_i w[i]                      (int32, exact*)
 *     out  = clamp( round_shift((bias + corr) * mult, shift) + out_zp )
 *
 * (*) |dot| <= in_c * 128 * 128 <= 8.4e6 and |in_zp * sum w| <= the same
 * bound, so both fit comfortably in int32 for the Z8AI limit in_c <= 512.
 * ``bias + corr`` is forced to fit int32 by z8ai_q_init()'s guard; layers
 * whose bias is too large degrade to the exact scalar kernel.
 *
 * int8 multiply-accumulate
 * ------------------------
 * ``vmlal_s8`` accumulates signed 8x8 products into int16 lanes.  With
 * |a| <= 128 and |w| <= 127 two products per int16 lane are bounded by
 * 2 * 128 * 127 = 32512 <= 32767, so a two-deep ``smlal`` chain is safe.
 * Any layer that actually contains a -128 weight would break that bound,
 * so such layers take the exact scalar kernel (z8ai_layer_w_ok()).
 * ``vpadalq_s16`` then widens the int16 lanes into int32 accumulators with
 * exact integer additions.
 *
 * No floating point
 * -----------------
 * Every operation is an integer/bitwise NEON or general-purpose integer
 * instruction.  Register moves between the SIMD and GP files use
 * ``vget_lane_*`` which the compiler lowers to UMOV/SMOV (integer `mov`),
 * never FMOV.  The linked-object audit asserts ``fp_arith == []``.
 *
 * NOTE: ``vld1q_*`` on AArch64 lowers to LDR Q, which tolerates unaligned
 * Normal memory at EL1 as long as SCTLR_EL1.A == 0.  The probe records
 * SCTLR_EL1 in Z8BR_BOOT.BIN so the camera run proves that precondition.
 *
 * Stage 5A-2 alignment guard
 * --------------------------
 * ``z8ai_infer_guarded(..., flags)`` is the probe's entry point.  Bit 0 of
 * ``flags`` forces every layer onto the exact scalar reference path
 * (byte loads / byte stores only), so an EL1 with SCTLR_EL1.A == 1 cannot
 * take an alignment fault from an unaligned ``LDR Q``.  The stock signature
 * (``z8ai_infer``) stays a zero-flag wrapper, so the c_engine ABI and the
 * EL0 ``qemu-aarch64`` parity harness are untouched.  There is deliberately
 * no mutable global: the linked image must keep ``.bss == 0``.
 */
#include "z8ai_infer.h"

#if defined(Z8AI_NEON_NAMESPACE)
/* Parity harness: link both twins into one binary under distinct names. */
#define z8ai_validate z8ai_validate_neon
#define z8ai_infer   z8ai_infer_neon
#endif

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#define Z8AI_NEON 1
/*
 * The scalar reference loops in this file must stay scalar: the compiler's
 * auto-vectoriser lowers int64 reductions through FMOV/ADDP pairs, which are
 * floating-point-class instructions and would break the ``fp_arith == []``
 * guarantee.  All hot paths are hand-written NEON below.
 */
#pragma GCC optimize("no-tree-vectorize")
#pragma GCC optimize("no-tree-slp-vectorize")
#else
#define Z8AI_NEON 0
#endif

/* ------------------------------------------------------------------ */
/* Little-endian payload loads and CRC32 (identical to the reference)  */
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

#ifndef Z8AI_NO_TRACE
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
#endif /* Z8AI_NO_TRACE */

/* ------------------------------------------------------------------ */
/* Integer arithmetic helpers (identical to the reference)             */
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

/* Phase R16: the 18,432-pixel input quantiser used to perform one 64-bit
 * division per pixel.  The map is a pure function of the 8-bit RGB value and
 * the two immutable model header fields, so a 256-entry stack LUT computed
 * with the EXACT same (num + den/2)/den + zp formula is bit-identical and
 * removes 18,176 divisions per inference. */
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

/* ------------------------------------------------------------------ */
/* Validation (byte-for-byte the reference implementation)             */
/* ------------------------------------------------------------------ */

static int z8ai_validate_impl(const uint8_t *model, size_t model_len,
                              z8ai_info_t *info, int skip_crc)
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
    if (!skip_crc &&
        z8ai_crc32(model, Z8AI_HEADER_CRC_OFFSET) != h->header_crc32) {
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
    if (!skip_crc &&
        z8ai_crc32(payload, (size_t)h->payload_bytes) != h->payload_crc32) {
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
/* Exact scalar kernels: generic fallback and non-hot shapes           */
/* ------------------------------------------------------------------ */

int z8ai_validate(const uint8_t *model, size_t model_len, z8ai_info_t *info)
{
    return z8ai_validate_impl(model, model_len, info, 0);
}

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

static void z8ai_conv2d_scalar(const int8_t *src, int in_h, int in_w, int in_c,
                               const z8ai_layer_t *layer,
                               const uint8_t *payload, int8_t *dst)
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

static void z8ai_dwconv2d_scalar(const int8_t *src, int in_h, int in_w,
                                 int in_c, const z8ai_layer_t *layer,
                                 const uint8_t *payload, int8_t *dst)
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

#if 1 /* kept for the A/B debug switch on every target */
static __attribute__((unused)) void z8ai_linear_int8_scalar(const int8_t *src,
                                    const z8ai_layer_t *layer,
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

static __attribute__((unused)) void z8ai_linear_q12_scalar(const int8_t *src,
                                   const z8ai_layer_t *layer,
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
#endif /* linear scalar helpers */

/* ------------------------------------------------------------------ */
/* ARMv8.0 integer NEON kernels                                       */
/* ------------------------------------------------------------------ */
#if Z8AI_NEON

#ifndef Z8AI_NEON_DBG_SKIP
#define Z8AI_NEON_DBG_SKIP 0
#endif

#define Z8AI_NEON_MAX_OC 80
#define Z8AI_NEON_MAX_TAPS 96
#define Z8AI_NEON_TAPS_IN_C 3   /* stem path: 3x3 kernel, in_c <= 3      */
#define Z8AI_NEON_MAX_TERMS 32  /* padded term count for the stem path   */

typedef uint32_t __attribute__((may_alias)) z8ai_u32a;

/*
 * General-purpose <-> SIMD transfers.
 *
 * GCC happily lowers ``vdupq_n_s32(var)`` and ``vget_lane_*`` to FMOV, which
 * is architecturally a floating-point instruction even though the bits are
 * integers.  The Stage 5A-1 audit requires ``fp_arith == []``, so those two
 * transfers are pinned to DUP (general register form) and UMOV.  ``ADDV``
 * writes an S register, so its extraction is pinned to UMOV as well.
 */
static inline int32x4_t z8ai_dupq_s32(int32_t x)
{
    int32x4_t v;
    __asm__("dup %0.4s, %w1" : "=w"(v) : "r"(x));
    return v;
}

static inline int32_t z8ai_umov0_s32(int32x4_t v)
{
    int32_t r;
    __asm__("umov %w0, %1.s[0]" : "=r"(r) : "w"(v));
    return r;
}

static inline int32_t z8ai_hadd_s32(int32x4_t v)
{
    int32_t r;
    __asm__("addv s31, %1.4s\n\tumov %w0, v31.s[0]"
            : "=r"(r) : "w"(v) : "v31");
    return r;
}

/* Four scalars into one int32x4 without any FP-class register move. */
static inline int32x4_t z8ai_pack_s32(int32_t a, int32_t b, int32_t c,
                                      int32_t d)
{
    int32x4_t v;
    __asm__("mov %0.s[0], %w1\n\tmov %0.s[1], %w2\n\t"
            "mov %0.s[2], %w3\n\tmov %0.s[3], %w4"
            : "=w"(v) : "r"(a), "r"(b), "r"(c), "r"(d));
    return v;
}

/* High-half int8 multiply-accumulate without vget_high/vmull_high, whose
 * strict-align expansion can route a 64-bit lane through fmov.  Explicit
 * SMULL2/SMLAL2 keep the hot path in integer SIMD only. */
static inline int16x8_t z8ai_smull_high_s8(int8x16_t a, int8x16_t b)
{
    int16x8_t r;
    __asm__("smull2 %0.8h, %1.16b, %2.16b" : "=w"(r) : "w"(a), "w"(b));
    return r;
}

static inline int16x8_t z8ai_smlal_high_s8(int16x8_t acc, int8x16_t a,
                                           int8x16_t b)
{
    __asm__("smlal2 %0.8h, %1.16b, %2.16b" : "+w"(acc) : "w"(a), "w"(b));
    return acc;
}

/* Alignment-1 byte loads/stores: LD1/ST1 with byte elements are legal even
 * when SCTLR_EL1.A == 1 and avoid strict-align's GPR->SIMD fmov copies. */
static inline int8x16_t z8ai_load16_s8(const int8_t *p)
{
    int8x16_t v;
    __asm__("ld1 {%0.16b}, [%1]" : "=w"(v) : "r"(p) : "memory");
    return v;
}

static inline int8x8_t z8ai_load8_s8(const int8_t *p)
{
    int8x8_t v;
    __asm__("ld1 {%0.8b}, [%1]" : "=w"(v) : "r"(p) : "memory");
    return v;
}

static inline void z8ai_store16_s8(int8_t *p, int8x16_t v)
{
    __asm__("st1 {%1.16b}, [%0]" : : "r"(p), "w"(v) : "memory");
}

typedef struct z8ai_q {
    _Alignas(16) int32_t bias[Z8AI_NEON_MAX_OC];
    _Alignas(16) int32_t mult[Z8AI_NEON_MAX_OC];
    _Alignas(16) int32_t wsum[Z8AI_NEON_MAX_OC];
    _Alignas(16) int64_t half[Z8AI_NEON_MAX_OC];
    _Alignas(16) int64_t nsh[Z8AI_NEON_MAX_OC];
    int32_t in_zp;
    int32_t out_zp;
    int32_t low;
} z8ai_q_t;

/*
 * Fill the per-layer quantisation tables.  Returns 0 when the layer cannot
 * use the NEON path (too many output channels, mult <= 0, or a bias large
 * enough that ``bias + dot - in_zp * sum(w)`` could leave int32).
 */
static int z8ai_q_init(z8ai_q_t *q, const z8ai_layer_t *l,
                       const uint8_t *payload, int64_t bound)
{
    int out_c = (int)l->out_c;
    int oc;

    if (out_c > Z8AI_NEON_MAX_OC) {
        return 0;
    }
    for (oc = 0; oc < out_c; ++oc) {
        int32_t b = z8ai_load_i32(payload + l->bias_off + (size_t)oc * 4u);
        int32_t m = z8ai_load_i32(payload + l->mult_off + (size_t)oc * 4u);
        int32_t sh = z8ai_load_i32(payload + l->shift_off + (size_t)oc * 4u);
        int64_t ab = (b < 0) ? -(int64_t)b : (int64_t)b;
        if (m <= 0 || ab + bound > (int64_t)INT32_MAX) {
            return 0;
        }
        q->bias[oc] = b;
        q->mult[oc] = m;
        q->half[oc] = (sh > 0) ? ((int64_t)1 << (uint32_t)(sh - 1)) : 0;
        q->nsh[oc] = -(int64_t)sh;
        q->wsum[oc] = 0;
    }
    q->in_zp = (int32_t)l->in_zp;
    q->out_zp = (int32_t)l->out_zp;
    q->low = (l->activation == Z8AI_ACT_RELU6_Q) ? (int32_t)l->out_zp : -128;
    return 1;
}

/* sum(w) per output channel over a contiguous [out_c][n] weight block */
static void z8ai_wsum_lin(z8ai_q_t *q, const int8_t *w, int n, int out_c)
{
    int oc;
    int i;
    for (oc = 0; oc < out_c; ++oc) {
        int32_t s = 0;
        const int8_t *row = w + (size_t)oc * (size_t)n;
        for (i = 0; i < n; ++i) {
            s += (int32_t)row[i];
        }
        q->wsum[oc] = s;
    }
}

/* sum(w) per output channel over a [out_c][nterm] block, nterm <= nstride */
static void z8ai_wsum_pad(z8ai_q_t *q, const int8_t *w, int nterm,
                          int nstride, int out_c)
{
    int oc;
    int i;
    for (oc = 0; oc < out_c; ++oc) {
        int32_t s = 0;
        const int8_t *row = w + (size_t)oc * (size_t)nstride;
        for (i = 0; i < nterm; ++i) {
            s += (int32_t)row[i];
        }
        q->wsum[oc] = s;
    }
}

/* True when the weight block provably avoids the int16 overflow corner. */
static int z8ai_layer_w_ok(const int8_t *w, size_t bytes)
{
    size_t i;
    for (i = 0; i < bytes; ++i) {
        if (w[i] == (int8_t)-128) {
            return 0;
        }
    }
    return 1;
}

/* [sum(c0) sum(c1) sum(c2) sum(c3)] from four int32x4 partial accumulators */
static inline int32x4_t z8ai_reduce4(int32x4_t c0, int32x4_t c1,
                                     int32x4_t c2, int32x4_t c3)
{
    int32x4_t t0 = vpaddq_s32(c0, c1);
    int32x4_t t1 = vpaddq_s32(c2, c3);
    return vpaddq_s32(t0, t1);
}

/*
 * Exact int8 quantisation for four output channels held in the four int32
 * lanes of ``dotv``.  ``zpv`` carries the layer input zero point.
 */
#define Z8AI_EPI4(q, zpv, ozv, lowv, dotv, dstp, oc)                                    \
    do {                                                                     \
        int32x4_t x_ = vaddq_s32((dotv), vld1q_s32((q)->bias + (oc)));       \
        uint32x4_t sg_;                                                      \
        int32x4_t mv_ = vld1q_s32((q)->mult + (oc));                         \
        int64x2_t p0_;                                                       \
        int64x2_t p1_;                                                       \
        int32x4_t n_;                                                        \
        int16x4_t r16_;                                                      \
        int8x8_t r8_;                                                        \
        x_ = vsubq_s32(x_, vmulq_s32(vld1q_s32((q)->wsum + (oc)), (zpv)));   \
        sg_ = vcltq_s32(x_, vdupq_n_s32(0));                                 \
        p0_ = vmull_s32(vget_low_s32(x_), vget_low_s32(mv_));                \
        p1_ = vmull_high_s32(x_, mv_);                                       \
        p0_ = vshlq_s64(vaddq_s64(vabsq_s64(p0_),                           \
                                  vld1q_s64((q)->half + (oc))),              \
                         vld1q_s64((q)->nsh + (oc)));                        \
        p1_ = vshlq_s64(vaddq_s64(vabsq_s64(p1_),                           \
                                  vld1q_s64((q)->half + (oc) + 2)),          \
                         vld1q_s64((q)->nsh + (oc) + 2));                    \
        n_ = vcombine_s32(vqmovn_s64(p0_), vqmovn_s64(p1_));                 \
        n_ = vbslq_s32(sg_, vnegq_s32(n_), n_);                              \
        n_ = vaddq_s32(n_, (ozv));                                          \
        n_ = vmaxq_s32(n_, (lowv));                                         \
        r16_ = vqmovn_s32(n_);                                               \
        r8_ = vqmovn_s16(vcombine_s16(r16_, r16_));                          \
        *(z8ai_u32a *)(void *)(dstp) = (z8ai_u32a)                           \
            z8ai_umov0_s32(vreinterpretq_s32_s8(vcombine_s8(r8_, r8_)));     \
    } while (0)

/* ------------------------------------------------------------------ */
/* Pointwise 1x1 convolution, 4 output channels x 32 input channels    */
/* ------------------------------------------------------------------ */

#define Z8AI_MAC32(acc, wp)                                                  \
    do {                                                                     \
        int8x16_t wb0_ = z8ai_load16_s8((wp) + ic);                                \
        int8x16_t wb1_ = z8ai_load16_s8((wp) + ic + 16);                           \
        int16x8_t pl_ = vmull_s8(al0, vget_low_s8(wb0_));                    \
        int16x8_t ph_ = z8ai_smull_high_s8(va0, wb0_);                            \
        pl_ = vmlal_s8(pl_, al1, vget_low_s8(wb1_));                         \
        ph_ = z8ai_smlal_high_s8(ph_, va1, wb1_);                                 \
        (acc) = vpadalq_s16((acc), pl_);                                     \
        (acc) = vpadalq_s16((acc), ph_);                                     \
    } while (0)

#define Z8AI_MAC16(acc, wp)                                                  \
    do {                                                                     \
        int8x16_t wb_ = z8ai_load16_s8((wp) + ic);                                 \
        int16x8_t pl_ = vmull_s8(al0, vget_low_s8(wb_));                     \
        int16x8_t ph_ = z8ai_smull_high_s8(va0, wb_);                             \
        (acc) = vpadalq_s16((acc), pl_);                                     \
        (acc) = vpadalq_s16((acc), ph_);                                     \
    } while (0)

/* 1x1 conv over ``npix`` pixels; requires out_c % 4 == 0 and a<=80 out_c. */
static void z8ai_pw_neon(const int8_t *src, int npix, int in_c,
                         const z8ai_q_t *q, int out_c, const int8_t *w,
                         int8_t *dst)
{
    int32x4_t zpv = z8ai_dupq_s32(q->in_zp);
    int32x4_t ozv = z8ai_dupq_s32(q->out_zp);
    int32x4_t lowv = z8ai_dupq_s32(q->low);
    int p;
    int oc;

    for (p = 0; p < npix; ++p) {
        const int8_t *s = src + (size_t)p * (size_t)in_c;
        int8_t *d = dst + (size_t)p * (size_t)out_c;
        for (oc = 0; oc + 4 <= out_c; oc += 4) {
            const int8_t *w0 = w + (size_t)oc * (size_t)in_c;
            const int8_t *w1 = w0 + in_c;
            const int8_t *w2 = w1 + in_c;
            const int8_t *w3 = w2 + in_c;
            int32x4_t c0 = vdupq_n_s32(0);
            int32x4_t c1 = vdupq_n_s32(0);
            int32x4_t c2 = vdupq_n_s32(0);
            int32x4_t c3 = vdupq_n_s32(0);
            int32x4_t dot;
            int32_t t0 = 0;
            int32_t t1 = 0;
            int32_t t2 = 0;
            int32_t t3 = 0;
            int ic = 0;

            for (; ic + 32 <= in_c; ic += 32) {
                int8x16_t va0 = z8ai_load16_s8(s + ic);
                int8x16_t va1 = z8ai_load16_s8(s + ic + 16);
                int8x8_t al0 = vget_low_s8(va0);
                int8x8_t al1 = vget_low_s8(va1);
                Z8AI_MAC32(c0, w0);
                Z8AI_MAC32(c1, w1);
                Z8AI_MAC32(c2, w2);
                Z8AI_MAC32(c3, w3);
            }
            for (; ic + 16 <= in_c; ic += 16) {
                int8x16_t va0 = z8ai_load16_s8(s + ic);
                int8x8_t al0 = vget_low_s8(va0);
                Z8AI_MAC16(c0, w0);
                Z8AI_MAC16(c1, w1);
                Z8AI_MAC16(c2, w2);
                Z8AI_MAC16(c3, w3);
            }
            for (; ic < in_c; ++ic) {
                int32_t sv = (int32_t)s[ic];
                t0 += sv * (int32_t)w0[ic];
                t1 += sv * (int32_t)w1[ic];
                t2 += sv * (int32_t)w2[ic];
                t3 += sv * (int32_t)w3[ic];
            }
            dot = z8ai_reduce4(c0, c1, c2, c3);
            if ((t0 | t1 | t2 | t3) != 0) {
                dot = vaddq_s32(dot, z8ai_pack_s32(t0, t1, t2, t3));
            }
            Z8AI_EPI4(q, zpv, ozv, lowv, dot, d + oc, oc);
        }
    }
}

/* ------------------------------------------------------------------ */
/* Stride-2 3x3 RGB stem: gather 9 taps * in_c into a 32-byte row      */
/* ------------------------------------------------------------------ */

static void z8ai_stem_neon(const int8_t *src, int in_h, int in_w, int in_c,
                           const z8ai_layer_t *l, const uint8_t *payload,
                           z8ai_q_t *q, int out_h, int out_w, int8_t *dst)
{
    const int8_t *W = (const int8_t *)(payload + l->weight_off);
    int out_c = (int)l->out_c;
    int stride = (int)l->stride;
    int pad = (int)l->pad;
    int nt = 9 * in_c;                 /* real term count, <= 27 */
    int row = 3 * in_c;                /* bytes contributed per ky */
    size_t total = (size_t)in_h * (size_t)in_w * (size_t)in_c;
    _Alignas(16) int8_t wp[16][Z8AI_NEON_MAX_TERMS];
    _Alignas(16) int8_t tb[48];
    int32_t wfull[16];
    int32_t vmask[Z8AI_NEON_MAX_TERMS];
    int need_corr = (q->in_zp != 0) ? 1 : 0;
    int full_active = 1;
    int32x4_t zpv = z8ai_dupq_s32(q->in_zp);
    int32x4_t ozv = z8ai_dupq_s32(q->out_zp);
    int32x4_t lowv = z8ai_dupq_s32(q->low);
    int oc;
    int t;
    int oy;
    int ox;

    /*
     * Zero-point correction needs sum(w) over the taps that are actually
     * inside the image.  A border pixel drops a tap row and/or column, so the
     * full-row sum is only valid for interior pixels; borders recompute it
     * from vmask.  Layers with in_zp == 0 skip all of this.
     */
    for (oc = 0; oc < out_c; ++oc) {
        int32_t s = 0;
        for (t = 0; t < Z8AI_NEON_MAX_TERMS; ++t) {
            wp[oc][t] = (t < nt) ? W[(size_t)oc * (size_t)nt + (size_t)t] : 0;
        }
        if (need_corr) {
            for (t = 0; t < nt; ++t) {
                s += (int32_t)W[(size_t)oc * (size_t)nt + (size_t)t];
            }
        }
        wfull[oc] = s;
    }
    for (t = 0; t < 48; ++t) {
        tb[t] = 0;
    }
    for (t = 0; t < Z8AI_NEON_MAX_TERMS; ++t) {
        vmask[t] = 1;
    }
    if (need_corr) {
        for (oc = 0; oc < out_c; ++oc) {
            q->wsum[oc] = wfull[oc];
        }
    }

    for (oy = 0; oy < out_h; ++oy) {
        for (ox = 0; ox < out_w; ++ox) {
            int iy0 = oy * stride - pad;
            int ix0 = ox * stride - pad;
            int8_t *d = dst + ((size_t)oy * (size_t)out_w + (size_t)ox) *
                                   (size_t)out_c;
            int ky;
            if (iy0 >= 0 && iy0 + 3 <= in_h && ix0 >= 0 && ix0 + 3 <= in_w) {
                for (ky = 0; ky < 3; ++ky) {
                    size_t o = ((size_t)(iy0 + ky) * (size_t)in_w +
                                (size_t)ix0) * (size_t)in_c;
                    if (o + 16u <= total) {
                        z8ai_store16_s8(tb + (size_t)row * (size_t)ky, z8ai_load16_s8(src + o));
                    } else {
                        int i;
                        for (i = 0; i < row; ++i) {
                            tb[row * ky + i] = src[o + (size_t)i];
                        }
                    }
                }
            } else {
                int n = 0;
                for (ky = 0; ky < 3; ++ky) {
                    int iy = iy0 + ky;
                    int kx;
                    for (kx = 0; kx < 3; ++kx) {
                        int ix = ix0 + kx;
                        int i;
                        int ok = ((unsigned)iy < (unsigned)in_h &&
                                  (unsigned)ix < (unsigned)in_w) ? 1 : 0;
                        if (ok) {
                            size_t o = ((size_t)iy * (size_t)in_w +
                                        (size_t)ix) * (size_t)in_c;
                            for (i = 0; i < in_c; ++i) {
                                tb[n] = src[o + (size_t)i];
                                vmask[n] = 1;
                                n++;
                            }
                        } else {
                            for (i = 0; i < in_c; ++i) {
                                tb[n] = 0;
                                vmask[n] = 0;
                                n++;
                            }
                        }
                    }
                }
            }
            if (need_corr) {
                int interior_now = (iy0 >= 0 && iy0 + 3 <= in_h &&
                                    ix0 >= 0 && ix0 + 3 <= in_w) ? 1 : 0;
                if (interior_now) {
                    if (!full_active) {
                        for (oc = 0; oc < out_c; ++oc) {
                            q->wsum[oc] = wfull[oc];
                        }
                        full_active = 1;
                    }
                } else {
                    for (oc = 0; oc < out_c; ++oc) {
                        int32_t ws = 0;
                        for (t = 0; t < nt; ++t) {
                            if (vmask[t]) {
                                ws += (int32_t)W[(size_t)oc * (size_t)nt +
                                                 (size_t)t];
                            }
                        }
                        q->wsum[oc] = ws;
                    }
                    full_active = 0;
                }
            }
            for (oc = 0; oc + 4 <= out_c; oc += 4) {
                int32x4_t c0 = vdupq_n_s32(0);
                int32x4_t c1 = vdupq_n_s32(0);
                int32x4_t c2 = vdupq_n_s32(0);
                int32x4_t c3 = vdupq_n_s32(0);
                int8x16_t va0 = z8ai_load16_s8(tb);
                int8x16_t va1 = z8ai_load16_s8(tb + 16);
                int8x8_t al0 = vget_low_s8(va0);
                int8x8_t al1 = vget_low_s8(va1);
                const int8_t *w0 = &wp[oc][0];
                const int8_t *w1 = &wp[oc + 1][0];
                const int8_t *w2 = &wp[oc + 2][0];
                const int8_t *w3 = &wp[oc + 3][0];
                int ic = 0;
                for (; ic + 32 <= Z8AI_NEON_MAX_TERMS; ic += 32) {
                    Z8AI_MAC32(c0, w0);
                    Z8AI_MAC32(c1, w1);
                    Z8AI_MAC32(c2, w2);
                    Z8AI_MAC32(c3, w3);
                }
                Z8AI_EPI4(q, zpv, ozv, lowv, z8ai_reduce4(c0, c1, c2, c3), d + oc, oc);
            }
        }
    }
}

/* ------------------------------------------------------------------ */
/* Depthwise convolution: 8 channels per pass, taps summed in int16    */
/* ------------------------------------------------------------------ */

static void z8ai_dw_neon(const int8_t *src, int in_h, int in_w, int in_c,
                         const z8ai_layer_t *l, const uint8_t *payload,
                         const z8ai_q_t *q, int out_h, int out_w, int8_t *dst)
{
    const int8_t *W = (const int8_t *)(payload + l->weight_off);
    int kh = Z8AI_KERNEL_KH(l->k);
    int kw = Z8AI_KERNEL_KW(l->k);
    int stride = (int)l->stride;
    int pad = (int)l->pad;
    int out_c = (int)l->out_c;
    int taps = kh * kw;
    int taps_pad = taps + (taps & 1);
    int32x4_t zpv = z8ai_dupq_s32(q->in_zp);
    int32x4_t ozv = z8ai_dupq_s32(q->out_zp);
    int32x4_t lowv = z8ai_dupq_s32(q->low);
    _Alignas(16) int8_t wt[(Z8AI_NEON_MAX_TAPS + 2) * 8];
    _Alignas(16) int8_t zero8[16];
    const int8_t *ptrs[Z8AI_NEON_MAX_TAPS + 2];
    int32_t off_tab[Z8AI_NEON_MAX_TAPS + 2];
    int cb;
    int t;
    int oy;
    int ox;

    for (t = 0; t < 16; ++t) {
        zero8[t] = 0;
    }
    for (cb = 0; cb < out_c; cb += 8) {
        int ky;
        int kx;
        for (t = 0; t < taps_pad; ++t) {
            for (ky = 0; ky < 8; ++ky) {
                wt[t * 8 + ky] = (t < taps)
                                     ? W[(size_t)(cb + ky) * (size_t)taps +
                                         (size_t)t]
                                     : 0;
            }
        }
        t = 0;
        for (ky = 0; ky < kh; ++ky) {
            for (kx = 0; kx < kw; ++kx) {
                off_tab[t] = (int32_t)(((size_t)ky * (size_t)in_w +
                                        (size_t)kx) * (size_t)in_c) +
                             cb;
                ++t;
            }
        }
        off_tab[taps] = cb;

        for (oy = 0; oy < out_h; ++oy) {
            for (ox = 0; ox < out_w; ++ox) {
                int iy0 = oy * stride - pad;
                int ix0 = ox * stride - pad;
                int8_t *d = dst + ((size_t)oy * (size_t)out_w + (size_t)ox) *
                                       (size_t)out_c + cb;
                int32x4_t acc0 = vdupq_n_s32(0);
                int32x4_t acc1 = vdupq_n_s32(0);

                if (iy0 >= 0 && iy0 + kh <= in_h && ix0 >= 0 &&
                    ix0 + kw <= in_w) {
                    const int8_t *base =
                        src + ((size_t)iy0 * (size_t)in_w + (size_t)ix0) *
                                  (size_t)in_c;
                    for (t = 0; t < taps_pad; ++t) {
                        ptrs[t] = base + off_tab[t];
                    }
                } else {
                    int n = 0;
                    for (ky = 0; ky < kh; ++ky) {
                        int iy = iy0 + ky;
                        for (kx = 0; kx < kw; ++kx) {
                            int ix = ix0 + kx;
                            if ((unsigned)iy < (unsigned)in_h &&
                                (unsigned)ix < (unsigned)in_w) {
                                ptrs[n] = src +
                                          ((size_t)iy * (size_t)in_w +
                                           (size_t)ix) * (size_t)in_c + cb;
                            } else {
                                ptrs[n] = zero8;
                            }
                            ++n;
                        }
                    }
                    ptrs[taps] = zero8;
                }

                for (t = 0; t + 2 <= taps_pad; t += 2) {
                    int8x8_t s0 = z8ai_load8_s8(ptrs[t]);
                    int8x8_t s1 = z8ai_load8_s8(ptrs[t + 1]);
                    int8x8_t w0 = z8ai_load8_s8(wt + t * 8);
                    int8x8_t w1 = z8ai_load8_s8(wt + (t + 1) * 8);
                    int16x8_t prod = vmull_s8(s0, w0);
                    prod = vmlal_s8(prod, s1, w1);
                    acc0 = vaddw_s16(acc0, vget_low_s16(prod));
                    acc1 = vaddw_s16(acc1, vget_high_s16(prod));
                }
                Z8AI_EPI4(q, zpv, ozv, lowv, acc0, d, cb);
                Z8AI_EPI4(q, zpv, ozv, lowv, acc1, d + 4, cb + 4);
            }
        }
    }
}

/* ------------------------------------------------------------------ */
/* Fully connected layers (single pixel, int8 or Q12 output)           */
/* ------------------------------------------------------------------ */

static int32_t z8ai_dot_neon(const int8_t *a, const int8_t *b, int n)
{
    int32x4_t c0 = vdupq_n_s32(0);
    int32x4_t c1 = vdupq_n_s32(0);
    int32x4_t c2 = vdupq_n_s32(0);
    int32x4_t c3 = vdupq_n_s32(0);
    int32_t extra = 0;
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        int8x16_t va = z8ai_load16_s8(a + i);
        int8x16_t vb = z8ai_load16_s8(b + i);
        int8x16_t va2 = z8ai_load16_s8(a + i + 16);
        int8x16_t vb2 = z8ai_load16_s8(b + i + 16);
        c0 = vpadalq_s16(c0, vmull_s8(vget_low_s8(va), vget_low_s8(vb)));
        c1 = vpadalq_s16(c1, z8ai_smull_high_s8(va, vb));
        c2 = vpadalq_s16(c2, vmull_s8(vget_low_s8(va2), vget_low_s8(vb2)));
        c3 = vpadalq_s16(c3, z8ai_smull_high_s8(va2, vb2));
    }
    for (; i + 16 <= n; i += 16) {
        int8x16_t va = z8ai_load16_s8(a + i);
        int8x16_t vb = z8ai_load16_s8(b + i);
        c0 = vpadalq_s16(c0, vmull_s8(vget_low_s8(va), vget_low_s8(vb)));
        c1 = vpadalq_s16(c1, z8ai_smull_high_s8(va, vb));
    }
    for (; i < n; ++i) {
        extra += (int32_t)a[i] * (int32_t)b[i];
    }
    return z8ai_hadd_s32(vaddq_s32(vaddq_s32(c0, c1), vaddq_s32(c2, c3))) +
           extra;
}

static void z8ai_linear_neon(const int8_t *src, const z8ai_layer_t *l,
                             const uint8_t *payload, int8_t *dst,
                             int32_t *dst32)
{
    int in_c = (int)l->in_c;
    int out_c = (int)l->out_c;
    int in_zp = (int)l->in_zp;
    int out_zp = (int)l->out_zp;
    const int8_t *weights = (const int8_t *)(payload + l->weight_off);
    int is_q12 = (dst32 != 0);
    int oc;

    for (oc = 0; oc < out_c; ++oc) {
        const int8_t *w = weights + (size_t)oc * (size_t)in_c;
        int64_t acc = (int64_t)z8ai_load_i32(payload + l->bias_off +
                                             (size_t)oc * 4u);
        int32_t mult = z8ai_load_i32(payload + l->mult_off + (size_t)oc * 4u);
        int32_t shift = z8ai_load_i32(payload + l->shift_off + (size_t)oc * 4u);
        int64_t scaled;
        acc += (int64_t)z8ai_dot_neon(src, w, in_c);
        if (in_zp != 0) {
            int32_t ws = 0;
            int i;
            for (i = 0; i < in_c; ++i) {
                ws += (int32_t)w[i];
            }
            acc -= (int64_t)in_zp * (int64_t)ws;
        }
        scaled = (int64_t)z8ai_round_shift(acc * (int64_t)mult, shift) +
                 (int64_t)out_zp;
        if (is_q12) {
            dst32[oc] = z8ai_saturate_i32(scaled);
        } else {
            dst[oc] = z8ai_clamp_activation(scaled, out_zp, l->activation);
        }
    }
}

#endif /* Z8AI_NEON */

/* ------------------------------------------------------------------ */
/* Inference driver                                                   */
/* ------------------------------------------------------------------ */

static int z8ai_infer_impl(const uint8_t *model, size_t model_len,
                           const uint8_t *rgb_u8, int32_t *out_int32_q12,
                           uint8_t *scratch, size_t scratch_len,
                           z8ai_trace_t *trace, uint32_t flags)
{
    /* Stage 5A-2: flags bit 0 is the probe's SCTLR_EL1.A guard.  The host
     * build has no NEON branch, hence the explicit (void) below. */
    const int force_scalar = (flags & 1u) != 0u;
    (void)force_scalar;
#if defined(Z8AI_VECTORISED_ONLY) && Z8AI_NEON
    /* Firmware-only fast build: every layer of the three immutable embedded
     * models vectorises, so the generic scalar fallbacks are not linked.  A
     * forced-scalar request (SCTLR_EL1.A == 1) is rejected safely rather than
     * taking an unaligned LDR Q; the real Z8 runs with A == 0. */
    if (force_scalar) {
        return Z8AI_ERR_ARG;
    }
#endif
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
    int32_t qden_seed;
    int8_t qtab[256];
    int rc;

    if (rgb_u8 == NULL || out_int32_q12 == NULL) {
        return Z8AI_ERR_ARG;
    }
    rc = z8ai_validate_impl(model, model_len, &info,
                            (flags & 2u) != 0u ? 1 : 0);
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
    qden_seed = (int32_t)h->in_scale_q16;
    if (qden_seed <= 0 || 255LL * (int64_t)qden_seed <= 0) {
        for (i = 0; i < 256u; ++i) qtab[i] = 0;
    } else {
        int64_t qden = 255LL * (int64_t)qden_seed;
        int64_t qhalf = qden / 2;
        int64_t qzp = (int64_t)h->in_zp;
        for (i = 0; i < 256u; ++i) {
            int64_t q = (((int64_t)i * 65536LL) + qhalf) / qden + qzp;
            if (q < -128) q = -128;
            if (q > 127) q = 127;
            qtab[i] = (int8_t)q;
        }
    }
    for (i = 0; i < (uint32_t)input_bytes; ++i) {
        buf0[i] = qtab[rgb_u8[i]];
    }
    cur = buf0;
    cur_h = (int)h->in_h;
    cur_w = (int)h->in_w;
    cur_c = (int)h->in_c;

#ifndef Z8AI_NO_TRACE
    if (trace != NULL) {
        trace->num_layers = 0u;
        trace->out_bytes = (uint32_t)h->out_dim * 4u;
        trace->output_checksum = 0u;
    }
#else
    (void)trace;
#endif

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
#if Z8AI_NEON
            {
                const int8_t *weights =
                    (const int8_t *)(payload + l->weight_off);
                int vectorised = 0;

                if (!force_scalar && !(Z8AI_NEON_DBG_SKIP & 1) &&
                    kh == 1 && kw == 1 &&
                    l->stride == 1u && l->pad == 0u &&
                    out_c <= Z8AI_NEON_MAX_OC && (out_c & 3) == 0 &&
                    l->weight_bytes != 0u &&
                    z8ai_layer_w_ok(weights, (size_t)l->weight_bytes)) {
                    z8ai_q_t q;
                    if (z8ai_q_init(&q, l, payload, (int64_t)cur_c * 32768)) {
                        z8ai_wsum_lin(&q, weights, cur_c, out_c);
                        z8ai_pw_neon(cur, out_h * out_w, cur_c, &q, out_c,
                                     weights, dst);
                        vectorised = 1;
                    }
                } else if (!force_scalar && !(Z8AI_NEON_DBG_SKIP & 2) &&
                           kh == 3 && kw == 3 &&
                           cur_c <= Z8AI_NEON_TAPS_IN_C &&
                           kh * kw * cur_c <= Z8AI_NEON_MAX_TERMS &&
                           out_c <= 16 && (out_c & 3) == 0 &&
                           l->weight_bytes != 0u &&
                           z8ai_layer_w_ok(weights, (size_t)l->weight_bytes)) {
                    z8ai_q_t q;
                    if (z8ai_q_init(&q, l, payload, (int64_t)(kh * kw * cur_c) *
                                                          32768)) {
                        z8ai_wsum_pad(&q, weights, kh * kw * cur_c,
                                      kh * kw * cur_c, out_c);
                        z8ai_stem_neon(cur, cur_h, cur_w, cur_c, l, payload, &q,
                                       out_h, out_w, dst);
                        vectorised = 1;
                    }
                }
#if defined(Z8AI_VECTORISED_ONLY) && Z8AI_NEON
                if (!vectorised) {
                    return Z8AI_ERR_ARG;
                }
#else
                if (!vectorised) {
                    z8ai_conv2d_scalar(cur, cur_h, cur_w, cur_c, l, payload,
                                       dst);
                }
#endif
            }
#else
            z8ai_conv2d_scalar(cur, cur_h, cur_w, cur_c, l, payload, dst);
#endif
        } else if (l->op == Z8AI_OP_DWCONV2D) {
            (void)z8ai_spatial(cur_h, kh, (int)l->stride, (int)l->pad, &out_h);
            (void)z8ai_spatial(cur_w, kw, (int)l->stride, (int)l->pad, &out_w);
#if Z8AI_NEON
            {
                const int8_t *weights =
                    (const int8_t *)(payload + l->weight_off);
                int vectorised = 0;
                int taps = kh * kw;
                if (!force_scalar && !(Z8AI_NEON_DBG_SKIP & 4) &&
                    l->in_zp == 0 &&
                    out_c <= Z8AI_NEON_MAX_OC &&
                    (out_c & 7) == 0 && taps <= Z8AI_NEON_MAX_TAPS &&
                    l->weight_bytes != 0u &&
                    z8ai_layer_w_ok(weights, (size_t)l->weight_bytes)) {
                    z8ai_q_t q;
                    if (z8ai_q_init(&q, l, payload, (int64_t)taps * 32768)) {
                        z8ai_dw_neon(cur, cur_h, cur_w, cur_c, l, payload, &q,
                                     out_h, out_w, dst);
                        vectorised = 1;
                    }
                }
#if defined(Z8AI_VECTORISED_ONLY) && Z8AI_NEON
                if (!vectorised) {
                    return Z8AI_ERR_ARG;
                }
#else
                if (!vectorised) {
                    z8ai_dwconv2d_scalar(cur, cur_h, cur_w, cur_c, l, payload,
                                         dst);
                }
#endif
            }
#else
            z8ai_dwconv2d_scalar(cur, cur_h, cur_w, cur_c, l, payload, dst);
#endif
        } else if (l->op == Z8AI_OP_GAP) {
            out_h = 1;
            out_w = 1;
            z8ai_gap(cur, cur_h, cur_w, cur_c, l, payload, dst);
        } else { /* LINEAR */
            out_h = 1;
            out_w = 1;
#if Z8AI_NEON
#if defined(Z8AI_VECTORISED_ONLY)
            if (is_q12) {
                z8ai_linear_neon(cur, l, payload, dst, out_int32_q12);
            } else {
                z8ai_linear_neon(cur, l, payload, dst, 0);
            }
#else
            if (force_scalar || (Z8AI_NEON_DBG_SKIP & 8)) {
                if (is_q12) {
                    z8ai_linear_q12_scalar(cur, l, payload, out_int32_q12);
                } else {
                    z8ai_linear_int8_scalar(cur, l, payload, dst);
                }
            } else if (is_q12) {
                z8ai_linear_neon(cur, l, payload, dst, out_int32_q12);
            } else {
                z8ai_linear_neon(cur, l, payload, dst, 0);
            }
#endif
#else
            if (is_q12) {
                z8ai_linear_q12_scalar(cur, l, payload, out_int32_q12);
            } else {
                z8ai_linear_int8_scalar(cur, l, payload, dst);
            }
#endif
        }

#ifndef Z8AI_NO_TRACE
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
#endif

        cur = dst;
        cur_h = out_h;
        cur_w = out_w;
        cur_c = out_c;
    }

#ifndef Z8AI_NO_TRACE
    if (trace != NULL) {
        trace->output_checksum =
            z8ai_crc32_i32(out_int32_q12, (size_t)h->out_dim);
    }
#endif
    return Z8AI_OK;
}

/* Stock c_engine-compatible entry point: never force scalar. */
int z8ai_infer(const uint8_t *model, size_t model_len, const uint8_t *rgb_u8,
               int32_t *out_int32_q12, uint8_t *scratch, size_t scratch_len,
               z8ai_trace_t *trace)
{
    return z8ai_infer_impl(model, model_len, rgb_u8, out_int32_q12,
                           scratch, scratch_len, trace, 0u);
}

/* Stage 5A-2 probe entry point: flags bit 0 forces the exact scalar path. */
int z8ai_infer_guarded(const uint8_t *model, size_t model_len,
                       const uint8_t *rgb_u8, int32_t *out_int32_q12,
                       uint8_t *scratch, size_t scratch_len,
                       z8ai_trace_t *trace, uint32_t flags)
{
    return z8ai_infer_impl(model, model_len, rgb_u8, out_int32_q12,
                           scratch, scratch_len, trace, flags);
}
