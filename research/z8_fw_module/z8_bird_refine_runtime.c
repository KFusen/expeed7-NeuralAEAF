/*
 * Freestanding BIRD_REFINE v2.1 ROM runtime.
 *
 * Single translation unit: this file includes the verified z8ai_infer.c and
 * the generated ROM blob.  No libc, heap, writable statics, or floating point.
 */
#include "z8_bird_refine_runtime.h"
#include "z8_bird_refine_blob.h"

/* One translation unit for a clean zero-undefined z8patch link. */
#include "../c_engine/z8ai_infer.c"

#define Z8_BR_OK 0
#define Z8_BR_ERR_ARG (-1)
#define Z8_BR_ERR_BLOB (-2)
#define Z8_BR_ERR_SCRATCH (-3)
#define Z8_BR_ERR_RANGE (-4)

static int32_t z8_br_abs32(int32_t value)
{
    return value < 0 ? -value : value;
}

static uint32_t z8_br_clamp_u32(int64_t value, uint32_t lo, uint32_t hi)
{
    if (value < (int64_t)lo) {
        return lo;
    }
    if (value > (int64_t)hi) {
        return hi;
    }
    return (uint32_t)value;
}

static uint32_t z8_br_sample_rgb(const uint8_t *frame, uint32_t width,
                                 uint32_t height, uint32_t stride,
                                 uint32_t channel, int64_t x_q16,
                                 int64_t y_q16)
{
    uint32_t ix;
    uint32_t iy;
    uint32_t fx;
    uint32_t fy;
    uint32_t p00;
    uint32_t p01;
    uint32_t p10;
    uint32_t p11;
    uint32_t top;
    uint32_t bottom;

    if (frame == NULL || width == 0u || height == 0u || stride < width * 3u ||
        channel > 2u) {
        return 0u;
    }
    if (x_q16 < 0) {
        x_q16 = 0;
    }
    if (y_q16 < 0) {
        y_q16 = 0;
    }
    ix = z8_br_clamp_u32(x_q16 >> 16, 0u, width - 1u);
    iy = z8_br_clamp_u32(y_q16 >> 16, 0u, height - 1u);
    fx = (uint32_t)(x_q16 & 0xffff);
    fy = (uint32_t)(y_q16 & 0xffff);
    p00 = frame[(size_t)iy * stride + ix * 3u + channel];
    p01 = ix + 1u < width
              ? frame[(size_t)iy * stride + (ix + 1u) * 3u + channel]
              : p00;
    p10 = iy + 1u < height
              ? frame[(size_t)(iy + 1u) * stride + ix * 3u + channel]
              : p00;
    p11 = (iy + 1u < height && ix + 1u < width)
              ? frame[(size_t)(iy + 1u) * stride + (ix + 1u) * 3u + channel]
              : p10;
    top = (p00 * (65536u - fx) + p01 * fx + 32768u) >> 16;
    bottom = (p10 * (65536u - fx) + p11 * fx + 32768u) >> 16;
    return (top * (65536u - fy) + bottom * fy + 32768u) >> 16;
}

static uint32_t z8_br_sample_plane(const uint8_t *plane, uint32_t width,
                                   uint32_t height, uint32_t stride,
                                   int64_t x_q16, int64_t y_q16)
{
    uint32_t ix;
    uint32_t iy;
    uint32_t fx;
    uint32_t fy;
    uint32_t p00;
    uint32_t p01;
    uint32_t p10;
    uint32_t p11;
    uint32_t top;
    uint32_t bottom;

    if (plane == NULL || width == 0u || height == 0u || stride < width) {
        return 0u;
    }
    if (x_q16 < 0) {
        x_q16 = 0;
    }
    if (y_q16 < 0) {
        y_q16 = 0;
    }
    ix = z8_br_clamp_u32(x_q16 >> 16, 0u, width - 1u);
    iy = z8_br_clamp_u32(y_q16 >> 16, 0u, height - 1u);
    fx = (uint32_t)(x_q16 & 0xffff);
    fy = (uint32_t)(y_q16 & 0xffff);
    p00 = plane[(size_t)iy * stride + ix];
    p01 = ix + 1u < width ? plane[(size_t)iy * stride + ix + 1u] : p00;
    p10 = iy + 1u < height ? plane[(size_t)(iy + 1u) * stride + ix] : p00;
    p11 = (iy + 1u < height && ix + 1u < width)
              ? plane[(size_t)(iy + 1u) * stride + ix + 1u]
              : p10;
    top = (p00 * (65536u - fx) + p01 * fx + 32768u) >> 16;
    bottom = (p10 * (65536u - fx) + p11 * fx + 32768u) >> 16;
    return (top * (65536u - fy) + bottom * fy + 32768u) >> 16;
}

static uint32_t z8_br_sample_uv(const uint8_t *uv, uint32_t width,
                                uint32_t height, uint32_t stride,
                                uint32_t component, int64_t x_q16,
                                int64_t y_q16)
{
    uint32_t ix;
    uint32_t iy;
    uint32_t fx;
    uint32_t fy;
    uint32_t p00;
    uint32_t p01;
    uint32_t p10;
    uint32_t p11;
    uint32_t top;
    uint32_t bottom;

    if (uv == NULL || width == 0u || height == 0u || stride < width * 2u) {
        return 128u;
    }
    if (x_q16 < 0) {
        x_q16 = 0;
    }
    if (y_q16 < 0) {
        y_q16 = 0;
    }
    ix = z8_br_clamp_u32(x_q16 >> 16, 0u, width - 1u);
    iy = z8_br_clamp_u32(y_q16 >> 16, 0u, height - 1u);
    fx = (uint32_t)(x_q16 & 0xffff);
    fy = (uint32_t)(y_q16 & 0xffff);
    p00 = uv[(size_t)iy * stride + ix * 2u + component];
    p01 = ix + 1u < width
              ? uv[(size_t)iy * stride + (ix + 1u) * 2u + component]
              : p00;
    p10 = iy + 1u < height
              ? uv[(size_t)(iy + 1u) * stride + ix * 2u + component]
              : p00;
    p11 = (iy + 1u < height && ix + 1u < width)
              ? uv[(size_t)(iy + 1u) * stride + (ix + 1u) * 2u + component]
              : p10;
    top = (p00 * (65536u - fx) + p01 * fx + 32768u) >> 16;
    bottom = (p10 * (65536u - fx) + p11 * fx + 32768u) >> 16;
    return (top * (65536u - fy) + bottom * fy + 32768u) >> 16;
}

static int32_t z8_br_clamp_box(const z8_roi_box_t *box, uint32_t frame_w,
                               uint32_t frame_h, int64_t *x0, int64_t *y0,
                               int64_t *x1, int64_t *y1)
{
    int64_t ax;
    int64_t ay;
    int64_t bx;
    int64_t by;
    int64_t tmp;

    if (box == NULL || frame_w == 0u || frame_h == 0u) {
        return Z8_BR_ERR_ARG;
    }
    ax = box->x0_q16;
    ay = box->y0_q16;
    bx = box->x1_q16;
    by = box->y1_q16;
    if (bx < ax) {
        tmp = ax;
        ax = bx;
        bx = tmp;
    }
    if (by < ay) {
        tmp = ay;
        ay = by;
        by = tmp;
    }
    if (ax < 0) {
        ax = 0;
    }
    if (ay < 0) {
        ay = 0;
    }
    if (bx > (int64_t)frame_w << 16) {
        bx = (int64_t)frame_w << 16;
    }
    if (by > (int64_t)frame_h << 16) {
        by = (int64_t)frame_h << 16;
    }
    if (bx <= ax || by <= ay) {
        return Z8_BR_ERR_RANGE;
    }
    *x0 = ax;
    *y0 = ay;
    *x1 = bx;
    *y1 = by;
    return Z8_BR_OK;
}

static void z8_br_fill_black(uint8_t *dst)
{
    uint32_t i;
    if (dst == NULL) {
        return;
    }
    for (i = 0u; i < Z8_BIRD_REFINE_IN_W * Z8_BIRD_REFINE_IN_H * Z8_BIRD_REFINE_IN_C; ++i) {
        dst[i] = 0u;
    }
}

int32_t z8_bird_refine_info(z8_bird_refine_info_t *out)
{
    z8ai_info_t info;
    const z8ai_header_t *header;
    int32_t rc;

    if (out == NULL) {
        return Z8_BR_ERR_ARG;
    }
    rc = z8ai_validate(z8ai_bird_refine_v21_blob, Z8_BIRD_REFINE_BLOB_BYTES, &info);
    if (rc != Z8AI_OK) {
        return Z8_BR_ERR_BLOB;
    }
    header = (const z8ai_header_t *)z8ai_bird_refine_v21_blob;
    out->version = info.version;
    out->model_kind = info.model_kind;
    out->in_w = info.in_w;
    out->in_h = info.in_h;
    out->in_c = info.in_c;
    out->out_dim = info.out_dim;
    out->head1_dim = info.head1_dim;
    out->head2_dim = info.head2_dim;
    out->num_layers = info.num_layers;
    out->scratch_bytes = info.scratch_bytes;
    out->payload_bytes = info.payload_bytes;
    out->payload_crc32 = header->payload_crc32;
    out->header_crc32 = header->header_crc32;
    return Z8_BR_OK;
}

int32_t z8_bird_refine_make_roi(const z8_pcnnp_box_t *box, uint32_t frame_w,
                                uint32_t frame_h, uint32_t from_slot3,
                                z8_roi_map_t *out)
{
    int64_t head_w;
    int64_t head_h;
    int64_t span;
    int64_t crop_w;
    int64_t crop_h;
    int64_t cx;
    int64_t cy;
    int64_t x0;
    int64_t y0;
    int64_t frame_w_q16;
    int64_t frame_h_q16;

    if (box == NULL || out == NULL || frame_w == 0u || frame_h == 0u) {
        return Z8_BR_ERR_ARG;
    }
    head_w = z8_br_abs32(box->w_q16);
    head_h = z8_br_abs32(box->h_q16);
    if (head_w <= 0 || head_h <= 0) {
        return Z8_BR_ERR_RANGE;
    }
    if (from_slot3 != 0u) {
        head_w *= 4;
        head_h *= 4;
    }
    span = head_w > (head_h * 3) / 2 ? head_w : (head_h * 3) / 2;
    /* Step-1A 58% head fill: crop_w = span / 0.58 = span * 50 / 29. */
    crop_w = (span * 50) / 29;
    crop_h = (crop_w * 2) / 3;
    if (crop_w < 8 || crop_h < 6) {
        return Z8_BR_ERR_RANGE;
    }
    frame_w_q16 = (int64_t)frame_w << 16;
    frame_h_q16 = (int64_t)frame_h << 16;
    cx = box->cx_q16;
    cy = box->cy_q16;
    x0 = cx - crop_w / 2;
    y0 = cy - crop_h / 2;
    if (crop_w <= frame_w_q16) {
        if (x0 < 0) {
            x0 = 0;
        }
        if (x0 + crop_w > frame_w_q16) {
            x0 = frame_w_q16 - crop_w;
        }
    } else {
        x0 = 0;
        crop_w = frame_w_q16;
    }
    if (crop_h <= frame_h_q16) {
        if (y0 < 0) {
            y0 = 0;
        }
        if (y0 + crop_h > frame_h_q16) {
            y0 = frame_h_q16 - crop_h;
        }
    } else {
        y0 = 0;
        crop_h = frame_h_q16;
    }
    out->frame_w = frame_w;
    out->frame_h = frame_h;
    out->x0_q16 = (int32_t)x0;
    out->y0_q16 = (int32_t)y0;
    out->w_q16 = (int32_t)crop_w;
    out->h_q16 = (int32_t)crop_h;
    return Z8_BR_OK;
}

int32_t z8_bird_refine_crop_rgb888(const uint8_t *frame, uint32_t frame_w,
                                   uint32_t frame_h, uint32_t stride,
                                   const z8_roi_box_t *box, uint8_t *dst_rgb)
{
    int64_t x0;
    int64_t y0;
    int64_t x1;
    int64_t y1;
    int64_t sw;
    int64_t sh;
    uint32_t oy;
    uint32_t ox;
    int32_t rc;

    if (frame == NULL || dst_rgb == NULL || stride < frame_w * 3u) {
        return Z8_BR_ERR_ARG;
    }
    rc = z8_br_clamp_box(box, frame_w, frame_h, &x0, &y0, &x1, &y1);
    if (rc != Z8_BR_OK) {
        z8_br_fill_black(dst_rgb);
        return rc;
    }
    sw = x1 - x0;
    sh = y1 - y0;
    for (oy = 0u; oy < Z8_BIRD_REFINE_IN_H; ++oy) {
        int64_t sy = y0 + ((int64_t)(2u * oy + 1u) * sh) / (2 * Z8_BIRD_REFINE_IN_H);
        for (ox = 0u; ox < Z8_BIRD_REFINE_IN_W; ++ox) {
            int64_t sx = x0 + ((int64_t)(2u * ox + 1u) * sw) / (2 * Z8_BIRD_REFINE_IN_W);
            size_t out = ((size_t)oy * Z8_BIRD_REFINE_IN_W + ox) * 3u;
            dst_rgb[out + 0u] = (uint8_t)z8_br_sample_rgb(frame, frame_w,
                                                          frame_h, stride, 0u, sx, sy);
            dst_rgb[out + 1u] = (uint8_t)z8_br_sample_rgb(frame, frame_w,
                                                          frame_h, stride, 1u, sx, sy);
            dst_rgb[out + 2u] = (uint8_t)z8_br_sample_rgb(frame, frame_w,
                                                          frame_h, stride, 2u, sx, sy);
        }
    }
    return Z8_BR_OK;
}

int32_t z8_bird_refine_crop_nv12(const uint8_t *y_plane,
                                 const uint8_t *uv_plane, uint32_t frame_w,
                                 uint32_t frame_h, uint32_t y_stride,
                                 uint32_t uv_stride,
                                 const z8_roi_box_t *box, uint8_t *dst_rgb)
{
    int64_t x0;
    int64_t y0;
    int64_t x1;
    int64_t y1;
    int64_t sw;
    int64_t sh;
    uint32_t uv_w;
    uint32_t uv_h;
    uint32_t oy;
    uint32_t ox;
    int32_t rc;

    if (y_plane == NULL || uv_plane == NULL || dst_rgb == NULL ||
        y_stride < frame_w || (frame_w & 1u) != 0u || (frame_h & 1u) != 0u) {
        return Z8_BR_ERR_ARG;
    }
    uv_w = frame_w / 2u;
    uv_h = frame_h / 2u;
    if (uv_stride < uv_w * 2u) {
        return Z8_BR_ERR_ARG;
    }
    rc = z8_br_clamp_box(box, frame_w, frame_h, &x0, &y0, &x1, &y1);
    if (rc != Z8_BR_OK) {
        z8_br_fill_black(dst_rgb);
        return rc;
    }
    sw = x1 - x0;
    sh = y1 - y0;
    for (oy = 0u; oy < Z8_BIRD_REFINE_IN_H; ++oy) {
        int64_t sy = y0 + ((int64_t)(2u * oy + 1u) * sh) / (2 * Z8_BIRD_REFINE_IN_H);
        for (ox = 0u; ox < Z8_BIRD_REFINE_IN_W; ++ox) {
            int64_t sx = x0 + ((int64_t)(2u * ox + 1u) * sw) / (2 * Z8_BIRD_REFINE_IN_W);
            uint32_t y;
            uint32_t u;
            uint32_t v;
            int32_t c;
            int32_t d;
            int32_t e;
            int32_t r;
            int32_t g;
            int32_t b;
            size_t out = ((size_t)oy * Z8_BIRD_REFINE_IN_W + ox) * 3u;
            y = z8_br_sample_plane(y_plane, frame_w, frame_h, y_stride, sx, sy);
            u = z8_br_sample_uv(uv_plane, uv_w, uv_h, uv_stride, 0u, sx / 2, sy / 2);
            v = z8_br_sample_uv(uv_plane, uv_w, uv_h, uv_stride, 1u, sx / 2, sy / 2);
            c = (int32_t)y - 16;
            d = (int32_t)u - 128;
            e = (int32_t)v - 128;
            r = (298 * c + 409 * e + 128) >> 8;
            g = (298 * c - 100 * d - 208 * e + 128) >> 8;
            b = (298 * c + 516 * d + 128) >> 8;
            if (r < 0) {
                r = 0;
            } else if (r > 255) {
                r = 255;
            }
            if (g < 0) {
                g = 0;
            } else if (g > 255) {
                g = 255;
            }
            if (b < 0) {
                b = 0;
            } else if (b > 255) {
                b = 255;
            }
            dst_rgb[out + 0u] = (uint8_t)r;
            dst_rgb[out + 1u] = (uint8_t)g;
            dst_rgb[out + 2u] = (uint8_t)b;
        }
    }
    return Z8_BR_OK;
}

static int32_t z8_br_round_div_signed(int64_t numerator, int64_t denominator)
{
    int64_t value;
    if (denominator == 0) {
        return 0;
    }
    if (denominator < 0) {
        numerator = -numerator;
        denominator = -denominator;
    }
    if (numerator >= 0) {
        value = (numerator + denominator / 2) / denominator;
    } else {
        value = -((-numerator + denominator / 2) / denominator);
    }
    return (int32_t)value;
}

static int32_t z8_br_delta_q16(const int32_t *values, int32_t count, int32_t index)
{
    int64_t previous;
    int64_t peak;
    int64_t following;
    int64_t denominator;
    int64_t numerator;
    int64_t delta;
    if (index <= 0 || index >= count - 1) {
        return 0;
    }
    previous = values[index - 1];
    peak = values[index];
    following = values[index + 1];
    denominator = previous - 2 * peak + following;
    if (denominator >= 0) {
        return 0;
    }
    numerator = previous - following;
    delta = z8_br_round_div_signed(numerator * 65536, 2 * denominator);
    if (delta < -32768) {
        delta = -32768;
    } else if (delta > 32768) {
        delta = 32768;
    }
    return (int32_t)delta;
}

static int32_t z8_br_bin_centre_q16(int32_t index, int32_t bins)
{
    return z8_br_round_div_signed((int64_t)(2 * index + 1) * 32768, bins);
}

static uint32_t z8_br_argmax(const int32_t *values, int32_t count)
{
    uint32_t best = 0u;
    int32_t best_value = values[0];
    int32_t i;
    for (i = 1; i < count; ++i) {
        if (values[i] > best_value) {
            best_value = values[i];
            best = (uint32_t)i;
        }
    }
    return best;
}

static int32_t z8_br_peak_axis(const int32_t *values, int32_t count,
                               int32_t *curvature, int32_t *margin)
{
    uint32_t index = z8_br_argmax(values, count);
    int32_t top = values[index];
    int32_t neighbour = top;
    int32_t second = 0;
    int32_t neighbour_count = 0;
    int32_t other_count = 0;
    int32_t i;

    for (i = 0; i < count; ++i) {
        if ((uint32_t)i == index) {
            continue;
        }
        if ((uint32_t)i + 1u == index || (uint32_t)i == index + 1u) {
            if (neighbour_count == 0 || values[i] > neighbour) {
                neighbour = values[i];
            }
            neighbour_count += 1;
        } else {
            if (other_count == 0 || values[i] > second) {
                second = values[i];
            }
            other_count += 1;
        }
    }
    *curvature = top - (neighbour_count != 0 ? neighbour : top);
    *margin = other_count != 0 ? top - second : top;
    return Z8_BR_OK;
}

int32_t z8_bird_refine_run_roi(const uint8_t *rgb96, uint8_t *scratch,
                               size_t scratch_len,
                               z8_bird_refine_result_t *out)
{
    z8ai_info_t info;
    z8ai_trace_t trace;
    int32_t logits[Z8_BIRD_REFINE_OUT_DIM];
    uint32_t ix;
    uint32_t iy;
    int32_t curvature_x;
    int32_t margin_x;
    int32_t curvature_y;
    int32_t margin_y;
    int32_t x_q16;
    int32_t y_q16;
    int32_t rc;

    if (rgb96 == NULL || scratch == NULL || out == NULL) {
        return Z8_BR_ERR_ARG;
    }
    rc = z8ai_validate(z8ai_bird_refine_v21_blob, Z8_BIRD_REFINE_BLOB_BYTES, &info);
    if (rc != Z8AI_OK || info.in_w != Z8_BIRD_REFINE_IN_W ||
        info.in_h != Z8_BIRD_REFINE_IN_H || info.in_c != Z8_BIRD_REFINE_IN_C ||
        info.out_dim != Z8_BIRD_REFINE_OUT_DIM ||
        info.scratch_bytes > scratch_len ||
        info.scratch_bytes > Z8_BIRD_REFINE_SCRATCH_BYTES) {
        return Z8_BR_ERR_BLOB;
    }
    if (scratch_len < Z8_BIRD_REFINE_SCRATCH_BYTES) {
        return Z8_BR_ERR_SCRATCH;
    }
    rc = z8ai_infer(z8ai_bird_refine_v21_blob, Z8_BIRD_REFINE_BLOB_BYTES, rgb96,
                    logits, scratch, scratch_len, &trace);
    if (rc != Z8AI_OK) {
        return Z8_BR_ERR_BLOB;
    }
    ix = z8_br_argmax(&logits[2], 48);
    iy = z8_br_argmax(&logits[2 + 48], 32);
    x_q16 = z8_br_bin_centre_q16((int32_t)ix, 48) +
            z8_br_round_div_signed(z8_br_delta_q16(&logits[2], 48, (int32_t)ix), 48);
    y_q16 = z8_br_bin_centre_q16((int32_t)iy, 32) +
            z8_br_round_div_signed(z8_br_delta_q16(&logits[2 + 48], 32, (int32_t)iy), 32);
    z8_br_peak_axis(&logits[2], 48, &curvature_x, &margin_x);
    z8_br_peak_axis(&logits[2 + 48], 32, &curvature_y, &margin_y);
    out->status = Z8_BR_OK;
    out->bird_logit_q12 = logits[0];
    out->vis_logit_q12 = logits[1];
    out->x_q16 = x_q16;
    out->y_q16 = y_q16;
    out->x_q12 = (uint32_t)z8_br_clamp_u32(((int64_t)x_q16 + 8) >> 4, 0u, 4096u);
    out->y_q12 = (uint32_t)z8_br_clamp_u32(((int64_t)y_q16 + 8) >> 4, 0u, 4096u);
    out->peak_curvature_q12 = curvature_x < curvature_y ? curvature_x : curvature_y;
    out->peak_margin_q12 = margin_x < margin_y ? margin_x : margin_y;
    out->peak_gate = (uint32_t)(out->peak_curvature_q12 >= Z8_BIRD_REFINE_PEAK_GATE_Q12 &&
                                out->peak_margin_q12 >= Z8_BIRD_REFINE_PEAK_GATE_Q12);
    out->output_crc32 = trace.output_checksum;
    out->out_dim = info.out_dim;
    for (ix = 0u; ix < Z8_BIRD_REFINE_OUT_DIM; ++ix) {
        out->outputs[ix] = logits[ix];
    }
    return Z8_BR_OK;
}

int32_t z8_bird_refine_apply_safe_policy(const z8_bird_refine_result_t *result,
                                         const z8_roi_map_t *roi,
                                         const z8_pcnnp_lock_t *lock,
                                         z8_safe_decision_t *decision)
{
    int32_t eye_x;
    int32_t eye_y;
    uint32_t present;
    uint32_t gate;

    if (result == NULL || roi == NULL || lock == NULL || decision == NULL ||
        roi->frame_w == 0u || roi->frame_h == 0u || roi->w_q16 <= 0 ||
        roi->h_q16 <= 0) {
        return Z8_BR_ERR_ARG;
    }
    present = (lock->present != 0u && lock->slot3_score >= 801u) ? 1u : 0u;
    gate = result->peak_gate != 0u ? 1u : 0u;
    eye_x = 0;
    eye_y = 0;
    decision->locked = 0u;
    decision->refined = 0u;
    decision->recovered = 0u;
    decision->used_raw = 0u;
    decision->eye_x_q16 = 0;
    decision->eye_y_q16 = 0;

    if (present != 0u) {
        decision->locked = 1u;
        if (result->bird_logit_q12 >= Z8_BIRD_REFINE_REFINE_LOGIT_Q12 && gate != 0u) {
            eye_x = roi->x0_q16 + (int32_t)(((int64_t)result->x_q16 * roi->w_q16 + 32768) >> 16);
            eye_y = roi->y0_q16 + (int32_t)(((int64_t)result->y_q16 * roi->h_q16 + 32768) >> 16);
            decision->refined = 1u;
            decision->eye_x_q16 = eye_x;
            decision->eye_y_q16 = eye_y;
        } else {
            decision->used_raw = 1u;
            decision->eye_x_q16 = lock->raw_x_q16;
            decision->eye_y_q16 = lock->raw_y_q16;
        }
        return Z8_BR_OK;
    }

    if (result->bird_logit_q12 >= Z8_BIRD_REFINE_RECOVER_LOGIT_Q12 && gate != 0u) {
        eye_x = roi->x0_q16 + (int32_t)(((int64_t)result->x_q16 * roi->w_q16 + 32768) >> 16);
        eye_y = roi->y0_q16 + (int32_t)(((int64_t)result->y_q16 * roi->h_q16 + 32768) >> 16);
        decision->locked = 1u;
        decision->recovered = 1u;
        decision->eye_x_q16 = eye_x;
        decision->eye_y_q16 = eye_y;
    }
    return Z8_BR_OK;
}

__attribute__((section(".text.entry"), used, noinline))
int32_t z8_bird_refine_selftest_entry(const uint8_t *rgb96, uint8_t *scratch,
                                      size_t scratch_len,
                                      z8_bird_refine_result_t *out)
{
    z8_bird_refine_info_t info;
    int32_t rc;
    if (out == NULL) {
        return Z8_BR_ERR_ARG;
    }
    rc = z8_bird_refine_info(&info);
    if (rc != Z8_BR_OK) {
        out->status = rc;
        return rc;
    }
    rc = z8_bird_refine_run_roi(rgb96, scratch, scratch_len, out);
    out->status = rc;
    return rc;
}
