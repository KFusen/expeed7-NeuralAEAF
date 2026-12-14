/*
 * BIRD_REFINE Stage 3B guarded hook handler.
 *
 * Default path is telemetry-only and MUST NOT mutate result_x20 or
 * af_state_x19.  The only mutable memory is the RW alias telemetry/scratch/ROI
 * region.  The gated inference path is for Stage 3C end-to-end QEMU testing.
 */
#include "z8_bird_refine_hook.h"

static uint64_t z8_br_crc32(const uint8_t *data, uint32_t len)
{
    uint32_t crc = 0xFFFFFFFFu;
    uint32_t i;
    uint32_t bit;
    for (i = 0; i < len; ++i) {
        crc ^= data[i];
        for (bit = 0; bit < 8u; ++bit) {
            crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
        }
    }
    return (uint32_t)~crc;
}

static int32_t z8_br_clamp_i32(int32_t v, int32_t lo, int32_t hi)
{
    return v < lo ? lo : (v > hi ? hi : v);
}

static int32_t z8_br_bilinear_plane(const uint8_t *plane, int32_t w, int32_t h,
                                    int32_t x_q16, int32_t y_q16)
{
    int32_t x0 = x_q16 >> 16;
    int32_t y0 = y_q16 >> 16;
    int32_t fx = x_q16 & 0xFFFF;
    int32_t fy = y_q16 & 0xFFFF;
    int32_t x1;
    int32_t y1;
    uint32_t a;
    uint32_t b;
    uint32_t c;
    uint32_t d;
    uint64_t sum;
    if (x0 < 0) { x0 = 0; fx = 0; }
    if (y0 < 0) { y0 = 0; fy = 0; }
    if (x0 >= w - 1) { x0 = w - 1; fx = 0; }
    if (y0 >= h - 1) { y0 = h - 1; fy = 0; }
    x1 = x0 + (x0 + 1 < w ? 1 : 0);
    y1 = y0 + (y0 + 1 < h ? 1 : 0);
    a = plane[(uint32_t)y0 * (uint32_t)w + (uint32_t)x0];
    b = plane[(uint32_t)y0 * (uint32_t)w + (uint32_t)x1];
    c = plane[(uint32_t)y1 * (uint32_t)w + (uint32_t)x0];
    d = plane[(uint32_t)y1 * (uint32_t)w + (uint32_t)x1];
    sum = (uint64_t)a * (uint64_t)(65536 - fx) * (uint64_t)(65536 - fy);
    sum += (uint64_t)b * (uint64_t)fx * (uint64_t)(65536 - fy);
    sum += (uint64_t)c * (uint64_t)(65536 - fx) * (uint64_t)fy;
    sum += (uint64_t)d * (uint64_t)fx * (uint64_t)fy;
    return (int32_t)((sum + (1ull << 31)) >> 32);
}

int32_t z8_br_crop_planar_chw(const uint8_t *planar, uint32_t w, uint32_t h,
                              const z8_roi_box_t *box, uint8_t *dst_rgb)
{
    int32_t x0;
    int32_t y0;
    int32_t x1;
    int32_t y1;
    int32_t ox;
    int32_t oy;
    uint32_t plane_size;
    if (planar == NULL || box == NULL || dst_rgb == NULL ||
        w == 0u || h == 0u) {
        return -1;
    }
    x0 = box->x0_q16;
    y0 = box->y0_q16;
    x1 = box->x1_q16;
    y1 = box->y1_q16;
    if (x1 <= x0 || y1 <= y0) {
        return -2;
    }
    plane_size = w * h;
    for (oy = 0; oy < 64; ++oy) {
        int64_t sy = (int64_t)y0 +
            ((int64_t)(2 * oy + 1) * ((int64_t)y1 - y0)) / 128;
        if (sy < 0) sy = 0;
        if (sy > ((int64_t)(h - 1) << 16)) sy = (int64_t)(h - 1) << 16;
        for (ox = 0; ox < 96; ++ox) {
            int64_t sx = (int64_t)x0 +
                ((int64_t)(2 * ox + 1) * ((int64_t)x1 - x0)) / 192;
            int32_t r;
            int32_t g;
            int32_t b;
            if (sx < 0) sx = 0;
            if (sx > ((int64_t)(w - 1) << 16)) sx = (int64_t)(w - 1) << 16;
            r = z8_br_bilinear_plane(planar, (int32_t)w, (int32_t)h,
                                     (int32_t)sx, (int32_t)sy);
            g = z8_br_bilinear_plane(planar + plane_size, (int32_t)w, (int32_t)h,
                                     (int32_t)sx, (int32_t)sy);
            b = z8_br_bilinear_plane(planar + 2u * plane_size, (int32_t)w, (int32_t)h,
                                     (int32_t)sx, (int32_t)sy);
            dst_rgb[(uint32_t)(oy * 96 + ox) * 3u + 0u] = (uint8_t)z8_br_clamp_i32(r, 0, 255);
            dst_rgb[(uint32_t)(oy * 96 + ox) * 3u + 1u] = (uint8_t)z8_br_clamp_i32(g, 0, 255);
            dst_rgb[(uint32_t)(oy * 96 + ox) * 3u + 2u] = (uint8_t)z8_br_clamp_i32(b, 0, 255);
        }
    }
    return 0;
}

static void z8_br_snapshot(z8_br_telemetry_t *t, const uint8_t *result)
{
    uint32_t slot;
    uint32_t i;
    uint8_t *dst;
    slot = t->snapshot_index % Z8_BR_SNAPSHOT_SLOTS;
    dst = t->snapshots[slot];
    for (i = 0; i < Z8_BR_RESULT_BYTES; ++i) {
        dst[i] = result[i];
    }
    t->last_snapshot_index = slot;
    t->last_snapshot_crc32 = (uint32_t)z8_br_crc32(dst, Z8_BR_RESULT_BYTES);
    t->snapshot_index = (slot + 1u) % Z8_BR_SNAPSHOT_SLOTS;
    if (t->snapshot_count < Z8_BR_SNAPSHOT_SLOTS) {
        t->snapshot_count += 1u;
    }
}

void z8_br_hook_handler(void *result_x20, void *af_state_x19)
{
    z8_br_telemetry_t *t = Z8_BR_TELEMETRY;
    const uint8_t *result = (const uint8_t *)result_x20;
    uint32_t slot;
    uint32_t hits = 0u;
    uint64_t cpacr;
    uint64_t el;
    if (t == NULL) {
        return;
    }
    if (t->magic != Z8_BR_MAGIC || t->version != Z8_BR_VERSION) {
        t->magic = Z8_BR_MAGIC;
        t->version = Z8_BR_VERSION;
        t->flags = 0u;
        t->snapshot_count = 0u;
        t->snapshot_index = 0u;
        t->last_snapshot_index = 0u;
    }
    if (t->reentry_guard != 0u) {
        return;
    }
    t->reentry_guard = 1u;
#ifdef Z8_BR_HOST_TEST
    cpacr = 0x300000u;
    el = 4u;
#else
    __asm__ volatile("mrs %0, cpacr_el1" : "=r"(cpacr));
    __asm__ volatile("mrs %0, CurrentEL" : "=r"(el));
#endif
    t->last_cpacr_el1 = cpacr;
    t->last_current_el = (el >> 2) & 3u;
    t->last_result_ptr = (uint64_t)(uintptr_t)result_x20;
    t->last_af_state_ptr = (uint64_t)(uintptr_t)af_state_x19;
    t->last_ipu_shared_base = 0xA02E90120ull;
    t->last_ipu_ctrl_block = 0xA02E901A0ull;
    t->ipu_subbufs[0] = 0xA02E90120ull;
    t->ipu_subbufs[1] = 0xA02E901A0ull;
    t->total_calls += 1u;

    if (result != NULL) {
        for (slot = 0u; slot < 7u; ++slot) {
            uint32_t base = (slot == 0u) ? 0u : (0x110u + 0x100u * (slot - 1u));
            uint8_t active = result[base + (slot == 0u ? 0x18u : 0x08u)];
            uint32_t cls = 0u;
            if (slot != 0u) {
                cls = (uint32_t)result[base + 0x14u] |
                      ((uint32_t)result[base + 0x15u] << 8) |
                      ((uint32_t)result[base + 0x16u] << 16) |
                      ((uint32_t)result[base + 0x17u] << 24);
            }
            t->slot_active[slot] = active;
            t->slot_class[slot] = cls;
            if (slot != 0u && active != 0u && cls == 6u) {
                hits += 1u;
            }
        }
        if (hits != 0u) {
            t->bird_slot_hits += hits;
            z8_br_snapshot(t, result);
        }
    }

    if ((t->flags & Z8_BR_FLAG_INFER) != 0u && t->roi_input_ptr != 0u) {
        z8_bird_refine_result_t *out = &t->infer_result;
        int32_t rc;
        t->infer_calls += 1u;
        rc = Z8_BR_ENTRY((const uint8_t *)(uintptr_t)t->roi_input_ptr,
                         Z8_BR_SCRATCH, Z8_BIRD_REFINE_SCRATCH_BYTES, out);
        t->last_status = rc;
        t->last_bird_logit_q12 = out->bird_logit_q12;
        t->last_x_q12 = (int32_t)out->x_q12;
        t->last_y_q12 = (int32_t)out->y_q12;
        t->last_output_crc32 = out->output_crc32;
        if (rc == 0 && out->status == 0) {
            t->infer_ok += 1u;
        }
    }
    t->reentry_guard = 0u;
}
