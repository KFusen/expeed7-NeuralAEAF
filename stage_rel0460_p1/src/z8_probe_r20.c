/* Phase R20 pure-GPR geometry.  See z8_probe_r20.h. */
#include <stdint.h>

#include "z8_probe_r20.h"

#define R20_L5_DENOM ((uint64_t)48u * 4096u)

void z8p_r20_map_preview(uint32_t cx, uint32_t cy,
                         uint32_t *px, uint32_t *py)
{
    uint32_t x = (cx * 127u + 512u) >> 10;
    uint32_t y = (cy * 253u + 1024u) >> 11;

    if (x > 1023u) x = 1023u;
    if (y > 679u) y = 679u;
    if (px != 0) *px = x;
    if (py != 0) *py = y;
}

/* 04.60.00 BUG #1 fix: (x0,y0,rw,rh) are 1024x680 PREVIEW crop pixels (the
 * exact coordinate space of the land5 48x48 sampler), while the returned eye
 * must be a FULL-SENSOR 8256x5504 coordinate for the P4 writeback.
 *
 * Preview position in Q8 (1/256 px), exact and division-free:
 *   px_q8 = x0*256 + qx*rw/768
 *   ((qx * rw) >> 8) * 43691 >> 17 == floor(qx*rw/768)
 * because 43691/2^17 = 1/3 exactly enough for the 0..rw*256 range and the
 * intermediate fits in 64 bits (qx <= 196608, rw <= 1024).
 *
 * Preview Q8 -> full sensor (zero division):
 *   x = (px_q8 * 129 + 2048) >> 12     (8256/(1024*256) = 129/4096)
 *   y = (py_q8 * 33154 + 524288) >> 20 (5504/(680*256) = 33154/1048576,
 *                                       error < 0.1 px)
 * The old code returned x0 + fx (still 8x too small) and then the caller
 * compared it against ~4000-px full-sensor P4 centres, rejecting 100% of the
 * real Z8 runs. */
int z8p_r20_l5_eye(int32_t qx, int32_t qy, uint32_t x0, uint32_t y0,
                   uint32_t rw, uint32_t rh, uint32_t *ex, uint32_t *ey)
{
    uint32_t px_q8, py_q8, x, y;

    if (qx < 0 || qy < 0 || (uint32_t)qx > R20_L5_DENOM ||
        (uint32_t)qy > R20_L5_DENOM) {
        return 0;
    }
    if (rw == 0u || rh == 0u || x0 + rw > 1024u || y0 + rh > 680u) return 0;
    px_q8 = (x0 << 8) +
            (uint32_t)((((uint64_t)(uint32_t)qx * rw >> 8) * 43691ull) >> 17);
    py_q8 = (y0 << 8) +
            (uint32_t)((((uint64_t)(uint32_t)qy * rh >> 8) * 43691ull) >> 17);
    x = (uint32_t)(((uint64_t)px_q8 * 129ull + 2048ull) >> 12);
    y = (uint32_t)(((uint64_t)py_q8 * 33154ull + 524288ull) >> 20);
    if (x >= 8256u || y >= 5504u) return 0;
    if (ex != 0) *ex = x;
    if (ey != 0) *ey = y;
    return 1;
}
