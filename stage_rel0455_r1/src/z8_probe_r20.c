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

int z8p_r20_l5_eye(int32_t qx, int32_t qy, uint32_t x0, uint32_t y0,
                   uint32_t rw, uint32_t rh, uint32_t *ex, uint32_t *ey)
{
    uint32_t fx, fy, x, y, ndx, ndy;

    if (qx < 0 || qy < 0 || (uint32_t)qx > R20_L5_DENOM ||
        (uint32_t)qy > R20_L5_DENOM) {
        return 0;
    }
    /* (((q * side) + 98304) >> 16) / 3 without a divide: 0xAAAB >> 17 is
     * the exact 1/3 magic for the 0..4096 output range. */
    ndx = (uint32_t)(((uint64_t)(uint32_t)qx * rw + 98304u) >> 16);
    ndy = (uint32_t)(((uint64_t)(uint32_t)qy * rh + 98304u) >> 16);
    fx = (ndx * 43691u) >> 17;
    fy = (ndy * 43691u) >> 17;
    x = x0 + fx;
    y = y0 + fy;
    if (x < x0 || x >= x0 + rw || y < y0 || y >= y0 + rh) return 0;
    if (x >= 8256u || y >= 5504u) return 0;
    if (ex != 0) *ex = x;
    if (ey != 0) *ey = y;
    return 1;
}
