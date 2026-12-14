/*
 * Phase R20 (04.54.01) pure-GPR helpers.
 *
 * This translation unit is deliberately tiny and division-free: every map is
 * a multiply-shift so the strict audit can prove `0 sdiv/udiv` in
 * z8_probe_r20.o exactly as it already does for z8_probe_r19.o.  The hot
 * hooks (b2_vis_any, highres track, land5 handoff) live in z8_probe_b2p.c;
 * this file is their shared, unit-testable integer geometry.
 */
#ifndef Z8_PROBE_R20_H
#define Z8_PROBE_R20_H

#include <stdint.h>

/* Full-sensor 8256x5504 / 8280x5520 centre -> 1024x680 LiveView pixels.
 *   px = (cx * 127 + 512) >> 10
 *   py = (cy * 253 + 1024) >> 11
 * Both are within one preview pixel across the whole frame and contain no
 * division instruction. */
void z8p_r20_map_preview(uint32_t cx, uint32_t cy,
                         uint32_t *px, uint32_t *py);

/* land5 normalized-Q12 landmark (0..4096 == [0,1] across its 48x48 input,
 * empirically verified on the real Z8 04.61.00 stream) -> FULL-SENSOR
 * 8256x5504 pixel.  (x0,y0,rw,rh) are the 1024x680 PREVIEW crop that the
 * 48x48 sampler actually consumed; the 8x preview->sensor scale is done here
 * with the exact multiply-shifts 129/4096 and 33154/1048576, never `udiv`.
 * Returns 0 when the landmark or the crop is outside the preview grid. */
int z8p_r20_l5_eye(int32_t qx, int32_t qy, uint32_t x0, uint32_t y0,
                   uint32_t rw, uint32_t rh, uint32_t *ex, uint32_t *ey);

#endif /* Z8_PROBE_R20_H */
