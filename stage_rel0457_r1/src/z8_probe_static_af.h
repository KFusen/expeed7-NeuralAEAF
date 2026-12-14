/* 04.57.00 R21: stationary AF-C zero-velocity servo.
 *
 * Hook #4 at 0x40E0E810 (stock `cmp w9, #0x2d4` inside the verified 100 Hz
 * still-photo AF-C stationary servo 0x40E0E530) calls these pure integer
 * helpers.  No FP/SIMD, no division, no writable .data/.bss.
 */
#ifndef Z8_PROBE_STATIC_AF_H
#define Z8_PROBE_STATIC_AF_H

#include <stdint.h>

#include "z8_probe_rev.h"

/* Decision codes returned to the assembly trampoline. */
#define Z8P_STATIC_AF_HOLD     0
#define Z8P_STATIC_AF_PASS     1
#define Z8P_STATIC_AF_DAMPED   2
#define Z8P_STATIC_AF_STOCK    3

/* Aperture-linked stationary deadband, Q8 micrometres. */
uint32_t z8p_static_af_deadband(uint32_t f_q8);

/* Update the 2-frame sign state and return one of the four codes above.
 * Returns STOCK when the probe control block is not initialised (magic). */
int z8p_static_af_decide(uint32_t abs_err_q8, int32_t signed_err_q8,
                         uint32_t f_q8, uint32_t cur_ms);

/* Shared R22 64-bit integer damping helper used by Hook #4 and Hook #9.
 * Returns cur_pos +/- nearest_integer(|target-cur| * gain_num / 8), clamped to
 * [1, |target-cur|]; delta == 0 returns target_pos unchanged. */
int32_t z8p_af_damp_gain(int32_t target_pos, int32_t cur_pos,
                         uint32_t gain_num);

/* 3/8 (FTZ) or 5/8 (Native Z / Viltrox Z) damped focus step, 1-pulse min. */
int32_t z8p_static_af_damp(int32_t target_pos, int32_t cur_pos,
                           uint32_t mount);

/* R22b shared drive-exit helper.  Applies one damped target to cmd[1]/hist[1]
 * and, for the predictive op == 3 frame, kills the old velocity lead and
 * remaps drive_op to Native/Viltrox Z op 4 or FTZ op 2.  Kept in this object
 * so Hook #9's two damped paths share one copy and stay below the cave limit. */
void z8p_af_apply_damped(z8p_servo_out_arg_t *arg, uint32_t op,
                         int32_t damped, volatile int32_t *hist,
                         uint64_t mnt);

#endif /* Z8_PROBE_STATIC_AF_H */
