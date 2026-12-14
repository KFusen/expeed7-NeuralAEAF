/* 04.56.00 R22: Hook #9 far-to-near overshoot reversal brake.
 *
 * Hook #9 is the single unified drive exit of the 100 Hz still-photo AF-C
 * servo 0x40E0E530, immediately before Nikon's official focus-limiter clamp
 * 0x40E0F0D8.  The stock call is:
 *
 *   0x40E0EB24  add x0, sp, #0x20       arg = &{cmd, drive_op, speed_limit}
 *   0x40E0EB28  stp x19, x23, [sp, #0x20]
 *   0x40E0EB2C  str x24, [sp, #0x30]
 *   0x40E0EB30  bl  0x40E0F0D8          <- displaced (0x9400016A)
 *   0x40E0EB34  mov w0, #1; b 0x40E0E6CC
 *
 * The trampoline preserves the BL return address, calls this pure-GPR hook and
 * tail-branches the stock clamp, which returns to 0x40E0EB34 exactly as stock.
 * No FP/SIMD, no division, no writable .data/.bss.
 */
#ifndef Z8_PROBE_REV_H
#define Z8_PROBE_REV_H

#include <stdint.h>

typedef struct z8p_servo_out_arg {
    volatile int32_t  *cmd;          /* [0]=cmd_vel [1]=target [2]=ts      */
    volatile uint32_t *drive_op;     /* 0/1 HOLD, 2 FTZ, 3 predict, 4 Z     */
    uint64_t           speed_limit;  /* untouched                           */
} z8p_servo_out_arg_t;

void z8p_rev_brake_hook(z8p_servo_out_arg_t *arg);

#endif /* Z8_PROBE_REV_H */
