/* 04.56.00 R21: stationary AF-C zero-velocity servo (pure GPR).
 *
 * Stock 0x40E0E810 is the single decision point of the 100 Hz still-photo
 * AF-C stationary servo:
 *
 *   w8  = abs(signed defocus) Q8 um
 *   w9  = live focusing aperture F in Q8 (F * 256)
 *   [sp+0x20] = signed defocus Q8 um
 *   x25 = 0xA037DBA50; [x25+0x20] = current timestamp in milliseconds
 *
 * The trampoline saves every GPR, calls z8p_static_af_decide(), and then:
 *   HOLD   -> 0x40E0E820 (stock hold exit)
 *   PASS   -> 0x40E0EA40 (1.0x stock full-speed drive, zero delay)
 *   DAMPED -> 0x40E0EA5C (after a 3/8 or 5/8 micro-step is written)
 *   STOCK  -> replay `cmp w9,#0x2d4; b 0x40E0E814` (100% stock logic)
 *
 * The control block is read only after magic == Z8P_CTRL_MAGIC, so a boot
 * that reaches 0x40E0E530 before probe init always takes the stock path.
 * No floating point, no SIMD, no integer division, no writable data.
 */
#include "z8_probe.h"
#include "z8_probe_static_af.h"

#ifdef Z8_PROBE_HOST_TEST
extern uint8_t z8p_test_control[16384];
#define SA_CTRL ((z8p_control_t *)(void *)z8p_test_control)
#else
#define SA_CTRL ((z8p_control_t *)(uintptr_t)Z8P_CONTROL_VA)
#endif

#define SA_DB_MIN      0x0A00u   /* 10.0 um */
#define SA_DB_MAX      0x2000u   /* 32.0 um */
#define SA_DB_SAFE     0x0F00u   /* 15.0 um */
#define SA_DB_LOW_STOCK 0x0500u  /*  5.0 um stock for f < f/2.8 */
#define SA_DB_HIGH_STOCK 0x0F00u /* 15.0 um stock for f >= f/2.8 */
#define SA_F28_Q8      0x02D4u   /* f/2.8 * 256 */
#define SA_F64_Q8      0x4000u   /* f/64  * 256, implausible above this */
#define SA_AGREE_MS    80u

static inline __attribute__((always_inline))
uint32_t sa_deadband(uint32_t f_q8)
{
    uint32_t stock_db;
    uint32_t db;

    if (f_q8 == 0u || f_q8 > SA_F64_Q8)
        return SA_DB_SAFE;

    stock_db = (f_q8 < SA_F28_Q8) ? SA_DB_LOW_STOCK : SA_DB_HIGH_STOCK;

    /* 5.0 * F in Q8 um.  f_q8 <= 0x4000, so the product cannot overflow. */
    db = f_q8 * 5u;
    if (db < SA_DB_MIN)
        db = SA_DB_MIN;
    if (db > SA_DB_MAX)
        db = SA_DB_MAX;
    if (db < stock_db)
        db = stock_db;
    return db;
}

/* Host-test entry point only: the firmware decision path inlines sa_deadband
 * and the unreferenced wrapper is dropped by --gc-sections. */
uint32_t z8p_static_af_deadband(uint32_t f_q8)
{
    return sa_deadband(f_q8);
}

int z8p_static_af_decide(uint32_t abs_err_q8, int32_t signed_err_q8,
                         uint32_t f_q8, uint32_t cur_ms)
{
    z8p_control_t *c = SA_CTRL;
    uint32_t db;
    uint32_t big;
    uint32_t elapsed;
    int32_t cur_sign;

    /* Fail safe to the exact stock decision until the probe has initialised
     * its control page.  c itself is the fixed RW alias and is always mapped
     * on the live firmware; only the magic gate decides. */
    if (c == 0 || c->magic != Z8P_CTRL_MAGIC)
        return Z8P_STATIC_AF_STOCK;

    /* R22: a fresh Hook #4 decision invalidates the single-frame mutual
     * exclusion flag.  z8p_static_af_damp() sets it again only when this frame
     * actually produces a damped target. */
    c->r16.static_af_damped_flag = 0u;

    db = sa_deadband(f_q8);

    if (signed_err_q8 > 0)
        cur_sign = 1;
    else if (signed_err_q8 < 0)
        cur_sign = -1;
    else
        cur_sign = 0;

    /* Case 1: inside the continuous aperture-linked deadband. */
    if (abs_err_q8 <= db || cur_sign == 0) {
        c->r16.static_af_sign = 0;
        return Z8P_STATIC_AF_HOLD;
    }

    /* Case 2: large error -> stock full-speed drive with zero delay.
     * ((db * 5) >> 1) is floor(2.5 * db); db <= 0x2000, no overflow. */
    big = (db * 5u) >> 1;
    if (abs_err_q8 >= big) {
        c->r16.static_af_sign = (int8_t)cur_sign;
        c->r16.static_af_ms = cur_ms;
        return Z8P_STATIC_AF_PASS;
    }

    /* Case 3: micro error.  Require two consecutive frames with the same
     * sign no more than 80 ms apart (uint32_t subtraction wraps correctly). */
    elapsed = cur_ms - c->r16.static_af_ms;
    {
        int agreed = (c->r16.static_af_sign == (int8_t)cur_sign) &&
                     (elapsed <= SA_AGREE_MS);
        c->r16.static_af_sign = (int8_t)cur_sign;
        c->r16.static_af_ms = cur_ms;
        return agreed ? Z8P_STATIC_AF_DAMPED : Z8P_STATIC_AF_HOLD;
    }
}

/* R22 shared damping primitive.  One copy serves Hook #4 (gain 3 or 5) and
 * Hook #9 (gain 4 or 3), keeping the first-cave footprint below 128 KiB. */
int32_t z8p_af_damp_gain(int32_t target_pos, int32_t cur_pos,
                         uint32_t gain_num)
{
    int64_t delta = (int64_t)target_pos - (int64_t)cur_pos;
    int64_t mag;
    int64_t step;
    int64_t out;

    if (delta == 0)
        return target_pos;

    mag = (delta > 0) ? delta : -delta;

    /* nearest-integer mag * gain / 8, zero division, zero FP */
    step = (mag * (int64_t)gain_num + 4) >> 3;
    if (step < 1)
        step = 1;
    if (step > mag)
        step = mag;

    out = (delta > 0) ? ((int64_t)cur_pos + step)
                      : ((int64_t)cur_pos - step);
    return (int32_t)out;
}

int32_t z8p_static_af_damp(int32_t target_pos, int32_t cur_pos,
                           uint32_t mount)
{
    z8p_control_t *c = SA_CTRL;
    uint32_t gain_num = (mount == 3u) ? 3u : 5u;   /* FTZ : Native/Viltrox */
    int32_t out = z8p_af_damp_gain(target_pos, cur_pos, gain_num);

    /* Only this exact call produces a Hook #4 damped target; the assembly
     * trampoline's NULL-prediction fallback never reaches here. */
    if (c != 0 && c->magic == Z8P_CTRL_MAGIC)
        c->r16.static_af_damped_flag = 1u;
    return out;
}

/* R22b: one shared copy of the Hook #9 command/velocity write. */
void z8p_af_apply_damped(z8p_servo_out_arg_t *arg, uint32_t op,
                         int32_t damped, volatile int32_t *hist,
                         uint64_t mnt)
{
    uint32_t mount;

    arg->cmd[1] = damped;
    hist[1] = damped;

    if (op == 3u) {
        /* Predictive velocity tracking: kill the old direction's lead so the
         * brake cannot be overridden by the predictor. */
        arg->cmd[0] = 0;
        hist[0] = 0;

        /* Mount record is NULL-guarded; default 1 (Native/Viltrox Z). */
        mount = 1u;
        if (mnt != 0u)
            mount = *(volatile uint32_t *)(uintptr_t)(mnt + 0x2cu);
        *arg->drive_op = (mount == 3u) ? 2u : 4u;
    }
}
