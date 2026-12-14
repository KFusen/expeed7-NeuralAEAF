/* 04.57.00 R22b: Hook #9 Smith-predictor in-flight estimator with a
 * small-overshoot-gated 50/60 ms settling brake.
 *
 * A direction reversal inside the widened 500 ms window is still evaluated on
 * integer GPR state only.  A deliberate large reversal (mag > prev_peak/2) is
 * damped for the reversal frame and then released to 1.0x immediately; a
 * small overshoot (mag <= prev_peak/2) or any 2nd+ consecutive reversal arms a
 * short settling window (50 ms first, 60 ms repeat).  Inside that window the
 * commanded target from the previous 100 Hz tick is used as a Smith-predictor
 * in-flight position: only the half of the still-unrealised travel is
 * re-solved, and never beyone [cur_pos, target_pos].  An escape hatch cancels
 * the window at once when the target jumps away (mag > init + init/4 + 16).
 *
 * Single-frame mutual exclusion with Hook #4 (0x40E0E810): Hook #4 sets
 * c->r16.static_af_damped_flag when it actually produces a damped target.
 * Hook #9 then returns untouched for that same frame (never doubles the
 * damping) and clears the flag and any active brake window.
 *
 * No FP/SIMD, no integer division, no writable .data/.bss.
 */
#include "z8_probe.h"
#include "z8_probe_rev.h"
#include "z8_probe_static_af.h"

#ifdef Z8_PROBE_HOST_TEST
extern uint32_t z8p_test_rev_cur_ms;
extern uint64_t z8p_test_rev_mnt_ptr;
extern int32_t  z8p_test_rev_hist[2];
extern int32_t  z8p_test_rev_pos(void);
#define RB_CTRL  ((z8p_control_t *)(void *)z8p_test_control)
#define RB_CUR_MS (z8p_test_rev_cur_ms)
#define RB_MNT_PTR (z8p_test_rev_mnt_ptr)
#define RB_HIST() ((volatile int32_t *)(void *)z8p_test_rev_hist)
#define RB_POS()  z8p_test_rev_pos()
extern uint8_t z8p_test_control[16384];
#else
#define RB_CTRL  ((z8p_control_t *)(uintptr_t)Z8P_CONTROL_VA)
#define RB_CUR_MS (*(volatile uint32_t *)(uintptr_t)0xA037DBA70ull)
#define RB_MNT_PTR (*(volatile uint64_t *)(uintptr_t)0xA037DBA78ull)
#define RB_HIST() ((volatile int32_t *)(uintptr_t)0xA037DB940ull)
#define RB_POS()  (((int32_t (*)(void))(uintptr_t)0x40DB3F90ull)())
#endif

#define RB_WINDOW_MS 500u
#define RB_HOLD_MS_1 50u
#define RB_HOLD_MS_2 60u
#define RB_COUNT_MAX 8u

void z8p_rev_brake_hook(z8p_servo_out_arg_t *arg)
{
    z8p_control_t *c = RB_CTRL;
    uint32_t op;
    uint32_t cur_ms;
    uint32_t elapsed;
    uint32_t mag;
    uint32_t prev_peak;
    uint32_t gain_num;
    uint32_t hold_ms;
    uint64_t mag64;
    uint32_t esc_lim;
    uint64_t mnt;
    int32_t cur_pos;
    int32_t target_pos;
    int32_t damped;
    int32_t eff_pos;
    int32_t u_prev;
    int64_t delta;
    int64_t inflight;
    int64_t half_inf;
    int8_t cur_dir;
    int in_window;
    int is_rev;
    int is_small;

    if (arg == 0 || arg->cmd == 0 || arg->drive_op == 0 ||
        c == 0 || c->magic != Z8P_CTRL_MAGIC)
        return;

    op = *arg->drive_op;
    if (op != 2u && op != 3u && op != 4u) {
        /* HOLD frame: never let a stale Hook #4 flag or a brake window leak
         * into a later frame. */
        c->r16.static_af_damped_flag = 0u;
        c->r16.brake_gain = 0u;
        return;
    }

    cur_ms = RB_CUR_MS;
    cur_pos = RB_POS();
    target_pos = arg->cmd[1];
    delta = (int64_t)target_pos - (int64_t)cur_pos;
    if (delta == 0) {
        c->r16.static_af_damped_flag = 0u;
        c->r16.brake_gain = 0u;
        return;
    }

    mag64 = (delta > 0) ? (uint64_t)delta : (uint64_t)(-delta);
    mag = (mag64 > 0x7FFFFFFFull) ? 0x7FFFFFFFu : (uint32_t)mag64;
    cur_dir = (delta > 0) ? 1 : -1;

    if (c->r16.static_af_damped_flag != 0u) {
        /* Hook #4 already applied the micro-step in this frame.  Consume the
         * flag and any brake window, update reversal history without touching
         * cmd / hist: NO double damping. */
        c->r16.static_af_damped_flag = 0u;
        c->r16.brake_gain = 0u;
        c->r16.rev_last_dir = cur_dir;
        c->r16.rev_last_ms = cur_ms;
        c->r16.rev_last_cmd_target = target_pos;
        if (mag > c->r16.rev_run_peak)
            c->r16.rev_run_peak = mag;
        return;
    }

    /* uint32_t subtraction is wrap-safe. */
    elapsed = cur_ms - c->r16.rev_last_ms;
    in_window = (c->r16.rev_last_dir != 0) && (elapsed <= RB_WINDOW_MS);
    is_rev = in_window && (c->r16.rev_last_dir == (int8_t)(-cur_dir));

    /* ---- Branch 1: active settling-brake window continuation ---------- */
    if (c->r16.brake_gain != 0u && !is_rev) {
        if (cur_dir == c->r16.brake_dir &&
            (int32_t)(c->r16.rev_brake_until_ms - cur_ms) >= 0) {
            /* Escape hatch B: the target jumped away from the settling
             * overshoot.  Release everything at 1.0x immediately. */
            /* Both operands are already clamped to 31 bits, so this sum is
             * exact in uint32_t and the compare is a plain 32-bit one. */
            esc_lim = c->r16.rev_brake_init_mag +
                      (c->r16.rev_brake_init_mag >> 2) + 16u;
            if (mag > esc_lim) {
                c->r16.brake_gain = 0u;
                c->r16.rev_count = 0u;
                c->r16.rev_same_streak = 0u;
                c->r16.rev_run_peak = mag;
                c->r16.rev_last_dir = cur_dir;
                c->r16.rev_last_ms = cur_ms;
                c->r16.rev_last_cmd_target = target_pos;
                return;                 /* 1.0x full speed */
            }

            /* Smith predictor: the servo has not yet realised all of the
             * previous 100 Hz step, so solve against a position advanced by
             * half of the in-flight distance.  Strictly clamped between
             * cur_pos and target_pos by construction; zero division. */
            eff_pos = cur_pos;
            u_prev = c->r16.rev_last_cmd_target;
            if ((cur_dir > 0 && u_prev > cur_pos && u_prev < target_pos) ||
                (cur_dir < 0 && u_prev < cur_pos && u_prev > target_pos)) {
                inflight = (int64_t)u_prev - (int64_t)cur_pos;
                half_inf = (inflight >= 0) ? (inflight >> 1)
                                           : -((-inflight) >> 1);
                eff_pos = (int32_t)((int64_t)cur_pos + half_inf);
            }
            damped = z8p_af_damp_gain(target_pos, eff_pos,
                                      (uint32_t)c->r16.brake_gain);
            c->r16.rev_last_ms = cur_ms;
            c->r16.rev_last_cmd_target = damped;

            mnt = RB_MNT_PTR;
            z8p_af_apply_damped(arg, op, damped, RB_HIST(), mnt);
            return;
        }
        /* Deadline expired or brake direction mismatched: release. */
        c->r16.brake_gain = 0u;
    }

    /* ---- Branch 3: fresh direction reversal inside the 500 ms window --- */
    if (is_rev) {
        prev_peak = c->r16.rev_run_peak;
        c->r16.rev_same_streak = 0u;
        if (c->r16.rev_count < RB_COUNT_MAX)
            c->r16.rev_count++;
        gain_num = (c->r16.rev_count == 1u) ? 4u : 3u;
        is_small = (prev_peak != 0u && mag <= (prev_peak >> 1)) ||
                   (c->r16.rev_count >= 2u);
        if (is_small) {
            hold_ms = (c->r16.rev_count == 1u) ? RB_HOLD_MS_1
                                               : RB_HOLD_MS_2;
            c->r16.brake_dir = cur_dir;
            c->r16.brake_gain = (uint8_t)gain_num;
            c->r16.rev_brake_until_ms = cur_ms + hold_ms;
            c->r16.rev_brake_init_mag = mag;
        } else {
            /* Gate A: deliberate large reversal, do NOT lock a window. */
            c->r16.brake_gain = 0u;
            c->r16.rev_run_peak = mag;
        }
        damped = z8p_af_damp_gain(target_pos, cur_pos, gain_num);
        c->r16.rev_last_dir = cur_dir;
        c->r16.rev_last_ms = cur_ms;
        c->r16.rev_last_cmd_target = damped;

        mnt = RB_MNT_PTR;
        z8p_af_apply_damped(arg, op, damped, RB_HIST(), mnt);
        return;
    }

    /* ---- Branch 2: unidirectional jump / BIF / quiet restart ----------- */
    c->r16.brake_gain = 0u;
    if (in_window && c->r16.rev_last_dir == cur_dir) {
        if (c->r16.rev_same_streak < 255u)
            c->r16.rev_same_streak++;
        if (c->r16.rev_same_streak >= 2u)
            c->r16.rev_count = 0u;
        if (mag > c->r16.rev_run_peak)
            c->r16.rev_run_peak = mag;
    } else {
        c->r16.rev_count = 0u;
        c->r16.rev_same_streak = 0u;
        c->r16.rev_run_peak = mag;
    }
    c->r16.rev_last_dir = cur_dir;
    c->r16.rev_last_ms = cur_ms;
    c->r16.rev_last_cmd_target = target_pos;
    return;                             /* 1.0x + full velocity prediction */
}
