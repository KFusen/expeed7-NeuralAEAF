/* 04.56.00 R22: Hook #9 far-to-near overshoot reversal brake.
 *
 * Reversal timing is based only on the current target direction and the exact
 * uint32_t millisecond clock already used by 0x40E0E530.  A unidirectional
 * jump, a continuous BIF pan, or the first move is returned byte-for-byte
 * untouched (1.0x).  Only the first few frames after a targeted direction
 * reversal are damped; two consecutive same-direction frames clear the brake
 * immediately, so a deliberate Far->Near->Far recovery resumes full speed.
 *
 * Single-frame mutual exclusion with Hook #4 (0x40E0E810): Hook #4 sets
 * c->r16.static_af_damped_flag when it actually produces a damped target.
 * Hook #9 then returns untouched for that same frame (never doubles the
 * damping) and clears the flag.
 */
#include "z8_probe.h"
#include "z8_probe_rev.h"
#include "z8_probe_static_af.h"
#include "z8_probe_np2k.h"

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

#define RB_WINDOW_MS 350u
#define RB_COUNT_MAX 8u
/* 04.64.00 Fix #4: encoder counts.  A genuine far-to-near hunting overshoot
 * reverses by far more than 12 counts; a 1..11-count jitter reversal is lens
 * micro-noise, so it must never halve the step or wipe the op==3 predictor. */
#define RB_MIN_DELTA 12

void z8p_rev_brake_hook(z8p_servo_out_arg_t *arg)
{
    z8p_control_t *c = RB_CTRL;
    volatile int32_t *hist;
    uint32_t op;
    uint32_t cur_ms;
    uint32_t elapsed;
    uint32_t gain_num;
    uint64_t mnt;
    uint32_t mount;
    int32_t cur_pos;
    int32_t target_pos;
    int64_t delta;
    int8_t cur_dir;
    int is_rev;
    int32_t damped;

    if (arg == 0 || arg->cmd == 0 || arg->drive_op == 0 ||
        c == 0 || c->magic != Z8P_CTRL_MAGIC)
        return;

    op = *arg->drive_op;
    z8p_ppl_count(Z8P_PPLC_H9CALLS);
    if (op == 3u) z8p_ppl_count(Z8P_PPLC_H9OP3);
    if (op != 2u && op != 3u && op != 4u) {
        /* HOLD frame: never let a stale Hook #4 flag leak into a later frame. */
#if Z8P_NP2K_ENABLED && !defined(Z8P_REV_STANDALONE_TEST)
        {
            z8p_np2k_ipu_probe_t *ipp = z8p_np2k_ipu_probe();
            if (ipp != 0) {
                ipp->h9_drive_op = op;
                ipp->h9_tgt_pos = arg->cmd[1];
#ifndef Z8_PROBE_HOST_TEST
                ipp->h9_cur_pos = *(volatile int32_t *)(uintptr_t)0xA037D1F20ull;
#else
                ipp->h9_cur_pos = RB_POS();
#endif
                ipp->h9_cur_ms = RB_CUR_MS;
                ipp->h9_seq++;
            }
        }
#endif
        c->r16.static_af_damped_flag = 0u;
        return;
    }

    cur_ms = RB_CUR_MS;
    cur_pos = RB_POS();
    target_pos = arg->cmd[1];
#if Z8P_NP2K_ENABLED && !defined(Z8P_REV_STANDALONE_TEST)
    {
        z8p_np2k_ipu_probe_t *ip = z8p_np2k_ipu_probe();
        if (ip != 0) {
            ip->h9_cur_pos = cur_pos;
            ip->h9_tgt_pos = target_pos;
            ip->h9_drive_op = op;
            ip->h9_cur_ms = cur_ms;
            ip->h9_seq++;
        }
    }
#endif
    delta = (int64_t)target_pos - (int64_t)cur_pos;
    if (delta == 0) {
        c->r16.static_af_damped_flag = 0u;
        return;
    }

    cur_dir = (delta > 0) ? 1 : -1;

    if (c->r16.static_af_damped_flag != 0u) {
        /* Hook #4 already applied the micro-step in this frame.  Consume the
         * flag and update reversal history without touching cmd / hist. */
        c->r16.static_af_damped_flag = 0u;
        c->r16.rev_last_dir = cur_dir;
        c->r16.rev_last_ms = cur_ms;
        return;
    }

#if Z8P_NP2K_ENABLED && !defined(Z8P_REV_STANDALONE_TEST)
    /* 04.78 people-clean-af + Rev9 bird-clean-af: in People mode
     * (mode_2c94 == 2) or Bird mode (mode_2c94 == 5) bypass the perched-bird
     * far-to-near overshoot reversal brake unconditionally and return 1.0x
     * full stock Nikon predictive AF-C lens speed, leaving op==3
     * cmd[0]/hist[0] untouched.  Animal/uninitialised modes keep the proven
     * reversal brake. */
    if (c->np2k_dual.mode_2c94 == 2u || c->np2k_dual.mode_2c94 == 5u) {
        c->r16.rev_last_dir = cur_dir;
        c->r16.rev_last_ms = cur_ms;
        c->r16.rev_count = 0u;
        c->r16.rev_same_streak = 0u;
        return;
    }
#endif

    /* uint32_t subtraction is wrap-safe. */
    elapsed = cur_ms - c->r16.rev_last_ms;
    is_rev = (c->r16.rev_last_dir != 0) &&
             (c->r16.rev_last_dir == (int8_t)(-cur_dir)) &&
             (elapsed <= RB_WINDOW_MS);

    if (is_rev) {
        /* 04.64.00 Fix #4 micro-reversal floor: |delta| < 12 encoder counts
         * is lens micro-noise, not a hunting overshoot.  Return the frame
         * byte-for-byte untouched (1.0x, op==3 cmd[0]/hist[0] preserved) and
         * only refresh the direction / timestamp history. */
        int64_t ad = (delta < 0) ? -delta : delta;
        if (ad < (int64_t)RB_MIN_DELTA) {
            c->r16.rev_last_dir = cur_dir;
            c->r16.rev_last_ms = cur_ms;
            z8p_ppl_count(Z8P_PPLC_H9MICRO);
            return;
        }
    }

    if (!is_rev) {
        if (c->r16.rev_last_dir == cur_dir && elapsed <= RB_WINDOW_MS) {
            if (c->r16.rev_same_streak < 255u)
                c->r16.rev_same_streak++;
            if (c->r16.rev_same_streak >= 2u)
                c->r16.rev_count = 0u;
        } else {
            c->r16.rev_count = 0u;
            c->r16.rev_same_streak = 0u;
        }
        c->r16.rev_last_dir = cur_dir;
        c->r16.rev_last_ms = cur_ms;
        return;                       /* 1.0x, full velocity prediction */
    }

    c->r16.rev_same_streak = 0u;
    if (c->r16.rev_count < RB_COUNT_MAX)
        c->r16.rev_count++;
    c->r16.rev_last_dir = cur_dir;
    c->r16.rev_last_ms = cur_ms;

    /* 1st reversal 4/8 = 0.50x; 2nd+ consecutive 3/8 = 0.375x. */
    gain_num = (c->r16.rev_count == 1u) ? 4u : 3u;
    damped = z8p_af_damp_gain(target_pos, cur_pos, gain_num);
    arg->cmd[1] = damped;
    z8p_ppl_count(Z8P_PPLC_H9BRAKE);

    hist = RB_HIST();
    hist[1] = damped;

    if (op == 3u) {
        /* Predictive velocity tracking: kill the old direction's lead so the
         * brake cannot be overridden by the predictor. */
        arg->cmd[0] = 0;
        hist[0] = 0;

        /* Mount record is NULL-guarded; default 1 (Native/Viltrox Z). */
        mnt = RB_MNT_PTR;
        mount = 1u;
        if (mnt != 0u)
            mount = *(volatile uint32_t *)(uintptr_t)(mnt + 0x2cu);
        *arg->drive_op = (mount == 3u) ? 2u : 4u;
    }
}
