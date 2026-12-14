/*
 * 04.57.00 R22b host ASan/UBSan suite: Hook #9 Smith-predictor settling brake.
 *
 * Keeps the full 04.56.00 coverage (unidirectional passthrough, BIF velocity
 * tracking, first/consecutive reversals, quiet-gap reset, uint32_t wrap,
 * Hook #4 mutual exclusion, HOLD/delta-zero ignores, NULL/magic fail-safe and
 * the shared 64-bit damping helper) and adds:
 *   - small-overshoot (mag <= prev_peak/2) arming a 50 ms window;
 *   - Smith-predictor effective position on t+10/t+20/t+40 ticks, including
 *     lagging and fast-moving Native Z positions (no extra correction when
 *     u_prev is outside [cur_pos, target_pos]);
 *   - 2nd consecutive reversal arming 60 ms with 3/8 gain;
 *   - Gate A deliberate large reversal -> no window, 1.0x next frame;
 *   - Escape Hatch B mid-window -> immediate 1.0x;
 *   - exact-deadline expiry and uint32_t millisecond wraparound;
 *   - HOLD and Hook #4 mutual exclusion clearing an active window.
 */
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "z8_probe.h"
#include "z8_probe_rev.h"
#include "z8_probe_static_af.h"

uint8_t z8p_test_control[16384];
uint32_t z8p_test_rev_cur_ms;
uint64_t z8p_test_rev_mnt_ptr;
int32_t z8p_test_rev_hist[2];
int32_t z8p_test_rev_cur_pos;

int32_t z8p_test_rev_pos(void) { return z8p_test_rev_cur_pos; }

static int g_checks;
static int g_failures;

#define CHECK(cond, ...) do {                                           \
    g_checks++;                                                         \
    if (!(cond)) {                                                      \
        g_failures++;                                                   \
        printf("FAIL %s:%d: ", __FILE__, __LINE__);                     \
        printf(__VA_ARGS__);                                            \
        printf("\n");                                                   \
    }                                                                   \
} while (0)

#define MNT_MAGIC 0x13572468u

static uint8_t g_mount[0x100] __attribute__((aligned(8)));

static z8p_control_t *ctl(void) { return (z8p_control_t *)(void *)z8p_test_control; }

static void reset_all(void)
{
    memset(z8p_test_control, 0, 16384);
    memset(z8p_test_rev_hist, 0, sizeof(z8p_test_rev_hist));
    memset(g_mount, 0, sizeof(g_mount));
    z8p_test_rev_cur_ms = 1000u;
    z8p_test_rev_cur_pos = 1000;
    z8p_test_rev_hist[0] = 0x11111111;
    z8p_test_rev_hist[1] = 0x22222222;
    ctl()->magic = Z8P_CTRL_MAGIC;
    z8p_test_rev_mnt_ptr = (uint64_t)(uintptr_t)g_mount;
    *(uint32_t *)(void *)(g_mount + 0x2Cu) = MNT_MAGIC;
}

struct call {
    int32_t cmd[3];
    uint32_t op;
    uint64_t speed;
};

static void call_hook(uint32_t op, int32_t target, uint32_t cur_ms,
                      int32_t cur_pos, struct call *out, int32_t vel)
{
    z8p_servo_out_arg_t arg;
    out->cmd[0] = vel;
    out->cmd[1] = target;
    out->cmd[2] = 0xDEADBEEFu;
    out->op = op;
    out->speed = 0x8877665544332211ull;
    z8p_test_rev_cur_ms = cur_ms;
    z8p_test_rev_cur_pos = cur_pos;
    arg.cmd = out->cmd;
    arg.drive_op = &out->op;
    arg.speed_limit = out->speed;
    z8p_rev_brake_hook(&arg);
}

static void prime_dir(uint32_t op, int32_t target, uint32_t cur_ms,
                      int32_t cur_pos)
{
    struct call c;
    call_hook(op, target, cur_ms, cur_pos, &c, 77);
}

static void test_passthrough_and_bif(void)
{
    struct call c;
    int i;

    reset_all();
    call_hook(4u, 2000, 1000u, 1000, &c, 0);
    CHECK(c.cmd[1] == 2000, "first move target=%d", c.cmd[1]);
    CHECK(c.op == 4u, "first move op=%u", c.op);
    CHECK(c.cmd[0] == 0, "first move vel=%d", c.cmd[0]);
    CHECK(ctl()->r16.rev_count == 0u, "first move count=%u",
          ctl()->r16.rev_count);
    CHECK(ctl()->r16.rev_last_dir == 1, "first move dir=%d",
          (int)ctl()->r16.rev_last_dir);
    CHECK(ctl()->r16.rev_run_peak == 1000u, "first move peak=%u",
          ctl()->r16.rev_run_peak);
    CHECK(z8p_test_rev_hist[0] == 0x11111111,
          "first move hist0 touched=%08x", (unsigned)z8p_test_rev_hist[0]);

    /* Continuous BIF same-direction target motion never brakes and keeps the
     * predictor velocity (op 3) byte-for-byte. */
    reset_all();
    prime_dir(3u, 2000, 1000u, 1000);
    for (i = 0; i < 10; i++) {
        call_hook(3u, 2000 + 100 * (i + 1), 1010u + 10u * (uint32_t)i,
                  1000, &c, 1234);
        CHECK(c.cmd[1] == 2000 + 100 * (i + 1), "BIF target[%d]=%d", i,
              c.cmd[1]);
        CHECK(c.cmd[0] == 1234, "BIF vel[%d]=%d", i, c.cmd[0]);
        CHECK(c.op == 3u, "BIF op[%d]=%u", i, c.op);
    }
    CHECK(ctl()->r16.rev_count == 0u, "BIF count=%u", ctl()->r16.rev_count);
    CHECK(ctl()->r16.rev_same_streak >= 2u, "BIF streak=%u",
          ctl()->r16.rev_same_streak);
    CHECK(ctl()->r16.brake_gain == 0u, "BIF brake=%u", ctl()->r16.brake_gain);

    /* 0.50x first reversal on Native Z op3: target 0 from 1000.  The
     * 1000-pulse reversal equals the 1000-pulse prior run, i.e. Gate A
     * (mag > prev_peak/2): the reversal frame is damped but no window arms. */
    reset_all();
    prime_dir(3u, 2000, 1000u, 1000);
    call_hook(3u, 0, 1010u, 1000, &c, 1234);
    CHECK(c.cmd[1] == 500, "rev1 native damped=%d", c.cmd[1]);
    CHECK(c.cmd[0] == 0, "rev1 native velocity=%d", c.cmd[0]);
    CHECK(c.op == 4u, "rev1 native op=%u", c.op);
    CHECK(z8p_test_rev_hist[0] == 0, "rev1 hist0=%d", z8p_test_rev_hist[0]);
    CHECK(z8p_test_rev_hist[1] == 500, "rev1 hist1=%d", z8p_test_rev_hist[1]);
    CHECK(ctl()->r16.rev_count == 1u, "rev1 count=%u", ctl()->r16.rev_count);
    CHECK(ctl()->r16.rev_last_dir == -1, "rev1 dir=%d",
          (int)ctl()->r16.rev_last_dir);
    CHECK(ctl()->r16.brake_gain == 0u, "rev1 gateA brake=%u",
          ctl()->r16.brake_gain);
    CHECK(ctl()->r16.rev_run_peak == 1000u, "rev1 gateA peak=%u",
          ctl()->r16.rev_run_peak);

    /* 0.50x first reversal on FTZ op3 -> op2. */
    reset_all();
    *(uint32_t *)(void *)(g_mount + 0x2Cu) = 3u;
    prime_dir(3u, 2000, 1000u, 1000);
    call_hook(3u, 0, 1010u, 1000, &c, 1234);
    CHECK(c.cmd[1] == 500, "rev1 ftz damped=%d", c.cmd[1]);
    CHECK(c.cmd[0] == 0, "rev1 ftz velocity=%d", c.cmd[0]);
    CHECK(c.op == 2u, "rev1 ftz op=%u", c.op);
    CHECK(z8p_test_rev_hist[1] == 500, "rev1 ftz hist=%d",
          z8p_test_rev_hist[1]);

    /* Native Z op4 (ABS_TARGET) is damped and stays op4, but hist is synced. */
    reset_all();
    prime_dir(4u, 2000, 1000u, 1000);
    call_hook(4u, 0, 1010u, 1000, &c, 55);
    CHECK(c.cmd[1] == 500, "rev1 op4 damped=%d", c.cmd[1]);
    CHECK(c.op == 4u, "rev1 op4 op=%u", c.op);
    CHECK(c.cmd[0] == 55, "rev1 op4 vel=%d", c.cmd[0]);
    CHECK(z8p_test_rev_hist[1] == 500, "rev1 op4 hist=%d",
          z8p_test_rev_hist[1]);

    /* Second consecutive reversal 3/8 = 0.375x and a 60 ms window. */
    reset_all();
    prime_dir(4u, 2000, 1000u, 1000);
    call_hook(4u, 0, 1010u, 1000, &c, 0);
    CHECK(c.cmd[1] == 500, "rev2 setup=%d", c.cmd[1]);
    CHECK(ctl()->r16.brake_gain == 0u, "rev2 setup gateA=%u",
          ctl()->r16.brake_gain);
    call_hook(4u, 2000, 1020u, 1000, &c, 0);
    CHECK(c.cmd[1] == 1375, "rev2 damped=%d", c.cmd[1]);
    CHECK(c.op == 4u, "rev2 op=%u", c.op);
    CHECK(ctl()->r16.rev_count == 2u, "rev2 count=%u", ctl()->r16.rev_count);
    CHECK(ctl()->r16.brake_gain == 3u, "rev2 gain=%u", ctl()->r16.brake_gain);
    CHECK(ctl()->r16.rev_brake_until_ms == 1080u, "rev2 until=%u",
          ctl()->r16.rev_brake_until_ms);
    call_hook(4u, 0, 1030u, 1000, &c, 0);
    CHECK(c.cmd[1] == 625, "rev3 damped=%d", c.cmd[1]);
    CHECK(ctl()->r16.rev_count == 3u, "rev3 count=%u", ctl()->r16.rev_count);
    CHECK(ctl()->r16.brake_gain == 3u, "rev3 gain=%u", ctl()->r16.brake_gain);
}

static void test_recovery_and_window(void)
{
    struct call c;

    /* Deliberate Far->Near->Far: two same-direction frames clear rev_count. */
    reset_all();
    prime_dir(4u, 2000, 1000u, 1000);
    call_hook(4u, 0, 1010u, 1000, &c, 0);
    CHECK(ctl()->r16.rev_count == 1u, "recovery rev1=%u",
          ctl()->r16.rev_count);
    call_hook(4u, -100, 1020u, 1000, &c, 0);
    CHECK(ctl()->r16.rev_count == 1u && ctl()->r16.rev_same_streak == 1u,
          "recovery streak1 count=%u streak=%u", ctl()->r16.rev_count,
          ctl()->r16.rev_same_streak);
    CHECK(ctl()->r16.brake_gain == 0u,
          "recovery no gateA window=%u", ctl()->r16.brake_gain);
    call_hook(4u, -200, 1030u, 1000, &c, 0);
    CHECK(ctl()->r16.rev_count == 0u, "recovery reset count=%u",
          ctl()->r16.rev_count);
    CHECK(ctl()->r16.rev_same_streak == 2u, "recovery streak2=%u",
          ctl()->r16.rev_same_streak);
    CHECK(ctl()->r16.brake_gain == 0u, "recovery brake cleared=%u",
          ctl()->r16.brake_gain);
    /* Following reversal is a fresh first reversal (0.50x, not 0.375x). */
    call_hook(4u, 2000, 1040u, 1000, &c, 0);
    CHECK(c.cmd[1] == 1500, "recovery fresh first=%d", c.cmd[1]);
    CHECK(ctl()->r16.rev_count == 1u, "recovery fresh count=%u",
          ctl()->r16.rev_count);

    /* Exactly 500 ms is still a reversal; 501 ms is quiet and passes. */
    reset_all();
    prime_dir(4u, 2000, 1000u, 1000);
    call_hook(4u, 0, 1500u, 1000, &c, 0);
    CHECK(c.cmd[1] == 500, "500ms brake=%d", c.cmd[1]);
    CHECK(ctl()->r16.rev_count == 1u, "500ms count=%u", ctl()->r16.rev_count);

    reset_all();
    prime_dir(4u, 2000, 1000u, 1000);
    call_hook(4u, 0, 1501u, 1000, &c, 0);
    CHECK(c.cmd[1] == 0, "501ms pass=%d", c.cmd[1]);
    CHECK(ctl()->r16.rev_count == 0u, "501ms count=%u", ctl()->r16.rev_count);
    CHECK(ctl()->r16.rev_last_dir == -1, "501ms dir=%d",
          (int)ctl()->r16.rev_last_dir);

    /* uint32_t millisecond wraparound: FFFFFFF0 -> 00000010 is 32 ms. */
    reset_all();
    prime_dir(4u, 2000, 0xFFFFFFF0u, 1000);
    call_hook(4u, 0, 0x10u, 1000, &c, 0);
    CHECK(c.cmd[1] == 500, "ms wrap brake=%d", c.cmd[1]);
    CHECK(ctl()->r16.rev_last_ms == 0x10u, "ms wrap last=%u",
          ctl()->r16.rev_last_ms);
}

static void test_small_overshoot_and_smith(void)
{
    struct call c;

    /* Prime a 2000-pulse near run, then a 500-pulse reversal: 500 <= 2000/2,
     * so the first reversal is small and arms a 50 ms / 4/8 window. */
    reset_all();
    prime_dir(4u, 3000, 1990u, 1000);
    CHECK(ctl()->r16.rev_run_peak == 2000u, "small prime peak=%u",
          ctl()->r16.rev_run_peak);
    call_hook(4u, 500, 2000u, 1000, &c, 0);
    CHECK(c.cmd[1] == 750, "small arm damped=%d", c.cmd[1]);
    CHECK(ctl()->r16.rev_count == 1u, "small arm count=%u",
          ctl()->r16.rev_count);
    CHECK(ctl()->r16.brake_gain == 4u, "small arm gain=%u",
          ctl()->r16.brake_gain);
    CHECK(ctl()->r16.brake_dir == -1, "small arm dir=%d",
          (int)ctl()->r16.brake_dir);
    CHECK(ctl()->r16.rev_brake_until_ms == 2050u, "small arm until=%u",
          ctl()->r16.rev_brake_until_ms);
    CHECK(ctl()->r16.rev_brake_init_mag == 500u, "small arm init=%u",
          ctl()->r16.rev_brake_init_mag);
    CHECK(ctl()->r16.rev_last_cmd_target == 750,
          "small arm u_prev=%d", ctl()->r16.rev_last_cmd_target);

    /* t+10: lagging Native Z position 900.  u_prev=750 lies between 900 and
     * 500, so half the 150-pulse in-flight distance is credited:
     * eff=825 -> nearest 4/8 step 163 -> command 662. */
    call_hook(4u, 500, 2010u, 900, &c, 0);
    CHECK(c.cmd[1] == 662, "smith t+10=%d", c.cmd[1]);
    CHECK(ctl()->r16.brake_gain == 4u, "smith t+10 gain=%u",
          ctl()->r16.brake_gain);
    CHECK(ctl()->r16.rev_last_ms == 2010u, "smith t+10 ms=%u",
          ctl()->r16.rev_last_ms);
    CHECK(ctl()->r16.rev_last_cmd_target == 662, "smith t+10 u_prev=%d",
          ctl()->r16.rev_last_cmd_target);

    /* t+20: u_prev=662, cur=850, target=500 -> inflight 188, half 94,
     * eff=756 -> step 128 -> command 628. */
    call_hook(4u, 500, 2020u, 850, &c, 0);
    CHECK(c.cmd[1] == 628, "smith t+20=%d", c.cmd[1]);
    CHECK(ctl()->r16.rev_last_cmd_target == 628, "smith t+20 u_prev=%d",
          ctl()->r16.rev_last_cmd_target);

    /* Fast-moving Native Z at t+40: cur=600 is already PAST u_prev=628, so
     * u_prev is not between cur_pos and target_pos.  The predictor must add
     * ZERO extra correction: plain 4/8 of (600-500) = 50 -> 550. */
    call_hook(4u, 500, 2040u, 600, &c, 0);
    CHECK(c.cmd[1] == 550, "smith fast=%d", c.cmd[1]);
    CHECK(c.cmd[1] == z8p_af_damp_gain(500, 600, 4u),
          "smith fast raw=%d", c.cmd[1]);
    CHECK(ctl()->r16.rev_last_cmd_target == 550, "smith fast u_prev=%d",
          ctl()->r16.rev_last_cmd_target);

    /* Exactly at the 50 ms deadline the window is still active. */
    call_hook(4u, 500, 2050u, 550, &c, 0);
    CHECK(c.cmd[1] == 525, "smith deadline=%d", c.cmd[1]);
    CHECK(ctl()->r16.brake_gain == 4u, "smith deadline gain=%u",
          ctl()->r16.brake_gain);

    /* deadline + 1 ms expires: 1.0x passthrough, window cleared. */
    call_hook(4u, 500, 2051u, 550, &c, 0);
    CHECK(c.cmd[1] == 500, "smith expired=%d", c.cmd[1]);
    CHECK(ctl()->r16.brake_gain == 0u, "smith expired gain=%u",
          ctl()->r16.brake_gain);
    CHECK(z8p_test_rev_hist[1] == 525, "smith expired hist=%08x",
          (unsigned)z8p_test_rev_hist[1]);
}

static void test_gate_a_and_escape(void)
{
    struct call c;

    /* Gate A: 1000-pulse prior peak, 1500-pulse reversal > prev_peak/2.
     * The reversal frame is damped 4/8 but NO window is locked. */
    reset_all();
    prime_dir(4u, 2000, 1000u, 1000);
    call_hook(4u, -500, 1010u, 1000, &c, 0);
    CHECK(c.cmd[1] == 250, "gateA damped=%d", c.cmd[1]);
    CHECK(ctl()->r16.brake_gain == 0u, "gateA no window=%u",
          ctl()->r16.brake_gain);
    CHECK(ctl()->r16.rev_run_peak == 1500u, "gateA peak=%u",
          ctl()->r16.rev_run_peak);
    CHECK(ctl()->r16.rev_count == 1u, "gateA count=%u",
          ctl()->r16.rev_count);
    /* Next frame is already 1.0x again (the window must not be locked). */
    call_hook(4u, -500, 1020u, 900, &c, 0);
    CHECK(c.cmd[1] == -500, "gateA next frame=%d", c.cmd[1]);
    CHECK(c.op == 4u, "gateA next op=%u", c.op);
    CHECK(z8p_test_rev_hist[1] == 250, "gateA next hist=%08x",
          (unsigned)z8p_test_rev_hist[1]);

    /* Escape Hatch B: arm a 500-pulse small window, then the target jumps to
     * -200 at t+10 (mag 1100 > 500 + 125 + 16 = 641).  Immediate 1.0x. */
    reset_all();
    prime_dir(4u, 3000, 1990u, 1000);
    call_hook(4u, 500, 2000u, 1000, &c, 0);
    CHECK(ctl()->r16.brake_gain == 4u, "escape arm gain=%u",
          ctl()->r16.brake_gain);
    call_hook(4u, -200, 2010u, 900, &c, 0);
    CHECK(c.cmd[1] == -200, "escape target=%d", c.cmd[1]);
    CHECK(c.cmd[0] == 0, "escape velocity=%d", c.cmd[0]);
    CHECK(ctl()->r16.brake_gain == 0u, "escape gain=%u",
          ctl()->r16.brake_gain);
    CHECK(ctl()->r16.rev_count == 0u, "escape count=%u",
          ctl()->r16.rev_count);
    CHECK(ctl()->r16.rev_same_streak == 0u, "escape streak=%u",
          ctl()->r16.rev_same_streak);
    CHECK(ctl()->r16.rev_run_peak == 1100u, "escape peak=%u",
          ctl()->r16.rev_run_peak);
    CHECK(ctl()->r16.rev_last_dir == -1, "escape dir=%d",
          (int)ctl()->r16.rev_last_dir);
    CHECK(ctl()->r16.rev_last_cmd_target == -200, "escape u_prev=%d",
          ctl()->r16.rev_last_cmd_target);
    CHECK(z8p_test_rev_hist[1] == 750, "escape hist=%08x",
          (unsigned)z8p_test_rev_hist[1]);
}

static void test_second_reversal_60ms(void)
{
    struct call c;

    reset_all();
    prime_dir(4u, 3000, 4000u, 1000);
    call_hook(4u, 500, 4010u, 1000, &c, 0);
    CHECK(c.cmd[1] == 750, "rev2 arm=%d", c.cmd[1]);
    CHECK(ctl()->r16.brake_gain == 4u, "rev2 arm gain=%u",
          ctl()->r16.brake_gain);
    CHECK(ctl()->r16.rev_brake_until_ms == 4060u, "rev2 arm until=%u",
          ctl()->r16.rev_brake_until_ms);

    /* Second reversal: gain 3/8 and a 60 ms window. */
    call_hook(4u, 3000, 4020u, 1000, &c, 0);
    CHECK(c.cmd[1] == 1750, "rev2 60ms damped=%d", c.cmd[1]);
    CHECK(ctl()->r16.rev_count == 2u, "rev2 60ms count=%u",
          ctl()->r16.rev_count);
    CHECK(ctl()->r16.brake_gain == 3u, "rev2 60ms gain=%u",
          ctl()->r16.brake_gain);
    CHECK(ctl()->r16.brake_dir == 1, "rev2 60ms dir=%d",
          (int)ctl()->r16.brake_dir);
    CHECK(ctl()->r16.rev_brake_until_ms == 4080u, "rev2 60ms until=%u",
          ctl()->r16.rev_brake_until_ms);
    CHECK(ctl()->r16.rev_brake_init_mag == 2000u, "rev2 60ms init=%u",
          ctl()->r16.rev_brake_init_mag);

    /* t+50 since the second reversal is past a 50 ms deadline but inside the
     * 60 ms window: gain 3/8 Smith correction still applies. */
    call_hook(4u, 3000, 4070u, 1500, &c, 0);
    CHECK(c.cmd[1] == 2141, "rev2 60ms cont=%d", c.cmd[1]);
    CHECK(ctl()->r16.brake_gain == 3u, "rev2 60ms cont gain=%u",
          ctl()->r16.brake_gain);
    CHECK(ctl()->r16.rev_last_cmd_target == 2141, "rev2 60ms cont u=%d",
          ctl()->r16.rev_last_cmd_target);

    /* 61 ms after the second reversal expires -> 1.0x. */
    call_hook(4u, 3000, 4081u, 1500, &c, 0);
    CHECK(c.cmd[1] == 3000, "rev2 60ms expired=%d", c.cmd[1]);
    CHECK(ctl()->r16.brake_gain == 0u, "rev2 60ms expired gain=%u",
          ctl()->r16.brake_gain);
}

static void test_wrap_expiry_and_clear(void)
{
    struct call c;

    /* 0xFFFFFFF0 + 50 == 0x22 in uint32_t: active at 0x10 and exactly 0x22,
     * expired at 0x23. */
    reset_all();
    prime_dir(4u, 3000, 0xFFFFFF00u, 1000);
    call_hook(4u, 500, 0xFFFFFFF0u, 1000, &c, 0);
    CHECK(c.cmd[1] == 750, "wrap arm=%d", c.cmd[1]);
    CHECK(ctl()->r16.rev_brake_until_ms == 0x22u, "wrap until=%u",
          ctl()->r16.rev_brake_until_ms);
    call_hook(4u, 500, 0x10u, 900, &c, 0);
    CHECK(c.cmd[1] == 662, "wrap t+32=%d", c.cmd[1]);
    CHECK(ctl()->r16.brake_gain == 4u, "wrap t+32 gain=%u",
          ctl()->r16.brake_gain);
    call_hook(4u, 500, 0x22u, 850, &c, 0);
    CHECK(c.cmd[1] == 628, "wrap deadline=%d", c.cmd[1]);
    CHECK(ctl()->r16.brake_gain == 4u, "wrap deadline gain=%u",
          ctl()->r16.brake_gain);
    call_hook(4u, 500, 0x23u, 850, &c, 0);
    CHECK(c.cmd[1] == 500, "wrap expired=%d", c.cmd[1]);
    CHECK(ctl()->r16.brake_gain == 0u, "wrap expired gain=%u",
          ctl()->r16.brake_gain);

    /* HOLD clears an active window (and the stale Hook #4 flag). */
    reset_all();
    prime_dir(4u, 3000, 1990u, 1000);
    call_hook(4u, 500, 2000u, 1000, &c, 0);
    CHECK(ctl()->r16.brake_gain == 4u, "hold clear arm=%u",
          ctl()->r16.brake_gain);
    ctl()->r16.static_af_damped_flag = 1u;
    call_hook(0u, 500, 2010u, 900, &c, 0);
    CHECK(ctl()->r16.brake_gain == 0u, "hold clear gain=%u",
          ctl()->r16.brake_gain);
    CHECK(ctl()->r16.static_af_damped_flag == 0u, "hold clear flag=1");
    CHECK(c.cmd[1] == 500, "hold clear target=%d", c.cmd[1]);
    call_hook(4u, 500, 2020u, 900, &c, 0);
    CHECK(c.cmd[1] == 500, "hold clear next=%d", c.cmd[1]);
    CHECK(ctl()->r16.brake_gain == 0u, "hold clear next gain=%u",
          ctl()->r16.brake_gain);

    /* Hook #4 mutual exclusion clears an active window and never damps. */
    reset_all();
    prime_dir(4u, 3000, 1990u, 1000);
    call_hook(4u, 500, 2000u, 1000, &c, 0);
    CHECK(ctl()->r16.brake_gain == 4u, "mutex arm=%u",
          ctl()->r16.brake_gain);
    ctl()->r16.static_af_damped_flag = 1u;
    call_hook(4u, 500, 2010u, 900, &c, 0);
    CHECK(c.cmd[1] == 500, "mutex target=%d", c.cmd[1]);
    CHECK(ctl()->r16.brake_gain == 0u, "mutex gain=%u",
          ctl()->r16.brake_gain);
    CHECK(ctl()->r16.static_af_damped_flag == 0u, "mutex flag");
    CHECK(ctl()->r16.rev_last_cmd_target == 500, "mutex u_prev=%d",
          ctl()->r16.rev_last_cmd_target);
    CHECK(z8p_test_rev_hist[1] == 750, "mutex hist=%08x",
          (unsigned)z8p_test_rev_hist[1]);
    call_hook(4u, 500, 2020u, 850, &c, 0);
    CHECK(c.cmd[1] == 500, "mutex next=%d", c.cmd[1]);
    CHECK(ctl()->r16.brake_gain == 0u, "mutex next gain=%u",
          ctl()->r16.brake_gain);

    /* delta == 0 also clears an active window. */
    reset_all();
    prime_dir(4u, 3000, 1990u, 1000);
    call_hook(4u, 500, 2000u, 1000, &c, 0);
    CHECK(ctl()->r16.brake_gain == 4u, "delta0 arm=%u",
          ctl()->r16.brake_gain);
    call_hook(4u, 500, 2010u, 500, &c, 0);
    CHECK(c.cmd[1] == 500, "delta0 target=%d", c.cmd[1]);
    CHECK(ctl()->r16.brake_gain == 0u, "delta0 gain=%u",
          ctl()->r16.brake_gain);
}

static void test_mutual_exclusion(void)
{
    struct call c;

    /* Hook #4 produced a damped target this frame: Hook #9 must not double
     * damp, must clear the flag, and must not touch cmd/hist. */
    reset_all();
    (void)z8p_static_af_damp(2000, 1000, 1u);
    CHECK(ctl()->r16.static_af_damped_flag == 1u, "hook4 flag set");
    call_hook(4u, 2000, 1000u, 1000, &c, 0);
    CHECK(c.cmd[1] == 2000, "mutex target=%d", c.cmd[1]);
    CHECK(ctl()->r16.static_af_damped_flag == 0u, "mutex flag cleared");
    CHECK(ctl()->r16.rev_last_dir == 1, "mutex dir=%d",
          (int)ctl()->r16.rev_last_dir);
    CHECK(ctl()->r16.rev_last_cmd_target == 2000, "mutex u_prev=%d",
          ctl()->r16.rev_last_cmd_target);
    CHECK(z8p_test_rev_hist[1] == 0x22222222, "mutex hist=%08x",
          (unsigned)z8p_test_rev_hist[1]);

    /* z8p_static_af_decide() clears the flag at every fresh decision. */
    reset_all();
    (void)z8p_static_af_damp(2000, 1000, 1u);
    CHECK(ctl()->r16.static_af_damped_flag == 1u, "decide pre-flag");
    (void)z8p_static_af_decide(0x600u, 100, 362u, 1000u);
    CHECK(ctl()->r16.static_af_damped_flag == 0u, "decide clears flag");

    /* Hook #4's NULL-prediction assembly fallback never calls damp, so the
     * flag cannot be set on that path: a plain decide must leave it 0. */
    reset_all();
    ctl()->r16.static_af_damped_flag = 1u;
    (void)z8p_static_af_decide(0x1000u, 100, 362u, 1000u);
    CHECK(ctl()->r16.static_af_damped_flag == 0u, "null-pred equivalent clear");
}

static void test_ignores_and_failsafe(void)
{
    struct call c;
    z8p_servo_out_arg_t arg;

    /* HOLD op 0/1: stale flag clear, no state update, no cmd write. */
    reset_all();
    ctl()->r16.static_af_damped_flag = 1u;
    ctl()->r16.brake_gain = 4u;
    ctl()->r16.rev_last_dir = -1;
    ctl()->r16.rev_last_ms = 123u;
    call_hook(0u, 2000, 1000u, 1000, &c, 7);
    CHECK(c.cmd[1] == 2000 && c.op == 0u, "hold0 pass");
    CHECK(ctl()->r16.static_af_damped_flag == 0u, "hold0 flag");
    CHECK(ctl()->r16.brake_gain == 0u, "hold0 gain");
    CHECK(ctl()->r16.rev_last_ms == 123u, "hold0 timestamp");
    ctl()->r16.static_af_damped_flag = 1u;
    ctl()->r16.brake_gain = 3u;
    call_hook(1u, 2000, 1000u, 1000, &c, 7);
    CHECK(c.cmd[1] == 2000 && c.op == 1u, "hold1 pass");
    CHECK(ctl()->r16.static_af_damped_flag == 0u, "hold1 flag");
    CHECK(ctl()->r16.brake_gain == 0u, "hold1 gain");

    /* delta == 0: clear flag/window and return without touching history. */
    reset_all();
    prime_dir(4u, 1000, 1000u, 1000);
    ctl()->r16.static_af_damped_flag = 1u;
    ctl()->r16.brake_gain = 4u;
    ctl()->r16.rev_last_dir = -1;
    ctl()->r16.rev_last_ms = 321u;
    call_hook(4u, 1000, 1100u, 1000, &c, 0);
    CHECK(c.cmd[1] == 1000, "delta0 target");
    CHECK(ctl()->r16.static_af_damped_flag == 0u, "delta0 flag");
    CHECK(ctl()->r16.brake_gain == 0u, "delta0 gain");
    CHECK(ctl()->r16.rev_last_dir == -1, "delta0 dir");
    CHECK(ctl()->r16.rev_last_ms == 321u, "delta0 ms");

    /* NULL pointers and uninitialised magic are hard no-ops. */
    reset_all();
    z8p_rev_brake_hook(0);
    arg.cmd = 0;
    arg.drive_op = &c.op;
    arg.speed_limit = 0;
    z8p_rev_brake_hook(&arg);
    arg.cmd = c.cmd;
    arg.drive_op = 0;
    z8p_rev_brake_hook(&arg);
    ctl()->magic = 0u;
    call_hook(4u, 2000, 1000u, 1000, &c, 0);
    CHECK(c.cmd[1] == 2000, "magic fail-safe target");
    CHECK(ctl()->r16.rev_last_dir == 0, "magic fail-safe dir");
}

static void test_shared_helper(void)
{
    CHECK(z8p_af_damp_gain(100, 100, 4u) == 100, "gain delta0");
    CHECK(z8p_af_damp_gain(100, 92, 4u) == 96, "gain 4 +8");
    CHECK(z8p_af_damp_gain(100, 92, 3u) == 95, "gain 3 +8");
    CHECK(z8p_af_damp_gain(100, 92, 5u) == 97, "gain 5 +8");
    CHECK(z8p_af_damp_gain(0, 8, 4u) == 4, "gain 4 -8");
    CHECK(z8p_af_damp_gain(0, 8, 3u) == 5, "gain 3 -8");
    CHECK(z8p_af_damp_gain(100, 99, 4u) == 100, "gain +1 min");
    CHECK(z8p_af_damp_gain(100, 101, 4u) == 100, "gain -1 min");
    CHECK(z8p_af_damp_gain(INT32_MAX, INT32_MIN, 3u) > INT32_MIN,
          "gain int64 positive");
    CHECK(z8p_af_damp_gain(INT32_MIN, INT32_MAX, 3u) < INT32_MAX,
          "gain int64 negative");

    /* Hook #4 keeps its exact 3/8 or 5/8 results. */
    reset_all();
    CHECK(z8p_static_af_damp(100, 92, 3u) == 95, "hook4 ftz");
    CHECK(z8p_static_af_damp(100, 92, 1u) == 97, "hook4 native");
    CHECK(ctl()->r16.static_af_damped_flag == 1u, "hook4 flag");

    /* The shared drive-exit helper: op4 syncs cmd/hist and leaves velocity;
     * op3 kills velocity and maps Native->4 / FTZ->2. */
    reset_all();
    {
        z8p_servo_out_arg_t arg2;
        int32_t cmd[3] = {55, 2222, 0};
        uint32_t op = 3u;
        arg2.cmd = cmd;
        arg2.drive_op = &op;
        arg2.speed_limit = 0;
        z8p_af_apply_damped(&arg2, 3u, 777, z8p_test_rev_hist,
                            z8p_test_rev_mnt_ptr);
        CHECK(cmd[1] == 777, "apply op3 target");
        CHECK(cmd[0] == 0, "apply op3 vel");
        CHECK(z8p_test_rev_hist[1] == 777, "apply op3 hist1");
        CHECK(z8p_test_rev_hist[0] == 0, "apply op3 hist0");
        CHECK(op == 4u, "apply native op=%u", op);
        *(uint32_t *)(void *)(g_mount + 0x2Cu) = 3u;
        cmd[0] = 55;
        op = 3u;
        z8p_af_apply_damped(&arg2, 3u, 888, z8p_test_rev_hist,
                            z8p_test_rev_mnt_ptr);
        CHECK(op == 2u, "apply ftz op=%u", op);
        CHECK(cmd[1] == 888, "apply ftz target");
    }
}

int main(void)
{
    test_passthrough_and_bif();
    test_recovery_and_window();
    test_small_overshoot_and_smith();
    test_gate_a_and_escape();
    test_second_reversal_60ms();
    test_wrap_expiry_and_clear();
    test_mutual_exclusion();
    test_ignores_and_failsafe();
    test_shared_helper();
    printf("Reversal Brake PASS checks=%d failures=%d %s\n", g_checks,
           g_failures, g_failures == 0 ? "PASS" : "FAIL");
    return g_failures == 0 ? 0 : 1;
}
