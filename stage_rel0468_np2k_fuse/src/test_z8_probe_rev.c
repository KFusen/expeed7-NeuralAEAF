/*
 * 04.56.00 R22 host ASan/UBSan suite: Hook #9 overshoot reversal brake.
 *
 * Covers unidirectional passthrough, continuous BIF velocity tracking, first
 * and consecutive reversals, deliberate same-direction recovery, quiet-gap
 * reset, uint32_t timestamp wrap, Hook #4 mutual exclusion, HOLD/delta-zero
 * ignores, NULL/magic fail-safe and the shared 64-bit damping helper.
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

    /* 0.50x first reversal on Native Z op3: target 0 from 1000. */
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

    /* Second consecutive reversal 3/8 = 0.375x. */
    reset_all();
    prime_dir(4u, 2000, 1000u, 1000);
    call_hook(4u, 0, 1010u, 1000, &c, 0);
    CHECK(c.cmd[1] == 500, "rev2 setup=%d", c.cmd[1]);
    call_hook(4u, 2000, 1020u, 1000, &c, 0);
    CHECK(c.cmd[1] == 1375, "rev2 damped=%d", c.cmd[1]);
    CHECK(c.op == 4u, "rev2 op=%u", c.op);
    CHECK(ctl()->r16.rev_count == 2u, "rev2 count=%u", ctl()->r16.rev_count);
    call_hook(4u, 0, 1030u, 1000, &c, 0);
    CHECK(c.cmd[1] == 625, "rev3 damped=%d", c.cmd[1]);
    CHECK(ctl()->r16.rev_count == 3u, "rev3 count=%u", ctl()->r16.rev_count);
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
    call_hook(4u, -200, 1030u, 1000, &c, 0);
    CHECK(ctl()->r16.rev_count == 0u, "recovery reset count=%u",
          ctl()->r16.rev_count);
    CHECK(ctl()->r16.rev_same_streak == 2u, "recovery streak2=%u",
          ctl()->r16.rev_same_streak);
    /* Following reversal is a fresh first reversal (0.50x, not 0.375x). */
    call_hook(4u, 2000, 1040u, 1000, &c, 0);
    CHECK(c.cmd[1] == 1500, "recovery fresh first=%d", c.cmd[1]);
    CHECK(ctl()->r16.rev_count == 1u, "recovery fresh count=%u",
          ctl()->r16.rev_count);

    /* Exactly 350 ms is still a reversal; 351 ms is quiet and passes. */
    reset_all();
    prime_dir(4u, 2000, 1000u, 1000);
    call_hook(4u, 0, 1350u, 1000, &c, 0);
    CHECK(c.cmd[1] == 500, "350ms brake=%d", c.cmd[1]);
    CHECK(ctl()->r16.rev_count == 1u, "350ms count=%u", ctl()->r16.rev_count);

    reset_all();
    prime_dir(4u, 2000, 1000u, 1000);
    call_hook(4u, 0, 1351u, 1000, &c, 0);
    CHECK(c.cmd[1] == 0, "351ms pass=%d", c.cmd[1]);
    CHECK(ctl()->r16.rev_count == 0u, "351ms count=%u", ctl()->r16.rev_count);
    CHECK(ctl()->r16.rev_last_dir == -1, "351ms dir=%d",
          (int)ctl()->r16.rev_last_dir);

    /* uint32_t millisecond wraparound: FFFFFFF0 -> 00000010 is 32 ms. */
    reset_all();
    prime_dir(4u, 2000, 0xFFFFFFF0u, 1000);
    call_hook(4u, 0, 0x10u, 1000, &c, 0);
    CHECK(c.cmd[1] == 500, "ms wrap brake=%d", c.cmd[1]);
    CHECK(ctl()->r16.rev_last_ms == 0x10u, "ms wrap last=%u",
          ctl()->r16.rev_last_ms);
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
    ctl()->r16.rev_last_dir = -1;
    ctl()->r16.rev_last_ms = 123u;
    call_hook(0u, 2000, 1000u, 1000, &c, 7);
    CHECK(c.cmd[1] == 2000 && c.op == 0u, "hold0 pass");
    CHECK(ctl()->r16.static_af_damped_flag == 0u, "hold0 flag");
    CHECK(ctl()->r16.rev_last_ms == 123u, "hold0 timestamp");
    ctl()->r16.static_af_damped_flag = 1u;
    call_hook(1u, 2000, 1000u, 1000, &c, 7);
    CHECK(c.cmd[1] == 2000 && c.op == 1u, "hold1 pass");
    CHECK(ctl()->r16.static_af_damped_flag == 0u, "hold1 flag");

    /* delta == 0: clear flag and return without touching direction/time. */
    reset_all();
    prime_dir(4u, 1000, 1000u, 1000);
    ctl()->r16.static_af_damped_flag = 1u;
    ctl()->r16.rev_last_dir = -1;
    ctl()->r16.rev_last_ms = 321u;
    call_hook(4u, 1000, 1100u, 1000, &c, 0);
    CHECK(c.cmd[1] == 1000, "delta0 target");
    CHECK(ctl()->r16.static_af_damped_flag == 0u, "delta0 flag");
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
}

static void test_micro_reversal_floor(void)
{
    struct call c;

    /* |delta| == 5 (< RB_MIN_DELTA=12): untouched 1.0x, op3 predictor and
     * hist preserved, only direction/time history updated. */
    reset_all();
    prime_dir(3u, 2000, 1000u, 1000);
    call_hook(3u, 995, 1010u, 1000, &c, 1234);
    CHECK(c.cmd[1] == 995, "micro rev target=%d", c.cmd[1]);
    CHECK(c.cmd[0] == 1234, "micro rev wiped op3 velocity=%d", c.cmd[0]);
    CHECK(c.op == 3u, "micro rev op=%u", c.op);
    CHECK(z8p_test_rev_hist[0] == 0x11111111,
          "micro rev hist0 wiped=%08x", (unsigned)z8p_test_rev_hist[0]);
    CHECK(z8p_test_rev_hist[1] == 0x22222222,
          "micro rev hist1 wiped=%08x", (unsigned)z8p_test_rev_hist[1]);
    CHECK(ctl()->r16.rev_count == 0u, "micro rev count=%u",
          ctl()->r16.rev_count);
    CHECK(ctl()->r16.rev_last_dir == -1, "micro rev dir=%d",
          (int)ctl()->r16.rev_last_dir);
    CHECK(ctl()->r16.rev_last_ms == 1010u, "micro rev ms=%u",
          ctl()->r16.rev_last_ms);

    /* |delta| == 12 is a real overshoot: the exact 0.50x brake still fires. */
    reset_all();
    prime_dir(3u, 2000, 1000u, 1000);
    call_hook(3u, 988, 1010u, 1000, &c, 1234);
    CHECK(c.cmd[1] == 994, "floor brake damped=%d (want 994)", c.cmd[1]);
    CHECK(c.cmd[0] == 0, "floor brake velocity=%d", c.cmd[0]);
    CHECK(c.op == 4u, "floor brake op=%u", c.op);
    CHECK(z8p_test_rev_hist[0] == 0, "floor brake hist0=%d",
          z8p_test_rev_hist[0]);
    CHECK(ctl()->r16.rev_count == 1u, "floor brake count=%u",
          ctl()->r16.rev_count);

    /* 11 counts is still micro-noise; 12 is the exact floor. */
    reset_all();
    prime_dir(4u, 2000, 1000u, 1000);
    call_hook(4u, 989, 1010u, 1000, &c, 0);
    CHECK(c.cmd[1] == 989 && c.op == 4u, "11-count floor target=%d",
          c.cmd[1]);
    CHECK(ctl()->r16.rev_count == 0u, "11-count floor count=%u",
          ctl()->r16.rev_count);
}

int main(void)
{
    test_passthrough_and_bif();
    test_recovery_and_window();
    test_mutual_exclusion();
    test_ignores_and_failsafe();
    test_shared_helper();
    test_micro_reversal_floor();
    printf("Reversal Brake PASS checks=%d failures=%d %s\n", g_checks,
           g_failures, g_failures == 0 ? "PASS" : "FAIL");
    return g_failures == 0 ? 0 : 1;
}
