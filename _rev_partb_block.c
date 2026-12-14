#define REV_GLOBAL   0x451A0000ull
#define REV_ARG      (REV_GLOBAL + 0x000ull)
#define REV_CMD      (REV_GLOBAL + 0x100ull)
#define REV_ARG_OP   (REV_GLOBAL + 0x180ull)
#define REV_MNT_REC  (REV_GLOBAL + 0x200ull)
#define REV_OUT      (REV_GLOBAL + 0x300ull)
#define REV_MS_VA    0xA037DBA70ull
#define REV_MNT_VA   0xA037DBA78ull
#define REV_HIST_VA  0xA037DB940ull

extern u64 run_rev_brake_test(u64 fn, u64 arg, u64 out);

/* 04.57.00 R22b: instead of a fixed mov w0,#1000 stub, 0x40DB3F90
 * tail-branches here so every tick can present a different live focus
 * position (lagging or fast-moving Native Z). */
static volatile u32 rev_pos_value;

__attribute__((noinline)) static s32 rev_pos_fn(void)
{
    return (s32)rev_pos_value;
}

static u32 rev_b_word(u64 site, u64 target)
{
    s64 d = (s64)target - (s64)site;
    return 0x14000000u | ((u32)(d >> 2) & 0x03FFFFFFu);
}

static void rev_reset(void)
{
    put8m(CONTROL_VA + CTL_STATIC_AF_SIGN, 0u);
    put8m(CONTROL_VA + CTL_STATIC_AF_DAMPED, 0u);
    put8m(CONTROL_VA + CTL_REV_LAST_DIR, 0u);
    put8m(CONTROL_VA + CTL_REV_COUNT, 0u);
    put8m(CONTROL_VA + CTL_REV_SAME_STREAK, 0u);
    put8m(CONTROL_VA + CTL_BRAKE_DIR, 0u);
    put8m(CONTROL_VA + CTL_BRAKE_GAIN, 0u);
    put8m(CONTROL_VA + CTL_REV_PAD, 0u);
    put32m(CONTROL_VA + CTL_STATIC_AF_MS, 0u);
    put32m(CONTROL_VA + CTL_REV_LAST_MS, 0u);
    put32m(CONTROL_VA + CTL_REV_RUN_PEAK, 0u);
    put32m(CONTROL_VA + CTL_REV_BRAKE_UNTIL, 0u);
    put32m(CONTROL_VA + CTL_REV_BRAKE_INIT, 0u);
    put32m(CONTROL_VA + CTL_REV_LAST_CMD, 0u);
}

static void rev_setup(s32 target, u32 cur_ms, s32 cur_pos, u32 op,
                      u32 vel, u32 mount)
{
    zero_bytes((void *)(uintptr_t)REV_GLOBAL, 0x400u);
    rev_pos_value = (u32)cur_pos;
    put32m(REV_CMD + 0u, vel);
    put32m(REV_CMD + 4u, (u32)target);
    put32m(REV_CMD + 8u, cur_ms);
    put64m(REV_ARG + 0x00u, REV_CMD);
    put64m(REV_ARG + 0x08u, REV_ARG_OP);
    put64m(REV_ARG + 0x10u, 0x8877665544332211ull);
    put32m(REV_ARG_OP, op);
    put32m(REV_MS_VA, cur_ms);
    put64m(REV_MNT_VA, REV_MNT_REC);
    put32m(REV_MNT_REC + 0x2Cu, mount);
    put32m(REV_HIST_VA + 0u, 0x11111111u);
    put32m(REV_HIST_VA + 4u, 0x22222222u);
}

static u32 rev_call(u64 fn)
{
    put32m(REV_OUT, 0u);
    (void)run_rev_brake_test(fn, REV_ARG, REV_OUT);
    return get32m(REV_OUT);
}

static void rev_brake_partb_suite(u64 *st)
{
    u64 fn = (u64)(uintptr_t)Z8P_REV_BRAKE_TRAMPOLINE_VA;
    u32 wclamp0 = get32m(0x40E0F0D8ull);
    u32 wclamp4 = get32m(0x40E0F0DCull);
    u32 wpos0 = get32m(0x40DB3F90ull);
    u32 tag;

    /* Deterministic live focus position and a tagged official-clamp stub. */
    patch_word(0x40DB3F90ull,
               rev_b_word(0x40DB3F90ull, (u64)(uintptr_t)&rev_pos_fn));
    patch_word(0x40E0F0D8ull, 0x52800B40u);   /* mov w0,#0x5A  */
    patch_word(0x40E0F0DCull, 0xD65F03C0u);   /* ret           */
    flush_icache_all();
    put32m(CONTROL_VA + CTL_MAGIC, 0x5A385035u);

    /* 1. First move: 1.0x passthrough, untouched cmd + velocity. */
    rev_reset();
    rev_setup(2000, 1000u, 1000, 4u, 77u, 1u);
    tag = rev_call(fn);
    st[S_REV_TAG] = tag;
    st[S_REV_FIRST_TARGET] = get32m(REV_CMD + 4u);

    /* 2. BIF continuous same-direction prediction: 1.0x. */
    rev_setup(2100, 1010u, 1000, 3u, 1234u, 1u);
    (void)rev_call(fn);
    st[S_REV_BIF_TARGET] = get32m(REV_CMD + 4u);
    st[S_REV_BIF_VEL] = get32m(REV_CMD + 0u);

    /* 3. First reversal Native Z op3: 0.50x, velocity kill, hist sync.
     * mag == prev_peak => Gate A, so no settling window is locked. */
    rev_reset();
    rev_setup(2000, 1000u, 1000, 3u, 1234u, 1u);
    (void)rev_call(fn);
    rev_setup(0, 1010u, 1000, 3u, 1234u, 1u);
    (void)rev_call(fn);
    st[S_REV_FIRST_TARGET_DAMPED] = get32m(REV_CMD + 4u);
    st[S_REV_FIRST_OP] = get32m(REV_ARG_OP);
    st[S_REV_FIRST_HIST0] = get32m(REV_HIST_VA + 0u);
    st[S_REV_FIRST_HIST1] = get32m(REV_HIST_VA + 4u);
    st[S_REV_FIRST_COUNT] = get8m(CONTROL_VA + CTL_REV_COUNT);
    st[S_REV_BRAKE_DIR] = get8m(CONTROL_VA + CTL_BRAKE_DIR);
    st[S_REV_FIRST_PEAK] = get32m(CONTROL_VA + CTL_REV_RUN_PEAK);

    /* 4. Second consecutive reversal: 0.375x and a 60 ms window. */
    rev_setup(2000, 1020u, 1000, 3u, 1234u, 1u);
    (void)rev_call(fn);
    st[S_REV_SECOND_TARGET] = get32m(REV_CMD + 4u);
    st[S_REV_SECOND_OP] = get32m(REV_ARG_OP);
    st[S_REV_SECOND_HIST1] = get32m(REV_HIST_VA + 4u);

    /* 5. FTZ first reversal: 0.50x and op3 -> op2. */
    rev_reset();
    rev_setup(2000, 1000u, 1000, 3u, 1234u, 3u);
    (void)rev_call(fn);
    rev_setup(0, 1010u, 1000, 3u, 1234u, 3u);
    (void)rev_call(fn);
    st[S_REV_FTZ_TARGET] = get32m(REV_CMD + 4u);
    st[S_REV_FTZ_OP] = get32m(REV_ARG_OP);

    /* 6. HOLD op0 with stale Hook #4 flag: no command write, flag cleared. */
    rev_reset();
    rev_setup(1234, 1000u, 1000, 0u, 7u, 1u);
    put8m(CONTROL_VA + CTL_STATIC_AF_DAMPED, 1u);
    (void)rev_call(fn);
    st[S_REV_HOLD_FLAG] =
        get8m(CONTROL_VA + CTL_STATIC_AF_DAMPED) |
        ((get32m(REV_CMD + 4u) == 1234u ? 1u : 0u) << 8);

    /* 7. delta == 0: ignored, flag cleared. */
    rev_reset();
    rev_setup(1000, 1000u, 1000, 4u, 0u, 1u);
    put8m(CONTROL_VA + CTL_STATIC_AF_DAMPED, 1u);
    (void)rev_call(fn);
    st[S_REV_DELTA0_TARGET] = get32m(REV_CMD + 4u);

    /* 8. NULL arg is a hard no-op. */
    st[S_REV_NULL_TAG] = 0u;
    ((void (*)(void *))(uintptr_t)Z8P_REV_BRAKE_HOOK_VA)((void *)0);
    st[S_REV_NULL_TAG] = 1u;

    /* 9. Uninitialised magic: exact stock passthrough. */
    rev_reset();
    rev_setup(2000, 1000u, 1000, 4u, 0u, 1u);
    put32m(CONTROL_VA + CTL_MAGIC, 0u);
    (void)rev_call(fn);
    st[S_REV_MAGIC_TARGET] = get32m(REV_CMD + 4u);
    put32m(CONTROL_VA + CTL_MAGIC, 0x5A385035u);

    /* 10. Hook #4 produced a damped target this frame: NO double damping. */
    rev_reset();
    rev_setup(2000, 1000u, 1000, 4u, 0u, 1u);
    put8m(CONTROL_VA + CTL_STATIC_AF_DAMPED, 1u);
    tag = rev_call(fn);
    st[S_REV_MUTEX_TARGET] = get32m(REV_CMD + 4u);
    st[S_REV_CLAMP_TAG] = tag;

    /* 11. Small overshoot (500 <= 2000/2) arms 50 ms / 4/8, then the on-EL1
     * Smith predictor re-solves against half the in-flight distance. */
    rev_reset();
    rev_setup(3000, 1990u, 1000, 4u, 0u, 1u);
    (void)rev_call(fn);
    rev_setup(500, 2000u, 1000, 4u, 0u, 1u);
    (void)rev_call(fn);
    st[S_REV_SMALL_TARGET] = get32m(REV_CMD + 4u);
    st[S_REV_SMALL_GAIN] = get8m(CONTROL_VA + CTL_BRAKE_GAIN);
    st[S_REV_SMALL_UNTIL] = get32m(CONTROL_VA + CTL_REV_BRAKE_UNTIL);
    st[S_REV_SMALL_INIT] = get32m(CONTROL_VA + CTL_REV_BRAKE_INIT);
    st[S_REV_BRAKE_DIR] = get8m(CONTROL_VA + CTL_BRAKE_DIR);
    rev_setup(500, 2010u, 900, 4u, 0u, 1u);
    (void)rev_call(fn);
    st[S_REV_SMITH_T10] = get32m(REV_CMD + 4u);
    rev_setup(500, 2020u, 850, 4u, 0u, 1u);
    (void)rev_call(fn);
    st[S_REV_SMITH_T20] = get32m(REV_CMD + 4u);
    st[S_REV_SMALL_LASTCMD] = get32m(CONTROL_VA + CTL_REV_LAST_CMD);
    /* Fast-moving Native Z: 600 is already past u_prev=628; no extra credit. */
    rev_setup(500, 2040u, 600, 4u, 0u, 1u);
    (void)rev_call(fn);
    st[S_REV_SMITH_FAST] = get32m(REV_CMD + 4u);
    /* Exactly at the 50 ms deadline the window is still active. */
    rev_setup(500, 2050u, 550, 4u, 0u, 1u);
    (void)rev_call(fn);
    st[S_REV_SMITH_DEADLINE] = get32m(REV_CMD + 4u);
    /* deadline + 1 ms: 1.0x release and window cleared. */
    rev_setup(500, 2051u, 550, 4u, 0u, 1u);
    (void)rev_call(fn);
    st[S_REV_SMITH_EXPIRED] = get32m(REV_CMD + 4u);
    st[S_REV_SMITH_EXP_GAIN] = get8m(CONTROL_VA + CTL_BRAKE_GAIN);

    /* 12. Gate A: deliberate large reversal (1500 > 1000/2) locks no window
     * and the very next frame is already 1.0x. */
    rev_reset();
    rev_setup(2000, 1000u, 1000, 4u, 0u, 1u);
    (void)rev_call(fn);
    rev_setup(-500, 1010u, 1000, 4u, 0u, 1u);
    (void)rev_call(fn);
    st[S_REV_GATEA_TARGET] = get32m(REV_CMD + 4u);
    st[S_REV_GATEA_GAIN] = get8m(CONTROL_VA + CTL_BRAKE_GAIN);
    st[S_REV_GATEA_PEAK] = get32m(CONTROL_VA + CTL_REV_RUN_PEAK);
    rev_setup(-500, 1020u, 900, 4u, 0u, 1u);
    (void)rev_call(fn);
    st[S_REV_GATEA_NEXT] = get32m(REV_CMD + 4u);

    /* 13. Escape Hatch B: mid-window target jump (1100 > 500+125+16). */
    rev_reset();
    rev_setup(3000, 1990u, 1000, 4u, 0u, 1u);
    (void)rev_call(fn);
    rev_setup(500, 2000u, 1000, 4u, 0u, 1u);
    (void)rev_call(fn);
    rev_setup(-200, 2010u, 900, 4u, 0u, 1u);
    (void)rev_call(fn);
    st[S_REV_ESCAPE_TARGET] = get32m(REV_CMD + 4u);
    st[S_REV_ESCAPE_GAIN] = get8m(CONTROL_VA + CTL_BRAKE_GAIN);
    st[S_REV_ESCAPE_PEAK] = get32m(CONTROL_VA + CTL_REV_RUN_PEAK);

    /* 14. Second consecutive reversal: 60 ms + 3/8; t+50 still braked. */
    rev_reset();
    rev_setup(3000, 4000u, 1000, 4u, 0u, 1u);
    (void)rev_call(fn);
    rev_setup(500, 4010u, 1000, 4u, 0u, 1u);
    (void)rev_call(fn);
    rev_setup(3000, 4020u, 1000, 4u, 0u, 1u);
    (void)rev_call(fn);
    st[S_REV_SECOND60_TARGET] = get32m(REV_CMD + 4u);
    st[S_REV_SECOND60_GAIN] = get8m(CONTROL_VA + CTL_BRAKE_GAIN);
    st[S_REV_SECOND60_UNTIL] = get32m(CONTROL_VA + CTL_REV_BRAKE_UNTIL);
    st[S_REV_SECOND60_INIT] = get32m(CONTROL_VA + CTL_REV_BRAKE_INIT);
    rev_setup(3000, 4070u, 1500, 4u, 0u, 1u);
    (void)rev_call(fn);
    st[S_REV_SECOND60_CONT] = get32m(REV_CMD + 4u);
    st[S_REV_SECOND60_CONTGN] = get8m(CONTROL_VA + CTL_BRAKE_GAIN);
    rev_setup(3000, 4081u, 1500, 4u, 0u, 1u);
    (void)rev_call(fn);
    st[S_REV_SECOND60_EXP] = get8m(CONTROL_VA + CTL_BRAKE_GAIN);

    /* 15. uint32_t wraparound: deadline 0x22; active at 0x10 and 0x22,
     * expired at 0x23. */
    rev_reset();
    rev_setup(3000, 0xFFFFFF00u, 1000, 4u, 0u, 1u);
    (void)rev_call(fn);
    rev_setup(500, 0xFFFFFFF0u, 1000, 4u, 0u, 1u);
    (void)rev_call(fn);
    st[S_REV_WRAP_UNTIL] = get32m(CONTROL_VA + CTL_REV_BRAKE_UNTIL);
    rev_setup(500, 0x10u, 900, 4u, 0u, 1u);
    (void)rev_call(fn);
    st[S_REV_WRAP_ACTIVE] = (get32m(REV_CMD + 4u) << 8) |
        get8m(CONTROL_VA + CTL_BRAKE_GAIN);
    rev_setup(500, 0x22u, 850, 4u, 0u, 1u);
    (void)rev_call(fn);
    st[S_REV_WRAP_DEADLINE] = (get32m(REV_CMD + 4u) << 8) |
        get8m(CONTROL_VA + CTL_BRAKE_GAIN);
    rev_setup(500, 0x23u, 850, 4u, 0u, 1u);
    (void)rev_call(fn);
    st[S_REV_WRAP_EXPIRED] = get32m(REV_CMD + 4u);
    st[S_REV_WRAP_GAIN] = get8m(CONTROL_VA + CTL_BRAKE_GAIN);

    /* 16. HOLD clears an active 50 ms brake window. */
    rev_reset();
    rev_setup(3000, 1990u, 1000, 4u, 0u, 1u);
    (void)rev_call(fn);
    rev_setup(500, 2000u, 1000, 4u, 0u, 1u);
    (void)rev_call(fn);
    rev_setup(500, 2010u, 900, 0u, 7u, 1u);
    (void)rev_call(fn);
    st[S_REV_HOLD_CLEAR_GAIN] = get8m(CONTROL_VA + CTL_BRAKE_GAIN);
    st[S_REV_HOLD_CLEAR_TGT] = get32m(REV_CMD + 4u);
    st[S_REV_HOLD_CLEAR_DIR] = get8m(CONTROL_VA + CTL_BRAKE_DIR);

    /* 17. Hook #4 mutual exclusion clears an active window, no double damp. */
    rev_reset();
    rev_setup(3000, 1990u, 1000, 4u, 0u, 1u);
    (void)rev_call(fn);
    rev_setup(500, 2000u, 1000, 4u, 0u, 1u);
    (void)rev_call(fn);
    put8m(CONTROL_VA + CTL_STATIC_AF_DAMPED, 1u);
    rev_setup(500, 2010u, 900, 4u, 0u, 1u);
    (void)rev_call(fn);
    st[S_REV_MUTEX_CLEAR_GAIN] = get8m(CONTROL_VA + CTL_BRAKE_GAIN);
    st[S_REV_MUTEX_CLEAR_TGT] = get32m(REV_CMD + 4u);

    patch_word(0x40E0F0D8ull, wclamp0);
    patch_word(0x40E0F0DCull, wclamp4);
    patch_word(0x40DB3F90ull, wpos0);
    flush_icache_all();
}

