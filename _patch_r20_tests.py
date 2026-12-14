#!/usr/bin/env python3
"""04.64.00 Native-Eye Yield R20 land5 test surgery."""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
P = HERE / "stage_rel0464_np2k" / "src" / "test_z8_probe_r20.c"
text = P.read_text(encoding="utf-8")


def rep_range(start: str, end: str, new: str) -> None:
    global text
    i = text.index(start)
    j = text.index(end, i) + len(end)
    text = text[:i] + new + text[j:]


def rep(old: str, new: str, count: int = 1) -> None:
    global text
    n = text.count(old)
    if n != count:
        sys.stderr.write("MATCH COUNT %d (want %d) for:\n%s\n" % (n, count, old[:160]))
        raise SystemExit(1)
    text = text.replace(old, new)


rep('''    uint8_t before[Z8P_RESULT_BYTES];
    uint32_t i, outside;''',
    '''    uint8_t before[Z8P_RESULT_BYTES];
    uint32_t i, outside, i0, i1;''')

# --- type-agnostic apply loop: native P4 refuses every write --------------
rep_range(
    '''        ctl->af.r20.land5_flags = Z8P_R20_L5_FLAG_PENDING;
        ctl->af.r20.land5_eye_x = 4072u;''',
    '''              "type %u People apply rejected", types[i]);''',
    '''        ctl->af.r20.land5_flags = Z8P_R20_L5_FLAG_SYNTH;
        ctl->af.r20.land5_eye_x = 4072u;
        ctl->af.r20.land5_eye_y = 2712u;
        ctl->af.r20.land5_p4cx = 4070u;
        ctl->af.r20.land5_p4cy = 2712u;
        ctl->af.r20.land5_p4w = 200u;
        ctl->af.r20.land5_p4h = 200u;
        ctl->af.r20.land5_cv = z8p_test_cv;
        rec = g_res + 0x10u;
        i0 = (uint32_t)(rec[0x74] | (rec[0x75] << 8));
        i1 = (uint32_t)(rec[0x76] | (rec[0x77] << 8));
        CHECK(z8p_b2_land5_apply(ctl, g_res) == 0,
              "type %u People native P4 applied", types[i]);
        CHECK((ctl->af.r20.land5_flags & Z8P_R20_L5_FLAG_MASK) == 0u,
              "type %u People native P4 left flags", types[i]);
        CHECK((uint32_t)(rec[0x74] | (rec[0x75] << 8)) == i0 &&
              (uint32_t)(rec[0x76] | (rec[0x77] << 8)) == i1,
              "type %u People native P4 mutated", types[i]);''')

# --- CPU0 apply / mode1 / Animal: native-P4 0-byte proof + SYNTH -----------
rep_range(
    '''    /* CPU0 apply: only the paired P4.cx/cy word may change. */''',
    '''           "25%% clamp, 4-byte P4 store, mode1 People on / Animal off\\n");''',
    '''    /* CPU0 apply: a live native P4 is NEVER mutated (Native-Eye Yield). */
    reset_ctl();
    mk_result(0u, 1u, 1u, 2u, 900u);
    set_part(g_res + 0x10u, 0u, 4128u, 2752u, 897u, 897u, 900u, 0u);
    set_part(g_res + 0x10u, 4u, 4070u, 2712u, 200u, 200u, 900u, 0u);
    memcpy(before, g_res, sizeof(before));
    ctl->af.r20.land5_flags = Z8P_R20_L5_FLAG_SYNTH;
    ctl->af.r20.land5_eye_x = 4072u;
    ctl->af.r20.land5_eye_y = 2712u;
    ctl->af.r20.land5_p4cx = 4070u;
    ctl->af.r20.land5_p4cy = 2712u;
    ctl->af.r20.land5_p4w = 200u;
    ctl->af.r20.land5_p4h = 200u;
    ctl->af.r20.land5_cv = z8p_test_cv;
    CHECK(z8p_b2_land5_apply(ctl, g_res) == 0,
          "native P4 apply was not refused");
    CHECK(ctl->af.r20.land5_applied == 0u &&
          ctl->af.r20.land5_flags == 0u,
          "native P4 applied/flags=%u/%u", ctl->af.r20.land5_applied,
          ctl->af.r20.land5_flags);
    outside = 0u;
    for (i = 0u; i < Z8P_RESULT_BYTES; i++) {
        if (g_res[i] != before[i]) outside++;
    }
    CHECK(outside == 0u, "native P4 apply changed %u bytes", outside);

    /* mode 1 / class 1 People: SYNTH_P4 writes when no P4/P3 is live. */
    reset_ctl();
    mk_result(1u, 1u, 1u, 2u, 900u);
    set_part(g_res + 0x10u, 0u, 4128u, 2752u, 897u, 897u, 900u, 0u);
    memcpy(before, g_res, sizeof(before));
    ctl->af.r20.land5_flags = Z8P_R20_L5_FLAG_SYNTH;
    ctl->af.r20.land5_eye_x = 4072u;
    ctl->af.r20.land5_eye_y = 2712u;
    ctl->af.r20.land5_p4cx = 4128u;
    ctl->af.r20.land5_p4cy = 2752u;
    ctl->af.r20.land5_p4w = 897u;
    ctl->af.r20.land5_p4h = 897u;
    ctl->af.r20.land5_cv = z8p_test_cv;
    CHECK(z8p_b2_land5_apply(ctl, g_res) == 1,
          "mode1 class1 People SYNTH apply rejected");
    rec = g_res + 0x10u;
    CHECK((rec[0x74] | (rec[0x75] << 8)) == 4072u &&
          (rec[0x76] | (rec[0x77] << 8)) == 2712u,
          "mode1 SYNTH P4=%u,%u", rec[0x74] | (rec[0x75] << 8),
          rec[0x76] | (rec[0x77] << 8));
    outside = 0u;
    for (i = 0u; i < Z8P_RESULT_BYTES; i++) {
        if (i >= 0x84u && i <= 0x8Fu) continue;   /* 12-byte P4 descriptor */
        if (g_res[i] != before[i]) outside++;
    }
    CHECK(outside == 0u, "SYNTH wrote %u bytes outside P4", outside);

    /* mode 1 / class 2 Animal is ALWAYS rejected before any state read. */
    reset_ctl();
    mk_result(1u, 2u, 1u, 2u, 900u);
    set_part(g_res + 0x10u, 0u, 4128u, 2752u, 897u, 897u, 900u, 0u);
    set_part(g_res + 0x10u, 4u, 4070u, 2712u, 200u, 200u, 900u, 0u);
    ctl->af.r20.land5_flags = Z8P_R20_L5_FLAG_SYNTH;
    ctl->af.r20.land5_applied = 0u;
    CHECK(z8p_b2_land5_apply(ctl, g_res) == 0,
          "mode1 class2 Animal applied a land5 writeback");
    CHECK(ctl->af.r20.land5_applied == 0u,
          "mode1 class2 Animal changed land5_applied");

    printf("R20 land5 handoff PASS exact preview->sensor map, closer eye, "
           "25%% clamp, native-P4 0-byte writeback, SYNTH apply, "
           "mode1 People on / Animal off\\n");''')

# --- real-Z8 s=4/s=6 fixtures --------------------------------------------
rep_range(
    '''    /* ---- s=4: REFINE_P4, rec score 1, P4.score 871, P0.fl 512 ---- */''',
    '''           "P0>P1>P3 anchor, Animal untouched\\n");''',
    '''    /* ---- s=4 native P4 + P3: publish/apply both yield --------------- */
    reset_ctl();
    mk_people_snap(0u, 1u, 1u, 1u, 0u);
    rec = g_snap + 0x10u;
    set_part(rec, 0u, 4100u, 2700u, 882u, 750u, 900u, 512u);
    set_part(rec, 1u, 4000u, 2820u, 984u, 1800u, 800u, 512u);
    set_part(rec, 3u, 4100u, 2700u, 84u, 84u, 900u, 0u);
    set_part(rec, 4u, 4270u, 2870u, 150u, 120u, 871u, 0u);
    CHECK(z8p_b2_test_land5_publish(ctl, g_snap, rgb, pts,
                                    480u, 310u, 120u, 120u,
                                    z8p_test_cv) == 0,
          "s=4 native P4/P3 published a REFINE target");
    CHECK((ctl->af.r20.land5_flags & Z8P_R20_L5_FLAG_MASK) == 0u,
          "s=4 native yield flags=%u", ctl->af.r20.land5_flags);

    /* The same s=4 record in mode 1 (85-90% of the real stream). */
    w32(g_snap, 0u, 1u);
    CHECK(z8p_b2_test_land5_publish(ctl, g_snap, rgb, pts,
                                    480u, 310u, 120u, 120u,
                                    z8p_test_cv) == 0,
          "s=4 mode1 native P4/P3 published");

    /* CPU0 apply of a synthetic target while P4 is live: 0-byte change. */
    reset_ctl();
    mk_result(0u, 1u, 1u, 2u, 1u);
    set_part(g_res + 0x10u, 0u, 4100u, 2700u, 882u, 750u, 900u, 512u);
    set_part(g_res + 0x10u, 1u, 4000u, 2820u, 984u, 1800u, 800u, 512u);
    set_part(g_res + 0x10u, 4u, 4270u, 2870u, 150u, 120u, 871u, 0u);
    memcpy(before, g_res, sizeof(before));
    ctl->af.r20.land5_flags = Z8P_R20_L5_FLAG_SYNTH;
    ctl->af.r20.land5_eye_x = 4273u;
    ctl->af.r20.land5_eye_y = 2872u;
    ctl->af.r20.land5_p4cx = 4270u;
    ctl->af.r20.land5_p4cy = 2870u;
    ctl->af.r20.land5_p4w = 150u;
    ctl->af.r20.land5_p4h = 120u;
    ctl->af.r20.land5_cv = z8p_test_cv;
    CHECK(z8p_b2_land5_apply(ctl, g_res) == 0,
          "s=4 native P4 apply accepted");
    CHECK(memcmp(before, g_res, sizeof(before)) == 0,
          "s=4 native P4 apply changed bytes");
    CHECK(ctl->af.r20.land5_applied == 0u,
          "s=4 native P4 apply moved land5_applied");

    /* ---- P1 body-only + P4: target gate accepts, publisher yields --- */
    reset_ctl();
    mk_people_snap(0u, 1u, 1u, 1u, 0u);
    rec = g_snap + 0x10u;
    set_part(rec, 0u, 0u, 0u, 0u, 0u, 0u, 1u);
    set_part(rec, 1u, 4000u, 2750u, 1716u, 2232u, 806u, 512u);
    set_part(rec, 4u, 4050u, 2000u, 150u, 120u, 871u, 0u);
    {
        uint32_t fpw = (uint32_t)(((uint64_t)1716u * 1024u + 8256u / 2u) /
                                  8256u);
        CHECK(fpw == 213u, "P1 framed preview width=%u want 213", fpw);
        CHECK(fpw > 160u, "P1 framed preview width not above the old cap");
    }
    CHECK(z8p_b2_test_land5_target(g_snap, pts, 440u, 200u, 140u, 110u,
                                   0, 0, 0, 0) == 1,
          "P1 1716x2232 target rejected by the 160 band");
    CHECK(z8p_b2_test_land5_publish(ctl, g_snap, rgb, pts,
                                    440u, 200u, 140u, 110u,
                                    z8p_test_cv) == 0,
          "P1 body+P4 native eye was refined");

    /* Exact fpw == 215 boundary (old 6..160 cap rejected it). */
    set_part(g_snap + 0x10u, 1u, 4000u, 2750u, 1733u, 2232u, 806u, 512u);
    CHECK(z8p_b2_test_land5_target(g_snap, pts, 440u, 200u, 140u, 110u,
                                   0, 0, 0, 0) == 1,
          "P1 fpw=215 REFINE target rejected");

    /* ---- s=6: SYNTH_P4 from P1 body, mode 1, rec score 1 ------------ */
    reset_ctl();
    mk_people_snap(1u, 1u, 1u, 1u, 0u);
    rec = g_snap + 0x10u;
    set_part(rec, 0u, 0u, 0u, 0u, 0u, 0u, 1u);
    set_part(rec, 1u, 4000u, 2750u, 1716u, 2232u, 806u, 512u);
    CHECK(z8p_b2_test_land5_publish(ctl, g_snap, rgb, pts,
                                    440u, 180u, 140u, 120u,
                                    z8p_test_cv) == 1,
          "s=6 SYNTH_P4 publish rejected");
    CHECK((ctl->af.r20.land5_flags & Z8P_R20_L5_FLAG_MASK) ==
          Z8P_R20_L5_FLAG_SYNTH,
          "s=6 SYNTH flags=%u", ctl->af.r20.land5_flags);
    CHECK(ctl->af.r20.land5_p4cx == 4000u &&
          ctl->af.r20.land5_p4cy == 2750u &&
          ctl->af.r20.land5_p4w == 1716u &&
          ctl->af.r20.land5_p4h == 2232u,
          "s=6 SYNTH anchor=%u,%u,%u,%u", ctl->af.r20.land5_p4cx,
          ctl->af.r20.land5_p4cy, ctl->af.r20.land5_p4w,
          ctl->af.r20.land5_p4h);
    ex = ctl->af.r20.land5_eye_x;
    ey = ctl->af.r20.land5_eye_y;
    CHECK(ex == l5_ref_x(440u, 140u, pts[0]) &&
          ey == l5_ref_y(180u, 120u, pts[1]),
          "s=6 SYNTH eye=%u,%u ref=%u,%u", ex, ey,
          l5_ref_x(440u, 140u, pts[0]), l5_ref_y(180u, 120u, pts[1]));
    CHECK(ex >= 4000u - 1716u / 2u && ex <= 4000u + 1716u / 2u &&
          ey >= 2750u - 2232u / 2u && ey <= 2750u,
          "s=6 SYNTH eye=%u,%u outside P1 upper torso", ex, ey);

    /* CPU0 apply writes full-sensor P4 inside the P1 upper torso. */
    reset_ctl();
    mk_result(1u, 1u, 1u, 2u, 1u);
    set_part(g_res + 0x10u, 0u, 0u, 0u, 0u, 0u, 0u, 1u);
    set_part(g_res + 0x10u, 1u, 4000u, 2750u, 1716u, 2232u, 806u, 512u);
    ctl->af.r20.land5_flags = Z8P_R20_L5_FLAG_SYNTH;
    ctl->af.r20.land5_eye_x = (uint16_t)ex;
    ctl->af.r20.land5_eye_y = (uint16_t)ey;
    ctl->af.r20.land5_p4cx = 4000u;
    ctl->af.r20.land5_p4cy = 2750u;
    ctl->af.r20.land5_p4w = 1716u;
    ctl->af.r20.land5_p4h = 2232u;
    ctl->af.r20.land5_cv = z8p_test_cv;
    CHECK(z8p_b2_land5_apply(ctl, g_res) == 1, "s=6 SYNTH apply rejected");
    rec = g_res + 0x10u;
    tx = (uint32_t)(rec[0x74] | (rec[0x75] << 8));
    ty = (uint32_t)(rec[0x76] | (rec[0x77] << 8));
    CHECK(tx >= 4000u - 1716u / 2u && tx <= 4000u + 1716u / 2u &&
          ty >= 2750u - 2232u / 2u && ty <= 2750u,
          "s=6 applied P4=%u,%u outside P1 upper torso", tx, ty);
    CHECK((rec[0x78] | (rec[0x79] << 8)) == 1716u / 8u &&
          (rec[0x7A] | (rec[0x7B] << 8)) == 1716u / 8u,
          "s=6 P4 size=%u want aw/8=214",
          rec[0x78] | (rec[0x79] << 8));

    /* ---- P0/P1/P3 anchor priority with Native-Eye Yield -------------- */
    reset_ctl();
    mk_people_snap(0u, 1u, 1u, 900u, 0u);
    rec = g_snap + 0x10u;
    set_part(rec, 0u, 4100u, 2700u, 882u, 750u, 900u, 0u);
    set_part(rec, 1u, 4000u, 2820u, 984u, 1800u, 800u, 0u);
    set_part(rec, 3u, 4160u, 2740u, 84u, 84u, 900u, 0u);
    CHECK(z8p_b2_test_land5_publish(ctl, g_snap, rgb, pts,
                                    480u, 310u, 120u, 120u,
                                    z8p_test_cv) == 0,
          "P3 native eye still published a target");
    CHECK((ctl->af.r20.land5_flags & Z8P_R20_L5_FLAG_MASK) == 0u,
          "P3 native eye left flags=%u", ctl->af.r20.land5_flags);
    /* P3 inactive: P0 head wins the SYNTH anchor. */
    set_part(rec, 3u, 0u, 0u, 0u, 0u, 0u, 1u);
    CHECK(z8p_b2_test_land5_publish(ctl, g_snap, rgb, pts,
                                    480u, 310u, 120u, 120u,
                                    z8p_test_cv) == 1,
          "P0-only SYNTH publish rejected");
    CHECK((ctl->af.r20.land5_flags & Z8P_R20_L5_FLAG_MASK) ==
          Z8P_R20_L5_FLAG_SYNTH &&
          ctl->af.r20.land5_p4cx == 4100u &&
          ctl->af.r20.land5_p4w == 882u,
          "P0 priority anchor=%u,%u want 4100,882",
          ctl->af.r20.land5_p4cx, ctl->af.r20.land5_p4w);
    /* P0 absent, P1 body is the only SYNTH anchor. */
    set_part(rec, 0u, 0u, 0u, 0u, 0u, 0u, 1u);
    CHECK(z8p_b2_test_land5_publish(ctl, g_snap, rgb, pts,
                                    480u, 310u, 120u, 120u,
                                    z8p_test_cv) == 1,
          "P1-only SYNTH publish rejected");
    CHECK(ctl->af.r20.land5_p4cx == 4000u &&
          ctl->af.r20.land5_p4w == 984u,
          "P1 priority anchor=%u,%u want 4000,984",
          ctl->af.r20.land5_p4cx, ctl->af.r20.land5_p4w);

    /* ---- mode 1 / class 2 Animal stays 100% untouched --------------- */
    reset_ctl();
    mk_people_snap(1u, 2u, 1u, 900u, 0u);
    rec = g_snap + 0x10u;
    set_part(rec, 0u, 4100u, 2700u, 882u, 750u, 900u, 0u);
    set_part(rec, 1u, 4000u, 2750u, 1716u, 2232u, 806u, 0u);
    CHECK(z8p_b2_test_land5_publish(ctl, g_snap, rgb, pts,
                                    440u, 180u, 140u, 120u,
                                    z8p_test_cv) == 0,
          "mode1 class2 Animal published a land5 target");
    set_part(rec, 4u, 4100u, 2700u, 150u, 120u, 871u, 0u);
    CHECK(z8p_b2_test_land5_publish(ctl, g_snap, rgb, pts,
                                    440u, 180u, 140u, 120u,
                                    z8p_test_cv) == 0,
          "mode1 class2 Animal refined a P4");
    reset_ctl();
    mk_result(1u, 2u, 1u, 2u, 900u);
    set_part(g_res + 0x10u, 0u, 4100u, 2700u, 882u, 750u, 900u, 0u);
    set_part(g_res + 0x10u, 4u, 4100u, 2700u, 150u, 120u, 871u, 0u);
    ctl->af.r20.land5_flags = Z8P_R20_L5_FLAG_SYNTH;
    ctl->af.r20.land5_cv = z8p_test_cv;
    CHECK(z8p_b2_land5_apply(ctl, g_res) == 0,
          "mode1 class2 Animal applied a land5 writeback");

    printf("R0464 real fixtures PASS s=4 native P4/P3 yield, "
           "P1 1716x2232 (fpw 213/215), s=6 SYNTH upper-torso P4, "
           "P0/P1-only SYNTH anchors, Animal untouched\\n");''')

P.write_text(text, encoding="utf-8", newline="")
print("patched", P)
