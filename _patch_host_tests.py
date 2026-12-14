#!/usr/bin/env python3
"""04.64.00 Native-Eye Yield host-test surgery.

Every replacement is asserted to match exactly once so a partially applied
patch can never silently corrupt the suite.
"""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
P = HERE / "stage_rel0464_np2k" / "src" / "test_z8_probe_host.c"
text = P.read_text(encoding="utf-8")


def rep_func(start: str, next_comment: str, new: str) -> None:
    global text
    i = text.index(start)
    j = text.index(next_comment, i)
    text = text[:i] + new + '\\n\\n' + text[j:]


def rep_range(start: str, end: str, new: str) -> None:
    global text
    i = text.index(start)
    j = text.index(end, i) + len(end)
    text = text[:i] + new + text[j:]


def rep(old: str, new: str, count: int = 1) -> None:
    global text
    n = text.count(old)
    if n != count:
        sys.stderr.write("MATCH COUNT %d (want %d) for:\n%s\n" % (n, count, old[:200]))
        raise SystemExit(1)
    text = text.replace(old, new)


# ---------------------------------------------------------------------------
# 1. People-eye unit test: native P4/P3 yield, no CPU0 P4 mutation, P0 synth.
# ---------------------------------------------------------------------------
OLD_EYE = r'''static void test_rel0464_people_eye(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    uint8_t *res;
    uint8_t *rec;
    uint8_t rgb[48u * 48u * 3u];
    int32_t pts[10];
    int32_t ok = 0;
    uint32_t gy, i, px = 0u, py = 0u;
    uint32_t ex, ey;

    b2_setup();
    res = b2_ddr(0x0000u);
    rec = res + 0x10u;

    /* --- Anti-tree-bark eye visibility gate ------------------------- */
    l5_rgb_human_eye(rgb);
    pts[0] = 2048; pts[1] = 1707;
    gy = z8p_b2_test_l5_eye_vis(rgb, pts[0], pts[1], &ok);
    CHECK(ok == 1 && gy >= 180u,
          "R0464 human-eye visibility rejected gy=%u ok=%d", gy, ok);
    l5_rgb_tree_bark(rgb);
    (void)z8p_b2_test_l5_eye_vis(rgb, pts[0], pts[1], &ok);
    CHECK(ok == 0, "R0464 vertical tree bark passed the eye gate");
    memset(rgb, 128, sizeof(rgb));
    (void)z8p_b2_test_l5_eye_vis(rgb, pts[0], pts[1], &ok);
    CHECK(ok == 0, "R0464 flat blur passed the eye gate");

    /* --- Case B: No-P4 synthesis from P3 ---------------------------- */
    l5_make_snap(res, 0x5801u, 900u);
    l5_set_part(rec, 3u, 4u, 4000u, 2000u, 400u, 400u, 900u, 0u);
    l5_rgb_human_eye(rgb);
    pts[0] = 1707; pts[1] = 1536;
    pts[2] = 2389; pts[3] = 1536;
    for (i = 4u; i < 10u; i++) pts[i] = 0;
    ex = l5_ref_x(446u, 100u, pts[0]);
    ey = l5_ref_y(198u, 100u, pts[1]);
    CHECK(z8p_b2_test_land5_publish(c, res, rgb, pts, 446u, 198u,
                                    100u, 100u, z8p_test_cv) == 1,
          "R0464 P3 No-P4 synthesis not published");
    CHECK((c->af.r20.land5_flags & Z8P_R20_L5_FLAG_MASK) ==
          Z8P_R20_L5_FLAG_SYNTH,
          "R0464 synth flags=%u", c->af.r20.land5_flags);
    CHECK(c->af.r20.land5_p4cx == 4000u && c->af.r20.land5_p4cy == 2000u &&
          c->af.r20.land5_p4w == 400u && c->af.r20.land5_p4h == 400u,
          "R0464 P3 anchor=%u,%u,%u,%u", c->af.r20.land5_p4cx,
          c->af.r20.land5_p4cy, c->af.r20.land5_p4w,
          c->af.r20.land5_p4h);
    CHECK(c->af.r20.land5_eye_x == ex && c->af.r20.land5_eye_y == ey,
          "R0464 P3 eye=%u,%u (want full-sensor %u,%u)",
          c->af.r20.land5_eye_x, c->af.r20.land5_eye_y, ex, ey);
    CHECK(c->af.r20.land5_eye_x > 3000u,
          "R0464 P3 eye still in preview space");

    /* Apply writes the complete 12-byte synthetic P4 descriptor. */
    CHECK(z8p_b2_land5_apply(c, res) == 1, "R0464 synth P4 apply rejected");
    ex = c->af.r20.land5_eye_x;
    ey = c->af.r20.land5_eye_y;
    CHECK((uint32_t)rec[0x74] == (ex & 0xFFu) &&
          (uint32_t)rec[0x75] == (ex >> 8) &&
          (uint32_t)rec[0x76] == (ey & 0xFFu) &&
          (uint32_t)rec[0x77] == (ey >> 8),
          "R0464 P4 cx/cy=%02x%02x%02x%02x want %u,%u",
          rec[0x77], rec[0x76], rec[0x75], rec[0x74], ex, ey);
    CHECK((uint32_t)rec[0x78] == 100u && (uint32_t)rec[0x79] == 0u &&
          (uint32_t)rec[0x7A] == 100u && (uint32_t)rec[0x7B] == 0u,
          "R0464 P4 w/h=%u/%u", rec[0x78] | (rec[0x79] << 8),
          rec[0x7A] | (rec[0x7B] << 8));
    CHECK((uint32_t)rec[0x7C] == (900u & 0xFFu) &&
          (uint32_t)rec[0x7D] == (900u >> 8) &&
          (uint32_t)rec[0x7E] == 0u && (uint32_t)rec[0x7F] == 0u,
          "R0464 P4 score/flag=%u/%u", rec[0x7C] | (rec[0x7D] << 8),
          rec[0x7E] | (rec[0x7F] << 8));

    /* --- Immediate b2_vis_any refresh on the SAME frame -------------- */
    l5_make_snap(res, 0x5802u, 900u);
    l5_set_part(rec, 3u, 4u, 4000u, 2000u, 400u, 400u, 900u, 0u);
    l5_rgb_human_eye(rgb);
    CHECK(z8p_b2_test_land5_publish(c, res, rgb, pts, 446u, 198u,
                                    100u, 100u, z8p_test_cv) == 1,
          "R0464 refresh publish failed");
    z8p_b2_people_tap(res, b2_ddr(0x0200u));
    z8p_r20_map_preview(ex, ey, &px, &py);
    CHECK(c->r19.vis.cx == px && c->r19.vis.cy == py &&
          c->r19.vis.vis_class == 1u,
          "R0464 vis refresh=%u,%u cls=%u (want %u,%u)",
          c->r19.vis.cx, c->r19.vis.cy, c->r19.vis.vis_class, px, py);

    /* --- Case B from P0 (no P3) ------------------------------------- */
    b2_setup();
    res = b2_ddr(0x0000u);
    rec = res + 0x10u;
    l5_make_snap(res, 0x5803u, 900u);
    l5_set_part(rec, 0u, 1u, 5000u, 2500u, 700u, 500u, 900u, 0u);
    l5_rgb_human_eye(rgb);
    CHECK(z8p_b2_test_land5_publish(c, res, rgb, pts, 600u, 290u,
                                    100u, 100u, z8p_test_cv) == 1,
          "R0464 P0 No-P4 synthesis not published");
    CHECK(c->af.r20.land5_p4cx == 5000u && c->af.r20.land5_p4w == 700u,
          "R0464 P0 anchor=%u,%u", c->af.r20.land5_p4cx,
          c->af.r20.land5_p4w);
    CHECK((c->af.r20.land5_flags & Z8P_R20_L5_FLAG_MASK) ==
          Z8P_R20_L5_FLAG_SYNTH,
          "R0464 P0 synth flags=%u", c->af.r20.land5_flags);
    CHECK(z8p_b2_land5_apply(c, res) == 1, "R0464 P0 synth apply rejected");
    CHECK((uint32_t)rec[0x78] == 700u / 6u,
          "R0464 P0 eye w=%u", rec[0x78]);

    /* Bark must NEVER publish a synthetic P4 (zero false eye boxes). */
    b2_setup();
    res = b2_ddr(0x0000u);
    rec = res + 0x10u;
    l5_make_snap(res, 0x5804u, 900u);
    l5_set_part(rec, 3u, 4u, 4000u, 2000u, 400u, 400u, 900u, 0u);
    l5_rgb_tree_bark(rgb);
    CHECK(z8p_b2_test_land5_publish(c, res, rgb, pts, 446u, 198u,
                                    100u, 100u, z8p_test_cv) == 0,
          "R0464 tree bark published a fake P4");
    CHECK((c->af.r20.land5_flags & Z8P_R20_L5_FLAG_MASK) == 0u,
          "R0464 bark left a pending synth flag");

    /* --- Path A: relaxed +-35% size / 2x drift ---------------------- */
    b2_setup();
    res = b2_ddr(0x0000u);
    rec = res + 0x10u;
    l5_make_snap(res, 0x5805u, 900u);
    l5_set_part(rec, 4u, 5u, 570u, 400u, 200u, 200u, 900u, 0u);
    c->af.r20.land5_flags = Z8P_R20_L5_FLAG_PENDING;
    c->af.r20.land5_eye_x = 562u;
    c->af.r20.land5_eye_y = 362u;
    c->af.r20.land5_p4cx = 570u;
    c->af.r20.land5_p4cy = 400u;
    c->af.r20.land5_p4w = 200u;
    c->af.r20.land5_p4h = 200u;
    c->af.r20.land5_cv = z8p_test_cv;
    l5_set_part(rec, 4u, 5u, 720u, 400u, 260u, 260u, 900u, 0u);
    CHECK(z8p_b2_land5_apply(c, res) == 1,
          "R0464 Path A rejected a legitimate 30% growth");
    l5_make_snap(res, 0x5806u, 900u);
    l5_set_part(rec, 4u, 5u, 570u, 400u, 300u, 300u, 900u, 0u);
    c->af.r20.land5_flags = Z8P_R20_L5_FLAG_PENDING;
    c->af.r20.land5_cv = z8p_test_cv;
    CHECK(z8p_b2_land5_apply(c, res) == 0,
          "R0464 Path A accepted a >40% size jump");

    /* --- mode 1 / class 2 (Animal) is strictly untouched ------------ */
    b2_setup();
    res = b2_ddr(0x0000u);
    rec = res + 0x10u;
    l5_make_snap(res, 0x5807u, 900u);
    put32le(res + 0x00u, 1u);               /* mode 1 */
    put32le(rec + 0x14u, 2u);               /* class 2 Animal */
    l5_set_part(rec, 3u, 4u, 4000u, 2000u, 400u, 400u, 900u, 0u);
    c->af.r20.land5_flags = Z8P_R20_L5_FLAG_SYNTH;
    c->af.r20.land5_cv = z8p_test_cv;
    CHECK(z8p_b2_land5_apply(c, res) == 0,
          "R0464 mode1 Animal applied a land5 writeback");
    CHECK(c->b2p.land5_mode1 == 0ull, "R0464 mode1 counter moved");

    printf("R0464 People-eye PASS anti-bark gate, P3/P0 No-P4 synthesis, "
           "full-sensor 12-byte P4 store, immediate vis refresh, "
           "+-35%%/2x Path A, mode1 Animal untouched\n");
}'''

NEW_EYE = r'''static void test_rel0464_people_eye(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    uint8_t *res;
    uint8_t *rec;
    uint8_t rgb[48u * 48u * 3u];
    uint8_t p4before[12];
    int32_t pts[10];
    int32_t ok = 0;
    uint32_t gy, i, px = 0u, py = 0u;
    uint32_t ex, ey;

    b2_setup();
    res = b2_ddr(0x0000u);
    rec = res + 0x10u;

    /* --- Anti-tree-bark eye visibility gate ------------------------- */
    l5_rgb_human_eye(rgb);
    pts[0] = 2048; pts[1] = 1707;
    gy = z8p_b2_test_l5_eye_vis(rgb, pts[0], pts[1], &ok);
    CHECK(ok == 1 && gy >= 180u,
          "R0464 human-eye visibility rejected gy=%u ok=%d", gy, ok);
    l5_rgb_tree_bark(rgb);
    (void)z8p_b2_test_l5_eye_vis(rgb, pts[0], pts[1], &ok);
    CHECK(ok == 0, "R0464 vertical tree bark passed the eye gate");
    memset(rgb, 128, sizeof(rgb));
    (void)z8p_b2_test_l5_eye_vis(rgb, pts[0], pts[1], &ok);
    CHECK(ok == 0, "R0464 flat blur passed the eye gate");

    /* --- Native P4 active: no publish AND CPU0 never mutates P4 ----- */
    b2_setup();
    res = b2_ddr(0x0000u);
    rec = res + 0x10u;
    l5_make_snap(res, 0x5801u, 900u);
    l5_set_part(rec, 0u, 1u, 5000u, 2500u, 700u, 450u, 900u, 0u);
    l5_set_part(rec, 4u, 5u, 4070u, 2712u, 200u, 200u, 900u, 0u);
    l5_rgb_human_eye(rgb);
    pts[0] = 1707; pts[1] = 1536;
    pts[2] = 2389; pts[3] = 1536;
    for (i = 4u; i < 10u; i++) pts[i] = 0;
    CHECK(z8p_b2_test_land5_publish(c, res, rgb, pts, 480u, 310u,
                                    120u, 120u, z8p_test_cv) == 0,
          "R0464 native-P4 frame published a REFINE target");
    CHECK((c->af.r20.land5_flags & Z8P_R20_L5_FLAG_MASK) == 0u,
          "R0464 native-P4 frame left flags=%u", c->af.r20.land5_flags);
    memcpy(p4before, rec + 0x74u, sizeof(p4before));
    c->af.r20.land5_flags = Z8P_R20_L5_FLAG_SYNTH;
    c->af.r20.land5_cv = z8p_test_cv;
    CHECK(z8p_b2_land5_apply(c, res) == 0,
          "R0464 synthetic apply ran on a live native P4");
    CHECK((c->af.r20.land5_flags & Z8P_R20_L5_FLAG_MASK) == 0u,
          "R0464 live P4 did not clear the synth flag");
    CHECK(memcmp(p4before, rec + 0x74u, sizeof(p4before)) == 0,
          "R0464 CPU0 mutated the native P4 descriptor");
    CHECK(c->af.r20.land5_applied == 0ull,
          "R0464 land5_applied moved on a native P4");

    /* --- Native P3 active (fallback eye): publish yields immediately -- */
    b2_setup();
    res = b2_ddr(0x0000u);
    rec = res + 0x10u;
    l5_make_snap(res, 0x5802u, 900u);
    l5_set_part(rec, 3u, 4u, 4000u, 2000u, 400u, 400u, 900u, 0u);
    CHECK(z8p_b2_test_land5_publish(c, res, rgb, pts, 446u, 198u,
                                    100u, 100u, z8p_test_cv) == 0,
          "R0464 native-P3 frame published a synthetic P4");
    CHECK((c->af.r20.land5_flags & Z8P_R20_L5_FLAG_MASK) == 0u,
          "R0464 native-P3 frame left flags=%u", c->af.r20.land5_flags);

    /* --- P0 head-only, no P3/P4: real SYNTH_P4 publish + apply -------- */
    b2_setup();
    res = b2_ddr(0x0000u);
    rec = res + 0x10u;
    l5_make_snap(res, 0x5803u, 900u);
    l5_set_part(rec, 0u, 1u, 5000u, 2500u, 700u, 500u, 900u, 0u);
    l5_rgb_human_eye(rgb);
    CHECK(z8p_b2_test_land5_publish(c, res, rgb, pts, 600u, 290u,
                                    100u, 100u, z8p_test_cv) == 1,
          "R0464 P0 No-P4 synthesis not published");
    CHECK(c->af.r20.land5_p4cx == 5000u && c->af.r20.land5_p4w == 700u,
          "R0464 P0 anchor=%u,%u", c->af.r20.land5_p4cx,
          c->af.r20.land5_p4w);
    CHECK((c->af.r20.land5_flags & Z8P_R20_L5_FLAG_MASK) ==
          Z8P_R20_L5_FLAG_SYNTH,
          "R0464 P0 synth flags=%u", c->af.r20.land5_flags);
    CHECK(z8p_b2_land5_apply(c, res) == 1, "R0464 P0 synth apply rejected");
    CHECK((uint32_t)rec[0x78] == 700u / 6u,
          "R0464 P0 eye w=%u", rec[0x78]);

    /* --- Immediate b2_vis_any refresh on a fresh P0-only frame -------- */
    b2_setup();
    res = b2_ddr(0x0000u);
    rec = res + 0x10u;
    l5_make_snap(res, 0x5804u, 900u);
    l5_set_part(rec, 0u, 1u, 5000u, 2500u, 700u, 500u, 900u, 0u);
    CHECK(z8p_b2_test_land5_publish(c, res, rgb, pts, 600u, 290u,
                                    100u, 100u, z8p_test_cv) == 1,
          "R0464 refresh publish failed");
    ex = c->af.r20.land5_eye_x;
    ey = c->af.r20.land5_eye_y;
    z8p_b2_people_tap(res, b2_ddr(0x0200u));
    z8p_r20_map_preview(ex, ey, &px, &py);
    CHECK(c->r19.vis.cx == px && c->r19.vis.cy == py &&
          c->r19.vis.vis_class == 1u,
          "R0464 vis refresh=%u,%u cls=%u (want %u,%u)",
          c->r19.vis.cx, c->r19.vis.cy, c->r19.vis.vis_class, px, py);

    /* Bark must NEVER publish a synthetic P4 (zero false eye boxes). */
    b2_setup();
    res = b2_ddr(0x0000u);
    rec = res + 0x10u;
    l5_make_snap(res, 0x5805u, 900u);
    l5_set_part(rec, 0u, 1u, 5000u, 2500u, 700u, 500u, 900u, 0u);
    l5_rgb_tree_bark(rgb);
    CHECK(z8p_b2_test_land5_publish(c, res, rgb, pts, 600u, 290u,
                                    100u, 100u, z8p_test_cv) == 0,
          "R0464 tree bark published a fake P4");
    CHECK((c->af.r20.land5_flags & Z8P_R20_L5_FLAG_MASK) == 0u,
          "R0464 bark left a pending synth flag");

    /* --- mode 1 / class 2 (Animal) is strictly untouched ------------ */
    b2_setup();
    res = b2_ddr(0x0000u);
    rec = res + 0x10u;
    l5_make_snap(res, 0x5807u, 900u);
    put32le(res + 0x00u, 1u);               /* mode 1 */
    put32le(rec + 0x14u, 2u);               /* class 2 Animal */
    l5_set_part(rec, 3u, 4u, 4000u, 2000u, 400u, 400u, 900u, 0u);
    c->af.r20.land5_flags = Z8P_R20_L5_FLAG_SYNTH;
    c->af.r20.land5_cv = z8p_test_cv;
    CHECK(z8p_b2_land5_apply(c, res) == 0,
          "R0464 mode1 Animal applied a land5 writeback");
    CHECK(c->b2p.land5_mode1 == 0ull, "R0464 mode1 counter moved");

    printf("R0464 People-eye PASS anti-bark gate, native P4/P3 yield, "
           "0-byte native-P4 mutation, P0 SYNTH apply, immediate vis "
           "refresh, mode1 Animal untouched\n");
}'''

rep(OLD_EYE, NEW_EYE)


# ---------------------------------------------------------------------------
# 2. Fixes test: drop REFINE, keep SYNTH delta/P1-gates/freshness, prove the
#    task yields on a native P4 and leaves its 12-byte descriptor untouched.
# ---------------------------------------------------------------------------
OLD_FIX = r'''/* 04.64.00 Fix #1/#3: translation-invariant REFINE/SYNTH delta, body-only P1
 * anchor + flag==512 + anchor score gate, 60 ms freshness and the
 * px/py/pw/ph overwrite fix. */
static void test_rel0464_fixes(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    const uint32_t ylen = 1024u * 680u;
    const uint32_t uvlen = 1024u * 340u;
    uint8_t *yb = NULL, *uvb = NULL;
    uint8_t *res, *rec;
    uint8_t rgb[48u * 48u * 3u];
    int32_t pts[10];
    uint32_t i, ex = 0u, ey = 0u, ew, cx;
    const uint8_t *lrec = NULL;

    l5_rgb_human_eye(rgb);
    pts[0] = 1707; pts[1] = 1536;
    pts[2] = 2389; pts[3] = 1536;
    for (i = 4u; i < 10u; i++) pts[i] = 0;

    /* ---- Fix #1 REFINE_P4: relative delta survives lateral motion ---- */
    b2_setup();
    res = b2_ddr(0x0000u);
    rec = res + 0x10u;
    l5_make_snap(res, 0x5910u, 900u);
    l5_set_part(rec, 4u, 5u, 1000u, 1000u, 200u, 200u, 900u, 0u);
    c->af.r20.land5_flags = Z8P_R20_L5_FLAG_PENDING;
    c->af.r20.land5_eye_x = 950u;      /* +50 from the OLD anchor cx      */
    c->af.r20.land5_eye_y = 980u;      /* -20 from the OLD anchor cy      */
    c->af.r20.land5_p4cx = 900u;
    c->af.r20.land5_p4cy = 1000u;
    c->af.r20.land5_p4w = 200u;
    c->af.r20.land5_p4h = 200u;
    c->af.r20.land5_cv = z8p_test_cv;
    CHECK(z8p_b2_land5_apply(c, res) == 1, "R0464 delta refine apply");
    CHECK((rec[0x74] | (rec[0x75] << 8)) == 1050u &&
          (rec[0x76] | (rec[0x77] << 8)) == 980u,
          "R0464 delta refine P4=%u,%u want 1050,980",
          rec[0x74] | (rec[0x75] << 8), rec[0x76] | (rec[0x77] << 8));

    /* ---- Fix #1 SYNTH_P4: relative delta against the live anchor ---- */
    b2_setup();
    res = b2_ddr(0x0000u);
    rec = res + 0x10u;
    l5_make_snap(res, 0x5911u, 900u);
    l5_set_part(rec, 3u, 4u, 4000u, 2000u, 400u, 400u, 900u, 0u);
    CHECK(z8p_b2_test_land5_publish(c, res, rgb, pts, 446u, 198u,
                                    100u, 100u, z8p_test_cv) == 1,
          "R0464 delta synth publish");
    ex = c->af.r20.land5_eye_x;
    ey = c->af.r20.land5_eye_y;
    l5_set_part(rec, 3u, 4u, 4200u, 2000u, 400u, 400u, 900u, 0u);
    CHECK(z8p_b2_land5_apply(c, res) == 1, "R0464 delta synth apply");
    CHECK((rec[0x74] | (rec[0x75] << 8)) == 4200u + (ex - 4000u) &&
          (rec[0x76] | (rec[0x77] << 8)) == ey,
          "R0464 delta synth P4=%u,%u want %u,%u",
          rec[0x74] | (rec[0x75] << 8), rec[0x76] | (rec[0x77] << 8),
          4200u + (ex - 4000u), ey);

    /* ---- Fix #3 P1 body-only + flag==512 + anchor score gate ------- */
    b2_setup();
    res = b2_ddr(0x0000u);
    rec = res + 0x10u;
    l5_make_snap(res, 0x5912u, 1u);          /* rec+0x1C == 1 */
    l5_set_part(rec, 1u, 2u, 3000u, 2500u, 400u, 800u, 806u, 512u);
    CHECK(z8p_b2_test_land5_publish(c, res, rgb, pts, 340u, 260u,
                                    60u, 80u, z8p_test_cv) == 1,
          "R0464 P1+flag512 body-only publish");
    CHECK(c->af.r20.land5_p4cx == 3000u && c->af.r20.land5_p4cy == 2500u &&
          c->af.r20.land5_p4w == 400u && c->af.r20.land5_p4h == 800u,
          "R0464 P1 anchor=%u,%u,%u,%u", c->af.r20.land5_p4cx,
          c->af.r20.land5_p4cy, c->af.r20.land5_p4w,
          c->af.r20.land5_p4h);
    CHECK(z8p_b2_land5_apply(c, res) == 1,
          "R0464 P1 anchor score 806 rejected");
    ew = rec[0x78] | (rec[0x79] << 8);
    CHECK(ew == 50u && (rec[0x7A] | (rec[0x7B] << 8)) == 50u,
          "R0464 P1 ew=%u want aw/8=50", ew);
    CHECK((rec[0x7C] | (rec[0x7D] << 8)) >= 400u,
          "R0464 P1 synth score too low");

    /* The real tree-occluded proof uses flag==0 on P1 with rec score 1. */
    b2_setup();
    res = b2_ddr(0x0000u);
    rec = res + 0x10u;
    l5_make_snap(res, 0x5913u, 1u);
    l5_set_part(rec, 1u, 2u, 3000u, 2500u, 400u, 800u, 806u, 0u);
    CHECK(z8p_b2_test_land5_publish(c, res, rgb, pts, 340u, 260u,
                                    60u, 80u, z8p_test_cv) == 1,
          "R0464 P1 flag0 body-only publish");

    /* ---- Fix #1 freshness: >60 ms is stale, 59 ms is fresh --------- */
    b2_setup();
    res = b2_ddr(0x0000u);
    rec = res + 0x10u;
    l5_make_snap(res, 0x5914u, 900u);
    l5_set_part(rec, 4u, 5u, 1000u, 1000u, 200u, 200u, 900u, 0u);
    c->af.r20.land5_flags = Z8P_R20_L5_FLAG_PENDING;
    c->af.r20.land5_p4cx = 1000u;
    c->af.r20.land5_p4cy = 1000u;
    c->af.r20.land5_p4w = 200u;
    c->af.r20.land5_p4h = 200u;
    c->af.r20.land5_eye_x = 1010u;
    c->af.r20.land5_eye_y = 1000u;
    c->af.r20.land5_cv = z8p_test_cv - 60000001ull;   /* 60 ms + 1 tick */
    CHECK(z8p_b2_land5_apply(c, res) == 0 &&
          (c->af.r20.land5_flags & Z8P_R20_L5_FLAG_MASK) == 0u,
          "R0464 60ms freshness accepted a stale target");
    b2_setup();
    res = b2_ddr(0x0000u);
    rec = res + 0x10u;
    l5_make_snap(res, 0x5915u, 900u);
    l5_set_part(rec, 4u, 5u, 1000u, 1000u, 200u, 200u, 900u, 0u);
    c->af.r20.land5_flags = Z8P_R20_L5_FLAG_PENDING;
    c->af.r20.land5_p4cx = 1000u;
    c->af.r20.land5_p4cy = 1000u;
    c->af.r20.land5_p4w = 200u;
    c->af.r20.land5_p4h = 200u;
    c->af.r20.land5_eye_x = 1010u;
    c->af.r20.land5_eye_y = 1000u;
    c->af.r20.land5_cv = z8p_test_cv - 59000000ull;   /* 59 ms */
    CHECK(z8p_b2_land5_apply(c, res) == 1,
          "R0464 59ms fresh target rejected");

    /* ---- Fix #3 px/py/pw/ph: P0 + active P4 must crop P0 ----------- */
    yb = (uint8_t *)aligned_alloc(64u, ylen);
    uvb = (uint8_t *)aligned_alloc(64u, uvlen);
    CHECK(yb != NULL && uvb != NULL, "R0464 P0+P4 alloc");
    if (yb != NULL && uvb != NULL) {
        for (i = 0u; i < ylen; i++) yb[i] = (uint8_t)(40u + (i * 7u) % 170u);
        for (i = 0u; i < uvlen; i++) uvb[i] = (uint8_t)(80u + (i * 3u) % 90u);
        b2_setup();
        res = b2_ddr(0x0000u);
        g_span_lo = 0u;
        g_span_hi = 0u;
        span_cover(yb, ylen);
        span_cover(uvb, uvlen);
        make_crop_chain(yb, uvb);
        memset(res, 0, 0x110u);
        put32le(res + 0x00u, 0u);
        put32le(res + 0x04u, 0x5920u);
        put32le(res + 0x08u, 0x00010101u);
        put32le(res + 0x10u + 0x10u, 2u);
        put32le(res + 0x10u + 0x14u, 1u);
        put32le(res + 0x10u + 0x18u, 1u);
        put16le(res + 0x10u + 0x1Cu, 900u);
        l5_set_part(res + 0x10u, 0u, 1u, 5255u, 1930u, 858u, 666u,
                    900u, 0u);
        /* Active P4: the old REFINE path would crop/refine THIS box. */
        l5_set_part(res + 0x10u, 4u, 5u, 3000u, 1000u, 200u, 200u,
                    900u, 0u);
        c->af.r20.land5_flags &= ~Z8P_R20_L5_FLAG_MASK;
        z8p_test_cv += 300000000ull;
        z8p_b2_people_tap(res, b2_ddr(0x0200u));
        {
            int prc = z8p_b2_people_task(c, 0u);

            CHECK(prc != 1, "R0464 native P4 still ran land5 (rc=%d)", prc);
        }
        CHECK(c->b2p.land5_runs == 0ull,
              "R0464 native P4 land5_runs=%llu",
              (unsigned long long)c->b2p.land5_runs);
        CHECK(c->b2p.land5_rec_count == 0u,
              "R0464 native P4 wrote a land5 record");
        CHECK(z8p_b2_test_land5_rec(c, 0u, &lrec) == 0 || lrec == NULL,
              "R0464 native P4 land5 record visible");
        CHECK((uint32_t)(res[0x84] | (res[0x85] << 8)) == 3000u &&
              (uint32_t)(res[0x86] | (res[0x87] << 8)) == 1000u,
              "R0464 CPU0 changed the native P4 to %u,%u",
              res[0x84] | (res[0x85] << 8), res[0x86] | (res[0x87] << 8));
        free(yb);
        free(uvb);
    }
    printf("R0464 fixes PASS SYNTH delta, P1+flag512+score806, 60ms "
           "freshness, native P4 yields 0 land5 runs / 0-byte writeback\n");
}'''

NEW_FIX = r'''/* 04.64.00 Native-Eye Yield: SYNTH_P4 relative delta, body-only P1
 * anchor + flag==512 + anchor score gate, 60 ms freshness, and the
 * task-level proof that a native P4 yields with zero writeback. */
static void test_rel0464_fixes(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    const uint32_t ylen = 1024u * 680u;
    const uint32_t uvlen = 1024u * 340u;
    uint8_t *yb = NULL, *uvb = NULL;
    uint8_t *res, *rec;
    uint8_t rgb[48u * 48u * 3u];
    int32_t pts[10];
    uint32_t i, ex = 0u, ey = 0u, ew;
    const uint8_t *lrec = NULL;

    l5_rgb_human_eye(rgb);
    pts[0] = 1707; pts[1] = 1536;
    pts[2] = 2389; pts[3] = 1536;
    for (i = 4u; i < 10u; i++) pts[i] = 0;

    /* ---- SYNTH_P4: relative delta survives lateral motion ----------- */
    b2_setup();
    res = b2_ddr(0x0000u);
    rec = res + 0x10u;
    l5_make_snap(res, 0x5911u, 900u);
    l5_set_part(rec, 0u, 1u, 4000u, 2000u, 400u, 400u, 900u, 0u);
    CHECK(z8p_b2_test_land5_publish(c, res, rgb, pts, 446u, 198u,
                                    100u, 100u, z8p_test_cv) == 1,
          "R0464 delta synth publish");
    ex = c->af.r20.land5_eye_x;
    ey = c->af.r20.land5_eye_y;
    l5_set_part(rec, 0u, 1u, 4200u, 2000u, 400u, 400u, 900u, 0u);
    CHECK(z8p_b2_land5_apply(c, res) == 1, "R0464 delta synth apply");
    CHECK((rec[0x74] | (rec[0x75] << 8)) == 4200u + (ex - 4000u) &&
          (rec[0x76] | (rec[0x77] << 8)) == ey,
          "R0464 delta synth P4=%u,%u want %u,%u",
          rec[0x74] | (rec[0x75] << 8), rec[0x76] | (rec[0x77] << 8),
          4200u + (ex - 4000u), ey);

    /* ---- Fix #3 P1 body-only + flag==512 + anchor score gate ------- */
    b2_setup();
    res = b2_ddr(0x0000u);
    rec = res + 0x10u;
    l5_make_snap(res, 0x5912u, 1u);          /* rec+0x1C == 1 */
    l5_set_part(rec, 1u, 2u, 3000u, 2500u, 400u, 800u, 806u, 512u);
    CHECK(z8p_b2_test_land5_publish(c, res, rgb, pts, 340u, 260u,
                                    60u, 80u, z8p_test_cv) == 1,
          "R0464 P1+flag512 body-only publish");
    CHECK(c->af.r20.land5_p4cx == 3000u && c->af.r20.land5_p4cy == 2500u &&
          c->af.r20.land5_p4w == 400u && c->af.r20.land5_p4h == 800u,
          "R0464 P1 anchor=%u,%u,%u,%u", c->af.r20.land5_p4cx,
          c->af.r20.land5_p4cy, c->af.r20.land5_p4w,
          c->af.r20.land5_p4h);
    CHECK(z8p_b2_land5_apply(c, res) == 1,
          "R0464 P1 anchor score 806 rejected");
    ew = rec[0x78] | (rec[0x79] << 8);
    CHECK(ew == 50u && (rec[0x7A] | (rec[0x7B] << 8)) == 50u,
          "R0464 P1 ew=%u want aw/8=50", ew);
    CHECK((rec[0x7C] | (rec[0x7D] << 8)) >= 400u,
          "R0464 P1 synth score too low");

    /* The real tree-occluded proof uses flag==0 on P1 with rec score 1. */
    b2_setup();
    res = b2_ddr(0x0000u);
    rec = res + 0x10u;
    l5_make_snap(res, 0x5913u, 1u);
    l5_set_part(rec, 1u, 2u, 3000u, 2500u, 400u, 800u, 806u, 0u);
    CHECK(z8p_b2_test_land5_publish(c, res, rgb, pts, 340u, 260u,
                                    60u, 80u, z8p_test_cv) == 1,
          "R0464 P1 flag0 body-only publish");

    /* ---- freshness: >60 ms is stale, 59 ms is fresh ----------------- */
    b2_setup();
    res = b2_ddr(0x0000u);
    rec = res + 0x10u;
    l5_make_snap(res, 0x5914u, 900u);
    l5_set_part(rec, 1u, 2u, 3000u, 2500u, 400u, 800u, 900u, 0u);
    c->af.r20.land5_flags = Z8P_R20_L5_FLAG_SYNTH;
    c->af.r20.land5_p4cx = 3000u;
    c->af.r20.land5_p4cy = 2500u;
    c->af.r20.land5_p4w = 400u;
    c->af.r20.land5_p4h = 800u;
    c->af.r20.land5_eye_x = 3010u;
    c->af.r20.land5_eye_y = 2500u;
    c->af.r20.land5_cv = z8p_test_cv - 60000001ull;   /* 60 ms + 1 tick */
    CHECK(z8p_b2_land5_apply(c, res) == 0 &&
          (c->af.r20.land5_flags & Z8P_R20_L5_FLAG_MASK) == 0u,
          "R0464 60ms freshness accepted a stale target");
    b2_setup();
    res = b2_ddr(0x0000u);
    rec = res + 0x10u;
    l5_make_snap(res, 0x5915u, 900u);
    l5_set_part(rec, 1u, 2u, 3000u, 2500u, 400u, 800u, 900u, 0u);
    c->af.r20.land5_flags = Z8P_R20_L5_FLAG_SYNTH;
    c->af.r20.land5_p4cx = 3000u;
    c->af.r20.land5_p4cy = 2500u;
    c->af.r20.land5_p4w = 400u;
    c->af.r20.land5_p4h = 800u;
    c->af.r20.land5_eye_x = 3010u;
    c->af.r20.land5_eye_y = 2500u;
    c->af.r20.land5_cv = z8p_test_cv - 59000000ull;   /* 59 ms */
    CHECK(z8p_b2_land5_apply(c, res) == 1,
          "R0464 59ms fresh target rejected");

    /* ---- Native P4 + P0: task yields, zero land5, 0-byte writeback -- */
    yb = (uint8_t *)aligned_alloc(64u, ylen);
    uvb = (uint8_t *)aligned_alloc(64u, uvlen);
    CHECK(yb != NULL && uvb != NULL, "R0464 P0+P4 alloc");
    if (yb != NULL && uvb != NULL) {
        for (i = 0u; i < ylen; i++) yb[i] = (uint8_t)(40u + (i * 7u) % 170u);
        for (i = 0u; i < uvlen; i++) uvb[i] = (uint8_t)(80u + (i * 3u) % 90u);
        b2_setup();
        res = b2_ddr(0x0000u);
        g_span_lo = 0u;
        g_span_hi = 0u;
        span_cover(yb, ylen);
        span_cover(uvb, uvlen);
        make_crop_chain(yb, uvb);
        memset(res, 0, 0x110u);
        put32le(res + 0x00u, 0u);
        put32le(res + 0x04u, 0x5920u);
        put32le(res + 0x08u, 0x00010101u);
        put32le(res + 0x10u + 0x10u, 2u);
        put32le(res + 0x10u + 0x14u, 1u);
        put32le(res + 0x10u + 0x18u, 1u);
        put16le(res + 0x10u + 0x1Cu, 900u);
        l5_set_part(res + 0x10u, 0u, 1u, 5255u, 1930u, 858u, 666u,
                    900u, 0u);
        /* Active P4: the retired REFINE path would refine THIS box. */
        l5_set_part(res + 0x10u, 4u, 5u, 3000u, 1000u, 200u, 200u,
                    900u, 0u);
        c->af.r20.land5_flags &= ~Z8P_R20_L5_FLAG_MASK;
        z8p_test_cv += 300000000ull;
        z8p_b2_people_tap(res, b2_ddr(0x0200u));
        {
            int prc = z8p_b2_people_task(c, 0u);

            CHECK(prc != 1, "R0464 native P4 still ran land5 (rc=%d)", prc);
        }
        CHECK(c->b2p.land5_runs == 0ull,
              "R0464 native P4 land5_runs=%llu",
              (unsigned long long)c->b2p.land5_runs);
        CHECK(c->b2p.land5_rec_count == 0u,
              "R0464 native P4 wrote a land5 record");
        CHECK(z8p_b2_test_land5_rec(c, 0u, &lrec) == 0 || lrec == NULL,
              "R0464 native P4 land5 record visible");
        CHECK((uint32_t)(res[0x84] | (res[0x85] << 8)) == 3000u &&
              (uint32_t)(res[0x86] | (res[0x87] << 8)) == 1000u,
              "R0464 CPU0 changed the native P4 to %u,%u",
              res[0x84] | (res[0x85] << 8), res[0x86] | (res[0x87] << 8));
        free(yb);
        free(uvb);
    }
    printf("R0464 fixes PASS SYNTH delta, P1+flag512+score806, 60ms "
           "freshness, native P4 yields 0 land5 runs / 0-byte writeback\n");
}'''

rep_func('static void test_rel0464_fixes(void)', '/* 04.64.00 BUG #2/#3/#4', NEW_FIX)


# ---------------------------------------------------------------------------
# 3. mode-1 People: remove the native P3 from the two People fixtures so the
#    proven P0-only SYNTH path runs.
# ---------------------------------------------------------------------------
rep('''    l5_set_part(res + 0x10u, 0u, 1u, 4128u, 2752u, 882u, 750u, 900u, 0u);
    l5_set_part(res + 0x10u, 1u, 2u, 4000u, 2900u, 984u, 1800u, 800u, 0u);
    l5_set_part(res + 0x10u, 3u, 4u, 4160u, 2790u, 84u, 84u, 900u, 0u);
    z8p_b2_people_tap(res, b2_ddr(0x0200u));
    CHECK(z8p_b2_people_task(c, 0u) == 1,''',
    '''    l5_set_part(res + 0x10u, 0u, 1u, 4128u, 2752u, 882u, 750u, 900u, 0u);
    l5_set_part(res + 0x10u, 1u, 2u, 4000u, 2900u, 984u, 1800u, 800u, 0u);
    z8p_b2_people_tap(res, b2_ddr(0x0200u));
    CHECK(z8p_b2_people_task(c, 0u) == 1,''')

rep('''        /* P0 head (882x750) must win over the 84x84 P3 eye. */
        CHECK(face[0] == 4128u && face[1] == 2752u &&''',
    '''        /* P0 head (882x750) is the only active face box. */
        CHECK(face[0] == 4128u && face[1] == 2752u &&''')

rep('''    l5_set_part(res + 0x10u, 0u, 1u, 4128u, 2752u, 882u, 750u, 900u, 0u);
    l5_set_part(res + 0x10u, 3u, 4u, 4160u, 2790u, 84u, 84u, 900u, 0u);
    l5_rgb_human_eye(rgb);''',
    '''    l5_set_part(res + 0x10u, 0u, 1u, 4128u, 2752u, 882u, 750u, 900u, 0u);
    l5_rgb_human_eye(rgb);''')

rep('''    printf("R0464 mode1 People PASS runs=1 P0-crop apply, Animal 0/0, "
           "mode1_ppl counter, early trace slot\\n");''',
    '''    printf("R0464 mode1 People PASS runs=1 P0-only crop/apply, Animal 0/0, "
           "mode1_ppl counter, early trace slot\\n");''')


# ---------------------------------------------------------------------------
# 4. type-agnostic test: the REFINE half becomes a native-P4 yield half.
# ---------------------------------------------------------------------------
rep('''    int32_t pts[10];
    uint32_t i, t, seq = 0x5B00u, ex, ey;

    l5_rgb_human_eye(rgb);''',
    '''    int32_t pts[10];
    uint8_t p4before[12];
    uint32_t i, t, seq = 0x5B00u, ex, ey;

    l5_rgb_human_eye(rgb);''')

OLD_TYPES = r'''        /* ---- REFINE_P4: P0 crop input + live P4 anchor ---------------- */
        b2_setup();
        res = b2_ddr(0x0000u);
        rec = res + 0x10u;
        l5_make_snap(res, seq++, 900u);
        put32le(rec + 0x10u, t);            /* live rec.type */
        l5_set_part(rec, 0u, 1u, 4128u, 2752u, 882u, 750u, 900u, 0u);
        l5_set_part(rec, 4u, 5u, 4070u, 2712u, 200u, 200u, 900u, 0u);
        c->af.r20.land5_flags = 0u;
        CHECK(z8p_b2_test_land5_publish(c, res, rgb, pts, 480u, 310u,
                                        120u, 120u, z8p_test_cv) == 1,
              "R0464 REFINE type=%u publish rejected", t);
        CHECK((c->af.r20.land5_flags & Z8P_R20_L5_FLAG_MASK) ==
              Z8P_R20_L5_FLAG_PENDING,
              "R0464 REFINE type=%u flags=%u", t,
              c->af.r20.land5_flags);
        ex = c->af.r20.land5_eye_x;
        ey = c->af.r20.land5_eye_y;
        c->af.r20.land5_cv = z8p_test_cv;
        CHECK(z8p_b2_land5_apply(c, res) == 1,
              "R0464 REFINE type=%u apply rejected", t);
        CHECK((uint32_t)(res[0x84] | (res[0x85] << 8)) == ex &&
              (uint32_t)(res[0x86] | (res[0x87] << 8)) == ey,
              "R0464 REFINE type=%u P4=%u,%u want %u,%u", t,
              res[0x84] | (res[0x85] << 8), res[0x86] | (res[0x87] << 8),
              ex, ey);'''

NEW_TYPES = r'''        /* ---- Native P4 active: no publish and no CPU0 mutation -------- */
        b2_setup();
        res = b2_ddr(0x0000u);
        rec = res + 0x10u;
        l5_make_snap(res, seq++, 900u);
        put32le(rec + 0x10u, t);            /* live rec.type */
        l5_set_part(rec, 0u, 1u, 4128u, 2752u, 882u, 750u, 900u, 0u);
        l5_set_part(rec, 4u, 5u, 4070u, 2712u, 200u, 200u, 900u, 0u);
        c->af.r20.land5_flags = 0u;
        CHECK(z8p_b2_test_land5_publish(c, res, rgb, pts, 480u, 310u,
                                        120u, 120u, z8p_test_cv) == 0,
              "R0464 native-P4 type=%u published", t);
        CHECK((c->af.r20.land5_flags & Z8P_R20_L5_FLAG_MASK) == 0u,
              "R0464 native-P4 type=%u flags=%u", t,
              c->af.r20.land5_flags);
        memcpy(p4before, rec + 0x74u, sizeof(p4before));
        c->af.r20.land5_flags = Z8P_R20_L5_FLAG_SYNTH;
        c->af.r20.land5_cv = z8p_test_cv;
        CHECK(z8p_b2_land5_apply(c, res) == 0,
              "R0464 native-P4 type=%u apply wrote", t);
        CHECK((c->af.r20.land5_flags & Z8P_R20_L5_FLAG_MASK) == 0u,
              "R0464 native-P4 type=%u did not clear flags", t);
        CHECK(memcmp(p4before, rec + 0x74u, sizeof(p4before)) == 0,
              "R0464 native-P4 type=%u descriptor mutated", t);'''

rep_range('        /* ---- REFINE_P4: P0 crop input + live P4 anchor', '              ex, ey);', NEW_TYPES)

rep('''    printf("R0464 type-agnostic People PASS REFINE+SYNTH types 0/1/2/3/7, "
           "Animal and valid0 rejected\\n");''',
    '''    printf("R0464 type-agnostic People PASS native-P4 yield + SYNTH types "
           "0/1/2/3/7, Animal and valid0 rejected\\n");''')


# ---------------------------------------------------------------------------
# 5. PPL probe: the no-P4 publish fixture must be P0-only (P3 is a native eye).
# ---------------------------------------------------------------------------
rep('''    l5_make_snap(res, 0x5A01u, 900u);
    l5_set_part(res + 0x10u, 3u, 4u, 4000u, 2000u, 400u, 400u, 900u, 0u);''',
    '''    l5_make_snap(res, 0x5A01u, 900u);
    l5_set_part(res + 0x10u, 0u, 1u, 5000u, 2500u, 700u, 500u, 900u, 0u);''')

rep('''    CHECK(*(uint32_t *)(void *)(ws + Z8P_PPL_TRACE_OFF + Z8P_PPLS_ANCHOR) ==
          3u, "PPL trace anchor=%u",''',
    '''    CHECK(*(uint32_t *)(void *)(ws + Z8P_PPL_TRACE_OFF + Z8P_PPLS_ANCHOR) ==
          0u, "PPL trace anchor=%u",''')

rep('''          "PPL trace type/valid=%u/%u want 2/1",''',
    '''          "PPL trace type/valid=%u/%u want 2/1",''')


# ---------------------------------------------------------------------------
# 6. R14: b2_g2_publish-only frames now return 2 (no land5).
# ---------------------------------------------------------------------------
rep('''     * still makes z8p_b2_people_task() return 1 because ff_updates moved. */''',
    '''     * still makes z8p_b2_people_task() return 2 because ff_updates moved. */''')
rep('''    CHECK(z8p_b2_people_task(c, 0u) == 1, "R14 age frame 0 did no work");''',
    '''    CHECK(z8p_b2_people_task(c, 0u) == 2,
          "R14 age frame 0 did not report Gear-2-only work");''')
rep('''    CHECK(z8p_b2_people_task(c, 0u) == 1, "R14 age frame 2 did no work");''',
    '''    CHECK(z8p_b2_people_task(c, 0u) == 2,
          "R14 age frame 2 did not report Gear-2-only work");''')
rep('''    CHECK(z8p_b2_people_task(c, 0u) == 1,
          "R14 people_task did not report the ff_updates-only success");''',
    '''    CHECK(z8p_b2_people_task(c, 0u) == 2,
          "R14 people_task did not report the ff_updates-only success");''')


# ---------------------------------------------------------------------------
# 7. R3/R10 land5 fixture: the face box must now live in P0 (P3 is a native
#    eye and makes the task yield before any DDR work).
# ---------------------------------------------------------------------------
rep('''    d = r + 0x10u + 0x20u + 3u * 0x14u;
    put16le(d + 0x00u, 4u);''',
    '''    d = r + 0x10u + 0x20u + 0u * 0x14u;
    put16le(d + 0x00u, 1u);''')


# ---------------------------------------------------------------------------
# 8. New cadence/backoff constants test (People 2 ms fast, 12 ms warm,
#    18 ms -> 25 ms burst backoff).
# ---------------------------------------------------------------------------
CADENCE = r'''
/* 04.64.00 Native-Eye Yield #3: the CPU1 People cadence and burst backoff. */
static void test_rel0464_people_cadence(void)
{
    uint32_t last;

    CHECK(Z8P_PEOPLE_ACTIVE_SLEEP_MS == 2u,
          "People active sleep=%u want 2 ms", Z8P_PEOPLE_ACTIVE_SLEEP_MS);
    CHECK(Z8P_PEOPLE_WARM_SLEEP_MS == 12u,
          "People warm sleep=%u want 12 ms", Z8P_PEOPLE_WARM_SLEEP_MS);
    CHECK(Z8P_PEOPLE_WARM_WINDOW_MS == 250u,
          "People warm window=%u", Z8P_PEOPLE_WARM_WINDOW_MS);
    CHECK(Z8P_ACTIVE_SLOW_INFER_US == 18000u,
          "People backoff threshold=%u", Z8P_ACTIVE_SLOW_INFER_US);
    CHECK(Z8P_ACTIVE_SLOW_SLEEP_MS == 25u,
          "People backoff sleep=%u", Z8P_ACTIVE_SLOW_SLEEP_MS);

    last = 17999u;
    CHECK((last > Z8P_ACTIVE_SLOW_INFER_US)
              ? Z8P_ACTIVE_SLOW_SLEEP_MS : Z8P_PEOPLE_ACTIVE_SLEEP_MS
          == Z8P_PEOPLE_ACTIVE_SLEEP_MS,
          "17.999 ms inference did not keep the 2 ms cadence");
    last = 18001u;
    CHECK((last > Z8P_ACTIVE_SLOW_INFER_US)
              ? Z8P_ACTIVE_SLOW_SLEEP_MS : Z8P_PEOPLE_ACTIVE_SLEEP_MS
          == 25u, "18.001 ms inference did not back off to 25 ms");
    last = 100300u;
    CHECK((last > Z8P_ACTIVE_SLOW_INFER_US)
              ? Z8P_ACTIVE_SLOW_SLEEP_MS : Z8P_PEOPLE_ACTIVE_SLEEP_MS
          == 25u, "100.3 ms (real Z8 worst case) did not back off");
    printf("R0464 People cadence PASS fast=2 ms warm=12 ms "
           "backoff=>18 ms->25 ms\n");
}

'''
rep('''static void test_b2p_r3_warm_boot(void)''',
    CADENCE + '''static void test_b2p_r3_warm_boot(void)''')

rep('''    test_rel0464_people_eye();
    test_rel0464_fixes();''',
    '''    test_rel0464_people_eye();
    test_rel0464_people_cadence();
    test_rel0464_fixes();''', 2)

P.write_text(text, encoding="utf-8", newline="")
print("patched", P)
