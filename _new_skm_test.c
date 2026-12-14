static void skm_mkbox(uint8_t *base, uint32_t idx, uint32_t x, uint32_t y,
                      uint32_t w, uint32_t h, uint32_t score, uint32_t cls)
{
    uint8_t *p = base + 12u * idx;
    np2k_put16(p + 0u, (uint16_t)x);
    np2k_put16(p + 2u, (uint16_t)y);
    np2k_put16(p + 4u, (uint16_t)w);
    np2k_put16(p + 6u, (uint16_t)h);
    np2k_put16(p + 8u, (uint16_t)score);
    np2k_put16(p + 10u, (uint16_t)cls);
}

static void test_rel0470_skelmaster(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    z8p_np2k_live_t *live;
    z8p_np2k_fuse_stats_t *fs;
    z8p_np2k_skm_stats_t *skm;
    uint8_t *r, *rec;
    uint8_t raw[16u * 12u];
    uint32_t i, seq;
    np2k_tbox_t eye, head, nose, ear, ls, rs, beak, crown, wing, body;
    z8p_np2k_test_pose_t tp;
    z8p_np2k_vel_t vel;
    int32_t lx, ly;
    char path[1200];
    FILE *fh;
    uint8_t fbuf[Z8P_NP2K_FILE_BYTES];

    memset(z8p_test_control, 0, 16384u);
    memset(z8p_test_dma, 0, sizeof(z8p_test_dma));
    b2_setup();
    np2k_setup_v2();
    c = (z8p_control_t *)z8p_test_control;
    c->cntfrq = 1000000000ull;
    c->r16.lv_on = 1u;
    z8p_test_cv = 1000000000ull;
    live = z8p_np2k_live();
    CHECK(live != NULL, "NP2K live pointer");
    memset(live, 0, sizeof(*live));
    live->magic = Z8P_NP2K_LIVE_MAGIC;
    fs = &live->fuse;
    skm = &live->skm;
    CHECK(sizeof(z8p_np2k_skm_stats_t) == 92u &&
          __builtin_offsetof(z8p_np2k_file_t, skm_magic) == 0x3A0u &&
          __builtin_offsetof(z8p_np2k_file_t, crc32) == 0x7FCu,
          "SKM1 ABI size/offsets");

    /* ---------------- People 3-tier pose solver ---------------- */
    memset(raw, 0, sizeof(raw));
    skm_mkbox(raw, 0u, 192u, 128u, 10u, 8u, 420u, 0u);
    skm_mkbox(raw, 1u, 194u, 130u, 8u, 8u, 420u, 2u);
    skm_mkbox(raw, 2u, 192u, 120u, 20u, 20u, 500u, 9u);
    CHECK(z8p_np2k_test_ppl_pose(raw, 3u, 0u, 0u, 0u, 0u, 0u, &tp) == 1 &&
          tp.tier == 1u && tp.ex == 4128u && tp.ey == 2752u &&
          tp.corr == 1u && tp.has_head == 1u && tp.hx == 4128u &&
          tp.hw == 430u,
          "People Tier1 tier=%u ex=%u ey=%u corr=%u head=%u/%u",
          tp.tier, tp.ex, tp.ey, tp.corr, tp.has_head, tp.hw);

    memset(raw, 0, sizeof(raw));
    skm_mkbox(raw, 0u, 192u, 128u, 20u, 20u, 420u, 9u);
    skm_mkbox(raw, 1u, 194u, 130u, 8u, 8u, 400u, 2u);
    skm_mkbox(raw, 2u, 194u, 128u, 8u, 8u, 400u, 3u);
    CHECK(z8p_np2k_test_ppl_pose(raw, 3u, 0u, 0u, 0u, 0u, 0u, &tp) == 1 &&
          tp.tier == 2u && tp.ex == 4150u && tp.ey == 2752u &&
          tp.corr == 1u && tp.has_head == 1u,
          "People Tier2 tier=%u ex=%u ey=%u corr=%u",
          tp.tier, tp.ex, tp.ey, tp.corr);

    memset(raw, 0, sizeof(raw));
    skm_mkbox(raw, 0u, 175u, 140u, 10u, 10u, 500u, 5u);
    skm_mkbox(raw, 1u, 209u, 140u, 10u, 10u, 480u, 6u);
    CHECK(z8p_np2k_test_ppl_pose(raw, 2u, 0u, 0u, 0u, 0u, 0u, &tp) == 1 &&
          tp.tier == 3u && tp.ex == 4128u && tp.ey == 2623u &&
          tp.corr == 1u && tp.hw == 731u && tp.sc == 480u,
          "People Tier3 tier=%u ex=%u ey=%u hw=%u sc=%u",
          tp.tier, tp.ex, tp.ey, tp.hw, tp.sc);
    CHECK(z8p_np2k_test_ppl_pose(raw, 2u, 1u, 4128u, 2000u,
                                 300u, 300u, &tp) == 1 && tp.tier == 0u,
          "People Tier3 ROI reject");

    /* ---------------- Bird 3-tier pose solver ---------------- */
    memset(raw, 0, sizeof(raw));
    skm_mkbox(raw, 0u, 192u, 128u, 8u, 8u, 420u, 0u);
    skm_mkbox(raw, 1u, 194u, 130u, 8u, 8u, 400u, 2u);
    CHECK(z8p_np2k_test_bird_pose(raw, 2u, 0u, 0u, 0u, 0u, 0u,
                                  600u, 480u, &tp) == 1 &&
          tp.tier == 1u && tp.ex == 4128u && tp.ey == 2752u &&
          tp.corr == 1u,
          "Bird Tier1 tier=%u ex=%u ey=%u corr=%u",
          tp.tier, tp.ex, tp.ey, tp.corr);

    memset(raw, 0, sizeof(raw));
    skm_mkbox(raw, 0u, 190u, 128u, 8u, 8u, 400u, 2u);
    skm_mkbox(raw, 1u, 194u, 130u, 8u, 8u, 400u, 3u);
    CHECK(z8p_np2k_test_bird_pose(raw, 2u, 0u, 0u, 0u, 0u, 0u,
                                  600u, 480u, &tp) == 1 &&
          tp.tier == 2u && tp.ex == 4107u && tp.ey == 2752u &&
          tp.corr == 1u,
          "Bird Tier2 tier=%u ex=%u ey=%u", tp.tier, tp.ex, tp.ey);

    memset(raw, 0, sizeof(raw));
    skm_mkbox(raw, 0u, 192u, 128u, 8u, 8u, 460u, 3u);
    skm_mkbox(raw, 1u, 200u, 130u, 8u, 8u, 400u, 4u);
    CHECK(z8p_np2k_test_bird_pose(raw, 2u, 0u, 0u, 0u, 0u, 0u,
                                  600u, 480u, &tp) == 1 &&
          tp.tier == 3u && tp.ex == 4128u && tp.corr == 1u,
          "Bird Tier3 crown+wing tier=%u ex=%u", tp.tier, tp.ex);

    /* ---------------- zero-division velocity EMA ---------------- */
    memset(&vel, 0, sizeof(vel));
    CHECK(z8p_np2k_test_vel(&vel, 1000u, 1000u, 100000000ull,
                            180u, 120u, 0u, &lx, &ly) == 1 &&
          lx == 0 && ly == 0, "VEL first sample lead=%d/%d", lx, ly);
    CHECK(z8p_np2k_test_vel(&vel, 1100u, 1000u, 150000000ull,
                            180u, 120u, 0u, &lx, &ly) == 1 &&
          vel.vx == 50 && lx == 25,
          "VEL integrate vx=%d lead=%d", vel.vx, lx);
    CHECK(z8p_np2k_test_vel(&vel, 1100u, 1000u, 200000000ull,
                            180u, 120u, 0u, &lx, &ly) == 1 &&
          vel.vx == 0 && lx == 0, "VEL stop vx=%d lead=%d", vel.vx, lx);
    (void)z8p_np2k_test_vel(&vel, 1200u, 1000u, 250000000ull,
                            180u, 120u, 0u, &lx, &ly);
    CHECK(z8p_np2k_test_vel(&vel, 1100u, 1000u, 300000000ull,
                            180u, 120u, 0u, &lx, &ly) == 1 &&
          vel.vx < 0 && lx < 0, "VEL reversal vx=%d lead=%d", vel.vx, lx);
    CHECK(z8p_np2k_test_vel(&vel, 1100u, 1000u, 305000000ull,
                            180u, 120u, 0u, &lx, &ly) == 0 &&
          lx < 0, "VEL <8ms reuse lead=%d", lx);
    CHECK(z8p_np2k_test_vel(&vel, 1100u, 1000u, 500000000ull,
                            180u, 120u, 0u, &lx, &ly) == -1 &&
          lx == 0 && ly == 0 && vel.vx == 0,
          "VEL stale reset vx=%d lead=%d", vel.vx, lx);
    (void)z8p_np2k_test_vel(&vel, 1000u, 1000u, 550000000ull,
                            180u, 120u, 0u, &lx, &ly);
    CHECK(z8p_np2k_test_vel(&vel, 3000u, 1000u, 600000000ull,
                            180u, 120u, 0u, &lx, &ly) == -1 &&
          lx == 0, "VEL jump reset lead=%d", lx);
    (void)z8p_np2k_test_vel(&vel, 3000u, 1000u, 610000000ull,
                            180u, 120u, 0u, &lx, &ly);
    CHECK(z8p_np2k_test_vel(&vel, 3100u, 1000u, 660000000ull,
                            180u, 120u, 1u, &lx, &ly) == 1 &&
          lx == 0 && ly == 0 && vel.vx > 0,
          "VEL observe_only lead=%d/%d", lx, ly);

    /* ---------------- People Tier1 active P4 synthesis --------- */
    memset(live, 0, sizeof(*live));
    live->magic = Z8P_NP2K_LIVE_MAGIC;
    fs = &live->fuse;
    skm = &live->skm;
    c->np2k_dual.mode_2c94 = 2u;
    seq = 1u;
    r = np2k_new_result(0x100000u, 0u, seq);
    rec = r + 0x10u;
    np2k_people_rec(r, 900u);
    np2k_part(rec, 0u, 4128u, 2752u, 400u, 400u, 900u, 0u);
    eye.x = 192u; eye.y = 128u; eye.w = 10u; eye.h = 8u;
    eye.score = 420u; eye.cls = 0u;
    head.x = 192u; head.y = 128u; head.w = 20u; head.h = 20u;
    head.score = 500u; head.cls = 9u;
    {
        np2k_tbox_t bb[2] = { eye, head };
        np2k_h2_boxes(bb, 2u);
    }
    CHECK(z8p_np2k_people_fuse(c, r) == 1 &&
          np2k_get16(rec + 0x74u) == 4128u &&
          np2k_get16(rec + 0x76u) == 2752u &&
          np2k_get16(rec + 0x78u) == ((400u * 43u) >> 8) &&
          fs->ppl_synth_p4 == 1u,
          "People Tier1 P4 %u,%u w=%u synth=%u",
          np2k_get16(rec + 0x74u), np2k_get16(rec + 0x76u),
          np2k_get16(rec + 0x78u), fs->ppl_synth_p4);

    /* ---------------- People Tier2 P1 body + head promote ------- */
    r = np2k_new_result(0x100000u, 0u, ++seq);
    rec = r + 0x10u;
    np2k_people_rec(r, 800u);
    np2k_part(rec, 0u, 0u, 0u, 0u, 0u, 0u, 1u);
    np2k_part(rec, 1u, 4128u, 2752u, 800u, 1200u, 800u, 0u);
    {
        np2k_tbox_t bb[3];
        head.x = 192u; head.y = 128u; head.w = 20u; head.h = 20u;
        head.score = 420u; head.cls = 9u;
        nose.x = 194u; nose.y = 130u; nose.w = 8u; nose.h = 8u;
        nose.score = 400u; nose.cls = 2u;
        ear.x = 194u; ear.y = 128u; ear.w = 8u; ear.h = 8u;
        ear.score = 400u; ear.cls = 3u;
        bb[0] = head; bb[1] = nose; bb[2] = ear;
        np2k_h2_boxes(bb, 3u);
    }
    CHECK(z8p_np2k_people_fuse(c, r) == 1 &&
          np2k_get16(rec + 0x74u) == 4150u &&
          np2k_get16(rec + 0x24u) == 4128u &&
          np2k_get16(rec + 0x28u) == 430u &&
          skm->ppl_tier2_head == 1u,
          "People Tier2 P4=%u,%u P0=%u,%u %ux%u tier2=%u",
          np2k_get16(rec + 0x74u), np2k_get16(rec + 0x76u),
          np2k_get16(rec + 0x24u), np2k_get16(rec + 0x26u),
          np2k_get16(rec + 0x28u), np2k_get16(rec + 0x2Au),
          skm->ppl_tier2_head);

    /* ---------------- People Tier3 shoulders -> neck-up head ---- */
    r = np2k_new_result(0x100000u, 0u, ++seq);
    rec = r + 0x10u;
    np2k_people_rec(r, 900u);
    np2k_part(rec, 0u, 4128u, 2752u, 400u, 400u, 900u, 0u);
    {
        np2k_tbox_t bb[2];
        ls.x = 175u; ls.y = 140u; ls.w = 10u; ls.h = 10u;
        ls.score = 500u; ls.cls = 5u;
        rs.x = 209u; rs.y = 140u; rs.w = 10u; rs.h = 10u;
        rs.score = 480u; rs.cls = 6u;
        bb[0] = ls; bb[1] = rs;
        np2k_h2_boxes(bb, 2u);
    }
    CHECK(z8p_np2k_people_fuse(c, r) == 1 &&
          np2k_get16(rec + 0x24u) == 4128u &&
          np2k_get16(rec + 0x26u) == 2623u &&
          np2k_get16(rec + 0x28u) == 731u &&
          np2k_get16(rec + 0x2Eu) == 0u &&
          skm->ppl_tier3_shldr == 1u && fs->ppl_head_promote == 1u,
          "People Tier3 head=%u,%u %ux%u shldr=%u",
          np2k_get16(rec + 0x24u), np2k_get16(rec + 0x26u),
          np2k_get16(rec + 0x28u), np2k_get16(rec + 0x2Au),
          skm->ppl_tier3_shldr);

    /* ---------------- fast-motion takeover vs calm yield --------- */
    memset(live, 0, sizeof(*live));
    live->magic = Z8P_NP2K_LIVE_MAGIC;
    fs = &live->fuse;
    skm = &live->skm;
    z8p_test_cv += 1000000ull;
    for (i = 0u; i < 3u; i++) {
        r = np2k_new_result(0x100000u, 0u, 10u + i);
        rec = r + 0x10u;
        np2k_people_rec(r, 900u);
        np2k_part(rec, 0u, 4000u + 120u * i, 2752u, 400u, 400u, 900u, 0u);
        np2k_part(rec, 4u, 4000u + 120u * i, 2752u, 50u, 50u, 900u, 0u);
        z8p_test_cv += 10000000ull;
        eye.x = 0u;
        np2k_h2_boxes(&eye, 0u);
        CHECK(z8p_np2k_people_fuse(c, r) == 0,
              "People native warm frame %u", i);
    }
    {
        r = np2k_new_result(0x100000u, 0u, 20u);
        rec = r + 0x10u;
        np2k_people_rec(r, 900u);
        np2k_part(rec, 0u, 4360u, 2752u, 400u, 400u, 900u, 0u);
        np2k_part(rec, 4u, 4360u, 2752u, 50u, 50u, 900u, 0u);
        z8p_test_cv += 10000000ull;
        {
            np2k_tbox_t bb[2];
            eye.x = 210u; eye.y = 128u; eye.w = 10u; eye.h = 8u;
            eye.score = 420u; eye.cls = 0u;
            head.x = 210u; head.y = 128u; head.w = 20u; head.h = 20u;
            head.score = 500u; head.cls = 9u;
            bb[0] = eye; bb[1] = head;
            np2k_h2_boxes(bb, 2u);
        }
        CHECK(z8p_np2k_people_fuse(c, r) == 1 &&
              np2k_get16(rec + 0x74u) > 4515u &&
              skm->ppl_master_takeover == 1u &&
              skm->ppl_vel_lead >= 1u,
              "People takeover P4x=%u takeover=%u lead=%u",
              np2k_get16(rec + 0x74u), skm->ppl_master_takeover,
              skm->ppl_vel_lead);
    }
    for (i = 0u; i < 2u; i++) {
        r = np2k_new_result(0x100000u, 0u, 30u + i);
        rec = r + 0x10u;
        np2k_people_rec(r, 900u);
        np2k_part(rec, 0u, 4300u, 2752u, 400u, 400u, 900u, 0u);
        np2k_part(rec, 4u, 4300u, 2752u, 50u, 50u, 900u, 0u);
        z8p_test_cv += 10000000ull;
        np2k_h2_boxes(&eye, 0u);
        (void)z8p_np2k_people_fuse(c, r);
    }
    {
        r = np2k_new_result(0x100000u, 0u, 40u);
        rec = r + 0x10u;
        np2k_people_rec(r, 900u);
        np2k_part(rec, 0u, 4300u, 2752u, 400u, 400u, 900u, 0u);
        np2k_part(rec, 4u, 4300u, 2752u, 50u, 50u, 900u, 0u);
        z8p_test_cv += 10000000ull;
        {
            np2k_tbox_t bb[2];
            eye.x = 201u; eye.y = 128u;
            bb[0] = eye; head.x = 201u; bb[1] = head;
            np2k_h2_boxes(bb, 2u);
        }
        CHECK(z8p_np2k_people_fuse(c, r) == 0 &&
              fs->ppl_yield_native >= 1u,
              "People calm native yield=%u takeover=%u",
              fs->ppl_yield_native, skm->ppl_master_takeover);
    }

    /* ---------------- mode1 30-frame persistent People lock ----- */
    memset(live, 0, sizeof(*live));
    live->magic = Z8P_NP2K_LIVE_MAGIC;
    fs = &live->fuse;
    skm = &live->skm;
    c->np2k_dual.mode_2c94 = 2u;
    r = np2k_new_result(0x100000u, 1u, 100u);
    rec = r + 0x10u;
    np2k_people_rec(r, 900u);
    np2k_part(rec, 0u, 4128u, 2752u, 400u, 400u, 900u, 0u);
    {
        np2k_tbox_t bb[2];
        eye.x = 192u; eye.y = 128u; eye.score = 450u; eye.cls = 0u;
        head.x = 192u; head.y = 128u; head.w = 20u; head.h = 20u;
        head.score = 500u; head.cls = 9u;
        bb[0] = eye; bb[1] = head;
        np2k_h2_boxes(bb, 2u);
    }
    CHECK(z8p_np2k_people_fuse(c, r) == 1 && live->saved_ppl_valid == 1u,
          "People mode1 seed");
    for (i = 0u; i < 30u; i++) {
        r = np2k_new_result(0x100000u, 1u, 200u + i);
        rec = r + 0x10u;
        put32le(rec + 0x10u, 7u);
        put32le(rec + 0x14u, 6u);
        put32le(rec + 0x18u, 0u);
        z8p_test_cv += 10000000ull;
        {
            np2k_tbox_t bb[2];
            bb[0] = eye; bb[1] = head;
            np2k_h2_boxes(bb, 2u);
        }
        CHECK(z8p_np2k_people_fuse(c, r) == 1 &&
              np2k_get32(rec + 0x14u) == 1u &&
              np2k_get32(rec + 0x18u) == 1u,
              "People m1 bridge %u", i);
    }
    CHECK(live->saved_ppl_bridge_run == 30u &&
          fs->ppl_bridge_drop == 30u && skm->ppl_bridge_m1 == 30u,
          "People m1 lock run=%u drop=%u m1=%u",
          live->saved_ppl_bridge_run, fs->ppl_bridge_drop,
          skm->ppl_bridge_m1);
    r = np2k_new_result(0x100000u, 1u, 300u);
    rec = r + 0x10u;
    put32le(rec + 0x10u, 7u);
    put32le(rec + 0x14u, 6u);
    put32le(rec + 0x18u, 0u);
    np2k_h2_boxes(&eye, 1u);
    CHECK(z8p_np2k_people_fuse(c, r) == 0, "People m1 cap 30");

    c->np2k_dual.mode_2c94 = 5u;
    r = np2k_new_result(0x100000u, 1u, 301u);
    rec = r + 0x10u;
    put32le(rec + 0x10u, 7u);
    put32le(rec + 0x14u, 6u);
    put32le(rec + 0x18u, 0u);
    CHECK(z8p_np2k_people_fuse(c, r) == 0,
          "People bridge isolated from mode_2c94=5");

    /* ---------------- cold tree-trunk peek-out ------------------ */
    c->np2k_dual.mode_2c94 = 0u;
    z8p_test_cv += 1100000000ull;
    {
        np2k_tbox_t bb[2];
        eye.x = 300u; eye.y = 200u; eye.score = 480u; eye.cls = 0u;
        head.x = 300u; head.y = 200u; head.w = 20u; head.h = 20u;
        head.score = 500u; head.cls = 9u;
        bb[0] = eye; bb[1] = head;
        np2k_h2_boxes(bb, 2u);
    }
    r = np2k_new_result(0x100000u, 0u, 400u);
    rec = r + 0x10u;
    put32le(rec + 0x10u, 7u);
    put32le(rec + 0x14u, 6u);
    put32le(rec + 0x18u, 0u);
    CHECK(z8p_np2k_people_fuse(c, r) == 1 &&
          np2k_get16(rec + 0x74u) == 6450u &&
          skm->ppl_cold_peek == 1u &&
          live->saved_ppl_cold_run == 1u,
          "People cold peek P4=%u,%u peek=%u",
          np2k_get16(rec + 0x74u), np2k_get16(rec + 0x76u),
          skm->ppl_cold_peek);

    /* ---------------- Bird mode1 fullarea P4 synthesis ---------- */
    memset(live, 0, sizeof(*live));
    live->magic = Z8P_NP2K_LIVE_MAGIC;
    fs = &live->fuse;
    skm = &live->skm;
    c->np2k_dual.mode_2c94 = 5u;
    r = np2k_new_result(0x100000u, 1u, 500u);
    rec = r + 0x10u;
    put32le(rec + 0x10u, 2u);
    put32le(rec + 0x14u, 2u);
    put32le(rec + 0x18u, 1u);
    put32le(rec + 0x1Cu, 900u);
    np2k_part(rec, 0u, 4000u, 2600u, 400u, 300u, 900u, 0u);
    np2k_part(rec, 4u, 0u, 0u, 0u, 0u, 0u, 1u);
    {
        np2k_tbox_t bb[2];
        eye.x = 192u; eye.y = 128u; eye.score = 420u; eye.cls = 0u;
        beak.x = 194u; beak.y = 130u; beak.score = 400u; beak.cls = 2u;
        bb[0] = eye; bb[1] = beak;
        np2k_h3_boxes(bb, 2u);
    }
    CHECK(z8p_np2k_bird_fuse(c, r) == 1 &&
          np2k_get16(rec + 0x74u) == 4128u &&
          np2k_get16(rec + 0x78u) == ((400u * 43u) >> 8) &&
          np2k_get16(rec + 0x7Eu) == 0u &&
          skm->bird_p4_synth == 1u,
          "Bird fullarea P4 synth x=%u w=%u synth=%u",
          np2k_get16(rec + 0x74u), np2k_get16(rec + 0x78u),
          skm->bird_p4_synth);

    r = np2k_new_result(0x100000u, 1u, 501u);
    rec = r + 0x10u;
    put32le(rec + 0x10u, 2u);
    put32le(rec + 0x14u, 2u);
    put32le(rec + 0x18u, 1u);
    put32le(rec + 0x1Cu, 900u);
    np2k_part(rec, 0u, 0u, 0u, 0u, 0u, 0u, 1u);
    np2k_part(rec, 1u, 4000u, 2600u, 400u, 300u, 900u, 0u);
    np2k_part(rec, 4u, 0u, 0u, 0u, 0u, 0u, 1u);
    {
        np2k_tbox_t bb[2];
        bb[0] = eye; bb[1] = beak;
        np2k_h3_boxes(bb, 2u);
    }
    CHECK(z8p_np2k_bird_fuse(c, r) == 1 &&
          np2k_get16(rec + 0x24u) == 4128u &&
          np2k_get16(rec + 0x28u) == 200u,
          "Bird P1 P0 synth %u,%u %ux%u",
          np2k_get16(rec + 0x24u), np2k_get16(rec + 0x26u),
          np2k_get16(rec + 0x28u), np2k_get16(rec + 0x2Au));

    /* ---------------- wide fast-pan ROI vs tiny tight ROI ------- */
    memset(live, 0, sizeof(*live));
    live->magic = Z8P_NP2K_LIVE_MAGIC;
    fs = &live->fuse;
    skm = &live->skm;
    r = np2k_new_result(0x100000u, 2u, 600u);
    rec = r + 0x10u;
    put32le(rec + 0x10u, 2u);
    put32le(rec + 0x14u, 1u);
    put32le(rec + 0x18u, 1u);
    put32le(rec + 0x1Cu, 900u);
    np2k_part(rec, 3u, 4128u, 2752u, 400u, 300u, 800u, 0u);
    {
        np2k_tbox_t bb[2];
        eye.x = 206u; eye.y = 128u; eye.score = 420u; eye.cls = 0u;
        beak.x = 207u; beak.y = 129u; beak.score = 400u; beak.cls = 2u;
        bb[0] = eye; bb[1] = beak;
        np2k_h3_boxes(bb, 2u);
    }
    CHECK(z8p_np2k_bird_fuse(c, r) == 1 &&
          np2k_get16(rec + 0x60u) == 4429u &&
          skm->bird_wide_roi == 1u,
          "Bird wide ROI P3=%u wide=%u",
          np2k_get16(rec + 0x60u), skm->bird_wide_roi);

    memset(live, 0, sizeof(*live));
    live->magic = Z8P_NP2K_LIVE_MAGIC;
    fs = &live->fuse;
    skm = &live->skm;
    r = np2k_new_result(0x100000u, 2u, 601u);
    rec = r + 0x10u;
    put32le(rec + 0x10u, 2u);
    put32le(rec + 0x14u, 1u);
    put32le(rec + 0x18u, 1u);
    put32le(rec + 0x1Cu, 900u);
    np2k_part(rec, 3u, 4128u, 2752u, 300u, 200u, 800u, 0u);
    {
        np2k_tbox_t bb[2];
        eye.x = 202u; eye.y = 128u;
        beak.x = 203u; beak.y = 129u;
        bb[0] = eye; bb[1] = beak;
        np2k_h3_boxes(bb, 2u);
    }
    CHECK(z8p_np2k_bird_fuse(c, r) == 0 && skm->bird_wide_roi == 0u,
          "Bird tiny tight ROI rejected");

    /* ---------------- Bird 30-frame mode2 bridge ---------------- */
    memset(live, 0, sizeof(*live));
    live->magic = Z8P_NP2K_LIVE_MAGIC;
    fs = &live->fuse;
    skm = &live->skm;
    r = np2k_new_result(0x100000u, 2u, 700u);
    rec = r + 0x10u;
    put32le(rec + 0x10u, 2u);
    put32le(rec + 0x14u, 1u);
    put32le(rec + 0x18u, 1u);
    put32le(rec + 0x1Cu, 900u);
    np2k_part(rec, 3u, 4128u, 2752u, 400u, 300u, 800u, 0u);
    {
        np2k_tbox_t bb[2];
        eye.x = 192u; eye.y = 128u;
        beak.x = 194u; beak.y = 130u;
        bb[0] = eye; bb[1] = beak;
        np2k_h3_boxes(bb, 2u);
    }
    CHECK(z8p_np2k_bird_fuse(c, r) == 1, "Bird m2 seed");
    for (i = 0u; i < 30u; i++) {
        r = np2k_new_result(0x100000u, 2u, 800u + i);
        rec = r + 0x10u;
        put32le(rec + 0x10u, 2u);
        put32le(rec + 0x14u, 1u);
        put32le(rec + 0x18u, 0u);
        z8p_test_cv += 10000000ull;
        {
            np2k_tbox_t bb[2];
            bb[0] = eye; bb[1] = beak;
            np2k_h3_boxes(bb, 2u);
        }
        CHECK(z8p_np2k_bird_fuse(c, r) == 1 &&
              np2k_get16(rec + 0x60u) == 4128u,
              "Bird m2 bridge %u", i);
    }
    CHECK(live->saved_bird_bridge_run == 30u &&
          skm->bird_bridge_drop == 30u,
          "Bird m2 bridge run=%u drop=%u",
          live->saved_bird_bridge_run, skm->bird_bridge_drop);
    r = np2k_new_result(0x100000u, 2u, 900u);
    rec = r + 0x10u;
    put32le(rec + 0x10u, 2u);
    put32le(rec + 0x14u, 1u);
    put32le(rec + 0x18u, 0u);
    np2k_h3_boxes(&eye, 1u);
    CHECK(z8p_np2k_bird_fuse(c, r) == 0, "Bird m2 cap 30");

    /* ---------------- Bird mode1 mode_2c94==5 bridge ------------ */
    memset(live, 0, sizeof(*live));
    live->magic = Z8P_NP2K_LIVE_MAGIC;
    fs = &live->fuse;
    skm = &live->skm;
    c->np2k_dual.mode_2c94 = 5u;
    r = np2k_new_result(0x100000u, 1u, 1000u);
    rec = r + 0x10u;
    put32le(rec + 0x10u, 2u);
    put32le(rec + 0x14u, 2u);
    put32le(rec + 0x18u, 1u);
    put32le(rec + 0x1Cu, 900u);
    np2k_part(rec, 0u, 4000u, 2600u, 400u, 300u, 900u, 0u);
    np2k_part(rec, 4u, 0u, 0u, 0u, 0u, 0u, 1u);
    {
        np2k_tbox_t bb[2];
        bb[0] = eye; bb[1] = beak;
        np2k_h3_boxes(bb, 2u);
    }
    CHECK(z8p_np2k_bird_fuse(c, r) == 1 &&
          live->saved_bird_mode == 1u, "Bird m1 seed");
    r = np2k_new_result(0x100000u, 1u, 1001u);
    rec = r + 0x10u;
    put32le(rec + 0x10u, 2u);
    put32le(rec + 0x14u, 2u);
    put32le(rec + 0x18u, 0u);
    z8p_test_cv += 10000000ull;
    {
        np2k_tbox_t bb[2];
        bb[0] = eye; bb[1] = beak;
        np2k_h3_boxes(bb, 2u);
    }
    CHECK(z8p_np2k_bird_fuse(c, r) == 1 &&
          np2k_get16(rec + 0x74u) == 4128u &&
          np2k_get16(rec + 0x24u) == 4128u &&
          skm->bird_bridge_drop == 1u,
          "Bird m1 bridge P4=%u P0=%u drop=%u",
          np2k_get16(rec + 0x74u), np2k_get16(rec + 0x24u),
          skm->bird_bridge_drop);

    c->np2k_dual.mode_2c94 = 2u;
    r = np2k_new_result(0x100000u, 1u, 1002u);
    rec = r + 0x10u;
    put32le(rec + 0x10u, 2u);
    put32le(rec + 0x14u, 2u);
    put32le(rec + 0x18u, 0u);
    CHECK(z8p_np2k_bird_fuse(c, r) == 0,
          "Bird m1 bridge isolated from mode_2c94=2");

    /* ---------------- Hook #1 fast-pan override gate ------------- */
    memset(live, 0, sizeof(*live));
    live->magic = Z8P_NP2K_LIVE_MAGIC;
    live->vel_bird.valid = 1u;
    live->vel_bird.vx = 100;
    {
        np2k_tbox_t bb[2];
        eye.x = 192u; eye.y = 128u;
        beak.x = 194u; beak.y = 130u;
        bb[0] = eye; bb[1] = beak;
        np2k_h3_boxes(bb, 2u);
    }
    CHECK(z8p_np2k_bird_fast_ready(c) == 1, "Bird fast override ready");
    live->vel_bird.vx = 0;
    CHECK(z8p_np2k_bird_fast_ready(c) == 0, "Bird fast override slow");

    /* ---------------- Hook #7 foreground depth memory ----------- */
    {
        static uint8_t ctxbuf[0x76000];
        uint8_t outer[0x100];
        uint8_t *ctx = ctxbuf;
        struct r16_vote_buf vb;
        int32_t twords[2];
        uint64_t ctxva, outerva;
        int32_t rout, cold_rout;
        uint32_t cold_ov;
        static const int32_t kpass[2] = {100, 100};
        static const int32_t ksplit[2] = {100, 1000};
        static const int32_t krack[2] = {4000, 5000};
        static const uint32_t ids[2] = {0u, 1u};

        b2_setup();
        c = (z8p_control_t *)z8p_test_control;
        c->cntfrq = 1000000000ull;
        memset(ctxbuf, 0, sizeof(ctxbuf));
        memset(outer, 0, sizeof(outer));
        ctxva = (uint64_t)(uintptr_t)ctx;
        outerva = (uint64_t)(uintptr_t)outer;
        twords[0] = 0;
        twords[1] = 400;
        *(uint64_t *)(void *)(outer + 0x98) =
            (uint64_t)(uintptr_t)&twords[0];
        *(uint64_t *)(void *)(outer + 0xC0) = ctxva;
        live = z8p_np2k_live();
        CHECK(live != NULL, "Depth live pointer");
        memset(live, 0, sizeof(*live));
        live->magic = Z8P_NP2K_LIVE_MAGIC;
        z8p_r19_reset(c);
        z8p_r20_vis_box(c, 40u, 80u, 1u);
        r19_fill_grid(ctx, 0, 0u);

        /* Cold <3 frames: no depth bonus, output is bit-identical. */
        r16_vote_fill(&vb, 2u, ksplit, ids);
        cold_rout = z8p_r19_grid_vote(2u, (const uint8_t *)&vb, 0,
                                      ctxva, outerva);
        cold_ov = c->r19.vote.overrides;
        CHECK(cold_rout == 1 && live->depth_conf == 0u,
              "H7 cold split out=%d conf=%u", cold_rout, live->depth_conf);

        /* Three non-split passes build foreground depth 100. */
        for (i = 0u; i < 3u; i++) {
            z8p_test_cv += 10000000ull;
            r16_vote_fill(&vb, 2u, kpass, ids);
            CHECK(z8p_r19_grid_vote(2u, (const uint8_t *)&vb, 0,
                                    ctxva, outerva) == 0,
                  "H7 depth build pass %u", i);
        }
        CHECK(live->depth_conf == 3u && live->depth_pos == 100,
              "H7 depth build conf=%u pos=%d",
              live->depth_conf, live->depth_pos);

        /* Intruding background at 1000 wins without memory, but loses to the
         * foreground +12 depth bonus now. */
        r19_fill_grid(ctx, 1000, 1u);
        z8p_test_cv += 10000000ull;
        r16_vote_fill(&vb, 2u, ksplit, ids);
        rout = z8p_r19_grid_vote(2u, (const uint8_t *)&vb, 0,
                                 ctxva, outerva);
        CHECK(rout == 0 && live->skm.h7_depth_hold >= 1u,
              "H7 depth hold out=%d hold=%u", rout,
              live->skm.h7_depth_hold);

        /* Six far splits rack the memory to the new subject. */
        r19_fill_grid(ctx, 5000, 1u);
        for (i = 0u; i < 6u; i++) {
            z8p_test_cv += 10000000ull;
            r16_vote_fill(&vb, 2u, krack, ids);
            rout = z8p_r19_grid_vote(2u, (const uint8_t *)&vb, 0,
                                     ctxva, outerva);
        }
        CHECK(rout == 1 && live->depth_pos == 5000 &&
              live->depth_conf == 1u && live->skm.h7_depth_rack == 1u,
              "H7 rack out=%d pos=%d conf=%u rack=%u",
              rout, live->depth_pos, live->depth_conf,
              live->skm.h7_depth_rack);

        /* A cold (<3) memory is bit-identical to 04.68. */
        memset(live, 0, sizeof(*live));
        live->magic = Z8P_NP2K_LIVE_MAGIC;
        z8p_r19_reset(c);
        z8p_r20_vis_box(c, 40u, 80u, 1u);
        r19_fill_grid(ctx, 1000, 1u);
        r16_vote_fill(&vb, 2u, ksplit, ids);
        rout = z8p_r19_grid_vote(2u, (const uint8_t *)&vb, 0,
                                 ctxva, outerva);
        CHECK(rout == cold_rout && c->r19.vote.overrides == cold_ov,
              "H7 cold bit-identical out=%d/%d ov=%u/%u",
              rout, cold_rout, c->r19.vote.overrides, cold_ov);
    }

    /* ---------------- SKM1 file serialization + save ------------ */
    memset(z8p_test_dma + Z8P_NP2K_LIVE_OFF, 0, Z8P_NP2K_LIVE_BYTES);
    live = z8p_np2k_live();
    live->magic = Z8P_NP2K_LIVE_MAGIC;
    live->skm.ppl_master_takeover = 11u;
    live->skm.ppl_tier2_head = 12u;
    live->skm.ppl_tier3_shldr = 13u;
    live->skm.bird_p4_synth = 14u;
    live->skm.h7_depth_hold = 15u;
    live->skm.h7_depth_rack = 16u;
    live->skm.h7_depth_pos = -77;
    live->skm.h7_depth_conf = 3u;
    live->skm.last_ppl_vxy = 0x1234u;
    live->skm.last_bird_vxy = 0x5678u;
    memset(z8p_test_dma + Z8P_NP2K_STATE_OFF, 0, 0x100u);
    {
        z8p_np2k_state_t *st = (z8p_np2k_state_t *)(void *)
            (z8p_test_dma + Z8P_NP2K_STATE_OFF);
        st->magic = Z8P_NP2K_STATE_MAGIC;
        CHECK(z8p_np2k_build(z8p_test_dma + Z8P_NP2K_IMAGE_OFF,
                             (uint8_t *)(void *)st) == Z8P_NP2K_FILE_BYTES,
              "SKM1 file build");
    }
    {
        z8p_np2k_file_t *f = (z8p_np2k_file_t *)(void *)
            (z8p_test_dma + Z8P_NP2K_IMAGE_OFF);
        CHECK(f->skm_magic == Z8P_NP2K_SKM_MAGIC &&
              f->skm.ppl_master_takeover == 11u &&
              f->skm.ppl_tier2_head == 12u &&
              f->skm.ppl_tier3_shldr == 13u &&
              f->skm.bird_p4_synth == 14u &&
              f->skm.h7_depth_hold == 15u &&
              f->skm.h7_depth_rack == 16u &&
              f->skm.h7_depth_pos == -77 &&
              f->skm.last_ppl_vxy == 0x1234u &&
              f->skm.last_bird_vxy == 0x5678u &&
              f->crc32 == z8p_crc32(f, 0x7FCu),
              "SKM1 file magic/fields/crc magic=0x%x pos=%d crc=0x%x",
              f->skm_magic, f->skm.h7_depth_pos, f->crc32);
        memcpy(fbuf, f, Z8P_NP2K_FILE_BYTES);
    }
    snprintf(path, sizeof(path), "%s/Z8BRNP2K.BIN", g_outdir);
    fh = fopen(path, "wb");
    CHECK(fh != 0, "SKM1 file open %s", path);
    if (fh != 0) {
        CHECK(fwrite(fbuf, 1u, sizeof(fbuf), fh) == sizeof(fbuf),
              "SKM1 file write");
        fclose(fh);
    }

    printf("R0470 cal PASS Skeleton-Master People T1/T2/T3 takeover/m1 "
           "30f/cold, Bird T1/T2/T3 P4 synth/wide/30f, velocity, H7 depth, "
           "SKM1\n");
}
