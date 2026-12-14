/* ---- People 0x1F Skeleton-Master direct fusion -------------------- */
static int np2k_ppl_cold_eye(const np2k_fbox_t *b, uint32_t n, np2k_pose_t *out)
{
    uint32_t i, best = 0u, bs = 0u, bx = 0u, by = 0u;
    uint32_t hx = 0u, hy = 0u, hw = 0u, hh = 0u, have = 0u;

    for (i = 0u; i < n; i++) {
        uint32_t j, corr = 0u, thx = 0u, thy = 0u, thw = 0u, thh = 0u;
        if (b[i].cls > 1u || b[i].score < 460u) continue;
        for (j = 0u; j < n; j++) {
            uint32_t cls = b[j].cls, need, ok = 0u;
            if (np2k_absdiff(b[j].x, b[i].x) +
                np2k_absdiff(b[j].y, b[i].y) > 96u) continue;
            if (cls == 9u) {
                need = 400u;
                if (b[j].score >= need) {
                    ok = 1u;
                    if (thw == 0u || b[j].score >= bs) {
                        thx = b[j].x; thy = b[j].y;
                        thw = b[j].w; thh = b[j].h;
                    }
                }
            } else if (cls == 2u) {
                need = 400u;
                if (b[j].score >= need) ok = 1u;
            } else if (cls == 5u || cls == 6u) {
                need = 420u;
                if (b[j].score >= need) ok = 1u;
            } else {
                continue;
            }
            if (ok != 0u) corr = 1u;
        }
        if (corr == 0u) continue;
        if (best == 0u || b[i].score > bs) {
            best = 1u;
            bs = b[i].score;
            bx = z8p_np2k_map_x(b[i].x);
            by = z8p_np2k_map_y(b[i].y);
            have = 0u;
            if (thw != 0u) {
                hx = z8p_np2k_map_x(thx);
                hy = z8p_np2k_map_y(thy);
                hw = z8p_np2k_map_x(thw);
                hh = z8p_np2k_map_y(thh);
                have = 1u;
            }
        }
    }
    if (best == 0u) {
        out->tier = 0u;
        return 0;
    }
    out->tier = 1u;
    out->ex = bx;
    out->ey = by;
    out->sc = bs;
    out->corr = 1u;
    out->has_head = have;
    out->hx = have ? hx : bx;
    out->hy = have ? hy : by;
    out->hw = have ? hw : 384u;
    out->hh = have ? hh : 384u;
    return 1;
}

int z8p_np2k_people_fuse(z8p_control_t *c, uint8_t *result)
{
    z8p_np2k_live_t *live;
    z8p_np2k_fuse_stats_t *st;
    z8p_np2k_skm_stats_t *skm;
    np2k_fbox_t b[Z8P_NP2K_MAX_BOXES];
    np2k_pose_t pose;
    uint8_t *rec;
    uint64_t now;
    uint32_t cls, valid, mode, n = 0u, i;
    uint32_t acx = 0u, acy = 0u, aw = 0u, ah = 0u, ascore = 0u, aslot = 0u;
    uint32_t rec_score, eff, speed, divd;
    uint32_t native_cx = 0u, native_cy = 0u, nw = 0u, nh = 0u, ns = 0u;
    int32_t lx = 0, ly = 0;

    if (c == 0 || result == 0) return 0;
    live = np2k_live_ready();
    if (live == 0) return 0;
    st = &live->fuse;
    skm = &live->skm;
    st->ppl_calls++;
    now = z8p_read_cv();

    rec = result + 0x10u;
    cls = np2k_get32(rec + 0x14u);
    valid = np2k_get32(rec + 0x18u);
    mode = np2k_get32(result);

    /* ---------------- active People record ---------------- */
    if (cls == 1u && valid != 0u) {
        rec_score = np2k_get16(rec + 0x1Cu);
        for (i = 0u; i < 0x100u; i++) live->saved_ppl_rec[i] = rec[i];
        live->saved_ppl_cv = now;
        live->saved_ppl_bridge_run = 0u;
        live->saved_ppl_cold_run = 0u;
        live->saved_ppl_has_tmpl = 1u;

        /* Nikon already produced a native P4/P3 eye. */
        if (np2k_ppl_native_eye(rec, 0x74u, &native_cx, &native_cy,
                                &nw, &nh, &ns) != 0 ||
            np2k_ppl_native_eye(rec, 0x60u, &native_cx, &native_cy,
                                &nw, &nh, &ns) != 0) {
            int32_t take = 0;
            uint32_t have_eye = 0u, ex = 0u, ey = 0u, escore = 0u;
            live->saved_ppl_valid = 1u;
            live->saved_ppl_cx = (uint16_t)native_cx;
            live->saved_ppl_cy = (uint16_t)native_cy;
            if (np2k_snap_boxes(c, 1u, b, &n) != 0 && n != 0u) {
                np2k_ppl_pose_solve(b, n, 1u, native_cx, native_cy,
                                    2200u, 1600u, &pose);
                if (pose.tier == 1u && pose.corr != 0u && pose.sc >= 400u) {
                    have_eye = 1u;
                    ex = pose.ex;
                    ey = pose.ey;
                    escore = pose.sc;
                }
            }
            if (have_eye != 0u) {
                speed = (uint32_t)(np2k_abs32(live->vel_ppl.vx) +
                                   np2k_abs32(live->vel_ppl.vy));
                divd = np2k_absdiff(ex, native_cx) +
                       np2k_absdiff(ey, native_cy);
                if ((speed >= 70u && divd >= 140u) ||
                    (divd >= 320u && escore >= 460u)) {
                    take = 1;
                }
            }
            if (take != 0) {
                uint32_t ew = np2k_clamp32(nw, 48u, 256u);
                uint32_t sc = np2k_max32(rec_score, escore);
                (void)np2k_vel_update(&live->vel_ppl, c, ex, ey, now,
                                      180u, 120u, 0u, &lx, &ly);
                ex = np2k_apply_lead(ex, lx, 8255u);
                ey = np2k_apply_lead(ey, ly, 5503u);
                np2k_write_p4(rec, ex, ey, ew, sc);
                live->saved_ppl_cx = (uint16_t)ex;
                live->saved_ppl_cy = (uint16_t)ey;
                skm->ppl_master_takeover++;
                if (lx != 0 || ly != 0) skm->ppl_vel_lead++;
                skm->last_ppl_vxy = speed;
                st->ppl_last_eye_xy = ex | (ey << 16);
                st->ppl_last_eye_score = escore;
                np2k_dmb();
                return 1;
            }
            (void)np2k_vel_update(&live->vel_ppl, c, native_cx, native_cy,
                                  now, 180u, 120u, 1u, &lx, &ly);
            skm->last_ppl_vxy = (uint32_t)(np2k_abs32(live->vel_ppl.vx) +
                                           np2k_abs32(live->vel_ppl.vy));
            st->ppl_yield_native++;
            return 0;
        }

        if (np2k_ppl_anchor(rec, &acx, &acy, &aw, &ah, &ascore,
                            &aslot) == 0) {
            skm->ppl_rej_anchor++;
            st->ppl_reject_gate++;
            return 0;
        }
        if (aslot != 0u && aslot != 1u) {
            skm->ppl_rej_anchor++;
            st->ppl_reject_gate++;
            return 0;
        }
        eff = np2k_max32(rec_score, ascore);
        if (eff < 150u) {
            skm->ppl_rej_anchor++;
            st->ppl_reject_gate++;
            return 0;
        }
        live->saved_ppl_valid = 1u;
        live->saved_ppl_cx = (uint16_t)acx;
        live->saved_ppl_cy = (uint16_t)acy;
        if (np2k_snap_boxes(c, 1u, b, &n) == 0 || n == 0u) {
            skm->ppl_rej_stale++;
            st->ppl_reject_gate++;
            return 0;
        }
        st->ppl_fresh_1f++;

        speed = (uint32_t)(np2k_abs32(live->vel_ppl.vx) +
                           np2k_abs32(live->vel_ppl.vy));
        if (aslot == 0u) {
            np2k_ppl_pose_solve(b, n, 1u, acx, acy,
                                (aw * 218u) >> 8, (ah * 179u) >> 8, &pose);
        } else {
            np2k_ppl_pose_solve_win(b, n, 1u, acx, acy,
                                    (aw * 192u) >> 8,
                                    (ah * 282u) >> 8,
                                    (ah * 51u) >> 8, &pose);
        }
        if (pose.tier == 0u && speed >= 70u) {
            np2k_pose_t wp;
            if (aslot == 0u) {
                np2k_ppl_pose_solve(b, n, 1u, acx, acy,
                                    (aw * 282u) >> 8,
                                    (ah * 230u) >> 8, &wp);
            } else {
                np2k_ppl_pose_solve_win(b, n, 1u, acx, acy,
                                        (aw * 282u) >> 8,
                                        (ah * 282u) >> 8,
                                        (ah * 51u) >> 8, &wp);
            }
            if (wp.tier == 1u && wp.corr != 0u) pose = wp;
        }
        if (pose.tier == 0u) {
            skm->ppl_rej_roi++;
            st->ppl_reject_gate++;
            return 0;
        }

        if (pose.tier == 1u || pose.tier == 2u) {
            uint32_t ew = np2k_ppl_eye_width(aw, aslot);
            uint32_t sc = np2k_max32(rec_score, pose.sc);
            (void)np2k_vel_update(&live->vel_ppl, c, pose.ex, pose.ey, now,
                                  180u, 120u, 0u, &lx, &ly);
            pose.ex = np2k_apply_lead(pose.ex, lx, 8255u);
            pose.ey = np2k_apply_lead(pose.ey, ly, 5503u);
            if (lx != 0 || ly != 0) skm->ppl_vel_lead++;
            np2k_write_p4(rec, pose.ex, pose.ey, ew, sc);
            if (pose.tier == 1u) {
                st->ppl_synth_p4++;
            } else {
                skm->ppl_tier2_head++;
                if (aslot == 1u && pose.has_head != 0u) {
                    np2k_ppl_write_p0(rec, pose.hx, pose.hy,
                                      pose.hw, pose.hh, pose.sc);
                }
            }
            live->saved_ppl_cx = (uint16_t)pose.ex;
            live->saved_ppl_cy = (uint16_t)pose.ey;
        } else {
            np2k_ppl_write_p0(rec, pose.ex, pose.ey,
                              pose.hw, pose.hh, pose.sc);
            skm->ppl_tier3_shldr++;
            st->ppl_head_promote++;
            live->saved_ppl_cx = (uint16_t)pose.ex;
            live->saved_ppl_cy = (uint16_t)pose.ey;
        }
        skm->last_ppl_vxy = (uint32_t)(np2k_abs32(live->vel_ppl.vx) +
                                       np2k_abs32(live->vel_ppl.vy));
        st->ppl_last_eye_xy = pose.ex | (pose.ey << 16);
        st->ppl_last_eye_score = pose.sc;
        np2k_dmb();
        return 1;
    }

    /* ------- persistent People skeleton lock / cold peek-out ------- */
    if (!(mode == 0u ||
          (mode == 1u && c->np2k_dual.mode_2c94 == 2u))) {
        skm->ppl_rej_mode++;
        st->ppl_reject_gate++;
        return 0;
    }
    if (np2k_is_idle_bg(result) == 0 && valid != 0u) {
        st->ppl_reject_gate++;
        return 0;
    }

    if (live->saved_ppl_valid != 0u &&
        live->saved_ppl_bridge_run < 30u &&
        np2k_fresh(c, live->saved_ppl_cv, 1000u) != 0) {
        uint32_t seq, accept = 0u, tier = 0u;
        uint32_t pred_x, pred_y, hx = 0u, hy = 0u, hw = 0u, hh = 0u;
        uint32_t has_head = 0u;
        if (np2k_snap_boxes(c, 1u, b, &n) == 0 || n == 0u) {
            skm->ppl_rej_stale++;
            st->ppl_reject_gate++;
            return 0;
        }
        np2k_vel_lead_get(&live->vel_ppl, 180u, 120u, &lx, &ly);
        pred_x = np2k_apply_lead(live->saved_ppl_cx, lx, 8255u);
        pred_y = np2k_apply_lead(live->saved_ppl_cy, ly, 5503u);
        np2k_ppl_pose_solve(b, n, 1u, pred_x, pred_y, 3600u, 2400u, &pose);
        if (pose.tier == 1u && pose.corr != 0u && pose.sc >= 380u) {
            accept = 1u;
            tier = 1u;
        } else if (pose.tier == 2u && pose.corr != 0u && pose.sc >= 400u) {
            accept = 1u;
            tier = 2u;
        } else if (pose.tier == 3u && pose.sc >= 440u) {
            accept = 1u;
            tier = 3u;
        }
        if (accept == 0u) {
            skm->ppl_rej_roi++;
            st->ppl_reject_gate++;
            return 0;
        }
        seq = np2k_get32(result + 0x04u);
        np2k_recon_ppl(result, live, seq);
        rec = result + 0x10u;
        if (tier != 3u) {
            (void)np2k_vel_update(&live->vel_ppl, c, pose.ex, pose.ey, now,
                                  180u, 120u, 0u, &lx, &ly);
            pose.ex = np2k_apply_lead(pose.ex, lx, 8255u);
            pose.ey = np2k_apply_lead(pose.ey, ly, 5503u);
            if (lx != 0 || ly != 0) skm->ppl_vel_lead++;
            np2k_write_p4(rec, pose.ex, pose.ey,
                          (tier == 2u) ? np2k_clamp32(pose.hw, 48u, 256u)
                                       : 64u, pose.sc);
            if (pose.has_head != 0u) {
                hx = pose.hx; hy = pose.hy;
                hw = pose.hw; hh = pose.hh;
                has_head = 1u;
            } else {
                hx = pose.ex; hy = pose.ey; hw = 384u; hh = 384u;
            }
            np2k_ppl_write_p0(rec, hx, hy, hw, hh, pose.sc);
            live->saved_ppl_cv = now;
            if (tier == 2u) skm->ppl_tier2_head++;
        } else {
            np2k_ppl_clear_p4(rec);
            np2k_ppl_write_p0(rec, pose.ex, pose.ey,
                              pose.hw, pose.hh, pose.sc);
            skm->ppl_tier3_shldr++;
        }
        live->saved_ppl_cx = (uint16_t)pose.ex;
        live->saved_ppl_cy = (uint16_t)pose.ey;
        live->saved_ppl_bridge_run++;
        st->ppl_bridge_drop++;
        st->ppl_fresh_1f++;
        if (mode == 1u) skm->ppl_bridge_m1++;
        st->ppl_last_eye_xy = pose.ex | (pose.ey << 16);
        st->ppl_last_eye_score = pose.sc;
        np2k_dmb();
        return 1;
    }

    {
        uint32_t cv_fresh = np2k_fresh(c, live->saved_ppl_cv, 1000u);
        if (live->saved_ppl_has_tmpl != 0u &&
            live->saved_ppl_cold_run < 12u &&
            (live->saved_ppl_valid == 0u || cv_fresh == 0)) {
            uint32_t seq;
            if (np2k_snap_boxes(c, 1u, b, &n) == 0 || n == 0u) {
                skm->ppl_rej_stale++;
                st->ppl_reject_gate++;
                return 0;
            }
            if (np2k_ppl_cold_eye(b, n, &pose) == 0) {
                skm->ppl_rej_bridge++;
                st->ppl_reject_gate++;
                return 0;
            }
            seq = np2k_get32(result + 0x04u);
            np2k_recon_ppl(result, live, seq);
            rec = result + 0x10u;
            (void)np2k_vel_update(&live->vel_ppl, c, pose.ex, pose.ey, now,
                                  180u, 120u, 0u, &lx, &ly);
            pose.ex = np2k_apply_lead(pose.ex, lx, 8255u);
            pose.ey = np2k_apply_lead(pose.ey, ly, 5503u);
            np2k_write_p4(rec, pose.ex, pose.ey, 64u, pose.sc);
            if (pose.has_head != 0u) {
                np2k_ppl_write_p0(rec, pose.hx, pose.hy,
                                  pose.hw, pose.hh, pose.sc);
            } else {
                np2k_ppl_write_p0(rec, pose.ex, pose.ey, 384u, 384u,
                                  pose.sc);
            }
            live->saved_ppl_cx = (uint16_t)pose.ex;
            live->saved_ppl_cy = (uint16_t)pose.ey;
            live->saved_ppl_valid = 1u;
            live->saved_ppl_cv = now;
            live->saved_ppl_cold_run++;
            live->saved_ppl_bridge_run = 0u;
            skm->ppl_cold_peek++;
            st->ppl_fresh_1f++;
            st->ppl_last_eye_xy = pose.ex | (pose.ey << 16);
            st->ppl_last_eye_score = pose.sc;
            np2k_dmb();
            return 1;
        }
    }
    if (live->saved_ppl_valid != 0u) skm->ppl_rej_stale++;
    st->ppl_reject_gate++;
    return 0;
}

/* ---- Bird 0x20 Skeleton-Master direct fusion ---------------------- */
int z8p_np2k_bird_fuse(z8p_control_t *c, uint8_t *result)
{
    z8p_np2k_live_t *live;
    z8p_np2k_fuse_stats_t *st;
    z8p_np2k_skm_stats_t *skm;
    np2k_fbox_t b[Z8P_NP2K_MAX_BOXES];
    np2k_pose_t pose;
    uint8_t *rec;
    uint64_t now;
    uint32_t mode, cls, n = 0u, i;
    uint32_t cur_cx = 0u, cur_cy = 0u, cur_w = 0u, cur_h = 0u;
    uint32_t cur_score = 0u, cur_src = Z8P_AF_SRC_P3, p0_small = 0u;
    uint32_t seq = 0u, rx_tight, ry_tight, rx_wide, ry_wide;
    int active = 0, tiny_bird = 0;
    int32_t lx = 0, ly = 0;

    if (c == 0 || result == 0) return 0;
    live = np2k_live_ready();
    if (live == 0) return 0;
    st = &live->fuse;
    skm = &live->skm;
    st->bird_calls++;
    now = z8p_read_cv();

    mode = np2k_get32(result);
    rec = result + 0x10u;
    cls = np2k_get32(rec + 0x14u);
    if (mode == 2u) {
        uint16_t ax = 0u, ay = 0u, aw = 0u, ah = 0u;
        active = z8p_af_is_active(result, &ax, &ay, &aw, &ah,
                                  &cur_score, &seq, &cur_src, &p0_small);
        cur_cx = ax; cur_cy = ay; cur_w = aw; cur_h = ah;
    } else if (mode == 1u) {
        if (cls == 2u) {
            uint16_t ax = 0u, ay = 0u, aw = 0u, ah = 0u;
            active = z8p_r19_animal_is_active(result, &ax, &ay, &aw, &ah,
                                              &cur_score, &cur_src, &seq);
            cur_cx = ax; cur_cy = ay; cur_w = aw; cur_h = ah;
            p0_small = (aw >= 48u && aw <= Z8P_AF_P0_MAX_W &&
                        ah >= 48u && ah <= Z8P_AF_P0_MAX_H) ? 1u : 0u;
        }
        if (active == 0 && c->np2k_dual.mode_2c94 != 5u) {
            skm->bird_tier3_hold += 0u;
            st->bird_reject_gate++;
            return 0;
        }
    } else {
        st->bird_reject_gate++;
        return 0;
    }

    if (active != 0 && cur_w != 0u && cur_h != 0u) {
        for (i = 0u; i < 0x100u; i++) live->saved_bird_rec[i] = rec[i];
        live->saved_bird_valid = 1u;
        live->saved_bird_bridge_run = 0u;
        live->saved_bird_cv = now;
        live->saved_bird_cx = (uint16_t)cur_cx;
        live->saved_bird_cy = (uint16_t)cur_cy;
        live->saved_bird_mode = mode;
        if (np2k_snap_boxes(c, 2u, b, &n) == 0 || n == 0u) {
            st->bird_reject_gate++;
            return 0;
        }
        st->bird_fresh_20++;
        tiny_bird = (cur_w < 320u && cur_h < 320u) ? 1 : 0;
        rx_tight = (cur_w * 179u) >> 8;
        ry_tight = (cur_h * 179u) >> 8;
        if (tiny_bird != 0) {
            rx_wide = rx_tight;
            ry_wide = ry_tight;
        } else {
            rx_wide = np2k_max32((cur_w * 320u) >> 8, 600u);
            ry_wide = np2k_max32((cur_h * 320u) >> 8, 480u);
        }
        np2k_bird_pose_solve(b, n, 1u, cur_cx, cur_cy,
                             rx_tight, ry_tight, rx_wide, ry_wide, &pose);
        if (pose.tier == 0u) {
            st->bird_reject_gate++;
            return 0;
        }
        if (np2k_absdiff(pose.ex, cur_cx) > rx_tight ||
            np2k_absdiff(pose.ey, cur_cy) > ry_tight) {
            skm->bird_wide_roi++;
        }
        if (pose.tier == 2u) skm->bird_tier2_geom++;
        if (pose.tier == 3u) skm->bird_tier3_hold++;
        (void)np2k_vel_update(&live->vel_bird, c, pose.ex, pose.ey, now,
                              180u, 120u, 0u, &lx, &ly);
        pose.ex = np2k_apply_lead(pose.ex, lx, 8255u);
        pose.ey = np2k_apply_lead(pose.ey, ly, 5503u);
        {
            uint32_t rx = (pose.corr != 0u) ? rx_wide : rx_tight;
            uint32_t ry = (pose.corr != 0u) ? ry_wide : ry_tight;
            uint32_t lo = (cur_cx > rx) ? cur_cx - rx : 0u;
            uint32_t hi = (cur_cx + rx < 8255u) ? cur_cx + rx : 8255u;
            if (pose.ex < lo) pose.ex = lo;
            if (pose.ex > hi) pose.ex = hi;
            lo = (cur_cy > ry) ? cur_cy - ry : 0u;
            hi = (cur_cy + ry < 5503u) ? cur_cy + ry : 5503u;
            if (pose.ey < lo) pose.ey = lo;
            if (pose.ey > hi) pose.ey = hi;
        }
        if (lx != 0 || ly != 0) skm->bird_vel_lead++;
        skm->last_bird_vxy = (uint32_t)(np2k_abs32(live->vel_bird.vx) +
                                        np2k_abs32(live->vel_bird.vy));
        st->bird_last_eye_xy = pose.ex | (pose.ey << 16);
        st->bird_last_eye_score = pose.sc;

        if (mode == 1u && cls == 2u) {
            uint32_t ew = np2k_get16(rec + 0x78u);
            uint32_t eh = np2k_get16(rec + 0x7Au);
            uint32_t ef = np2k_get16(rec + 0x7Eu);
            if (ef == 0u && ew > 0u && eh > 0u) {
                np2k_set16(rec + 0x74u, pose.ex);
                np2k_set16(rec + 0x76u, pose.ey);
                np2k_set16(rec + 0x78u, ew);
                np2k_set16(rec + 0x7Au, eh);
            } else {
                uint32_t syn_w = np2k_clamp32((cur_w * 43u) >> 8,
                                              48u, 220u);
                uint32_t syn_s = np2k_clamp32(
                    np2k_max32(cur_score, pose.sc), 420u, 999u);
                np2k_set16(rec + 0x74u, pose.ex);
                np2k_set16(rec + 0x76u, pose.ey);
                np2k_set16(rec + 0x78u, syn_w);
                np2k_set16(rec + 0x7Au, syn_w);
                np2k_set16(rec + 0x7Cu, syn_s);
                np2k_set16(rec + 0x7Eu, 0u);
                skm->bird_p4_synth++;
                if (cur_src == Z8P_AF_SRC_P1_ANIMAL) {
                    uint32_t pw = np2k_clamp32(cur_w >> 1, 96u, 1200u);
                    np2k_set16(rec + 0x24u, pose.ex);
                    np2k_set16(rec + 0x26u, pose.ey);
                    np2k_set16(rec + 0x28u, pw);
                    np2k_set16(rec + 0x2Au, pw);
                    np2k_set16(rec + 0x2Cu, syn_s);
                    np2k_set16(rec + 0x2Eu, 0u);
                }
            }
            st->bird_fullarea_apply++;
            np2k_dmb();
            return 1;
        }

        if (mode == 2u && cur_src == Z8P_AF_SRC_P3) {
            for (i = 0u; i < 4u; i++) {
                uint8_t *r = result + 0x10u + (uint64_t)i * 0x100u;
                if (np2k_get32(r + 0x14u) != 1u) continue;
                if (np2k_get16(r + 0x64u) != cur_w ||
                    np2k_get16(r + 0x66u) != cur_h) continue;
                np2k_set16(r + 0x60u, pose.ex);
                np2k_set16(r + 0x62u, pose.ey);
                if (p0_small != 0u) {
                    uint32_t p0cx = np2k_get16(r + 0x24u);
                    uint32_t p0cy = np2k_get16(r + 0x26u);
                    uint32_t p0w = np2k_get16(r + 0x28u);
                    uint32_t p0h = np2k_get16(r + 0x2Au);
                    if (p0w >= 48u && p0w <= Z8P_AF_P0_MAX_W &&
                        p0h >= 48u && p0h <= Z8P_AF_P0_MAX_H &&
                        np2k_absdiff(pose.ex, p0cx) <= ((p0w * 141u) >> 8) &&
                        np2k_absdiff(pose.ey, p0cy) <= ((p0h * 141u) >> 8)) {
                        np2k_set16(r + 0x24u, pose.ex);
                        np2k_set16(r + 0x26u, pose.ey);
                    }
                }
            }
            st->bird_refine_p3++;
            np2k_dmb();
            return 1;
        }

        if (mode == 2u && cur_src == Z8P_AF_SRC_P0) {
            uint32_t syn_w, syn_h, hi, v, syn_score;
            if (p0_small != 0u) {
                hi = (cur_w * 166u) >> 8;
                if (hi < 48u) syn_w = cur_w;
                else {
                    v = (cur_w * 115u + 128u) >> 8;
                    if (v < 48u) v = 48u;
                    syn_w = (v > hi) ? hi : v;
                }
                hi = (cur_h * 166u) >> 8;
                if (hi < 48u) syn_h = cur_h;
                else {
                    v = (cur_h * 128u + 128u) >> 8;
                    if (v < 48u) v = 48u;
                    syn_h = (v > hi) ? hi : v;
                }
            } else {
                syn_w = (cur_w * 31u + 128u) >> 8;
                syn_h = (cur_h * 36u + 128u) >> 8;
                syn_w = np2k_clamp32(syn_w, Z8P_AF_SYN_LARGE_MIN,
                                     Z8P_AF_SYN_LARGE_MAX);
                syn_h = np2k_clamp32(syn_h, Z8P_AF_SYN_LARGE_MIN,
                                     Z8P_AF_SYN_LARGE_MAX);
            }
            syn_score = (cur_score > 1000u) ? 1000u :
                        ((cur_score == 0u) ? 1u : cur_score);
            for (i = 0u; i < 4u; i++) {
                uint8_t *r = result + 0x10u + (uint64_t)i * 0x100u;
                if (np2k_get32(r + 0x14u) != 1u) continue;
                if (np2k_get16(r + 0x28u) != cur_w ||
                    np2k_get16(r + 0x2Au) != cur_h) continue;
                np2k_set16(r + 0x60u, pose.ex);
                np2k_set16(r + 0x62u, pose.ey);
                np2k_set16(r + 0x64u, syn_w);
                np2k_set16(r + 0x66u, syn_h);
                np2k_set16(r + 0x68u, syn_score);
                np2k_set16(r + 0x6Au, 0u);
                np2k_set32(r + 0x6Cu, 0u);
                np2k_set32(r + 0x1Cu, syn_score);
                if (p0_small != 0u) {
                    np2k_set16(r + 0x24u, pose.ex);
                    np2k_set16(r + 0x26u, pose.ey);
                }
            }
            st->bird_promote_p3++;
            np2k_dmb();
            return 1;
        }
    }

    /* ---- 30-frame 61.7 fps persistent drop bridge ---- */
    if (active == 0 &&
        ((mode == 1u && c->np2k_dual.mode_2c94 == 5u &&
          live->saved_bird_mode == 1u) ||
         (mode == 2u && live->saved_bird_mode == 2u)) &&
        live->saved_bird_valid != 0u &&
        live->saved_bird_bridge_run < 30u &&
        np2k_fresh(c, live->saved_bird_cv, 1000u) != 0) {
        uint32_t pred_x, pred_y;
        if (np2k_snap_boxes(c, 2u, b, &n) == 0 || n == 0u) {
            st->bird_reject_gate++;
            return 0;
        }
        np2k_vel_lead_get(&live->vel_bird, 180u, 120u, &lx, &ly);
        pred_x = np2k_apply_lead(live->saved_bird_cx, lx, 8255u);
        pred_y = np2k_apply_lead(live->saved_bird_cy, ly, 5503u);
        np2k_bird_pose_solve(b, n, 1u, pred_x, pred_y,
                             3800u, 2600u, 3800u, 2600u, &pose);
        if (pose.tier == 0u || pose.corr == 0u) {
            st->bird_reject_gate++;
            return 0;
        }
        (void)np2k_vel_update(&live->vel_bird, c, pose.ex, pose.ey, now,
                              180u, 120u, 0u, &lx, &ly);
        pose.ex = np2k_apply_lead(pose.ex, lx, 8255u);
        pose.ey = np2k_apply_lead(pose.ey, ly, 5503u);
        if (lx != 0 || ly != 0) skm->bird_vel_lead++;
        seq = np2k_get32(result + 0x04u);
        np2k_recon_bird(result, live, seq);
        rec = result + 0x10u;
        if (mode == 1u) {
            uint32_t ew = np2k_get16(rec + 0x78u);
            uint32_t eh = np2k_get16(rec + 0x7Au);
            uint32_t sc = np2k_clamp32(
                np2k_max32(np2k_get16(rec + 0x7Cu), pose.sc),
                420u, 999u);
            if (ew == 0u) ew = 64u;
            if (eh == 0u) eh = 64u;
            np2k_set16(rec + 0x74u, pose.ex);
            np2k_set16(rec + 0x76u, pose.ey);
            np2k_set16(rec + 0x78u, ew);
            np2k_set16(rec + 0x7Au, eh);
            np2k_set16(rec + 0x7Cu, sc);
            np2k_set16(rec + 0x7Eu, 0u);
            np2k_set16(rec + 0x24u, pose.ex);
            np2k_set16(rec + 0x26u, pose.ey);
        } else {
            uint32_t pw = np2k_get16(rec + 0x64u);
            uint32_t ph = np2k_get16(rec + 0x66u);
            uint32_t sc = np2k_clamp32(
                np2k_max32(np2k_get16(rec + 0x68u), pose.sc),
                420u, 999u);
            if (pw == 0u) pw = 64u;
            if (ph == 0u) ph = 64u;
            np2k_set16(rec + 0x60u, pose.ex);
            np2k_set16(rec + 0x62u, pose.ey);
            np2k_set16(rec + 0x64u, pw);
            np2k_set16(rec + 0x66u, ph);
            np2k_set16(rec + 0x68u, sc);
            np2k_set16(rec + 0x6Au, 0u);
            np2k_set16(rec + 0x24u, pose.ex);
            np2k_set16(rec + 0x26u, pose.ey);
        }
        live->saved_bird_cx = (uint16_t)pose.ex;
        live->saved_bird_cy = (uint16_t)pose.ey;
        live->saved_bird_cv = now;
        live->saved_bird_bridge_run++;
        skm->bird_bridge_drop++;
        skm->last_bird_vxy = (uint32_t)(np2k_abs32(live->vel_bird.vx) +
                                        np2k_abs32(live->vel_bird.vy));
        st->bird_last_eye_xy = pose.ex | (pose.ey << 16);
        st->bird_last_eye_score = pose.sc;
        np2k_dmb();
        return 1;
    }

    st->bird_reject_gate++;
    return 0;
}

/* Hook #1 fast-pan override: only a fresh corroborated Tier-1 0x20 eye and
 * genuine >90 px/frame Bird motion may pre-empt a successful Slim apply. */
int z8p_np2k_bird_fast_ready(z8p_control_t *c)
{
    z8p_np2k_live_t *live;
    np2k_fbox_t b[Z8P_NP2K_MAX_BOXES];
    np2k_pose_t pose;
    uint32_t n = 0u, speed;

    if (c == 0) return 0;
    live = np2k_live_ready();
    if (live == 0) return 0;
    speed = (uint32_t)(np2k_abs32(live->vel_bird.vx) +
                       np2k_abs32(live->vel_bird.vy));
    if (speed < 90u) return 0;
    if (np2k_snap_boxes(c, 2u, b, &n) == 0 || n == 0u) return 0;
    np2k_bird_pose_solve(b, n, 0u, 0u, 0u, 0u, 0u, 0u, 0u, &pose);
    return (pose.tier == 1u && pose.corr != 0u) ? 1 : 0;
}

#ifdef Z8_PROBE_HOST_TEST
static void np2k_test_to_fbox(const uint8_t *boxes, uint32_t n,
                              np2k_fbox_t *out)
{
    uint32_t i;
    for (i = 0u; i < n && i < Z8P_NP2K_MAX_BOXES; i++) {
        const uint8_t *p = boxes + 12u * i;
        out[i].x = (uint32_t)p[0] | ((uint32_t)p[1] << 8);
        out[i].y = (uint32_t)p[2] | ((uint32_t)p[3] << 8);
        out[i].w = (uint32_t)p[4] | ((uint32_t)p[5] << 8);
        out[i].h = (uint32_t)p[6] | ((uint32_t)p[7] << 8);
        out[i].score = (uint32_t)p[8] | ((uint32_t)p[9] << 8);
        out[i].cls = (uint32_t)p[10] | ((uint32_t)p[11] << 8);
    }
}

static void np2k_test_from_pose(const np2k_pose_t *p,
                                z8p_np2k_test_pose_t *out)
{
    out->tier = p->tier;
    out->ex = p->ex;
    out->ey = p->ey;
    out->sc = p->sc;
    out->corr = p->corr;
    out->hx = p->hx;
    out->hy = p->hy;
    out->hw = p->hw;
    out->hh = p->hh;
    out->has_head = p->has_head;
}

int z8p_np2k_test_ppl_pose(const uint8_t *boxes, uint32_t n,
                           uint32_t has_ref, uint32_t ref_x, uint32_t ref_y,
                           uint32_t rx, uint32_t ry,
                           z8p_np2k_test_pose_t *out)
{
    np2k_fbox_t b[Z8P_NP2K_MAX_BOXES];
    np2k_pose_t p;
    if (boxes == 0 || out == 0 || n > Z8P_NP2K_MAX_BOXES) return 0;
    np2k_test_to_fbox(boxes, n, b);
    np2k_ppl_pose_solve(b, n, has_ref, ref_x, ref_y, rx, ry, &p);
    np2k_test_from_pose(&p, out);
    return 1;
}

int z8p_np2k_test_bird_pose(const uint8_t *boxes, uint32_t n,
                            uint32_t has_ref, uint32_t ref_x, uint32_t ref_y,
                            uint32_t rx_tight, uint32_t ry_tight,
                            uint32_t rx_wide, uint32_t ry_wide,
                            z8p_np2k_test_pose_t *out)
{
    np2k_fbox_t b[Z8P_NP2K_MAX_BOXES];
    np2k_pose_t p;
    if (boxes == 0 || out == 0 || n > Z8P_NP2K_MAX_BOXES) return 0;
    np2k_test_to_fbox(boxes, n, b);
    np2k_bird_pose_solve(b, n, has_ref, ref_x, ref_y,
                         rx_tight, ry_tight, rx_wide, ry_wide, &p);
    np2k_test_from_pose(&p, out);
    return 1;
}

int z8p_np2k_test_vel(z8p_np2k_vel_t *v, uint32_t x, uint32_t y,
                      uint64_t now, uint32_t max_lx, uint32_t max_ly,
                      uint32_t observe_only, int32_t *lx, int32_t *ly)
{
    if (v == 0) return -1;
    return np2k_vel_update(v, z8p_get_control(), x, y, now,
                           max_lx, max_ly, observe_only, lx, ly);
}
#endif
