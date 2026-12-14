#!/usr/bin/env python3
"""04.64.00 Native-Eye Yield Part B EL1 stub surgery."""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
P = HERE / "stage_rel0464_np2k" / "r20_clean_partB_el1_stub.c"
text = P.read_text(encoding="utf-8")


def rep(old: str, new: str, count: int = 1) -> None:
    global text
    n = text.count(old)
    if n != count:
        sys.stderr.write("MATCH COUNT %d (want %d) for:\n%s\n" % (n, count, old[:200]))
        raise SystemExit(1)
    text = text.replace(old, new)


def rep_range(start: str, end: str, new: str) -> None:
    global text
    i = text.index(start)
    j = text.index(end, i) + len(end)
    text = text[:i] + new + text[j:]


def rep_upto(start: str, end_marker: str, new: str) -> None:
    global text
    i = text.index(start)
    j = text.index(end_marker, i)
    text = text[:i] + new + "\n" + text[j:]


# New status indices.
rep('''#define S_R462_E2E_TRACE_GRAD  1114u
''',
    '''#define S_R462_E2E_TRACE_GRAD  1114u
/* 04.64.00 Native-Eye Yield / burst backoff evidence. */
#define S_R463_MODE0_CLS2      1115u
#define S_R463_P4_RECOVERY     1116u
#define S_R463_DRIFT_CLEAR     1117u
#define S_R463_CADENCE         1118u
''')

# Firmware tag bytes: "04.64.00" -> 0x30302E33 at 0x14.
rep('''                      get32m(PPL_SAVE + 0x14u) == 0x30302E32u) ? 1u : 0u;''',
    '''                      get32m(PPL_SAVE + 0x14u) == 0x30302E33u) ? 1u : 0u;''')

# ---------------------------------------------------------------------------
# people suite: P3 native yield + 0-byte P4 proof.
# ---------------------------------------------------------------------------
rep_range(
    '''    /* Case B from P3: publish, then the complete 12-byte P4 writeback. */''',
    '''         get16m(res + 0x8Eu) == 0u) ? 1u : 0u;''',
    '''    /* Native P3 eye: publish yields immediately (0 CPU1/DDR work). */
    r458_people_result(res, 0x5801u, 900u);
    r458_part(res, 3u, 4u, 4000u, 2000u, 400u, 400u, 900u, 0u);
    r458_part(res, 4u, 5u, 4070u, 2712u, 200u, 200u, 900u, 0u);
    r458_eye_rgb(rgb, 0u);
    put32m(CONTROL_VA + CTL_AF_R20_L5_FLAGS, 0u);
    st[S_R458_P3_PUB] =
        (u32)((int (*)(void *, const u8 *, const u8 *, const s32 *,
                       u32, u32, u32, u32, u64))(uintptr_t)
              Z8P_B2_TEST_LAND5_PUBLISH_VA)(
            (void *)(uintptr_t)CONTROL_VA, (const u8 *)(uintptr_t)res,
            rgb, pts, 480u, 310u, 120u, 120u, 0ull) == 0u ? 1u : 0u;
    flags = get32m(CONTROL_VA + CTL_AF_R20_L5_FLAGS);
    st[S_R458_P3_FLAGS] = (flags == 0u) ? 1u : 0u;
    st[S_R458_P3_ANCHOR] =
        (get16m(CONTROL_VA + CTL_AF_R20_L5_P4CX) == 0u &&
         get16m(CONTROL_VA + CTL_AF_R20_L5_P4CY) == 0u &&
         get16m(CONTROL_VA + CTL_AF_R20_L5_P4W) == 0u &&
         get16m(CONTROL_VA + CTL_AF_R20_L5_P4H) == 0u) ? 1u : 0u;
    st[S_R458_P3_EYE] =
        (get16m(CONTROL_VA + CTL_AF_R20_L5_EYE_X) == 0u &&
         get16m(CONTROL_VA + CTL_AF_R20_L5_EYE_Y) == 0u) ? 1u : 0u;
    /* A live native P4 is never mutated by a stale SYNTH flag. */
    {
        u32 q0 = get32m(res + 0x84u);
        u32 q1 = get32m(res + 0x88u);
        u32 q2 = get32m(res + 0x8Cu);
        put32m(CONTROL_VA + CTL_AF_R20_L5_FLAGS, 2u);
        put16m(CONTROL_VA + CTL_AF_R20_L5_EYE_X, 3932u);
        put16m(CONTROL_VA + CTL_AF_R20_L5_EYE_Y, 1906u);
        put16m(CONTROL_VA + CTL_AF_R20_L5_P4CX, 4070u);
        put16m(CONTROL_VA + CTL_AF_R20_L5_P4CY, 2712u);
        put16m(CONTROL_VA + CTL_AF_R20_L5_P4W, 200u);
        put16m(CONTROL_VA + CTL_AF_R20_L5_P4H, 200u);
        put64m(CONTROL_VA + CTL_AF_R20_L5_CV, rd_cntvct());
        st[S_R458_P4_BYTES] =
            (((int (*)(void *, u8 *))(uintptr_t)Z8P_B2_LAND5_APPLY_VA)(
                  (void *)(uintptr_t)CONTROL_VA,
                  (u8 *)(uintptr_t)res) == 0 &&
             get32m(CONTROL_VA + CTL_AF_R20_L5_FLAGS) == 0u &&
             get32m(res + 0x84u) == q0 &&
             get32m(res + 0x88u) == q1 &&
             get32m(res + 0x8Cu) == q2) ? 1u : 0u;
    }''')

# --- immediate vis refresh on a P0-only SYNTH frame -----------------------
rep_range(
    '''    /* Immediate b2_vis_any refresh on the same CPU0 frame. */''',
    '''         viscls == 1u) ? 1u : 0u;''',
    '''    /* Immediate b2_vis_any refresh on a fresh P0-only SYNTH frame. */
    r458_people_result(res, 0x5802u, 900u);
    r458_part(res, 0u, 1u, 5000u, 2500u, 700u, 500u, 900u, 0u);
    put32m(CONTROL_VA + CTL_AF_R20_L5_FLAGS, 0u);
    (void)((int (*)(void *, const u8 *, const u8 *, const s32 *,
                    u32, u32, u32, u32, u64))(uintptr_t)
           Z8P_B2_TEST_LAND5_PUBLISH_VA)(
        (void *)(uintptr_t)CONTROL_VA, (const u8 *)(uintptr_t)res,
        rgb, pts, 600u, 290u, 100u, 100u, 0ull);
    put64m(CONTROL_VA + CTL_AF_R20_L5_CV, rd_cntvct());
    {
        u32 pubx = get16m(CONTROL_VA + CTL_AF_R20_L5_EYE_X);
        u32 puby = get16m(CONTROL_VA + CTL_AF_R20_L5_EYE_Y);
        ((void (*)(const u8 *, const u8 *))(uintptr_t)Z8P_B2_PEOPLE_TAP_VA)(
            (const u8 *)(uintptr_t)res, (const u8 *)(uintptr_t)B2_AF_VA);
        visx = (u32)(((u64)pubx * 127ull + 512ull) >> 10);
        visy = (u32)(((u64)puby * 253ull + 1024ull) >> 11);
    }
    flags = get32m(CONTROL_VA + CTL_R19_VIS + 4u);
    viscls = get8m(CONTROL_VA + CTL_R19_VIS + 10u);
    st[S_R458_VIS_REFRESH] =
        (get16m(CONTROL_VA + CTL_R19_VIS + 4u) == (u16)visx &&
         get16m(CONTROL_VA + CTL_R19_VIS + 6u) == (u16)visy &&
         viscls == 1u) ? 1u : 0u;''')

# --- native P4 recovery + drift-drop clearing -----------------------------
rep_upto(
    '''    /* Path A: +-35% size / 2x drift accepted; >40% rejected. */''',
    '''    /* Case B from P0 (no P3) and bark refusal. */''',
    '''    /* Native P4 + stale SYNTH: apply refuses, clears flag, 0-byte write. */
    r458_people_result(res, 0x5805u, 900u);
    r458_part(res, 4u, 5u, 570u, 400u, 200u, 200u, 900u, 0u);
    put32m(CONTROL_VA + CTL_AF_R20_L5_FLAGS, 2u);
    put16m(CONTROL_VA + CTL_AF_R20_L5_EYE_X, 562u);
    put16m(CONTROL_VA + CTL_AF_R20_L5_EYE_Y, 362u);
    put16m(CONTROL_VA + CTL_AF_R20_L5_P4CX, 570u);
    put16m(CONTROL_VA + CTL_AF_R20_L5_P4CY, 400u);
    put16m(CONTROL_VA + CTL_AF_R20_L5_P4W, 200u);
    put16m(CONTROL_VA + CTL_AF_R20_L5_P4H, 200u);
    put64m(CONTROL_VA + CTL_AF_R20_L5_CV, rd_cntvct());
    {
        u32 d0 = get32m(res + 0x84u);
        u32 d1 = get32m(res + 0x88u);
        u32 d2 = get32m(res + 0x8Cu);
        st[S_R458_PATH_A_GROW] =
            (((int (*)(void *, u8 *))(uintptr_t)Z8P_B2_LAND5_APPLY_VA)(
                  (void *)(uintptr_t)CONTROL_VA,
                  (u8 *)(uintptr_t)res) == 0 &&
             get32m(CONTROL_VA + CTL_AF_R20_L5_FLAGS) == 0u &&
             get32m(res + 0x84u) == d0 &&
             get32m(res + 0x88u) == d1 &&
             get32m(res + 0x8Cu) == d2) ? 1u : 0u;
    }

    /* drift_drop must also clear the stale SYNTH flag immediately. */
    r458_people_result(res, 0x5806u, 900u);
    r458_part(res, 1u, 2u, 3000u, 2500u, 1716u, 2232u, 900u, 0u);
    put32m(CONTROL_VA + CTL_AF_R20_L5_FLAGS, 2u);
    put16m(CONTROL_VA + CTL_AF_R20_L5_EYE_X, 3010u);
    put16m(CONTROL_VA + CTL_AF_R20_L5_EYE_Y, 2500u);
    put16m(CONTROL_VA + CTL_AF_R20_L5_P4CX, 3000u);
    put16m(CONTROL_VA + CTL_AF_R20_L5_P4CY, 2500u);
    put16m(CONTROL_VA + CTL_AF_R20_L5_P4W, 400u);
    put16m(CONTROL_VA + CTL_AF_R20_L5_P4H, 800u);
    put64m(CONTROL_VA + CTL_AF_R20_L5_CV, rd_cntvct());
    st[S_R458_PATH_A_REJECT] =
        (((int (*)(void *, u8 *))(uintptr_t)Z8P_B2_LAND5_APPLY_VA)(
              (void *)(uintptr_t)CONTROL_VA,
              (u8 *)(uintptr_t)res) == 0 &&
         get32m(CONTROL_VA + CTL_AF_R20_L5_FLAGS) == 0u) ? 1u : 0u;
''')

# --- bark fixture moves to P0-only (P3 would yield before the vis gate) ---
rep('''    r458_people_result(res, 0x5804u, 900u);
    r458_part(res, 3u, 4u, 4000u, 2000u, 400u, 400u, 900u, 0u);
    r458_eye_rgb(rgb, 1u);''',
    '''    r458_people_result(res, 0x5804u, 900u);
    r458_part(res, 0u, 1u, 5000u, 2500u, 700u, 500u, 900u, 0u);
    r458_eye_rgb(rgb, 1u);''')
rep('rgb, pts, 446u, 198u, 100u, 100u, 0ull) == 0 &&', 'rgb, pts, 600u, 290u, 100u, 100u, 0ull) == 0 &&')

# --- delta REFINE -> native-P4 no-write ----------------------------------
rep_range(
    '''    /* ---- 04.64.00 Fix #1: translation-invariant REFINE delta --------- */''',
    '''== 980u) ? 1u : 0u;''',
    '''    /* ---- Native P4 + stale SYNTH: no delta write, flag cleared ----- */
    r458_people_result(res, 0x5910u, 900u);
    r458_part(res, 4u, 5u, 1000u, 1000u, 200u, 200u, 900u, 0u);
    put32m(CONTROL_VA + CTL_AF_R20_L5_FLAGS, 2u);
    put16m(CONTROL_VA + CTL_AF_R20_L5_EYE_X, 950u);
    put16m(CONTROL_VA + CTL_AF_R20_L5_EYE_Y, 980u);
    put16m(CONTROL_VA + CTL_AF_R20_L5_P4CX, 900u);
    put16m(CONTROL_VA + CTL_AF_R20_L5_P4CY, 1000u);
    put16m(CONTROL_VA + CTL_AF_R20_L5_P4W, 200u);
    put16m(CONTROL_VA + CTL_AF_R20_L5_P4H, 200u);
    put64m(CONTROL_VA + CTL_AF_R20_L5_CV, rd_cntvct());
    {
        u32 d0 = get32m(res + 0x84u);
        u32 d1 = get32m(res + 0x88u);
        u32 d2 = get32m(res + 0x8Cu);
        st[S_R459_DELTA_REFINE] =
            (((int (*)(void *, u8 *))(uintptr_t)Z8P_B2_LAND5_APPLY_VA)(
                  (void *)(uintptr_t)CONTROL_VA,
                  (u8 *)(uintptr_t)res) == 0 &&
             get32m(CONTROL_VA + CTL_AF_R20_L5_FLAGS) == 0u &&
             get32m(res + 0x84u) == d0 &&
             get32m(res + 0x88u) == d1 &&
             get32m(res + 0x8Cu) == d2) ? 1u : 0u;
    }''')

# --- delta SYNTH anchor: P3 -> P0 ----------------------------------------
rep('''    r458_people_result(res, 0x5911u, 900u);
    r458_part(res, 3u, 4u, 4000u, 2000u, 400u, 400u, 900u, 0u);''',
    '''    r458_people_result(res, 0x5911u, 900u);
    r458_part(res, 0u, 1u, 4000u, 2000u, 400u, 400u, 900u, 0u);''')
rep('''        r458_part(res, 3u, 4u, 4200u, 2000u, 400u, 400u, 900u, 0u);''',
    '''        r458_part(res, 0u, 1u, 4200u, 2000u, 400u, 400u, 900u, 0u);''')

# --- 60 ms freshness on a P1-only SYNTH target ---------------------------
rep_upto(
    '''    /* ---- 04.64.00 Fix #1: 60 ms freshness --------------------------- */''',
    '''    /* ---- 04.64.00 Feature #5: 4 KiB Z8BRPPL.BIN on EL1 -------------- */''',
    '''    /* ---- 04.64.00 Fix #1: 60 ms freshness on SYNTH_P4 --------------- */
    {
        u64 frq = rd_cntfrq();
        u64 tick60 = (frq / 1000ull) * 60ull;
        r458_people_result(res, 0x5914u, 900u);
        r458_part(res, 1u, 2u, 3000u, 2500u, 400u, 800u, 900u, 0u);
        put32m(CONTROL_VA + CTL_AF_R20_L5_FLAGS, 2u);
        put16m(CONTROL_VA + CTL_AF_R20_L5_EYE_X, 3010u);
        put16m(CONTROL_VA + CTL_AF_R20_L5_EYE_Y, 2500u);
        put16m(CONTROL_VA + CTL_AF_R20_L5_P4CX, 3000u);
        put16m(CONTROL_VA + CTL_AF_R20_L5_P4CY, 2500u);
        put16m(CONTROL_VA + CTL_AF_R20_L5_P4W, 400u);
        put16m(CONTROL_VA + CTL_AF_R20_L5_P4H, 800u);
        put64m(CONTROL_VA + CTL_AF_R20_L5_CV,
               rd_cntvct() - tick60 - 100000ull);
        st[S_R459_FRESH60_REJECT] =
            (((int (*)(void *, u8 *))(uintptr_t)Z8P_B2_LAND5_APPLY_VA)(
                  (void *)(uintptr_t)CONTROL_VA,
                  (u8 *)(uintptr_t)res) == 0 &&
             get32m(CONTROL_VA + CTL_AF_R20_L5_FLAGS) == 0u) ? 1u : 0u;
        r458_people_result(res, 0x5915u, 900u);
        r458_part(res, 1u, 2u, 3000u, 2500u, 400u, 800u, 900u, 0u);
        put32m(CONTROL_VA + CTL_AF_R20_L5_FLAGS, 2u);
        put16m(CONTROL_VA + CTL_AF_R20_L5_EYE_X, 3010u);
        put16m(CONTROL_VA + CTL_AF_R20_L5_EYE_Y, 2500u);
        put16m(CONTROL_VA + CTL_AF_R20_L5_P4CX, 3000u);
        put16m(CONTROL_VA + CTL_AF_R20_L5_P4CY, 2500u);
        put16m(CONTROL_VA + CTL_AF_R20_L5_P4W, 400u);
        put16m(CONTROL_VA + CTL_AF_R20_L5_P4H, 800u);
        put64m(CONTROL_VA + CTL_AF_R20_L5_CV,
               rd_cntvct() - (tick60 - (frq / 1000ull)));
        st[S_R459_FRESH59_ACCEPT] =
            ((int (*)(void *, u8 *))(uintptr_t)Z8P_B2_LAND5_APPLY_VA)(
                (void *)(uintptr_t)CONTROL_VA,
                (u8 *)(uintptr_t)res) == 1 ? 1u : 0u;
    }''')

# --- PPL trace fixture: P3 -> P0 -----------------------------------------
rep('''    r458_people_result(res, 0x5A01u, 900u);
    r458_part(res, 3u, 4u, 4000u, 2000u, 400u, 400u, 900u, 0u);''',
    '''    r458_people_result(res, 0x5A01u, 900u);
    r458_part(res, 0u, 1u, 5000u, 2500u, 700u, 500u, 900u, 0u);''')
rep('''        rgb, pts, 446u, 198u, 100u, 100u, 0ull);
    g_ppl_write_len = 0u;''',
    '''        rgb, pts, 600u, 290u, 100u, 100u, 0ull);
    g_ppl_write_len = 0u;''')

# ---------------------------------------------------------------------------
# rel0464_suite: native P4/P3 yield, P0/P1 SYNTH anchors.
# ---------------------------------------------------------------------------
rep_upto(
    '''    /* ---- BUG #3: s=4 REFINE_P4 (rec score 1, P4 871, P0.fl 512) ----- */''',
    '''    /* ---- BUG #3: P1 1716x2232 (preview 213) and the 215 boundary ---- */''',
    '''    /* ---- Native P4 + P3: publish/apply both yield, 0-byte change ----- */
    r458_people_result(res, 0x6A01u, 1u);
    r458_part(res, 0u, 1u, 4100u, 2700u, 882u, 750u, 900u, 512u);
    r458_part(res, 3u, 4u, 4100u, 2700u, 84u, 84u, 900u, 0u);
    r458_part(res, 4u, 5u, 3930u, 1905u, 150u, 120u, 871u, 0u);
    put32m(CONTROL_VA + CTL_AF_R20_L5_FLAGS, 0u);
    st[S_R460_REFINE_PUB] =
        (((u32)((int (*)(void *, const u8 *, const u8 *, const s32 *,
                        u32, u32, u32, u32, u64))(uintptr_t)
                Z8P_B2_TEST_LAND5_PUBLISH_VA)(
              (void *)(uintptr_t)CONTROL_VA, (const u8 *)(uintptr_t)res,
              rgb, pts, 446u, 198u, 100u, 100u, 0ull) == 0u) &&
         get32m(CONTROL_VA + CTL_AF_R20_L5_FLAGS) == 0u &&
         get16m(CONTROL_VA + CTL_AF_R20_L5_P4CX) == 0u) ? 1u : 0u;
    {
        u32 q0 = get32m(res + 0x84u);
        u32 q1 = get32m(res + 0x88u);
        u32 q2 = get32m(res + 0x8Cu);
        put32m(CONTROL_VA + CTL_AF_R20_L5_FLAGS, 2u);
        put16m(CONTROL_VA + CTL_AF_R20_L5_EYE_X, 3932u);
        put16m(CONTROL_VA + CTL_AF_R20_L5_EYE_Y, 1906u);
        put16m(CONTROL_VA + CTL_AF_R20_L5_P4CX, 3930u);
        put16m(CONTROL_VA + CTL_AF_R20_L5_P4CY, 1905u);
        put16m(CONTROL_VA + CTL_AF_R20_L5_P4W, 150u);
        put16m(CONTROL_VA + CTL_AF_R20_L5_P4H, 120u);
        put64m(CONTROL_VA + CTL_AF_R20_L5_CV, rd_cntvct());
        st[S_R460_REFINE_APP] =
            (((int (*)(void *, u8 *))(uintptr_t)Z8P_B2_LAND5_APPLY_VA)(
                  (void *)(uintptr_t)CONTROL_VA,
                  (u8 *)(uintptr_t)res) == 0 &&
             get32m(CONTROL_VA + CTL_AF_R20_L5_FLAGS) == 0u &&
             get32m(res + 0x84u) == q0 &&
             get32m(res + 0x88u) == q1 &&
             get32m(res + 0x8Cu) == q2) ? 1u : 0u;
    }

    /* The same s=4 record in mode 1 (real Z8 People arrives this way). */
    r458_people_result(res, 0x6A02u, 1u);
    put32m(res + 0x00u, 1u);
    r458_part(res, 0u, 1u, 4100u, 2700u, 882u, 750u, 900u, 512u);
    r458_part(res, 4u, 5u, 3930u, 1905u, 150u, 120u, 871u, 0u);
    put32m(CONTROL_VA + CTL_AF_R20_L5_FLAGS, 0u);
    st[S_R460_REFINE_M1] =
        (((u32)((int (*)(void *, const u8 *, const u8 *, const s32 *,
                        u32, u32, u32, u32, u64))(uintptr_t)
                Z8P_B2_TEST_LAND5_PUBLISH_VA)(
              (void *)(uintptr_t)CONTROL_VA, (const u8 *)(uintptr_t)res,
              rgb, pts, 446u, 198u, 100u, 100u, 0ull) == 0u) &&
         get32m(CONTROL_VA + CTL_AF_R20_L5_FLAGS) == 0u) ? 1u : 0u;
''')

rep_upto(
    '''    /* ---- BUG #3: P0 head beats P3 eye as the land5 crop anchor ------ */''',
    '''    /* ---- BUG #2: mode 1/class 1 People runs land5; Animal does not -- */''',
    '''    /* ---- P0/P1 SYNTH anchors with Native-Eye Yield ------------------- */
    {
        u32 yield_ok, synth_ok;

        r458_people_result(res, 0x6A05u, 900u);
        r458_part(res, 0u, 1u, 4100u, 2700u, 882u, 750u, 900u, 0u);
        r458_part(res, 1u, 2u, 4000u, 2820u, 984u, 1800u, 800u, 0u);
        r458_part(res, 3u, 4u, 4160u, 2740u, 84u, 84u, 900u, 0u);
        put32m(CONTROL_VA + CTL_AF_R20_L5_FLAGS, 0u);
        yield_ok =
            (((u32)((int (*)(void *, const u8 *, const u8 *, const s32 *,
                             u32, u32, u32, u32, u64))(uintptr_t)
                     Z8P_B2_TEST_LAND5_PUBLISH_VA)(
                   (void *)(uintptr_t)CONTROL_VA,
                   (const u8 *)(uintptr_t)res, rgb, pts,
                   480u, 310u, 120u, 120u, 0ull) == 0u) &&
             get32m(CONTROL_VA + CTL_AF_R20_L5_FLAGS) == 0u) ? 1u : 0u;
        r458_part(res, 3u, 0u, 0u, 0u, 0u, 0u, 1u);   /* P3 inactive */
        put32m(CONTROL_VA + CTL_AF_R20_L5_FLAGS, 0u);
        synth_ok =
            (((u32)((int (*)(void *, const u8 *, const u8 *, const s32 *,
                             u32, u32, u32, u32, u64))(uintptr_t)
                     Z8P_B2_TEST_LAND5_PUBLISH_VA)(
                   (void *)(uintptr_t)CONTROL_VA,
                   (const u8 *)(uintptr_t)res, rgb, pts,
                   480u, 310u, 120u, 120u, 0ull) == 1u) &&
             get16m(CONTROL_VA + CTL_AF_R20_L5_P4CX) == 4100u &&
             get16m(CONTROL_VA + CTL_AF_R20_L5_P4W) == 882u) ? 1u : 0u;
        st[S_R460_P0_PRIORITY] =
            (yield_ok != 0u && synth_ok != 0u) ? 1u : 0u;
    }
''')

# --- new mode0/cls2 + recovery + drift + cadence checks ------------------
rep('''    /* ---- BUG #2/#4: mode1_ppl_calls counter + early trace slot ------ */''',
    '''    /* ---- 04.64.00 Native-Eye Yield: mode 0 / class != 1 filter ------- */
    runs0 = (u32)b2ctl64(B2_LAND5_RUNS_CTL);
    put32m(CONTROL_VA + CTL_B2 + 1120u + 4u, 0u);   /* snap[0] invalid */
    r458_people_result(res, 0x6A14u, 900u);
    put32m(res + 0x10u + 0x14u, 2u);               /* class 2 */
    r458_part(res, 0u, 1u, 4128u, 2752u, 882u, 750u, 900u, 0u);
    ((void (*)(const void *, const void *))(uintptr_t)Z8P_B2_PEOPLE_TAP_VA)(
        (const void *)(uintptr_t)res, (const void *)(uintptr_t)B2_AF_VA);
    (void)((int (*)(void *, u32))(uintptr_t)Z8P_B2_PEOPLE_TASK_VA)(
        (void *)(uintptr_t)CONTROL_VA, 0u);
    st[S_R463_MODE0_CLS2] =
        ((u32)b2ctl64(B2_LAND5_RUNS_CTL) == runs0) ? 1u : 0u;

    /* ---- P4 recovery clears a pending SYNTH target ------------------ */
    r458_people_result(res, 0x6A15u, 900u);
    r458_part(res, 1u, 2u, 3000u, 2500u, 400u, 800u, 900u, 512u);
    put32m(CONTROL_VA + CTL_AF_R20_L5_FLAGS, 0u);
    (void)((int (*)(void *, const u8 *, const u8 *, const s32 *,
                    u32, u32, u32, u32, u64))(uintptr_t)
           Z8P_B2_TEST_LAND5_PUBLISH_VA)(
        (void *)(uintptr_t)CONTROL_VA, (const u8 *)(uintptr_t)res,
        rgb, pts, 340u, 260u, 60u, 80u, 0ull);
    r458_part(res, 4u, 5u, 3000u, 2500u, 200u, 200u, 900u, 0u);
    put64m(CONTROL_VA + CTL_AF_R20_L5_CV, rd_cntvct());
    st[S_R463_P4_RECOVERY] =
        (((int (*)(void *, u8 *))(uintptr_t)Z8P_B2_LAND5_APPLY_VA)(
              (void *)(uintptr_t)CONTROL_VA,
              (u8 *)(uintptr_t)res) == 0 &&
         get32m(CONTROL_VA + CTL_AF_R20_L5_FLAGS) == 0u) ? 1u : 0u;

    /* ---- drift_drop clears the stale SYNTH flag --------------------- */
    r458_people_result(res, 0x6A16u, 900u);
    r458_part(res, 1u, 2u, 3000u, 2500u, 400u, 800u, 900u, 512u);
    put32m(CONTROL_VA + CTL_AF_R20_L5_FLAGS, 0u);
    (void)((int (*)(void *, const u8 *, const u8 *, const s32 *,
                    u32, u32, u32, u32, u64))(uintptr_t)
           Z8P_B2_TEST_LAND5_PUBLISH_VA)(
        (void *)(uintptr_t)CONTROL_VA, (const u8 *)(uintptr_t)res,
        rgb, pts, 340u, 260u, 60u, 80u, 0ull);
    r458_part(res, 1u, 2u, 3000u, 2500u, 1716u, 2232u, 900u, 512u);
    put64m(CONTROL_VA + CTL_AF_R20_L5_CV, rd_cntvct());
    st[S_R463_DRIFT_CLEAR] =
        (((int (*)(void *, u8 *))(uintptr_t)Z8P_B2_LAND5_APPLY_VA)(
              (void *)(uintptr_t)CONTROL_VA,
              (u8 *)(uintptr_t)res) == 0 &&
         get32m(CONTROL_VA + CTL_AF_R20_L5_FLAGS) == 0u) ? 1u : 0u;

    st[S_R463_CADENCE] =
        (Z8P_PEOPLE_ACTIVE_SLEEP_MS == 2u &&
         Z8P_PEOPLE_WARM_SLEEP_MS == 12u &&
         Z8P_PEOPLE_WARM_WINDOW_MS == 250u &&
         Z8P_ACTIVE_SLOW_INFER_US == 18000u &&
         Z8P_ACTIVE_SLOW_SLEEP_MS == 25u) ? 1u : 0u;

    /* ---- BUG #2/#4: mode1_ppl_calls counter + early trace slot ------ */''')

# ---------------------------------------------------------------------------
# type suite: REFINE half becomes native-P4 yield.
# ---------------------------------------------------------------------------
rep_range(
    '''        /* ---- REFINE_P4: P0 crop input + live P4 anchor -------------- */''',
    '''            okr = 0u;
        }''',
    '''        /* ---- Native P4: publish+apply refuse, descriptor unchanged -- */
        r458_people_result(res, 0x6B00u + i, 900u);
        put32m(res + 0x10u + 0x10u, t);
        r458_part(res, 0u, 1u, 4128u, 2752u, 882u, 750u, 900u, 0u);
        r458_part(res, 4u, 5u, 4070u, 2712u, 200u, 200u, 900u, 0u);
        put32m(CONTROL_VA + CTL_AF_R20_L5_FLAGS, 0u);
        pub = (u32)((int (*)(void *, const u8 *, const u8 *, const s32 *,
                             u32, u32, u32, u32, u64))(uintptr_t)
                    Z8P_B2_TEST_LAND5_PUBLISH_VA)(
            (void *)(uintptr_t)CONTROL_VA, (const u8 *)(uintptr_t)res,
            rgb, pts, 480u, 310u, 120u, 120u, 0ull);
        f = get32m(CONTROL_VA + CTL_AF_R20_L5_FLAGS);
        {
            u32 n0 = get32m(res + 0x84u);
            u32 n1 = get32m(res + 0x88u);
            u32 n2 = get32m(res + 0x8Cu);
            put32m(CONTROL_VA + CTL_AF_R20_L5_FLAGS, 2u);
            put64m(CONTROL_VA + CTL_AF_R20_L5_CV, rd_cntvct());
            app = (u32)((int (*)(void *, u8 *))(uintptr_t)
                        Z8P_B2_LAND5_APPLY_VA)(
                (void *)(uintptr_t)CONTROL_VA, (u8 *)(uintptr_t)res);
            if (!(pub == 0u && f == 0u && app == 0u &&
                  get32m(CONTROL_VA + CTL_AF_R20_L5_FLAGS) == 0u &&
                  get32m(res + 0x84u) == n0 &&
                  get32m(res + 0x88u) == n1 &&
                  get32m(res + 0x8Cu) == n2)) {
                okr = 0u;
            }
        }''')

P.write_text(text, encoding="utf-8", newline="")
print("patched", P)
