/*
 * Phase R20 dedicated host unit suite (ASan+UBSan).
 *
 * Proves the four Go firmware upgrades independently of the legacy 1000/1038
 * suites:
 *   1. all-subject b2_vis_any() (People/Animal/Bird/Vehicle/Airplane, never
 *      class 6) and its live vis_class publication;
 *   2. the class-explicit Gear 2 ceiling (0..3 -> 56x104, >=4 -> 72x104);
 *   3. the land5 closer-eye / gentle 25% clamp / People P4.cx/cy handoff;
 *   4. bounded highres_prev prediction + 1:1 96x64 geometry, synthetic
 *      writeback for both mode 1/class 2 and mode 2/class 1, the <=3
 *      synth_run budget, real-frame reset, and the mode-1/2-only throttled
 *      highres_center scout.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>

#include "z8_probe.h"
#include "z8_probe_r20.h"
#include "z8_probe_static_af.h"

/* ------------------------------------------------------------------ */
/* Minimal host state exported to z8_probe.c                           */
/* ------------------------------------------------------------------ */
_Alignas(16) uint8_t z8p_test_scratch[Z8P_SCRATCH_BYTES];
_Alignas(16) uint8_t z8p_test_ring[Z8P_RING_SLOTS * Z8P_SLOT_BYTES];
_Alignas(16) uint8_t z8p_test_control[16384];
_Alignas(16) uint8_t z8p_test_dma[32768];
uint64_t z8p_test_cv;
int z8p_test_auto_tick;
_Alignas(16) uint8_t z8p_test_result_mem[Z8P_D_BYTES];
_Alignas(16) uint8_t z8p_test_pre_d[8];
_Alignas(16) uint8_t z8p_test_r[Z8P_R_BYTES];
_Alignas(16) uint8_t z8p_test_ipu_ctrl[0x300];
_Alignas(16) uint8_t z8p_test_ipu_preview[2][256];
uint64_t z8p_test_ipu_preview_va[2];
_Alignas(16) uint8_t z8p_test_registry[Z8P_TASK_REGISTRY_STRIDE *
                                       (Z8P_TASK_ID_MAX + 1u)];
uint64_t z8p_test_midr;
uint64_t z8p_test_isar0;
uint64_t z8p_test_pfr0;
uint64_t z8p_test_sctlr;
_Alignas(16) uint8_t z8p_test_ctx[Z8P_CTX_COUNT * Z8P_CTX_STRIDE];
uint32_t z8p_test_civac_calls;
uint32_t z8p_test_civac_bytes;
uint64_t *z8p_test_tcb_array;
uint32_t z8p_test_max_tsk;
static uint8_t g_tcb_pool[4][0x80] __attribute__((aligned(8)));
static uint64_t *g_tcb_slots[4];
static uint32_t g_task_create_calls;
static int g_task_id;
static void mock_tcb_set(uint32_t tid, uint64_t entry, int alive)
{
    uint8_t *t;
    if (tid == 0u || tid > 4u) return;
    t = g_tcb_pool[tid - 1u];
    memset(t, 0, 0x80u);
    *(uint64_t *)(void *)(t + 0x10u) = (uint64_t)(uintptr_t)(t + 0x40u);
    *(uint32_t *)(void *)(t + 0x40u) = alive ? 0u : 0xFFFFFFFFu;
    *(uint64_t *)(void *)(t + 0x50u) = entry;
    *(uint8_t *)(void *)(t + 0x18u) = alive ? 1u : 0u;
    g_tcb_slots[tid - 1u] = (uint64_t *)(void *)t;
    z8p_test_tcb_array = (uint64_t *)(void *)g_tcb_slots;
    z8p_test_max_tsk = 4u;
}

int z8p_test_span_ok(uint64_t va, uint64_t len)
{
    (void)va;
    return len != 0u;
}

void z8p_host_fw_clean(const void *p, uint32_t n) { (void)p; (void)n; }
static uint32_t g_card_fs_calls;
int z8p_host_fw_create(const char *p, uint32_t a)
{ (void)p; (void)a; g_card_fs_calls++; return -1; }
int z8p_host_fw_write(int fd, const void *b, uint32_t n, uint32_t *w)
{ (void)fd; (void)b; (void)n; g_card_fs_calls++; if (w) *w = 0u; return -1; }
int z8p_host_fw_close(int fd) { (void)fd; g_card_fs_calls++; return -1; }
int z8p_host_fw_remove(const char *p) { (void)p; g_card_fs_calls++; return -1; }
void z8p_host_task_create(void *a, void (*e)(void *), uint32_t *t)
{
    uint32_t id = (uint32_t)++g_task_id;
    (void)e;
    (void)t;
    g_task_create_calls++;
    if (a) *(uint32_t *)a = id;
}
void z8p_host_task_start(void *a, void *b) { (void)a; (void)b; }
void z8p_host_sleep(uint32_t ms) { (void)ms; }
int z8p_host_fw_create_dir(const char *p) { (void)p; return -1; }

/* ------------------------------------------------------------------ */
/* Tiny check framework                                                */
/* ------------------------------------------------------------------ */
static int g_checks;
static int g_failures;

#define CHECK(cond, ...) do {                                            \
    g_checks++;                                                          \
    if (!(cond)) {                                                       \
        g_failures++;                                                    \
        fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);             \
        fprintf(stderr, __VA_ARGS__);                                    \
        fputc('\n', stderr);                                             \
    }                                                                    \
} while (0)

static uint8_t g_res[Z8P_RESULT_BYTES] __attribute__((aligned(64)));

static void w16(uint8_t *p, uint32_t o, uint32_t v)
{
    p[o] = (uint8_t)v;
    p[o + 1u] = (uint8_t)(v >> 8);
}

static void w32(uint8_t *p, uint32_t o, uint32_t v)
{
    p[o] = (uint8_t)v;
    p[o + 1u] = (uint8_t)(v >> 8);
    p[o + 2u] = (uint8_t)(v >> 16);
    p[o + 3u] = (uint8_t)(v >> 24);
}

static uint32_t r32(const uint8_t *p, uint32_t o)
{
    return (uint32_t)p[o] | ((uint32_t)p[o + 1u] << 8) |
           ((uint32_t)p[o + 2u] << 16) | ((uint32_t)p[o + 3u] << 24);
}

static uint32_t r16(const uint8_t *p, uint32_t o)
{
    return (uint32_t)p[o] | ((uint32_t)p[o + 1u] << 8);
}

static void set_part(uint8_t *rec, uint32_t slot, uint32_t cx, uint32_t cy,
                     uint32_t w, uint32_t h, uint32_t score, uint32_t flag)
{
    uint8_t *d = rec + 0x20u + 0x14u * slot;
    w32(d, 0u, slot);
    w16(d, 4u, cx);
    w16(d, 6u, cy);
    w16(d, 8u, w);
    w16(d, 10u, h);
    w16(d, 12u, score);
    w16(d, 14u, flag);
    w32(d, 16u, 0u);
}

static void mk_result(uint32_t mode, uint32_t cls, uint32_t valid,
                      uint32_t type, uint32_t score)
{
    uint32_t i;
    memset(g_res, 0, sizeof(g_res));
    w32(g_res, 0x00u, mode);
    w32(g_res, 0x04u, 0x1234u);
    w32(g_res, 0x08u, 0x00010101u);
    for (i = 0u; i < 7u; i++) {
        uint8_t *rec = g_res + 0x10u + (uint64_t)i * 0x100u;
        w32(rec, 0x04u, 9u);
        w32(rec, 0x0Cu, 1u);
        w32(rec, 0x10u, type);
        w32(rec, 0x14u, cls);
        w32(rec, 0x18u, valid);
        w32(rec, 0x1Cu, score);
        set_part(rec, 0u, 0u, 0u, 0u, 0u, 0u, 1u);
        set_part(rec, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
        set_part(rec, 2u, 0u, 0u, 0u, 0u, 0u, 1u);
        set_part(rec, 3u, 0u, 0u, 0u, 0u, 0u, 1u);
        set_part(rec, 4u, 0u, 0u, 0u, 0u, 0u, 1u);
        set_part(rec, 5u, 0u, 0u, 0u, 0u, 0u, 1u);
    }
}

static z8p_control_t *ctl;
static uint8_t g_snap[0x110] __attribute__((aligned(64)));

static void reset_ctl(void)
{
    memset(z8p_test_control, 0, sizeof(z8p_test_control));
    ctl = (z8p_control_t *)(void *)z8p_test_control;
    ctl->magic = Z8P_B2P_CTL_MAGIC;
    ctl->version = Z8P_VERSION;
    ctl->cntfrq = 62500000ull;
    /* The host pointer predicate accepts the fixture result buffer. */
    ctl->b2p.mock_base = (uint64_t)(uintptr_t)g_res;
    ctl->b2p.mock_span = (uint32_t)sizeof(g_res);
    ctl->r16.lv_on = 1u;
    ctl->r16.lv_active_cv = 1000000000ull;
    z8p_test_cv = 1000000000ull;
}

/* ------------------------------------------------------------------ */
/* 1. all-subject vis.(cx,cy) + vis_class                              */
/* ------------------------------------------------------------------ */
static void test_vis_any_all_subjects(void)
{
    const uint8_t *rec;
    uint32_t px, py;

    reset_ctl();
    ctl->b2p.mock_base = (uint64_t)(uintptr_t)g_res;
    ctl->b2p.mock_span = 0x2000u;

    /* People mode 0 / class 1: P4 eye wins. */
    mk_result(0u, 1u, 1u, 2u, 900u);
    rec = g_res + 0x10u;
    set_part((uint8_t *)rec, 0u, 4128u, 2752u, 897u, 897u, 900u, 0u);
    set_part((uint8_t *)rec, 4u, 4200u, 2800u, 200u, 180u, 900u, 0u);
    z8p_b2_vis_any(g_res);
    z8p_r20_map_preview(4200u, 2800u, &px, &py);
    CHECK(ctl->r19.vis.cx == px && ctl->r19.vis.cy == py,
          "mode0 P4 vis=%u,%u want %u,%u", ctl->r19.vis.cx,
          ctl->r19.vis.cy, px, py);
    CHECK(z8p_r20_vis_class(ctl) == 1u, "mode0 class=%u",
          z8p_r20_vis_class(ctl));

    /* Animal mode 1 / class 2. */
    mk_result(1u, 2u, 1u, 2u, 900u);
    rec = g_res + 0x10u;
    set_part((uint8_t *)rec, 0u, 4128u, 2752u, 600u, 500u, 900u, 0u);
    set_part((uint8_t *)rec, 4u, 4128u, 2752u, 200u, 200u, 900u, 0u);
    z8p_b2_vis_any(g_res);
    z8p_r20_map_preview(4128u, 2752u, &px, &py);
    CHECK(ctl->r19.vis.cx == px && ctl->r19.vis.cy == py &&
          z8p_r20_vis_class(ctl) == 2u,
          "animal vis/class=%u,%u/%u", ctl->r19.vis.cx,
          ctl->r19.vis.cy, z8p_r20_vis_class(ctl));

    /* Bird mode 2 / class 1: P3 wins. */
    mk_result(2u, 1u, 1u, 2u, 900u);
    rec = g_res + 0x10u;
    set_part((uint8_t *)rec, 3u, 6000u, 4000u, 300u, 260u, 900u, 0u);
    z8p_b2_vis_any(g_res);
    z8p_r20_map_preview(6000u, 4000u, &px, &py);
    CHECK(ctl->r19.vis.cx == px && ctl->r19.vis.cy == py &&
          z8p_r20_vis_class(ctl) == 1u,
          "bird vis/class=%u,%u/%u", ctl->r19.vis.cx,
          ctl->r19.vis.cy, z8p_r20_vis_class(ctl));

    /* Vehicle class 4 and Airplane class 5, no eye: P0 wins. */
    {
        uint32_t cls;
        for (cls = 4u; cls <= 5u; cls++) {
            mk_result(0u, cls, 1u, 2u, 800u);
            rec = g_res + 0x10u;
            set_part((uint8_t *)rec, 0u, 8000u, 5000u, 900u, 600u, 800u, 0u);
            z8p_b2_vis_any(g_res);
            z8p_r20_map_preview(8000u, 5000u, &px, &py);
            CHECK(ctl->r19.vis.cx == px && ctl->r19.vis.cy == py &&
                  z8p_r20_vis_class(ctl) == cls,
                  "class%u vis=%u,%u class=%u", cls, ctl->r19.vis.cx,
                  ctl->r19.vis.cy, z8p_r20_vis_class(ctl));
        }
    }

    /* Background class 6 must be ignored and must not overwrite the last
     * good live coordinate. */
    {
        uint32_t ox = ctl->r19.vis.cx, oy = ctl->r19.vis.cy;
        mk_result(0u, 6u, 1u, 7u, 50u);
        z8p_b2_vis_any(g_res);
        CHECK(ctl->r19.vis.cx == ox && ctl->r19.vis.cy == oy &&
              z8p_r20_vis_class(ctl) == 5u,
              "class6 overwrote vis=%u,%u class=%u", ctl->r19.vis.cx,
              ctl->r19.vis.cy, z8p_r20_vis_class(ctl));
    }
    printf("R20 vis_any PASS people/animal/bird/vehicle/airplane, "
           "class6 ignored\n");
}

/* ------------------------------------------------------------------ */
/* 2. class-explicit Gear 2 ceiling                                    */
/* ------------------------------------------------------------------ */
static void test_gear2_class_cap(void)
{
    uint32_t cls;

    reset_ctl();
    for (cls = 0u; cls <= 5u; cls++) {
        uint32_t want = (cls <= 3u) ? 2u : 1u;
        z8p_r20_vis_box(ctl, 512u, 340u, cls);
        CHECK(z8p_l2_r20_max_gear(ctl, Z8P_L2_FF_SRC_EYE, 1u) == want,
              "class%u max_gear=%u want %u", cls,
              z8p_l2_r20_max_gear(ctl, Z8P_L2_FF_SRC_EYE, 1u), want);
        CHECK(z8p_l2_r20_max_gear(ctl, Z8P_L2_FF_SRC_FULL, 1u) == 1u,
              "class%u full-frame max_gear != 1", cls);
        CHECK(z8p_l2_r20_max_gear(ctl, Z8P_L2_FF_SRC_EYE, 0u) == 1u,
              "class%u stale max_gear != 1", cls);
    }
    printf("R20 Gear2 class cap PASS 0..3 -> 56x104, 4/5 -> 72x104\n");
}

/* ------------------------------------------------------------------ */
/* 3. land5 closer eye / 25% clamp / People P4 handoff            */
/* ------------------------------------------------------------------ */
/* Independent double-precision reference for the 04.64.00 BUG #1
 * preview->full-sensor projection (test-only; the firmware stays integer). */
static uint32_t l5_ref_x(uint32_t x0, uint32_t rw, int32_t qx)
{
    double p = (double)x0 + ((double)qx * (double)rw) / 4096.0;

    return (uint32_t)(p * (8256.0 / 1024.0) + 0.5);
}

static uint32_t l5_ref_y(uint32_t y0, uint32_t rh, int32_t qy)
{
    double p = (double)y0 + ((double)qy * (double)rh) / 4096.0;

    return (uint32_t)(p * (5504.0 / 680.0) + 0.5);
}

/* Horizontal human-eye band: grad_y >> grad_x. */
static void l5_rgb_human(uint8_t *rgb)
{
    uint32_t x, y;

    for (y = 0u; y < 48u; y++) {
        for (x = 0u; x < 48u; x++) {
            uint32_t v = ((y / 2u) & 1u) ? 225u : 25u;
            uint8_t *p = rgb + ((uint64_t)y * 48u + x) * 3u;
            p[0] = (uint8_t)v; p[1] = (uint8_t)v; p[2] = (uint8_t)v;
        }
    }
}

static void mk_people_snap(uint32_t mode, uint32_t cls, uint32_t valid,
                           uint32_t score, uint32_t p4_on)
{
    uint8_t *rec = g_snap + 0x10u;
    memset(g_snap, 0, sizeof(g_snap));
    w32(g_snap, 0x00u, mode);
    w32(g_snap, 0x04u, 77u);
    w32(g_snap, 0x08u, 0x00010101u);
    w32(rec, 0x04u, 9u);
    w32(rec, 0x10u, 2u);
    w32(rec, 0x14u, cls);
    w32(rec, 0x18u, valid);
    w32(rec, 0x1Cu, score);
    set_part(rec, 0u, 4128u, 2752u, 897u, 897u, 900u, 0u);
    /* The P0 face box must stay the People anchor. */
    set_part(rec, 3u, 4128u, 2752u, 897u, 897u, 900u, 1u);
    if (p4_on != 0u) {
        set_part(rec, 4u, 4070u, 2712u, 200u, 200u, 900u, 0u);
    } else {
        set_part(rec, 4u, 0u, 0u, 0u, 0u, 0u, 1u);
    }
}

static void test_land5_target_and_apply(void)
{
    int32_t pts[10];
    uint32_t tx = 0u, ty = 0u, pw = 0u, ph = 0u;
    uint8_t before[Z8P_RESULT_BYTES];
    uint32_t i, outside, i0, i1;
    uint8_t *rec;
    const uint32_t px0 = 480u, py0 = 310u, prw = 120u, prh = 120u;
    static const uint32_t types[5] = {0u, 1u, 2u, 3u, 7u};

    /* --- BUG #1: exact 1024x680 preview -> 8256x5504 full-sensor map --- */
    {
        uint32_t ex = 0u, ey = 0u, rx, ry;

        CHECK(z8p_r20_l5_eye(2048, 2048, 400u, 300u, 100u, 100u,
                             &ex, &ey) == 1, "BUG1 centre eye rejected");
        CHECK(ex == 3628u,
              "BUG1 eye x=%u want 3628 (450 is the old 8x preview bug)", ex);
        CHECK(ey == 2833u, "BUG1 eye y=%u want 2833", ey);
        for (i = 0u; i < 48u; i++) {
            int32_t q = (int32_t)((i * 4096u) / 47u);
            rx = l5_ref_x(400u, 100u, q);
            ry = l5_ref_y(300u, 100u, q);
            CHECK(z8p_r20_l5_eye(q, q, 400u, 300u, 100u, 100u,
                                 &ex, &ey) == 1, "BUG1 grid %u rejected", i);
            CHECK(ex + 1u >= rx && ex <= rx + 1u &&
                  ey + 1u >= ry && ey <= ry + 1u,
                  "BUG1 grid %u eye=%u,%u ref=%u,%u", i, ex, ey, rx, ry);
        }
        CHECK(z8p_r20_l5_eye(2048, 0, 1000u, 0u, 100u, 100u,
                             &ex, &ey) == 0,
              "BUG1 crop x0+rw > 1024 accepted");
        CHECK(z8p_r20_l5_eye(0, 2048, 0u, 600u, 100u, 100u,
                             &ex, &ey) == 0,
              "BUG1 crop y0+rh > 680 accepted");
        CHECK(z8p_r20_l5_eye(4097, 0, 0u, 0u, 100u, 100u,
                             &ex, &ey) == 0,
              "BUG1 out-of-range landmark accepted");
    }

    reset_ctl();
    /* Preview crop (480,310,120,120) covers full-sensor 3870..4837 x
     * 2509..2981.  Left eye at 10/48, right eye at 14/48; P4 at
     * (4070,2712) is closer to the left eye. */
    mk_people_snap(0u, 1u, 1u, 900u, 1u);
    memset(pts, 0, sizeof(pts));
    pts[0] = 853;
    pts[1] = 853;
    pts[2] = 1195;
    pts[3] = 853;
    CHECK(z8p_b2_test_land5_target(g_snap, pts, px0, py0, prw, prh,
                                   &tx, &ty, &pw, &ph) == 1,
          "land5 target rejected");
    CHECK(tx + 1u >= l5_ref_x(px0, prw, pts[0]) &&
          tx <= l5_ref_x(px0, prw, pts[0]) + 1u &&
          ty + 1u >= l5_ref_y(py0, prh, pts[1]) &&
          ty <= l5_ref_y(py0, prh, pts[1]) + 1u,
          "land5 left-eye target=%u,%u ref=%u,%u", tx, ty,
          l5_ref_x(px0, prw, pts[0]), l5_ref_y(py0, prh, pts[1]));
    CHECK(tx > 3000u, "land5 target x=%u is still preview-space", tx);
    CHECK(pw == 200u && ph == 200u, "land5 p4=%u,%u", pw, ph);

    /* Far right eye + a P4 centre that forces the 25% clamp. */
    mk_people_snap(0u, 1u, 1u, 900u, 1u);
    set_part(g_snap + 0x10u, 4u, 4100u, 2712u, 200u, 200u, 900u, 0u);
    pts[0] = 3413;
    pts[1] = 853;
    pts[2] = 3840;
    pts[3] = 853;
    CHECK(z8p_b2_test_land5_target(g_snap, pts, px0, py0, prw, prh,
                                   &tx, &ty, &pw, &ph) == 1,
          "land5 clamp target rejected");
    CHECK(tx == 4100u + 50u &&
          ty + 1u >= l5_ref_y(py0, prh, pts[1]) &&
          ty <= l5_ref_y(py0, prh, pts[1]) + 1u,
          "land5 clamp target=%u,%u want 4150,%u", tx, ty,
          l5_ref_y(py0, prh, pts[1]));

    /* Every non-People gate must stay strict; mode 1 / class 1 People is
     * now a first-class citizen (04.64.00 BUG #2). */
    mk_people_snap(1u, 1u, 1u, 900u, 1u);
    CHECK(z8p_b2_test_land5_target(g_snap, pts, px0, py0, prw, prh,
                                   &tx, &ty, &pw, &ph) == 1,
          "mode1 class1 People rejected");
    mk_people_snap(1u, 2u, 1u, 900u, 1u);
    CHECK(z8p_b2_test_land5_target(g_snap, pts, px0, py0, prw, prh,
                                   0, 0, 0, 0) == 0,
          "mode1 class2 Animal not rejected");
    mk_people_snap(0u, 2u, 1u, 900u, 1u);
    CHECK(z8p_b2_test_land5_target(g_snap, pts, px0, py0, prw, prh,
                                   0, 0, 0, 0) == 0,
          "mode0 class2 not rejected");
    mk_people_snap(0u, 1u, 0u, 900u, 1u);
    CHECK(z8p_b2_test_land5_target(g_snap, pts, px0, py0, prw, prh,
                                   0, 0, 0, 0) == 0, "valid0 not rejected");
    /* 04.64.00: People are type-agnostic (live Z8 frames carry 0/1/2/3/7);
     * cls == 1 && valid != 0 is the ONLY admission rule. */
    for (i = 0u; i < 5u; i++) {
        mk_people_snap(0u, 1u, 1u, 900u, 1u);
        w32(g_snap + 0x10u, 0x10u, types[i]);
        CHECK(z8p_b2_test_land5_target(g_snap, pts, px0, py0, prw, prh,
                                       &tx, &ty, &pw, &ph) == 1,
              "type %u People target rejected", types[i]);
        reset_ctl();
        mk_result(0u, 1u, 1u, types[i], 900u);
        set_part(g_res + 0x10u, 0u, 4128u, 2752u, 897u, 897u, 900u, 0u);
        set_part(g_res + 0x10u, 4u, 4070u, 2712u, 200u, 200u, 900u, 0u);
        ctl->af.r20.land5_flags = Z8P_R20_L5_FLAG_SYNTH;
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
              "type %u People native P4 mutated", types[i]);
    }
    /* cls != 1 and valid == 0 still reject every type. */
    for (i = 0u; i < 2u; i++) {
        mk_people_snap(0u, (i == 0u) ? 2u : 1u, (i == 0u) ? 1u : 0u,
                       900u, 1u);
        w32(g_snap + 0x10u, 0x10u, types[4]);
        CHECK(z8p_b2_test_land5_target(g_snap, pts, px0, py0, prw, prh,
                                       0, 0, 0, 0) == 0,
              "cls/valid People gate opened (case %u)", i);
    }
    /* BUG #3: effective score max(rec+0x1C, P4.score) >= 150. */
    mk_people_snap(0u, 1u, 1u, 1u, 1u);
    set_part(g_snap + 0x10u, 4u, 4070u, 2712u, 200u, 200u, 871u, 0u);
    CHECK(z8p_b2_test_land5_target(g_snap, pts, px0, py0, prw, prh,
                                   &tx, &ty, &pw, &ph) == 1,
          "rec score 1 + P4 score 871 rejected");
    set_part(g_snap + 0x10u, 4u, 4070u, 2712u, 200u, 200u, 100u, 0u);
    CHECK(z8p_b2_test_land5_target(g_snap, pts, px0, py0, prw, prh,
                                   0, 0, 0, 0) == 0,
          "effective score 100 not rejected");
    mk_people_snap(0u, 1u, 1u, 900u, 0u);
    CHECK(z8p_b2_test_land5_target(g_snap, pts, px0, py0, prw, prh,
                                   0, 0, 0, 0) == 0, "P4 off not rejected");
    pts[0] = 853;
    CHECK(z8p_b2_test_land5_target(g_snap, pts, 1000u, 0u, 100u, 100u,
                                   0, 0, 0, 0) == 0,
          "preview crop outside 1024x680 accepted");

    /* CPU0 apply: a live native P4 is NEVER mutated (Native-Eye Yield). */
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
           "mode1 People on / Animal off\n");
}

/* ------------------------------------------------------------------ */
/* 3b. 04.64.00 BUG #2/#3 real-Z8-shaped fixtures (3a6ec1c4.bin s=4/6) */
/* ------------------------------------------------------------------ */
static void test_rel0464_real_fixtures(void)
{
    int32_t pts[10];
    uint8_t rgb[48u * 48u * 3u];
    uint8_t before[Z8P_RESULT_BYTES];
    uint32_t i, ex, ey, tx, ty;
    uint8_t *rec;

    l5_rgb_human(rgb);
    pts[0] = 1707; pts[1] = 1536;      /* left eye  (20/48, 18/48)        */
    pts[2] = 2389; pts[3] = 1536;      /* right eye (28/48, 18/48)        */
    for (i = 4u; i < 10u; i++) pts[i] = 0;

    /* ---- s=4 native P4 + P3: publish/apply both yield --------------- */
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
           "P0/P1-only SYNTH anchors, Animal untouched\n");
}

/* ------------------------------------------------------------------ */
/* 4. highres_prev track / synthetic writeback / center scout          */
/* ------------------------------------------------------------------ */
static void seed_synth(int32_t seq, uint32_t mode, uint32_t cx, uint32_t cy,
                       uint32_t w, uint32_t h, uint32_t ex, uint32_t ey)
{
    ctl->af.ff.seq = (uint32_t)seq * 2u;
    ctl->af.ff.valid = 1u;
    ctl->af.ff.cv = z8p_test_cv;
    ctl->af.ff.head_cx = (uint16_t)cx;
    ctl->af.ff.head_cy = (uint16_t)cy;
    ctl->af.ff.head_w = (uint16_t)w;
    ctl->af.ff.head_h = (uint16_t)h;
    ctl->af.ff.eye_cx = (uint16_t)ex;
    ctl->af.ff.eye_cy = (uint16_t)ey;
    ctl->af.ff.bird_logit = 8000;
    ctl->af.ff.vis_logit = 7000;
    ctl->af.ff.src_slot = 0xFEu;
    ctl->af.ff.animal = 0u;
    ctl->af.ff.synthetic = 1u;
    (void)mode;
}

static void test_highres_track_and_synth(void)
{
    uint8_t *rec;
    uint32_t px, py, x0, y0, prev_req;
    int i;

    reset_ctl();
    /* Real Bird mode2 frame: P3 at (4128,2752) 400x300. */
    mk_result(2u, 1u, 1u, 2u, 900u);
    set_part(g_res + 0x10u, 3u, 4128u, 2752u, 400u, 300u, 900u, 0u);
    z8p_b2_r20_frame(ctl, g_res);
    z8p_r20_map_preview(4128u, 2752u, &px, &py);
    CHECK((ctl->b2p.r20hr.flags & Z8P_R20_HR_TRACK_VALID) != 0u,
          "highres track not valid");
    CHECK((ctl->b2p.r20hr.last_xy & 0xFFFFu) == px &&
          ((ctl->b2p.r20hr.last_xy >> 16) & 0xFFFFu) == py,
          "highres last=%08x want %u,%u", ctl->b2p.r20hr.last_xy, px, py);
    CHECK((ctl->b2p.r20hr.flags & 3u) == 0u, "synth_run not reset by real");

    /* Move the real box +24 preview px and check the EMA velocity. */
    z8p_test_cv += 1250000ull;   /* 20 ms */
    set_part(g_res + 0x10u, 3u, 4385u, 2752u, 400u, 300u, 900u, 0u);
    z8p_b2_r20_frame(ctl, g_res);
    CHECK(ctl->b2p.r20hr.vx_q4 > 0, "EMA vx=%d",
          ctl->b2p.r20hr.vx_q4);

    /* Miss: publish a bounded prev request. */
    z8p_test_cv += 1250000ull;
    mk_result(2u, 1u, 1u, 2u, 900u);
    z8p_b2_r20_frame(ctl, g_res);
    CHECK((ctl->b2p.r20hr.req & Z8P_R20_REQ_VALID) != 0u,
          "prev request not published");
    CHECK(((ctl->b2p.r20hr.req & Z8P_R20_REQ_KIND_MASK) >>
           Z8P_R20_REQ_KIND_SHIFT) == Z8P_R20_REQ_KIND_PREV,
          "prev request kind=%u",
          (ctl->b2p.r20hr.req & Z8P_R20_REQ_KIND_MASK) >>
          Z8P_R20_REQ_KIND_SHIFT);
    {
        uint32_t rpx = ctl->b2p.r20hr.req & Z8P_R20_REQ_PX_MASK;
        uint32_t rpy = (ctl->b2p.r20hr.req & Z8P_R20_REQ_PY_MASK) >>
                       Z8P_R20_REQ_PY_SHIFT;
        CHECK(rpx >= 48u && rpx <= 976u && rpy >= 32u && rpy <= 648u,
              "prev prediction out of bounds %u,%u", rpx, rpy);
    }

    /* CPU0 applies a synthetic mode2 record: 4 x P3, w/h >= 48, score 799. */
    seed_synth(1, 2u, 4128u, 2752u, 768u, 512u, 4200u, 2800u);
    CHECK(z8p_b2_r20_apply(ctl, g_res) == 1, "mode2 synth not applied");
    rec = g_res + 0x10u;
    CHECK(r32(g_res, 0x08u) == 0x00010101u && r32(rec, 0x04u) == 9u &&
          r32(rec, 0x14u) == 1u && r32(rec, 0x18u) == 1u &&
          r32(rec, 0x1Cu) == 799u, "mode2 header not populated");
    CHECK(r16(rec, 0x64u) >= 48u && r16(rec, 0x66u) >= 48u,
          "mode2 P3 w/h=%u/%u", r16(rec, 0x64u), r16(rec, 0x66u));
    CHECK(ctl->af.r20.rescues == 1 && (ctl->b2p.r20hr.flags & 3u) == 1u,
          "mode2 rescues/run=%d/%u", ctl->af.r20.rescues,
          ctl->b2p.r20hr.flags & 3u);
    /* Same ff.seq must not apply twice. */
    CHECK(z8p_b2_r20_apply(ctl, g_res) == 0, "synth applied twice");

    /* The budget caps at 3 and a real bird frame resets it. */
    for (i = 2; i <= 4; i++) {
        seed_synth(i, 2u, 4128u, 2752u, 768u, 512u, 4200u, 2800u);
        (void)z8p_b2_r20_apply(ctl, g_res);
    }
    CHECK((ctl->b2p.r20hr.flags & 3u) == 3u, "synth_run cap=%u",
          ctl->b2p.r20hr.flags & 3u);
    mk_result(2u, 1u, 1u, 2u, 900u);
    set_part(g_res + 0x10u, 3u, 4128u, 2752u, 400u, 300u, 900u, 0u);
    z8p_b2_r20_frame(ctl, g_res);
    CHECK((ctl->b2p.r20hr.flags & 3u) == 0u,
          "real frame did not reset synth_run");

    /* Mode 1 / class 2 synthetic rescue: P0 head + P4 eye. */
    reset_ctl();
    mk_result(1u, 2u, 1u, 2u, 900u);
    set_part(g_res + 0x10u, 0u, 4128u, 2752u, 600u, 500u, 900u, 0u);
    z8p_b2_r20_frame(ctl, g_res);
    z8p_test_cv += 1250000ull;
    mk_result(1u, 2u, 1u, 2u, 900u);
    z8p_b2_r20_frame(ctl, g_res);
    CHECK((ctl->b2p.r20hr.req & Z8P_R20_REQ_VALID) != 0u,
          "animal prev request missing");
    seed_synth(9, 1u, 4128u, 2752u, 768u, 512u, 4200u, 2800u);
    CHECK(z8p_b2_r20_apply(ctl, g_res) == 1, "mode1 synth not applied");
    rec = g_res + 0x10u;
    CHECK(r32(rec, 0x14u) == 2u && r32(rec, 0x18u) == 2u &&
          r32(rec, 0x1Cu) == 799u, "mode1 header not populated");
    CHECK(r16(rec, 0x28u) >= 48u && r16(rec, 0x2Au) >= 48u &&
          r16(rec, 0x78u) >= 48u && r16(rec, 0x7Au) >= 48u,
          "mode1 P0/P4 w/h=%u/%u %u/%u", r16(rec, 0x28u),
          r16(rec, 0x2Au), r16(rec, 0x78u), r16(rec, 0x7Au));
    CHECK(r32(rec, 0x74u & 0xFFFFFFFFu) != 0u, "mode1 P4 centre zero");

    /* Mode 0 can never publish a highres request. */
    reset_ctl();
    mk_result(0u, 1u, 1u, 2u, 900u);
    z8p_b2_r20_frame(ctl, g_res);
    CHECK(ctl->b2p.r20hr.req == 0u, "mode0 published req=%08x",
          ctl->b2p.r20hr.req);

    /* Cold center scout: kind CENTER at 512,340, 150 ms cooldown. */
    reset_ctl();
    z8p_test_cv += 1000000000ull;
    mk_result(2u, 1u, 1u, 2u, 900u);
    z8p_b2_r20_frame(ctl, g_res);
    CHECK((ctl->b2p.r20hr.req & Z8P_R20_REQ_VALID) != 0u,
          "center request missing");
    CHECK(((ctl->b2p.r20hr.req & Z8P_R20_REQ_KIND_MASK) >>
           Z8P_R20_REQ_KIND_SHIFT) == Z8P_R20_REQ_KIND_CENTER,
          "center kind wrong");
    CHECK((ctl->b2p.r20hr.req & Z8P_R20_REQ_PX_MASK) == 512u &&
          ((ctl->b2p.r20hr.req & Z8P_R20_REQ_PY_MASK) >>
           Z8P_R20_REQ_PY_SHIFT) == 340u, "center px/py wrong");
    prev_req = ctl->b2p.r20hr.req;
    ctl->b2p.r20hr.req = prev_req & ~Z8P_R20_REQ_VALID;
    z8p_test_cv += 1250000ull;   /* 20 ms: inside the 150 ms cooldown */
    z8p_b2_r20_frame(ctl, g_res);
    CHECK(ctl->b2p.r20hr.req == (prev_req & ~Z8P_R20_REQ_VALID),
          "center ignored cooldown req=%08x want=%08x",
          ctl->b2p.r20hr.req, prev_req & ~Z8P_R20_REQ_VALID);
    z8p_test_cv += 12500000ull;  /* +200 ms */
    z8p_b2_r20_frame(ctl, g_res);
    CHECK((ctl->b2p.r20hr.req & Z8P_R20_REQ_VALID) != 0u,
          "center did not retry after cooldown");

    /* 1:1 96x64 geometry + strict gates. */
    z8p_af_r20_geom(512u, 340u, &x0, &y0);
    CHECK(x0 == 464u && y0 == 308u, "geom 512,340 -> %u,%u", x0, y0);
    z8p_af_r20_geom(0u, 0u, &x0, &y0);
    CHECK(x0 == 0u && y0 == 0u, "geom 0,0 -> %u,%u", x0, y0);
    z8p_af_r20_geom(1023u, 679u, &x0, &y0);
    CHECK(x0 == 928u && y0 == 616u, "geom max -> %u,%u", x0, y0);
    CHECK(z8p_af_r20_gate(Z8P_R20_REQ_KIND_PREV, 0, 0, 2500) == 1,
          "prev gate rejected boundary");
    CHECK(z8p_af_r20_gate(Z8P_R20_REQ_KIND_PREV, 0, 0, 2499) == 0,
          "prev gate accepted weak veto");
    CHECK(z8p_af_r20_gate(Z8P_R20_REQ_KIND_CENTER, 1000, 1000, 3500) == 1,
          "center gate rejected boundary");
    CHECK(z8p_af_r20_gate(Z8P_R20_REQ_KIND_CENTER, 999, 1000, 3500) == 0,
          "center gate accepted weak Slim");

    printf("R20 highres PASS EMA, prev/center prediction, 1:1 96x64, "
           "mode1+2 synth, run cap/reset, cooldown\n");
}

/* ------------------------------------------------------------------ */
/* CPU1 / CPU2 buffer isolation                                        */
/* ------------------------------------------------------------------ */
static _Alignas(64) uint8_t g_iso_veto_scratch[Z8P_VETO_SCRATCH_ALLOC];
static _Alignas(64) uint8_t g_iso_veto_rgb[Z8P_VETO_RGB_ALLOC];
static _Alignas(64) uint8_t g_iso_y[1024u * 680u];
static _Alignas(64) uint8_t g_iso_uv[1024u * 340u];
static volatile uint32_t g_iso_stop;
static volatile uint32_t g_iso_bad;

static uint8_t iso_pat(uint32_t i)
{
    return (uint8_t)((i * 37u + 11u) & 0xFFu);
}

static void *iso_cpu2_thread(void *arg)
{
    (void)arg;
    while (__atomic_load_n(&g_iso_stop, __ATOMIC_ACQUIRE) == 0u) {
        uint32_t i;
        for (i = 0u; i < sizeof(g_iso_veto_scratch); i++) {
            if (g_iso_veto_scratch[i] != iso_pat(i)) {
                __atomic_store_n(&g_iso_bad, 1u, __ATOMIC_RELEASE);
            }
        }
        for (i = 0u; i < sizeof(g_iso_veto_rgb); i++) {
            if (g_iso_veto_rgb[i] != iso_pat(i)) {
                __atomic_store_n(&g_iso_bad, 1u, __ATOMIC_RELEASE);
            }
        }
        /* CPU2's real worker writes its own scratch/box windows; model that
         * with a private line that CPU1 must never alias. */
        __atomic_fetch_add((uint32_t *)(void *)g_iso_veto_scratch, 0u,
                           __ATOMIC_RELAXED);
    }
    return 0;
}

static void test_cpu1_cpu2_buffer_isolation(void)
{
    pthread_t th;
    uintptr_t cb = (uintptr_t)z8p_test_ctx;
    uint32_t i, step_ok = 0u, step_runs = 0u;

    reset_ctl();
    for (i = 0u; i < sizeof(g_iso_veto_scratch); i++) {
        g_iso_veto_scratch[i] = iso_pat(i);
    }
    for (i = 0u; i < sizeof(g_iso_veto_rgb); i++) {
        g_iso_veto_rgb[i] = iso_pat(i);
    }
    ctl->veto_scratch_ptr = (uint64_t)(uintptr_t)g_iso_veto_scratch;
    ctl->veto_rgb_ptr = (uint64_t)(uintptr_t)g_iso_veto_rgb;

    /* Minimal stable crop chain: CPU1 scratch/DMA only. */
    memset(z8p_test_ctx, 0, sizeof(z8p_test_ctx));
    memset(g_iso_y, 16, sizeof(g_iso_y));
    memset(g_iso_uv, 128, sizeof(g_iso_uv));
    *(uint32_t *)(void *)(z8p_test_ctx + 0x9Cu) = 1u;
    *(uint64_t *)(void *)(z8p_test_ctx + 0x98u + 0x48u) = cb + 0x168u;
    *(uint64_t *)(void *)(z8p_test_ctx + 0x98u + 0x80u) = cb + 0x1E8u;
    for (i = 0u; i < 4u; i++) {
        *(uint64_t *)(void *)(z8p_test_ctx + 0x168u + 8u * i) =
            (uint64_t)(uintptr_t)g_iso_y;
        *(uint64_t *)(void *)(z8p_test_ctx + 0x1E8u + 8u * i) =
            (uint64_t)(uintptr_t)g_iso_uv;
    }

    g_iso_stop = 0u;
    g_iso_bad = 0u;
    CHECK(pthread_create(&th, 0, iso_cpu2_thread, 0) == 0,
          "CPU2 isolation thread create");

    for (i = 0u; i < 8u; i++) {
        uint32_t now_div;
        z8p_test_cv += 1250000ull;
        ctl->r16.lv_active_cv = z8p_test_cv;
        now_div = (uint32_t)((z8p_test_cv / 62500ull) >> 4) & 0x1FFu;
        ctl->b2p.r20hr.req =
            512u | (340u << Z8P_R20_REQ_PY_SHIFT) |
            (Z8P_R20_REQ_KIND_CENTER << Z8P_R20_REQ_KIND_SHIFT) |
            Z8P_R20_REQ_VALID |
            ((now_div << Z8P_R20_REQ_MS_SHIFT) & Z8P_R20_REQ_MS_MASK);
        if (z8p_af_r20_step(ctl) != 0) step_ok++;
        step_runs++;
    }

    __atomic_store_n(&g_iso_stop, 1u, __ATOMIC_RELEASE);
    (void)pthread_join(th, 0);

    CHECK(step_runs == 8u, "isolation step loop %u", step_runs);
    CHECK(g_iso_bad == 0u, "CPU1 corrupted a CPU2-owned veto buffer");
    CHECK(ctl->veto_scratch_ptr ==
          (uint64_t)(uintptr_t)g_iso_veto_scratch,
          "CPU1 changed veto_scratch_ptr");
    CHECK(ctl->veto_rgb_ptr == (uint64_t)(uintptr_t)g_iso_veto_rgb,
          "CPU1 changed veto_rgb_ptr");
    for (i = 0u; i < sizeof(g_iso_veto_scratch); i++) {
        CHECK(g_iso_veto_scratch[i] == iso_pat(i),
              "veto_scratch[%u]=%02x", i, g_iso_veto_scratch[i]);
    }
    for (i = 0u; i < sizeof(g_iso_veto_rgb); i++) {
        CHECK(g_iso_veto_rgb[i] == iso_pat(i),
              "veto_rgb[%u]=%02x", i, g_iso_veto_rgb[i]);
    }
    printf("R20 CPU1/CPU2 isolation PASS runs=%u step_ok=%u "
           "veto pointers untouched\n", step_runs, step_ok);
}

/* ------------------------------------------------------------------ */
/* P0 Auto-Sleep / Standby stability (F1-F6)                           */
/* ------------------------------------------------------------------ */
static void test_p0_standby(void)
{
    uint8_t af_before[sizeof(ctl->af)];
    uint32_t creates, epoch0, i, fails = 0u, old_owner, new_owner;

    /* F1/F2: 50 standby cycles with a frozen heartbeat, 1000 spawn calls. */
    reset_ctl();
    ctl->slim_smp_spawned = 1u;
    ctl->slim_alive = 1u;
    ctl->slim_task_id = 1u;
    ctl->slim_hb_cv = 1ull;
    ctl->last_spawn_cv = 1ull;
    mock_tcb_set(1u, 0x1000ull, 1);
    memcpy(af_before, &ctl->af, sizeof(af_before));
    creates = g_task_create_calls;
    for (i = 0u; i < 1000u; i++) {
        if (z8p_spawn_once() != 1) fails++;
        (void)z8p_af_spawn_veto(ctl);
    }
    CHECK(fails == 0u, "standby spawn_once failures=%u", fails);
    CHECK(g_task_create_calls == creates, "standby duplicated a task (%u/%u)",
          g_task_create_calls, creates);
    CHECK(ctl->slim_task_id == 1u, "standby changed slim_task_id=%u",
          ctl->slim_task_id);
    CHECK(memcmp(af_before, &ctl->af, sizeof(af_before)) == 0,
          "standby wiped c->af while the TCB was registered");
    CHECK((ctl->af.ff.seq & 1u) == 0u && (ctl->af.veto.seq & 1u) == 0u &&
          (ctl->latest_box_seqlock & 1u) == 0u &&
          (ctl->r19.vis.seq & 1u) == 0u && (ctl->r19.animal.seq & 1u) == 0u,
          "standby left an odd seqlock");

    /* Genuine kernel reset: attr[0] = -1 -> exactly one clean respawn. */
    reset_ctl();
    ctl->slim_smp_spawned = 1u;
    ctl->slim_alive = 0u;
    ctl->slim_task_id = 1u;
    ctl->last_spawn_cv = 0ull;
    mock_tcb_set(1u, 0x1000ull, 0);
    epoch0 = ctl->r16.epoch;
    creates = g_task_create_calls;
    CHECK(z8p_spawn_once() == 1, "genuine reset spawn failed");
    CHECK(ctl->r16.epoch > epoch0, "epoch did not advance (%u)",
          ctl->r16.epoch);
    CHECK(g_task_create_calls == creates + 1u,
          "genuine reset created %u tasks", g_task_create_calls - creates);
    CHECK(ctl->latest_box_valid == 0u && ctl->latest_box_cv == 0ull,
          "genuine reset kept the stale latest_box");
    ctl->slim_smp_spawned = 1u;
    ctl->slim_alive = 1u;
    ctl->slim_task_id = 1u;
    ctl->last_spawn_cv = z8p_test_cv;
    mock_tcb_set(1u, 0x1000ull, 1);
    creates = g_task_create_calls;
    CHECK(z8p_spawn_once() == 1, "post-reset spawn failed");
    CHECK(g_task_create_calls == creates, "duplicate after genuine reset");

    /* F4: lv_on == 0 blocks every L2 DDR touch and table[09] write. */
    reset_ctl();
    ctl->r16.lv_on = 0u;
    ctl->l2.ready = 1u;
    ctl->l2.adapt_init = 1u;
    ctl->l2.adapt_last_poll_ms = 0u;
    ctl->l2.adapt_writes = 0u;
    ctl->l2.table09_writes = 0u;
    ctl->l2.count = 0u;
    for (i = 0u; i < 1000u; i++) {
        (void)z8p_l2_poll(ctl);
        (void)z8p_l2_adapt_poll_at(ctl, i * 25u);
    }
    CHECK(ctl->l2.adapt_writes == 0u && ctl->l2.table09_writes == 0u &&
          ctl->l2.count == 0u,
          "lv_off touched L2 writes=%u t9=%u count=%u",
          ctl->l2.adapt_writes, ctl->l2.table09_writes, ctl->l2.count);

    /* F5: owner-tagged B2 lock survives a reset from the old owner. */
    reset_ctl();
    ctl->r16.epoch = 7u;
    CHECK(z8p_b2_try_lock(ctl) == 1, "epoch lock failed");
    old_owner = ctl->b2p.lock;
    CHECK(old_owner == 15u, "owner tag=%u want 15", old_owner);
    z8p_b2_reset(ctl);
    CHECK(ctl->b2p.lock == 0u && ctl->r16.epoch == 8u,
          "reset lock/epoch=%u/%u", ctl->b2p.lock, ctl->r16.epoch);
    CHECK(z8p_b2_try_lock(ctl) == 1, "new-epoch lock failed");
    new_owner = ctl->b2p.lock;
    CHECK(new_owner == 17u, "new owner=%u want 17", new_owner);
    z8p_b2_unlock_owner(ctl, old_owner);
    CHECK(ctl->b2p.lock == new_owner, "old owner cleared the new lock");
    z8p_b2_unlock_owner(ctl, new_owner);
    CHECK(ctl->b2p.lock == 0u, "new owner unlock failed");

    /* F5: CPU1's 6.8 ms inference window accepts 0..6 frames only. */
    CHECK(z8p_af_seq_window_ok(100u, 100u, 0u) == 1, "delta0 rejected");
    CHECK(z8p_af_seq_window_ok(106u, 100u, 0u) == 1, "delta6 rejected");
    CHECK(z8p_af_seq_window_ok(107u, 100u, 0u) == 0, "delta7 accepted");
    CHECK(z8p_af_seq_window_ok(99u, 100u, 0u) == 0, "pre-standby accepted");
    CHECK(z8p_af_seq_window_ok(0u, 100u, 1u) == 1, "synthetic rejected");

    printf("R20 P0 standby PASS 50-cycle frozen heartbeats, TCB resets, "
           "lv gate, epoch lock, seq window\n");
}

/* ------------------------------------------------------------------ */
/* R21 (04.56.00): stationary AF-C zero-velocity servo                  */
/* ------------------------------------------------------------------ */
static void servo_reset(z8p_control_t *c)
{
    memset(c, 0, 0x2000u);
    c->magic = Z8P_CTRL_MAGIC;
}

static void test_static_af_servo(void)
{
    z8p_control_t *c = z8p_get_control();
    int rc;
    int before = g_checks;

    /* Aperture-linked continuous deadband: every required F number plus the
     * two implausible/uninitialised cases and both clamp rails. */
    CHECK(z8p_static_af_deadband(362u) == 0x0A00u, "f/1.4 db");
    CHECK(z8p_static_af_deadband(461u) == 0x0A00u, "f/1.8 db");
    CHECK(z8p_static_af_deadband(512u) == 0x0A00u, "f/2.0 db");
    CHECK(z8p_static_af_deadband(724u) == 0x0F00u, "f/2.8 db");
    CHECK(z8p_static_af_deadband(1024u) == 0x1400u, "f/4.0 db");
    CHECK(z8p_static_af_deadband(1448u) == 0x1C48u, "f/5.6 db");
    CHECK(z8p_static_af_deadband(1613u) == 0x1F81u, "f/6.3 db");
    CHECK(z8p_static_af_deadband(2048u) == 0x2000u, "f/8.0 db");
    CHECK(z8p_static_af_deadband(0u) == 0x0F00u, "f=0 safe db");
    CHECK(z8p_static_af_deadband(0xFFFFu) == 0x0F00u, "f=0xffff safe db");
    CHECK(z8p_static_af_deadband(0x4000u) == 0x2000u, "f/64 clamp");
    CHECK(z8p_static_af_deadband(0x4001u) == 0x0F00u, "f>f/64 safe db");
    CHECK(z8p_static_af_deadband(1u) == 0x0A00u, "f tiny min clamp");
    CHECK(z8p_static_af_deadband(0x2D3u) == 0x0E1Fu, "f just below 2.8");
    CHECK(z8p_static_af_deadband(0x2D4u) == 0x0F00u, "f exactly 2.8");

    /* Case 1: deadband edges, sign 0, reset. */
    servo_reset(c);
    rc = z8p_static_af_decide(0x1400u, 100, 1024u, 100u);
    CHECK(rc == Z8P_STATIC_AF_HOLD, "db edge HOLD rc=%d", rc);
    CHECK(c->r16.static_af_sign == 0, "db edge clears sign");

    /* Case 3: 2-frame agreement, sign flip, timeout, reset. */
    servo_reset(c);
    rc = z8p_static_af_decide(0x1401u, 100, 1024u, 100u);
    CHECK(rc == Z8P_STATIC_AF_HOLD, "micro first frame HOLD rc=%d", rc);
    CHECK(c->r16.static_af_sign == 1 && c->r16.static_af_ms == 100u,
          "micro first state sign=%d ms=%u",
          (int)c->r16.static_af_sign, c->r16.static_af_ms);
    rc = z8p_static_af_decide(0x1401u, 100, 1024u, 180u);
    CHECK(rc == Z8P_STATIC_AF_DAMPED, "micro agreed at 80ms rc=%d", rc);
    CHECK(c->r16.static_af_ms == 180u, "micro agreed ms=%u",
          c->r16.static_af_ms);
    rc = z8p_static_af_decide(0x1401u, 100, 1024u, 261u);
    CHECK(rc == Z8P_STATIC_AF_HOLD, "micro 81ms timeout rc=%d", rc);
    rc = z8p_static_af_decide(0x1401u, -100, 1024u, 270u);
    CHECK(rc == Z8P_STATIC_AF_HOLD, "micro sign flip HOLD rc=%d", rc);
    CHECK(c->r16.static_af_sign == -1, "micro sign flip state=%d",
          (int)c->r16.static_af_sign);
    rc = z8p_static_af_decide(0x1401u, -100, 1024u, 350u);
    CHECK(rc == Z8P_STATIC_AF_DAMPED, "micro agreed negative rc=%d", rc);

    /* Reset in deadband: the next micro frame must NOT agree. */
    servo_reset(c);
    rc = z8p_static_af_decide(0x1401u, 100, 1024u, 100u);
    CHECK(rc == Z8P_STATIC_AF_HOLD, "pre-reset frame rc=%d", rc);
    rc = z8p_static_af_decide(0x1000u, 100, 1024u, 110u);
    CHECK(rc == Z8P_STATIC_AF_HOLD, "deadband reset rc=%d", rc);
    CHECK(c->r16.static_af_sign == 0, "deadband reset sign");
    rc = z8p_static_af_decide(0x1401u, 100, 1024u, 120u);
    CHECK(rc == Z8P_STATIC_AF_HOLD, "post-reset micro HOLD rc=%d", rc);

    /* uint32_t millisecond wraparound: 0xFFFFFFF0 -> 0x10 is 32 ms. */
    servo_reset(c);
    c->r16.static_af_sign = 1;
    c->r16.static_af_ms = 0xFFFFFFF0u;
    rc = z8p_static_af_decide(0x1401u, 100, 1024u, 0x10u);
    CHECK(rc == Z8P_STATIC_AF_DAMPED, "ms wrap agreement rc=%d", rc);
    CHECK(c->r16.static_af_ms == 0x10u, "ms wrap state=%u",
          c->r16.static_af_ms);

    /* Case 2: 2.5x big-error fast breakthrough with zero delay. */
    servo_reset(c);
    c->r16.static_af_sign = -1;
    c->r16.static_af_ms = 99u;
    rc = z8p_static_af_decide(0x3200u, 100, 1024u, 100u);
    CHECK(rc == Z8P_STATIC_AF_PASS, "2.5x exact PASS rc=%d", rc);
    CHECK(c->r16.static_af_sign == 1 && c->r16.static_af_ms == 100u,
          "2.5x state sign=%d ms=%u", (int)c->r16.static_af_sign,
          c->r16.static_af_ms);
    rc = z8p_static_af_decide(0x31FFu, 100, 1024u, 110u);
    CHECK(rc == Z8P_STATIC_AF_DAMPED, "2.5x-1 micro rc=%d", rc);
    rc = z8p_static_af_decide(0x10000000u, 0, 1024u, 120u);
    CHECK(rc == Z8P_STATIC_AF_HOLD, "zero sign forces HOLD rc=%d", rc);
    CHECK(c->r16.static_af_sign == 0, "zero sign clears state");

    /* Uninitialised control page: exact stock fallback, never our deadband. */
    servo_reset(c);
    c->magic = 0u;
    rc = z8p_static_af_decide(0x600u, 100, 362u, 100u);
    CHECK(rc == Z8P_STATIC_AF_STOCK, "bad magic STOCK rc=%d", rc);
    c->magic = Z8P_CTRL_MAGIC;
    rc = z8p_static_af_decide(0x600u, 100, 362u, 100u);
    CHECK(rc == Z8P_STATIC_AF_HOLD, "valid magic f/1.4 HOLD rc=%d", rc);
    rc = z8p_static_af_decide(0x0F01u, 100, 0u, 110u);
    CHECK(rc == Z8P_STATIC_AF_HOLD, "safe db f=0 micro first rc=%d", rc);

    /* Damping: Native Z / Viltrox 5/8, FTZ 3/8, signed, min pulse, zero. */
    CHECK(z8p_static_af_damp(100, 92, 1u) == 97, "native +8");
    CHECK(z8p_static_af_damp(100, 92, 3u) == 95, "ftz +8");
    CHECK(z8p_static_af_damp(100, 92, 0u) == 97, "mount0 native +8");
    CHECK(z8p_static_af_damp(100, 92, 2u) == 97, "mount2 native +8");
    CHECK(z8p_static_af_damp(100, 92, 4u) == 97, "mount4 native +8");
    CHECK(z8p_static_af_damp(100, 99, 1u) == 100, "delta +1 min pulse");
    CHECK(z8p_static_af_damp(100, 101, 1u) == 100, "delta -1 min pulse");
    CHECK(z8p_static_af_damp(100, 99, 3u) == 100, "ftz delta +1 min pulse");
    CHECK(z8p_static_af_damp(100, 100, 1u) == 100, "delta 0");
    CHECK(z8p_static_af_damp(0, 8, 1u) == 3, "native -8");
    CHECK(z8p_static_af_damp(0, 8, 3u) == 5, "ftz -8");
    CHECK(z8p_static_af_damp(100, 95, 1u) == 98, "native +5 round");
    CHECK(z8p_static_af_damp(100, 95, 3u) == 97, "ftz +5 round");
    CHECK(z8p_static_af_damp(INT32_MAX, INT32_MIN, 1u) > INT32_MIN,
          "int64 no overflow positive");
    CHECK(z8p_static_af_damp(INT32_MIN, INT32_MAX, 3u) < INT32_MAX,
          "int64 no overflow negative");

    /* Leave a pristine control page for the inherited R20/P0 suites. */
    servo_reset(c);
    printf("Static AF-C servo PASS checks=%d\n", g_checks - before);
}

int main(void)
{
    printf("stage_r20_features start\n");
    test_static_af_servo();
    test_vis_any_all_subjects();
    test_gear2_class_cap();
    test_land5_target_and_apply();
    test_rel0464_real_fixtures();
    test_highres_track_and_synth();
    test_cpu1_cpu2_buffer_isolation();
    test_p0_standby();
    CHECK(g_card_fs_calls == 0u, "R20 host path made %u card FS calls",
          g_card_fs_calls);
    printf("stage_r20_features checks=%d failures=%d %s\n", g_checks,
           g_failures, (g_failures == 0) ? "PASS" : "FAIL");
    return (g_failures == 0) ? 0 : 1;
}
