/*
 * 04.84.00 NPD 4x4 16-window 2x65 waveform recorder host suite (ASan+UBSan).
 *
 * Covers:
 *   - 4x4 ROI selection order and ROI flag 0/1;
 *   - checkerboard fallback (Manhattan closest unique) and zeroed unused slots;
 *   - exact 580 B / 5,284 B / 74,048 B binary layout + footer CRC32;
 *   - bit-exact L[65]/R[65] and per-window metadata capture;
 *   - D == 3 invalid window capture + n_valid_win accounting;
 *   - 60 ms lens-move / invalid-window and 140 ms pacing, READY busy drops;
 *   - card-not-ready retry, file-index path formatting and 24-file cap;
 *   - DDR aperture / alignment / map bounds rejection.
 *
 * Emits a rich Z8NPD00.BIN into <outdir> as the last test so
 * parse_z8npd.py can decode it and cross-check the Nikon formulas.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "z8_probe.h"
#include "z8_probe_np2k.h"
#include "z8_probe_npd.h"

/* ------------------------------------------------------------------ */
/* Host shims exported to z8_probe.c                                   */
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

int z8p_test_span_ok(uint64_t va, uint64_t len)
{
    (void)va;
    return len != 0u;
}

static const char *g_outdir;
static FILE *g_files[8];
static char g_pathbuf[1024];
static uint32_t g_card_fs_calls;
static int g_fail_create;
static int g_task_id;

static const char *map_path(const char *path)
{
    const char *name = path;
    if (path != NULL && (path[0] == 'A' || path[0] == 'B') &&
        path[1] == ':' && (path[2] == '\\' || path[2] == '/')) {
        name = path + 3;
    }
    snprintf(g_pathbuf, sizeof(g_pathbuf), "%s/%s", g_outdir, name);
    return g_pathbuf;
}

int z8p_host_fw_create(const char *path, uint32_t attr)
{
    int fd;
    (void)attr;
    g_card_fs_calls++;
    if (g_fail_create) return -1;
    for (fd = 0; fd < 8; fd++) {
        if (g_files[fd] == NULL) {
            g_files[fd] = fopen(map_path(path), "wb+");
            return (g_files[fd] != NULL) ? fd : -1;
        }
    }
    return -1;
}

int z8p_host_fw_write(int fd, const void *buf, uint32_t len, uint32_t *written)
{
    size_t n;
    g_card_fs_calls++;
    if (fd < 0 || fd >= 8 || g_files[fd] == NULL) return -1;
    n = fwrite(buf, 1, len, g_files[fd]);
    if (written != NULL) *written = (uint32_t)n;
    return (n == (size_t)len) ? 0 : 1;
}

int z8p_host_fw_close(int fd)
{
    int rc;
    g_card_fs_calls++;
    if (fd < 0 || fd >= 8 || g_files[fd] == NULL) return -1;
    rc = fclose(g_files[fd]);
    g_files[fd] = NULL;
    return (rc == 0) ? 0 : 1;
}

int z8p_host_fw_remove(const char *path)
{
    g_card_fs_calls++;
    return (remove(map_path(path)) == 0) ? 0 : -1;
}

void z8p_host_fw_clean(const void *buf, uint32_t len)
{
    (void)buf;
    (void)len;
}

int z8p_host_fw_create_dir(const char *path)
{
    (void)path;
    return -1;
}

void z8p_host_task_create(void *task, void (*fn)(void *), uint32_t *params)
{
    uint8_t *block = (uint8_t *)task;
    uint32_t id = (uint32_t)++g_task_id;
    (void)params;
    (void)fn;
    if (block != NULL) memset(block, 0, 64);
    if (block != NULL) *(uint32_t *)(block + 0) = id;
}

void z8p_host_task_start(void *task, void *arg)
{
    (void)task;
    (void)arg;
}

void z8p_host_sleep(uint32_t ms)
{
    (void)ms;
}

/* ------------------------------------------------------------------ */
/* Mock Nikon DDR windows                                             */
/* ------------------------------------------------------------------ */
#define NPD_CTX_VA_T   0xA03870C80ull
#define NPD_LENS_VA_T  0xA037D963Cull
#define MOCK_CTX_BYTES 0x8C000u

_Alignas(64) static uint8_t g_ctx[MOCK_CTX_BYTES];
_Alignas(16) static uint8_t g_lens[8];
static uint64_t g_block_lo, g_block_hi;

/* Optional v2 live mocks (disabled by default). */
#define NPD_X9_VA_T    0xA03900000ull
#define NPD_X10_VA_T   0xA03900100ull
static int g_live_on;
_Alignas(16) static uint8_t g_live_pos[4];
_Alignas(16) static uint8_t g_servo_tgt[4];
_Alignas(16) static uint8_t g_lens_info[0x40];
_Alignas(16) static uint8_t g_x9_mem[0x10];
_Alignas(16) static uint8_t g_x10_mem[0x50];

const uint8_t *z8p_test_np2k_map(uint64_t va)
{
    if (g_block_hi > g_block_lo && va >= g_block_lo && va < g_block_hi) {
        return NULL;
    }
    if (g_live_on != 0) {
        if (va >= Z8P_NPD_LIVE_POS_VA &&
            va < Z8P_NPD_LIVE_POS_VA + sizeof(g_live_pos))
            return g_live_pos + (size_t)(va - Z8P_NPD_LIVE_POS_VA);
        if (va >= Z8P_NPD_SERVO_TGT_VA &&
            va < Z8P_NPD_SERVO_TGT_VA + sizeof(g_servo_tgt))
            return g_servo_tgt + (size_t)(va - Z8P_NPD_SERVO_TGT_VA);
        if (va >= Z8P_NPD_AF_LENS_INFO_VA &&
            va < Z8P_NPD_AF_LENS_INFO_VA + sizeof(g_lens_info))
            return g_lens_info + (size_t)(va - Z8P_NPD_AF_LENS_INFO_VA);
        if (va >= NPD_X9_VA_T && va < NPD_X9_VA_T + sizeof(g_x9_mem))
            return g_x9_mem + (size_t)(va - NPD_X9_VA_T);
        if (va >= NPD_X10_VA_T && va < NPD_X10_VA_T + sizeof(g_x10_mem))
            return g_x10_mem + (size_t)(va - NPD_X10_VA_T);
    }
    if (va >= NPD_CTX_VA_T && va < NPD_CTX_VA_T + MOCK_CTX_BYTES) {
        return g_ctx + (size_t)(va - NPD_CTX_VA_T);
    }
    if (va >= NPD_LENS_VA_T && va < NPD_LENS_VA_T + sizeof(g_lens)) {
        return g_lens + (size_t)(va - NPD_LENS_VA_T);
    }
    return NULL;
}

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

static z8p_control_t *g_c;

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

static uint32_t r16(const uint8_t *p, uint32_t o)
{
    return (uint32_t)p[o] | ((uint32_t)p[o + 1u] << 8);
}

static uint32_t r32(const uint8_t *p, uint32_t o)
{
    return (uint32_t)p[o] | ((uint32_t)p[o + 1u] << 8) |
           ((uint32_t)p[o + 2u] << 16) | ((uint32_t)p[o + 3u] << 24);
}

static uint64_t r64(const uint8_t *p, uint32_t o)
{
    return (uint64_t)r32(p, o) | ((uint64_t)r32(p, o + 4u) << 32);
}

static uint8_t *rec_at(uint32_t k)
{
    return g_ctx + Z8P_NPD_CTX_REC_BASE +
           (uint64_t)k * Z8P_NPD_REC_STRIDE;
}

static void mock_lens(int32_t pos, int32_t tgt)
{
    w32(g_lens, 0u, (uint32_t)pos);
    w32(g_lens, 4u, (uint32_t)tgt);
}

static void mock_roi(int c0, int r0, int c1, int r1, uint32_t flag)
{
    uint32_t base = (flag != 0u) ? Z8P_NPD_CTX_ROI1 : Z8P_NPD_CTX_ROI0;
    w16(g_ctx, base + 0u, (uint16_t)(int16_t)c0);
    w16(g_ctx, base + 2u, (uint16_t)(int16_t)r0);
    w16(g_ctx, base + 4u, (uint16_t)(int16_t)c1);
    w16(g_ctx, base + 6u, (uint16_t)(int16_t)r1);
    w32(g_ctx, Z8P_NPD_CTX_ROI_FLAG, flag);
}

static void mock_grid_c(uint32_t gidx, uint32_t k)
{
    w16(g_ctx, Z8P_NPD_CTX_GRID_C + 2u * gidx, k);
}

static void mock_grid_e(uint32_t gidx, uint32_t e)
{
    w16(g_ctx, Z8P_NPD_CTX_GRID_E + 2u * gidx, e);
}

static int32_t mock_raw_for(uint32_t mode, int32_t disparity, int32_t offset,
                            int32_t K_ch)
{
    uint32_t K_lens = r32(g_ctx, Z8P_NPD_CTX_K_LENS);
    uint32_t scale = r16(g_ctx, Z8P_NPD_CTX_SCALE_0C);
    uint32_t m6 = r16(g_ctx, Z8P_NPD_CTX_MODE6_SHIFT);
    uint32_t K_eff = (uint32_t)(((uint64_t)K_lens * (uint32_t)K_ch) >> 8);
    int64_t x12, num;

    if (mode == 2u || mode == 4u) {
        x12 = (int64_t)disparity * (int64_t)scale + (int64_t)offset;
    } else if (mode == 6u) {
        x12 = (int64_t)disparity * (int64_t)scale *
              (int64_t)(4u * m6 + 4u) + (int64_t)offset;
    } else {
        return (int32_t)(0x12340000u + (uint32_t)disparity);
    }
    num = -(x12 * (int64_t)K_eff);
    return (int32_t)((num < 0 ? num + 255 : num) >> 8);
}

static void mock_rec(uint32_t k, uint32_t col, uint32_t row, uint32_t mode,
                     uint32_t stateD, int32_t K_ch, int32_t disparity,
                     int32_t offset, int32_t lin, int32_t fc, int32_t B,
                     uint32_t seed)
{
    uint8_t *rec = rec_at(k);
    int32_t g_off = (int32_t)r32(g_ctx, Z8P_NPD_CTX_G_OFF70);
    int32_t raw = mock_raw_for(mode, disparity, offset, K_ch);
    int32_t final_a = (int32_t)((uint32_t)lin + (uint32_t)fc +
                                (uint32_t)g_off);
    uint32_t j;

    w16(rec, 0x000u, col);
    w16(rec, 0x002u, row);
    w32(rec, 0x004u, mode);
    w32(rec, 0x014u, (uint32_t)lin);
    w32(rec, 0x018u, stateD);
    w32(rec, 0x01Cu, (uint32_t)(1000 + (int32_t)k * 3));
    w32(rec, 0x020u, 0xFFFFFFFFu); /* K_L = -1 */
    w32(rec, 0x024u, (uint32_t)(800 + (int32_t)k * 5));
    w32(rec, 0x028u, (uint32_t)K_ch);
    w32(rec, 0x04Cu, (uint32_t)fc);
    w16(rec, 0x054u, (uint16_t)(40u + k));
    w32(rec, 0x088u, (uint32_t)final_a);
    w32(rec, 0x0C0u, (uint32_t)raw);
    w32(rec, 0x340u, (uint32_t)B);
    w16(rec, 0x3AAu, k & 3u);
    w32(rec, 0x3ACu, (uint32_t)offset);
    w32(rec, 0x3B4u, (uint32_t)disparity);
    for (j = 0u; j < 65u; j++) {
        uint32_t lv = 0x80000000u | ((seed & 0xFFu) << 16) |
                      ((j & 0xFFu) << 8) | ((k * 13u + j * 7u) & 0xFFu);
        uint32_t rv = 0x40000000u | (((seed * 3u) & 0xFFu) << 16) |
                      ((j & 0xFFu) << 8) | ((k * 29u + j * 11u + 3u) & 0xFFu);
        w32(rec, 0x138u + 4u * j, lv);
        w32(rec, 0x23Cu + 4u * j, rv);
    }
}

static void mock_reset(uint64_t cntfrq)
{
    z8p_np2k_live_t *live;

    memset(g_ctx, 0, sizeof(g_ctx));
    memset(g_lens, 0, sizeof(g_lens));
    memset(z8p_test_control, 0, sizeof(z8p_test_control));
    memset(z8p_test_dma, 0, sizeof(z8p_test_dma));
    g_block_lo = 0ull;
    g_block_hi = 0ull;
    g_c = (z8p_control_t *)(void *)z8p_test_control;
    g_c->magic = 0x5A385035u;
    g_c->version = 1u;
    g_c->cntfrq = cntfrq ? cntfrq : 24000000ull;
    g_c->np2k_dual.mode_2c94 = 2u;
    live = z8p_np2k_live();
    live->magic = Z8P_NP2K_LIVE_MAGIC;
    live->hz60.shoot_mode_last = 0x20Du;
    z8p_test_cv = 1000000000ull;
    z8p_test_auto_tick = 0;

    w16(g_ctx, Z8P_NPD_CTX_COUNT, 120u);
    w16(g_ctx, Z8P_NPD_CTX_ROW_OFF, 3u);
    w32(g_ctx, Z8P_NPD_CTX_K_LENS, 300u);
    w32(g_ctx, Z8P_NPD_CTX_G_OFF70, (uint32_t)(int32_t)-9);
    w16(g_ctx, Z8P_NPD_CTX_SCALE_0C, 128u);
    w16(g_ctx, Z8P_NPD_CTX_MODE6_SHIFT, 2u);
    w16(g_ctx, Z8P_NPD_CTX_W2_4E, 200u);
    mock_roi(10, 5, 20, 11, 0u);
    mock_lens(1000, 1200);
    z8p_npd_init(g_c);
}

/* Center (14,7), row_off 3; 4x4 block rows 6..9 cols 13..16, k=10..25. */
static const uint32_t g_layout_k[16] = {
    10u, 11u, 12u, 13u, 14u, 15u, 16u, 17u,
    18u, 19u, 20u, 21u, 22u, 23u, 24u, 25u
};

static const uint32_t g_cell_col[16] = {
    13u, 14u, 15u, 16u, 13u, 14u, 15u, 16u,
    13u, 14u, 15u, 16u, 13u, 14u, 15u, 16u
};
static const uint32_t g_cell_row[16] = {
    6u, 6u, 6u, 6u, 7u, 7u, 7u, 7u,
    8u, 8u, 8u, 8u, 9u, 9u, 9u, 9u
};

static void mock_setup_layout_windows(void)
{
    uint32_t idx;
    static const uint32_t modes[16] = {
        2u, 4u, 6u, 2u, 4u, 6u, 2u, 4u,
        6u, 2u, 4u, 6u, 2u, 4u, 6u, 0u
    };

    w16(g_ctx, Z8P_NPD_CTX_COUNT, 120u);
    for (idx = 0u; idx < 16u; idx++) {
        uint32_t k = g_layout_k[idx];
        uint32_t gr = (g_cell_row[idx] + 3u) * 29u + g_cell_col[idx];
        mock_grid_c(gr, k);
        mock_grid_e(gr, 0x2000u + gr);
        mock_rec(k, g_cell_col[idx], g_cell_row[idx], modes[idx],
                 (idx == 5u) ? 3u : 0u,
                 (int32_t)(64 + (int32_t)idx * 16),
                 (int32_t)(idx * 7) - 20,
                 (int32_t)(-250 + (int32_t)idx * 33),
                 1500 + (int32_t)idx * 47,
                 (int32_t)(-40 + (int32_t)idx * 9),
                 700 + (int32_t)idx * 13,
                 0x40u + idx);
    }
}

/* Expected 4x4 row-major probe order for (dr,dc) list. */
static const uint32_t g_layout_order[16] = {
    10u, 11u, 12u, 13u, 14u, 15u, 16u, 17u,
    18u, 19u, 20u, 21u, 22u, 23u, 24u, 25u
};

static uint8_t *frame_ptr(uint32_t seq)
{
    return z8p_npd_staging() + Z8P_NPD_FRAME0_OFF +
           seq * Z8P_NPD_FRAME_BYTES;
}

static uint8_t *win_ptr(uint32_t seq, uint32_t slot)
{
    return frame_ptr(seq) + Z8P_NPD_FRAME_HEADER + slot * Z8P_NPD_WIN_BYTES;
}

/* ------------------------------------------------------------------ */
/* 1. Pacing: 60 ms lens/60 ms invalid/139 ms/140 ms                  */
/* ------------------------------------------------------------------ */
static void test_pacing(void)
{
    z8p_npd_state_t *st;
    const uint64_t t60 = 1440000ull;     /* 24 MHz * 60 ms */
    const uint64_t t139 = 3336000ull;
    const uint64_t t0 = 500000000ull;
    uint32_t kcenter = g_layout_k[5];

    mock_reset(24000000ull);
    mock_setup_layout_windows();
    w32(rec_at(kcenter), 0x018u, 0u); /* all-valid baseline */
    st = z8p_npd_state();
    CHECK(st->state == Z8P_NPD_FILLING && st->file_idx == 0u &&
          st->n_frames == 0u && st->total_h14_hits == 0u,
          "init state=%u idx=%u nf=%u hits=%u", st->state, st->file_idx,
          st->n_frames, st->total_h14_hits);

    z8p_test_cv = t0;
    mock_lens(5000, 6000);
    z8p_npd_on_grid_done(NPD_CTX_VA_T);
    CHECK(st->n_frames == 1u && st->have_last == 1u &&
          st->last_lens_pos == 5000u && st->last_capture_ts == t0,
          "first capture nf=%u have=%u lp=%u", st->n_frames,
          st->have_last, st->last_lens_pos);

    /* 50 ms with lens moved >= 50: still < 60 ms -> ignored */
    z8p_test_cv = t0 + 1200000ull;
    mock_lens(5200, 6000);
    z8p_npd_on_grid_done(NPD_CTX_VA_T);
    CHECK(st->n_frames == 1u, "50ms lens move captured nf=%u", st->n_frames);

    /* 60 ms, lens steady, all 9 valid -> ignored (n_valid == n_win) */
    z8p_test_cv = t0 + t60;
    mock_lens(5000, 6000);
    z8p_npd_on_grid_done(NPD_CTX_VA_T);
    CHECK(st->n_frames == 1u, "60ms steady valid captured nf=%u", st->n_frames);

    /* 60 ms with |lens_pos - last| == 50 -> captured */
    mock_lens(5050, 6000);
    z8p_npd_on_grid_done(NPD_CTX_VA_T);
    CHECK(st->n_frames == 2u && st->last_lens_pos == 5050u,
          "60ms lens50 nf=%u lp=%u", st->n_frames, st->last_lens_pos);

    /* 60 ms, lens steady, one D==3 window -> captured */
    w32(rec_at(kcenter), 0x018u, 3u);
    z8p_test_cv += t60;
    z8p_npd_on_grid_done(NPD_CTX_VA_T);
    CHECK(st->n_frames == 3u, "60ms D3 nf=%u", st->n_frames);
    w32(rec_at(kcenter), 0x018u, 0u);
    {
        uint8_t *fp = frame_ptr(2u);
        CHECK(fp[Z8P_NPD_FH_N_WIN] == 16u &&
              fp[Z8P_NPD_FH_N_VALID_WIN] == 15u,
              "D3 frame n_win=%u n_valid=%u",
              fp[Z8P_NPD_FH_N_WIN], fp[Z8P_NPD_FH_N_VALID_WIN]);
        CHECK(win_ptr(2u, 5u)[Z8P_NPD_W_STATE_D] == 3u,
              "D3 center state=%u", win_ptr(2u, 5u)[Z8P_NPD_W_STATE_D]);
    }

    /* 139 ms steady all valid -> ignored */
    z8p_test_cv += t139;
    z8p_npd_on_grid_done(NPD_CTX_VA_T);
    CHECK(st->n_frames == 3u, "139ms captured nf=%u", st->n_frames);

    /* 140 ms steady all valid -> captured */
    z8p_test_cv += 24000ull; /* +1 ms => t140 exact */
    z8p_npd_on_grid_done(NPD_CTX_VA_T);
    CHECK(st->n_frames == 4u, "140ms nf=%u", st->n_frames);
    CHECK(st->total_h14_hits == 7u,
          "pacing hits=%u want 7", st->total_h14_hits);

    printf("NPD pacing PASS 50/60/139/140ms + lens50 + invalid-window\n");
}

/* ------------------------------------------------------------------ */
/* 2. Checkerboard fallback + unused zero slots + ROI flag 1          */
/* ------------------------------------------------------------------ */
static void test_checkerboard_and_unused(void)
{
    z8p_npd_state_t *st;
    static const uint32_t even_k[8] = { 0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u };
    static const uint32_t even_c[8] = { 13u, 15u, 14u, 16u, 13u, 15u, 14u, 16u };
    static const uint32_t even_r[8] = { 6u, 6u, 7u, 7u, 8u, 8u, 9u, 9u };
    static const uint32_t odd_k[8] = { 8u, 9u, 10u, 11u, 12u, 13u, 14u, 15u };
    static const uint32_t odd_c[8] = { 14u, 16u, 13u, 15u, 14u, 16u, 13u, 15u };
    static const uint32_t odd_r[8] = { 6u, 6u, 7u, 7u, 8u, 8u, 9u, 9u };
    uint32_t i;

    mock_reset(24000000ull);
    w16(g_ctx, Z8P_NPD_CTX_COUNT, 16u);
    w16(g_ctx, Z8P_NPD_CTX_ROW_OFF, 2u);
    mock_roi(10, 5, 20, 11, 0u); /* c_mid=14 r_mid=7 -> 4x4 @ rows6..9 cols13..16 */
    for (i = 0u; i < 8u; i++) {
        uint32_t gr = (even_r[i] + 2u) * 29u + even_c[i];
        mock_grid_c(gr, even_k[i]);
        mock_grid_e(gr, 0x3000u + gr);
        mock_rec(even_k[i], even_c[i], even_r[i], 2u, 0u,
                 64, 10, 5, 1000, 10, 700, i);
    }
    for (i = 0u; i < 8u; i++) {
        uint32_t gr = (odd_r[i] + 2u) * 29u + odd_c[i];
        /* Leave C[gr] = 0 so the 4x4 lookup rejects it by col/row mismatch. */
        mock_grid_e(gr, 0x3100u + gr);
        mock_rec(odd_k[i], odd_c[i], odd_r[i], 4u, 0u,
                 80, 20, -5, 1100, 12, 710, 0x10u + i);
    }
    st = z8p_npd_state();
    z8p_test_cv = 600000000ull;
    mock_lens(700, 800);
    z8p_npd_on_grid_done(NPD_CTX_VA_T);
    CHECK(st->n_frames == 1u, "checkerboard nf=%u", st->n_frames);
    {
        uint8_t *fp = frame_ptr(0u);
        static const uint32_t expect_k[16] = {
            0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u,
            8u, 10u, 11u, 12u, 9u, 13u, 14u, 15u
        };
        CHECK(fp[Z8P_NPD_FH_N_WIN] == 16u &&
              fp[Z8P_NPD_FH_N_VALID_WIN] == 16u,
              "checkerboard n_win=%u n_valid=%u",
              fp[Z8P_NPD_FH_N_WIN], fp[Z8P_NPD_FH_N_VALID_WIN]);
        for (i = 0u; i < 16u; i++) {
            uint8_t *w = win_ptr(0u, i);
            uint32_t k = r16(w, Z8P_NPD_W_K);
            CHECK(k == expect_k[i],
                  "checkerboard slot %u k=%u want %u", i, k, expect_k[i]);
        }
    }

    /* Fewer than 16 records: unused window slots must be all zero. */
    mock_reset(24000000ull);
    w16(g_ctx, Z8P_NPD_CTX_COUNT, 3u);
    w16(g_ctx, Z8P_NPD_CTX_ROW_OFF, 2u);
    mock_roi(10, 5, 20, 11, 0u);
    {
        static const uint32_t uc[3] = { 14u, 13u, 15u };
        static const uint32_t ur[3] = { 7u, 6u, 8u };
        for (i = 0u; i < 3u; i++) {
            uint32_t gr = (ur[i] + 2u) * 29u + uc[i];
            mock_grid_c(gr, i);
            mock_rec(i, uc[i], ur[i], 2u, 0u, 64, 10, 5, 1000, 10,
                     700, i);
        }
    }
    z8p_test_cv = 610000000ull;
    mock_lens(700, 800);
    z8p_npd_on_grid_done(NPD_CTX_VA_T);
    st = z8p_npd_state();
    CHECK(st->n_frames == 1u, "unused-slot nf=%u", st->n_frames);
    {
        uint8_t *fp = frame_ptr(0u);
        CHECK(fp[Z8P_NPD_FH_N_WIN] == 3u &&
              fp[Z8P_NPD_FH_N_VALID_WIN] == 3u,
              "unused-slot n_win=%u n_valid=%u",
              fp[Z8P_NPD_FH_N_WIN], fp[Z8P_NPD_FH_N_VALID_WIN]);
        for (i = 3u; i < Z8P_NPD_WINDOWS; i++) {
            uint8_t *w = win_ptr(0u, i);
            uint32_t z;
            int all_zero = 1;
            for (z = 0u; z < Z8P_NPD_WIN_BYTES; z++) {
                if (w[z] != 0u) { all_zero = 0; break; }
            }
            CHECK(all_zero, "unused window slot %u not zero", i);
        }
    }

    /* ROI flag != 0 uses +0x8AEF0 ROI (center c=5, r=2; row_off=1). */
    mock_reset(24000000ull);
    w16(g_ctx, Z8P_NPD_CTX_COUNT, 1u);
    w16(g_ctx, Z8P_NPD_CTX_ROW_OFF, 1u);
    mock_roi(2, 0, 9, 5, 1u); /* c_mid=(2+9-1)>>1=5; r_mid=(0+5-1)>>1=2 */
    w32(g_ctx, Z8P_NPD_CTX_K_LENS, 300u);
    mock_rec(0u, 5u, 2u, 2u, 0u, 64, 10, 5, 1000, 10, 700, 0u);
    {
        uint32_t gr = (2u + 1u) * 29u + 5u;
        mock_grid_c(gr, 0u);
        mock_grid_e(gr, 0x4000u + gr);
    }
    z8p_test_cv = 620000000ull;
    mock_lens(700, 800);
    z8p_npd_on_grid_done(NPD_CTX_VA_T);
    {
        uint8_t *fp = frame_ptr(0u);
        CHECK(r16(fp, Z8P_NPD_FH_ROI_FLAG) == 1u &&
              (int16_t)r16(fp, Z8P_NPD_FH_ROI_C0) == 2 &&
              (int16_t)r16(fp, Z8P_NPD_FH_ROI_R0) == 0 &&
              (int16_t)r16(fp, Z8P_NPD_FH_ROI_C1) == 9 &&
              (int16_t)r16(fp, Z8P_NPD_FH_ROI_R1) == 5 &&
              fp[Z8P_NPD_FH_N_WIN] == 1u &&
              r16(win_ptr(0u, 0u), Z8P_NPD_W_K) == 0u,
              "ROI flag1 flag=%u c0=%d r0=%d c1=%d r1=%d n_win=%u k=%u",
              r16(fp, Z8P_NPD_FH_ROI_FLAG),
              (int16_t)r16(fp, Z8P_NPD_FH_ROI_C0),
              (int16_t)r16(fp, Z8P_NPD_FH_ROI_R0),
              (int16_t)r16(fp, Z8P_NPD_FH_ROI_C1),
              (int16_t)r16(fp, Z8P_NPD_FH_ROI_R1),
              fp[Z8P_NPD_FH_N_WIN],
              r16(win_ptr(0u, 0u), Z8P_NPD_W_K));
    }

    printf("NPD checkerboard/fallback/unused-zero/ROI-flag1 PASS\n");
}

/* ------------------------------------------------------------------ */
/* 3. DDR aperture / alignment / map-bounds rejection                 */
/* ------------------------------------------------------------------ */
static void test_aperture_rejection(void)
{
    z8p_npd_state_t *st;
    uint64_t rec;

    mock_reset(24000000ull);
    mock_setup_layout_windows();
    st = z8p_npd_state();
    z8p_test_cv = 700000000ull;
    mock_lens(900, 1000);

    z8p_npd_on_grid_done(0x10000000ull); /* MMIO aperture */
    CHECK(st->n_frames == 0u && st->total_h14_hits == 1u,
          "MMIO ctx captured nf=%u", st->n_frames);
    z8p_npd_on_grid_done(NPD_CTX_VA_T + 2ull); /* misaligned */
    CHECK(st->n_frames == 0u && st->total_h14_hits == 2u,
          "misaligned ctx captured nf=%u", st->n_frames);
    z8p_npd_on_grid_done(0xAFFFFF000ull); /* primary aperture boundary */
    CHECK(st->n_frames == 0u && st->total_h14_hits == 3u,
          "boundary ctx captured nf=%u", st->n_frames);
    z8p_npd_on_grid_done(0x50000000ull); /* valid low aperture, unmapped */
    CHECK(st->n_frames == 0u && st->total_h14_hits == 4u,
          "unmapped ctx captured nf=%u", st->n_frames);

    w16(g_ctx, Z8P_NPD_CTX_COUNT, 0u);
    z8p_npd_on_grid_done(NPD_CTX_VA_T);
    CHECK(st->n_frames == 0u && st->total_h14_hits == 5u,
          "count0 captured nf=%u", st->n_frames);
    w16(g_ctx, Z8P_NPD_CTX_COUNT, 494u);
    z8p_npd_on_grid_done(NPD_CTX_VA_T);
    CHECK(st->n_frames == 0u && st->total_h14_hits == 6u,
          "count494 captured nf=%u", st->n_frames);
    w16(g_ctx, Z8P_NPD_CTX_COUNT, 120u);

    /* Host-map hole in g_off70: ctx header read must fail cleanly. */
    g_block_lo = NPD_CTX_VA_T + Z8P_NPD_CTX_G_OFF70;
    g_block_hi = g_block_lo + 4ull;
    z8p_npd_on_grid_done(NPD_CTX_VA_T);
    CHECK(st->n_frames == 0u, "map-hole g_off captured nf=%u", st->n_frames);
    g_block_lo = 0ull;
    g_block_hi = 0ull;

    /* Host-map hole on the last byte of the first window's L[65] array. */
    rec = NPD_CTX_VA_T + 4ull +
          (uint64_t)g_layout_order[0] * Z8P_NPD_REC_STRIDE;
    g_block_lo = rec + 0x138ull + 259ull;
    g_block_hi = g_block_lo + 1ull;
    z8p_npd_on_grid_done(NPD_CTX_VA_T);
    CHECK(st->n_frames == 0u, "partial L map-hole captured nf=%u",
          st->n_frames);
    g_block_lo = 0ull;
    g_block_hi = 0ull;

    /* Invalid state magic must be ignored without touching counters. */
    {
        uint32_t hits0 = st->total_h14_hits;
        st->magic = 0u;
        z8p_npd_on_grid_done(NPD_CTX_VA_T);
        CHECK(st->n_frames == 0u && st->total_h14_hits == hits0,
              "bad magic touched hits=%u", st->total_h14_hits);
    }
    z8p_npd_init(g_c);

    printf("NPD aperture/alignment/map-bounds rejection PASS\n");
}

/* ------------------------------------------------------------------ */
/* 4. 24-file cap + retry + path formatting                           */
/* ------------------------------------------------------------------ */
static void test_cap_96_files(void)
{
    z8p_npd_state_t *st;
    const uint64_t t140 = 3360000ull;
    const uint64_t t0 = 100000000ull;
    uint32_t f, i;
    char path[1200];
    uint32_t calls_before;

    mock_reset(24000000ull);
    mock_setup_layout_windows();
    st = z8p_npd_state();

    for (f = 0u; f < Z8P_NPD_MAX_FILES; f++) {
        for (i = 0u; i < Z8P_NPD_FRAMES; i++) {
            uint32_t n = f * Z8P_NPD_FRAMES + i;
            z8p_test_cv = t0 + (uint64_t)n * t140;
            mock_lens(2000 + (int32_t)n, 3000 + (int32_t)n);
            z8p_npd_on_grid_done(NPD_CTX_VA_T);
            CHECK(st->n_frames == i + 1u,
                  "cap f=%u i=%u nf=%u", f, i, st->n_frames);
        }
        CHECK(st->state == Z8P_NPD_READY, "cap f=%u state=%u", f,
              st->state);
        if (f == 0u) {
            snprintf(path, sizeof(path), "%s/Z8NPD00.BIN", g_outdir);
            remove(path);
            g_fail_create = 1;
            g_card_fs_calls = 0u;
            z8p_npd_poll(g_c);
            CHECK(st->state == Z8P_NPD_READY && st->file_idx == 0u &&
                  g_card_fs_calls > 0u,
                  "retry fail state=%u idx=%u calls=%u", st->state,
                  st->file_idx, g_card_fs_calls);
            g_fail_create = 0;
        }
        z8p_npd_poll(g_c);
        CHECK(st->state == Z8P_NPD_FILLING && st->n_frames == 0u &&
              st->file_idx == f + 1u,
              "poll f=%u state=%u idx=%u nf=%u", f, st->state,
              st->file_idx, st->n_frames);
        snprintf(path, sizeof(path), "%s/Z8NPD%02u.BIN", g_outdir, f);
        {
            FILE *fh = fopen(path, "rb");
            uint8_t hdr[64];
            int ok = (fh != NULL);
            if (ok) {
                ok = (fread(hdr, 1, sizeof(hdr), fh) == sizeof(hdr));
                fclose(fh);
            }
            CHECK(ok, "missing/short file %s", path);
            if (ok) {
                CHECK(memcmp(hdr, "NPD1", 4u) == 0 &&
                      r32(hdr, Z8P_NPD_H_FILE_IDX) == f &&
                      r32(hdr, Z8P_NPD_H_N_FRAMES) == Z8P_NPD_FRAMES &&
                      r32(hdr, Z8P_NPD_H_TOTAL_CAPTURED) ==
                          (f + 1u) * Z8P_NPD_FRAMES,
                      "cap file %u hdr idx=%u nf=%u tot=%u", f,
                      r32(hdr, Z8P_NPD_H_FILE_IDX),
                      r32(hdr, Z8P_NPD_H_N_FRAMES),
                      r32(hdr, Z8P_NPD_H_TOTAL_CAPTURED));
            }
        }
    }
    CHECK(st->file_idx == Z8P_NPD_MAX_FILES && st->n_frames == 0u &&
          st->total_captured == Z8P_NPD_MAX_FILES * Z8P_NPD_FRAMES,
          "cap end idx=%u nf=%u cap=%u",
          st->file_idx, st->n_frames, st->total_captured);
    snprintf(path, sizeof(path), "%s/Z8NPD%02u.BIN", g_outdir,
             (unsigned)Z8P_NPD_MAX_FILES);
    {
        FILE *fh = fopen(path, "rb");
        CHECK(fh == NULL, "Z8NPD96.BIN unexpectedly exists");
        if (fh != NULL) fclose(fh);
    }
    /* Further hooks ignored at the 96-file cap; polls are silent. */
    calls_before = g_card_fs_calls;
    {
        uint32_t hits0 = st->total_h14_hits;
        uint32_t busy0 = st->dropped_busy;
        z8p_test_cv += 10ull * t140;
        mock_lens(9999, 9999);
        z8p_npd_on_grid_done(NPD_CTX_VA_T);
        CHECK(st->n_frames == 0u && st->file_idx == Z8P_NPD_MAX_FILES &&
              st->total_h14_hits == hits0 + 1u &&
              st->dropped_busy == busy0,
              "cap hook nf=%u hits=%u/%u busy=%u/%u", st->n_frames,
              st->total_h14_hits, hits0, st->dropped_busy, busy0);
    }
    z8p_npd_poll(g_c);
    CHECK(g_card_fs_calls == calls_before &&
          st->file_idx == Z8P_NPD_MAX_FILES &&
          st->state == Z8P_NPD_FILLING,
          "cap poll wrote calls=%u idx=%u", g_card_fs_calls, st->file_idx);

    printf("NPD 96-file cap/retry/path PASS\n");
}

/* ------------------------------------------------------------------ */
/* 5. Exact layout, CRC32, bit-exact capture, formula-consistent data */
/* ------------------------------------------------------------------ */
static void test_layout_and_emit(void)
{
    z8p_npd_state_t *st;
    const uint64_t t0 = 1000000000ull;
    const uint64_t t140 = 3360000ull;
    const uint32_t K_lens = 300u;
    const uint32_t scale_0c = 128u;
    const uint32_t mode6_shift = 2u;
    const uint32_t w2_4e = 200u;
    const int32_t g_off70 = -9;
    uint32_t i, slot;
    uint8_t *file;
    char path[1200];
    FILE *fh;
    long fsize;

    mock_reset(24000000ull);
    mock_setup_layout_windows();
    st = z8p_npd_state();
    snprintf(path, sizeof(path), "%s/Z8NPD00.BIN", g_outdir);
    remove(path);
    (void)K_lens;
    (void)scale_0c;
    (void)mode6_shift;
    (void)w2_4e;
    (void)g_off70;

    for (i = 0u; i < Z8P_NPD_FRAMES; i++) {
        z8p_test_cv = t0 + (uint64_t)i * t140;
        mock_lens(1000 + (int32_t)i, 1200 + (int32_t)i * 2);
        z8p_npd_on_grid_done(NPD_CTX_VA_T);
    }
    CHECK(st->state == Z8P_NPD_READY && st->n_frames == Z8P_NPD_FRAMES &&
          st->total_captured == Z8P_NPD_FRAMES,
          "layout ready state=%u nf=%u cap=%u", st->state, st->n_frames,
          st->total_captured);

    /* READY hook hits are dropped_busy and never modify the buffer. */
    {
        uint64_t ts_last = r64(frame_ptr(Z8P_NPD_FRAMES - 1u),
                               Z8P_NPD_FH_TS);
        uint32_t hits0 = st->total_h14_hits;
        uint32_t busy0 = st->dropped_busy;
        z8p_test_cv += 10ull * t140;
        mock_lens(5000, 6000);
        z8p_npd_on_grid_done(NPD_CTX_VA_T);
        CHECK(st->state == Z8P_NPD_READY &&
              st->n_frames == Z8P_NPD_FRAMES &&
              st->total_h14_hits == hits0 + 1u &&
              st->dropped_busy == busy0 + 1u &&
              r64(frame_ptr(Z8P_NPD_FRAMES - 1u), Z8P_NPD_FH_TS) == ts_last,
              "READY drop state=%u nf=%u hits=%u/%u busy=%u/%u", st->state,
              st->n_frames, st->total_h14_hits, hits0, st->dropped_busy,
              busy0);
    }

    /* Card-not-ready retry keeps READY/file_idx=0, then emits. */
    g_fail_create = 1;
    g_card_fs_calls = 0u;
    z8p_npd_poll(g_c);
    CHECK(st->state == Z8P_NPD_READY && st->file_idx == 0u &&
          st->n_frames == Z8P_NPD_FRAMES && g_card_fs_calls > 0u,
          "layout retry fail state=%u idx=%u", st->state, st->file_idx);
    g_fail_create = 0;
    z8p_npd_poll(g_c);
    CHECK(st->state == Z8P_NPD_FILLING && st->file_idx == 1u &&
          st->n_frames == 0u,
          "layout poll state=%u idx=%u nf=%u", st->state, st->file_idx,
          st->n_frames);

    fh = fopen(path, "rb");
    CHECK(fh != NULL, "cannot open %s", path);
    if (fh == NULL) return;
    fseek(fh, 0, SEEK_END);
    fsize = ftell(fh);
    rewind(fh);
    CHECK(fsize == (long)Z8P_NPD_FILE_BYTES,
          "file size %ld != %u", fsize, Z8P_NPD_FILE_BYTES);
    file = (uint8_t *)malloc(Z8P_NPD_FILE_BYTES);
    CHECK(file != NULL, "malloc file");
    if (file == NULL) { fclose(fh); return; }
    CHECK(fread(file, 1, Z8P_NPD_FILE_BYTES, fh) == Z8P_NPD_FILE_BYTES,
          "short read");
    fclose(fh);

    /* File header. */
    CHECK(memcmp(file, "NPD1", 4u) == 0 &&
          r32(file, Z8P_NPD_H_VERSION) == Z8P_NPD_FILE_VERSION &&
          r32(file, Z8P_NPD_H_FILE_IDX) == 0u &&
          r32(file, Z8P_NPD_H_N_FRAMES) == Z8P_NPD_FRAMES &&
          r32(file, Z8P_NPD_H_FRAME_BYTES) == Z8P_NPD_FRAME_BYTES &&
          r32(file, Z8P_NPD_H_WIN_BYTES) == Z8P_NPD_WIN_BYTES &&
          r32(file, Z8P_NPD_H_CNTFRQ) == 24000000u &&
          r32(file, Z8P_NPD_H_TOTAL_H14) == 9u &&
          r32(file, Z8P_NPD_H_TOTAL_CAPTURED) == Z8P_NPD_FRAMES &&
          r32(file, Z8P_NPD_H_DROPPED_BUSY) == 1u &&
          r32(file, Z8P_NPD_H_LENS_FNUM_FLAGS) == 0u &&
          r32(file, Z8P_NPD_H_LENS_MOUNT_PROP) == 0u &&
          st->lens_fnum_flags == 0u && st->lens_mount_prop == 0u &&
          r32(file, Z8P_NPD_H_FRAME_BYTES) == 9344u &&
          r32(file, Z8P_NPD_H_WIN_BYTES) == 580u,
          "file header v=%u idx=%u nf=%u fb=%u wb=%u fq=%u hits=%u cap=%u busy=%u",
          r32(file, Z8P_NPD_H_VERSION), r32(file, Z8P_NPD_H_FILE_IDX),
          r32(file, Z8P_NPD_H_N_FRAMES), r32(file, Z8P_NPD_H_FRAME_BYTES),
          r32(file, Z8P_NPD_H_WIN_BYTES), r32(file, Z8P_NPD_H_CNTFRQ),
          r32(file, Z8P_NPD_H_TOTAL_H14),
          r32(file, Z8P_NPD_H_TOTAL_CAPTURED),
          r32(file, Z8P_NPD_H_DROPPED_BUSY));
    CHECK(r64(file, Z8P_NPD_H_FIRST_TS) == t0 &&
          r64(file, Z8P_NPD_H_LAST_TS) ==
              t0 + (uint64_t)(Z8P_NPD_FRAMES - 1u) * t140,
          "ts first=%llu last=%llu",
          (unsigned long long)r64(file, Z8P_NPD_H_FIRST_TS),
          (unsigned long long)r64(file, Z8P_NPD_H_LAST_TS));

    /* Footer + CRC32. */
    CHECK(memcmp(file + Z8P_NPD_FOOTER_OFF, "END4", 4u) == 0,
          "footer magic");
    CHECK(r32(file, Z8P_NPD_CRC_OFF) ==
          z8p_crc32(file, Z8P_NPD_CRC_LEN),
          "footer crc 0x%08x != 0x%08x", r32(file, Z8P_NPD_CRC_OFF),
          z8p_crc32(file, Z8P_NPD_CRC_LEN));

    /* Frame headers. */
    for (i = 0u; i < Z8P_NPD_FRAMES; i++) {
        uint32_t fo = Z8P_NPD_FRAME0_OFF + i * Z8P_NPD_FRAME_BYTES;
        const uint8_t *fp = file + fo;
        CHECK(memcmp(fp, "FR84", 4u) == 0 &&
              r32(fp, Z8P_NPD_FH_SEQ) == i &&
              r64(fp, Z8P_NPD_FH_TS) == t0 + (uint64_t)i * t140 &&
              r16(fp, Z8P_NPD_FH_COUNT) == 120u &&
              r16(fp, Z8P_NPD_FH_ROW_OFF) == 3u &&
              (int16_t)r16(fp, Z8P_NPD_FH_ROI_C0) == 10 &&
              (int16_t)r16(fp, Z8P_NPD_FH_ROI_R0) == 5 &&
              (int16_t)r16(fp, Z8P_NPD_FH_ROI_C1) == 20 &&
              (int16_t)r16(fp, Z8P_NPD_FH_ROI_R1) == 11 &&
              r32(fp, Z8P_NPD_FH_ROI_FLAG) == 0u &&
              r32(fp, Z8P_NPD_FH_K_LENS) == K_lens &&
              (int32_t)r32(fp, Z8P_NPD_FH_G_OFF70) == g_off70 &&
              r16(fp, Z8P_NPD_FH_SCALE_0C) == scale_0c &&
              r16(fp, Z8P_NPD_FH_MODE6_SHIFT) == mode6_shift &&
              r16(fp, Z8P_NPD_FH_W2_4E) == w2_4e &&
              fp[Z8P_NPD_FH_N_WIN] == 16u &&
              fp[Z8P_NPD_FH_N_VALID_WIN] == 15u &&
              (int32_t)r32(fp, Z8P_NPD_FH_LENS_POS) == 1000 + (int32_t)i &&
              (int32_t)r32(fp, Z8P_NPD_FH_LENS_TGT) ==
                  1200 + (int32_t)i * 2 &&
              r16(fp, Z8P_NPD_FH_SHOOT_MODE) == 0x20Du &&
              r16(fp, Z8P_NPD_FH_AF_SUBJ_MODE) == 2u &&
              r32(fp, Z8P_NPD_FH_H14_FRAME_ID) == i,
              "frame %u header mismatch seq=%u ts=%llu nwin=%u nval=%u",
              i, r32(fp, Z8P_NPD_FH_SEQ),
              (unsigned long long)r64(fp, Z8P_NPD_FH_TS),
              fp[Z8P_NPD_FH_N_WIN], fp[Z8P_NPD_FH_N_VALID_WIN]);
    }

    /* Window layout + bit-exact metadata + L[65]/R[65] for frame 0. */
    for (slot = 0u; slot < Z8P_NPD_WINDOWS; slot++) {
        uint32_t wo = Z8P_NPD_FRAME0_OFF + Z8P_NPD_FRAME_HEADER +
                      slot * Z8P_NPD_WIN_BYTES;
        const uint8_t *w = file + wo;
        uint32_t k = g_layout_order[slot];
        const uint8_t *rec = rec_at(k);
        {
            uint32_t gr = 0u;
            uint32_t j;
            uint32_t col = r16(rec, 0x000u);
            uint32_t row = r16(rec, 0x002u);
            gr = (row + 3u) * 29u + col;
            CHECK(r16(w, Z8P_NPD_W_K) == k &&
                  r16(w, Z8P_NPD_W_GRID_IDX) == gr &&
                  r16(w, Z8P_NPD_W_COL) == col &&
                  r16(w, Z8P_NPD_W_ROW) == row,
                  "slot %u k=%u/%u g=%u/%u col=%u/%u row=%u/%u",
                  slot, r16(w, Z8P_NPD_W_K), k,
                  r16(w, Z8P_NPD_W_GRID_IDX), gr,
                  r16(w, Z8P_NPD_W_COL), col,
                  r16(w, Z8P_NPD_W_ROW), row);
            CHECK((uint32_t)w[Z8P_NPD_W_MODE] == (r32(rec, 0x004u) & 0xFFu) &&
                  (uint32_t)w[Z8P_NPD_W_MATCH_TYPE] ==
                      (r16(rec, 0x3AAu) & 0xFFu) &&
                  (uint32_t)w[Z8P_NPD_W_STATE_D] ==
                      (r32(rec, 0x018u) & 0xFFu) &&
                  w[Z8P_NPD_W_PAD0] == 0u &&
                  r16(w, Z8P_NPD_W_E_FLAGS) ==
                      r16(g_ctx, Z8P_NPD_CTX_GRID_E + 2u * gr) &&
                  r16(w, Z8P_NPD_W_SHIFT_GAIN_54) == r16(rec, 0x054u) &&
                  r32(w, Z8P_NPD_W_K_LR) == r32(rec, 0x01Cu) &&
                  r32(w, Z8P_NPD_W_K_L) == r32(rec, 0x020u) &&
                  r32(w, Z8P_NPD_W_K_R) == r32(rec, 0x024u) &&
                  r32(w, Z8P_NPD_W_K_CH) == r32(rec, 0x028u) &&
                  r32(w, Z8P_NPD_W_DISPARITY_Q8) == r32(rec, 0x3B4u) &&
                  r32(w, Z8P_NPD_W_OFFSET_10) == r32(rec, 0x3ACu) &&
                  r32(w, Z8P_NPD_W_RAW_DEFOCUS_C0) == r32(rec, 0x0C0u) &&
                  r32(w, Z8P_NPD_W_LIN_DEFOCUS_14) == r32(rec, 0x014u) &&
                  r32(w, Z8P_NPD_W_FIELD_CURV_4C) == r32(rec, 0x04Cu) &&
                  r32(w, Z8P_NPD_W_FINAL_A) == r32(rec, 0x088u) &&
                  r32(w, Z8P_NPD_W_B_340) == r32(rec, 0x340u),
                  "slot %u metadata mismatch k=%u", slot, k);
            for (j = 0u; j < 65u; j++) {
                if (r32(w, Z8P_NPD_W_L + 4u * j) !=
                        r32(rec, 0x138u + 4u * j) ||
                    r32(w, Z8P_NPD_W_R + 4u * j) !=
                        r32(rec, 0x23Cu + 4u * j)) {
                    CHECK(0, "slot %u L/R[%u] mismatch", slot, j);
                    break;
                }
            }
            CHECK(j == 65u, "slot %u L/R loop ended %u", slot, j);
        }
    }
    /* D==3 window is captured (slot 5 = center cell idx 5, k=15). */
    CHECK(win_ptr(0u, 5u)[Z8P_NPD_W_STATE_D] == 3u,
          "layout center D=%u", win_ptr(0u, 5u)[Z8P_NPD_W_STATE_D]);
    CHECK(win_ptr(0u, 5u)[Z8P_NPD_W_MODE] == 6u,
          "layout center mode=%u", win_ptr(0u, 5u)[Z8P_NPD_W_MODE]);

    free(file);
    printf("NPD layout/CRC/bit-exact capture PASS\n");
}

/* ------------------------------------------------------------------ */
/* 6. v2 live encoder + lens metadata                                 */
/* ------------------------------------------------------------------ */
static void test_v2_live_encoder_and_lens_meta(void)
{
    z8p_npd_state_t *st;
    uint32_t i;
    const uint8_t *fp;
    uint8_t *file;
    char path[1200];
    FILE *fh;

    mock_reset(24000000ull);
    mock_setup_layout_windows();
    st = z8p_npd_state();

    memset(g_live_pos, 0, sizeof(g_live_pos));
    memset(g_servo_tgt, 0, sizeof(g_servo_tgt));
    memset(g_lens_info, 0, sizeof(g_lens_info));
    memset(g_x9_mem, 0, sizeof(g_x9_mem));
    memset(g_x10_mem, 0, sizeof(g_x10_mem));
    w32(g_live_pos, 0u, (uint32_t)(int32_t)-4321);
    w32(g_servo_tgt, 0u, 7777u);
    w32(g_lens_info, 0x28u, (uint32_t)NPD_X10_VA_T);
    w32(g_lens_info, 0x2Cu, (uint32_t)(NPD_X10_VA_T >> 32));
    w32(g_lens_info, 0x30u, (uint32_t)NPD_X9_VA_T);
    w32(g_lens_info, 0x34u, (uint32_t)(NPD_X9_VA_T >> 32));
    w16(g_x9_mem, 0x02u, 0x01CDu);
    w32(g_x10_mem, 0x2Cu, 0x00000001u);
    w16(g_x10_mem, 0x44u, 0x0078u);
    g_live_on = 1;

    for (i = 0u; i < Z8P_NPD_FRAMES; i++) {
        z8p_test_cv = 2000000000ull + (uint64_t)i * 3360000ull;
        mock_lens(1000 + (int32_t)i, 1200 + (int32_t)i);
        z8p_npd_on_grid_done(NPD_CTX_VA_T);
    }
    CHECK(st->state == Z8P_NPD_READY && st->n_frames == Z8P_NPD_FRAMES,
          "v2 ready state=%u nf=%u", st->state, st->n_frames);
    fp = frame_ptr(0u);
    CHECK((int32_t)r32(fp, Z8P_NPD_FH_LENS_POS) == -4321 &&
          r32(fp, Z8P_NPD_FH_LENS_TGT) == 7777u,
          "v2 live pos/tgt %d/%u", (int)(int32_t)r32(fp, Z8P_NPD_FH_LENS_POS),
          r32(fp, Z8P_NPD_FH_LENS_TGT));
    CHECK((st->lens_fnum_flags & 0xFFFFu) == 0x01CDu &&
          (st->lens_fnum_flags >> 16) == 0x000Fu &&
          st->lens_mount_prop == 0x00780001u,
          "v2 state fnum_flags=0x%08x mount=0x%08x",
          st->lens_fnum_flags, st->lens_mount_prop);

    snprintf(path, sizeof(path), "%s/Z8NPD%02u.BIN", g_outdir,
             (unsigned)st->file_idx);
    remove(path);
    z8p_npd_poll(g_c);
    CHECK(st->state == Z8P_NPD_FILLING, "v2 poll state=%u", st->state);
    fh = fopen(path, "rb");
    CHECK(fh != NULL, "v2 cannot open %s", path);
    if (fh != NULL) {
        file = (uint8_t *)malloc(Z8P_NPD_FILE_BYTES);
        if (file != NULL &&
            fread(file, 1, Z8P_NPD_FILE_BYTES, fh) == Z8P_NPD_FILE_BYTES) {
            CHECK(memcmp(file, "NPD1", 4u) == 0 &&
                  r32(file, Z8P_NPD_H_VERSION) == 2u &&
                  (r32(file, Z8P_NPD_H_LENS_FNUM_FLAGS) & 0xFFFFu) ==
                      0x01CDu &&
                  (r32(file, Z8P_NPD_H_LENS_FNUM_FLAGS) >> 16) == 0x000Fu &&
                  r32(file, Z8P_NPD_H_LENS_MOUNT_PROP) == 0x00780001u,
                  "v2 file hdr fnum_flags=0x%08x mount=0x%08x",
                  r32(file, Z8P_NPD_H_LENS_FNUM_FLAGS),
                  r32(file, Z8P_NPD_H_LENS_MOUNT_PROP));
        } else {
            CHECK(0, "v2 file read failed");
        }
        free(file);
        fclose(fh);
    }

    g_live_on = 0;
    printf("NPD v2 live encoder + lens meta PASS\n");
}

int main(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr, "usage: %s <outdir>\n", argv[0]);
        return 2;
    }
    g_outdir = argv[1];

    test_pacing();
    test_checkerboard_and_unused();
    test_aperture_rejection();
    test_cap_96_files();
    test_layout_and_emit();
    test_v2_live_encoder_and_lens_meta();

    printf("R0484 NPD recorder PASS checks=%d failures=%d\n",
           g_checks, g_failures);
    return (g_failures == 0) ? 0 : 1;
}
