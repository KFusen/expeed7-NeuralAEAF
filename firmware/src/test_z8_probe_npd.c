/*
 * 04.85.00 Live 16-Window (4x4) Batch-8 NEON Neural PDAF Shadow Mode host
 * suite (ASan + UBSan + LeakSanitizer).
 *
 * Covers:
 *   - Z8-NPDNet-v1 workspace inference parity (max_abs_diff == 0 vs
 *     parity_vectors.bin, 16 held-out real frames = 256 windows);
 *   - live scorecard accounting: clean MAE / thresholds / sign / raw_c0,
 *     D == 3 rescue + empty gate, bimodal branch conflict, all-red-box
 *     rescue, partial n_win unused-window gate;
 *   - per shoot-mode (idle / halfpress / H20) latency sums & histograms with
 *     24 MHz cntvct timing;
 *   - ring pacing (>=100 ms / immediate rich flags), 192 B records, flush
 *     flag non-blocking skip;
 *   - CPU1 4 s flush, card retry, 30-write cap, exact 62,472 B NSH1 image
 *     layout + END5 + CRC32;
 *   - DDR aperture / alignment / map-hole rejection.
 *
 * Emits host_out/Z8NPDSHD.BIN so parse_z8npdshd.py can decode it.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "z8_probe.h"
#include "z8_probe_np2k.h"
#include "z8_probe_npd.h"
#include "z8_probe_rev.h"
#include "z8_probe_s1.h"
#include "z8_npd_infer.h"

extern uint64_t z8p_test_auto_step;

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
#define NPD_EXIF_VA_T  0xA0456AAD8ull
#define NPD_AFINFO_VA  0xA037DBA50ull
#define NPD_AFX10_VA   0xA037DBC00ull
#define NPD_AFX9_VA    0xA037DBD00ull
#define NPD_AFROOT_VA  0xA03751398ull
#define NPD_ROOTOBJ_VA 0xA03752000ull
#define NPD_SERVO_VA   0xA037DB940ull
#define NPD_ZGEN_VA_T  0xA045C5704ull
#define NPD_ZIDX_VA_T  0xA045B70C4ull
#define NPD_ZBANK_VA_T 0xA045BB100ull
#define MOCK_CTX_BYTES 0x8C000u

_Alignas(16) static uint8_t g_zgen[4];
_Alignas(16) static uint8_t g_zidx[4];
_Alignas(16) static uint8_t g_zbank[0xA400];

_Alignas(64) static uint8_t g_ctx[MOCK_CTX_BYTES];
_Alignas(16) static uint8_t g_lens[8];
_Alignas(16) static uint8_t g_exif_lens[64];
_Alignas(16) static uint8_t g_afinfo[64];
_Alignas(16) static uint8_t g_afx10[128];
_Alignas(16) static uint8_t g_afx9[16];
_Alignas(16) static uint8_t g_afroot[8];
_Alignas(16) static uint8_t g_rootobj[32];
_Alignas(16) static uint8_t g_servo[32];
static int g_mock_servo_en;
static int g_mock_lens_id_en;
static uint64_t g_block_lo, g_block_hi;

const uint8_t *z8p_test_np2k_map(uint64_t va)
{
    if (g_block_hi > g_block_lo && va >= g_block_lo && va < g_block_hi) {
        return NULL;
    }
    if (va >= NPD_CTX_VA_T && va < NPD_CTX_VA_T + MOCK_CTX_BYTES) {
        return g_ctx + (size_t)(va - NPD_CTX_VA_T);
    }
    if (va >= NPD_LENS_VA_T && va < NPD_LENS_VA_T + sizeof(g_lens)) {
        return g_lens + (size_t)(va - NPD_LENS_VA_T);
    }
    if (g_mock_servo_en && va >= NPD_SERVO_VA && va < NPD_SERVO_VA + sizeof(g_servo))
        return g_servo + (size_t)(va - NPD_SERVO_VA);
    if (g_mock_lens_id_en) {
        if (va >= NPD_ZGEN_VA_T && va < NPD_ZGEN_VA_T + sizeof(g_zgen))
            return g_zgen + (size_t)(va - NPD_ZGEN_VA_T);
        if (va >= NPD_ZIDX_VA_T && va < NPD_ZIDX_VA_T + sizeof(g_zidx))
            return g_zidx + (size_t)(va - NPD_ZIDX_VA_T);
        if (va >= NPD_ZBANK_VA_T && va < NPD_ZBANK_VA_T + sizeof(g_zbank))
            return g_zbank + (size_t)(va - NPD_ZBANK_VA_T);
        if (va >= NPD_EXIF_VA_T && va < NPD_EXIF_VA_T + sizeof(g_exif_lens))
            return g_exif_lens + (size_t)(va - NPD_EXIF_VA_T);
        if (va >= NPD_AFINFO_VA && va < NPD_AFINFO_VA + sizeof(g_afinfo))
            return g_afinfo + (size_t)(va - NPD_AFINFO_VA);
        if (va >= NPD_AFX10_VA && va < NPD_AFX10_VA + sizeof(g_afx10))
            return g_afx10 + (size_t)(va - NPD_AFX10_VA);
        if (va >= NPD_AFX9_VA && va < NPD_AFX9_VA + sizeof(g_afx9))
            return g_afx9 + (size_t)(va - NPD_AFX9_VA);
        if (va >= NPD_AFROOT_VA && va < NPD_AFROOT_VA + sizeof(g_afroot))
            return g_afroot + (size_t)(va - NPD_AFROOT_VA);
        if (va >= NPD_ROOTOBJ_VA && va < NPD_ROOTOBJ_VA + sizeof(g_rootobj))
            return g_rootobj + (size_t)(va - NPD_ROOTOBJ_VA);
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
static int32_t g_good_L[65];
static int32_t g_good_R[65];
static int g_have_good_curve;
static z8_npd_workspace_t g_ref_ws __attribute__((aligned(16)));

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

static int32_t rs16(const uint8_t *p, uint32_t o)
{
    return (int32_t)(int16_t)(uint16_t)r16(p, o);
}

static int32_t rs32(const uint8_t *p, uint32_t o)
{
    return (int32_t)r32(p, o);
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

static int32_t test_floor_shr(int64_t v, unsigned s)
{
    if (s == 0u) return (int32_t)v;
    if (v >= 0) return (int32_t)(v >> s);
    return (int32_t)(-(((-v) + (((int64_t)1 << s) - 1)) >> s));
}

static int32_t test_raw_c0(uint32_t mode, int32_t disp_q8,
                           uint32_t K_lens, uint32_t K_ch,
                           uint32_t scale_0c, uint32_t mode6_shift,
                           int32_t offset_10)
{
    uint32_t K_eff;
    int64_t x12, num, a;
    if (mode != 2u && mode != 4u && mode != 6u) return 0;
    K_eff = (uint32_t)(((uint64_t)K_lens * (uint32_t)K_ch) >> 8);
    if (mode == 2u || mode == 4u)
        x12 = (int64_t)disp_q8 * scale_0c + offset_10;
    else
        x12 = (int64_t)disp_q8 * scale_0c * (4u * mode6_shift + 4u) +
              offset_10;
    num = -(x12 * (int64_t)K_eff);
    a = (num < 0) ? (num + 255) : num;
    return test_floor_shr(a, 8u);
}

static void mock_rec(uint32_t k, uint32_t col, uint32_t row, uint32_t mode,
                     uint32_t stateD, int32_t K_ch, int32_t disparity,
                     int32_t offset, int32_t lin, int32_t fc, int32_t B,
                     const int32_t *L, const int32_t *R)
{
    uint8_t *rec = rec_at(k);
    int32_t g_off = (int32_t)r32(g_ctx, Z8P_NPD_CTX_G_OFF70);
    int32_t raw = test_raw_c0(mode, disparity,
                              r32(g_ctx, Z8P_NPD_CTX_K_LENS),
                              (uint32_t)K_ch,
                              r16(g_ctx, Z8P_NPD_CTX_SCALE_0C),
                              r16(g_ctx, Z8P_NPD_CTX_MODE6_SHIFT), offset);
    int32_t final_a = (int32_t)((uint32_t)lin + (uint32_t)fc +
                                (uint32_t)g_off);
    uint32_t j;

    w16(rec, 0x000u, col);
    w16(rec, 0x002u, row);
    w32(rec, 0x004u, mode);
    w32(rec, 0x014u, (uint32_t)lin);
    w32(rec, 0x018u, stateD);
    w32(rec, 0x01Cu, (uint32_t)(1000 + (int32_t)k * 3));
    w32(rec, 0x020u, 0xFFFFFFFFu);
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
        int32_t lv = (L != NULL) ? L[j] : 0;
        int32_t rv = (R != NULL) ? R[j] : 0;
        w32(rec, 0x138u + 4u * j, (uint32_t)lv);
        w32(rec, 0x23Cu + 4u * j, (uint32_t)rv);
    }
}

static void mock_reset(uint64_t cntfrq)
{
    z8p_np2k_live_t *live;

    memset(g_ctx, 0, sizeof(g_ctx));
    memset(g_lens, 0, sizeof(g_lens));
    memset(g_exif_lens, 0, sizeof(g_exif_lens));
    memset(g_afinfo, 0, sizeof(g_afinfo));
    memset(g_afx10, 0, sizeof(g_afx10));
    memset(g_afx9, 0, sizeof(g_afx9));
    memset(g_afroot, 0, sizeof(g_afroot));
    memset(g_rootobj, 0, sizeof(g_rootobj));
    memset(g_zgen, 0, sizeof(g_zgen));
    memset(g_zidx, 0, sizeof(g_zidx));
    memset(g_zbank, 0, sizeof(g_zbank));
    g_mock_lens_id_en = 0;
    g_mock_servo_en = 0;
    memset(g_servo, 0, sizeof(g_servo));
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
    live->hz60.shoot_mode_last = 0x207u; /* idle by default */
    z8p_test_cv = 1000000000ull;
    z8p_test_auto_tick = 0;
    z8p_test_auto_step = 3000000ull;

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

static void mock_setup_layout(const int32_t *L, const int32_t *R,
                              int32_t base_disp, uint32_t stateD)
{
    uint32_t idx;
    static const uint32_t modes[16] = {
        2u, 4u, 6u, 2u, 4u, 6u, 2u, 4u,
        6u, 2u, 4u, 6u, 2u, 4u, 6u, 2u
    };

    w16(g_ctx, Z8P_NPD_CTX_COUNT, 120u);
    for (idx = 0u; idx < 16u; idx++) {
        uint32_t k = g_layout_k[idx];
        uint32_t gr = (g_cell_row[idx] + 3u) * 29u + g_cell_col[idx];
        mock_grid_c(gr, k);
        mock_grid_e(gr, 0x2000u + gr);
        mock_rec(k, g_cell_col[idx], g_cell_row[idx], modes[idx],
                 stateD, (int32_t)(64 + (int32_t)idx * 16),
                 base_disp + (int32_t)idx * 7,
                 (int32_t)(-250 + (int32_t)idx * 33),
                 1500 + (int32_t)idx * 47,
                 (int32_t)(-40 + (int32_t)idx * 9),
                 700 + (int32_t)idx * 13, L, R);
    }
}

static void set_rec_curve(uint32_t k, const int32_t *L, const int32_t *R)
{
    uint8_t *rec = rec_at(k);
    uint32_t j;
    for (j = 0u; j < 65u; j++) {
        w32(rec, 0x138u + 4u * j, (uint32_t)((L != NULL) ? L[j] : 0));
        w32(rec, 0x23Cu + 4u * j, (uint32_t)((R != NULL) ? R[j] : 0));
    }
}

static uint8_t *ring_slot_ptr(const uint8_t *img, uint32_t slot)
{
    return (uint8_t *)img + Z8P_NPD_SHADOW_RING_OFF +
           (uint64_t)slot * Z8P_NPD_SHADOW_FRAME_BYTES;
}

/* ------------------------------------------------------------------ */
/* Parity vectors loader + workspace parity test                      */
/* ------------------------------------------------------------------ */
static int32_t iabs32(int32_t x) { return x < 0 ? -x : x; }

typedef struct {
    int32_t max_score_single;
    int32_t max_quality;
    int32_t max_score_fused;
    int32_t max_valid;
    int32_t max_disp_single;
    int32_t max_disp_fused;
    long mismatches;
} diff_stat_t;

static void compare_out(const z8_npd_frame_out_t *got,
                        const z8_npd_frame_out_t *ref,
                        diff_stat_t *st)
{
    for (int w = 0; w < 16; w++) {
        for (int l = 0; l < 65; l++) {
            int32_t d;
            d = iabs32((int32_t)got->score_single[w][l]
                       - (int32_t)ref->score_single[w][l]);
            if (d > st->max_score_single) st->max_score_single = d;
            if (d != 0) st->mismatches++;
            d = iabs32((int32_t)got->score_fused[w][l]
                       - (int32_t)ref->score_fused[w][l]);
            if (d > st->max_score_fused) st->max_score_fused = d;
            if (d != 0) st->mismatches++;
        }
        int32_t d;
        d = iabs32((int32_t)got->quality[w] - (int32_t)ref->quality[w]);
        if (d > st->max_quality) st->max_quality = d;
        if (d != 0) st->mismatches++;
        d = iabs32((int32_t)got->valid[w] - (int32_t)ref->valid[w]);
        if (d > st->max_valid) st->max_valid = d;
        if (d != 0) st->mismatches++;
        d = iabs32(got->disp_single_q8[w] - ref->disp_single_q8[w]);
        if (d > st->max_disp_single) st->max_disp_single = d;
        if (d != 0) st->mismatches++;
        d = iabs32(got->disp_fused_q8[w] - ref->disp_fused_q8[w]);
        if (d > st->max_disp_fused) st->max_disp_fused = d;
        if (d != 0) st->mismatches++;
    }
}

static int32_t stat_overall(const diff_stat_t *st)
{
    int32_t m = 0;
    if (st->max_score_single > m) m = st->max_score_single;
    if (st->max_quality > m) m = st->max_quality;
    if (st->max_score_fused > m) m = st->max_score_fused;
    if (st->max_valid > m) m = st->max_valid;
    if (st->max_disp_single > m) m = st->max_disp_single;
    if (st->max_disp_fused > m) m = st->max_disp_fused;
    return m;
}

static void test_workspace_parity(const char *path)
{
    FILE *f = fopen(path, "rb");
    static z8_npd_workspace_t ws_s;
    static z8_npd_workspace_t ws_n;
    diff_stat_t st_s = {0};
    diff_stat_t st_n = {0};
    diff_stat_t st_ns = {0};
    int32_t max_norm = 0;
    long norm_mis = 0;
    uint32_t n_frames, fi;

    CHECK(f != NULL, "cannot open parity file %s", path);
    if (f == NULL) return;
    {
        char magic[8];
        uint32_t hdr[4];
        CHECK(fread(magic, 1, 8, f) == 8 &&
              memcmp(magic, "Z8NPDPV1", 8) == 0, "parity magic");
        CHECK(fread(hdr, 4, 4, f) == 4, "parity header");
        CHECK(hdr[0] == 16u && hdr[1] == 16u && hdr[2] == 65u &&
              hdr[3] == 4u, "parity dims %u/%u/%u/%u",
              hdr[0], hdr[1], hdr[2], hdr[3]);
        n_frames = hdr[0];
    }
    for (fi = 0u; fi < n_frames; fi++) {
        uint32_t meta[4];
        int32_t L[16][65], R[16][65];
        uint8_t exp_q7[16][4][65];
        z8_npd_frame_out_t ref, out_s, out_n;

        CHECK(fread(meta, 4, 4, f) == 4, "short meta");
        CHECK(fread(L, 4, 16 * 65, f) == 16 * 65, "short L");
        CHECK(fread(R, 4, 16 * 65, f) == 16 * 65, "short R");
        CHECK(fread(exp_q7, 1, 16 * 4 * 65, f) == 16 * 4 * 65, "short q7");
        memset(&ref, 0, sizeof(ref));
        CHECK(fread(ref.score_single, 1, 16 * 65, f) == 16 * 65, "short ss");
        CHECK(fread(ref.quality, 1, 16, f) == 16, "short qual");
        CHECK(fread(ref.score_fused, 1, 16 * 65, f) == 16 * 65, "short sf");
        CHECK(fread(ref.valid, 1, 16, f) == 16, "short valid");
        CHECK(fread(ref.disp_single_q8, 4, 16, f) == 16, "short ds");
        CHECK(fread(ref.disp_fused_q8, 4, 16, f) == 16, "short df");

        if (fi == 0u && !g_have_good_curve) {
            memcpy(g_good_L, L[0], sizeof(g_good_L));
            memcpy(g_good_R, R[0], sizeof(g_good_R));
            g_have_good_curve = 1;
        }
        for (int w = 0; w < 16; w++) {
            z8_npd_normalize_window(L[w], R[w], ws_s.q7[w]);
            z8_npd_normalize_window(L[w], R[w], ws_n.q7[w]);
        }
        for (int w = 0; w < 16; w++)
            for (int c = 0; c < 4; c++)
                for (int l = 0; l < 65; l++) {
                    int32_t d = iabs32((int32_t)ws_s.q7[w][c][l] -
                                       (int32_t)exp_q7[w][c][l]);
                    if (d > max_norm) max_norm = d;
                    if (d != 0) norm_mis++;
                }
        memset(&out_s, 0, sizeof(out_s));
        memset(&out_n, 0, sizeof(out_n));
        z8_npd_infer_q7_scalar(ws_s.q7, &out_s, &ws_s);
        z8_npd_infer_q7_neon(ws_n.q7, &out_n, &ws_n);
        compare_out(&out_s, &ref, &st_s);
        compare_out(&out_n, &ref, &st_n);
        compare_out(&out_n, &out_s, &st_ns);
    }
    fclose(f);
    setvbuf(stdout, NULL, _IONBF, 0);
    {
        int32_t overall = stat_overall(&st_s);
        long mis = norm_mis + st_s.mismatches + st_n.mismatches +
                   st_ns.mismatches;
        if (stat_overall(&st_n) > overall) overall = stat_overall(&st_n);
        if (stat_overall(&st_ns) > overall) overall = stat_overall(&st_ns);
        if (max_norm > overall) overall = max_norm;
        CHECK(g_have_good_curve, "no good parity curve captured");
        CHECK(overall == 0 && mis == 0,
              "workspace parity FAIL max=%d mis=%ld", overall, mis);
        printf("Z8-NPDNet-v1 workspace parity frames=16 windows=256 "
               "norm_max=%d scalar_max=%d neon_max=%d neon_vs_scalar_max=%d "
               "max_abs_diff=%d %s\n",
               max_norm, stat_overall(&st_s), stat_overall(&st_n),
               stat_overall(&st_ns), overall,
               (overall == 0 && mis == 0) ? "PASS" : "FAIL");
    }
}

/* ------------------------------------------------------------------ */
/* Reference inference for the all-same good-curve 16-window frame     */
/* ------------------------------------------------------------------ */
static void compute_same_curve_ref(const int32_t *L, const int32_t *R,
                                   z8_npd_frame_out_t *out)
{
    int w;
    for (w = 0; w < 16; w++) {
        z8_npd_normalize_window(L, R, g_ref_ws.q7[w]);
    }
    memset(out, 0, sizeof(*out));
    z8_npd_infer_q7_scalar(g_ref_ws.q7, out, &g_ref_ws);
    z8_npd_apply_support_mask(g_ref_ws.q7, out);
    for (w = 0; w < 16; w++) {
        if (out->valid[w] != 0u) {
            out->disp_single_q8[w] -= 32;
            out->disp_fused_q8[w] -= 32;
        }
    }
}

/* ------------------------------------------------------------------ */
/* Test 1: clean accounting + frame record tuple + ring layout        */
/* ------------------------------------------------------------------ */
static void test_clean_accounting(void)
{
    z8p_npd_shadow_state_t *st;
    z8_npd_frame_out_t ref;
    uint8_t *img;
    uint8_t *rec;
    int32_t nd;
    uint32_t i;
    uint64_t exp_single = 0ull, exp_fused = 0ull;
    uint32_t exp_lt05 = 0u, exp_lt10 = 0u, exp_lt20 = 0u;
    uint32_t exp_ssign = 0u, exp_fsign = 0u, exp_raw_cnt = 0u;
    uint64_t exp_raw_err = 0ull, exp_final_err = 0ull;
    uint32_t exp_final_cnt = 0u;
    static const int32_t deltas[16] = {
        0, 0, 0, 0, 127, 127, 127, 127,
        256, 256, 256, 256, 600, 600, 600, 600
    };

    mock_reset(24000000ull);
    compute_same_curve_ref(g_good_L, g_good_R, &ref);
    CHECK(ref.valid[0] >= 128u && ref.quality[0] >= 128u,
          "good curve ref not highconf valid=%u qual=%u",
          ref.valid[0], ref.quality[0]);
    nd = ref.disp_fused_q8[0];
    mock_setup_layout(g_good_L, g_good_R, 0, 0u);
    for (i = 0u; i < 16u; i++) {
        uint32_t k = g_layout_k[i];
        uint8_t *r = rec_at(k);
        int32_t nk = nd + deltas[i];
        int32_t K_ch = 64 + (int32_t)i * 16;
        int32_t off = -250 + (int32_t)i * 33;
        int32_t fc = -40 + (int32_t)i * 9;
        int32_t lin = 1500 + (int32_t)i * 47;
        uint32_t mode = (i == 15u) ? 0u : ((i % 3u == 0u) ? 2u :
                        ((i % 3u == 1u) ? 4u : 6u));
        int32_t raw = test_raw_c0(mode, nk, 300u, (uint32_t)K_ch,
                                  128u, 2u, off);
        w32(r, 0x004u, mode);
        w32(r, 0x018u, 0u);
        w32(r, 0x028u, (uint32_t)K_ch);
        w32(r, 0x3B4u, (uint32_t)nk);
        w32(r, 0x3ACu, (uint32_t)off);
        w32(r, 0x0C0u, (uint32_t)raw);
        w32(r, 0x04Cu, (uint32_t)fc);
        w32(r, 0x014u, (uint32_t)lin);
        w32(r, 0x088u, (uint32_t)(lin + fc - 9));
    }
    st = z8p_npd_state();
    img = z8p_npd_staging();
    z8p_test_cv = 1000000000ull;
    z8p_npd_on_grid_done(NPD_CTX_VA_T);

    for (i = 0u; i < 16u; i++) {
        int32_t nk = nd + deltas[i];
        int32_t es = iabs32(ref.disp_single_q8[i] - nk);
        int32_t ef = iabs32(ref.disp_fused_q8[i] - nk);
        exp_single += (uint64_t)es;
        exp_fused += (uint64_t)ef;
        if (ef < 128) exp_lt05++;
        if (ef < 256) exp_lt10++;
        if (ef < 512) exp_lt20++;
        if ((ref.disp_single_q8[i] == 0 && nk == 0) ||
            (ref.disp_single_q8[i] > 0 && nk > 0) ||
            (ref.disp_single_q8[i] < 0 && nk < 0)) exp_ssign++;
        if ((ref.disp_fused_q8[i] == 0 && nk == 0) ||
            (ref.disp_fused_q8[i] > 0 && nk > 0) ||
            (ref.disp_fused_q8[i] < 0 && nk < 0)) exp_fsign++;
        {
            uint32_t mode = (i == 15u) ? 0u : ((i % 3u == 0u) ? 2u :
                            ((i % 3u == 1u) ? 4u : 6u));
            int32_t K_ch = 64 + (int32_t)i * 16;
            int32_t off = -250 + (int32_t)i * 33;
            int32_t fc = -40 + (int32_t)i * 9;
            int32_t lin = 1500 + (int32_t)i * 47;
            int32_t raw_n = test_raw_c0(mode, nk, 300u, (uint32_t)K_ch,
                                        128u, 2u, off);
            int32_t nn_raw = test_raw_c0(mode, ref.disp_fused_q8[i],
                                         300u, (uint32_t)K_ch, 128u, 2u, off);
            if (mode == 2u || mode == 4u || mode == 6u) {
                exp_raw_cnt++;
                exp_raw_err += (uint64_t)iabs32(nn_raw - raw_n);
                exp_final_cnt++;
                exp_final_err += (uint64_t)iabs32((nn_raw + fc - 9) -
                                                  (lin + fc - 9));
            }
        }
    }
    CHECK(st->total_h14_frames == 1ull && st->total_windows_eval == 16ull,
          "clean total_h14=%llu win=%llu",
          (unsigned long long)st->total_h14_frames,
          (unsigned long long)st->total_windows_eval);
    CHECK(st->clean_cnt == 16ull, "clean_cnt=%llu",
          (unsigned long long)st->clean_cnt);
    CHECK(st->single_err_sum == exp_single && st->fused_err_sum == exp_fused,
          "clean err single=%llu/%llu fused=%llu/%llu",
          (unsigned long long)st->single_err_sum,
          (unsigned long long)exp_single,
          (unsigned long long)st->fused_err_sum,
          (unsigned long long)exp_fused);
    CHECK(st->fused_lt_0p5 == exp_lt05 && st->fused_lt_1p0 == exp_lt10 &&
          st->fused_lt_2p0 == exp_lt20,
          "clean lt=%u/%u %u/%u %u/%u", st->fused_lt_0p5, exp_lt05,
          st->fused_lt_1p0, exp_lt10, st->fused_lt_2p0, exp_lt20);
    CHECK(st->single_sign_ok == exp_ssign && st->fused_sign_ok == exp_fsign,
          "sign single=%u/%u fused=%u/%u", st->single_sign_ok, exp_ssign,
          st->fused_sign_ok, exp_fsign);
    CHECK(st->raw_c0_cnt == exp_raw_cnt && st->raw_c0_err_sum == exp_raw_err,
          "raw_c0 cnt=%u/%u sum=%llu/%llu", st->raw_c0_cnt, exp_raw_cnt,
          (unsigned long long)st->raw_c0_err_sum,
          (unsigned long long)exp_raw_err);
    CHECK(st->final_cnt == exp_final_cnt && st->final_err_sum == exp_final_err,
          "final cnt=%u/%u sum=%llu/%llu", st->final_cnt, exp_final_cnt,
          (unsigned long long)st->final_err_sum,
          (unsigned long long)exp_final_err);
    CHECK(st->d3_total == 0u && st->bimodal_frames == 0u &&
          st->redbox_frames == 0u, "unexpected d3/bim/redbox");
    CHECK(st->ring_seq == 1u && st->ring_head == 1u && st->ring_count == 1u,
          "clean ring seq=%u head=%u cnt=%u", st->ring_seq, st->ring_head,
          st->ring_count);

    rec = ring_slot_ptr(img, 0u);
    CHECK(r32(rec, Z8P_NPD_FR_MAGIC) == Z8P_NPD_SHADOW_FRAME_MAGIC,
          "frame magic %08x", r32(rec, Z8P_NPD_FR_MAGIC));
    CHECK(r32(rec, Z8P_NPD_FR_SEQ) == 0u, "frame seq");
    CHECK(rec[Z8P_NPD_FR_N_WIN] == 16u &&
          rec[Z8P_NPD_FR_N_VALID_NIKON] == 16u &&
          rec[Z8P_NPD_FR_N_HIGHCONF_NN] == 16u &&
          rec[Z8P_NPD_FR_N_GATED_EMPTY] == 0u,
          "frame counts win=%u val=%u hc=%u gate=%u",
          rec[Z8P_NPD_FR_N_WIN], rec[Z8P_NPD_FR_N_VALID_NIKON],
          rec[Z8P_NPD_FR_N_HIGHCONF_NN], rec[Z8P_NPD_FR_N_GATED_EMPTY]);
    CHECK(r32(rec, Z8P_NPD_FR_K_LENS) == 300u &&
          r16(rec, Z8P_NPD_FR_COUNT) == 120u &&
          r16(rec, Z8P_NPD_FR_SHOOT_MODE) == 0x207u &&
          r16(rec, Z8P_NPD_FR_AF_SUBJ_MODE) == 2u &&
          r32(rec, Z8P_NPD_FR_FLAGS) == 0u,
          "frame summary header mismatch");
    CHECK(rs32(rec, Z8P_NPD_FR_NN_MED) == nd,
          "frame nn_med=%d want %d", rs32(rec, Z8P_NPD_FR_NN_MED), nd);
    for (i = 0u; i < 16u; i++) {
        const uint8_t *t = rec + Z8P_NPD_SHADOW_FRAME_SUMMARY +
                           i * Z8P_NPD_SHADOW_WIN_TUPLE_BYTES;
        uint32_t mode = (i == 15u) ? 0u : ((i % 3u == 0u) ? 2u :
                        ((i % 3u == 1u) ? 4u : 6u));
        int32_t nk = nd + deltas[i];
        int32_t exp_nk_q4 = (nk >= 0) ? (nk >> 4) :
                            -(((-nk) + 15) >> 4);
        int32_t exp_nn_q4 = (nd >= 0) ? (nd >> 4) :
                            -(((-nd) + 15) >> 4);
        CHECK(t[Z8P_NPD_WT_MODE_D] == ((mode << 4) | 0u) &&
              t[Z8P_NPD_WT_NN_QUAL] == ref.quality[i] &&
              t[Z8P_NPD_WT_NN_VALID] == ref.valid[i] &&
              t[Z8P_NPD_WT_FLAGS] == 0u &&
              rs16(t, Z8P_NPD_WT_NIKON_DISP_Q4) == exp_nk_q4 &&
              rs16(t, Z8P_NPD_WT_NN_FUSED_Q4) == exp_nn_q4,
              "tuple %u mode=%02x qual=%u/%u val=%u/%u flags=%u nk4=%d/%d nn4=%d/%d",
              i, t[Z8P_NPD_WT_MODE_D], t[Z8P_NPD_WT_NN_QUAL], ref.quality[i],
              t[Z8P_NPD_WT_NN_VALID], ref.valid[i], t[Z8P_NPD_WT_FLAGS],
              rs16(t, Z8P_NPD_WT_NIKON_DISP_Q4), exp_nk_q4,
              rs16(t, Z8P_NPD_WT_NN_FUSED_Q4), exp_nn_q4);
    }
    printf("NPD shadow clean accounting PASS\n");
}

/* ------------------------------------------------------------------ */
/* Test 2: D == 3 rescue, empty gate, red-box empty, partial n_win    */
/* ------------------------------------------------------------------ */
static void test_d3_gate_redbox(void)
{
    z8p_npd_shadow_state_t *st;
    z8_npd_frame_out_t ref;
    uint8_t *img;
    uint8_t *rec;
    int32_t nd;
    uint32_t i, k;

    /* ---- D == 3 nonempty highconf + empty gated + valid ref ---- */
    mock_reset(24000000ull);
    compute_same_curve_ref(g_good_L, g_good_R, &ref);
    nd = ref.disp_fused_q8[0];
    mock_setup_layout(g_good_L, g_good_R, nd, 0u);
    for (i = 0u; i < 16u; i++) {
        uint32_t kk = g_layout_k[i];
        uint8_t *r = rec_at(kk);
        if (i < 6u) {
            w32(r, 0x018u, 0u);
            w32(r, 0x3B4u, (uint32_t)nd);
            w32(r, 0x0C0u,
                (uint32_t)test_raw_c0(r32(r, 0x004u), nd, 300u,
                                      r32(r, 0x028u), 128u, 2u,
                                      rs32(r, 0x3ACu)));
        } else if (i < 14u) {
            w32(r, 0x018u, 3u);
        } else {
            w32(r, 0x018u, 3u);
            set_rec_curve(kk, NULL, NULL);
        }
    }
    st = z8p_npd_state();
    img = z8p_npd_staging();
    z8p_npd_on_grid_done(NPD_CTX_VA_T);
    CHECK(st->clean_cnt == 6ull, "d3 clean_cnt=%llu",
          (unsigned long long)st->clean_cnt);
    CHECK(st->d3_total == 10u && st->d3_empty_gated == 2u &&
          st->d3_nonempty == 8u, "d3 counts tot=%u empty=%u non=%u",
          st->d3_total, st->d3_empty_gated, st->d3_nonempty);
    CHECK(st->d3_nn_highconf == 8u && st->d3_nn_checked_with_ref == 8u &&
          st->d3_nn_agree_lt2px == 8u,
          "d3 nn hc=%u chk=%u agree=%u", st->d3_nn_highconf,
          st->d3_nn_checked_with_ref, st->d3_nn_agree_lt2px);
    CHECK(st->single_err_sum == 0ull && st->fused_err_sum == 0ull &&
          st->raw_c0_err_sum == 0ull, "d3 valid err nonzero");
    rec = ring_slot_ptr(img, 0u);
    CHECK(r32(rec, Z8P_NPD_FR_FLAGS) == 0u &&
          rec[Z8P_NPD_FR_N_VALID_NIKON] == 6u &&
          rec[Z8P_NPD_FR_N_HIGHCONF_NN] == 14u &&
          rec[Z8P_NPD_FR_N_GATED_EMPTY] == 2u,
          "d3 record flags=%u val=%u hc=%u gate=%u",
          r32(rec, Z8P_NPD_FR_FLAGS), rec[Z8P_NPD_FR_N_VALID_NIKON],
          rec[Z8P_NPD_FR_N_HIGHCONF_NN], rec[Z8P_NPD_FR_N_GATED_EMPTY]);

    /* ---- All-red-box rescued (all D3, nonempty, highconf consistent) ---- */
    mock_reset(24000000ull);
    mock_setup_layout(g_good_L, g_good_R, nd, 3u);
    st = z8p_npd_state();
    img = z8p_npd_staging();
    z8p_npd_on_grid_done(NPD_CTX_VA_T);
    CHECK(st->redbox_frames == 1u && st->redbox_frames_nonempty == 1u &&
          st->redbox_frames_nn_rescued == 1u,
          "redbox frames=%u nonempty=%u rescued=%u",
          st->redbox_frames, st->redbox_frames_nonempty,
          st->redbox_frames_nn_rescued);
    CHECK(st->redbox_frames == 1u && st->d3_total == 16u &&
          st->d3_nn_highconf == 16u && st->d3_nn_checked_with_ref == 0u,
          "redbox d3 tot=%u hc=%u chk=%u", st->d3_total,
          st->d3_nn_highconf, st->d3_nn_checked_with_ref);
    rec = ring_slot_ptr(img, 0u);
    CHECK((r32(rec, Z8P_NPD_FR_FLAGS) & Z8P_NPD_FR_FLAG_REDBOX) != 0u &&
          rec[Z8P_NPD_FR_N_VALID_NIKON] == 0u &&
          rec[Z8P_NPD_FR_N_HIGHCONF_NN] == 16u,
          "redbox record flags=%08x val=%u hc=%u",
          r32(rec, Z8P_NPD_FR_FLAGS), rec[Z8P_NPD_FR_N_VALID_NIKON],
          rec[Z8P_NPD_FR_N_HIGHCONF_NN]);

    /* ---- All-red-box empty curves: all gated, not nonempty/rescued ---- */
    mock_reset(24000000ull);
    mock_setup_layout(NULL, NULL, 0, 3u);
    st = z8p_npd_state();
    img = z8p_npd_staging();
    z8p_npd_on_grid_done(NPD_CTX_VA_T);
    CHECK(st->redbox_frames == 1u && st->redbox_frames_nonempty == 0u &&
          st->redbox_frames_nn_rescued == 0u,
          "empty redbox frames=%u nonempty=%u rescued=%u",
          st->redbox_frames, st->redbox_frames_nonempty,
          st->redbox_frames_nn_rescued);
    CHECK(st->d3_total == 16u && st->d3_empty_gated == 16u &&
          st->d3_nonempty == 0u && st->d3_nn_highconf == 0u,
          "empty redbox d3 tot=%u empty=%u non=%u hc=%u",
          st->d3_total, st->d3_empty_gated, st->d3_nonempty,
          st->d3_nn_highconf);
    rec = ring_slot_ptr(img, 0u);
    CHECK(rec[Z8P_NPD_FR_N_GATED_EMPTY] == 16u &&
          rec[Z8P_NPD_FR_N_HIGHCONF_NN] == 0u,
          "empty redbox record gated=%u hc=%u",
          rec[Z8P_NPD_FR_N_GATED_EMPTY], rec[Z8P_NPD_FR_N_HIGHCONF_NN]);
    for (k = 0u; k < 16u; k++) {
        const uint8_t *t = rec + Z8P_NPD_SHADOW_FRAME_SUMMARY +
                           k * Z8P_NPD_SHADOW_WIN_TUPLE_BYTES;
        CHECK((t[Z8P_NPD_WT_FLAGS] & Z8P_NPD_WT_FLAG_GATED) != 0u &&
              rs16(t, Z8P_NPD_WT_NIKON_DISP_Q4) ==
                  Z8P_NPD_WT_INVALID_DISP_S16 &&
              rs16(t, Z8P_NPD_WT_NN_FUSED_Q4) == 0,
              "gated tuple %u flags=%u", k, t[Z8P_NPD_WT_FLAGS]);
    }

    /* ---- Partial n_win = 3: unused 13 windows zeroed + auto-gated ---- */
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
            mock_grid_e(gr, 0x3000u + gr);
            mock_rec(i, uc[i], ur[i], 2u, 0u, 64, nd, -20,
                     1000, 10, 700,
                     (i < 2u) ? g_good_L : NULL,
                     (i < 2u) ? g_good_R : NULL);
        }
    }
    st = z8p_npd_state();
    img = z8p_npd_staging();
    z8p_npd_on_grid_done(NPD_CTX_VA_T);
    CHECK(st->total_windows_eval == 3ull && st->clean_cnt == 3ull,
          "partial win=%llu clean=%llu",
          (unsigned long long)st->total_windows_eval,
          (unsigned long long)st->clean_cnt);
    rec = ring_slot_ptr(img, 0u);
    CHECK(rec[Z8P_NPD_FR_N_WIN] == 3u &&
          rec[Z8P_NPD_FR_N_VALID_NIKON] == 3u &&
          rec[Z8P_NPD_FR_N_HIGHCONF_NN] == 2u &&
          rec[Z8P_NPD_FR_N_GATED_EMPTY] == 14u,
          "partial counts win=%u val=%u hc=%u gate=%u",
          rec[Z8P_NPD_FR_N_WIN], rec[Z8P_NPD_FR_N_VALID_NIKON],
          rec[Z8P_NPD_FR_N_HIGHCONF_NN], rec[Z8P_NPD_FR_N_GATED_EMPTY]);
    for (i = 3u; i < 16u; i++) {
        const uint8_t *t = rec + Z8P_NPD_SHADOW_FRAME_SUMMARY +
                           i * Z8P_NPD_SHADOW_WIN_TUPLE_BYTES;
        CHECK(t[Z8P_NPD_WT_MODE_D] == 0u && t[Z8P_NPD_WT_NN_QUAL] == 0u &&
              t[Z8P_NPD_WT_NN_VALID] == 0u &&
              t[Z8P_NPD_WT_FLAGS] == Z8P_NPD_WT_FLAG_GATED &&
              rs16(t, Z8P_NPD_WT_NIKON_DISP_Q4) ==
                  Z8P_NPD_WT_INVALID_DISP_S16 &&
              rs16(t, Z8P_NPD_WT_NN_FUSED_Q4) == 0,
              "unused tuple %u not gated/zero", i);
    }
    printf("NPD shadow D3-rescue / empty-gate / redbox / partial-win PASS\n");
}

/* ------------------------------------------------------------------ */
/* Test 3: bimodal detection + immediate ring flag                    */
/* ------------------------------------------------------------------ */
static void test_bimodal(void)
{
    z8p_npd_shadow_state_t *st;
    z8_npd_frame_out_t ref;
    uint8_t *img;
    uint8_t *rec;
    int32_t nd;
    uint32_t i;

    mock_reset(24000000ull);
    compute_same_curve_ref(g_good_L, g_good_R, &ref);
    nd = ref.disp_fused_q8[0];
    mock_setup_layout(g_good_L, g_good_R, 0, 0u);
    for (i = 0u; i < 16u; i++) {
        uint32_t kk = g_layout_k[i];
        int32_t nk = (i < 8u) ? -1000 : 1000;
        uint8_t *r = rec_at(kk);
        w32(r, 0x004u, 2u);
        w32(r, 0x018u, 0u);
        w32(r, 0x3B4u, (uint32_t)nk);
        w32(r, 0x3ACu, (uint32_t)0);
        w32(r, 0x0C0u, (uint32_t)test_raw_c0(2u, nk, 300u,
                                             r32(r, 0x028u), 128u, 2u, 0));
    }
    st = z8p_npd_state();
    img = z8p_npd_staging();
    z8p_npd_on_grid_done(NPD_CTX_VA_T);
    CHECK(st->bimodal_frames == 1u && st->bimodal_windows == 16u &&
          st->bimodal_nn_tighter_spread == 1u,
          "bimodal frames=%u windows=%u tighter=%u", st->bimodal_frames,
          st->bimodal_windows, st->bimodal_nn_tighter_spread);
    rec = ring_slot_ptr(img, 0u);
    CHECK((r32(rec, Z8P_NPD_FR_FLAGS) & Z8P_NPD_FR_FLAG_BIMODAL) != 0u &&
          r16(rec, Z8P_NPD_FR_NIKON_SPREAD) == 2000u &&
          r16(rec, Z8P_NPD_FR_NN_SPREAD) == 0u &&
          rs32(rec, Z8P_NPD_FR_NIKON_MED) == 1000 &&
          rs32(rec, Z8P_NPD_FR_NN_MED) == nd,
          "bimodal rec flags=%08x spreads=%u/%u med=%d/%d",
          r32(rec, Z8P_NPD_FR_FLAGS), (unsigned)r16(rec, Z8P_NPD_FR_NIKON_SPREAD),
          (unsigned)r16(rec, Z8P_NPD_FR_NN_SPREAD), rs32(rec, Z8P_NPD_FR_NIKON_MED),
          rs32(rec, Z8P_NPD_FR_NN_MED));
    printf("NPD shadow bimodal detection PASS\n");
}

/* ------------------------------------------------------------------ */
/* Test 4: 24 MHz timing, H20/idle/halfpress bins & mode sums         */
/* ------------------------------------------------------------------ */
static void test_timing_h20(void)
{
    z8p_npd_shadow_state_t *st;
    uint64_t t0 = 500000000ull;

    mock_reset(24000000ull);
    mock_setup_layout(g_good_L, g_good_R, 0, 0u);
    st = z8p_npd_state();
    z8p_test_auto_tick = 1;
    z8p_test_auto_step = 1200ull; /* 50 us/read -> infer 50, hook 150 */
    z8p_test_cv = t0;
    z8p_np2k_live()->hz60.shoot_mode_last = 0x207u; /* idle */
    z8p_npd_on_grid_done(NPD_CTX_VA_T);
    /* frame 1: idle infer 50us hook 150us, no period yet */
    CHECK(st->mode[0].count == 1ull && st->mode[0].infer_us_sum == 50ull &&
          st->mode[0].hook_us_sum == 150ull &&
          st->mode[0].infer_min_us == 50u &&
          st->mode[0].infer_max_us == 50u &&
          st->infer_us_hist[0] == 1u &&
          st->total_hook_ticks_sum == 3ull * 1200ull,
          "timing frame1 idle count=%llu isum=%llu hsum=%llu hist0=%u",
          (unsigned long long)st->mode[0].count,
          (unsigned long long)st->mode[0].infer_us_sum,
          (unsigned long long)st->mode[0].hook_us_sum,
          st->infer_us_hist[0]);

    /* frame 2: halfpress 200us infer / 600us hook; AF period 4*1200/24=200us */
    z8p_test_auto_step = 4800ull;
    z8p_np2k_live()->hz60.shoot_mode_last = 0x20Au;
    z8p_npd_on_grid_done(NPD_CTX_VA_T);
    CHECK(st->mode[1].count == 1ull && st->mode[1].infer_us_sum == 200ull &&
          st->mode[1].hook_us_sum == 600ull &&
          st->infer_us_hist[2] == 1u &&
          st->af_period_us_hist[0] == 1u,
          "timing frame2 half count=%llu isum=%llu af0=%u",
          (unsigned long long)st->mode[1].count,
          (unsigned long long)st->mode[1].infer_us_sum,
          st->af_period_us_hist[0]);

    /* frame 3: H20 burst 1500us infer / 4500us hook; period 800us */
    z8p_test_auto_step = 36000ull;
    z8p_np2k_live()->hz60.shoot_mode_last = 0x20Du;
    z8p_npd_on_grid_done(NPD_CTX_VA_T);
    CHECK(st->mode[2].count == 1ull &&
          st->mode[2].infer_us_sum == 1500ull &&
          st->mode[2].hook_us_sum == 4500ull &&
          st->mode[2].infer_min_us == 1500u &&
          st->mode[2].hook_max_us == 4500u &&
          st->infer_us_hist[15] == 1u &&
          st->af_period_us_hist[0] == 2u,
          "timing frame3 h20 count=%llu isum=%llu hsum=%llu hist15=%u af0=%u",
          (unsigned long long)st->mode[2].count,
          (unsigned long long)st->mode[2].infer_us_sum,
          (unsigned long long)st->mode[2].hook_us_sum,
          st->infer_us_hist[15], st->af_period_us_hist[0]);

    /* frame 4: H20 2500us infer; then frame 5 sees period 4*36000/24=6000us
     * (which lands in bin 1? 4*36000=144000 ticks/24=6000us -> 6-9ms bin 2)
     * Wait frame4 period uses frame3 step=36000 -> period 6000us -> bin2. */
    z8p_test_auto_step = 60000ull;
    z8p_npd_on_grid_done(NPD_CTX_VA_T);
    CHECK(st->mode[2].count == 2ull &&
          st->mode[2].infer_us_sum == 4000ull &&
          st->mode[2].hook_us_sum == 12000ull &&
          st->af_period_us_hist[2] == 1u,
          "timing frame4 h20 count=%llu isum=%llu af2=%u",
          (unsigned long long)st->mode[2].count,
          (unsigned long long)st->mode[2].infer_us_sum,
          st->af_period_us_hist[2]);
    /* frame 5: period from frame4 step=60000 -> 10000us -> bin3 */
    z8p_test_auto_step = 12000ull; /* 500us infer */
    z8p_npd_on_grid_done(NPD_CTX_VA_T);
    CHECK(st->af_period_us_hist[3] == 1u && st->infer_min_us == 50u &&
          st->infer_max_us == 2500u && st->hook_min_us == 150u &&
          st->hook_max_us == 7500u,
          "timing frame5 af3=%u min/max=%u/%u hook=%u/%u",
          st->af_period_us_hist[3], st->infer_min_us, st->infer_max_us,
          st->hook_min_us, st->hook_max_us);
    CHECK(st->infer_us_hist[0] + st->infer_us_hist[1] +
          st->infer_us_hist[2] + st->infer_us_hist[3] +
          st->infer_us_hist[4] + st->infer_us_hist[5] +
          st->infer_us_hist[6] + st->infer_us_hist[7] +
          st->infer_us_hist[8] + st->infer_us_hist[9] +
          st->infer_us_hist[10] + st->infer_us_hist[11] +
          st->infer_us_hist[12] + st->infer_us_hist[13] +
          st->infer_us_hist[14] + st->infer_us_hist[15] == 5u,
          "timing hist total != 5");
    CHECK(st->af_period_us_hist[9] == 0u &&
          st->af_period_us_hist[15] == 0u, "af extra bins nonzero");
    printf("NPD shadow timing/H20/idle/halfpress PASS\n");
}

/* ------------------------------------------------------------------ */
/* Test 5: ring pacing, CPU1 flush, CRC/layout, retry, flag, 30 cap   */
/* ------------------------------------------------------------------ */
static void check_header_matches_state(const uint8_t *file,
                                       const z8p_npd_shadow_state_t *st,
                                       uint32_t writes_next)
{
    uint32_t i;
    uint64_t total = st->total_h14_frames;
    CHECK(r32(file, Z8P_NPD_H_MAGIC) == Z8P_NPD_SHADOW_MAGIC &&
          r32(file, Z8P_NPD_H_VERSION) == Z8P_NPD_SHADOW_VERSION &&
          r32(file, Z8P_NPD_H_WRITES) == writes_next &&
          r32(file, Z8P_NPD_H_CNTFRQ) == 24000000u,
          "hdr magic/ver/writes=%08x/%u/%u cntfrq=%u",
          r32(file, Z8P_NPD_H_MAGIC), r32(file, Z8P_NPD_H_VERSION),
          r32(file, Z8P_NPD_H_WRITES), r32(file, Z8P_NPD_H_CNTFRQ));
    CHECK(r64(file, Z8P_NPD_H_FIRST_TS) == st->first_ts &&
          r64(file, Z8P_NPD_H_LAST_TS) == st->last_ts &&
          r64(file, Z8P_NPD_H_TOTAL_H14) == st->total_h14_frames &&
          r64(file, Z8P_NPD_H_TOTAL_WINDOWS) == st->total_windows_eval &&
          r64(file, Z8P_NPD_H_INFER_TICKS_SUM) == st->infer_ticks_sum &&
          r64(file, Z8P_NPD_H_HOOK_TICKS_SUM) == st->total_hook_ticks_sum,
          "hdr ts/totals mismatch");
    CHECK(r64(file, Z8P_NPD_H_CLEAN_CNT) == st->clean_cnt &&
          r64(file, Z8P_NPD_H_SINGLE_ERR_SUM) == st->single_err_sum &&
          r64(file, Z8P_NPD_H_FUSED_ERR_SUM) == st->fused_err_sum &&
          r64(file, Z8P_NPD_H_RAW_C0_ERR_SUM) == st->raw_c0_err_sum &&
          r32(file, Z8P_NPD_H_RAW_C0_CNT) == st->raw_c0_cnt &&
          r64(file, Z8P_NPD_H_FINAL_ERR_SUM) == st->final_err_sum &&
          r32(file, Z8P_NPD_H_FINAL_CNT) == st->final_cnt,
          "hdr clean mismatch");
    CHECK(r32(file, Z8P_NPD_H_D3_TOTAL) == st->d3_total &&
          r32(file, Z8P_NPD_H_D3_EMPTY_GATED) == st->d3_empty_gated &&
          r32(file, Z8P_NPD_H_D3_NONEMPTY) == st->d3_nonempty &&
          r32(file, Z8P_NPD_H_D3_NN_HIGHCONF) == st->d3_nn_highconf &&
          r32(file, Z8P_NPD_H_D3_NN_AGREE_LT2PX) == st->d3_nn_agree_lt2px &&
          r32(file, Z8P_NPD_H_D3_CHECKED_WITH_REF) ==
              st->d3_nn_checked_with_ref,
          "hdr d3 mismatch");
    CHECK(r32(file, Z8P_NPD_H_BIMODAL_FRAMES) == st->bimodal_frames &&
          r32(file, Z8P_NPD_H_BIMODAL_WINDOWS) == st->bimodal_windows &&
          r32(file, Z8P_NPD_H_BIMODAL_TIGHTER) ==
              st->bimodal_nn_tighter_spread &&
          r32(file, Z8P_NPD_H_REDBOX_FRAMES) == st->redbox_frames &&
          r32(file, Z8P_NPD_H_REDBOX_NONEMPTY) ==
              st->redbox_frames_nonempty &&
          r32(file, Z8P_NPD_H_REDBOX_RESCUED) ==
              st->redbox_frames_nn_rescued,
          "hdr bimodal/redbox mismatch");
    CHECK(r32(file, Z8P_NPD_H_RING_HEAD) == st->ring_head &&
          r32(file, Z8P_NPD_H_RING_COUNT) == st->ring_count &&
          r32(file, Z8P_NPD_H_RING_SEQ) == st->ring_seq &&
          r64(file, Z8P_NPD_H_NORM_TICKS_SUM) == st->norm_ticks_sum,
          "hdr ring/norm mismatch head=%u/%u cnt=%u/%u seq=%u/%u",
          r32(file, Z8P_NPD_H_RING_HEAD), st->ring_head,
          r32(file, Z8P_NPD_H_RING_COUNT), st->ring_count,
          r32(file, Z8P_NPD_H_RING_SEQ), st->ring_seq);
    for (i = 0u; i < 16u; i++) {
        if (r32(file, Z8P_NPD_H_INFER_HIST + 4u * i) !=
                st->infer_us_hist[i] ||
            r32(file, Z8P_NPD_H_AF_HIST + 4u * i) !=
                st->af_period_us_hist[i]) {
            CHECK(0, "hdr hist[%u] mismatch", i);
            break;
        }
    }
    for (i = 0u; i < 3u; i++) {
        uint32_t base = Z8P_NPD_H_MODE_BASE + i * Z8P_NPD_H_MODE_STRIDE;
        CHECK(r64(file, base + Z8P_NPD_H_M_COUNT) == st->mode[i].count &&
              r64(file, base + Z8P_NPD_H_M_INFER_TICKS) ==
                  st->mode[i].infer_ticks_sum &&
              r64(file, base + Z8P_NPD_H_M_HOOK_TICKS) ==
                  st->mode[i].hook_ticks_sum &&
              r64(file, base + Z8P_NPD_H_M_INFER_US_SUM) ==
                  st->mode[i].infer_us_sum &&
              r64(file, base + Z8P_NPD_H_M_HOOK_US_SUM) ==
                  st->mode[i].hook_us_sum,
              "hdr mode %u mismatch", i);
    }
    CHECK(r32(file, Z8P_NPD_H_ACTIVE_ENABLED) == (uint32_t)Z8P_NPD_ACTIVE_ENABLED &&
          r32(file, Z8P_NPD_H_ACTIVE_FRAMES) == st->active_frames_written &&
          r32(file, Z8P_NPD_H_ACTIVE_CLEAN_WINS) == st->active_clean_wins &&
          r32(file, Z8P_NPD_H_ACTIVE_D3_WINS) == st->active_d3_rescued_wins &&
          r32(file, Z8P_NPD_H_ACTIVE_REDBOX_FRAMES) == st->active_redbox_frames &&
          r32(file, Z8P_NPD_H_ACTIVE_REDBOX_WINS) == st->active_redbox_wins &&
          r32(file, Z8P_NPD_H_ACTIVE_DEADBAND_KEPT) == st->active_deadband_kept &&
          r32(file, Z8P_NPD_H_ACTIVE_CLAMPED_SKIP) == st->active_clamped_skip,
          "hdr active counters mismatch");
    CHECK(r32(file, Z8P_NPD_H_LENS_PROFILE_ID) == st->lens_profile_id &&
          r32(file, Z8P_NPD_H_LENS_F_NUM_Q8) == st->lens_f_num_q8 &&
          r32(file, Z8P_NPD_H_LENS_MOUNT_PROP) == st->lens_mount_prop &&
          rs32(file, Z8P_NPD_H_LENS_DISP_BIAS_Q8) == st->lens_disp_bias_q8 &&
          r32(file, Z8P_NPD_H_ACTIVE_SPARSE_REDBOX) ==
              st->active_sparse_redbox_frames &&
          r32(file, Z8P_NPD_H_LENS_DETECT_FLAGS) == st->lens_detect_flags &&
          memcmp(file + Z8P_NPD_H_LENS_MAKE, st->lens_make, 8u) == 0 &&
          memcmp(file + Z8P_NPD_H_LENS_MODEL, st->lens_model, 48u) == 0,
          "hdr v3 lens telemetry mismatch");
    CHECK(r32(file, Z8P_NPD_H_LL_LEAD_FRAMES) == st->ll_lead_frames &&
          r32(file, Z8P_NPD_H_LL_BRAKE_FRAMES) == st->ll_brake_frames &&
          r32(file, Z8P_NPD_H_LL_DAMP_FRAMES) == st->ll_damp_frames &&
          r32(file, Z8P_NPD_H_ACTIVE_TIERBC_REDBOX) ==
              st->active_tierbc_redbox_frames,
          "hdr v4 leadlag/tierbc telemetry mismatch");
    CHECK(r32(file, Z8P_NPD_H_S1_F_OPEN_Q8) == st->s1_f_open_q8,
          "hdr s1 f_open mismatch");
    CHECK(r32(file, Z8P_NPD_H_P23_MAGIC) == Z8_NPD_PRIOR_MAGIC &&
          r32(file, Z8P_NPD_H_P23_EYE_GUIDED) == st->npd_eye_guided_frames &&
          r32(file, Z8P_NPD_H_P23_TEMP_PRIOR) == st->npd_temp_prior_frames &&
          r32(file, Z8P_NPD_H_P23_TEMP_RESET) == st->npd_temp_reset_frames,
          "hdr p23 telemetry mismatch");
    for (i = 0x340u; i < 0x368u; i += 4u) {
        if (r32(file, i) != 0u) {
            CHECK(0, "hdr reserved word %#x non-zero", i);
            break;
        }
    }
    for (i = 0x3B8u; i < 0x400u; i += 4u) {
        if (r32(file, i) != 0u) {
            CHECK(0, "hdr reserved word %#x non-zero", i);
            break;
        }
    }
    CHECK(r32(file, Z8P_NPD_H_TD3_MAGIC) == Z8P_NPD_TD3_MAGIC &&
          r32(file, Z8P_NPD_H_TD3_SAMPLES) == st->td3_samples &&
          r32(file, Z8P_NPD_H_TD3_D0_MODE_MASK) == st->td3_d0_mode_mask &&
          r32(file, Z8P_NPD_H_TD3_CFG_MODE_MASK) == st->td3_cfg_mode_mask &&
          r32(file, Z8P_NPD_H_TD3_AREA_SEL_MASK) == st->td3_area_sel_mask &&
          r32(file, Z8P_NPD_H_TD3_IDLE_ACT_HITS) == st->td3_idle_act_hits &&
          r32(file, Z8P_NPD_H_TD3_IDLE_MODES) == st->td3_idle_modes &&
          r32(file, Z8P_NPD_H_TD3_IDLE_D0_WH) == st->td3_idle_d0_wh &&
          r32(file, Z8P_NPD_H_TD3_IDLE_D0_CXY) == st->td3_idle_d0_cxy &&
          r32(file, Z8P_NPD_H_TD3_IDLE_CFG_XY1) == st->td3_idle_cfg_xy1 &&
          r32(file, Z8P_NPD_H_TD3_IDLE_CFG_XY2) == st->td3_idle_cfg_xy2 &&
          r32(file, Z8P_NPD_H_TD3_ACT_MODES) == st->td3_act_modes &&
          r32(file, Z8P_NPD_H_TD3_ACT_D0_WH) == st->td3_act_d0_wh &&
          r32(file, Z8P_NPD_H_TD3_ACT_D0_CXY) == st->td3_act_d0_cxy &&
          r32(file, Z8P_NPD_H_TD3_ACT_CFG_XY1) == st->td3_act_cfg_xy1 &&
          r32(file, Z8P_NPD_H_TD3_ACT_CFG_XY2) == st->td3_act_cfg_xy2 &&
          r32(file, Z8P_NPD_H_TD3_ACT_CX_MM) == st->td3_act_cx_mm &&
          r32(file, Z8P_NPD_H_TD3_ACT_CY_MM) == st->td3_act_cy_mm &&
          r32(file, Z8P_NPD_H_TD3_IDLE_CX_MM) == st->td3_idle_cx_mm &&
          r32(file, Z8P_NPD_H_TD3_IDLE_CY_MM) == st->td3_idle_cy_mm,
          "hdr td3 telemetry mismatch");
    if (total == 0ull) {
        CHECK(r32(file, Z8P_NPD_H_INFER_MIN_US) == 0u,
              "hdr empty min");
    }
}

static void test_ring_flush_layout(void)
{
    z8p_npd_shadow_state_t *st;
    uint8_t *img;
    uint8_t *rec;
    char path[1200];
    FILE *fh;
    uint8_t *file;
    long fsize;
    uint64_t t0 = 1000000000ull;
    uint32_t i;
    uint32_t calls_before;

    mock_reset(24000000ull);
    mock_setup_layout(g_good_L, g_good_R, 0, 0u);
    st = z8p_npd_state();
    img = z8p_npd_staging();
    z8p_test_auto_tick = 0;
    z8p_test_cv = t0;
    z8p_np2k_live()->hz60.shoot_mode_last = 0x207u;

    /* f1 normal -> appended (first) */
    z8p_npd_on_grid_done(NPD_CTX_VA_T);
    CHECK(st->ring_seq == 1u && st->ring_head == 1u &&
          st->ring_count == 1u, "ring f1 seq=%u head=%u cnt=%u",
          st->ring_seq, st->ring_head, st->ring_count);
    /* f2 normal same timestamp -> pacing skips */
    z8p_npd_on_grid_done(NPD_CTX_VA_T);
    CHECK(st->ring_seq == 1u, "ring f2 not paced seq=%u", st->ring_seq);
    /* f3 >=100 ms -> appended */
    z8p_test_cv = t0 + 2400000ull;
    z8p_npd_on_grid_done(NPD_CTX_VA_T);
    CHECK(st->ring_seq == 2u && st->ring_head == 2u, "ring f3 seq=%u",
          st->ring_seq);
    /* f4 bimodal immediate */
    for (i = 0u; i < 16u; i++) {
        uint32_t kk = g_layout_k[i];
        w32(rec_at(kk), 0x3B4u, (i < 8u) ? (uint32_t)-1000 :
            (uint32_t)1000);
    }
    z8p_npd_on_grid_done(NPD_CTX_VA_T);
    CHECK(st->ring_seq == 3u && st->bimodal_frames == 1u &&
          st->ring_head == 3u, "ring f4 seq=%u bim=%u", st->ring_seq,
          st->bimodal_frames);
    /* f5 all red-box immediate */
    for (i = 0u; i < 16u; i++) w32(rec_at(g_layout_k[i]), 0x018u, 3u);
    z8p_npd_on_grid_done(NPD_CTX_VA_T);
    CHECK(st->ring_seq == 4u && st->redbox_frames == 1u &&
          st->ring_head == 4u, "ring f5 seq=%u red=%u", st->ring_seq,
          st->redbox_frames);
    /* restore valid state and make f6 H20 immediate */
    for (i = 0u; i < 16u; i++) {
        w32(rec_at(g_layout_k[i]), 0x018u, 0u);
        w32(rec_at(g_layout_k[i]), 0x3B4u, 0u);
    }
    z8p_np2k_live()->hz60.shoot_mode_last = 0x20Du;
    z8p_npd_on_grid_done(NPD_CTX_VA_T);
    CHECK(st->ring_seq == 5u && st->ring_head == 5u &&
          st->ring_count == 5u, "ring f6 seq=%u head=%u cnt=%u",
          st->ring_seq, st->ring_head, st->ring_count);
    /* f7/f8 normal same cv -> skipped; total reaches 8 */
    z8p_np2k_live()->hz60.shoot_mode_last = 0x207u;
    z8p_npd_on_grid_done(NPD_CTX_VA_T);
    z8p_npd_on_grid_done(NPD_CTX_VA_T);
    CHECK(st->ring_seq == 5u && st->total_h14_frames == 8ull &&
          st->total_windows_eval == 128ull,
          "ring f8 seq=%u total=%llu win=%llu", st->ring_seq,
          (unsigned long long)st->total_h14_frames,
          (unsigned long long)st->total_windows_eval);

    /* ring records: seq 0..4 flags */
    for (i = 0u; i < 5u; i++) {
        rec = ring_slot_ptr(img, i);
        CHECK(r32(rec, Z8P_NPD_FR_MAGIC) == Z8P_NPD_SHADOW_FRAME_MAGIC &&
              r32(rec, Z8P_NPD_FR_SEQ) == i,
              "ring slot %u magic/seq", i);
    }
    rec = ring_slot_ptr(img, 2u);
    CHECK((r32(rec, Z8P_NPD_FR_FLAGS) & Z8P_NPD_FR_FLAG_BIMODAL) != 0u,
          "ring slot2 flags=%08x", r32(rec, Z8P_NPD_FR_FLAGS));
    rec = ring_slot_ptr(img, 3u);
    CHECK((r32(rec, Z8P_NPD_FR_FLAGS) & Z8P_NPD_FR_FLAG_REDBOX) != 0u,
          "ring slot3 flags=%08x", r32(rec, Z8P_NPD_FR_FLAGS));
    rec = ring_slot_ptr(img, 4u);
    CHECK((r32(rec, Z8P_NPD_FR_FLAGS) & Z8P_NPD_FR_FLAG_H20_BURST) != 0u &&
          r16(rec, Z8P_NPD_FR_SHOOT_MODE) == 0x20Du,
          "ring slot4 flags=%08x mode=%04x", r32(rec, Z8P_NPD_FR_FLAGS),
          r16(rec, Z8P_NPD_FR_SHOOT_MODE));
    for (i = 5u; i < 8u; i++) {
        rec = ring_slot_ptr(img, i);
        CHECK(r32(rec, Z8P_NPD_FR_MAGIC) == 0u, "unused ring slot %u nonzero",
              i);
    }

    /* Before first emit: no file */
    snprintf(path, sizeof(path), "%s/Z8NPDSHD.BIN", g_outdir);
    remove(path);
    z8p_test_cv = st->first_ts + 96000000ull - 1ull; /* <4 s */
    z8p_npd_poll(g_c);
    CHECK(st->writes == 0u, "early poll emitted writes=%u", st->writes);
    fh = fopen(path, "rb");
    CHECK(fh == NULL, "early Z8NPDSHD.BIN exists");
    if (fh != NULL) fclose(fh);

    /* Exact 4 s -> emit writes=1 */
    z8p_test_cv = st->first_ts + 96000000ull;
    z8p_npd_poll(g_c);
    CHECK(st->writes == 1u && st->last_flush_ts == z8p_test_cv,
          "first flush writes=%u last=%llu", st->writes,
          (unsigned long long)st->last_flush_ts);
    fh = fopen(path, "rb");
    CHECK(fh != NULL, "missing Z8NPDSHD.BIN");
    if (fh != NULL) {
        fseek(fh, 0, SEEK_END);
        fsize = ftell(fh);
        rewind(fh);
        CHECK(fsize == (long)Z8P_NPD_SHADOW_FILE_BYTES,
              "file size %ld != %u", fsize, Z8P_NPD_SHADOW_FILE_BYTES);
        file = (uint8_t *)malloc(Z8P_NPD_SHADOW_FILE_BYTES);
        CHECK(file != NULL, "malloc file");
        if (file != NULL) {
            CHECK(fread(file, 1, Z8P_NPD_SHADOW_FILE_BYTES, fh) ==
                  Z8P_NPD_SHADOW_FILE_BYTES, "short read");
            CHECK(memcmp(file + Z8P_NPD_SHADOW_FOOTER_OFF, "END5", 4) == 0,
                  "footer magic");
            CHECK(r32(file, Z8P_NPD_SHADOW_CRC_OFF) ==
                  z8p_crc32(file, Z8P_NPD_SHADOW_CRC_LEN),
                  "CRC32 %08x != %08x", r32(file, Z8P_NPD_SHADOW_CRC_OFF),
                  z8p_crc32(file, Z8P_NPD_SHADOW_CRC_LEN));
            CHECK(z8p_crc32(file, Z8P_NPD_SHADOW_CRC_LEN) ==
                  r32(file, Z8P_NPD_SHADOW_CRC_OFF), "crc self");
            check_header_matches_state(file, st, 1u);
            /* file records match image ring */
            for (i = 0u; i < 5u; i++) {
                CHECK(memcmp(file + Z8P_NPD_SHADOW_RING_OFF +
                             (uint64_t)i * Z8P_NPD_SHADOW_FRAME_BYTES,
                             ring_slot_ptr(img, i),
                             Z8P_NPD_SHADOW_FRAME_BYTES) == 0,
                      "ring slot %u differs in emitted file", i);
            }
            free(file);
        }
        fclose(fh);
    }

    /* Card-not-ready retry: no writes increment, then retry succeeds */
    g_fail_create = 1;
    g_card_fs_calls = 0u;
    z8p_test_cv += 96000000ull;
    z8p_npd_poll(g_c);
    CHECK(st->writes == 1u && g_card_fs_calls > 0u,
          "retry fail writes=%u calls=%u", st->writes, g_card_fs_calls);
    g_fail_create = 0;
    calls_before = g_card_fs_calls;
    z8p_npd_poll(g_c);
    CHECK(st->writes == 2u && g_card_fs_calls > calls_before,
          "retry ok writes=%u calls=%u", st->writes, g_card_fs_calls);
    fh = fopen(path, "rb");
    CHECK(fh != NULL, "missing file after retry");
    if (fh != NULL) {
        file = (uint8_t *)malloc(Z8P_NPD_SHADOW_FILE_BYTES);
        if (file != NULL) {
            CHECK(fread(file, 1, Z8P_NPD_SHADOW_FILE_BYTES, fh) ==
                  Z8P_NPD_SHADOW_FILE_BYTES, "short read retry");
            check_header_matches_state(file, st, 2u);
            free(file);
        }
        fclose(fh);
    }

    /* flushing flag: CPU0 still scores but skips ring append (no block) */
    st->flushing = 1u;
    z8p_npd_on_grid_done(NPD_CTX_VA_T);
    CHECK(st->total_h14_frames == 9ull && st->ring_seq == 5u &&
          st->dropped_flushing >= 1u,
          "flushing skip total=%llu ring=%u drop=%u",
          (unsigned long long)st->total_h14_frames, st->ring_seq,
          st->dropped_flushing);
    st->flushing = 0u;

    /* Up to 30 refreshes cap */
    while (st->writes < Z8P_NPD_SHADOW_MAX_WRITES) {
        z8p_test_cv += 96000000ull;
        z8p_npd_poll(g_c);
        CHECK(st->writes <= Z8P_NPD_SHADOW_MAX_WRITES,
              "writes exceeded cap %u", st->writes);
    }
    CHECK(st->writes == Z8P_NPD_SHADOW_MAX_WRITES,
          "cap writes=%u", st->writes);
    calls_before = g_card_fs_calls;
    z8p_test_cv += 96000000ull;
    z8p_npd_poll(g_c);
    CHECK(st->writes == Z8P_NPD_SHADOW_MAX_WRITES &&
          g_card_fs_calls == calls_before,
          "post-cap poll wrote calls=%u->%u", calls_before,
          g_card_fs_calls);
    fh = fopen(path, "rb");
    CHECK(fh != NULL, "missing final file");
    if (fh != NULL) {
        file = (uint8_t *)malloc(Z8P_NPD_SHADOW_FILE_BYTES);
        if (file != NULL) {
            CHECK(fread(file, 1, Z8P_NPD_SHADOW_FILE_BYTES, fh) ==
                  Z8P_NPD_SHADOW_FILE_BYTES, "short read final");
            check_header_matches_state(file, st,
                                       Z8P_NPD_SHADOW_MAX_WRITES);
            CHECK(memcmp(file + Z8P_NPD_SHADOW_FOOTER_OFF, "END5", 4) == 0,
                  "final footer magic");
            CHECK(r32(file, Z8P_NPD_SHADOW_CRC_OFF) ==
                  z8p_crc32(file, Z8P_NPD_SHADOW_CRC_LEN),
                  "final CRC32");
            free(file);
        }
        fclose(fh);
    }
    printf("NPD shadow ring/flush/layout/CRC/retry/cap PASS\n");
}

/* ------------------------------------------------------------------ */
/* Test 6: DDR aperture / alignment / map-hole rejection              */
/* ------------------------------------------------------------------ */
static void test_aperture_rejection(void)
{
    z8p_npd_shadow_state_t *st;
    uint64_t rec;
    uint32_t hits0, ring0;

    mock_reset(24000000ull);
    mock_setup_layout(g_good_L, g_good_R, 0, 0u);
    st = z8p_npd_state();
    z8p_test_cv = 700000000ull;
    mock_lens(900, 1000);

    z8p_npd_on_grid_done(0x10000000ull);
    CHECK(st->total_h14_frames == 1ull && st->total_windows_eval == 0ull &&
          st->ring_seq == 0u, "MMIO ctx captured");
    z8p_npd_on_grid_done(NPD_CTX_VA_T + 2ull);
    CHECK(st->total_h14_frames == 2ull && st->ring_seq == 0u,
          "misaligned ctx captured");
    z8p_npd_on_grid_done(0xAFFFFF000ull);
    z8p_npd_on_grid_done(0x50000000ull);
    CHECK(st->total_h14_frames == 4ull && st->ring_seq == 0u,
          "boundary/unmapped ctx captured hits=%llu ring=%u",
          (unsigned long long)st->total_h14_frames, st->ring_seq);

    w16(g_ctx, Z8P_NPD_CTX_COUNT, 0u);
    z8p_npd_on_grid_done(NPD_CTX_VA_T);
    w16(g_ctx, Z8P_NPD_CTX_COUNT, 494u);
    z8p_npd_on_grid_done(NPD_CTX_VA_T);
    w16(g_ctx, Z8P_NPD_CTX_COUNT, 120u);
    CHECK(st->total_h14_frames == 6ull && st->ring_seq == 0u,
          "count invalid captured total=%llu",
          (unsigned long long)st->total_h14_frames);

    g_block_lo = NPD_CTX_VA_T + Z8P_NPD_CTX_G_OFF70;
    g_block_hi = g_block_lo + 4ull;
    z8p_npd_on_grid_done(NPD_CTX_VA_T);
    CHECK(st->total_h14_frames == 7ull && st->ring_seq == 0u,
          "map-hole g_off captured");
    g_block_lo = 0ull;
    g_block_hi = 0ull;

    rec = NPD_CTX_VA_T + 4ull +
          (uint64_t)g_layout_k[0] * Z8P_NPD_REC_STRIDE;
    g_block_lo = rec + 0x138ull + 259ull;
    g_block_hi = g_block_lo + 1ull;
    z8p_npd_on_grid_done(NPD_CTX_VA_T);
    CHECK(st->total_h14_frames == 8ull && st->ring_seq == 0u,
          "partial L map-hole captured total=%llu ring=%u",
          (unsigned long long)st->total_h14_frames, st->ring_seq);
    g_block_lo = 0ull;
    g_block_hi = 0ull;

    hits0 = (uint32_t)st->total_h14_frames;
    ring0 = st->ring_seq;
    st->magic = 0u;
    z8p_npd_on_grid_done(NPD_CTX_VA_T);
    CHECK((uint32_t)st->total_h14_frames == hits0 &&
          st->ring_seq == ring0, "bad magic touched counters");
    z8p_npd_init(g_c);
    printf("NPD shadow aperture/alignment/map-bounds rejection PASS\n");
}

/* ------------------------------------------------------------------ */
/* Test 7: rich final emit for parse_z8npdshd.py showcase              */
/* ------------------------------------------------------------------ */
static void test_parser_showcase(void)
{
    z8p_npd_shadow_state_t *st;
    z8_npd_frame_out_t ref;
    int32_t nd;
    uint32_t i;
    char path[1200];
    FILE *fh;
    uint8_t *file;

    mock_reset(24000000ull);
    compute_same_curve_ref(g_good_L, g_good_R, &ref);
    nd = ref.disp_fused_q8[0];
    st = z8p_npd_state();
    z8p_test_auto_tick = 1;

    /* f1 idle clean; step 1200 -> 50us infer / 150us hook */
    mock_setup_layout(g_good_L, g_good_R, nd, 0u);
    z8p_np2k_live()->hz60.shoot_mode_last = 0x207u;
    z8p_test_auto_step = 1200ull;
    z8p_npd_on_grid_done(NPD_CTX_VA_T);

    /* f2 halfpress: 6 clean + 8 D3 nonempty highconf + 2 D3 empty */
    mock_setup_layout(g_good_L, g_good_R, nd, 0u);
    for (i = 0u; i < 16u; i++) {
        uint32_t kk = g_layout_k[i];
        if (i >= 6u && i < 14u) {
            w32(rec_at(kk), 0x018u, 3u);
        } else if (i >= 14u) {
            w32(rec_at(kk), 0x018u, 3u);
            set_rec_curve(kk, NULL, NULL);
        }
    }
    z8p_np2k_live()->hz60.shoot_mode_last = 0x20Au;
    z8p_test_auto_step = 4800ull; /* 200us infer */
    z8p_npd_on_grid_done(NPD_CTX_VA_T);

    /* f3 H20 bimodal: valid disps nd-600 / nd+600 (spread 1200 >= 1024) */
    mock_setup_layout(g_good_L, g_good_R, 0, 0u);
    for (i = 0u; i < 16u; i++) {
        uint32_t kk = g_layout_k[i];
        int32_t nk = (i < 8u) ? (nd - 600) : (nd + 600);
        uint8_t *r = rec_at(kk);
        w32(r, 0x3B4u, (uint32_t)nk);
        w32(r, 0x0C0u,
            (uint32_t)test_raw_c0(r32(r, 0x004u), nk, 300u,
                                  r32(r, 0x028u), 128u, 2u,
                                  rs32(r, 0x3ACu)));
    }
    z8p_np2k_live()->hz60.shoot_mode_last = 0x20Du;
    z8p_test_auto_step = 36000ull; /* 1500us infer */
    z8p_npd_on_grid_done(NPD_CTX_VA_T);

    /* f4 H20 all-red-box rescued */
    mock_setup_layout(g_good_L, g_good_R, nd, 3u);
    z8p_test_auto_step = 12000ull; /* 500us infer */
    z8p_npd_on_grid_done(NPD_CTX_VA_T);

    /* f5..f8 H20 clean at 2500 / 1000 / 600 / 300 us inference */
    {
        static const uint64_t steps[4] = { 60000ull, 24000ull, 14400ull,
                                           7200ull };
        for (i = 0u; i < 4u; i++) {
            mock_setup_layout(g_good_L, g_good_R, nd, 0u);
            z8p_test_auto_step = steps[i];
            z8p_npd_on_grid_done(NPD_CTX_VA_T);
        }
    }

    z8p_test_auto_tick = 0;
    CHECK(st->total_h14_frames == 8ull && st->ring_seq == 7u &&
          st->mode[0].count == 1ull && st->mode[1].count == 1ull &&
          st->mode[2].count == 6ull && st->bimodal_frames == 1u &&
          st->redbox_frames == 1u && st->d3_total == 26u &&
          st->d3_nn_agree_lt2px == 8u,
          "showcase state total=%llu ring=%u modes=%llu/%llu/%llu",
          (unsigned long long)st->total_h14_frames, st->ring_seq,
          (unsigned long long)st->mode[0].count,
          (unsigned long long)st->mode[1].count,
          (unsigned long long)st->mode[2].count);
    z8p_test_cv = st->first_ts + 96000000ull;
    z8p_npd_poll(g_c);
    CHECK(st->writes == 1u, "showcase emit writes=%u", st->writes);
    snprintf(path, sizeof(path), "%s/Z8NPDSHD.BIN", g_outdir);
    fh = fopen(path, "rb");
    CHECK(fh != NULL, "showcase file missing");
    if (fh != NULL) {
        file = (uint8_t *)malloc(Z8P_NPD_SHADOW_FILE_BYTES);
        if (file != NULL) {
            CHECK(fread(file, 1, Z8P_NPD_SHADOW_FILE_BYTES, fh) ==
                  Z8P_NPD_SHADOW_FILE_BYTES, "showcase short read");
            CHECK(r32(file, Z8P_NPD_H_WRITES) == 1u &&
                  r32(file, Z8P_NPD_SHADOW_CRC_OFF) ==
                      z8p_crc32(file, Z8P_NPD_SHADOW_CRC_LEN),
                  "showcase header/CRC");
            check_header_matches_state(file, st, 1u);
            free(file);
        }
        fclose(fh);
    }
    printf("NPD shadow parser showcase PASS\n");
}

/* ------------------------------------------------------------------ */
/* Test 8: 05.00.00 Full Active Neural PDAF (Scheme B) writeback      */
/* ------------------------------------------------------------------ */
static void test_active_writeback(void)
{
    z8p_npd_shadow_state_t *st;
    z8_npd_frame_out_t ref;
    int32_t nd;
    uint32_t i, g0, k0;

    compute_same_curve_ref(g_good_L, g_good_R, &ref);
    nd = ref.disp_fused_q8[0];

    /* 8a: Linearizer exact 0x40DF9938 arithmetic check */
    {
        int32_t lin0 = z8_npd_nikon_linearize(-98674, 736u, 0);
        int32_t lin1 = z8_npd_nikon_linearize(-98674, 736u, 10000);
        int32_t lin2 = z8_npd_nikon_linearize(98674, 736u, 10000);
        CHECK(lin0 == -98674, "linearize c_lin=0 passthrough %d", lin0);
        CHECK(lin1 < 0 && lin1 > -98674 && lin2 == -lin1,
              "linearize symmetric compression %d / %d", lin1, lin2);
    }

    /* 8b: Clean Full Active override + D==3 rescue + E_flags + A/B/D grid */
    mock_reset(24000000ull);
    mock_setup_layout(g_good_L, g_good_R, nd + 300, 0u);
    /* Mark windows 12..15 as Nikon-rejected D==3 with mode=0 and K_ch=0 (K_LR>0) */
    for (i = 12u; i < 16u; i++) {
        uint32_t kk = g_layout_k[i];
        uint32_t gr = (g_cell_row[i] + 3u) * 29u + g_cell_col[i];
        w32(rec_at(kk), 0x004u, 0u);          /* mode = 0 */
        w32(rec_at(kk), 0x018u, 3u);          /* state_D = 3 */
        w32(rec_at(kk), 0x028u, 0u);          /* K_ch = 0 -> fallback to K_LR */
        w32(rec_at(kk), 0x340u, 9u);          /* B_340 = 9 -> zeroed on rescue */
        w16(rec_at(kk), 0x3AAu, 0u);          /* match_type = 0 -> 1 on rescue */
        w32(g_ctx, Z8P_NPD_CTX_GRID_B + 4u * gr, 9u);
        w16(g_ctx, Z8P_NPD_CTX_GRID_D + 2u * gr, 3u);
        mock_grid_e(gr, 0x002Fu);             /* upper bits 0x20, lo 0xF */
    }
    st = z8p_npd_state();
    z8p_npd_on_grid_done(NPD_CTX_VA_T);
    CHECK(st->active_frames_written == 1u &&
          st->active_clean_wins == 12u &&
          st->active_d3_rescued_wins == 4u,
          "active clean+d3 frames=%u clean=%u d3=%u",
          st->active_frames_written, st->active_clean_wins,
          st->active_d3_rescued_wins);
    /* Verify clean window 0 had disp_q8 & grid A updated */
    k0 = g_layout_k[0];
    g0 = (g_cell_row[0] + 3u) * 29u + g_cell_col[0];
    CHECK(rs32(rec_at(k0), 0x3B4u) == nd &&
          rs32(g_ctx, Z8P_NPD_CTX_GRID_A + 4u * g0) ==
              rs32(rec_at(k0), 0x088u) &&
          r32(rec_at(k0), 0x018u) == 0u,
          "clean win0 active writeback disp=%d A=%d recA=%d D=%u",
          rs32(rec_at(k0), 0x3B4u),
          rs32(g_ctx, Z8P_NPD_CTX_GRID_A + 4u * g0),
          rs32(rec_at(k0), 0x088u), r32(rec_at(k0), 0x018u));
    /* Verify rescued D==3 mode==0 window 12 upgraded cleanly */
    {
        uint32_t k12 = g_layout_k[12];
        uint32_t g12 = (g_cell_row[12] + 3u) * 29u + g_cell_col[12];
        uint32_t new_d = r32(rec_at(k12), 0x018u);
        uint32_t sub = (new_d == 2u) ? 2u : 0u;
        uint32_t exp_e = 0x0020u | (new_d << 2) | sub;
        CHECK(r32(rec_at(k12), 0x004u) == 2u &&
              (new_d == 1u || new_d == 2u) &&
              r16(g_ctx, Z8P_NPD_CTX_GRID_D + 2u * g12) == new_d &&
              r16(g_ctx, Z8P_NPD_CTX_GRID_E + 2u * g12) == exp_e &&
              r32(g_ctx, Z8P_NPD_CTX_GRID_B + 4u * g12) == 0u &&
              r16(rec_at(k12), 0x3AAu) == 1u &&
              rs32(rec_at(k12), 0x3B4u) == nd &&
              rs32(g_ctx, Z8P_NPD_CTX_GRID_A + 4u * g12) ==
                  rs32(rec_at(k12), 0x088u),
              "rescued win12 mode=%u D=%u E=%#x B=%u mt=%u disp=%d",
              r32(rec_at(k12), 0x004u), new_d,
              r16(g_ctx, Z8P_NPD_CTX_GRID_E + 2u * g12),
              r32(g_ctx, Z8P_NPD_CTX_GRID_B + 4u * g12),
              r16(rec_at(k12), 0x3AAu), rs32(rec_at(k12), 0x3B4u));
    }

    /* 8c: All-red-box consistent mode=0 K_ch=0 rescue */
    mock_reset(24000000ull);
    mock_setup_layout(g_good_L, g_good_R, 0x3E700, 3u);
    for (i = 0u; i < 16u; i++) {
        uint32_t kk = g_layout_k[i];
        uint32_t gr = (g_cell_row[i] + 3u) * 29u + g_cell_col[i];
        w32(rec_at(kk), 0x004u, 0u);
        w32(rec_at(kk), 0x028u, 0u);
        w16(g_ctx, Z8P_NPD_CTX_GRID_D + 2u * gr, 3u);
        mock_grid_e(gr, 0x000Fu);
    }
    st = z8p_npd_state();
    z8p_npd_on_grid_done(NPD_CTX_VA_T);
    CHECK(st->active_redbox_frames == 1u && st->active_redbox_wins == 16u &&
          r16(g_ctx, Z8P_NPD_CTX_GRID_D + 2u * g0) < 3u,
          "all-redbox active frames=%u wins=%u D0=%u",
          st->active_redbox_frames, st->active_redbox_wins,
          r16(g_ctx, Z8P_NPD_CTX_GRID_D + 2u * g0));

    /* 8d: All-empty dark red-box -> ZERO active writes */
    mock_reset(24000000ull);
    mock_setup_layout(NULL, NULL, 0x3E700, 3u);
    for (i = 0u; i < 16u; i++) {
        uint32_t gr = (g_cell_row[i] + 3u) * 29u + g_cell_col[i];
        w16(g_ctx, Z8P_NPD_CTX_GRID_D + 2u * gr, 3u);
    }
    st = z8p_npd_state();
    z8p_npd_on_grid_done(NPD_CTX_VA_T);
    CHECK(st->active_frames_written == 0u && st->active_redbox_wins == 0u &&
          r16(g_ctx, Z8P_NPD_CTX_GRID_D + 2u * g0) == 3u,
          "empty redbox must not write frames=%u D0=%u",
          st->active_frames_written,
          r16(g_ctx, Z8P_NPD_CTX_GRID_D + 2u * g0));

    printf("NPD active writeback/linearize/redbox/deadband PASS\n");
}

/* ------------------------------------------------------------------ */
/* Test 9: 05.10.00 Viltrox 135/1.8 lens routing, support mask, sparse */
/* ------------------------------------------------------------------ */
static void w64(uint8_t *p, uint32_t o, uint64_t v)
{
    w32(p, o, (uint32_t)v);
    w32(p, o + 4u, (uint32_t)(v >> 32));
}

static void mock_set_lens_id(const char *make, const char *model,
                             uint16_t f_num_q8, uint32_t mount_2c,
                             uint16_t prop_44)
{
    memset(g_exif_lens, 0, sizeof(g_exif_lens));
    memset(g_afinfo, 0, sizeof(g_afinfo));
    memset(g_afx10, 0, sizeof(g_afx10));
    memset(g_afx9, 0, sizeof(g_afx9));
    memset(g_afroot, 0, sizeof(g_afroot));
    memset(g_rootobj, 0, sizeof(g_rootobj));
    memset(g_zgen, 0, sizeof(g_zgen));
    memset(g_zidx, 0, sizeof(g_zidx));
    memset(g_zbank, 0, sizeof(g_zbank));
    if (make != NULL) {
        size_t n = strlen(make);
        if (n > 5u) n = 5u;
        memcpy(g_exif_lens + 0u, make, n);
    }
    if (model != NULL) {
        size_t n = strlen(model);
        if (n > 47u) n = 47u;
        memcpy(g_exif_lens + 6u, model, n);
    }
    w64(g_afinfo, 0x28u, NPD_AFX10_VA);
    w64(g_afinfo, 0x30u, NPD_AFX9_VA);
    w32(g_afx10, 0x2Cu, mount_2c);
    w16(g_afx10, 0x44u, prop_44);
    w16(g_afx9, 0x02u, f_num_q8);
    w64(g_afroot, 0x00u, NPD_ROOTOBJ_VA);
    w32(g_rootobj, 0x00u, 0x11223344u);
    w32(g_rootobj, 0x04u, 0x55667788u);
    w32(g_rootobj, 0x08u, 0xAABBCCDDu);
    w32(g_rootobj, 0x0Cu, 0xDEADBEEFu);
    g_mock_lens_id_en = 1;
}

static void test_viltrox_lens_and_support_mask(void)
{
    z8p_npd_shadow_state_t *st;
    z8_npd_frame_out_t out, ref_raw;
    uint32_t i;

    /* 9a: mode==2 support-mask readout blocks lag=14 (-35.8 px) edge peak */
    {
        uint8_t q7[16][4][65];
        memset(q7, 0, sizeof(q7));
        memset(&out, 0, sizeof(out));
        for (i = 22u; i <= 42u; i++) {
            q7[0][2][i] = 127u;
            q7[0][3][i] = 127u;
        }
        /* Fake zero-pad void peak at lag=14 (q=240) + true peak at lag=32 (200) */
        out.score_single[0][14] = 240u;
        out.score_single[0][32] = 200u;
        out.score_fused[0][14] = 240u;
        out.score_fused[0][32] = 200u;
        out.valid[0] = 220u;
        out.quality[0] = 230u;
        CHECK(z8_npd_readout_q8(out.score_fused[0]) < -8000,
              "raw readout should see lag=14 (-36px) got %d",
              z8_npd_readout_q8(out.score_fused[0]));
        z8_npd_apply_support_mask(q7, &out);
        CHECK(out.valid[0] == 220u &&
              iabs32(out.disp_fused_q8[0]) <= 32 &&
              iabs32(out.disp_single_q8[0]) <= 32,
              "support mask failed disp_f=%d disp_s=%d",
              out.disp_fused_q8[0], out.disp_single_q8[0]);

        /* 9b: severely disjoint L=[3..23] vs R_rev=[41..61] -> rejected! */
        memset(q7[1], 0, sizeof(q7[1]));
        for (i = 3u; i <= 23u; i++) q7[1][2][i] = 127u;
        for (i = 41u; i <= 61u; i++) q7[1][3][i] = 127u;
        out.score_fused[1][34] = 235u;
        out.valid[1] = 210u;
        out.quality[1] = 235u;
        z8_npd_apply_support_mask(q7, &out);
        CHECK(out.valid[1] == 0u && out.quality[1] == 0u &&
              out.disp_fused_q8[1] == 0,
              "disjoint mode=2 guard failed valid=%u q=%u",
              out.valid[1], out.quality[1]);
    }

    /* Compute uncalibrated raw ref for bias verification */
    for (i = 0u; i < 16u; i++)
        z8_npd_normalize_window(g_good_L, g_good_R, g_ref_ws.q7[i]);
    memset(&ref_raw, 0, sizeof(ref_raw));
    z8_npd_infer_q7_scalar(g_ref_ws.q7, &ref_raw, &g_ref_ws);
    z8_npd_apply_support_mask(g_ref_ws.q7, &ref_raw);

    /* 9c-1: Viltrox AF 135/1.8 LAB Z auto-detection -> Profile 1 (-48 Q8) */
    mock_reset(24000000ull);
    mock_set_lens_id("", "Viltrox AF 135/1.8 LAB Z", 0x01CDu, 1u, 135u);
    mock_setup_layout(g_good_L, g_good_R, ref_raw.disp_fused_q8[0] + 400, 0u);
    st = z8p_npd_state();
    z8p_npd_on_grid_done(NPD_CTX_VA_T);
    CHECK(st->lens_profile_id == Z8P_NPD_LENS_PROF_VILTROX_135 &&
          st->lens_disp_bias_q8 == -48 &&
          st->lens_f_num_q8 == 0x01CDu &&
          st->lens_mount_prop == (1u | (135u << 16)) &&
          st->lens_root_sig[0] == 0x11223344u &&
          (st->lens_detect_flags & (Z8P_NPD_LDET_EXIF_MODEL |
           Z8P_NPD_LDET_AF_FNUM | Z8P_NPD_LDET_Z_ROOT |
           Z8P_NPD_LDET_AF_X10)) == (Z8P_NPD_LDET_EXIF_MODEL |
           Z8P_NPD_LDET_AF_FNUM | Z8P_NPD_LDET_Z_ROOT |
           Z8P_NPD_LDET_AF_X10) &&
          strcmp((const char *)st->lens_model,
                 "Viltrox AF 135/1.8 LAB Z") == 0 &&
          rs32(rec_at(g_layout_k[0]), 0x3B4u) == ref_raw.disp_fused_q8[0] - 48,
          "viltrox 135 routing failed prof=%u bias=%d f=%#x disp=%d/%d",
          st->lens_profile_id, st->lens_disp_bias_q8, st->lens_f_num_q8,
          rs32(rec_at(g_layout_k[0]), 0x3B4u), ref_raw.disp_fused_q8[0] - 48);

    /* 9c-2: NIKKOR Z 24-70mm f/2.8 S -> Profile 0 (-32 Q8) */
    mock_reset(24000000ull);
    mock_set_lens_id("NIKON", "NIKKOR Z 24-70mm f/2.8 S", 0x02D4u, 1u, 70u);
    mock_setup_layout(g_good_L, g_good_R, ref_raw.disp_fused_q8[0] + 400, 0u);
    st = z8p_npd_state();
    z8p_npd_on_grid_done(NPD_CTX_VA_T);
    CHECK(st->lens_profile_id == Z8P_NPD_LENS_PROF_NIKKOR &&
          st->lens_disp_bias_q8 == -32 &&
          strcmp((const char *)st->lens_make, "NIKON") == 0 &&
          rs32(rec_at(g_layout_k[0]), 0x3B4u) == ref_raw.disp_fused_q8[0] - 32,
          "nikkor routing failed prof=%u bias=%d make=%s",
          st->lens_profile_id, st->lens_disp_bias_q8,
          (const char *)st->lens_make);

    /* 9c-3: Empty EXIF + F_Q8=0x1CD (f/1.8) -> Profile 2 (-48 Q8) fallback */
    mock_reset(24000000ull);
    mock_set_lens_id("", "", 0x01CDu, 1u, 135u);
    mock_setup_layout(g_good_L, g_good_R, ref_raw.disp_fused_q8[0] + 400, 0u);
    st = z8p_npd_state();
    z8p_npd_on_grid_done(NPD_CTX_VA_T);
    CHECK(st->lens_profile_id == Z8P_NPD_LENS_PROF_3RDPARTY_FAST &&
          st->lens_disp_bias_q8 == -48,
          "f/1.8 empty-EXIF fallback failed prof=%u bias=%d",
          st->lens_profile_id, st->lens_disp_bias_q8);

    /* 9d: Shallow-DOF sparse red-box rescue (14 gated + 2 agreeing wins) */
    mock_reset(24000000ull);
    mock_set_lens_id("", "Viltrox AF 135/1.8 LAB Z", 0x01CDu, 1u, 135u);
    mock_setup_layout(NULL, NULL, 0x3E700, 3u);
    set_rec_curve(g_layout_k[5], g_good_L, g_good_R);
    set_rec_curve(g_layout_k[6], g_good_L, g_good_R);
    for (i = 0u; i < 16u; i++) {
        uint32_t gr = (g_cell_row[i] + 3u) * 29u + g_cell_col[i];
        w32(rec_at(g_layout_k[i]), 0x004u, 0u);
        w32(rec_at(g_layout_k[i]), 0x028u, 0u);
        w16(g_ctx, Z8P_NPD_CTX_GRID_D + 2u * gr, 3u);
        mock_grid_e(gr, 0x000Fu);
    }
    st = z8p_npd_state();
    z8p_npd_on_grid_done(NPD_CTX_VA_T);
    {
        uint32_t g5 = (g_cell_row[5] + 3u) * 29u + g_cell_col[5];
        uint32_t g0 = (g_cell_row[0] + 3u) * 29u + g_cell_col[0];
        CHECK(st->active_sparse_redbox_frames == 1u &&
              st->active_redbox_frames == 1u &&
              st->active_redbox_wins == 2u &&
              r16(g_ctx, Z8P_NPD_CTX_GRID_D + 2u * g5) < 3u &&
              r16(g_ctx, Z8P_NPD_CTX_GRID_D + 2u * g0) == 3u,
              "viltrox sparse redbox failed sp=%u rb=%u wins=%u D5=%u D0=%u",
              st->active_sparse_redbox_frames, st->active_redbox_frames,
              st->active_redbox_wins,
              r16(g_ctx, Z8P_NPD_CTX_GRID_D + 2u * g5),
              r16(g_ctx, Z8P_NPD_CTX_GRID_D + 2u * g0));
    }

    /* Same 14-gated sparse red-box on NIKKOR Profile 0 -> NOT rescued */
    mock_reset(24000000ull);
    mock_set_lens_id("NIKON", "NIKKOR Z 24-70mm f/2.8 S", 0x02D4u, 1u, 70u);
    mock_setup_layout(NULL, NULL, 0x3E700, 3u);
    set_rec_curve(g_layout_k[5], g_good_L, g_good_R);
    set_rec_curve(g_layout_k[6], g_good_L, g_good_R);
    st = z8p_npd_state();
    z8p_npd_on_grid_done(NPD_CTX_VA_T);
    CHECK(st->active_sparse_redbox_frames == 0u &&
          st->active_redbox_frames == 0u &&
          st->active_redbox_wins == 0u,
          "nikkor should not trigger sparse redbox sp=%u rb=%u",
          st->active_sparse_redbox_frames, st->active_redbox_frames);

    printf("NPD 05.10 Viltrox lens routing / support-mask / sparse-redbox PASS\n");
}

/* ------------------------------------------------------------------ */
/* Stopped-down fast prime: full-open F from lens_desc + 0x04         */
/* ------------------------------------------------------------------ */
static void test_stopped_down_fast_prime(void)
{
    static const struct {
        const char *make; const char *model;
        uint16_t f_open;
        uint32_t prof; uint32_t stored_open;
    } sc[5] = {
        { "", "", 0x1ECu, Z8P_NPD_LENS_PROF_3RDPARTY_FAST, 0x1ECu },
        { "", "", 0x2E0u, Z8P_NPD_LENS_PROF_NIKKOR, 0x2E0u },
        { "NIKON", "NIKKOR Z 50mm f/1.8 S", 0x1ECu,
          Z8P_NPD_LENS_PROF_NIKKOR, 0x1ECu },
        { "", "", 0x80u, Z8P_NPD_LENS_PROF_NIKKOR, 0u },
        { "", "", 0x100u, Z8P_NPD_LENS_PROF_NIKKOR, 0u },
    };
    z8p_npd_shadow_state_t *st;
    uint32_t k;

    for (k = 0u; k < 5u; k++) {
        mock_reset(24000000ull);
        mock_set_lens_id(sc[k].make, sc[k].model, 0x030Cu, 1u, 135u);
        w16(g_afx9, 0x04u, sc[k].f_open);
        mock_setup_layout(g_good_L, g_good_R, 0, 0u);
        st = z8p_npd_state();
        z8p_npd_on_grid_done(NPD_CTX_VA_T);
        CHECK(st->lens_profile_id == sc[k].prof &&
              st->lens_f_num_q8 == 0x030Cu &&
              st->s1_f_open_q8 == sc[k].stored_open &&
              ((st->lens_detect_flags & Z8P_NPD_LDET_OPEN_FNUM) != 0u) ==
                  (sc[k].stored_open != 0u),
              "stopped-down case %u prof=%u f_open=%#x flags=%#x", k,
              st->lens_profile_id, st->s1_f_open_q8, st->lens_detect_flags);
    }
    printf("NPD stopped-down fast prime detection PASS\n");
}

/* Write one live Z-mount bank; the other (inactive) bank gets `stale`. */
static void mock_set_zmount(uint32_t gen, uint32_t idx, const char *make,
                            const char *model, const char *stale)
{
    uint32_t stride = (gen == 2u) ? 0x51E3u : 0x1FBAu;
    uint32_t mo = (gen == 2u) ? 0x76u : 0x12u;
    uint32_t mk = (gen == 2u) ? 0xB6u : 0x52u;
    uint8_t *bank = g_zbank + idx * stride;
    uint8_t *other = g_zbank + (idx ^ 1u) * stride;
    size_t n;

    memset(g_zbank, 0, sizeof(g_zbank));
    w32(g_zgen, 0u, gen);
    w32(g_zidx, 0u, 0x100u | idx); /* only bit 0 selects the bank */
    n = strlen(make);
    memcpy(bank + mk, make, (n > 5u) ? 5u : n);
    n = strlen(model);
    memcpy(bank + mo, model, (n > 47u) ? 47u : n);
    n = strlen(stale);
    memcpy(other + mo, stale, (n > 47u) ? 47u : n);
    g_mock_lens_id_en = 1;
}

static void test_zmount_live_lens_model(void)
{
    static const struct {
        const char *make; const char *model;
        uint16_t f_num; uint16_t f_open; uint32_t prof;
    } sc[5] = {
        { "", "Viltrox AF 135mm f/1.8 LAB Z", 0x599u, 0x80u,
          Z8P_NPD_LENS_PROF_VILTROX_135 },
        { "", "Viltrox AF 28mm f/4.5 Z", 0x480u, 0u,
          Z8P_NPD_LENS_PROF_NIKKOR },
        { "", "Tamron 50-400mm f/4.5-6.3 Di III VC VXD", 0x480u, 0u,
          Z8P_NPD_LENS_PROF_NIKKOR },
        { "", "Viltrox AF 85mm f/1.4 Pro Z", 0x400u, 0u,
          Z8P_NPD_LENS_PROF_3RDPARTY_FAST },
        { "NIKON", "NIKKOR Z 135mm f/1.8 S Plena", 0x1ECu, 0x100u,
          Z8P_NPD_LENS_PROF_NIKKOR },
    };
    z8p_npd_shadow_state_t *st;
    uint32_t gen, idx, k;

    /* Both protocol generations, both double-buffer indices. */
    for (gen = 1u; gen <= 2u; gen++) {
        for (idx = 0u; idx < 2u; idx++) {
            mock_reset(24000000ull);
            mock_set_lens_id(NULL, NULL, 0x599u, 1u, 135u);
            mock_set_zmount(gen, idx, "VILTR", sc[0].model,
                            "NIKKOR Z DECOY");
            mock_setup_layout(g_good_L, g_good_R, 0, 0u);
            st = z8p_npd_state();
            z8p_npd_on_grid_done(NPD_CTX_VA_T);
            CHECK(st->lens_profile_id == Z8P_NPD_LENS_PROF_VILTROX_135 &&
                  (st->lens_detect_flags & Z8P_NPD_LDET_ZMOUNT_STR) != 0u &&
                  strcmp((const char *)st->lens_model, sc[0].model) == 0 &&
                  strcmp((const char *)st->lens_make, "VILTR") == 0,
                  "zmount gen=%u idx=%u prof=%u flags=%#x model=%s", gen, idx,
                  st->lens_profile_id, st->lens_detect_flags,
                  (const char *)st->lens_model);
        }
    }

    /* Model-exact classification, EXIF empty. */
    for (k = 0u; k < 5u; k++) {
        mock_reset(24000000ull);
        mock_set_lens_id(NULL, NULL, sc[k].f_num, 1u, 135u);
        w16(g_afx9, 0x04u, sc[k].f_open);
        mock_set_zmount(2u, k & 1u, sc[k].make, sc[k].model, "");
        mock_setup_layout(g_good_L, g_good_R, 0, 0u);
        st = z8p_npd_state();
        z8p_npd_on_grid_done(NPD_CTX_VA_T);
        CHECK(st->lens_profile_id == sc[k].prof &&
              st->s1_f_open_q8 == 0u &&
              (st->lens_detect_flags & Z8P_NPD_LDET_ZMOUNT_STR) != 0u,
              "zmount case %u prof=%u f_open=%#x flags=%#x", k,
              st->lens_profile_id, st->s1_f_open_q8, st->lens_detect_flags);
    }

    /* Lens swap on the same state: no latch, no Nikon EXIF. */
    mock_reset(24000000ull);
    mock_set_lens_id(NULL, NULL, 0x599u, 1u, 135u);
    mock_set_zmount(2u, 0u, "", sc[0].model, "");
    mock_setup_layout(g_good_L, g_good_R, 0, 0u);
    st = z8p_npd_state();
    z8p_npd_on_grid_done(NPD_CTX_VA_T);
    CHECK(st->lens_profile_id == Z8P_NPD_LENS_PROF_VILTROX_135,
          "swap before prof=%u", st->lens_profile_id);
    mock_set_lens_id(NULL, NULL, 0x480u, 1u, 400u);
    mock_set_zmount(2u, 1u, "", sc[2].model, sc[0].model);
    z8p_npd_on_grid_done(NPD_CTX_VA_T);
    CHECK(st->lens_profile_id == Z8P_NPD_LENS_PROF_NIKKOR &&
          st->lens_disp_bias_q8 == -32,
          "swap after prof=%u bias=%d", st->lens_profile_id,
          st->lens_disp_bias_q8);

    /* Stale EXIF make ignored; zoom excluded; slashless F1.8 by name. */
    {
        static const struct {
            const char *exif_make; const char *model;
            uint16_t f_num; uint32_t prof;
        } pc[3] = {
            { "NIKON", "Viltrox AF 135mm f/1.8 LAB Z", 0x01CDu,
              Z8P_NPD_LENS_PROF_VILTROX_135 },
            { NULL, "Tamron 35-150mm f/2-2.8 Di III VXD", 0x0200u,
              Z8P_NPD_LENS_PROF_NIKKOR },
            { NULL, "Viltrox AF 85mm F1.8 Z", 0x0400u,
              Z8P_NPD_LENS_PROF_3RDPARTY_FAST },
        };
        for (k = 0u; k < 3u; k++) {
            mock_reset(24000000ull);
            mock_set_lens_id(pc[k].exif_make, NULL, pc[k].f_num, 1u, 135u);
            mock_set_zmount(2u, 0u, "", pc[k].model, "");
            mock_setup_layout(g_good_L, g_good_R, 0, 0u);
            st = z8p_npd_state();
            z8p_npd_on_grid_done(NPD_CTX_VA_T);
            CHECK(st->lens_profile_id == pc[k].prof,
                  "zmount polish case %u prof=%u make=%s", k,
                  st->lens_profile_id, (const char *)st->lens_make);
        }
    }
    printf("NPD live Z-mount LensModel recognition PASS\n");
}

/* f/1.00 sentinel rejection + no sticky fast-prime latch. */
static void test_fopen_sentinel_and_no_latch(void)
{
    z8p_npd_shadow_state_t *st;

    /* a) f/1.92 live + 0x100 sentinel at +0x04 */
    mock_reset(24000000ull);
    mock_set_lens_id("", "", 0x01ECu, 1u, 135u);
    w16(g_afx9, 0x04u, 0x100u);
    mock_setup_layout(g_good_L, g_good_R, 0, 0u);
    st = z8p_npd_state();
    z8p_npd_on_grid_done(NPD_CTX_VA_T);
    CHECK(st->lens_profile_id == Z8P_NPD_LENS_PROF_3RDPARTY_FAST &&
          st->s1_f_open_q8 == 0u &&
          (st->lens_detect_flags & Z8P_NPD_LDET_OPEN_FNUM) == 0u,
          "sentinel prof=%u f_open=%#x", st->lens_profile_id,
          st->s1_f_open_q8);

    /* b) stopped down to f/3.05, full-open f/1.92 */
    mock_reset(24000000ull);
    mock_set_lens_id("", "", 0x030Cu, 1u, 135u);
    w16(g_afx9, 0x04u, 0x1ECu);
    mock_setup_layout(g_good_L, g_good_R, 0, 0u);
    st = z8p_npd_state();
    z8p_npd_on_grid_done(NPD_CTX_VA_T);
    CHECK(st->lens_profile_id == Z8P_NPD_LENS_PROF_3RDPARTY_FAST,
          "stopped-down prof=%u", st->lens_profile_id);

    /* c) no latch: f/4 + invalid full-open + no name falls back at once. */
    mock_set_lens_id("", "", 0x0400u, 1u, 135u);
    w16(g_afx9, 0x04u, 0x80u);
    z8p_npd_on_grid_done(NPD_CTX_VA_T);
    CHECK(st->lens_profile_id == Z8P_NPD_LENS_PROF_NIKKOR &&
          st->lens_disp_bias_q8 == -32 && st->lens_f_num_q8 == 0x0400u,
          "no-latch prof=%u bias=%d", st->lens_profile_id,
          st->lens_disp_bias_q8);
    printf("NPD f-open sentinel rejection / no latch PASS\n");
}

/* ------------------------------------------------------------------ */
/* Test 10: 05.12.00 Clean 1.0x optical truth & D=1 full-speed rescue */
/* ------------------------------------------------------------------ */
static void test_clean_rescue_d1(void)
{
    z8p_npd_shadow_state_t *st;
    z8_npd_frame_out_t ref_raw;
    int32_t cal_d;
    uint32_t i;

    for (i = 0u; i < 16u; i++)
        z8_npd_normalize_window(g_good_L, g_good_R, g_ref_ws.q7[i]);
    memset(&ref_raw, 0, sizeof(ref_raw));
    z8_npd_infer_q7_scalar(g_ref_ws.q7, &ref_raw, &g_ref_ws);
    z8_npd_apply_support_mask(g_ref_ws.q7, &ref_raw);
    cal_d = ref_raw.disp_fused_q8[0] - 48; /* Viltrox Profile 1 calibrated */

    /* 10a: Even after sign-flip / fast approach / growing lag on Viltrox,
     * Hook #14 feeds pure 1.0x undistorted optical disparity (0 lead/brake/damp)
     * so Nikon's internal 0x40E0E530 predictive velocity estimator stays clean. */
    mock_reset(24000000ull);
    mock_set_lens_id("", "Viltrox AF 135/1.8 LAB Z", 0x01CDu, 1u, 135u);
    mock_setup_layout(g_good_L, g_good_R, cal_d + 300, 0u);
    st = z8p_npd_state();
    z8p_test_cv = 2000000000ull;
    st->ll_have_prev = 1u;
    st->ll_prev_ts = z8p_test_cv - 800000ull;
    st->ll_prev_med_q8 = (cal_d >= 0) ? -2048 : 2048;
    z8p_npd_on_grid_done(NPD_CTX_VA_T);
    CHECK(st->ll_damp_frames == 0u && st->ll_brake_frames == 0u &&
          st->ll_lead_frames == 0u &&
          rs32(rec_at(g_layout_k[0]), 0x3B4u) == cal_d,
          "clean 1.0x optical truth failed damp=%u brake=%u lead=%u got=%d want=%d",
          st->ll_damp_frames, st->ll_brake_frames, st->ll_lead_frames,
          rs32(rec_at(g_layout_k[0]), 0x3B4u), cal_d);

    /* 10b: Fast approach frame still writes pure 1.0x optical cal_d */
    mock_reset(24000000ull);
    mock_set_lens_id("", "Viltrox AF 135/1.8 LAB Z", 0x01CDu, 1u, 135u);
    mock_setup_layout(g_good_L, g_good_R, cal_d + 300, 0u);
    st = z8p_npd_state();
    z8p_test_cv = 2000000000ull;
    st->ll_have_prev = 1u;
    st->ll_prev_ts = z8p_test_cv - 800000ull;
    st->ll_prev_med_q8 = (cal_d >= 0) ? (cal_d + 1280) : (cal_d - 1280);
    z8p_npd_on_grid_done(NPD_CTX_VA_T);
    CHECK(st->ll_brake_frames == 0u &&
          rs32(rec_at(g_layout_k[0]), 0x3B4u) == cal_d,
          "fast approach must stay 1.0x got=%d want=%d",
          rs32(rec_at(g_layout_k[0]), 0x3B4u), cal_d);

    /* 10c: NIKKOR Z Profile 0 pure 1.0x with -32 Q8 bias */
    mock_reset(24000000ull);
    mock_set_lens_id("NIKON", "NIKKOR Z 24-70mm f/2.8 S", 0x02D4u, 1u, 70u);
    mock_setup_layout(g_good_L, g_good_R, ref_raw.disp_fused_q8[0] + 300, 0u);
    st = z8p_npd_state();
    z8p_test_cv = 2000000000ull;
    z8p_npd_on_grid_done(NPD_CTX_VA_T);
    CHECK(st->ll_lead_frames == 0u && st->ll_brake_frames == 0u &&
          st->ll_damp_frames == 0u &&
          rs32(rec_at(g_layout_k[0]), 0x3B4u) == ref_raw.disp_fused_q8[0] - 32,
          "nikkor 1.0x failed disp=%d", rs32(rec_at(g_layout_k[0]), 0x3B4u));

    /* 10d: Tier C 3-win cluster rescue writes D==1 (sub==0) & 1.0x full drive
     * so Nikon's 0x40E1F300/0x40E1F4DC voter (which skips D>=2) actually votes! */
    mock_reset(24000000ull);
    mock_set_lens_id("", "Viltrox AF 135/1.8 LAB Z", 0x01CDu, 1u, 135u);
    mock_setup_layout(NULL, NULL, 0x3E700, 3u);
    set_rec_curve(g_layout_k[0], g_good_L, g_good_R);
    set_rec_curve(g_layout_k[1], g_good_L, g_good_R);
    set_rec_curve(g_layout_k[2], g_good_L, g_good_R);
    for (i = 0u; i < 16u; i++) {
        uint32_t gr = (g_cell_row[i] + 3u) * 29u + g_cell_col[i];
        w32(rec_at(g_layout_k[i]), 0x004u, 0u);
        w32(rec_at(g_layout_k[i]), 0x028u, 0u);
        w16(g_ctx, Z8P_NPD_CTX_GRID_D + 2u * gr, 3u);
        mock_grid_e(gr, 0x000Fu);
    }
    st = z8p_npd_state();
    z8p_npd_on_grid_done(NPD_CTX_VA_T);
    {
        uint32_t g0 = (g_cell_row[0] + 3u) * 29u + g_cell_col[0];
        uint32_t g3 = (g_cell_row[3] + 3u) * 29u + g_cell_col[3];
        CHECK(st->active_tierbc_redbox_frames == 1u &&
              st->active_redbox_frames == 1u &&
              st->active_redbox_wins == 3u &&
              r16(g_ctx, Z8P_NPD_CTX_GRID_D + 2u * g0) == 1u &&
              r32(rec_at(g_layout_k[0]), 0x018u) == 1u &&
              r32(rec_at(g_layout_k[0]), 0x08Cu) == 0u &&
              rs32(rec_at(g_layout_k[0]), 0x3B4u) == cal_d &&
              r16(g_ctx, Z8P_NPD_CTX_GRID_D + 2u * g3) == 3u,
              "tier C D==1 1.0x rescue failed tbc=%u rb=%u wins=%u D0=%u sub0=%u disp0=%d want=%d D3=%u",
              st->active_tierbc_redbox_frames, st->active_redbox_frames,
              st->active_redbox_wins,
              r16(g_ctx, Z8P_NPD_CTX_GRID_D + 2u * g0),
              r32(rec_at(g_layout_k[0]), 0x08Cu),
              rs32(rec_at(g_layout_k[0]), 0x3B4u), cal_d,
              r16(g_ctx, Z8P_NPD_CTX_GRID_D + 2u * g3));
    }

    /* 10e: 05.15.00 Anti-bokeh opposing-sign chaos frame MUST be vetoed
     * (4 wins shifted +12 lag + 4 wins shifted -12 lag -> 0 red-box writeback). */
    {
        int32_t pos_L[65], pos_R[65], neg_L[65], neg_R[65];
        for (i = 0u; i < 65u; i++) {
            int32_t ip = (int32_t)i - 12;
            int32_t in = (int32_t)i + 12;
            if (ip < 0) ip = 0;
            if (ip > 64) ip = 64;
            if (in < 0) in = 0;
            if (in > 64) in = 64;
            pos_L[i] = g_good_L[ip];
            pos_R[64u - i] = g_good_R[64 - ip];
            neg_L[i] = g_good_L[in];
            neg_R[64u - i] = g_good_R[64 - in];
        }
        mock_reset(24000000ull);
        mock_set_lens_id("", "Viltrox AF 135/1.8 LAB Z", 0x01CDu, 1u, 135u);
        mock_setup_layout(NULL, NULL, 0x3E700, 3u);
        for (i = 0u; i < 4u; i++) {
            set_rec_curve(g_layout_k[i], pos_L, pos_R);
            set_rec_curve(g_layout_k[4u + i], neg_L, neg_R);
        }
        for (i = 0u; i < 16u; i++) {
            uint32_t gr = (g_cell_row[i] + 3u) * 29u + g_cell_col[i];
            w32(rec_at(g_layout_k[i]), 0x004u, 0u);
            w32(rec_at(g_layout_k[i]), 0x028u, 0u);
            w16(g_ctx, Z8P_NPD_CTX_GRID_D + 2u * gr, 3u);
            mock_grid_e(gr, 0x000Fu);
        }
        st = z8p_npd_state();
        z8p_npd_on_grid_done(NPD_CTX_VA_T);
        {
            uint32_t g0 = (g_cell_row[0] + 3u) * 29u + g_cell_col[0];
            CHECK(st->active_redbox_frames == 0u &&
                  st->active_tierbc_redbox_frames == 0u &&
                  r16(g_ctx, Z8P_NPD_CTX_GRID_D + 2u * g0) == 3u,
                  "05.15 bokeh opposing-sign frame not vetoed rb=%u tbc=%u D0=%u",
                  st->active_redbox_frames, st->active_tierbc_redbox_frames,
                  r16(g_ctx, Z8P_NPD_CTX_GRID_D + 2u * g0));
        }
    }

    /* 10f: 05.15.00 Temporal 80 ms sign-flip veto: frame 1 flipping sign is
     * held off, frame 2 (8 ms later, same sign) rescues immediately to D==1. */
    mock_reset(24000000ull);
    mock_set_lens_id("", "Viltrox AF 135/1.8 LAB Z", 0x01CDu, 1u, 135u);
    mock_setup_layout(NULL, NULL, 0x3E700, 3u);
    set_rec_curve(g_layout_k[0], g_good_L, g_good_R);
    set_rec_curve(g_layout_k[1], g_good_L, g_good_R);
    set_rec_curve(g_layout_k[2], g_good_L, g_good_R);
    for (i = 0u; i < 16u; i++) {
        uint32_t gr = (g_cell_row[i] + 3u) * 29u + g_cell_col[i];
        w32(rec_at(g_layout_k[i]), 0x004u, 0u);
        w32(rec_at(g_layout_k[i]), 0x028u, 0u);
        w16(g_ctx, Z8P_NPD_CTX_GRID_D + 2u * gr, 3u);
        mock_grid_e(gr, 0x000Fu);
    }
    st = z8p_npd_state();
    z8p_test_cv = 2000000000ull;
    st->ll_have_prev = 1u;
    st->ll_prev_ts = z8p_test_cv - 200000ull;
    st->ll_prev_med_q8 = (cal_d >= 0) ? -2048 : 2048;
    z8p_npd_on_grid_done(NPD_CTX_VA_T);
    CHECK(st->active_redbox_frames == 0u,
          "05.15 sign-flip frame 1 must be vetoed rb=%u",
          st->active_redbox_frames);
    z8p_test_cv += 200000ull;
    z8p_npd_on_grid_done(NPD_CTX_VA_T);
    {
        uint32_t g0 = (g_cell_row[0] + 3u) * 29u + g_cell_col[0];
        CHECK(st->active_redbox_frames == 1u &&
              r16(g_ctx, Z8P_NPD_CTX_GRID_D + 2u * g0) == 1u,
              "05.15 same-sign frame 2 must rescue rb=%u D0=%u",
              st->active_redbox_frames,
              r16(g_ctx, Z8P_NPD_CTX_GRID_D + 2u * g0));
    }

    /* 10g: 05.15.00 NSH1 v6 120 Hz black-box lens_pos / lens_tgt recording */
    {
        uint8_t *img = z8p_npd_staging();
        const uint8_t *rec;
        mock_reset(24000000ull);
        mock_set_lens_id("", "Viltrox AF 135/1.8 LAB Z", 0x01CDu, 1u, 135u);
        mock_setup_layout(g_good_L, g_good_R, cal_d + 300, 0u);
        w32(g_lens, 0u, 12345u);
        w32(g_lens, 4u, 12500u);
        z8p_test_cv = 2000000000ull;
        z8p_npd_on_grid_done(NPD_CTX_VA_T);
        rec = ring_slot_ptr(img, 0u);
        CHECK(rs32(rec, Z8P_NPD_FR_LENS_POS) == 12345 &&
              rs32(rec, Z8P_NPD_FR_LENS_TGT) == 12500,
              "05.15 NSH1 v6 lens pos/tgt mismatch pos=%d tgt=%d",
              rs32(rec, Z8P_NPD_FR_LENS_POS), rs32(rec, Z8P_NPD_FR_LENS_TGT));
    }

    /* 10h: Hook #9 real encoder pos / target / drive_op supersede the VA. */
    {
        uint8_t *img = z8p_npd_staging();
        const uint8_t *rec;
        z8p_np2k_ipu_probe_t *ipp;
        uint32_t fl;
        mock_reset(24000000ull);
        mock_set_lens_id("", "Viltrox AF 135/1.8 LAB Z", 0x01CDu, 1u, 135u);
        mock_setup_layout(g_good_L, g_good_R, cal_d + 300, 0u);
        w32(g_lens, 0u, 12345u);
        w32(g_lens, 4u, 12500u);
        ipp = z8p_np2k_ipu_probe();
        CHECK(ipp != NULL, "05.16 H9 ipu probe unavailable");
        if (ipp != NULL) {
            ipp->h9_cur_pos = -4120;
            ipp->h9_tgt_pos = -3850;
            ipp->h9_drive_op = 3u;
            ipp->h9_seq = 1u;
            z8p_test_cv = 2000000000ull;
            z8p_npd_on_grid_done(NPD_CTX_VA_T);
            rec = ring_slot_ptr(img, 0u);
            fl = r32(rec, Z8P_NPD_FR_FLAGS);
            CHECK(rs32(rec, Z8P_NPD_FR_LENS_POS) == -4120 &&
                  rs32(rec, Z8P_NPD_FR_LENS_TGT) == -3850 &&
                  ((fl >> Z8P_NPD_FR_FLAG_OP_SHIFT) & 0xFu) == 3u &&
                  (fl & Z8P_NPD_FR_FLAG_STEP_MOVE) != 0u,
                  "05.16 H9 pos=%d tgt=%d flags=0x%x",
                  rs32(rec, Z8P_NPD_FR_LENS_POS),
                  rs32(rec, Z8P_NPD_FR_LENS_TGT), fl);
            ipp->h9_seq = 0u;
        }
    }

    /* 10i: Z-mount predictive chase op==1 frame is recorded (pos/tgt/op/STEP). */
    {
        z8p_np2k_ipu_probe_t *ipp = z8p_np2k_ipu_probe();
        const uint8_t *rec;
        uint32_t fl;
        mock_reset(24000000ull);
        mock_set_lens_id("", "Viltrox AF 135/1.8 LAB Z", 0x01CDu, 1u, 135u);
        mock_setup_layout(g_good_L, g_good_R, cal_d + 300, 0u);
        if (ipp != NULL) {
            ipp->h9_cur_pos = -4000; ipp->h9_tgt_pos = -5000;
            ipp->h9_drive_op = 1u; ipp->h9_seq = 2u;
            z8p_test_cv = 2000000000ull;
            z8p_npd_on_grid_done(NPD_CTX_VA_T);
            rec = ring_slot_ptr(z8p_npd_staging(), 0u);
            fl = r32(rec, Z8P_NPD_FR_FLAGS);
            CHECK(rs32(rec, Z8P_NPD_FR_LENS_TGT) == -5000 &&
                  ((fl >> Z8P_NPD_FR_FLAG_OP_SHIFT) & 0xFu) == 1u &&
                  (fl & Z8P_NPD_FR_FLAG_STEP_MOVE) != 0u,
                  "05.17 op1 tgt=%d flags=0x%x", rs32(rec, Z8P_NPD_FR_LENS_TGT), fl);
            ipp->h9_seq = 0u;
        }
    }

    /* 10j: AFSVC command cache (type/dir/amt/flag/spd) is recorded read-only. */
    {
        z8p_np2k_ipu_probe_t *ipp = z8p_np2k_ipu_probe();
        const uint8_t *rec;
        uint32_t fl;
        mock_reset(24000000ull);
        mock_set_lens_id("", "Viltrox AF 135/1.8 LAB Z", 0x01CDu, 1u, 135u);
        mock_setup_layout(g_good_L, g_good_R, cal_d + 300, 0u);
        mock_lens(12345, 12500);
        if (ipp != NULL) ipp->h9_seq = 0u;
        g_mock_servo_en = 1;
        w32(g_servo, 0u, (uint32_t)(-123456));
        w32(g_servo, 4u, 17420u);
        w32(g_servo, 12u, 7u);
        z8p_test_cv = 2000000000ull;
        z8p_npd_on_grid_done(NPD_CTX_VA_T);
        rec = ring_slot_ptr(z8p_npd_staging(), 0u);
        fl = r32(rec, Z8P_NPD_FR_FLAGS);
        CHECK(rs32(rec, Z8P_NPD_FR_LENS_TGT) == 17420 &&
              ((fl >> Z8P_NPD_FR_FLAG_OP_SHIFT) & 0xFu) == 7u &&
              (int32_t)((uint32_t)r16(rec, Z8P_NPD_FR_SERVO_VEL_LO) |
                        (fl & 0xFFFF0000u)) == -123456,
              "05.18 SERVO tgt=%d op=%u fl=0x%x",
              rs32(rec, Z8P_NPD_FR_LENS_TGT),
              (unsigned)((fl >> Z8P_NPD_FR_FLAG_OP_SHIFT) & 0xFu), fl);
        g_mock_servo_en = 0;
    }

    /* 10k: Hook #15 main servo op==3 guard (third-party fast primes only). */
    {
        z8p_npd_shadow_state_t *st;
        z8p_servo_out_arg_t arg;
        int32_t cmd[16];
        uint32_t op;
        uint32_t k;
        static const struct {
            uint32_t prof; uint32_t op_in; int32_t vel; int32_t def;
        } sc[7] = {
            { 0u, 3u, -604, 422 },
            { 2u, 3u, -604, 422 },
            { 2u, 3u, 870, 545 },
            { 2u, 3u, 800, 1536 },
            { 2u, 3u, 800, 1536 },
            { 2u, 3u, 800, 3840 },
            { 2u, 4u, 0, 545 },
        };
        mock_reset(24000000ull);
        st = z8p_npd_state();
        CHECK(st != NULL && st->magic == Z8P_NPD_STATE_MAGIC, "10k state");
        g_mock_servo_en = 1;
        for (k = 0u; k < 7u; k++) {
            uint32_t i;
            z8p_test_cv = 2000000000ull;
            st->op3_rev_ts = 0ull;
            st->op3_last_dir_ts = 0ull;
            st->op3_last_dir = 0;
            if (k == 3u) {
                st->op3_last_dir = 1;
                st->op3_last_dir_ts = z8p_test_cv - 200000ull;
            } else if (k == 4u) {
                st->op3_last_dir = -1;
                st->op3_last_dir_ts = z8p_test_cv - 200000ull;
            }
            st->lens_profile_id = sc[k].prof;
            st->ll_have_prev = 1u;
            st->ll_prev_ts = z8p_test_cv;
            st->ll_prev_med_q8 = sc[k].def;
            st->ll_brake_frames = 0u;
            st->ll_damp_frames = 0u;
            st->ll_lead_frames = 0u;
            for (i = 0u; i < 16u; i++) cmd[i] = 0x7777;
            cmd[0] = sc[k].vel;
            cmd[3] = (int32_t)sc[k].op_in;
            cmd[10] = sc[k].vel;
            if (k == 6u) cmd[1] = 15658;
            op = sc[k].op_in;
            arg.cmd = cmd;
            arg.drive_op = &op;
            w32(g_servo, 0u, 0x55555555u);
            w32(g_servo, 12u, 0x55555555u);
            z8p_servo_op3_guard_hook(&arg);
            if (k == 0u) {
                CHECK(cmd[0] == -604 && op == 3u && st->ll_brake_frames == 0u &&
                      st->ll_damp_frames == 0u && st->ll_lead_frames == 0u &&
                      r32(g_servo, 0u) == 0x55555555u,
                      "05.20 s1 nikkor bypass cmd0=%d op=%u", cmd[0], op);
            } else if (k == 1u) {
                CHECK(cmd[0] == 0 && cmd[3] == 4 && cmd[10] == 0 && op == 4u &&
                      r32(g_servo, 0u) == 0u && r32(g_servo, 12u) == 4u &&
                      st->ll_brake_frames == 1u && st->ll_damp_frames == 0u,
                      "05.20 s2 brake cmd0=%d op=%u brake=%u", cmd[0], op,
                      st->ll_brake_frames);
            } else if (k == 2u) {
                CHECK(cmd[0] == 0 && cmd[3] == 4 && cmd[10] == 0 && op == 4u &&
                      r32(g_servo, 0u) == 0u && r32(g_servo, 12u) == 4u &&
                      st->ll_damp_frames == 1u && st->ll_brake_frames == 0u,
                      "05.20 s3 damp cmd0=%d op=%u damp=%u", cmd[0], op,
                      st->ll_damp_frames);
            } else if (k == 3u) {
                CHECK(cmd[0] == 300 && cmd[10] == 300 && op == 3u &&
                      r32(g_servo, 0u) == 300u &&
                      st->ll_lead_frames == 1u && st->ll_brake_frames == 0u &&
                      st->ll_damp_frames == 0u,
                      "05.21 s3 3/8 lead cmd0=%d op=%u lead=%u", cmd[0], op,
                      st->ll_lead_frames);
            } else if (k == 4u) {
                CHECK(cmd[0] == 0 && cmd[3] == 4 && cmd[10] == 0 && op == 4u &&
                      st->ll_damp_frames == 1u && st->ll_lead_frames == 0u,
                      "05.21 s4 rev cooldown cmd0=%d op=%u damp=%u", cmd[0],
                      op, st->ll_damp_frames);
                z8p_test_cv += 400ull * 24000ull;
                st->ll_prev_ts = z8p_test_cv;
                cmd[0] = 800;
                cmd[10] = 800;
                cmd[3] = 3;
                op = 3u;
                st->ll_lead_frames = 0u;
                st->ll_damp_frames = 0u;
                z8p_servo_op3_guard_hook(&arg);
                CHECK(cmd[0] == 300 && cmd[10] == 300 && op == 3u &&
                      r32(g_servo, 0u) == 300u &&
                      st->ll_lead_frames == 1u && st->ll_damp_frames == 0u,
                      "05.21 s4b cooldown expired cmd0=%d op=%u lead=%u",
                      cmd[0], op, st->ll_lead_frames);
            } else if (k == 5u) {
                CHECK(cmd[0] == 400 && cmd[10] == 400 && op == 3u &&
                      r32(g_servo, 0u) == 400u &&
                      st->ll_lead_frames == 1u && st->ll_brake_frames == 0u &&
                      st->ll_damp_frames == 0u,
                      "05.21 s5 far lead cmd0=%d op=%u lead=%u", cmd[0], op,
                      st->ll_lead_frames);
            } else {
                CHECK(cmd[0] == 0 && cmd[1] == 15658 && cmd[3] == 4 &&
                      cmd[10] == 0 && op == 4u &&
                      r32(g_servo, 0u) == 0x55555555u &&
                      st->ll_brake_frames == 0u && st->ll_damp_frames == 0u &&
                      st->ll_lead_frames == 0u,
                      "05.20 s5 op4 passthrough cmd0=%d op=%u", cmd[0], op);
            }
        }
        g_mock_servo_en = 0;
    }

    /* 10l: 0x40E0E530 / 0x40E0F258 exit guard: cmd[] is only 24 bytes, so
     * cmd[3] / cmd[10] canaries must survive every branch. */
    {
        z8p_npd_shadow_state_t *st;
        z8p_servo_out_arg_t arg;
        int32_t cmd[16], want[16];
        uint32_t op, k, i;
        static const struct {
            uint32_t prof; uint32_t op_in; int32_t vel; int32_t def;
            int32_t last_dir; int32_t vel_out; uint32_t op_out;
            uint32_t brake; uint32_t damp; uint32_t lead;
        } sc[9] = {
            { 0u, 3u, -604, 422, 0, -604, 3u, 0u, 0u, 0u },  /* Nikkor     */
            { 0u, 4u, 0, 422, 0, 0, 4u, 0u, 0u, 0u },        /* Nikkor op4 */
            { 2u, 3u, -604, 422, 0, 0, 4u, 1u, 0u, 0u },     /* wrong way  */
            { 1u, 3u, 870, 545, 0, 0, 4u, 0u, 1u, 0u },      /* <4 px      */
            { 2u, 3u, 800, 1536, -1, 0, 4u, 0u, 1u, 0u },    /* rev <12 px */
            { 2u, 3u, 800, 1536, 1, 300, 3u, 0u, 0u, 1u },   /* 4..12 px   */
            { 2u, 3u, 800, 3072, 1, 400, 3u, 0u, 0u, 1u },   /* ==12 px    */
            { 2u, 3u, 800, 3840, 0, 400, 3u, 0u, 0u, 1u },   /* >12 px     */
            { 2u, 4u, 0, 545, 0, 0, 4u, 0u, 0u, 0u },        /* op4 pass   */
        };
        mock_reset(24000000ull);
        st = z8p_npd_state();
        g_mock_servo_en = 1;
        for (k = 0u; k < 9u; k++) {
            z8p_test_cv = 2000000000ull + (uint64_t)k;
            st->op3_rev_ts = 0ull;
            st->op3_last_dir = sc[k].last_dir;
            st->op3_last_dir_ts = (sc[k].last_dir != 0)
                                      ? z8p_test_cv - 200000ull : 0ull;
            st->lens_profile_id = sc[k].prof;
            st->ll_have_prev = 1u;
            st->ll_prev_ts = z8p_test_cv;
            st->ll_prev_med_q8 = sc[k].def;
            st->ll_brake_frames = 0u;
            st->ll_damp_frames = 0u;
            st->ll_lead_frames = 0u;
            st->last_servo_op = 0xFu;
            st->last_servo_ts = 0ull;
            for (i = 0u; i < 16u; i++) cmd[i] = 0x7777;
            cmd[0] = sc[k].vel;
            cmd[3] = (int32_t)0x5A5A5A5Au;
            cmd[10] = (int32_t)0xDEADBEEFu;
            memcpy(want, cmd, sizeof(want));
            want[0] = sc[k].vel_out;
            op = sc[k].op_in;
            arg.cmd = cmd;
            arg.drive_op = &op;
            w32(g_servo, 0u, 0x55555555u);
            w32(g_servo, 12u, 0x55555555u);
            z8p_servo_op3_guard_e530_hook(&arg);
            CHECK(memcmp(cmd, want, sizeof(cmd)) == 0 && op == sc[k].op_out,
                  "e530 case %u cmd0=%d cmd3=%#x cmd10=%#x op=%u", k, cmd[0],
                  (uint32_t)cmd[3], (uint32_t)cmd[10], op);
            CHECK(st->ll_brake_frames == sc[k].brake &&
                  st->ll_damp_frames == sc[k].damp &&
                  st->ll_lead_frames == sc[k].lead,
                  "e530 case %u brake=%u damp=%u lead=%u", k,
                  st->ll_brake_frames, st->ll_damp_frames,
                  st->ll_lead_frames);
            CHECK(st->last_servo_op == sc[k].op_out &&
                  st->last_servo_ts == z8p_test_cv,
                  "e530 case %u last_servo_op=%u", k, st->last_servo_op);
            CHECK(r32(g_servo, 12u) == 0x55555555u &&
                  r32(g_servo, 0u) ==
                      ((sc[k].brake + sc[k].damp + sc[k].lead != 0u)
                           ? (uint32_t)sc[k].vel_out : 0x55555555u),
                  "e530 case %u servo vel=%#x op=%#x", k, r32(g_servo, 0u),
                  r32(g_servo, 12u));
        }

        /* FTZ mount (3) selects step op 2; exact 24-byte cmd for ASan. */
        {
            int32_t small[6] = { -604, 1, 2, 3, 4, 5 };
            mock_set_lens_id("", "Viltrox AF 135/1.8 LAB Z", 0x01CDu, 3u, 135u);
            st->lens_profile_id = Z8P_NPD_LENS_PROF_VILTROX_135;
            st->ll_prev_ts = z8p_test_cv;
            st->ll_prev_med_q8 = 422;
            op = 3u;
            arg.cmd = small;
            arg.drive_op = &op;
            z8p_servo_op3_guard_e530_hook(&arg);
            CHECK(small[0] == 0 && small[3] == 3 && small[5] == 5 &&
                  op == 2u && st->last_servo_op == 2u,
                  "e530 FTZ step op=%u cmd0=%d", op, small[0]);
        }
        g_mock_lens_id_en = 0;
        g_mock_servo_en = 0;
    }

    /* 10m: frame flags prefer a fresh (<=60 ms) guard drive_op over the
     * 0xA037DB94C word, and fall back once it is stale. */
    {
        z8p_np2k_ipu_probe_t *ipp = z8p_np2k_ipu_probe();
        z8p_npd_shadow_state_t *st;
        uint32_t k;
        for (k = 0u; k < 2u; k++) {
            uint32_t fl;
            mock_reset(24000000ull);
            mock_setup_layout(g_good_L, g_good_R, cal_d + 300, 0u);
            if (ipp != NULL) ipp->h9_seq = 0u;
            st = z8p_npd_state();
            g_mock_servo_en = 1;
            w32(g_servo, 4u, 17420u);
            w32(g_servo, 12u, 7u);
            z8p_test_cv = 2000000000ull;
            st->last_servo_op = 3u;
            st->last_servo_ts = z8p_test_cv - ((k == 0u) ? 10u : 61u) * 24000ull;
            z8p_npd_on_grid_done(NPD_CTX_VA_T);
            fl = r32(ring_slot_ptr(z8p_npd_staging(), 0u), Z8P_NPD_FR_FLAGS);
            CHECK(((fl >> Z8P_NPD_FR_FLAG_OP_SHIFT) & 0xFu) ==
                      ((k == 0u) ? 3u : 7u),
                  "10m case %u flags=0x%x", k, fl);
            g_mock_servo_en = 0;
        }
    }

    printf("NPD 05.12 clean 1.0x optical truth & D==1 full-speed rescue PASS\n");
    printf("NPD 05.15 anti-bokeh consensus & flip-veto & v6 step-resp PASS\n");
}

/* ------------------------------------------------------------------ */
/* Test 10: 05.29.00 S1 Active Eye-Center Single-Cell Selection       */
/* ------------------------------------------------------------------ */
#define S1T_BASE      0xA03700000ull
#define S1T_BYTES     0x100000u
#define S1T_SCTX      0xA037D9650ull
#define S1T_U         0xA037DBF50ull
#define S1T_U_OTHER   0xA037DBF90ull
#define S1T_PKT       0xA037DC400ull
#define S1T_PKT_B     0xA037DC800ull
#define S1T_LENS      0xA037DC500ull
#define S1T_CTX24     0xA037DF350ull
#define S1T_XOPT      0xA037E0000ull
#define S1T_XIPU      0xA037E1000ull
#define S1T_GDEF      0xA037E2000ull
#define S1T_GST       0xA037E3000ull
#define S1T_GCH       0xA037E4000ull
#define S1T_P90       0xA037E5000ull
#define S1T_CHTBL     0xA037E6000ull

_Alignas(4096) static uint8_t g_s1_mem[S1T_BYTES];
static uint64_t g_s1_conv_lens;
static int32_t g_s1_conv_dku;
static uint32_t g_s1_conv_calls;

static void *s1t_map(uint64_t va)
{
    if (va < S1T_BASE || va >= S1T_BASE + S1T_BYTES) return NULL;
    return g_s1_mem + (size_t)(va - S1T_BASE);
}

static uint8_t *s1p(uint64_t va)
{
    return g_s1_mem + (size_t)(va - S1T_BASE);
}

static int32_t s1t_conv(uint64_t lens, int32_t d_ku, int32_t *out)
{
    g_s1_conv_lens = lens;
    g_s1_conv_dku = d_ku;
    g_s1_conv_calls++;
    *out = d_ku * 7 + 5;
    return 1;
}

static int32_t s1t_conv_fail(uint64_t lens, int32_t d_ku, int32_t *out)
{
    (void)lens; (void)d_ku; (void)out;
    return 0;
}

static void s1t_env(uint64_t cand_b)
{
    z8p_s1_host_env_t env;
    memset(&env, 0, sizeof(env));
    env.conv = s1t_conv;
    env.map = s1t_map;
    env.cand_b_pkt_va = cand_b;
    z8p_s1_set_host_env(&env);
}

/* Geometry: col_pitch 64, col_w 64, x0 100, y0 200, row_shift_64 2
 * (y0_shift 192, y0_eff 392).  Box centre (430, 1468) -> col 5 / row 4 ->
 * idx_A 121.  def 123456, Bank-0 ch_best_focus 3456 (pkt+8 = 99999 decoy). */
#define S1T_IDX 121u
#define S1T_CX  430
#define S1T_CY  1468
#define S1T_STOCK 777
#define S1T_HCAP 1000

static void s1t_setup(uint32_t area_sel, uint32_t subj_det, uint32_t eye_idx,
                      uint32_t st_eye)
{
    uint8_t *m = g_s1_mem;
    uint32_t b;
    memset(g_s1_mem, 0, sizeof(g_s1_mem));
    mock_reset(24000000ull);
    s1t_env(0ull);
    g_s1_conv_calls = 0u;

    w64(s1p(S1T_CTX24), 0x50u, S1T_U);
    w32(s1p(S1T_U), 0x04u, (uint32_t)S1T_STOCK);
    w32(s1p(S1T_U), 0x08u, (uint32_t)S1T_STOCK);
    w32(s1p(S1T_PKT), 0x08u, 99999u);
    w32(s1p(S1T_PKT), 0x0Cu, (uint32_t)S1T_HCAP);

    w32(s1p(S1T_SCTX), 0x10u, area_sel);
    w32(s1p(S1T_SCTX), 0x40u, 64u);
    w32(s1p(S1T_SCTX), 0x44u, 64u);
    w32(s1p(S1T_SCTX), 0x48u, 100u);
    w32(s1p(S1T_SCTX), 0x4Cu, 200u);
    w64(s1p(S1T_SCTX), 0x88u, S1T_XOPT);
    w64(s1p(S1T_SCTX), 0x90u, S1T_P90);
    w64(s1p(S1T_SCTX), 0xA0u, S1T_XIPU);
    w64(s1p(S1T_SCTX), 0xE8u, S1T_GDEF);
    w64(s1p(S1T_SCTX), 0xF0u, S1T_GST);
    w64(s1p(S1T_SCTX), 0xF8u, S1T_GCH);

    w32(s1p(S1T_XOPT), 0x148u, subj_det);
    w32(s1p(S1T_XOPT), 0x64u, 2u);

    w32(s1p(S1T_XIPU), 0x14u, eye_idx);
    w16(s1p(S1T_XIPU), 0x8Cu, 0u);
    /* Eye 1 box @0x60, Eye 2 box @0x74, Head box @0x24: centre + w/h. */
    for (b = 0u; b < 3u; b++) {
        static const uint32_t bo[3] = { 0x60u, 0x74u, 0x24u };
        w16(s1p(S1T_XIPU), bo[b] + 0u, (uint32_t)S1T_CX);
        w16(s1p(S1T_XIPU), bo[b] + 2u, (uint32_t)S1T_CY);
        w16(s1p(S1T_XIPU), bo[b] + 4u, 100u);
        w16(s1p(S1T_XIPU), bo[b] + 6u, 100u);
    }
    /* Head: w@0x28 h@0x2A (box 0x24 + 4/6) - same slots as above. */

    /* S1-W: every neighbour cell invalid unless a test enables it. */
    for (b = 0u; b < 493u; b++) w32(s1p(S1T_GDEF), 4u * b, 0x7FFFFFFFu);
    w32(s1p(S1T_GDEF), 4u * S1T_IDX, 123456u);
    w16(s1p(S1T_GST), 2u * S1T_IDX, st_eye);
    w16(s1p(S1T_GCH), 2u * S1T_IDX, 2u);
    w64(s1p(S1T_P90), 0u, S1T_CHTBL);
    w16(s1p(S1T_CHTBL), 0u, 10u);
    w32(s1p(S1T_CHTBL), 2u * 0x3BCu + 0x50u, 3456u);
    w32(s1p(S1T_CHTBL), 1u * 0x3BCu + 0x50u, 111u);
    (void)m;
}

static int32_t s1t_u4(void) { return (int32_t)r32(s1p(S1T_U), 0x04u); }
static int32_t s1t_u8(void) { return (int32_t)r32(s1p(S1T_U), 0x08u); }

static void s1t_run(int32_t lead)
{
    z8p_s1_on_traw_done(S1T_PKT, S1T_LENS, S1T_CTX24, lead);
}

static int s1t_untouched(void)
{
    return s1t_u4() == S1T_STOCK && s1t_u8() == S1T_STOCK;
}

/* S1-W helpers: grid cell (c, r) with calibrated defocus `cal` (ch idx 2,
 * bias 3456) and gate state `stc`; eye boxes re-centred on (cx, cy). */
static void s1t_cell(int c, int r, int32_t cal, uint32_t stc)
{
    uint32_t idx = (uint32_t)(r * 29 + c);
    w32(s1p(S1T_GDEF), 4u * idx, (uint32_t)(cal + 3456));
    w16(s1p(S1T_GST), 2u * idx, stc);
    w16(s1p(S1T_GCH), 2u * idx, 2u);
}

static void s1t_cell_inv(int c, int r)
{
    w32(s1p(S1T_GDEF), 4u * (uint32_t)(r * 29 + c), 0x7FFFFFFFu);
}

static void s1t_boxes(int32_t cx, int32_t cy)
{
    uint32_t b;
    static const uint32_t bo[3] = { 0x60u, 0x74u, 0x24u };
    for (b = 0u; b < 3u; b++) {
        w16(s1p(S1T_XIPU), bo[b] + 0u, (uint32_t)(uint16_t)cx);
        w16(s1p(S1T_XIPU), bo[b] + 2u, (uint32_t)(uint16_t)cy);
    }
}

/* Eye at col 14 / row 8 near the bottom of the row-8 stripe: cx 1028 (ex 0),
 * cy 2887 -> r_eye 8; row 8 centre y 2744 (aey 143), row 9 centre y 3032
 * (aey 145) - both inside ry 240, row 10 / row 7 excluded. */
#define S1T_WCX 1028
#define S1T_WCY 2887

static void test_s1w_fusion(void)
{
    z8p_npd_shadow_state_t *st;
    uint32_t subj;

    /* People (1) / Animal (2) / Auto (0) / Bird (5) eye all apply. */
    for (subj = 0u; subj < 6u; subj++) {
        if (subj == 3u || subj == 4u) continue;
        s1t_setup(3u, subj, 1u, 0u);
        st = z8p_npd_state();
        s1t_run(-300);
        CHECK(!s1t_untouched() && st->s1_applied_eye == 1u &&
              st->s1_applied_head == 0u,
              "s1w eye subj=%u applied=%u", subj, st->s1_applied_eye);
    }

    /* Eye in the 2/3 vertical gap: both adjacent rows fuse with equal weight
     * -> (10000 + 12000) / 2 = 11000 -> d_ku 11. */
    s1t_setup(3u, 1u, 1u, 0u);
    st = z8p_npd_state();
    s1t_boxes(S1T_WCX, S1T_WCY);
    s1t_cell(14, 8, 10000, 0u);
    s1t_cell(14, 9, 12000, 0u);
    s1t_run(0);
    CHECK(!s1t_untouched() && g_s1_conv_dku == 11 && st->s1_fused_multi == 1u &&
          st->s1_applied_eye == 1u,
          "s1w gap fuse dku=%d multi=%u", g_s1_conv_dku, st->s1_fused_multi);

    /* Row 10 (two bands away) is outside ry: must not contribute. */
    s1t_setup(3u, 1u, 1u, 0u);
    st = z8p_npd_state();
    s1t_boxes(S1T_WCX, S1T_WCY);
    s1t_cell(14, 8, 10000, 0u);
    s1t_cell(14, 10, 20000, 0u);
    s1t_run(0);
    CHECK(g_s1_conv_dku == 10 && st->s1_fused_multi == 0u,
          "s1w far row excluded dku=%d multi=%u", g_s1_conv_dku,
          st->s1_fused_multi);

    /* Eye centre cell invalid (st=3), valid neighbour in reach rescues. */
    s1t_setup(3u, 1u, 1u, 0u);
    st = z8p_npd_state();
    s1t_boxes(S1T_WCX, S1T_WCY);
    s1t_cell(14, 8, 10000, 3u);
    s1t_cell(14, 9, 14000, 0u);
    s1t_run(0);
    CHECK(!s1t_untouched() && g_s1_conv_dku == 14 && st->s1_fb_st == 0u &&
          st->s1_applied_eye == 1u && st->s1_fused_multi == 0u,
          "s1w neighbour rescue dku=%d fb_st=%u", g_s1_conv_dku, st->s1_fb_st);

    /* Foreground hijack: chest at delta 50000 > 24000 is rejected. */
    s1t_setup(3u, 1u, 1u, 0u);
    st = z8p_npd_state();
    s1t_boxes(S1T_WCX, S1T_WCY);
    s1t_cell(14, 8, 10000, 0u);
    s1t_cell(14, 9, -40000, 0u);
    s1t_run(0);
    CHECK(g_s1_conv_dku == 10 && st->s1_fused_multi == 0u &&
          st->s1_applied_eye == 1u,
          "s1w chest hijack dku=%d multi=%u", g_s1_conv_dku,
          st->s1_fused_multi);

    /* Mid-range depth difference (12000 < delta <= 24000) is down-weighted but
     * still fuses; result lies strictly between the two cells. */
    s1t_setup(3u, 1u, 1u, 0u);
    st = z8p_npd_state();
    s1t_boxes(S1T_WCX, S1T_WCY);
    s1t_cell(14, 8, 10000, 0u);
    s1t_cell(14, 9, 30000, 0u);
    s1t_run(0);
    CHECK(g_s1_conv_dku > 10 && g_s1_conv_dku < 30 && st->s1_fused_multi == 1u,
          "s1w mid depth dku=%d multi=%u", g_s1_conv_dku, st->s1_fused_multi);

    /* Bird Head fallthrough: eye_idx 1 with w == 0 -> compact head @0x24. */
    s1t_setup(3u, 5u, 1u, 0u);
    st = z8p_npd_state();
    w16(s1p(S1T_XIPU), 0x64u, 0u);
    w16(s1p(S1T_XIPU), 0x28u, 0x100u);
    w16(s1p(S1T_XIPU), 0x2Au, 0x80u);
    s1t_run(-300);
    CHECK(s1t_u4() == 998 && st->s1_applied_head == 1u &&
          st->s1_applied_eye == 0u,
          "s1w bird head fallthrough head=%u eye=%u", st->s1_applied_head,
          st->s1_applied_eye);
    /* Non-Bird with invalid eye box does NOT fall to the head. */
    s1t_setup(3u, 1u, 1u, 0u);
    st = z8p_npd_state();
    w16(s1p(S1T_XIPU), 0x64u, 0u);
    s1t_run(-300);
    CHECK(s1t_untouched() && st->s1_byp_nobox == 1u,
          "s1w people invalid eye must bypass");

    /* row_shift_64 mask. */
    s1t_setup(3u, 5u, 1u, 0u);
    st = z8p_npd_state();
    s1t_run(-300);
    CHECK(st->s1_row_shift_mask == (1u << 2), "s1w mask=%x",
          st->s1_row_shift_mask);
    w32(s1p(S1T_XOPT), 0x64u, 5u);
    s1t_run(-300);
    CHECK(st->s1_row_shift_mask == ((1u << 2) | (1u << 5)), "s1w mask2=%x",
          st->s1_row_shift_mask);

    /* All gated cells invalid (st > 1 or sentinel) -> clean fallback. */
    s1t_setup(3u, 1u, 1u, 3u);
    st = z8p_npd_state();
    s1t_boxes(S1T_WCX, S1T_WCY);
    s1t_cell(14, 8, 10000, 2u);
    s1t_cell(14, 9, 12000, 3u);
    s1t_run(-300);
    CHECK(s1t_untouched() && st->s1_fb_st == 1u && g_s1_conv_calls == 0u,
          "s1w all gated st fb_st=%u", st->s1_fb_st);
    s1t_cell_inv(14, 8);
    s1t_cell_inv(14, 9);
    s1t_run(-300);
    CHECK(s1t_untouched() && st->s1_fb_inv == 1u && g_s1_conv_calls == 0u,
          "s1w all sentinel fb_inv=%u", st->s1_fb_inv);
}

static void test_s1_eye_single_cell(void)
{
    z8p_npd_shadow_state_t *st;
    int32_t steps_q8, total, steps_tr, exp_t;

    /* Expected: raw_cal = 123456 - 3456 = 120000 -> d_ku 120 -> q8 845. */
    steps_q8 = 120 * 7 + 5;

    /* (a) Single-Point area_sel 0 and 8: 100 % bypass. */
    s1t_setup(0u, 5u, 1u, 0u);
    st = z8p_npd_state();
    s1t_run(-300);
    CHECK(s1t_untouched() && st->s1_byp_sp == 1u && st->s1_calls == 1u &&
          st->s1_applied_eye == 0u && g_s1_conv_calls == 0u,
          "s1 area_sel=0 byp_sp=%u calls=%u", st->s1_byp_sp, st->s1_calls);
    w32(s1p(S1T_SCTX), 0x10u, 8u);
    s1t_run(-300);
    CHECK(s1t_untouched() && st->s1_byp_sp == 2u && g_s1_conv_calls == 0u,
          "s1 area_sel=8 byp_sp=%u", st->s1_byp_sp);
    w32(s1p(S1T_SCTX), 0x10u, 7u);
    s1t_run(-300);
    CHECK(!s1t_untouched() && st->s1_applied_eye == 1u,
          "s1 area_sel=7 must activate");

    /* (b) Candidate B pkt and u != u_cand_a bypass. */
    s1t_setup(3u, 5u, 1u, 0u);
    st = z8p_npd_state();
    s1t_env(S1T_PKT_B);
    w32(s1p(S1T_PKT_B), 0x08u, 99999u);
    w32(s1p(S1T_PKT_B), 0x0Cu, (uint32_t)S1T_HCAP);
    z8p_s1_on_traw_done(S1T_PKT_B, S1T_LENS, S1T_CTX24, -300);
    CHECK(s1t_untouched() && st->s1_calls == 1u && st->s1_applied_eye == 0u &&
          g_s1_conv_calls == 0u, "s1 cand_b not bypassed");
    s1t_env(0ull);
    w32(s1p(S1T_U_OTHER), 0x04u, (uint32_t)S1T_STOCK);
    w32(s1p(S1T_U_OTHER), 0x08u, (uint32_t)S1T_STOCK);
    w64(s1p(S1T_CTX24), 0x50u, S1T_U_OTHER);
    s1t_run(-300);
    CHECK(s1t_untouched() && (int32_t)r32(s1p(S1T_U_OTHER), 4u) == S1T_STOCK &&
          (int32_t)r32(s1p(S1T_U_OTHER), 8u) == S1T_STOCK &&
          st->s1_applied_eye == 0u && g_s1_conv_calls == 0u,
          "s1 u != cand_a not bypassed");

    /* (c) Bird Eye, Bank-0 ch_best_focus, row_shift_64 != 0. */
    s1t_setup(3u, 5u, 1u, 0u);
    st = z8p_npd_state();
    s1t_run(-300);
    total = steps_q8 - 300;                 /* 545 */
    exp_t = S1T_HCAP - total / 256;         /* trunc0 */
    CHECK(s1t_u4() == exp_t && s1t_u8() == exp_t && exp_t == 998 &&
          g_s1_conv_dku == 120 && g_s1_conv_lens == S1T_LENS &&
          st->s1_applied_eye == 1u && st->s1_applied_head == 0u &&
          st->s1_delta_abs_sum == (uint32_t)(exp_t - S1T_STOCK),
          "s1 bird eye u4=%d u8=%d exp=%d dku=%d sum=%u", s1t_u4(), s1t_u8(),
          exp_t, g_s1_conv_dku, st->s1_delta_abs_sum);
    /* Negative total: truncate toward zero (-655/256 -> -2; -155/256 -> 0). */
    s1t_setup(3u, 5u, 1u, 0u);
    st = z8p_npd_state();
    s1t_run(-1500);
    total = steps_q8 - 1500;                /* -655 */
    steps_tr = total / 256;
    CHECK(total == -655 && steps_tr == -2 && s1t_u4() == S1T_HCAP - steps_tr &&
          s1t_u8() == S1T_HCAP - steps_tr, "s1 trunc0 neg u4=%d", s1t_u4());
    s1t_setup(3u, 5u, 1u, 0u);
    s1t_run(-1000);
    total = steps_q8 - 1000;                /* -155 */
    CHECK(total / 256 == 0 && s1t_u4() == S1T_HCAP && s1t_u8() == S1T_HCAP,
          "s1 trunc0 small neg u4=%d", s1t_u4());
    /* Bank-0 index out of live_cnt -> pkt+8 fallback (99999). */
    s1t_setup(3u, 5u, 1u, 0u);
    w16(s1p(S1T_CHTBL), 0u, 2u);            /* ch_idx 2 >= 2 */
    s1t_run(0);
    CHECK(g_s1_conv_dku == (123456 - 99999) / 1000,
          "s1 ch fallback dku=%d", g_s1_conv_dku);
    /* Conversion failure -> untouched + fb_inv. */
    s1t_setup(3u, 5u, 1u, 0u);
    st = z8p_npd_state();
    {
        z8p_s1_host_env_t env;
        memset(&env, 0, sizeof(env));
        env.conv = s1t_conv_fail;
        env.map = s1t_map;
        z8p_s1_set_host_env(&env);
    }
    s1t_run(0);
    CHECK(s1t_untouched() && st->s1_fb_inv == 1u, "s1 conv fail");

    /* (d) People Eye (subj 2, eye_idx 2, st 1). */
    s1t_setup(3u, 2u, 2u, 1u);
    st = z8p_npd_state();
    s1t_run(-300);
    CHECK(s1t_u4() == 998 && s1t_u8() == 998 && st->s1_applied_eye == 1u &&
          st->s1_applied_head == 0u, "s1 people eye u4=%d eye=%u", s1t_u4(),
          st->s1_applied_eye);

    /* (e) Head: Bird compact w=0x160 applies; 0x161 / People bypass. */
    s1t_setup(3u, 5u, 0u, 0u);
    st = z8p_npd_state();
    w16(s1p(S1T_XIPU), 0x28u, 0x160u);
    w16(s1p(S1T_XIPU), 0x2Au, 0x80u);
    s1t_run(-300);
    CHECK(s1t_u4() == 998 && s1t_u8() == 998 && st->s1_applied_head == 1u &&
          st->s1_applied_eye == 0u, "s1 bird head 0x160 u4=%d head=%u",
          s1t_u4(), st->s1_applied_head);
    s1t_setup(3u, 5u, 0u, 0u);
    st = z8p_npd_state();
    w16(s1p(S1T_XIPU), 0x28u, 0x161u);
    w16(s1p(S1T_XIPU), 0x2Au, 0x80u);
    s1t_run(-300);
    CHECK(s1t_untouched() && st->s1_byp_nobox == 1u &&
          st->s1_applied_head == 0u, "s1 bird wide head 0x161 not bypassed");
    s1t_setup(3u, 2u, 0u, 0u);
    st = z8p_npd_state();
    w16(s1p(S1T_XIPU), 0x28u, 0x120u);
    w16(s1p(S1T_XIPU), 0x2Au, 0x80u);
    s1t_run(-300);
    CHECK(s1t_untouched() && st->s1_byp_nobox == 1u &&
          st->s1_applied_head == 0u, "s1 people head not bypassed");

    /* (f) Fallbacks. */
    s1t_setup(3u, 5u, 1u, 2u);
    st = z8p_npd_state();
    s1t_run(-300);
    CHECK(s1t_untouched() && st->s1_fb_st == 1u, "s1 st_eye=2");
    s1t_setup(3u, 5u, 1u, 3u);
    st = z8p_npd_state();
    s1t_run(-300);
    CHECK(s1t_untouched() && st->s1_fb_st == 1u, "s1 st_eye=3");
    s1t_setup(3u, 5u, 1u, 0u);
    st = z8p_npd_state();
    w32(s1p(S1T_GDEF), 4u * S1T_IDX, 0x7FFFFFFFu);
    s1t_run(-300);
    CHECK(s1t_untouched() && st->s1_fb_inv == 1u && st->s1_fb_st == 0u,
          "s1 def_eye sentinel");
    s1t_setup(3u, 5u, 1u, 0u);
    st = z8p_npd_state();
    w32(s1p(S1T_U), 0x08u, 0x7FFFFFFFu);
    s1t_run(-300);
    CHECK(s1t_u4() == S1T_STOCK && s1t_u8() == 0x7FFFFFFF &&
          st->s1_fb_inv == 1u && g_s1_conv_calls == 0u,
          "s1 stock_traw sentinel");

    /* (g) Whole-box mode. */
    s1t_setup(3u, 5u, 1u, 0u);
    st = z8p_npd_state();
    w16(s1p(S1T_XIPU), 0x8Cu, 1u);
    s1t_run(-300);
    CHECK(s1t_untouched() && st->s1_byp_nobox == 1u &&
          st->s1_applied_eye == 0u, "s1 whole-box not bypassed");

    /* Out-of-DDR / misaligned guards never touch memory. */
    s1t_setup(3u, 5u, 1u, 0u);
    st = z8p_npd_state();
    z8p_s1_on_traw_done(S1T_PKT + 2ull, S1T_LENS, S1T_CTX24, -300);
    z8p_s1_on_traw_done(0x10000000ull, S1T_LENS, S1T_CTX24, -300);
    CHECK(s1t_untouched() && st->s1_calls == 2u, "s1 pkt guard");

    test_s1w_fusion();

    z8p_s1_set_host_env(NULL);
    printf("NPD 05.29 S1-W eye-center distance-weighted fusion PASS\n");
}

/* ------------------------------------------------------------------ */
/* v4.1 #2: eye-guided window weighting                               */
/* ------------------------------------------------------------------ */
static void test_p23_eye_weighting(void)
{
    z8p_npd_shadow_state_t *st;
    uint32_t w, l;

#ifdef Z8_NPD_MODEL_V4
    /* Bimodal patch: windows 0..7 peak at lag 20, 8..15 at lag 44. */
    {
        static z8_npd_frame_out_t a, b;
        z8_npd_prior_t pr;
        uint8_t g_plain[65], g_eye[65], agr[16];

        memset(&a, 0, sizeof(a));
        for (w = 0u; w < 16u; w++) {
            int pk = (w < 8u) ? 20 : 44;
            a.quality[w] = 200u;
            for (l = 0u; l < 65u; l++) {
                int d = iabs32((int32_t)l - pk);
                a.score_single[w][l] = (uint8_t)((d < 5) ? 220 - 40 * d : 0);
            }
        }
        b = a;
        memset(&pr, 0, sizeof(pr));
        pr.magic = Z8_NPD_PRIOR_MAGIC;
        pr.use_win_weight = 1u;
        for (w = 0u; w < 16u; w++) pr.win_weight_q7[w] = (w < 8u) ? 224u : 80u;
        z8_npd_stage_b_v4_prepare(&a, g_plain, agr);
        z8_npd_stage_b_v4_prepare_guided(&b, g_eye, agr, &pr);
        CHECK(g_eye[20] > g_plain[20] && g_eye[44] < g_plain[44] &&
              g_eye[20] > g_eye[44],
              "p23 eye shift near=%u/%u far=%u/%u", g_plain[20], g_eye[20],
              g_plain[44], g_eye[44]);
        CHECK(memcmp(a.quality, b.quality, sizeof(a.quality)) == 0,
              "p23 quality mutated");
    }
#endif

    /* Full inference: clean (quality >= 224) windows stay bit-identical. */
    {
        static z8_npd_frame_out_t plain, eye;
        compute_same_curve_ref(g_good_L, g_good_R, &plain);
        memset(&g_ref_ws.prior, 0, sizeof(g_ref_ws.prior));
        g_ref_ws.prior.magic = Z8_NPD_PRIOR_MAGIC;
        g_ref_ws.prior.use_win_weight = 1u;
        for (w = 0u; w < 16u; w++)
            g_ref_ws.prior.win_weight_q7[w] = (w < 4u) ? 224u : 80u;
        compute_same_curve_ref(g_good_L, g_good_R, &eye);
        for (w = 0u; w < 16u; w++) {
            CHECK(eye.quality[w] == plain.quality[w], "p23 quality %u", w);
            if (plain.quality[w] < 224u) continue;
            CHECK(memcmp(eye.score_fused[w], plain.score_fused[w], 65u) == 0 &&
                  eye.disp_fused_q8[w] == plain.disp_fused_q8[w],
                  "p23 clean window %u degraded", w);
        }
    }

    /* Hook #14 gating: fresh + near -> guided; stale / far / none -> not.
     * The mock patch is grid rows 9..12, cols 13..16. */
    mock_reset(24000000ull);
    mock_setup_layout(g_good_L, g_good_R, 0, 0u);
    st = z8p_npd_state();
    z8p_test_cv = 2000000000ull;
    st->s1_eye_r = 10u;
    st->s1_eye_c = 14u;
    st->s1_eye_src = 1u;
    st->s1_eye_ts = z8p_test_cv;
    z8p_npd_on_grid_done(NPD_CTX_VA_T);
    CHECK(st->npd_eye_guided_frames == 1u, "p23 eye guided=%u",
          st->npd_eye_guided_frames);
    st->s1_eye_ts = z8p_test_cv - 121ull * 24000ull;
    z8p_npd_on_grid_done(NPD_CTX_VA_T);
    st->s1_eye_ts = z8p_test_cv;
    st->s1_eye_r = 0u;
    st->s1_eye_c = 0u;
    z8p_npd_on_grid_done(NPD_CTX_VA_T);
    st->s1_eye_src = 0u;
    z8p_npd_on_grid_done(NPD_CTX_VA_T);
    CHECK(st->npd_eye_guided_frames == 1u, "p23 stale/far/none guided=%u",
          st->npd_eye_guided_frames);

    /* S1 hook publishes the eye cell; Single-Point clears it. */
    s1t_setup(3u, 1u, 1u, 0u);
    st = z8p_npd_state();
    s1t_run(-300);
    CHECK(st->s1_eye_src == 1u && st->s1_eye_c == 5u && st->s1_eye_r == 4u,
          "p23 s1 publish src=%u c=%u r=%u", st->s1_eye_src, st->s1_eye_c,
          st->s1_eye_r);
    w32(s1p(S1T_SCTX), 0x10u, 0u);
    s1t_run(-300);
    CHECK(st->s1_eye_src == 0u, "p23 single-point must clear eye");
    z8p_s1_set_host_env(NULL);
    printf("NPD v4.1 eye-guided weighting PASS\n");
}

/* ------------------------------------------------------------------ */
/* v4.1 #3: temporal prior and its instant resets                     */
/* ------------------------------------------------------------------ */
static void test_p23_temporal_prior(void)
{
    z8p_npd_shadow_state_t *st;
    z8_npd_frame_out_t ref;
    z8p_np2k_ipu_probe_t *ipp = z8p_np2k_ipu_probe();
    int arg = 0, far_lag = -1, c, l;

    mock_reset(24000000ull);
    if (ipp != NULL) ipp->h9_seq = 0u;
    compute_same_curve_ref(g_good_L, g_good_R, &ref);
    mock_setup_layout(g_good_L, g_good_R, 0, 0u);
    st = z8p_npd_state();
    z8p_test_cv = 2000000000ull;

#define P23_FRAME(ms) do {                                               \
        z8p_test_cv += (uint64_t)(ms) * 24000ull;                        \
        z8p_npd_on_grid_done(NPD_CTX_VA_T);                              \
    } while (0)
#define P23_EXPECT(p, r, tag)                                            \
    CHECK(st->npd_temp_prior_frames == (p) &&                            \
          st->npd_temp_reset_frames == (r), "p23 %s prior=%u reset=%u",  \
          (tag), st->npd_temp_prior_frames, st->npd_temp_reset_frames)

    P23_FRAME(8);
    CHECK(st->tp_valid == 1u, "p23 tp not primed");
    P23_EXPECT(0u, 0u, "first");
    P23_FRAME(8);
    P23_EXPECT(1u, 0u, "continuous");
    P23_FRAME(81);
    P23_EXPECT(1u, 1u, "stale");

    st->s1_eye_src = 1u;
    st->s1_eye_r = 9u;
    st->s1_eye_c = 13u;
    st->s1_eye_ts = z8p_test_cv;
    P23_FRAME(8);
    P23_EXPECT(2u, 1u, "eye baseline");
    st->s1_eye_c = 16u;
    P23_FRAME(8);
    P23_EXPECT(2u, 2u, "eye jump");

    mock_lens(1251, 1251);
    P23_FRAME(8);
    P23_EXPECT(2u, 3u, "lens jump");

    z8p_np2k_live()->hz60.shoot_mode_last = 0x200u;
    P23_FRAME(8);
    P23_EXPECT(2u, 4u, "idle");
    z8p_np2k_live()->hz60.shoot_mode_last = 0x207u;

    /* Unanimous strong peak far from the prediction -> bypass. */
    for (l = 1; l < 65; l++)
        if (ref.score_single[0][l] > ref.score_single[0][arg]) arg = l;
    for (c = 0; c < 65 && far_lag < 0; c++) {
        int ok = (c > arg + 8 || c < arg - 8);
        int lmax = 0;
        for (l = c - 2; l <= c + 2; l++)
            if (l >= 0 && l < 65 && ref.score_single[0][l] > lmax)
                lmax = (int)ref.score_single[0][l];
        if (ok && lmax <= Z8_NPD_ATT_BASE + 24 &&
            ((int)ref.score_single[0][arg] - lmax) >= 64)
            far_lag = c;
    }
    CHECK(ref.score_single[0][arg] >= 140u && far_lag >= 0,
          "p23 bypass fixture peak=%u far=%d", ref.score_single[0][arg],
          far_lag);
    if (far_lag >= 0) {
        st->tp_prev_disp_q8 = 512 * (far_lag - 32);
        st->tp_vel_q8 = 0;
        P23_FRAME(8);
        CHECK(z8p_npd_workspace()->prior.temp_bypassed == 1u &&
              st->tp_vel_q8 == 0, "p23 bypass flag=%u vel=%d",
              z8p_npd_workspace()->prior.temp_bypassed, st->tp_vel_q8);
        P23_EXPECT(3u, 5u, "unanimous bypass");
    }
#undef P23_EXPECT
#undef P23_FRAME
    printf("NPD v4.1 temporal prior / instant reset PASS\n");
}

/* ------------------------------------------------------------------ */
/* S1-W red-box eye stamp + compact People head publish               */
/* ------------------------------------------------------------------ */
static void test_s1_redbox_eye_stamp(void)
{
    z8p_npd_shadow_state_t *st;

    /* Red box still publishes the eye cell, traw untouched. */
    s1t_setup(3u, 1u, 1u, 0u);
    st = z8p_npd_state();
    w32(s1p(S1T_U), 0x08u, 0x7FFFFFFFu);
    z8p_test_cv = 3000000000ull;
    s1t_run(-300);
    CHECK(st->s1_eye_src == 1u && st->s1_eye_c == 5u && st->s1_eye_r == 4u &&
          st->s1_eye_ts == 3000000000ull && st->s1_fb_inv == 1u &&
          s1t_u4() == S1T_STOCK && s1t_u8() == 0x7FFFFFFF &&
          g_s1_conv_calls == 0u,
          "s1 redbox src=%u c=%u r=%u", st->s1_eye_src, st->s1_eye_c,
          st->s1_eye_r);
    s1t_setup(3u, 2u, 0u, 0u);
    st = z8p_npd_state();
    w32(s1p(S1T_U), 0x08u, 0x7FFFFFFFu);
    w16(s1p(S1T_XIPU), 0x28u, 0x120u);
    w16(s1p(S1T_XIPU), 0x2Au, 0x80u);
    s1t_run(-300);
    CHECK(st->s1_eye_src == 2u && s1t_u4() == S1T_STOCK,
          "s1 redbox people head src=%u", st->s1_eye_src);
    /* Non-red-box People head publishes too, traw still untouched. */
    s1t_setup(3u, 2u, 0u, 0u);
    st = z8p_npd_state();
    w16(s1p(S1T_XIPU), 0x28u, 0x120u);
    w16(s1p(S1T_XIPU), 0x2Au, 0x80u);
    s1t_run(-300);
    CHECK(st->s1_eye_src == 2u && s1t_untouched() && st->s1_byp_nobox == 1u &&
          st->s1_applied_head == 0u && g_s1_conv_calls == 0u,
          "s1 people head publish src=%u nobox=%u", st->s1_eye_src,
          st->s1_byp_nobox);
    z8p_s1_set_host_env(NULL);
    printf("NPD S1 red-box / People head eye stamp PASS\n");
}

/* ------------------------------------------------------------------ */
/* v4 skeleton eye/head -> Neural PDAF #2 window-weight fallback       */
/* ------------------------------------------------------------------ */
static uint32_t v4_prior_max_weight(void)
{
    const z8_npd_workspace_t *ws = z8p_npd_workspace();
    uint32_t i, m = 0u;
    if (ws->prior.use_win_weight == 0u) return 0u;
    for (i = 0u; i < 16u; i++)
        if (ws->prior.win_weight_q7[i] > m) m = ws->prior.win_weight_q7[i];
    return m;
}

static void test_v4_eye_prior_fallback(void)
{
    static const uint32_t modes[2] = { 5u, 2u };
    /* cell (col 14, row 10): 4100*230>>16 == 14, 3400*202>>16 == 10 */
    const uint32_t xy = 4100u | (3400u << 16);
    uint32_t k;

    for (k = 0u; k < 2u; k++) {
        z8p_np2k_live_t *live;
        uint32_t stamp;

        mock_reset(24000000ull);
        mock_setup_layout(g_good_L, g_good_R, 0, 0u);
        g_c->np2k_dual.mode_2c94 = modes[k];
        live = z8p_np2k_live();
        z8p_test_cv = 2000000000ull;
        stamp = (uint32_t)(z8p_test_cv >> 8);
        if (modes[k] == 5u) {
            live->fuse.bird_last_eye_xy = xy;
            live->bird_last_eye_cv = stamp;
        } else {
            live->fuse.ppl_last_eye_xy = xy;
            live->ppl_last_eye_cv = stamp;
        }
        z8p_npd_on_grid_done(NPD_CTX_VA_T);
        CHECK(v4_prior_max_weight() == 192u, "v4 prior mode=%u max=%u",
              modes[k], v4_prior_max_weight());

        /* The other subject mode must not consume this eye. */
        g_c->np2k_dual.mode_2c94 = modes[k ^ 1u];
        z8p_npd_on_grid_done(NPD_CTX_VA_T);
        CHECK(v4_prior_max_weight() == 0u, "v4 prior cross-mode=%u",
              modes[k]);

        /* Older than 120 ms -> ignored. */
        g_c->np2k_dual.mode_2c94 = modes[k];
        z8p_test_cv += 121ull * 24000ull;
        z8p_npd_on_grid_done(NPD_CTX_VA_T);
        CHECK(v4_prior_max_weight() == 0u, "v4 prior stale mode=%u",
              modes[k]);
    }
    printf("NPD v4 skeleton eye prior fallback PASS\n");
}

int main(int argc, char **argv)
{
    const char *parity_path;
    if (argc < 2) {
        fprintf(stderr, "usage: %s <outdir> [parity_vectors.bin]\n", argv[0]);
        return 2;
    }
    g_outdir = argv[1];
    parity_path = (argc >= 3) ? argv[2] : "parity_vectors.bin";

    test_workspace_parity(parity_path);
    CHECK(g_have_good_curve, "no good curve for shadow tests");
    if (g_have_good_curve) {
        test_clean_accounting();
        test_d3_gate_redbox();
        test_bimodal();
        test_timing_h20();
        test_ring_flush_layout();
        test_aperture_rejection();
        test_active_writeback();
        test_viltrox_lens_and_support_mask();
        test_stopped_down_fast_prime();
        test_fopen_sentinel_and_no_latch();
        test_zmount_live_lens_model();
        test_clean_rescue_d1();
        test_s1_eye_single_cell();
        test_p23_eye_weighting();
        test_p23_temporal_prior();
        test_s1_redbox_eye_stamp();
        test_v4_eye_prior_fallback();
        test_parser_showcase();
    }
    printf("R0512 NPD clean rescue PASS checks=%d failures=%d\n",
           g_checks, g_failures);
    return (g_failures == 0) ? 0 : 1;
}
