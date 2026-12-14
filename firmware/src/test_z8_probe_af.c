/*
 * Stage 6D-a3 host ASan+UBSan AF unit/integration test.
 *
 * Proves:
 *   - the exact activation predicate with P3-first / small-P0-fallback source
 *     selection (P3 >= 32 px, P0 48..700 x 48..470 and score >= 200);
 *   - body-only P0 (400x300, empty P3) -> SRC_P0, 55% worker shift bound,
 *     Recipe R1 (P3 0x60..0x6F + rec+0x1C) + Recipe R2 (P0.cx/cy) on
 *     rec0..rec3, with every forbidden byte untouched;
 *   - oversized body 800x600 -> rejected, zero bytes;
 *   - small bird WITH P3 36x36 -> 32-byte P3+R2 write; large bird WITH P3
 *     276x258 and P0 800x600 -> 16-byte P3-only write (no R2);
 *   - ff.src_slot != current source -> zero bytes (safe pass-through);
 *   - confidence (bird >= 4000), 45%/55% shift, 150% continuity, 300 ms stale
 *     gates write zero bytes;
 *   - a valid worker run uses the real 2.52M Slim (bit-exact vs reference),
 *     publishes the seqlock with its source slot and rewrites only the
 *     documented recipe bytes;
 *   - the first lock is 100% raw; same-source consecutive locks use the
 *     pure-integer 5/8 EMA and a source change bypasses it;
 *   - the zoom-invariant integer scaling doubles dx when head_w halves;
 *   - the post-publish deferred D[2]/R flush tags the PREVIOUS frame's trace
 *     entry with 0x80000000 and carries the R1/R2 flags through;
 *   - the result hook latches latest_box_result BEFORE the writeback and
 *     latest_live_result AFTER it (zero feedback drift);
 *   - Z8BR_AF6B.BIN is a fixed 0x240-byte CRC32 container accepted by the
 *     standalone parser, with 2 writes / 10 s gap / >= 15 applied frames.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <pthread.h>
#include <sched.h>
#include <time.h>

#include "z8_probe.h"
#include "z8_probe_crop.h"
#include "z8_probe_b2p.h"
#include "z8ai_infer.h"

extern const unsigned char z8_probe_slim_blob[];
extern void (*z8p_test_wait_hook)(uint32_t us);
extern int32_t z8p_test_af_last_logits[82];
/* Stage 6G-b6 per-thread cross-core clock offset (host only). */
extern int32_t z8p_test_cv_skew_ns[4];
extern void z8p_test_set_cv_skew_slot(int slot);

/* z8_probe.c host shims. */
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
/* 04.53.01 P0: mock Nikon kernel TCB table for z8p_task_registered(). */
uint64_t *z8p_test_tcb_array;
uint32_t z8p_test_max_tsk;
static uint8_t g_af_tcb_pool[1][0x80] __attribute__((aligned(8)));
static uint64_t *g_af_tcb_slots[1];
static void af_mock_tcb(void)
{
    uint8_t *t = g_af_tcb_pool[0];
    memset(t, 0, 0x80u);
    *(uint64_t *)(void *)(t + 0x10u) = (uint64_t)(uintptr_t)(t + 0x40u);
    *(uint32_t *)(void *)(t + 0x40u) = 0u;
    *(uint64_t *)(void *)(t + 0x50u) = 0x1000ull;
    *(uint8_t *)(void *)(t + 0x18u) = 1u;
    g_af_tcb_slots[0] = (uint64_t *)(void *)t;
    z8p_test_tcb_array = (uint64_t *)(void *)g_af_tcb_slots;
    z8p_test_max_tsk = 1u;
}
static uint64_t g_span_lo, g_span_hi;

int z8p_test_span_ok(uint64_t va, uint64_t len)
{
    if (len == 0u || (va & 31ull) != 0ull) return 0;
    if (va < g_span_lo || va > g_span_hi) return 0;
    if (len > g_span_hi - va) return 0;
    return 1;
}

static void span_cover(const void *p, size_t n)
{
    uint64_t lo = (uint64_t)(uintptr_t)p;
    uint64_t hi = lo + n;
    if (g_span_lo == 0u || lo < g_span_lo) g_span_lo = lo;
    if (hi > g_span_hi) g_span_hi = hi;
}

static const char *g_outdir;
static int g_failures;
static int g_checks;

#define CHECK(cond, ...) do {                                            \
    g_checks++;                                                          \
    if (!(cond)) {                                                       \
        g_failures++;                                                    \
        fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);             \
        fprintf(stderr, __VA_ARGS__);                                    \
        fputc('\n', stderr);                                             \
    }                                                                    \
} while (0)

/* ------------------------------------------------------------------ */
/* Stock API host shims                                                */
/* ------------------------------------------------------------------ */
static FILE *g_files[8];
static char g_path_buffer[1024];
/* Release no-card-log proof: every stock FAT32 API entry is counted. */
static uint32_t g_card_fs_calls;

static const char *map_path(const char *path)
{
    const char *name = path;
    if (path != NULL && (path[0] == 'A' || path[0] == 'B') &&
        path[1] == ':' && (path[2] == '\\' || path[2] == '/')) {
        name = path + 3;
    }
    snprintf(g_path_buffer, sizeof(g_path_buffer), "%s/%s", g_outdir, name);
    return g_path_buffer;
}

int z8p_host_fw_create(const char *path, uint32_t attr)
{
    int fd;
    (void)attr;
    g_card_fs_calls++;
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

void z8p_host_task_create(void *task, void (*fn)(void *), uint32_t *params)
{
    (void)task; (void)fn; (void)params;
}

void z8p_host_task_start(void *task, void *arg)
{
    (void)task; (void)arg;
}

void z8p_host_sleep(uint32_t ms)
{
    (void)ms;
}

/* ------------------------------------------------------------------ */
/* Helpers                                                             */
/* ------------------------------------------------------------------ */
static void put16(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8);
}

static void put32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8);
    p[2] = (uint8_t)(v >> 16); p[3] = (uint8_t)(v >> 24);
}

static uint16_t get16(const uint8_t *p)
{
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static uint8_t *read_file(const char *path, size_t expected)
{
    FILE *f = fopen(path, "rb");
    uint8_t *p;
    long n;
    if (f == NULL) {
        fprintf(stderr, "cannot open %s\n", path);
        exit(2);
    }
    fseek(f, 0, SEEK_END);
    n = ftell(f);
    rewind(f);
    if (n < 0 || (expected != 0u && (size_t)n != expected)) {
        fprintf(stderr, "bad size %s=%ld expected=%zu\n", path, n, expected);
        exit(2);
    }
    p = (uint8_t *)malloc((size_t)n);
    if (p == NULL || fread(p, 1, (size_t)n, f) != (size_t)n) {
        fprintf(stderr, "read %s\n", path);
        exit(2);
    }
    fclose(f);
    return p;
}

static void reset_probe_state(void)
{
    memset(z8p_test_control, 0, sizeof(z8p_test_control));
    memset(z8p_test_ring, 0, sizeof(z8p_test_ring));
    memset(z8p_test_dma, 0, sizeof(z8p_test_dma));
    memset(z8p_test_scratch, 0, sizeof(z8p_test_scratch));
    memset(z8p_test_result_mem, 0, sizeof(z8p_test_result_mem));
    memset(z8p_test_r, 0, sizeof(z8p_test_r));
    memset(z8p_test_ctx, 0, sizeof(z8p_test_ctx));
    z8p_test_cv = 1000000000ull;
    z8p_test_auto_tick = 0;
    z8p_test_midr = 0x410FD0B0ull;
    z8p_test_isar0 = 1ull << 44;
    z8p_test_pfr0 = 1ull;
    z8p_test_sctlr = 0x30D00800ull;
    z8p_test_civac_calls = 0u;
    z8p_test_civac_bytes = 0u;
    z8p_test_wait_hook = 0;
    ((z8p_control_t *)z8p_test_control)->magic = 0x5A385035u;
    ((z8p_control_t *)z8p_test_control)->version = Z8P_VERSION;
    ((z8p_control_t *)z8p_test_control)->cntfrq = 1000000000ull;
    ((z8p_control_t *)z8p_test_control)->sctlr_el1 = 0x30D00800ull;
    /* 04.53.01 P0: the deterministic suites model a live LiveView stream;
     * the standby tests clear lv_on explicitly. */
    ((z8p_control_t *)z8p_test_control)->r16.lv_on = 1u;
    ((z8p_control_t *)z8p_test_control)->r16.lv_active_cv = z8p_test_cv;
}

static void make_active_result_seq(uint8_t *r, uint16_t cx, uint16_t cy,
                                   uint16_t w, uint16_t h, uint32_t score,
                                   uint32_t seq)
{
    uint32_t i, rec;
    for (i = 0u; i < Z8P_RESULT_BYTES; i++) {
        r[i] = (uint8_t)(0x40u + ((i * 29u) & 0x3Fu));
    }
    put32(r + 0x00u, 2u);
    put32(r + 0x04u, seq);
    put32(r + 0x08u, 0x00010101u);
    put32(r + 0x0Cu, 0u);
    for (rec = 0u; rec < 4u; rec++) {
        uint8_t *p = r + 0x10u + rec * 0x100u;
        put32(p + 0x10u, (rec == 0u) ? 2u : 7u);
        put32(p + 0x14u, 1u);
        put32(p + 0x18u, 1u);
        put32(p + 0x1Cu, score);
        /* Stage 6D-a3: a P3-only fixture must not accidentally look like a
         * small body, or Recipe R2 would add P0 centre bytes. */
        put16(p + 0x24u, 0u);
        put16(p + 0x26u, 0u);
        put16(p + 0x28u, 0u);
        put16(p + 0x2Au, 0u);
        put16(p + 0x2Cu, 0u);
        put16(p + 0x2Eu, 1u);
        put32(p + 0x30u, 0u);
        put16(p + 0x60u, cx);
        put16(p + 0x62u, cy);
        put16(p + 0x64u, w);
        put16(p + 0x66u, h);
        put16(p + 0x68u, score);
        put16(p + 0x6Au, 0u);
        put32(p + 0x6Cu, 0u);
        put16(p + 0xACu, 0x7FFFu);
    }
}

static void make_active_result(uint8_t *r, uint16_t cx, uint16_t cy,
                               uint16_t w, uint16_t h, uint32_t score)
{
    make_active_result_seq(r, cx, cy, w, h, score, 777u);
}

/* Stage 6D-a3 body-only fixture: P0 localised (flag 0), P2/P3/P4/P5 empty
 * (w=h=score=0, flag 1), rec+0x1C deliberately 0 so the R1 mirror is proven. */
static void make_body_result(uint8_t *r, uint16_t p0cx, uint16_t p0cy,
                             uint16_t p0w, uint16_t p0h, uint32_t p0score)
{
    uint32_t i, rec;
    for (i = 0u; i < Z8P_RESULT_BYTES; i++) {
        r[i] = (uint8_t)(0x40u + ((i * 29u) & 0x3Fu));
    }
    put32(r + 0x00u, 2u);
    put32(r + 0x04u, 778u);
    put32(r + 0x08u, 0x00010101u);
    put32(r + 0x0Cu, 0u);
    for (rec = 0u; rec < 4u; rec++) {
        uint8_t *p = r + 0x10u + rec * 0x100u;
        put32(p + 0x08u, 0x00000100u);
        put32(p + 0x0Cu, 1u);
        put32(p + 0x10u, (rec == 0u) ? 2u : 7u);
        put32(p + 0x14u, 1u);
        put32(p + 0x18u, 1u);
        put32(p + 0x1Cu, 0u);
        /* P0: localised body, centre-origin. */
        put16(p + 0x24u, p0cx);
        put16(p + 0x26u, p0cy);
        put16(p + 0x28u, p0w);
        put16(p + 0x2Au, p0h);
        put16(p + 0x2Cu, (uint16_t)p0score);
        put16(p + 0x2Eu, 0u);
        put32(p + 0x30u, 0u);
        /* P1/P2/P3/P4/P5 empty descriptors. */
        {
            static const uint16_t box_off[5] = { 0x38u, 0x4Cu, 0x60u,
                                                 0x74u, 0x88u };
            uint32_t b;
            for (b = 0u; b < 5u; b++) {
                put16(p + box_off[b] + 0u, 0u);
                put16(p + box_off[b] + 2u, 0u);
                put16(p + box_off[b] + 4u, 0u);
                put16(p + box_off[b] + 6u, 0u);
                put16(p + box_off[b] + 8u, 0u);
                put16(p + box_off[b] + 10u, 1u);
                put32(p + box_off[b] + 12u, 0u);
            }
        }
        put16(p + 0xACu, 0x7FFFu);
    }
}

static void make_d2_r_pattern(void)
{
    memset(z8p_test_result_mem, 0, sizeof(z8p_test_result_mem));
    memset(z8p_test_r, 0, sizeof(z8p_test_r));
    put16(z8p_test_result_mem + 0x20Cu, 1550u);
    put16(z8p_test_result_mem + 0x20Eu, 940u);
    put16(z8p_test_result_mem + 0x210u, 90u);
    put16(z8p_test_result_mem + 0x212u, 84u);
    put16(z8p_test_r + 0x24u, 560u);
    put16(z8p_test_r + 0x26u, 292u);
    put16(z8p_test_r + 0x28u, 24u);
    put16(z8p_test_r + 0x2Au, 24u);
    put32(z8p_test_r + 0x324u, 1u);
}

/* Simulated stock publisher: D[2] and R are only updated AFTER the result
 * hook for that frame returned. */
static void publish_d2_r(uint16_t dx, uint16_t dy, uint16_t dw, uint16_t dh,
                         uint16_t rx, uint16_t ry, uint16_t rw, uint16_t rh)
{
    put16(z8p_test_result_mem + 0x20Cu, dx);
    put16(z8p_test_result_mem + 0x20Eu, dy);
    put16(z8p_test_result_mem + 0x210u, dw);
    put16(z8p_test_result_mem + 0x212u, dh);
    put16(z8p_test_r + 0x24u, rx);
    put16(z8p_test_r + 0x26u, ry);
    put16(z8p_test_r + 0x28u, rw);
    put16(z8p_test_r + 0x2Au, rh);
}

/* Simulated ISP DMA: every candidate row changes during the 1 ms double-read
 * window, so the tear selector must reject all four rows. */
static uint32_t g_tear_waits;

/* Four full 1024x680 NV12 frames, one per ring row. */
static uint8_t *g_y[4];
static uint8_t *g_uv[4];
static uint8_t *g_yraw[4];
static uint8_t *g_uvraw[4];
static int g_frames_allocated;

static void tear_all_rows_wait(uint32_t us)
{
    uint32_t i;
    (void)us;
    g_tear_waits++;
    for (i = 0u; i < 4u; i++) {
        g_y[i][(uint64_t)(288u + 24u) * 1024u + 494u + 3u] ^= 0x5Au;
    }
}

static void alloc_frames(void)
{
    uint32_t i;
    if (g_frames_allocated) return;
    for (i = 0u; i < 4u; i++) {
        g_yraw[i] = (uint8_t *)malloc(1024u * 680u + 31u);
        g_uvraw[i] = (uint8_t *)malloc(1024u * 340u + 31u);
        if (g_yraw[i] == NULL || g_uvraw[i] == NULL) {
            fprintf(stderr, "frame malloc\n");
            exit(2);
        }
        g_y[i] = (uint8_t *)(((uintptr_t)g_yraw[i] + 31u) &
                             ~(uintptr_t)31u);
        g_uv[i] = (uint8_t *)(((uintptr_t)g_uvraw[i] + 31u) &
                              ~(uintptr_t)31u);
        span_cover(g_y[i], 1024u * 680u);
        span_cover(g_uv[i], 1024u * 340u);
    }
    g_frames_allocated = 1;
}

static void setup_chain(void)
{
    uintptr_t cb = (uintptr_t)z8p_test_ctx;
    uint32_t i;
    memset(z8p_test_ctx, 0, sizeof(z8p_test_ctx));
    put32(z8p_test_ctx + 0x9Cu, 1u);   /* marker in job context */
    *(uint64_t *)(z8p_test_ctx + 0x98u + 0x48u) = cb + 0x168u;
    *(uint64_t *)(z8p_test_ctx + 0x98u + 0x80u) = cb + 0x1E8u;
    for (i = 0u; i < 4u; i++) {
        *(uint64_t *)(z8p_test_ctx + 0x168u + 8u * i) =
            (uint64_t)(uintptr_t)g_y[i];
        *(uint64_t *)(z8p_test_ctx + 0x1E8u + 8u * i) =
            (uint64_t)(uintptr_t)g_uv[i];
    }
}

static void fill_frame_neutral(uint32_t i)
{
    memset(g_y[i], 16, 1024u * 680u);
    memset(g_uv[i], 128, 1024u * 340u);
}

/* Build the 96x64 test crop from Run #4 CR1, content shifted right/down by
 * `shift` pixels.  shift 16 puts the P3 head centre at the centre-origin crop
 * point (48,32); shift 20 moves the eye slightly right/down again, which is
 * the second same-bird lock used by the EMA test. */
static void fill_frames_from_cr1_shift(uint32_t shift, int black)
{
    static const uint32_t x0 = 494u, y0 = 288u;
    uint8_t *cr;
    const uint8_t *cy, *cuv;
    uint32_t i, r, c;

    if (black != 0) {
        for (i = 0u; i < 4u; i++) {
            memset(g_y[i], 0, 1024u * 680u);
            memset(g_uv[i], 128, 1024u * 340u);
        }
        return;
    }
    cr = read_file("real_z8_capture_04_crop_c4/Z8BR_CR1.BIN",
                   Z8P_CROP_TOTAL);
    cy = cr + Z8P_CROP_Y_OFF;
    cuv = cr + Z8P_CROP_UV_OFF;
    for (i = 0u; i < 4u; i++) {
        fill_frame_neutral(i);
        for (r = 0u; r < 64u; r++) {
            for (c = 0u; c < 96u; c++) {
                uint32_t sr = (r >= shift) ? (r - shift) : 0u;
                uint32_t sc = (c >= shift) ? (c - shift) : 0u;
                g_y[i][(uint64_t)(y0 + r) * 1024u + x0 + c] =
                    cy[sr * 96u + sc];
            }
        }
        for (r = 0u; r < 32u; r++) {
            for (c = 0u; c < 96u; c++) {
                uint32_t sr = (r >= shift / 2u) ? (r - shift / 2u) : 0u;
                uint32_t sc = (c >= shift) ? (c - shift) : 0u;
                g_uv[i][(uint64_t)(y0 / 2u + r) * 1024u + x0 + c] =
                    cuv[sr * 96u + sc];
            }
        }
    }
    free(cr);
}

static void fill_frames_from_cr1(int shift16, int black)
{
    fill_frames_from_cr1_shift((shift16 != 0) ? 16u : 0u, black);
}

/* R14 large-bird fixture: rescale the real Run #4 CR1 96x64 crop to exactly
 * fill the (x0, y0, w, h) 3:2 ROI in all four NV12 ring rows.  The worker's
 * ROI downscale then returns approximately the original crop, so the 2.52M
 * Slim model sees a bird that fills its body box. */
static void fill_frames_roi_from_cr1(uint32_t x0, uint32_t y0,
                                     uint32_t w, uint32_t h)
{
    uint8_t *cr;
    const uint8_t *cy, *cuv;
    uint32_t i, r, c;

    cr = read_file("real_z8_capture_04_crop_c4/Z8BR_CR1.BIN",
                   Z8P_CROP_TOTAL);
    cy = cr + Z8P_CROP_Y_OFF;
    cuv = cr + Z8P_CROP_UV_OFF;
    for (i = 0u; i < 4u; i++) {
        fill_frame_neutral(i);
        for (r = 0u; r < h; r++) {
            uint32_t sr = (uint32_t)(((uint64_t)r * 64ull) / h);
            for (c = 0u; c < w; c++) {
                uint32_t sc = (uint32_t)(((uint64_t)c * 96ull) / w);
                g_y[i][(uint64_t)(y0 + r) * 1024u + x0 + c] =
                    cy[sr * 96u + sc];
            }
        }
        for (r = 0u; r < h / 2u; r++) {
            uint32_t sr = (uint32_t)(((uint64_t)r * 32ull) / (h / 2u));
            for (c = 0u; c + 1u < w; c += 2u) {
                uint32_t sc = (uint32_t)(((uint64_t)c * 96ull) / w);
                g_uv[i][(uint64_t)(y0 / 2u + r) * 1024u + x0 + c] =
                    cuv[sr * 96u + sc];
                g_uv[i][(uint64_t)(y0 / 2u + r) * 1024u + x0 + c + 1u] =
                    cuv[sr * 96u + sc + 1u];
            }
        }
    }
    free(cr);
}

static void arm_box(z8p_control_t *c, const uint8_t *result)
{
    memcpy(c->latest_box_result, result, Z8P_RESULT_BYTES);
    c->latest_box_valid = 1u;
    c->latest_box_cv = z8p_test_cv;
    c->latest_box_seq = 9u;
}

static int count_diff_bytes(const uint8_t *a, const uint8_t *b)
{
    uint32_t i;
    int n = 0;
    for (i = 0u; i < Z8P_RESULT_BYTES; i++) if (a[i] != b[i]) n++;
    return n;
}

static int diff_is_only_p3_centres(const uint8_t *a, const uint8_t *b)
{
    uint32_t i;
    for (i = 0u; i < Z8P_RESULT_BYTES; i++) {
        uint32_t off;
        if (a[i] == b[i]) continue;
        off = i - 0x10u;
        if ((off % 0x100u) < 0x60u || (off % 0x100u) >= 0x64u) return 0;
        if (off / 0x100u >= 4u) return 0;
    }
    return 1;
}

/* Stage 6D-a3 small bird WITH P3: only P3.cx/cy and P0.cx/cy recur. */
static int diff_is_p3_and_p0_centres(const uint8_t *a, const uint8_t *b)
{
    uint32_t i;
    for (i = 0u; i < Z8P_RESULT_BYTES; i++) {
        uint32_t off, ro;
        if (a[i] == b[i]) continue;
        if (i < 0x10u) return 0;
        off = i - 0x10u;
        if (off / 0x100u >= 4u) return 0;
        ro = off % 0x100u;
        if (!((ro >= 0x60u && ro < 0x64u) ||
              (ro >= 0x24u && ro < 0x28u))) return 0;
    }
    return 1;
}

/* Stage 6D-a3 body-only R1+R2: only P3 0x60..0x6F, rec+0x1C, P0.cx/cy. */
static int diff_is_body_promotion(const uint8_t *a, const uint8_t *b)
{
    uint32_t i;
    for (i = 0u; i < Z8P_RESULT_BYTES; i++) {
        uint32_t off, ro;
        if (a[i] == b[i]) continue;
        if (i < 0x10u) return 0;
        off = i - 0x10u;
        if (off / 0x100u >= 4u) return 0;
        ro = off % 0x100u;
        if (!((ro >= 0x60u && ro < 0x70u) ||
              (ro >= 0x1Cu && ro < 0x20u) ||
              (ro >= 0x24u && ro < 0x28u))) return 0;
    }
    return 1;
}

/* Count changes in explicitly forbidden regions of the body-only record. */
static int count_body_forbidden_diffs(const uint8_t *a, const uint8_t *b)
{
    static const uint32_t forb_head[6] = { 0x04u, 0x08u, 0x0Cu,
                                           0x10u, 0x14u, 0x18u };
    uint32_t i, rec, n = 0u;
    for (rec = 0u; rec < 4u; rec++) {
        uint32_t base = 0x10u + rec * 0x100u;
        for (i = 0u; i < 6u; i++) {
            uint32_t o = base + forb_head[i];
            if (a[o] != b[o]) n++;
        }
        for (i = 0x20u; i < 0x24u; i++) if (a[base + i] != b[base + i]) n++;
        /* P0 w/h/score/flag/aux at 0x28..0x34. */
        for (i = 0x28u; i < 0x34u; i++) if (a[base + i] != b[base + i]) n++;
        /* P1/P2/P4/P5 descriptors 0x34..0x5C and 0x70..0x98. */
        for (i = 0x34u; i < 0x5Cu; i++) if (a[base + i] != b[base + i]) n++;
        for (i = 0x70u; i < 0x98u; i++) if (a[base + i] != b[base + i]) n++;
        /* AUX, sentinel, tail. */
        for (i = 0x98u; i < 0x100u; i++) if (a[base + i] != b[base + i]) n++;
    }
    for (i = 0x410u; i < Z8P_RESULT_BYTES; i++) if (a[i] != b[i]) n++;
    return (int)n;
}

/* Seed a complete feed-forward record directly; only the private control page
 * is touched.  Used by the zoom-invariant and gate tests. */
static void seed_ff_src(z8p_control_t *c, uint16_t cx, uint16_t cy,
                        uint16_t w, uint16_t h, int16_t dx, int16_t dy,
                        uint64_t cv, uint8_t src)
{
    c->af.ff.valid = 0u;
    c->af.ff.seq = 2u;
    c->af.ff.result_seq = 777u;
    c->af.ff.head_cx = cx;
    c->af.ff.head_cy = cy;
    c->af.ff.head_w = w;
    c->af.ff.head_h = h;
    c->af.ff.dx_eye = dx;
    c->af.ff.dy_eye = dy;
    c->af.ff.eye_cx = (uint16_t)((int32_t)cx + dx);
    c->af.ff.eye_cy = (uint16_t)((int32_t)cy + dy);
    c->af.ff.bird_logit = 22482;
    c->af.ff.vis_logit = 16639;
    c->af.ff.src_slot = src;
    c->af.ff.cv = cv;
    c->af.ff.valid = 1u;
}

static void seed_ff(z8p_control_t *c, uint16_t cx, uint16_t cy,
                    uint16_t w, uint16_t h, int16_t dx, int16_t dy,
                    uint64_t cv)
{
    seed_ff_src(c, cx, cy, w, h, dx, dy, cv, Z8P_AF_SRC_P3);
}

/* ------------------------------------------------------------------ */
/* Tests                                                               */
/* ------------------------------------------------------------------ */
static void test_activation_and_helpers(void)
{
    static uint8_t base[Z8P_RESULT_BYTES];
    static uint8_t tmp[Z8P_RESULT_BYTES];
    uint16_t cx, cy, w, h;
    uint32_t score, seq, src, p0s;
    int i;

    make_active_result(base, 4385u, 2605u, 276u, 258u, 923u);
    CHECK(z8p_af_is_active(base, &cx, &cy, &w, &h, &score, &seq,
                           &src, &p0s) == 1,
          "valid predicate rejected");
    CHECK(cx == 4385u && cy == 2605u && w == 276u && h == 258u &&
          score == 923u && seq == 777u, "predicate fields");
    CHECK(src == Z8P_AF_SRC_P3 && p0s == 0u,
          "P3 source=%u p0_small=%u", src, p0s);

    for (i = 0; i < 9; i++) {
        memcpy(tmp, base, sizeof(tmp));
        switch (i) {
        case 0: put32(tmp + 0x00u, 3u); break;             /* mode */
        case 1: put32(tmp + 0x08u, 0x00000101u); break;    /* flags */
        case 2: put32(tmp + 0x10u + 0x14u, 6u); break;     /* class 6 */
        case 3: put32(tmp + 0x10u + 0x18u, 0u); break;     /* valid */
        case 4: put32(tmp + 0x10u + 0x10u, 7u); break;     /* type */
        case 5: put16(tmp + 0x70u + 4u, 31u); break;       /* w < 32 */
        case 6: put16(tmp + 0x70u + 8u, 199u); break;      /* score */
        case 7: put16(tmp + 0x70u, Z8P_AF_FULL_W); break;  /* cx */
        case 8: put16(tmp + 0x70u + 6u, 4001u); break;     /* h > 4000 */
        }
        CHECK(z8p_af_is_active(tmp, 0, 0, 0, 0, 0, 0, 0, 0) == 0,
              "predicate accepted negative case %d", i);
    }

    /* P3 minimum lowered from 48 to 32. */
    make_active_result(base, 4385u, 2605u, 32u, 32u, 923u);
    CHECK(z8p_af_is_active(base, 0, 0, 0, 0, 0, 0, &src, &p0s) == 1 &&
          src == Z8P_AF_SRC_P3, "P3 32x32 rejected");
    make_active_result(base, 4385u, 2605u, 31u, 32u, 923u);
    CHECK(z8p_af_is_active(base, 0, 0, 0, 0, 0, 0, 0, 0) == 0,
          "P3 31x32 accepted");

    /* Stage 6D-a3 priority 2: body-only small bird. */
    make_body_result(base, 4000u, 2600u, 400u, 300u, 900u);
    CHECK(z8p_af_is_active(base, &cx, &cy, &w, &h, &score, &seq,
                           &src, &p0s) == 1,
          "body-only small bird rejected");
    CHECK(cx == 4000u && cy == 2600u && w == 400u && h == 300u &&
          score == 900u && src == Z8P_AF_SRC_P0 && p0s == 1u,
          "body-only fields cx=%u cy=%u w=%u h=%u src=%u p0=%u",
          cx, cy, w, h, src, p0s);

    make_body_result(tmp, 4000u, 2600u, 700u, 470u, 900u);
    CHECK(z8p_af_is_active(tmp, 0, 0, 0, 0, 0, 0, &src, &p0s) == 1 &&
          src == Z8P_AF_SRC_P0 && p0s == 1u, "P0 700x470 rejected");
    /* R14 Upgrade #3: above the 700x470 small-bird bound (up to 5500x4500)
     * the same P0 body is a LARGE bird: active with p0_small == 0. */
    make_body_result(tmp, 4000u, 2600u, 701u, 470u, 900u);
    CHECK(z8p_af_is_active(tmp, 0, 0, 0, 0, 0, 0, &src, &p0s) == 1 &&
          src == Z8P_AF_SRC_P0 && p0s == 0u,
          "P0 701x470 not a large bird src=%u p0=%u", src, p0s);
    make_body_result(tmp, 4000u, 2600u, 700u, 471u, 900u);
    CHECK(z8p_af_is_active(tmp, 0, 0, 0, 0, 0, 0, &src, &p0s) == 1 &&
          src == Z8P_AF_SRC_P0 && p0s == 0u,
          "P0 700x471 not a large bird src=%u p0=%u", src, p0s);
    make_body_result(tmp, 2750u, 2250u, 5500u, 4500u, 900u);
    CHECK(z8p_af_is_active(tmp, 0, 0, 0, 0, 0, 0, &src, &p0s) == 1 &&
          src == Z8P_AF_SRC_P0 && p0s == 0u,
          "P0 5500x4500 rejected (large upper bound)");
    make_body_result(tmp, 2750u, 2250u, 5501u, 4500u, 900u);
    CHECK(z8p_af_is_active(tmp, 0, 0, 0, 0, 0, 0, 0, 0) == 0,
          "P0 5501x4500 accepted");
    make_body_result(tmp, 2750u, 2250u, 5500u, 4501u, 900u);
    CHECK(z8p_af_is_active(tmp, 0, 0, 0, 0, 0, 0, 0, 0) == 0,
          "P0 5500x4501 accepted");
    make_body_result(tmp, 4000u, 2600u, 400u, 300u, 199u);
    CHECK(z8p_af_is_active(tmp, 0, 0, 0, 0, 0, 0, 0, 0) == 0,
          "P0 score 199 accepted");
    make_body_result(tmp, Z8P_AF_FULL_W, 2600u, 400u, 300u, 900u);
    CHECK(z8p_af_is_active(tmp, 0, 0, 0, 0, 0, 0, 0, 0) == 0,
          "P0 cx == full-sensor width accepted");

    /* Small bird WITH P3 36x36: P3 wins, P0 is still R2-eligible. */
    make_body_result(base, 4000u, 2600u, 400u, 300u, 900u);
    put16(base + 0x10u + 0x60u, 4020u);
    put16(base + 0x10u + 0x62u, 2610u);
    put16(base + 0x10u + 0x64u, 36u);
    put16(base + 0x10u + 0x66u, 36u);
    put16(base + 0x10u + 0x68u, 888u);
    put16(base + 0x10u + 0x6Au, 0u);
    CHECK(z8p_af_is_active(base, 0, 0, 0, 0, 0, 0, &src, &p0s) == 1 &&
          src == Z8P_AF_SRC_P3 && p0s == 1u,
          "small P3 36x36 source=%u p0=%u", src, p0s);

    /* P3 31 px with a valid P0 falls through to the body. */
    put16(base + 0x10u + 0x64u, 31u);
    CHECK(z8p_af_is_active(base, 0, 0, 0, 0, 0, 0, &src, &p0s) == 1 &&
          src == Z8P_AF_SRC_P0, "P3 31 + P0 did not fall back");

    /* R14 Upgrade #3: a body-only 800x600 P0 is now a LARGE bird (p0_small
     * == 0); only >5500x4500 is rejected. */
    make_body_result(base, 4000u, 2600u, 800u, 600u, 900u);
    CHECK(z8p_af_is_active(base, 0, 0, 0, 0, 0, 0, &src, &p0s) == 1 &&
          src == Z8P_AF_SRC_P0 && p0s == 0u,
          "800x600 large bird src=%u p0=%u", src, p0s);
    CHECK(Z8P_AF_P0_LARGE_MAX_W == 5500u &&
          Z8P_AF_P0_LARGE_MAX_H == 4500u,
          "R14 large-bird bound is %ux%u (want 5500x4500)",
          Z8P_AF_P0_LARGE_MAX_W, Z8P_AF_P0_LARGE_MAX_H);
    CHECK(Z8P_AF_SYN_LARGE_MIN == 96u && Z8P_AF_SYN_LARGE_MAX == 360u,
          "R14 synthetic large P3 clamp is %u..%u (want 96..360)",
          Z8P_AF_SYN_LARGE_MIN, Z8P_AF_SYN_LARGE_MAX);

    CHECK(Z8P_AF_BIRD_MIN == 4000, "bird threshold is not 4000");
    CHECK(Z8P_AF_SHIFT_PCT == 45u, "head shift threshold is not 45%%");
    CHECK(Z8P_AF_BODY_SHIFT_PCT == 55u, "body shift threshold is not 55%%");
    CHECK(Z8P_AF_CONT_PCT == 150u, "continuity threshold is not 150%%");
    CHECK(Z8P_AF_FRESH_MS == 300u, "freshness window is not 300 ms");
    CHECK(Z8P_AF_FILE_WRITES == 2u, "AF file write budget is not 2");
    CHECK(Z8P_AF_FILE_MIN_FRAMES == 5u, "AF file minimum is not 5");
    CHECK(Z8P_AF_FILE_SEEN_FALLBACK == 60u,
          "AF file seen-frame fallback is not 60");
    CHECK(Z8P_AF_FILE_GAP_MS == 10000u, "AF file gap is not 10 s");
    CHECK(z8p_af_confidence_ok(4000, 0) == 1, "bird=4000 rejected");
    CHECK(z8p_af_confidence_ok(3999, 0) == 0, "bird=3999 accepted");
    CHECK(z8p_af_confidence_ok(10000, 0) == 1, "vis=0 rejected");
    CHECK(z8p_af_confidence_ok(10000, -1) == 0, "vis=-1 accepted");
    printf("AF activation/confidence predicates PASS (P3>=32, P0 fallback)\n");
}

static void test_success_reference_and_apply(void)
{
    static uint8_t pre[Z8P_RESULT_BYTES];
    static uint8_t cur[Z8P_RESULT_BYTES];
    static uint8_t ref_scratch[Z8P_SCRATCH_BYTES];
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    int32_t ref[82];
    int32_t xq, yq;
    uint32_t ex, ey;
    uint32_t i, maxdiff = 0u;
    int rc;

    reset_probe_state();
    make_d2_r_pattern();
    alloc_frames();
    setup_chain();
    fill_frames_from_cr1(1, 0);
    /* Stage 6F-b4: score == 925 is exactly the VetoNet-64 bypass boundary;
     * this Slim test must not run the veto model. */
    make_active_result(pre, 4385u, 2605u, 276u, 258u, Z8P_AF_VETO_SCORE_MAX);
    arm_box(c, pre);

    z8p_test_cv = 1000000000ull;
    z8p_result_ctx(0xA06C9DB00ull, 0ull, 0x40DADE50ull);
    CHECK(z8p_af_worker_step(c) == 1, "worker valid run rejected");
    CHECK(c->af.worker_runs == 1u && c->af.worker_ok == 1u,
          "worker counters %u/%u", c->af.worker_runs, c->af.worker_ok);
    CHECK((c->af.ff.seq & 1u) == 0u && c->af.ff.valid == 1u,
          "seqlock not committed seq=%u valid=%u", c->af.ff.seq,
          c->af.ff.valid);
    CHECK(c->af.ff.result_seq == 777u, "ff result_seq=%u",
          c->af.ff.result_seq);
    CHECK(c->af.ff.head_cx == 4385u && c->af.ff.head_cy == 2605u,
          "ff head=%u/%u", c->af.ff.head_cx, c->af.ff.head_cy);
    CHECK(c->af.ff.bird_logit >= 4000 && c->af.ff.vis_logit >= 0,
          "ff confidence bird/vis=%d/%d", c->af.ff.bird_logit,
          c->af.ff.vis_logit);
    CHECK(c->af.ff.dx_eye < 0 && c->af.ff.dx_eye > -124,
          "ff dx=%d outside 45%%", c->af.ff.dx_eye);
    CHECK(c->af.ff.dy_eye > -116 && c->af.ff.dy_eye < 116, "ff dy=%d",
          c->af.ff.dy_eye);

    rc = z8ai_infer(z8_probe_slim_blob, Z8P_SLIM_BYTES,
                    z8p_test_dma + Z8P_CROP_RGB_OFF, ref, ref_scratch,
                    sizeof(ref_scratch), NULL);
    CHECK(rc == 0, "reference inference rc=%d", rc);
    for (i = 0u; i < 82u; i++) {
        int32_t d = ref[i] - z8p_test_af_last_logits[i];
        uint32_t u = (uint32_t)(d < 0 ? -d : d);
        if (u > maxdiff) maxdiff = u;
    }
    CHECK(maxdiff == 0u, "AF worker logits max_abs_diff=%u", maxdiff);
    CHECK(z8p_test_af_last_logits[0] == c->af.ff.bird_logit &&
          z8p_test_af_last_logits[1] == c->af.ff.vis_logit,
          "published confidence differs from worker logits");
    z8p_crop_eye_q8(z8p_test_af_last_logits, &xq, &yq);
    z8p_crop_eye_to_full(494u, 288u, xq, yq, &ex, &ey);
    CHECK(ex == c->af.ff.eye_cx && ey == c->af.ff.eye_cy,
          "eye back-projection mismatch %u/%u vs %u/%u", ex, ey,
          c->af.ff.eye_cx, c->af.ff.eye_cy);
    printf("AF worker real Slim PASS bird=%d vis=%d dx=%d dy=%d "
           "max_abs_diff=%u\n", c->af.ff.bird_logit, c->af.ff.vis_logit,
           c->af.ff.dx_eye, c->af.ff.dy_eye, maxdiff);

    /* First lock is 100% raw: ff.dx_eye must equal eye_cx - head_cx. */
    CHECK((int32_t)c->af.ff.dx_eye ==
          (int32_t)c->af.ff.eye_cx - (int32_t)c->af.ff.head_cx,
          "first lock was not raw dx=%d eye=%u head=%u",
          c->af.ff.dx_eye, c->af.ff.eye_cx, c->af.ff.head_cx);

    /* Fresh V3 frame, same P3: the result hook must latch PRE, apply, then
     * latch LIVE. */
    memcpy(cur, pre, sizeof(cur));
    c->last_box_cv = 0ull;
    c->last_live_cv = 0ull;
    c->live_result_valid = 0u;
    z8p_test_cv = c->af.ff.cv;
    z8p_result_hook(cur, NULL);

    CHECK(c->af.applied_frames == 1u, "applied_frames=%u",
          c->af.applied_frames);
    CHECK(count_diff_bytes(pre, cur) <= 16, "writeback changed %d bytes",
          count_diff_bytes(pre, cur));
    CHECK(count_diff_bytes(pre, cur) >= 8, "writeback changed too few bytes");
    CHECK(diff_is_only_p3_centres(pre, cur), "writeback escaped P3 centre");
    for (i = 0u; i < 4u; i++) {
        const uint8_t *p = cur + 0x10u + i * 0x100u;
        CHECK(get16(p + 0x60u) == c->af.ff.eye_cx &&
              get16(p + 0x62u) == c->af.ff.eye_cy,
              "rec%u P3 not written", i);
    }
    CHECK(memcmp(c->latest_box_result, pre, Z8P_RESULT_BYTES) == 0,
          "latest_box_result was not the unmodified pre_P3");
    CHECK(get16(c->latest_live_result + 0x70u) == c->af.ff.eye_cx &&
          get16(c->latest_live_result + 0x72u) == c->af.ff.eye_cy,
          "latest_live_result was not post_P3");
    /* Phase R15: the legacy trace ring and the post-publish tuple are
     * retired (their stores were pure debug telemetry).  The writeback
     * itself, the applied counter and the hook context are unchanged. */
    CHECK(c->af.trace_count == 0u && c->af.trace[0].applied == 0u,
          "R15 trace ring not retired count=%u", c->af.trace_count);
    CHECK(c->af.pending.valid == 0u,
          "R15 pending tuple not retired valid=%u", c->af.pending.valid);
    CHECK(c->af.result_hook_sp == 0xA06C9DB00ull &&
          c->af.result_hook_daif == 0ull, "hook context capture");
    CHECK(c->af.max_shift_px != 0u, "max_shift_px=0");
    printf("AF apply PASS 16 bytes, pre/post latch, trace ring retired\n");
}

/* Phase R15: the Stage 6C-1 post-publish tuple existed only to feed the
 * legacy trace ring.  Both are retired, so this test now proves that the
 * exact same two-frame writeback still applies cleanly while the trace ring
 * and the parked tuple stay 100% zero. */
static void test_post_publish_flush(void)
{
    static uint8_t cur[Z8P_RESULT_BYTES];
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    uint32_t applied0 = c->af.applied_frames;

    CHECK(c->af.pending.valid == 0u, "R15 pending tuple was parked");
    CHECK(c->af.trace_count == 0u, "R15 trace ring was written");

    /* The stock publisher updates D[2]/R between frame N and frame N+1. */
    publish_d2_r(2001u, 941u, 91u, 85u, 601u, 293u, 25u, 25u);

    make_active_result(cur, 4385u, 2605u, 276u, 258u, 923u);
    z8p_test_cv += 1000000ull;
    CHECK(z8p_af_try_apply(c, cur) == 1, "frame N+1 apply failed");
    CHECK(c->af.applied_frames == applied0 + 1u, "applied count %u",
          c->af.applied_frames);
    CHECK(c->af.trace_count == 0u && c->af.pending.valid == 0u,
          "R15 trace/pending written on the applied path");

    publish_d2_r(2002u, 942u, 92u, 86u, 602u, 294u, 26u, 26u);
    make_active_result(cur, 4385u, 2605u, 276u, 258u, 923u);
    z8p_test_cv += 1000000ull;
    CHECK(z8p_af_try_apply(c, cur) == 1, "frame N+2 apply failed");
    CHECK(c->af.applied_frames == applied0 + 2u, "applied count %u",
          c->af.applied_frames);
    CHECK(c->af.trace_count == 0u, "R15 trace ring grew on frame N+2");
    printf("AF post-publish retirement PASS two applies, trace/pending zero\n");
}

/* Stage 6D-a3: body-only small bird (P0 400x300, empty P3) must be promoted
 * with Recipe R1 (P3 descriptor + rec+0x1C) and Recipe R2 (P0.cx/cy), while
 * every forbidden byte stays bit-identical and latest_box_result keeps the
 * pre-writeback P0 / empty P3 image. */
static void test_body_only_promotion(void)
{
    static uint8_t pre[Z8P_RESULT_BYTES];
    static uint8_t cur[Z8P_RESULT_BYTES];
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    uint32_t i, post_flags = 0u;

    reset_probe_state();
    make_d2_r_pattern();
    make_body_result(pre, 4000u, 2600u, 400u, 300u, 900u);
    arm_box(c, pre);
    seed_ff_src(c, 4000u, 2600u, 400u, 300u, 30, -10,
                1000000000ull, Z8P_AF_SRC_P0);
    z8p_test_cv = 1000000000ull;
    z8p_result_ctx(0xA06C9DB00ull, 0ull, 0x40DADE50ull);
    memcpy(cur, pre, sizeof(cur));
    z8p_result_hook(cur, NULL);

    CHECK(c->af.applied_frames == 1u, "body applied_frames=%u",
          c->af.applied_frames);
    CHECK(count_body_forbidden_diffs(pre, cur) == 0,
          "body writeback touched %d forbidden bytes",
          count_body_forbidden_diffs(pre, cur));
    CHECK(diff_is_body_promotion(pre, cur), "body writeback escaped R1+R2");
    CHECK(count_diff_bytes(pre, cur) >= 48 &&
          count_diff_bytes(pre, cur) <= 96,
          "body diff=%d outside the 24 B/record recipe",
          count_diff_bytes(pre, cur));
    for (i = 0u; i < 4u; i++) {
        const uint8_t *p = cur + 0x10u + i * 0x100u;
        CHECK(get16(p + 0x60u) == 4030u && get16(p + 0x62u) == 2590u,
              "rec%u P3 centre=%u/%u", i, get16(p + 0x60u),
              get16(p + 0x62u));
        CHECK(get16(p + 0x64u) == 180u && get16(p + 0x66u) == 150u,
              "rec%u syn=%ux%u", i, get16(p + 0x64u), get16(p + 0x66u));
        CHECK(get16(p + 0x68u) == 900u && get16(p + 0x6Au) == 0u,
              "rec%u syn score/flag", i);
        CHECK(get16(p + 0x6Cu) == 0u && get16(p + 0x6Eu) == 0u,
              "rec%u syn aux", i);
        CHECK(get16(p + 0x1Cu) == 900u, "rec%u score mirror=%u", i,
              get16(p + 0x1Cu));
        CHECK(get16(p + 0x24u) == 4030u && get16(p + 0x26u) == 2590u,
              "rec%u P0 centre not mirrored", i);
        CHECK(get16(p + 0x28u) == 400u && get16(p + 0x2Au) == 300u &&
              get16(p + 0x2Cu) == 900u && get16(p + 0x2Eu) == 0u,
              "rec%u P0 geometry/score/flag changed", i);
        CHECK(get16(p + 0xACu) == 0x7FFFu, "rec%u sentinel changed", i);
    }
    CHECK(memcmp(c->latest_box_result, pre, Z8P_RESULT_BYTES) == 0,
          "latest_box_result drifted from pre-writeback body-only P0");
    CHECK(get16(c->latest_box_result + 0x70u) == 0u,
          "latest_box_result P3 was not empty");
    CHECK(memcmp(c->latest_live_result, cur, Z8P_RESULT_BYTES) == 0,
          "latest_live_result is not the post-promotion image");
    /* Phase R15: the trace ring and the parked tuple are retired; the
     * recipe evidence lives in applied_frames and the exact writeback. */
    CHECK(c->af.trace_count == 0u && c->af.pending.valid == 0u,
          "R15 body trace/pending written count=%u valid=%u",
          c->af.trace_count, c->af.pending.valid);
    CHECK(c->af.applied_frames == 1u, "body applied=%u",
          c->af.applied_frames);
    printf("AF body-only R1+R2 PASS diff=%d syn=180x150 trace=retired\n",
           count_diff_bytes(pre, cur));

    /* Frame N+1 must still apply the exact same recipe and keep the ring
     * empty. */
    publish_d2_r(3001u, 951u, 93u, 87u, 701u, 295u, 27u, 27u);
    memcpy(cur, pre, sizeof(cur));
    z8p_test_cv += 1000000ull;
    z8p_result_hook(cur, NULL);
    CHECK(c->af.applied_frames == 2u, "body frame N+1 applied=%u",
          c->af.applied_frames);
    CHECK(c->af.trace_count == 0u && c->af.pending.valid == 0u,
          "R15 body trace/pending written on frame N+1");
    printf("AF body post-publish retirement PASS frame N+1 applied=2\n");
}

/* Stage 6D-a3: oversized body rejection and source-mismatch safety. */
static void test_oversized_and_source_mismatch(void)
{
    static uint8_t cur[Z8P_RESULT_BYTES];
    static uint8_t before[Z8P_RESULT_BYTES];
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    uint32_t applied0;

    reset_probe_state();
    make_d2_r_pattern();
    /* R14: only a P0 beyond the 5500x4500 large-bird bound is oversized. */
    make_body_result(cur, 4000u, 2600u, 6000u, 5000u, 900u);
    memcpy(before, cur, sizeof(cur));
    CHECK(z8p_af_is_active(cur, 0, 0, 0, 0, 0, 0, 0, 0) == 0,
          "6000x5000 body active");
    seed_ff_src(c, 4000u, 2600u, 6000u, 5000u, 0, 0,
                1000000000ull, Z8P_AF_SRC_P0);
    z8p_test_cv = 1000000000ull;
    applied0 = c->af.applied_frames;
    CHECK(z8p_af_try_apply(c, cur) == 0, "oversized body applied");
    CHECK(c->af.applied_frames == applied0, "oversized changed applied");
    CHECK(count_diff_bytes(before, cur) == 0, "oversized wrote %d bytes",
          count_diff_bytes(before, cur));

    /* P3 current frame, P0-sourced record: never cross-apply. */
    make_active_result(cur, 4385u, 2605u, 276u, 258u, 923u);
    memcpy(before, cur, sizeof(cur));
    seed_ff_src(c, 4385u, 2605u, 276u, 258u, 30, 0,
                1000000000ull, Z8P_AF_SRC_P0);
    CHECK(z8p_af_try_apply(c, cur) == 0, "P0->P3 source mismatch applied");
    CHECK(count_diff_bytes(before, cur) == 0,
          "P0->P3 source mismatch wrote bytes");

    /* P0 current frame, P3-sourced record: never cross-apply. */
    make_body_result(cur, 4000u, 2600u, 400u, 300u, 900u);
    memcpy(before, cur, sizeof(cur));
    seed_ff(c, 4000u, 2600u, 400u, 300u, 30, 0, 1000000000ull);
    CHECK(z8p_af_try_apply(c, cur) == 0, "P3->P0 source mismatch applied");
    CHECK(count_diff_bytes(before, cur) == 0,
          "P3->P0 source mismatch wrote bytes");
    printf("AF oversized body + source mismatch PASS (0 bytes)\n");
}

/* Stage 6D-a3: small bird WITH P3 writes P3+R2 (32 B); large bird WITH P3
 * writes only the 16-byte P3 centre (no R2 on a large body). */
static void test_p3_and_body_recipes(void)
{
    static uint8_t pre[Z8P_RESULT_BYTES];
    static uint8_t cur[Z8P_RESULT_BYTES];
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    uint32_t i;

    reset_probe_state();
    make_d2_r_pattern();
    make_body_result(pre, 4000u, 2600u, 400u, 300u, 900u);
    for (i = 0u; i < 4u; i++) {
        uint8_t *p = pre + 0x10u + i * 0x100u;
        put16(p + 0x60u, 4010u);
        put16(p + 0x62u, 2610u);
        put16(p + 0x64u, 36u);
        put16(p + 0x66u, 36u);
        put16(p + 0x68u, 888u);
        put16(p + 0x6Au, 0u);
    }
    seed_ff(c, 4010u, 2610u, 36u, 36u, 12, -8, 1000000000ull);
    memcpy(cur, pre, sizeof(cur));
    z8p_test_cv = 1000000000ull;
    z8p_result_hook(cur, NULL);
    CHECK(c->af.applied_frames == 1u, "small-P3 applied=%u",
          c->af.applied_frames);
    CHECK(count_diff_bytes(pre, cur) >= 8 &&
          count_diff_bytes(pre, cur) <= 32,
          "small P3 diff=%d outside the 32-byte P3+R2 recipe",
          count_diff_bytes(pre, cur));
    CHECK(diff_is_p3_and_p0_centres(pre, cur),
          "small P3 writeback escaped P3/P0 centres");
    CHECK(c->af.trace_count == 0u && c->af.applied_frames == 1u,
          "R15 small P3 trace/applied=%u/%u", c->af.trace_count,
          c->af.applied_frames);
    for (i = 0u; i < 4u; i++) {
        const uint8_t *p = cur + 0x10u + i * 0x100u;
        CHECK(get16(p + 0x60u) == 4022u && get16(p + 0x62u) == 2602u,
              "small P3 rec%u centre", i);
        CHECK(get16(p + 0x24u) == 4022u && get16(p + 0x26u) == 2602u,
              "small P3 rec%u P0 mirror", i);
    }
    printf("AF small P3 + R2 PASS diff=%d trace=retired\n",
           count_diff_bytes(pre, cur));

    reset_probe_state();
    make_d2_r_pattern();
    make_body_result(pre, 4000u, 2600u, 800u, 600u, 900u);
    for (i = 0u; i < 4u; i++) {
        uint8_t *p = pre + 0x10u + i * 0x100u;
        put16(p + 0x60u, 4385u);
        put16(p + 0x62u, 2605u);
        put16(p + 0x64u, 276u);
        put16(p + 0x66u, 258u);
        put16(p + 0x68u, 923u);
        put16(p + 0x6Au, 0u);
    }
    seed_ff(c, 4385u, 2605u, 276u, 258u, 20, 5, 1000000000ull);
    memcpy(cur, pre, sizeof(cur));
    z8p_test_cv = 1000000000ull;
    z8p_result_hook(cur, NULL);
    CHECK(c->af.applied_frames == 1u, "large-P3 applied=%u",
          c->af.applied_frames);
    CHECK(count_diff_bytes(pre, cur) >= 4 &&
          count_diff_bytes(pre, cur) <= 16,
          "large P3 diff=%d outside the 16-byte P3-only recipe",
          count_diff_bytes(pre, cur));
    CHECK(diff_is_only_p3_centres(pre, cur), "large P3 escaped P3 centre");
    CHECK(c->af.trace_count == 0u && c->af.applied_frames == 1u,
          "R15 large P3 trace/applied=%u/%u (R2 must be absent)",
          c->af.trace_count, c->af.applied_frames);
    CHECK(get16(cur + 0x10u + 0x24u) == 4000u &&
          get16(cur + 0x10u + 0x26u) == 2600u,
          "large P0 centre was mirrored");
    printf("AF large P3 only PASS diff=%d flags=0x%X no-R2\n",
           count_diff_bytes(pre, cur), c->af.trace[0].flags);
}

/* Stage 6D-a3: worker crops around the small P0 body and uses the 55% body
 * shift bound; a P3 -> P0 source change bypasses the EMA (100% raw). */
static void test_body_worker_55pct(void)
{
    static uint8_t p3box[Z8P_RESULT_BYTES];
    static uint8_t p0box[Z8P_RESULT_BYTES];
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    int32_t dx;

    reset_probe_state();
    make_d2_r_pattern();
    alloc_frames();
    setup_chain();
    fill_frames_from_cr1_shift(16u, 0);
    make_active_result(p3box, 4385u, 2605u, 276u, 258u,
                       Z8P_AF_VETO_SCORE_MAX);
    arm_box(c, p3box);
    z8p_test_cv = 1000000000ull;
    CHECK(z8p_af_worker_step(c) == 1, "P3 arm failed");
    CHECK(c->af.ff.src_slot == Z8P_AF_SRC_P3, "P3 arm src=%u",
          c->af.ff.src_slot);

    /* Same centre/size class but a 400x300 body, and the unshifted CR1 crop
     * whose eye is ~172 px from the body centre: 45% of 276 = 124 rejects it,
     * 55% of 400 = 220 accepts it. */
    make_body_result(p0box, 4385u, 2605u, 400u, 300u,
                     Z8P_AF_VETO_SCORE_MAX);
    arm_box(c, p0box);
    fill_frames_from_cr1(0, 0);
    z8p_test_cv += 1000000ull;
    CHECK(z8p_af_worker_step(c) == 1, "body worker 55%% rejected");
    CHECK(c->af.ff.src_slot == Z8P_AF_SRC_P0, "body worker src=%u",
          c->af.ff.src_slot);
    CHECK(c->af.ff.head_w == 400u && c->af.ff.head_h == 300u,
          "body worker head=%ux%u", c->af.ff.head_w, c->af.ff.head_h);
    dx = c->af.ff.dx_eye;
    CHECK(dx > 124 || dx < -124, "body shift did not exceed the old 45%% bound");
    CHECK(dx <= 220 && dx >= -220, "body shift=%d outside 55%%", dx);
    CHECK((int32_t)c->af.ff.dx_eye ==
          (int32_t)c->af.ff.eye_cx - 4385,
          "source change did not bypass EMA dx=%d eye=%u",
          c->af.ff.dx_eye, c->af.ff.eye_cx);
    printf("AF body worker 55%% PASS src=P0 dx=%d head=400x300 raw\n", dx);
}

/* Stage 6C-1: zoom-invariant integer scaling. */
static void test_zoom_invariant_scaling(void)
{
    static uint8_t pre[Z8P_RESULT_BYTES];
    static uint8_t cur[Z8P_RESULT_BYTES];
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    uint32_t applied0;

    reset_probe_state();
    make_d2_r_pattern();
    seed_ff(c, 4385u, 2605u, 100u, 100u, 20, -10,
            1000000000ull);
    make_active_result(cur, 4385u, 2605u, 200u, 200u, 923u);
    memcpy(pre, cur, sizeof(pre));
    z8p_test_cv = 1000000000ull;
    applied0 = c->af.applied_frames;
    CHECK(z8p_af_try_apply(c, cur) == 1, "zoom-scaled apply failed");
    CHECK(c->af.applied_frames == applied0 + 1u, "zoom applied count");
    CHECK(count_diff_bytes(pre, cur) >= 8 && count_diff_bytes(pre, cur) <= 16,
          "zoom diff=%d outside the 16-byte span", count_diff_bytes(pre, cur));
    CHECK(diff_is_only_p3_centres(pre, cur), "zoom escaped P3");
    CHECK(get16(cur + 0x70u) == 4425u && get16(cur + 0x72u) == 2585u,
          "zoom post cx/cy=%u/%u expected 4425/2585",
          get16(cur + 0x70u), get16(cur + 0x72u));
    CHECK(c->af.trace_count == 0u,
          "R15 zoom trace ring not retired count=%u", c->af.trace_count);

    /* Same record, half the current head: the offset halves exactly. */
    seed_ff(c, 4385u, 2605u, 100u, 100u, 20, -10,
            1000000000ull);
    make_active_result(cur, 4385u, 2605u, 100u, 100u, 923u);
    memcpy(pre, cur, sizeof(pre));
    CHECK(z8p_af_try_apply(c, cur) == 1, "zoom-half apply failed");
    CHECK(get16(cur + 0x70u) == 4405u && get16(cur + 0x72u) == 2595u,
          "zoom-half post cx/cy=%u/%u expected 4405/2595",
          get16(cur + 0x70u), get16(cur + 0x72u));
    /* Scaled offset beyond 45% of the current head must write zero bytes. */
    seed_ff(c, 4385u, 2605u, 100u, 100u, 50, 0,
            1000000000ull);
    make_active_result(cur, 4385u, 2605u, 200u, 200u, 923u);
    memcpy(pre, cur, sizeof(cur));
    CHECK(z8p_af_try_apply(c, cur) == 0, "zoom overflow applied");
    CHECK(count_diff_bytes(pre, cur) == 0, "zoom overflow wrote bytes");
    CHECK(c->af.reject_shift >= 1u, "zoom overflow shift counter");
    printf("AF zoom-invariant integer scaling PASS dx=%d->%d\n",
           20, 40);
}

/* Stage 6C-1: EMA on consecutive same-bird locks, 100% raw on first lock. */
static void test_ema_smoothing(void)
{
    static uint8_t box[Z8P_RESULT_BYTES];
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    int32_t raw_a, raw_b, expect, expect_y, raw_ay, raw_by;

    reset_probe_state();
    make_d2_r_pattern();
    alloc_frames();
    setup_chain();
    fill_frames_from_cr1_shift(16u, 0);
    make_active_result(box, 4385u, 2605u, 276u, 258u,
                       Z8P_AF_VETO_SCORE_MAX);
    arm_box(c, box);
    z8p_test_cv = 1000000000ull;
    CHECK(z8p_af_worker_step(c) == 1, "EMA lock A failed");
    raw_a = c->af.ff.dx_eye;
    raw_ay = c->af.ff.dy_eye;
    CHECK((int32_t)c->af.ff.dx_eye ==
          (int32_t)c->af.ff.eye_cx - 4385,
          "first lock A not raw");

    z8p_af_clear_ff(c);
    fill_frames_from_cr1_shift(20u, 0);
    arm_box(c, box);
    z8p_test_cv += 1000000ull;
    CHECK(z8p_af_worker_step(c) == 1, "EMA lock B failed");
    raw_b = c->af.ff.dx_eye;
    raw_by = c->af.ff.dy_eye;
    CHECK((int32_t)c->af.ff.dx_eye ==
          (int32_t)c->af.ff.eye_cx - 4385,
          "first lock B not raw");
    CHECK(raw_a != raw_b, "EMA fixture did not move the eye (%d)", raw_a);

    fill_frames_from_cr1_shift(16u, 0);
    arm_box(c, box);
    z8p_test_cv += 1000000ull;
    CHECK(z8p_af_worker_step(c) == 1, "EMA lock C failed");
    expect = (raw_b * 3 + raw_a * 5 + (raw_a >= 0 ? 4 : -4)) / 8;
    expect_y = (raw_by * 3 + raw_ay * 5 + (raw_ay >= 0 ? 4 : -4)) / 8;
    CHECK(c->af.ff.dx_eye == (int16_t)expect,
          "EMA dx=%d expected %d (raw_a=%d raw_b=%d)", c->af.ff.dx_eye,
          expect, raw_a, raw_b);
    CHECK(c->af.ff.dy_eye == (int16_t)expect_y,
          "EMA dy=%d expected %d (raw_ay=%d raw_by=%d)", c->af.ff.dy_eye,
          expect_y, raw_ay, raw_by);
    CHECK(c->af.ff.dx_eye != raw_a, "EMA did not smooth");
    printf("AF EMA 5/8 PASS raw=%d/%d ema=%d (expect %d)\n", raw_a, raw_b,
           c->af.ff.dx_eye, expect);
}

/* Stage 6C-1: 45% shift, 150% continuity, 300 ms freshness boundaries. */
static void test_new_thresholds(void)
{
    static uint8_t pre[Z8P_RESULT_BYTES];
    static uint8_t cur[Z8P_RESULT_BYTES];
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;

    /* continuity: 100 px and 414 px are inside 1.5 x 276; 415 is outside. */
    reset_probe_state();
    make_d2_r_pattern();
    seed_ff(c, 4385u, 2605u, 276u, 258u, 0, 0, 1000000000ull);
    make_active_result(cur, 4485u, 2605u, 276u, 258u, 923u);
    z8p_test_cv = 1000000000ull;
    CHECK(z8p_af_try_apply(c, cur) == 1,
          "100 px pan rejected by 150%% continuity");
    CHECK(c->af.reject_continuity == 0u, "100 px counted a continuity reject");

    seed_ff(c, 4385u, 2605u, 276u, 258u, 0, 0, 1000000000ull);
    make_active_result(cur, 4799u, 2605u, 276u, 258u, 923u);
    CHECK(z8p_af_try_apply(c, cur) == 1,
          "414 px pan rejected (limit is 414)");
    seed_ff(c, 4385u, 2605u, 276u, 258u, 0, 0, 1000000000ull);
    make_active_result(cur, 4800u, 2605u, 276u, 258u, 923u);
    memcpy(pre, cur, sizeof(cur));
    CHECK(z8p_af_try_apply(c, cur) == 0, "415 px pan accepted");
    CHECK(count_diff_bytes(pre, cur) == 0, "continuity reject wrote bytes");
    CHECK(c->af.reject_continuity >= 1u, "continuity counter");

    /* shift: 124 px == 44.9% of 276 is accepted, 125 px is rejected. */
    reset_probe_state();
    make_d2_r_pattern();
    seed_ff(c, 4385u, 2605u, 276u, 258u, 124, 0, 1000000000ull);
    make_active_result(cur, 4385u, 2605u, 276u, 258u, 923u);
    z8p_test_cv = 1000000000ull;
    CHECK(z8p_af_try_apply(c, cur) == 1, "45%% shift boundary rejected");
    seed_ff(c, 4385u, 2605u, 276u, 258u, 125, 0, 1000000000ull);
    make_active_result(cur, 4385u, 2605u, 276u, 258u, 923u);
    memcpy(pre, cur, sizeof(cur));
    CHECK(z8p_af_try_apply(c, cur) == 0, "125 px shift accepted");
    CHECK(count_diff_bytes(pre, cur) == 0, "shift reject wrote bytes");

    /* freshness: exactly 300 ms is accepted, 301 ms is stale. */
    reset_probe_state();
    make_d2_r_pattern();
    seed_ff(c, 4385u, 2605u, 276u, 258u, -45, 1,
            1000000000ull - 300000000ull);
    make_active_result(cur, 4385u, 2605u, 276u, 258u, 923u);
    z8p_test_cv = 1000000000ull;
    CHECK(z8p_af_try_apply(c, cur) == 1, "300 ms record rejected as stale");
    seed_ff(c, 4385u, 2605u, 276u, 258u, -45, 1,
            1000000000ull - 301000000ull);
    make_active_result(cur, 4385u, 2605u, 276u, 258u, 923u);
    memcpy(pre, cur, sizeof(cur));
    CHECK(z8p_af_try_apply(c, cur) == 0, "301 ms record accepted");
    CHECK(count_diff_bytes(pre, cur) == 0, "stale reject wrote bytes");
    CHECK(c->af.reject_stale >= 1u, "stale counter");
    printf("AF thresholds PASS shift<=45%% continuity<=150%% fresh<=300ms\n");
}

static void test_gate_zero_writes(void)
{
    static uint8_t cur[Z8P_RESULT_BYTES];
    static uint8_t before[Z8P_RESULT_BYTES];
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    uint32_t applied0;

    reset_probe_state();
    make_d2_r_pattern();
    seed_ff(c, 4385u, 2605u, 276u, 258u, -45, 1, 1000000000ull);
    z8p_test_cv = 1000000000ull;

    /* Stale: 301 ms after the record. */
    make_active_result(cur, 4385u, 2605u, 276u, 258u, 923u);
    memcpy(before, cur, sizeof(cur));
    applied0 = c->af.applied_frames;
    z8p_test_cv = 1000000000ull + 301000000ull;
    CHECK(z8p_af_try_apply(c, cur) == 0, "stale record applied");
    CHECK(c->af.applied_frames == applied0, "stale changed applied count");
    CHECK(count_diff_bytes(before, cur) == 0, "stale wrote bytes");
    CHECK(c->af.reject_stale >= 1u, "stale counter");

    /* Continuity: current head moved by 416 px > 1.5 x 276. */
    reset_probe_state();
    make_d2_r_pattern();
    seed_ff(c, 4385u, 2605u, 276u, 258u, -45, 1, 1000000000ull);
    z8p_test_cv = 1000000000ull;
    make_active_result(cur, 4801u, 2605u, 276u, 258u, 923u);
    memcpy(before, cur, sizeof(cur));
    CHECK(z8p_af_try_apply(c, cur) == 0, "discontinuous record applied");
    CHECK(count_diff_bytes(before, cur) == 0, "continuity wrote bytes");
    CHECK(c->af.reject_continuity >= 1u, "continuity counter");

    /* Shift re-check: poison the feed-forward dx beyond 45%. */
    reset_probe_state();
    make_d2_r_pattern();
    seed_ff(c, 4385u, 2605u, 276u, 258u, 125, 0, 1000000000ull);
    z8p_test_cv = 1000000000ull;
    make_active_result(cur, 4385u, 2605u, 276u, 258u, 923u);
    memcpy(before, cur, sizeof(cur));
    CHECK(z8p_af_try_apply(c, cur) == 0, "shift-overflow record applied");
    CHECK(count_diff_bytes(before, cur) == 0, "shift gate wrote bytes");
    CHECK(c->af.reject_shift >= 1u, "shift counter");

    /* Odd seqlock / invalid record: pass-through, zero writes. */
    seed_ff(c, 4385u, 2605u, 276u, 258u, -45, 1, 1000000000ull);
    memcpy(before, cur, sizeof(cur));
    c->af.ff.seq |= 1u;
    CHECK(z8p_af_try_apply(c, cur) == 0, "odd seqlock applied");
    CHECK(count_diff_bytes(before, cur) == 0, "odd seqlock wrote bytes");
    c->af.ff.seq &= ~1u;
    c->af.ff.valid = 0u;
    CHECK(z8p_af_try_apply(c, cur) == 0, "invalid ff applied");
    CHECK(count_diff_bytes(before, cur) == 0, "invalid ff wrote bytes");
    c->af.ff.valid = 1u;
    printf("AF stale/continuity/shift/seqlock gates PASS (0 bytes)\n");
}

static void test_worker_rejections(void)
{
    static uint8_t pre[Z8P_RESULT_BYTES];
    static uint8_t cur[Z8P_RESULT_BYTES];
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    uint32_t rc0, applied0;

    /* Unshifted Run #4 CR1 content: eye is ~172 px from P3 centre, outside
     * 45% of 276 = 124, so the worker must reject on shift. */
    reset_probe_state();
    make_d2_r_pattern();
    setup_chain();
    fill_frames_from_cr1(0, 0);
    make_active_result(pre, 4385u, 2605u, 276u, 258u, Z8P_AF_VETO_SCORE_MAX);
    arm_box(c, pre);
    z8p_test_cv = 1000000000ull;
    rc0 = c->af.worker_runs;
    CHECK(z8p_af_worker_step(c) == 0, "out-of-bound eye published");
    CHECK(c->af.worker_runs == rc0 + 1u, "worker run not counted");
    CHECK(c->af.ff.valid == 0u, "reject path left ff valid");
    CHECK(c->af.reject_shift >= 1u, "worker shift reject counter");
    memcpy(cur, pre, sizeof(cur));
    applied0 = c->af.applied_frames;
    CHECK(z8p_af_try_apply(c, cur) == 0, "rejected record applied");
    CHECK(count_diff_bytes(pre, cur) == 0, "rejected worker wrote bytes");
    CHECK(c->af.applied_frames == applied0, "rejected worker incremented apply");
    printf("AF worker shift gate PASS (0 bytes)\n");

    /* Black 96x64 crop: bird logit < 4000, so confidence must reject. */
    reset_probe_state();
    make_d2_r_pattern();
    setup_chain();
    fill_frames_from_cr1(0, 1);
    make_active_result(pre, 4385u, 2605u, 276u, 258u, Z8P_AF_VETO_SCORE_MAX);
    arm_box(c, pre);
    z8p_test_cv = 1000000000ull;
    CHECK(z8p_af_worker_step(c) == 0, "low-confidence crop published");
    CHECK(c->af.ff.valid == 0u, "low-confidence ff valid");
    CHECK(c->af.reject_conf >= 1u, "confidence reject counter");
    CHECK(c->af.worker_ok == 0u, "low-confidence worker_ok=%u",
          c->af.worker_ok);
    memcpy(cur, pre, sizeof(cur));
    CHECK(z8p_af_try_apply(c, cur) == 0, "low-confidence record applied");
    CHECK(count_diff_bytes(pre, cur) == 0, "low-confidence wrote bytes");
    printf("AF worker confidence gate PASS (0 bytes)\n");
}

/* Stage 6B-2 anti-flicker regression: a transient tear retry must preserve a
 * valid feed-forward record, while a genuine confidence/deactivation failure
 * must clear it. */
static void test_ff_lifecycle_policy(void)
{
    static uint8_t pre[Z8P_RESULT_BYTES];
    static uint8_t cur[Z8P_RESULT_BYTES];
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    uint32_t seq0, runs0;

    reset_probe_state();
    make_d2_r_pattern();
    alloc_frames();
    setup_chain();
    fill_frames_from_cr1(1, 0);
    make_active_result(pre, 4385u, 2605u, 276u, 258u, Z8P_AF_VETO_SCORE_MAX);
    arm_box(c, pre);
    z8p_test_cv = 1000000000ull;
    CHECK(z8p_af_worker_step(c) == 1, "ff-policy precondition worker");
    CHECK(c->af.ff.valid == 1u, "ff-policy precondition valid");
    seq0 = c->af.ff.seq;

    /* All four candidate rows change during the double-read: transient tear. */
    g_tear_waits = 0u;
    z8p_test_wait_hook = tear_all_rows_wait;
    CHECK(z8p_af_worker_step(c) == 0, "all-tear worker returned success");
    z8p_test_wait_hook = 0;
    CHECK(g_tear_waits == 4u, "all-tear wait calls=%u", g_tear_waits);
    CHECK(c->af.reject_tear >= 1u, "all-tear reject counter=%u",
          c->af.reject_tear);
    CHECK(c->af.ff.valid == 1u, "transient tear wiped ff.valid");
    CHECK(c->af.ff.seq == seq0, "transient tear changed ff.seq %u->%u",
          seq0, c->af.ff.seq);
    CHECK(c->af.ff.head_cx == 4385u && c->af.ff.head_cy == 2605u &&
          c->af.ff.result_seq == 777u, "transient tear changed ff record");
    CHECK(c->af.worker_ok == 1u, "transient tear changed worker_ok=%u",
          c->af.worker_ok);

    /* The preserved record is still usable during the tear retry. */
    make_active_result(cur, 4385u, 2605u, 276u, 258u, Z8P_AF_VETO_SCORE_MAX);
    z8p_test_cv = c->af.ff.cv;
    c->af.ff.cv = z8p_test_cv;
    CHECK(z8p_af_try_apply(c, cur) == 1,
          "record preserved across tear was not applied");
    CHECK(count_diff_bytes(pre, cur) <= 16 && count_diff_bytes(pre, cur) >= 8,
          "preserved record wrote %d bytes", count_diff_bytes(pre, cur));
    CHECK(diff_is_only_p3_centres(pre, cur),
          "preserved record escaped P3 centre");
    printf("AF ff tear-preserve PASS valid=1 seq=%u head=%u/%u\n",
           c->af.ff.seq, c->af.ff.head_cx, c->af.ff.head_cy);

    /* Genuine low confidence must clear. */
    fill_frames_from_cr1(0, 1);
    arm_box(c, pre);
    z8p_test_cv += 1000000ull;
    CHECK(z8p_af_worker_step(c) == 0, "low-confidence ff-policy published");
    CHECK(c->af.ff.valid == 0u, "low confidence left ff.valid=1");
    CHECK(c->af.reject_conf >= 1u, "ff-policy confidence counter");
    printf("AF ff low-confidence clear PASS reject_conf=%u\n",
           c->af.reject_conf);

    /* Genuine deactivation (class 6) must clear. */
    fill_frames_from_cr1(1, 0);
    arm_box(c, pre);
    z8p_test_cv += 1000000ull;
    CHECK(z8p_af_worker_step(c) == 1, "ff-policy re-arm worker");
    CHECK(c->af.ff.valid == 1u, "ff-policy re-arm valid");
    put32(c->latest_box_result + 0x10u + 0x14u, 6u);
    runs0 = c->af.worker_runs;
    CHECK(z8p_af_worker_step(c) == 0, "class-6 box published");
    CHECK(c->af.ff.valid == 0u, "class-6 deactivation left ff.valid=1");
    CHECK(c->af.worker_runs == runs0, "class-6 counted a worker run");

    /* No active box at all must clear. */
    arm_box(c, pre);
    CHECK(z8p_af_worker_step(c) == 1, "ff-policy third arm worker");
    CHECK(c->af.ff.valid == 1u, "ff-policy third arm valid");
    c->latest_box_valid = 0u;
    CHECK(z8p_af_worker_step(c) == 0, "no-box worker returned success");
    CHECK(c->af.ff.valid == 0u, "no-box deactivation left ff.valid=1");
    printf("AF ff clear policy PASS inactive/no-box/confidence\n");
}

/* ------------------------------------------------------------------ */
/* Stage 6F-b4 Recipe V (VetoNet-64) matrix                            */
/* ------------------------------------------------------------------ */
static void fill_all_neutral(void)
{
    uint32_t i;
    for (i = 0u; i < 4u; i++) fill_frame_neutral(i);
}

static void seed_veto(z8p_control_t *c, uint16_t cx, uint16_t cy,
                      uint16_t w, uint16_t h, int32_t margin, uint64_t cv,
                      uint8_t src)
{
    c->af.veto.seq = 2u;
    c->af.veto.valid = 1u;
    c->af.veto.cv = cv;
    c->af.veto.cx = cx;
    c->af.veto.cy = cy;
    c->af.veto.w = w;
    c->af.veto.h = h;
    c->af.veto.margin = margin;
    c->af.veto.src_slot = src;
}

/* Active class-1 result whose rec0..3 are class 1 / subcode 1 / flags byte
 * 0, with every P0..P5 (w,h) pair set to a non-zero sentinel, and whose
 * rec4..rec6 are class 6 / subcode 3 with their own sentinels. */
static void make_veto_recipe_result(uint8_t *r, uint16_t cx, uint16_t cy,
                                    uint16_t w, uint16_t h, uint32_t score)
{
    static const uint16_t wh[6] = { 0x28u, 0x3Cu, 0x50u, 0x64u, 0x78u, 0x8Cu };
    uint32_t i, k;

    make_active_result(r, cx, cy, w, h, score);
    for (i = 0u; i < 4u; i++) {
        uint8_t *p = r + 0x10u + (uint64_t)i * 0x100u;
        put32(p + 0x08u, 0u);        /* flags byte0 == 0 */
        put32(p + 0x0Cu, 1u);        /* subcode 1 */
        for (k = 0u; k < 6u; k++) {
            if (k == 3u) continue;   /* P3 defines the active box */
            put16(p + wh[k] + 0u, (uint16_t)(0x1111u + i * 16u + k));
            put16(p + wh[k] + 2u, (uint16_t)(0x2222u + i * 16u + k));
        }
    }
    for (i = 0u; i < 3u; i++) {
        uint8_t *p = r + 0x410u + (uint64_t)i * 0x100u;
        put32(p + 0x08u, 0u);
        put32(p + 0x0Cu, 3u);        /* class 6 subcode 3 */
        put32(p + 0x14u, 6u);
        for (k = 0u; k < 6u; k++) {
            put16(p + wh[k] + 0u, (uint16_t)(0x3333u + i * 16u + k));
            put16(p + wh[k] + 2u, (uint16_t)(0x4444u + i * 16u + k));
        }
    }
}

/* Exactly 24 B per matching record: only P0..P5 (w,h) may change, and every
 * changed byte must become 0.  Returns the number of changed bytes or -1 if
 * a forbidden byte changed. */
static int veto_diff_ok(const uint8_t *a, const uint8_t *b)
{
    static const uint32_t allowed[6] = { 0x28u, 0x3Cu, 0x50u, 0x64u,
                                         0x78u, 0x8Cu };
    uint32_t i, k;
    int n = 0;

    for (i = 0u; i < Z8P_RESULT_BYTES; i++) {
        uint32_t off, rec, ro;
        int ok = 0;
        if (a[i] == b[i]) continue;
        if (b[i] != 0u) return -1;
        if (i < 0x10u) return -1;
        off = i - 0x10u;
        rec = off / 0x100u;
        ro = off % 0x100u;
        if (rec >= 4u) return -1;
        for (k = 0u; k < 6u; k++) {
            if (ro >= allowed[k] && ro < allowed[k] + 4u) ok = 1;
        }
        if (ok == 0) return -1;
        n++;
    }
    return n;
}

static int trace_has_flag(const z8p_control_t *c, uint32_t flag)
{
    uint32_t i;
    for (i = 0u; i < Z8P_AF_TRACE_N; i++) {
        if ((c->af.trace[i].flags & flag) != 0u) return 1;
    }
    return 0;
}

/* score >= 925 must bypass VetoNet-64 completely: no veto inference, no
 * veto record, and the hot path must never suppress. */
static void test_veto_bypass(void)
{
    static uint8_t pre[Z8P_RESULT_BYTES];
    static uint8_t cur[Z8P_RESULT_BYTES];
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;

    reset_probe_state();
    make_d2_r_pattern();
    alloc_frames();
    setup_chain();
    fill_all_neutral();
    make_active_result(pre, 4385u, 2605u, 276u, 258u, Z8P_AF_VETO_SCORE_MAX);
    arm_box(c, pre);
    z8p_test_cv = 1000000000ull;
    CHECK(z8p_af_worker_step(c) == 0, "bypass worker published on neutral");
    CHECK(c->af.worker_runs == 1u, "bypass worker_runs=%u",
          c->af.worker_runs);
    CHECK(c->af.veto_runs == 0u, "score>=925 ran VetoNet (%u)",
          c->af.veto_runs);
    CHECK(c->af.veto_streak == 0u && c->af.veto.valid == 0u,
          "bypass left veto state streak=%u valid=%u", c->af.veto_streak,
          c->af.veto.valid);
    CHECK(c->af.reject_conf >= 1u, "bypass did not reach the Slim path");

    seed_veto(c, 4385u, 2605u, 276u, 258u, -9000, z8p_test_cv,
              Z8P_AF_SRC_P3);
    make_veto_recipe_result(cur, 4385u, 2605u, 276u, 258u,
                            Z8P_AF_VETO_SCORE_MAX);
    memcpy(pre, cur, sizeof(pre));
    CHECK(z8p_af_try_apply(c, cur) == 0, "bypass hot path applied");
    CHECK(veto_diff_ok(pre, cur) == 0 && count_diff_bytes(pre, cur) == 0,
          "score>=925 hot path suppressed %d bytes", count_diff_bytes(pre, cur));
    CHECK(c->af.veto_applied == 0u, "bypass counted a suppression");
    printf("AF veto score>=925 bypass PASS 0 ms, 0 veto runs, 0 bytes\n");
}

/* K = 1: one low-margin confirmation must not publish a veto. */
static void test_veto_k1(void)
{
    static uint8_t pre[Z8P_RESULT_BYTES];
    static uint8_t cur[Z8P_RESULT_BYTES];
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;

    reset_probe_state();
    make_d2_r_pattern();
    alloc_frames();
    setup_chain();
    fill_all_neutral();
    make_active_result(pre, 4385u, 2605u, 276u, 258u, 923u);
    arm_box(c, pre);
    z8p_test_cv = 1000000000ull;
    CHECK(z8p_af_worker_step(c) == 0, "K=1 worker returned success");
    CHECK(c->af.veto_runs == 1u, "K=1 veto_runs=%u", c->af.veto_runs);
    CHECK(c->af.veto_streak == 1u, "K=1 streak=%u", c->af.veto_streak);
    CHECK(c->af.veto_streak_cx == 4385u && c->af.veto_streak_cy == 2605u,
          "K=1 streak spot %u/%u", c->af.veto_streak_cx,
          c->af.veto_streak_cy);
    CHECK(c->af.veto.valid == 0u && c->af.veto_triggered == 0u,
          "K=1 published a veto valid=%u triggered=%u", c->af.veto.valid,
          c->af.veto_triggered);

    make_veto_recipe_result(cur, 4385u, 2605u, 276u, 258u, 923u);
    memcpy(pre, cur, sizeof(pre));
    CHECK(z8p_af_try_apply(c, cur) == 0, "K=1 hot path applied");
    CHECK(count_diff_bytes(pre, cur) == 0 &&
          c->af.veto_applied == 0u,
          "K=1 hot path suppressed %d bytes", count_diff_bytes(pre, cur));
    printf("AF veto K=1 PASS streak=1 valid=0 0 bytes suppressed\n");
}

/* K = 2: two same-spot confirmations publish, and Recipe V zeroes exactly
 * 24 B on each matching class-1 record while class-6 rec4..6 stay intact. */
static void test_veto_k2_recipe_v(void)
{
    static uint8_t pre[Z8P_RESULT_BYTES];
    static uint8_t cur[Z8P_RESULT_BYTES];
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    int n, bad = 0;
    uint32_t i;

    reset_probe_state();
    make_d2_r_pattern();
    alloc_frames();
    setup_chain();
    fill_all_neutral();
    make_active_result(pre, 4385u, 2605u, 276u, 258u, 923u);
    arm_box(c, pre);
    z8p_test_cv = 1000000000ull;
    CHECK(z8p_af_worker_step(c) == 0, "K=2 frame 1 returned success");
    CHECK(c->af.veto_streak == 1u && c->af.veto.valid == 0u,
          "K=2 frame 1 streak=%u valid=%u", c->af.veto_streak,
          c->af.veto.valid);
    z8p_test_cv += 1000000ull;
    CHECK(z8p_af_worker_step(c) == 0, "K=2 frame 2 returned success");
    CHECK(c->af.veto_streak == 2u, "K=2 frame 2 streak=%u",
          c->af.veto_streak);
    CHECK(c->af.veto_triggered == 1u, "K=2 triggered=%u",
          c->af.veto_triggered);
    CHECK(c->af.veto.valid == 1u && (c->af.veto.seq & 1u) == 0u,
          "K=2 veto not committed valid=%u seq=%u", c->af.veto.valid,
          c->af.veto.seq);
    CHECK(c->af.veto.cx == 4385u && c->af.veto.cy == 2605u &&
          c->af.veto.w == 276u && c->af.veto.h == 258u,
          "K=2 veto box %u/%u/%u/%u", c->af.veto.cx, c->af.veto.cy,
          c->af.veto.w, c->af.veto.h);
    CHECK(c->af.veto.margin < Z8P_AF_VETO_MARGIN_MIN,
          "K=2 margin=%d", c->af.veto.margin);
    CHECK(c->af.veto.src_slot == Z8P_AF_SRC_P3, "K=2 src=%u",
          c->af.veto.src_slot);
    CHECK(c->af.ff.valid == 0u, "K=2 commit left ff.valid=1");
    CHECK(c->af.worker_ok == 0u, "K=2 skipped Slim but worker_ok=%u",
          c->af.worker_ok);

    make_veto_recipe_result(cur, 4385u, 2605u, 276u, 258u, 923u);
    memcpy(pre, cur, sizeof(pre));
    CHECK(z8p_af_try_apply(c, cur) == 0, "Recipe V apply returned 1");
    n = veto_diff_ok(pre, cur);
    CHECK(n == 96, "Recipe V changed %d bytes (expect 96)", n);
    if (n != 96) bad = 1;
    CHECK(veto_diff_ok(pre, cur) >= 0, "Recipe V touched a forbidden byte");
    CHECK(c->af.veto_applied == 1u, "Recipe V veto_applied=%u",
          c->af.veto_applied);
    CHECK(c->af.pass_through >= 1u, "Recipe V pass_through=%u",
          c->af.pass_through);
    /* class-6 rec4..rec6 byte-exact. */
    for (i = 0x410u; i < Z8P_RESULT_BYTES; i++) {
        if (pre[i] != cur[i]) bad = 1;
    }
    CHECK(bad == 0, "Recipe V changed class-6 rec4..rec6");
    /* Phase R15: the veto's trace/pending evidence is retired; the exact
     * 96-byte suppression, veto_applied, pass_through and the K=2 margin
     * remain the authoritative proof. */
    CHECK(c->af.trace_count == 0u && c->af.pending.valid == 0u,
          "R15 veto trace/pending written count=%u valid=%u",
          c->af.trace_count, c->af.pending.valid);
    CHECK(c->af.veto.margin < Z8P_AF_VETO_MARGIN_MIN,
          "veto margin not committed");
    printf("AF veto K=2 Recipe V PASS 96 B = 4 x 24 B, margin=%d, "
           "class6 intact, trace=retired\n", c->af.veto.margin);
}

/* Spatial scoping, 300 ms expiry and the exact K=2 same-spot rule. */
static void test_veto_spatial_stale(void)
{
    static uint8_t pre[Z8P_RESULT_BYTES];
    static uint8_t cur[Z8P_RESULT_BYTES];
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    uint64_t fresh, vcv;
    uint32_t applied0;

    reset_probe_state();
    make_d2_r_pattern();
    alloc_frames();
    setup_chain();
    fill_all_neutral();
    make_active_result(pre, 4385u, 2605u, 276u, 258u, 923u);
    arm_box(c, pre);
    z8p_test_cv = 1000000000ull;
    CHECK(z8p_af_worker_step(c) == 0, "spatial frame 1");
    z8p_test_cv += 1000000ull;
    CHECK(z8p_af_worker_step(c) == 0, "spatial frame 2");
    CHECK(c->af.veto.valid == 1u, "spatial precondition veto");
    vcv = c->af.veto.cv;
    fresh = (c->cntfrq / 1000ull) * (uint64_t)Z8P_AF_FRESH_MS;

    /* One pixel outside the current box width: no match, no suppression. */
    make_veto_recipe_result(cur, (uint16_t)(4385u + 277u), 2605u, 276u,
                            258u, 923u);
    memcpy(pre, cur, sizeof(pre));
    applied0 = c->af.veto_applied;
    CHECK(z8p_af_try_apply(c, cur) == 0, "spatial-move apply");
    CHECK(count_diff_bytes(pre, cur) == 0 &&
          c->af.veto_applied == applied0,
          "spatial move was suppressed (%d bytes)", count_diff_bytes(pre, cur));

    /* Exactly one box width away is still a match. */
    make_veto_recipe_result(cur, (uint16_t)(4385u + 276u), 2605u, 276u,
                            258u, 923u);
    memcpy(pre, cur, sizeof(pre));
    CHECK(z8p_af_try_apply(c, cur) == 0, "boundary apply");
    CHECK(veto_diff_ok(pre, cur) == 96 &&
          c->af.veto_applied == applied0 + 1u,
          "boundary match not suppressed (%d bytes)", veto_diff_ok(pre, cur));

    /* Freshness: 299 ms suppresses, 300 ms (inclusive) suppresses,
     * 300 ms + 1 tick must expire. */
    c->af.veto.cv = vcv;
    z8p_test_cv = vcv + fresh - 1ull;
    make_veto_recipe_result(cur, 4385u, 2605u, 276u, 258u, 923u);
    memcpy(pre, cur, sizeof(pre));
    applied0 = c->af.veto_applied;
    CHECK(z8p_af_try_apply(c, cur) == 0, "fresh-1 apply");
    CHECK(veto_diff_ok(pre, cur) == 96, "299 ms veto did not suppress");
    z8p_test_cv = vcv + fresh;
    make_veto_recipe_result(cur, 4385u, 2605u, 276u, 258u, 923u);
    memcpy(pre, cur, sizeof(pre));
    CHECK(z8p_af_try_apply(c, cur) == 0, "fresh apply");
    CHECK(veto_diff_ok(pre, cur) == 96, "300 ms veto did not suppress");
    z8p_test_cv = vcv + fresh + 1ull;
    make_veto_recipe_result(cur, 4385u, 2605u, 276u, 258u, 923u);
    memcpy(pre, cur, sizeof(pre));
    CHECK(z8p_af_try_apply(c, cur) == 0, "stale apply");
    CHECK(count_diff_bytes(pre, cur) == 0,
          "301 ms stale veto suppressed %d bytes", count_diff_bytes(pre, cur));

    /* K=2 requires the same spot: after a 2000 px move the streak restarts at
     * 1 and the OLD record cannot suppress the new position; the second
     * confirmation at the new spot publishes a fresh record there. */
    make_active_result(pre, 6385u, 2605u, 276u, 258u, 923u);
    arm_box(c, pre);
    z8p_test_cv = vcv + 2000000ull;
    CHECK(z8p_af_worker_step(c) == 0, "moved box frame 1");
    CHECK(c->af.veto_streak == 1u, "moved box streak=%u",
          c->af.veto_streak);
    CHECK(c->af.veto.cx == 4385u,
          "spatial move overwrote the old record at %u", c->af.veto.cx);
    make_veto_recipe_result(cur, 6385u, 2605u, 276u, 258u, 923u);
    memcpy(pre, cur, sizeof(pre));
    CHECK(z8p_af_try_apply(c, cur) == 0, "moved hot path");
    CHECK(count_diff_bytes(pre, cur) == 0,
          "old-spot veto suppressed a moved box (%d bytes)",
          count_diff_bytes(pre, cur));
    z8p_test_cv += 1000000ull;
    CHECK(z8p_af_worker_step(c) == 0, "moved box frame 2");
    CHECK(c->af.veto.cx == 6385u && c->af.veto_streak == 2u &&
          c->af.veto_triggered == 2u,
          "new-spot commit cx=%u streak=%u triggered=%u", c->af.veto.cx,
          c->af.veto_streak, c->af.veto_triggered);
    make_veto_recipe_result(cur, 6385u, 2605u, 276u, 258u, 923u);
    memcpy(pre, cur, sizeof(pre));
    CHECK(z8p_af_try_apply(c, cur) == 0, "new-spot hot path");
    CHECK(veto_diff_ok(pre, cur) == 96, "new-spot veto did not suppress");
    printf("AF veto spatial/stale PASS 277 px miss, 276 px hit, "
           "300 ms expiry, K=2 re-arm\n");
}

/* Stage 6G-b6: the exact cross-core `now < ts` failure mode from real Nikon
 * Z8 Run #9.  A timestamp stamped 5 ms or 400 ms AFTER the reader sampled
 * cntvct_el0 is brand-new, not stale; a genuine +2000 ms counter reset is
 * still rejected.  Covers ff apply, Recipe V veto, and latest_box activity. */
static void test_cross_core_forward_skew(void)
{
    static uint8_t pre[Z8P_RESULT_BYTES];
    static uint8_t cur[Z8P_RESULT_BYTES];
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    uint64_t now, ms, skew, fresh;
    uint32_t applied0, stale0, veto0, runs0;

    reset_probe_state();
    make_d2_r_pattern();
    alloc_frames();
    setup_chain();
    fill_frames_from_cr1(1, 0);
    c->cntfrq = 1000000000ull;
    c->sctlr_el1 = 0x30D00800ull;
    now = z8p_test_cv;
    ms = c->cntfrq / 1000ull;
    skew = 500ull * ms;
    fresh = 300ull * ms;

    /* 1. Unified age helper contract. */
    CHECK(z8p_age_ok(now, now + 5ull * ms, fresh, skew) == 1,
          "age_ok rejected +5 ms");
    CHECK(z8p_age_ok(now, now + 400ull * ms, fresh, skew) == 1,
          "age_ok rejected +400 ms");
    CHECK(z8p_age_ok(now, now + 500ull * ms, fresh, skew) == 1,
          "age_ok rejected +500 ms");
    CHECK(z8p_age_ok(now, now + 501ull * ms, fresh, skew) == 0,
          "age_ok accepted +501 ms");
    CHECK(z8p_age_ok(now, now + 2000ull * ms, fresh, skew) == 0,
          "age_ok accepted +2000 ms warm-boot reset");

    /* 2. Slim eye freshness: a forward-skewed ff.cv must APPLY, not reject. */
    make_active_result(pre, 4385u, 2605u, 276u, 258u, 923u);
    arm_box(c, pre);
    seed_ff(c, 4385u, 2605u, 276u, 258u, -40, -20, now + 5ull * ms);
    memcpy(cur, pre, sizeof(cur));
    applied0 = c->af.applied_frames;
    stale0 = c->af.reject_stale;
    CHECK(z8p_af_try_apply(c, cur) == 1, "ff +5 ms did not apply");
    CHECK(c->af.applied_frames == applied0 + 1u &&
          c->af.reject_stale == stale0,
          "ff +5 ms applied=%u stale=%u", c->af.applied_frames,
          c->af.reject_stale);
    seed_ff(c, 4385u, 2605u, 276u, 258u, -40, -20, now + 400ull * ms);
    memcpy(cur, pre, sizeof(cur));
    applied0 = c->af.applied_frames;
    stale0 = c->af.reject_stale;
    CHECK(z8p_af_try_apply(c, cur) == 1, "ff +400 ms did not apply");
    CHECK(c->af.applied_frames == applied0 + 1u &&
          c->af.reject_stale == stale0,
          "ff +400 ms applied=%u stale=%u", c->af.applied_frames,
          c->af.reject_stale);

    /* A genuine counter reset (+2000 ms) must still reject_stale. */
    seed_ff(c, 4385u, 2605u, 276u, 258u, -40, -20, now + 2000ull * ms);
    memcpy(cur, pre, sizeof(cur));
    stale0 = c->af.reject_stale;
    CHECK(z8p_af_try_apply(c, cur) == 0, "ff +2000 ms applied");
    CHECK(c->af.reject_stale == stale0 + 1u,
          "ff +2000 ms did not reject_stale (%u)", c->af.reject_stale);
    c->af.ff.valid = 0u;

    /* 3. Recipe V fresh veto must APPLY (suppress) when CPU2's cv is ahead. */
    make_veto_recipe_result(pre, 4385u, 2605u, 276u, 258u, 923u);
    seed_veto(c, 4385u, 2605u, 276u, 258u, -9000, now + 5ull * ms,
              Z8P_AF_SRC_P3);
    memcpy(cur, pre, sizeof(cur));
    veto0 = c->af.veto_applied;
    CHECK(z8p_af_try_apply(c, cur) == 0, "veto +5 ms hot path applied");
    CHECK(c->af.veto_applied == veto0 + 1u && veto_diff_ok(pre, cur) == 96,
          "veto +5 ms not applied (%d B, count %u)", veto_diff_ok(pre, cur),
          c->af.veto_applied);

    seed_veto(c, 4385u, 2605u, 276u, 258u, -9000, now + 400ull * ms,
              Z8P_AF_SRC_P3);
    memcpy(cur, pre, sizeof(cur));
    veto0 = c->af.veto_applied;
    CHECK(z8p_af_try_apply(c, cur) == 0, "veto +400 ms hot path applied");
    CHECK(c->af.veto_applied == veto0 + 1u && veto_diff_ok(pre, cur) == 96,
          "veto +400 ms not applied (%d B, count %u)",
          veto_diff_ok(pre, cur), c->af.veto_applied);

    seed_veto(c, 4385u, 2605u, 276u, 258u, -9000, now + 2000ull * ms,
              Z8P_AF_SRC_P3);
    memcpy(cur, pre, sizeof(cur));
    veto0 = c->af.veto_applied;
    CHECK(z8p_af_try_apply(c, cur) == 0, "veto +2000 ms hot path applied");
    CHECK(c->af.veto_applied == veto0 && count_diff_bytes(pre, cur) == 0,
          "veto +2000 ms was silently applied (%d B)",
          count_diff_bytes(pre, cur));
    c->af.veto.valid = 0u;

    /* 4. latest_box activity: +5 ms and +400 ms ahead both keep CPU1 active. */
    make_active_result(pre, 4385u, 2605u, 276u, 258u, 925u);
    memcpy(c->latest_box_result, pre, Z8P_RESULT_BYTES);
    c->latest_box_valid = 1u;
    c->latest_box_seq = 11u;
    c->af.veto_worker_alive = 1u;   /* CPU2 alive: skip inline veto */
    c->latest_box_cv = now + 5ull * ms;
    runs0 = c->af.worker_runs;
    CHECK(z8p_af_slim_step(c) == 1, "latest_box +5 ms inactive");
    CHECK(c->af.worker_runs == runs0 + 1u, "latest_box +5 ms did not run");
    c->latest_box_cv = now + 400ull * ms;
    runs0 = c->af.worker_runs;
    CHECK(z8p_af_slim_step(c) == 1, "latest_box +400 ms inactive");
    CHECK(c->af.worker_runs == runs0 + 1u, "latest_box +400 ms did not run");
    printf("cross-core forward skew PASS ff=+5/+400 ms veto=+5/+400 ms "
           "latest_box=+5/+400 ms reset=+2000 ms\n");
}

/* Deactivation clears the record and the streak. */
static void test_veto_deactivation(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;

    reset_probe_state();
    c->af.veto.valid = 1u;
    c->af.veto_streak = 2u;
    c->latest_box_valid = 0u;
    CHECK(z8p_af_worker_step(c) == 0, "no-box veto worker");
    CHECK(c->af.veto.valid == 0u && c->af.veto_streak == 0u,
          "no-box left veto valid=%u streak=%u", c->af.veto.valid,
          c->af.veto_streak);

    c->af.veto.valid = 1u;
    c->af.veto_streak = 2u;
    c->latest_box_valid = 1u;
    memset(c->latest_box_result, 0, Z8P_RESULT_BYTES);
    put32(c->latest_box_result + 0x00u, 2u);
    put32(c->latest_box_result + 0x08u, 0x00010101u);
    put32(c->latest_box_result + 0x10u + 0x14u, 6u);
    CHECK(z8p_af_worker_step(c) == 0, "class-6 veto worker");
    CHECK(c->af.veto.valid == 0u && c->af.veto_streak == 0u,
          "class-6 left veto valid=%u streak=%u", c->af.veto.valid,
          c->af.veto_streak);

    /* Worker-idle path: no latched box, or a box older than 500 ms. */
    reset_probe_state();
    c->af.veto.valid = 1u;
    c->af.veto_streak = 2u;
    c->latest_box_valid = 0u;
    (void)z8p_af_file_try(c);
    CHECK(c->af.veto.valid == 0u && c->af.veto_streak == 0u,
          "idle no-box left veto");

    z8p_test_cv = 1000000000ull;
    c->af.veto.valid = 1u;
    c->af.veto_streak = 2u;
    c->latest_box_valid = 1u;
    c->latest_box_cv = z8p_test_cv - 1000000000ull;
    (void)z8p_af_file_try(c);
    CHECK(c->af.veto.valid == 0u, "stale box left veto");

    c->af.veto.valid = 1u;
    c->af.veto_streak = 2u;
    c->latest_box_cv = z8p_test_cv;
    (void)z8p_af_file_try(c);
    CHECK(c->af.veto.valid == 1u && c->af.veto_streak == 2u,
          "fresh box cleared the veto");
    printf("AF veto deactivation PASS no-box/class-6/idle clear\n");
}

/* The result hook must latch latest_box_result BEFORE Recipe V mutates the
 * frame, so the worker always sees raw V2 boxes (zero lockout). */
static void test_veto_presuppression_latch(void)
{
    static uint8_t raw[Z8P_RESULT_BYTES];
    static uint8_t orig[Z8P_RESULT_BYTES];
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;

    reset_probe_state();
    make_d2_r_pattern();
    alloc_frames();
    setup_chain();
    fill_all_neutral();
    make_active_result(raw, 4385u, 2605u, 276u, 258u, 923u);
    arm_box(c, raw);
    z8p_test_cv = 1000000000ull;
    CHECK(z8p_af_worker_step(c) == 0, "latch frame 1");
    z8p_test_cv += 1000000ull;
    CHECK(z8p_af_worker_step(c) == 0, "latch frame 2");
    CHECK(c->af.veto.valid == 1u, "latch precondition");

    make_veto_recipe_result(raw, 4385u, 2605u, 276u, 258u, 923u);
    memcpy(orig, raw, sizeof(orig));
    c->last_box_cv = 0ull;
    c->last_live_cv = 0ull;
    z8p_result_hook(raw, NULL);

    CHECK(memcmp(c->latest_box_result, orig, Z8P_RESULT_BYTES) == 0,
          "latest_box_result was not the RAW pre-suppression frame");
    CHECK(memcmp(raw, orig, Z8P_RESULT_BYTES) != 0 &&
          veto_diff_ok(orig, raw) == 96,
          "hook did not apply Recipe V to the live frame");
    CHECK(memcmp(c->latest_live_result, raw, Z8P_RESULT_BYTES) == 0,
          "latest_live_result was not the suppressed frame");
    CHECK(c->af.veto_applied == 1u, "hook suppression count=%u",
          c->af.veto_applied);
    printf("AF veto pre-suppression latch PASS raw box latch -> Recipe V\n");
}

static void test_af_file(const char *parser, const char *python,
                         const char *outdir)
{
    static uint8_t pre[Z8P_RESULT_BYTES];
    static uint8_t cur[Z8P_RESULT_BYTES];
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    char file[1024], json[1024], cmd[4096];
    FILE *f;
    long n;
    uint8_t *js;
    int i, rc;
    uint64_t t0;

    reset_probe_state();
    make_d2_r_pattern();
    setup_chain();
    fill_frames_from_cr1(1, 0);
    make_active_result(pre, 4385u, 2605u, 276u, 258u, Z8P_AF_VETO_SCORE_MAX);
    arm_box(c, pre);
    z8p_test_cv = 1000000000ull;
    z8p_result_ctx(0xA06C9DB00ull, 0ull, 0x40DADE50ull);
    CHECK(z8p_af_worker_step(c) == 1, "file worker run failed");
    t0 = c->af.ff.cv;
    for (i = 0; i < 16; i++) {
        memcpy(cur, pre, sizeof(cur));
        z8p_test_cv = t0;
        CHECK(z8p_af_try_apply(c, cur) == 1, "file apply %d failed", i);
        /* The stock publisher updates D[2]/R after each frame. */
        publish_d2_r((uint16_t)(3000u + i), 950u, 92u, 86u,
                     (uint16_t)(700u + i), 294u, 26u, 26u);
    }
    CHECK(c->af.applied_frames == 16u, "applied_frames=%u",
          c->af.applied_frames);
    CHECK(c->af.trace_count == 0u, "R15 trace_count=%u",
          c->af.trace_count);

    /* Budget/gap: first write now, second only after 10 s, third never. */
    CHECK(z8p_af_file_try(c) == 1, "AF6B file write failed");
    CHECK(c->af.af_file_ok == 1u && c->af.af_file_writes == 1u,
          "AF6B file flags %u/%u", c->af.af_file_ok, c->af.af_file_writes);
    CHECK(z8p_af_file_try(c) == 0, "AF6B ignored the 10 s gap");
    z8p_test_cv += 10000000000ull;
    CHECK(z8p_af_file_try(c) == 1, "AF6B second write failed");
    CHECK(c->af.af_file_writes == 2u, "AF6B writes=%u",
          c->af.af_file_writes);
    z8p_test_cv += 10000000000ull;
    CHECK(z8p_af_file_try(c) == 0, "AF6B exceeded 2 writes");

    snprintf(file, sizeof(file), "%s/Z8BR_AF6B.BIN", outdir);
    f = fopen(file, "rb");
    CHECK(f != NULL, "missing %s", file);
    if (f == NULL) return;
    fseek(f, 0, SEEK_END);
    n = ftell(f);
    fclose(f);
    CHECK(n == (long)Z8P_AF_FILE_BYTES, "AF6B size=%ld", n);

    snprintf(json, sizeof(json), "%s/af6b_parse.json", outdir);
    snprintf(cmd, sizeof(cmd), "%s %s %s --json \"%s\"", python, parser,
             file, json);
    rc = system(cmd);
    CHECK(rc == 0, "AF6B parser failed rc=%d", rc);
    f = fopen(json, "rb");
    CHECK(f != NULL, "missing %s", json);
    if (f == NULL) return;
    fseek(f, 0, SEEK_END);
    n = ftell(f);
    rewind(f);
    js = (uint8_t *)malloc((size_t)n + 1u);
    if (js == NULL || fread(js, 1, (size_t)n, f) != (size_t)n) {
        fprintf(stderr, "read %s\n", json);
        exit(2);
    }
    fclose(f);
    js[n] = 0;
    CHECK(strstr((char *)js, "\"verdict\": \"PASS\"") != NULL,
          "AF6B parser verdict");
    CHECK(strstr((char *)js, "\"magic\": \"Z8BRAF6B\"") != NULL,
          "AF6B parser magic");
    CHECK(strstr((char *)js, "\"applied_frames\": 16") != NULL,
          "AF6B parser applied count");
    CHECK(strstr((char *)js, "\"trace_count\": 0") != NULL,
          "AF6B parser trace count");
    CHECK(strstr((char *)js, "\"trace_head_lt_8\": true") != NULL,
          "AF6B parser trace head");
    free(js);
    printf("AF6B container/parser round-trip PASS applied=16 writes=2 "
           "trace=retired\n");
}

/* ------------------------------------------------------------------ */
/* Stage 6G-b5 real 3-thread SMP stress                                */
/* ------------------------------------------------------------------ */
/* Thread 0 is the CPU0 result hook writer; Thread 1 is Z8BRslim on CPU1;
 * Thread 2 is Z8BRveto on CPU2.  Every published box carries a generation
 * tag at 0x700/0x704/0x708 plus the same generation in P3.cx at 0x70.  A
 * torn snapshot would mix generations and is counted.  The test also checks
 * that the decoded record is always a valid class-1 box with the matching
 * score parity, and that the exact smp_diag 16-bit word is produced. */
#define SMP_STRESS_ITERS 2200u

static _Alignas(64) uint8_t g_smp_veto_scratch[Z8P_VETO_SCRATCH_ALLOC];
static _Alignas(64) uint8_t g_smp_veto_rgb[Z8P_VETO_RGB_ALLOC];
static uint8_t g_smp_box[Z8P_RESULT_BYTES];
static volatile uint32_t g_smp_writer_done;
static volatile uint32_t g_smp_readers_done;
static uint64_t g_smp_ok[2];
static uint64_t g_smp_drop[2];
static uint64_t g_smp_torn[2];

static uint32_t smp_get32(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static void *smp_writer_thread(void *arg)
{
    uint32_t i = 0u;

    (void)arg;
    /* Keep publishing until BOTH readers have finished their 2,200 model
     * iterations, so the box is never stale for the whole stress window. */
    for (;;) {
        uint32_t gen = i + 1u;
        uint32_t cx = gen & 0x3FFu;
        uint32_t cy = 1600u + (gen % 800u);
        uint32_t score = ((gen & 1u) != 0u) ? 900u : 918u;

        memset(g_smp_box, 0, sizeof(g_smp_box));
        make_active_result_seq(g_smp_box, (uint16_t)cx, (uint16_t)cy,
                               300u, 216u, score, gen);
        /* Recipe V eligibility on rec0: class 1 / subcode 1 / flags byte0 0.
         * The tags live at 0x700..0x70F and are never touched by any recipe. */
        put32(g_smp_box + 0x10u + 0x0Cu, 1u);
        put32(g_smp_box + 0x10u + 0x08u, 0u);
        put32(g_smp_box + 0x700u, gen);
        put32(g_smp_box + 0x704u, ~gen);
        put32(g_smp_box + 0x708u, 0xA5A5A5A5u);
        /* A consistent score parity at rec0+0x1C as well. */
        put32(g_smp_box + 0x2Cu, score);
        /* Advance the virtual clock by 10 ms so the 8 ms boxing throttle
         * latches this frame, then pace the publish with a real 100 us
         * sleep so a reader's four seqlock attempts always find a stable
         * window. */
        __atomic_fetch_add(&z8p_test_cv, 10000000ull, __ATOMIC_RELAXED);
        z8p_result_hook(g_smp_box, NULL);
        /* The hook's writeback may have rewritten P3 in g_smp_box; the box
         * latched into the control page is the pre-writeback copy. */
        i++;
        if (__atomic_load_n(&g_smp_readers_done, __ATOMIC_ACQUIRE) >= 2u &&
            i > 8u) {
            break;
        }
        if (i >= 2000000u) break;
        {
            struct timespec ts;
            ts.tv_sec = 0;
            ts.tv_nsec = 500000L;
            nanosleep(&ts, NULL);
        }
        sched_yield();
    }
    __atomic_store_n(&g_smp_writer_done, 1u, __ATOMIC_RELEASE);
    return NULL;
}

static void *smp_worker_thread(void *arg)
{
    int idx = (int)(uintptr_t)arg;
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    uint32_t i;

    for (i = 0u; i < SMP_STRESS_ITERS; i++) {
        uint8_t snap[Z8P_RESULT_BYTES];
        uint64_t cv = 0ull;
        uint32_t g0, g1, g2, score, cls, sub, valid, prim;

        if (idx == 0) (void)z8p_af_slim_step(c);
        else (void)z8p_af_veto_step(c);

        if (z8p_af_snapshot_box(c, snap, &cv, NULL) == 0) {
            g_smp_drop[idx]++;
            continue;
        }
        (void)cv;
        g0 = smp_get32(snap + 0x700u);
        g1 = smp_get32(snap + 0x704u);
        g2 = smp_get32(snap + 0x708u);
        score = get16(snap + 0x70u + 8u);
        cls = smp_get32(snap + 0x10u + 0x14u);
        sub = smp_get32(snap + 0x10u + 0x0Cu);
        valid = smp_get32(snap + 0x10u + 0x18u);
        prim = smp_get32(snap + 0x10u + 0x10u);
        if (g1 != ~g0 || g2 != 0xA5A5A5A5u ||
            get16(snap + 0x70u) != (uint16_t)(g0 & 0x3FFu) ||
            score != (((g0 & 1u) != 0u) ? 900u : 918u) ||
            cls != 1u || sub != 1u || valid != 1u || prim != 2u) {
            if (g_smp_torn[idx] == 0u) {
                printf("SMP torn[%d] g0=%08x g1=%08x g2=%08x cx=%u "
                       "score=%u cls=%u sub=%u valid=%u prim=%u cv=%llu "
                       "boxvalid=%u seq=%u\n", idx, g0, g1, g2,
                       (unsigned)get16(snap + 0x70u), score, cls, sub,
                       valid, prim, (unsigned long long)cv,
                       c->latest_box_valid, c->latest_box_seq);
            }
            g_smp_torn[idx]++;
        } else {
            g_smp_ok[idx]++;
        }
    }
    __atomic_fetch_add(&g_smp_readers_done, 1u, __ATOMIC_RELEASE);
    return NULL;
}

static void test_smp_stress(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    pthread_t t0, t1, t2;
    uint64_t total_ok, total_drop;
    uint32_t diag, expect;

    reset_probe_state();
    alloc_frames();
    fill_frames_from_cr1_shift(16u, 0);
    setup_chain();
    make_d2_r_pattern();
    memset(&c->af, 0, sizeof(c->af));
    c->cntfrq = 1000000000ull;
    c->sctlr_el1 = 0x30D00800ull;
    c->veto_scratch_ptr = (uint64_t)(uintptr_t)g_smp_veto_scratch;
    c->veto_rgb_ptr = (uint64_t)(uintptr_t)g_smp_veto_rgb;
    c->slim_smp_spawned = 1u;
    c->af.slim_cpu = 1u;
    c->af.veto_worker_alive = 1u;
    c->af.veto_cpu = 2u;
    c->latest_box_valid = 0u;
    c->latest_box_seqlock = 0u;
    g_smp_writer_done = 0u;
    g_smp_readers_done = 0u;
    g_smp_ok[0] = g_smp_ok[1] = 0u;
    g_smp_drop[0] = g_smp_drop[1] = 0u;
    g_smp_torn[0] = g_smp_torn[1] = 0u;
    z8p_test_cv = 1000000000ull;
    z8p_test_auto_tick = 0;   /* the writer advances the clock explicitly */

    /* Warm-up publish so every snapshot taken by the readers is a committed,
     * non-empty box (otherwise the first few reads legitimately see the
     * all-zero pre-latch control page). */
    memset(g_smp_box, 0, sizeof(g_smp_box));
    make_active_result_seq(g_smp_box, 1u, 1601u, 300u, 216u, 900u, 1u);
    put32(g_smp_box + 0x10u + 0x0Cu, 1u);
    put32(g_smp_box + 0x10u + 0x08u, 0u);
    put32(g_smp_box + 0x700u, 1u);
    put32(g_smp_box + 0x704u, ~1u);
    put32(g_smp_box + 0x708u, 0xA5A5A5A5u);
    z8p_result_hook(g_smp_box, NULL);

    if (pthread_create(&t0, NULL, smp_writer_thread, c) != 0 ||
        pthread_create(&t1, NULL, smp_worker_thread, (void *)0) != 0 ||
        pthread_create(&t2, NULL, smp_worker_thread, (void *)1) != 0) {
        CHECK(0, "pthread_create failed");
        return;
    }
    pthread_join(t0, NULL);
    pthread_join(t1, NULL);
    pthread_join(t2, NULL);
    z8p_test_auto_tick = 0;

    total_ok = g_smp_ok[0] + g_smp_ok[1];
    total_drop = g_smp_drop[0] + g_smp_drop[1];
    CHECK(g_smp_writer_done == 1u, "writer did not finish");
    CHECK(total_ok >= 1000u, "too few clean snapshots ok=%llu drop=%llu",
          (unsigned long long)total_ok, (unsigned long long)total_drop);
    CHECK(g_smp_torn[0] == 0u && g_smp_torn[1] == 0u,
          "torn/invalid snapshots slim=%llu veto=%llu",
          (unsigned long long)g_smp_torn[0],
          (unsigned long long)g_smp_torn[1]);
    CHECK(total_drop < (SMP_STRESS_ITERS * 3u) / 5u,
          "excessive snapshot drops=%llu",
          (unsigned long long)total_drop);
    /* ASan host scheduling can lose up to half of the contended snapshots;
     * the load-bearing invariants are zero torn/invalid snapshots above and
     * that a substantial number of real Slim/Veto inferences still ran. */
    CHECK(c->af.worker_runs >= (SMP_STRESS_ITERS * 9u) / 20u,
          "Slim inference runs=%u", c->af.worker_runs);
    CHECK(c->af.veto_runs >= (SMP_STRESS_ITERS * 9u) / 20u,
          "VetoNet inference runs=%u", c->af.veto_runs);

    /* Exact smp_diag packing: 1 | 2<<4 | alive<<8 | spawned<<9 |
     * min(triggered,63)<<10 | min(runs,65535)<<16. */
    c->af.veto_runs = 70000u;
    c->af.veto_triggered = 100u;
    diag = z8p_af_smp_diag(c);
    expect = 1u | (2u << 4) | (1u << 8) | (1u << 9) |
             (63u << 10) | (65535u << 16);
    CHECK(diag == expect, "smp_diag=%08x expected=%08x", diag, expect);

    /* Fallback/inactive: veto_cpu must read 0xF and bit 8 must be clear. */
    c->af.veto_worker_alive = 0u;
    c->af.veto_runs = 3u;
    c->af.veto_triggered = 1u;
    diag = z8p_af_smp_diag(c);
    expect = 1u | (0xFu << 4) | (1u << 9) | (1u << 10) | (3u << 16);
    CHECK(diag == expect, "fallback smp_diag=%08x expected=%08x",
          diag, expect);

    printf("SMP 3-thread stress PASS iters=%u slim_ok=%llu veto_ok=%llu "
           "drop=%llu torn=%llu diag_expect=%08x fallback_expect=%08x\n",
           SMP_STRESS_ITERS, (unsigned long long)g_smp_ok[0],
           (unsigned long long)g_smp_ok[1], (unsigned long long)total_drop,
           (unsigned long long)(g_smp_torn[0] + g_smp_torn[1]),
           (uint32_t)(1u | (2u << 4) | (1u << 8) | (1u << 9) |
                      (63u << 10) | (65535u << 16)),
           (uint32_t)(1u | (0xFu << 4) | (1u << 9) | (1u << 10) |
                      (3u << 16)));
}

/* ------------------------------------------------------------------ */
/* Stage 6G-b6 concurrent spawn + +-2 ms cross-core clock jitter       */
/* ------------------------------------------------------------------ */
/* Thread 0 is CPU0: it hammers z8p_result_hook() AND calls
 * z8p_spawn_once() every fourth frame, exactly like the real bird-spawn
 * trampoline racing the CPU1 worker.  Thread 1 is CPU1 (refreshes the
 * heartbeat every iteration, runs Slim every eighth); Thread 2 is CPU2
 * (VetoNet every iteration).  Each thread exposes a random +-2 ms clock
 * offset, so ff.cv / veto.cv / latest_box_cv can legitimately land ahead of
 * the CPU0 reader's counter.  The test requires ZERO false wipes, ZERO
 * reject_stale and ZERO torn snapshots. */
#define SMP_SPAWN_STRESS_ITERS 1200u

static _Alignas(64) uint8_t g_sps_veto_scratch[Z8P_VETO_SCRATCH_ALLOC];
static _Alignas(64) uint8_t g_sps_veto_rgb[Z8P_VETO_RGB_ALLOC];
static uint8_t g_sps_box[Z8P_RESULT_BYTES];
static volatile uint32_t g_sps_readers_done;
static uint64_t g_sps_ok[2];
static uint64_t g_sps_drop[2];
static uint64_t g_sps_torn[2];
static uint32_t g_sps_wipes;
static uint32_t g_sps_spawn_calls;

static uint32_t sps_rand(uint32_t *state)
{
    *state = *state * 1664525u + 1013904223u;
    return *state;
}

static int32_t sps_jitter_ns(uint32_t *state)
{
    return (int32_t)(sps_rand(state) % 4000001u) - 2000000;
}

static void sps_publish(uint32_t gen, uint32_t score)
{
    memset(g_sps_box, 0, sizeof(g_sps_box));
    make_active_result_seq(g_sps_box, (uint16_t)(gen & 0x3FFu),
                           1600u + (gen % 800u), 300u, 216u, score, gen);
    put32(g_sps_box + 0x10u + 0x0Cu, 1u);
    put32(g_sps_box + 0x10u + 0x08u, 0u);
    put32(g_sps_box + 0x700u, gen);
    put32(g_sps_box + 0x704u, ~gen);
    put32(g_sps_box + 0x708u, 0xA5A5A5A5u);
    put32(g_sps_box + 0x2Cu, score);
}

static void *sps_writer_thread(void *arg)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    uint32_t i, rng = 0xC0FFEE01u;

    (void)arg;
    z8p_test_set_cv_skew_slot(0);
    for (i = 0u; i < SMP_SPAWN_STRESS_ITERS; i++) {
        uint32_t gen = i + 2u;
        uint32_t score = ((gen & 1u) != 0u) ? 900u : 918u;

        z8p_test_cv_skew_ns[0] = sps_jitter_ns(&rng);
        sps_publish(gen, score);
        __atomic_fetch_add(&z8p_test_cv, 10000000ull, __ATOMIC_RELAXED);
        z8p_result_hook(g_sps_box, NULL);

        if ((i & 3u) == 0u) {
            uint32_t seen = c->af.frames_seen;
            uint32_t spawned = c->slim_smp_spawned;
            uint32_t alive = c->slim_alive;
            (void)z8p_spawn_once();
            __atomic_fetch_add(&g_sps_spawn_calls, 1u, __ATOMIC_RELAXED);
            if (c->af.frames_seen < seen || c->slim_smp_spawned != spawned ||
                c->slim_alive != alive) {
                __atomic_fetch_add(&g_sps_wipes, 1u, __ATOMIC_RELAXED);
            }
        }
        if (i + 1u < SMP_SPAWN_STRESS_ITERS) {
            struct timespec ts;
            ts.tv_sec = 0;
            ts.tv_nsec = 200000L;
            nanosleep(&ts, NULL);
        }
    }
    return NULL;
}

static void *sps_worker_thread(void *arg)
{
    int idx = (int)(uintptr_t)arg;
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    uint32_t i, rng = 0x51A7E000u + (uint32_t)idx * 7919u;

    z8p_test_set_cv_skew_slot(idx + 1);
    for (i = 0u; i < SMP_SPAWN_STRESS_ITERS; i++) {
        uint8_t snap[Z8P_RESULT_BYTES];
        uint64_t cv = 0ull;
        uint32_t g0, g1, g2, score, cls, sub, valid, prim;

        z8p_test_cv_skew_ns[idx + 1] = sps_jitter_ns(&rng);
        if (idx == 0) {
            c->slim_hb_cv = z8p_read_cv();   /* CPU1 heartbeat every loop */
            if ((i & 7u) == 0u) (void)z8p_af_slim_step(c);
        } else {
            (void)z8p_af_veto_step(c);
        }
        if (z8p_af_snapshot_box(c, snap, &cv, NULL) == 0) {
            g_sps_drop[idx]++;
            continue;
        }
        (void)cv;
        g0 = smp_get32(snap + 0x700u);
        g1 = smp_get32(snap + 0x704u);
        g2 = smp_get32(snap + 0x708u);
        score = get16(snap + 0x70u + 8u);
        cls = smp_get32(snap + 0x10u + 0x14u);
        sub = smp_get32(snap + 0x10u + 0x0Cu);
        valid = smp_get32(snap + 0x10u + 0x18u);
        prim = smp_get32(snap + 0x10u + 0x10u);
        if (g1 != ~g0 || g2 != 0xA5A5A5A5u ||
            get16(snap + 0x70u) != (uint16_t)(g0 & 0x3FFu) ||
            score != (((g0 & 1u) != 0u) ? 900u : 918u) ||
            cls != 1u || sub != 1u || valid != 1u || prim != 2u) {
            g_sps_torn[idx]++;
        } else {
            g_sps_ok[idx]++;
        }
    }
    __atomic_fetch_add(&g_sps_readers_done, 1u, __ATOMIC_RELEASE);
    return NULL;
}

static void test_smp_spawn_jitter_stress(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    pthread_t t0, t1, t2;
    uint64_t total_ok, total_drop;
    uint32_t stale0;
    int i;

    reset_probe_state();
    /* Initialise the control magic/version through the real hook path; the
     * warm-up publish below then preserves every field set here. */
    z8p_result_hook(NULL, NULL);
    alloc_frames();
    fill_frames_from_cr1_shift(16u, 0);
    setup_chain();
    make_d2_r_pattern();
    memset(&c->af, 0, sizeof(c->af));
    c->cntfrq = 1000000000ull;
    c->sctlr_el1 = 0x30D00800ull;
    c->veto_scratch_ptr = (uint64_t)(uintptr_t)g_sps_veto_scratch;
    c->veto_rgb_ptr = (uint64_t)(uintptr_t)g_sps_veto_rgb;
    c->slim_smp_spawned = 1u;
    c->slim_alive = 1u;
    c->slim_spawn_cv = 1000000000ull;
    c->slim_hb_cv = 1000000000ull;
    c->af.slim_cpu = 1u;
    c->af.veto_worker_alive = 1u;
    c->af.veto_cpu = 2u;
    c->latest_box_valid = 0u;
    c->latest_box_seqlock = 0u;
    g_sps_readers_done = 0u;
    g_sps_ok[0] = g_sps_ok[1] = 0u;
    g_sps_drop[0] = g_sps_drop[1] = 0u;
    g_sps_torn[0] = g_sps_torn[1] = 0u;
    g_sps_wipes = 0u;
    g_sps_spawn_calls = 0u;
    z8p_test_cv = 1000000000ull;
    z8p_test_auto_tick = 0;
    for (i = 0; i < 4; i++) z8p_test_cv_skew_ns[i] = 0;

    /* Warm-up publish so both readers always see a committed, non-empty box. */
    sps_publish(1u, 900u);
    z8p_result_hook(g_sps_box, NULL);
    stale0 = c->af.reject_stale;

    if (pthread_create(&t0, NULL, sps_writer_thread, c) != 0 ||
        pthread_create(&t1, NULL, sps_worker_thread, (void *)0) != 0 ||
        pthread_create(&t2, NULL, sps_worker_thread, (void *)1) != 0) {
        CHECK(0, "pthread_create failed");
        return;
    }
    pthread_join(t0, NULL);
    pthread_join(t1, NULL);
    pthread_join(t2, NULL);
    z8p_test_auto_tick = 0;
    for (i = 0; i < 4; i++) z8p_test_cv_skew_ns[i] = 0;

    total_ok = g_sps_ok[0] + g_sps_ok[1];
    total_drop = g_sps_drop[0] + g_sps_drop[1];
    CHECK(g_sps_wipes == 0u, "false wipes under jitter=%u",
          g_sps_wipes);
    CHECK(c->af.reject_stale == stale0,
          "reject_stale under jitter delta=%u",
          c->af.reject_stale - stale0);
    CHECK(g_sps_torn[0] == 0u && g_sps_torn[1] == 0u,
          "torn snapshots slim=%llu veto=%llu",
          (unsigned long long)g_sps_torn[0],
          (unsigned long long)g_sps_torn[1]);
    CHECK(total_ok >= 800u, "too few clean snapshots ok=%llu drop=%llu",
          (unsigned long long)total_ok, (unsigned long long)total_drop);
    CHECK(total_drop < 300u, "excessive drops=%llu",
          (unsigned long long)total_drop);
    CHECK(g_sps_spawn_calls >= SMP_SPAWN_STRESS_ITERS / 4u,
          "spawn_once calls=%u", g_sps_spawn_calls);
    CHECK(c->slim_smp_spawned == 1u && c->slim_alive == 1u,
          "spawn guard dropped the live CPU1 handles %u/%u",
          c->slim_smp_spawned, c->slim_alive);
    CHECK(c->af.frames_seen >= SMP_SPAWN_STRESS_ITERS,
          "frames_seen=%u", c->af.frames_seen);
    printf("SMP spawn+jitter stress PASS iters=%u spawn_calls=%u "
           "slim_ok=%llu veto_ok=%llu drop=%llu torn=0 false_wipes=0 "
           "reject_stale=0\n",
           SMP_SPAWN_STRESS_ITERS, g_sps_spawn_calls,
           (unsigned long long)g_sps_ok[0],
           (unsigned long long)g_sps_ok[1],
           (unsigned long long)total_drop);
}

/* ------------------------------------------------------------------ */
/* Stage L2-P1: pure read-only Layer-2 AF telemetry host tests          */
/* ------------------------------------------------------------------ */
#define L2T_MOCK_BASE  Z8P_L2_MOCK_BASE_VA
#define L2T_SPAN       Z8P_L2_MOCK_SPAN

static uint8_t *g_l2_ddr;
static uint8_t *g_l2_raw;
static uint8_t *g_l2_file;

static void l2t_w8(uint64_t va, uint8_t v)
{
    uint64_t off = va - L2T_MOCK_BASE;
    if (off >= L2T_SPAN) {
        fprintf(stderr, "L2 mock OOB w8 va=0x%llX off=0x%llX base=%p\n",
                (unsigned long long)va, (unsigned long long)off,
                (void *)g_l2_ddr);
        abort();
    }
    g_l2_ddr[off] = v;
}

static void l2t_w16(uint64_t va, uint16_t v)
{
    uint64_t off = va - L2T_MOCK_BASE;
    if (off + 2u > L2T_SPAN) {
        fprintf(stderr, "L2 mock OOB w16 va=0x%llX off=0x%llX base=%p\n",
                (unsigned long long)va, (unsigned long long)off,
                (void *)g_l2_ddr);
        abort();
    }
    memcpy(g_l2_ddr + off, &v, sizeof(v));
}

static void l2t_w32(uint64_t va, uint32_t v)
{
    uint64_t off = va - L2T_MOCK_BASE;
    if (off + 4u > L2T_SPAN) {
        fprintf(stderr, "L2 mock OOB w32 va=0x%llX off=0x%llX base=%p\n",
                (unsigned long long)va, (unsigned long long)off,
                (void *)g_l2_ddr);
        abort();
    }
    memcpy(g_l2_ddr + off, &v, sizeof(v));
}

static void l2t_w64(uint64_t va, uint64_t v)
{
    uint64_t off = va - L2T_MOCK_BASE;
    if (off + 8u > L2T_SPAN) {
        fprintf(stderr, "L2 mock OOB w64 va=0x%llX off=0x%llX base=%p\n",
                (unsigned long long)va, (unsigned long long)off,
                (void *)g_l2_ddr);
        abort();
    }
    memcpy(g_l2_ddr + off, &v, sizeof(v));
}

static uint32_t l2t_get32(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static uint64_t l2t_get64(const uint8_t *p)
{
    return (uint64_t)l2t_get32(p) | ((uint64_t)l2t_get32(p + 4u) << 32);
}

static void l2t_file_alloc(void)
{
    uintptr_t p;
    if (g_l2_ddr == NULL) {
        g_l2_ddr = (uint8_t *)calloc(1, L2T_SPAN);
        if (g_l2_ddr == NULL) {
            fprintf(stderr, "L2 mock DDR allocation failed\n");
            exit(2);
        }
    }
    if (g_l2_raw == NULL) {
        g_l2_raw = (uint8_t *)malloc(Z8P_L2_FILE_BYTES + 128u);
        if (g_l2_raw == NULL) {
            fprintf(stderr, "L2 file allocation failed\n");
            exit(2);
        }
    }
    p = ((uintptr_t)g_l2_raw + 63u) & ~(uintptr_t)63u;
    g_l2_file = (uint8_t *)p;
}

static void l2t_setup_base(uint32_t d2_active, uint64_t base)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    const uint64_t a = base + 0x2A4u;
    const uint64_t b = base + 0x1404u;
    const uint64_t ctx = 0xA037D9650ull;
    const uint64_t rec = 0xA037513B0ull;
    const uint64_t state = 0xA037F0000ull;
    uint32_t i;

    reset_probe_state();
    l2t_file_alloc();
    memset(g_l2_ddr, 0, L2T_SPAN);
    z8p_test_cv = 2000000000ull;      /* attach() records this as boot_cv */
    CHECK(z8p_l2_attach(c, g_l2_file, Z8P_L2_FILE_BYTES,
                        (uint64_t)(uintptr_t)g_l2_ddr) == 1,
          "L2 attach failed");

    c->af.slim_cpu = 1u;
    c->af.veto_cpu = 2u;
    c->af.veto_worker_alive = 1u;
    c->af.veto_runs = 2u;
    c->af.veto_triggered = 1u;
    c->af.frames_seen = 1u;
    c->slim_smp_spawned = 1u;

    l2t_w64(0xA03751398ull, base);
    l2t_w64(ctx + 0xA8u, a);
    l2t_w64(ctx + 0xB0u, b);
    l2t_w64(0xA034F7998ull, ctx);
    l2t_w64(ctx + 0xA8u, a);
    l2t_w64(ctx + 0xB0u, b);

    /* D[0] */
    l2t_w32(0xA03757080ull + 0x04u, 5u);
    l2t_w32(0xA03757080ull + 0x18u, 0x1234u);
    l2t_w16(0xA03757080ull + 0x26u, 1u);
    l2t_w16(0xA03757080ull + 0x28u, 2u);
    l2t_w16(0xA03757080ull + 0x2Au, 3u);
    l2t_w16(0xA03757080ull + 0x2Cu, 4u);
    for (i = 0u; i < 5u; i++) {
        uint64_t r = 0xA03757080ull + 0x58u + (uint64_t)i * 0x14u;
        l2t_w16(r + 0u, (uint16_t)(10u + i));
        l2t_w16(r + 2u, (uint16_t)(20u + i));
        l2t_w16(r + 4u, (uint16_t)(50u + i));
        l2t_w16(r + 6u, (uint16_t)(60u + i));
    }
    l2t_w16(0xA03757080ull + 0x78u, 7u);
    l2t_w16(0xA03757080ull + 0x7Au, 8u);
    l2t_w16(0xA03757080ull + 0x80u, 70u);
    l2t_w16(0xA03757080ull + 0x82u, 80u);
    l2t_w16(0xA03757080ull + 0x8Cu, 9u);
    l2t_w16(0xA03757080ull + 0x8Eu, 10u);
    l2t_w16(0xA03757080ull + 0x94u, 90u);
    l2t_w16(0xA03757080ull + 0x96u, 100u);

    /* D[2] */
    l2t_w32(0xA03757280ull + 0x00u, 0x39Cu);
    l2t_w16(0xA03757280ull + 0x0Cu, 100u);
    l2t_w16(0xA03757280ull + 0x0Eu, 200u);
    l2t_w16(0xA03757280ull + 0x10u, 50u);
    l2t_w16(0xA03757280ull + 0x12u, 60u);
    l2t_w32(0xA03757280ull + 0x14u, 0x3A9u);
    l2t_w8(0xA03757280ull + 0x44u, (uint8_t)(d2_active ? 1u : 0u));
    l2t_w32(0xA03757280ull + 0x4Cu, 0x15Bu);

    /* Block A */
    l2t_w16(a + 0x40u, 11u);
    l2t_w16(a + 0x42u, 12u);
    l2t_w16(a + 0x44u, 111u);
    l2t_w16(a + 0x46u, 112u);
    l2t_w16(a + 0x8Au, 21u);
    l2t_w16(a + 0x8Cu, 22u);
    l2t_w16(a + 0x8Eu, 121u);
    l2t_w16(a + 0x90u, 122u);
    l2t_w16(a + 0x92u, 7u);
    l2t_w16(a + 0x94u, 0xFFF8u);          /* -8 */
    l2t_w16(a + 0xA6u, 3u);
    l2t_w16(a + 0xC4u, 100u);
    l2t_w16(a + 0xC6u, 200u);
    l2t_w16(a + 0xD0u, 50u);
    for (i = 0u; i < 0x16u; i++) {
        l2t_w16(a + 0x126u + (uint64_t)i * 2u, (uint16_t)(0x300u + i));
    }

    /* Block B */
    l2t_w32(b + 0x04u, 5u);
    l2t_w32(b + 0x08u, 0x12345678u);
    l2t_w64(b + 0x98u, 0xA0B0000000000098ull);
    l2t_w64(b + 0xA0u, 0xA0B00000000000A0ull);
    l2t_w64(b + 0xA8u, 0xA0B00000000000A8ull);

    /* AF record slot 0 */
    l2t_w16(0xA037513ACull, 0u);
    l2t_w64(rec + 0x158u, 0xA0B0000000000158ull);
    l2t_w32(rec + 0x1F4u, 0x11111111u);
    l2t_w32(rec + 0x1FCu, 9u);
    l2t_w32(rec + 0x938u + 0x1FCu, 9u);   /* slot 1: same table_idx -> */
    l2t_w32(rec + 0x904u, 0x904u);        /* REC_SEQ alone must not fire */
    l2t_w32(rec + 0x908u, 0x908u);
    l2t_w32(rec + 0x918u, 0x918u);

    /* CONTAF / a3 + direct error/lens sources.  a3 is a full u32 at +0x84:
     * byte0 = a3 menu, byte1 = w20 mode, upper bytes = mode flags. */
    l2t_w64(0xA037D3B10ull + 0x20u, base);
    l2t_w64(0xA037D3B10ull + 0x28u, state);
    l2t_w64(0xA037D3B10ull + 0x30u, a);
    l2t_w32(0xA037D3B10ull + 0x84u, 2u);
    l2t_w32(state + 0x14Cu, 0xCAFEu);
    l2t_w8(state + 0x3Au, 1u);
    l2t_w8(state + 0x3Bu, 2u);
    l2t_w16(0xA037D963Cull, 0x1234u);
    l2t_w16(0xA037D9640ull, 0x5678u);

    /* Runtime 0x38 table (first 32 + the idx>=32 active entry). */
    for (i = 0u; i < Z8P_L2_TABLE_ENTRIES; i++) {
        uint64_t e = 0xA0291FD14ull + (uint64_t)i * 0x38u;
        l2t_w32(e + 0x00u, i + 1u);
        l2t_w32(e + 0x04u, i + 2u);
        l2t_w32(e + 0x18u, 0x40u + i);
        l2t_w32(e + 0x20u, 0x80u + i);
        l2t_w32(e + 0x2Cu, i + 3u);
        l2t_w32(e + 0x30u, i + 4u);
    }
    /* Exact Run #11 live table[09] signature: the 7-word guard MUST match
     * for the one-shot 96 -> 72 / 4992 -> 3744 patch to happen. */
    {
        uint64_t e = Z8P_L2_TABLE09;
        l2t_w32(e + 0x18u, 4992u);        /* threshold = 96 * 104 / 2 */
        l2t_w32(e + 0x1Cu, 96u);          /* x1 */
        l2t_w32(e + 0x20u, 104u);         /* y1 */
        l2t_w32(e + 0x24u, 2756u);        /* W */
        l2t_w32(e + 0x28u, 1836u);        /* H */
        l2t_w32(e + 0x2Cu, 96u);          /* x2 */
        l2t_w32(e + 0x30u, 104u);         /* y2 */
    }
    {
        uint64_t e = 0xA0291FD14ull + 40u * 0x38u;
        l2t_w32(e + 0x00u, 0xA1u);
        l2t_w32(e + 0x04u, 0xA2u);
        l2t_w32(e + 0x2Cu, 0xA3u);
        l2t_w32(e + 0x30u, 0xA4u);
    }
    for (i = 0u; i < Z8P_L2_BIAS_BYTES; i++) {
        l2t_w8(0xA037D1DD0ull + i, (uint8_t)(i == 0u ? 0x80u : i));
    }
}

/* Original fixture: 4-aligned base makes A/B land 8-aligned.  Kept for the
 * pre-existing state-change/milestone tests (they hard-code A). */
static void l2t_setup(uint32_t d2_active)
{
    l2t_setup_base(d2_active, 0xA03760004ull);
}

static void l2t_advance_ms(uint32_t ms)
{
    z8p_test_cv += (uint64_t)ms * 1000000ull;
}

static uint32_t l2t_file_bytes(void)
{
    char path[1024];
    FILE *f;
    long n;
    snprintf(path, sizeof(path), "%s/Z8BR_L2AF.BIN", g_outdir);
    f = fopen(path, "rb");
    if (f == NULL) return 0u;
    fseek(f, 0, SEEK_END);
    n = ftell(f);
    fclose(f);
    return (n > 0) ? (uint32_t)n : 0u;
}

static int l2t_file_crc_ok(uint32_t expect_len)
{
    char path[1024];
    FILE *f;
    long n;
    uint8_t *raw;
    uint32_t crc, stored;
    snprintf(path, sizeof(path), "%s/Z8BR_L2AF.BIN", g_outdir);
    f = fopen(path, "rb");
    if (f == NULL) return 0;
    fseek(f, 0, SEEK_END);
    n = ftell(f);
    rewind(f);
    if (n < 4 || (uint32_t)n != expect_len) { fclose(f); return 0; }
    raw = (uint8_t *)malloc((size_t)n);
    if (raw == NULL || fread(raw, 1, (size_t)n, f) != (size_t)n) {
        fclose(f);
        free(raw);
        return 0;
    }
    fclose(f);
    crc = z8p_crc32(raw, (uint32_t)n - 4u);
    stored = (uint32_t)raw[n - 4] | ((uint32_t)raw[n - 3] << 8) |
             ((uint32_t)raw[n - 2] << 16) | ((uint32_t)raw[n - 1] << 24);
    free(raw);
    return crc == stored;
}

static void test_l2_pointer_guard(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;

    CHECK(z8p_l2_ptr_ok(0ull) == 0, "L2 accepted NULL");
    CHECK(z8p_l2_ptr_ok(0x9FFFFFFFFull) == 0, "L2 accepted below DDR");
    CHECK(z8p_l2_ptr_ok(0xB00000000ull) == 0, "L2 accepted DDR end");
    CHECK(z8p_l2_ptr_ok(0xA03760001ull) == 0, "L2 accepted unaligned");
    CHECK(z8p_l2_ptr_ok(0xA03760000ull) == 1, "L2 rejected valid ptr");

    l2t_setup(1u);
    /* Break the wrapper pointer: out of range and unaligned, one at a time. */
    l2t_w64(0xA034F7998ull, 0ull);
    (void)z8p_l2_poll(c);
    CHECK(c->l2.count == 0u, "L2 captured with NULL ctx_rec");
    l2t_w64(0xA034F7998ull, 0xA037D9651ull);
    l2t_advance_ms(300u);
    (void)z8p_l2_poll(c);
    CHECK(c->l2.count == 0u, "L2 captured with unaligned ctx_rec");
    /* Valid ctx_rec but NULL A/B: no snapshot, no fault. */
    l2t_w64(0xA034F7998ull, 0xA037D9650ull);
    l2t_w64(0xA037D9650ull + 0xA8u, 0ull);
    l2t_w64(0xA037D9650ull + 0xB0u, 0ull);
    l2t_advance_ms(300u);
    (void)z8p_l2_poll(c);
    CHECK(c->l2.count == 0u, "L2 captured with NULL A/B");
    /* Restore and prove the exact same path now captures BOOT. */
    l2t_w64(0xA037D9650ull + 0xA8u, 0xA037602A8ull);
    l2t_w64(0xA037D9650ull + 0xB0u, 0xA03761408ull);
    l2t_w64(0xA037D9650ull + 0xA8u, 0xA037602A8ull);
    l2t_w64(0xA037D9650ull + 0xB0u, 0xA03761408ull);
    l2t_w64(0xA034F7998ull, 0xA037D9650ull);
    l2t_advance_ms(300u);
    CHECK(z8p_l2_poll(c) == 1, "L2 BOOT poll did not capture");
    CHECK(c->l2.count == 1u, "L2 BOOT count=%u", c->l2.count);
    printf("L2 pointer guard PASS null/oob/unaligned rejected, BOOT captured\n");
}

static void test_l2_boot_and_parse(const char *parser, const char *python)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    uint32_t len;
    char file[1024], json[1024], cmd[4096];
    FILE *f;
    long n;
    uint8_t *js;

    l2t_setup(1u);
    CHECK(z8p_l2_poll(c) == 1, "L2 boot poll");
    CHECK(c->l2.count == 1u, "L2 boot count=%u", c->l2.count);
    len = z8p_l2_build(c);
    CHECK(len == Z8P_L2_HEADER + Z8P_L2_SNAP_BYTES + 4u,
          "L2 build len=%u", len);
    CHECK(memcmp(g_l2_file, "Z8BRL2AF", 8u) == 0, "L2 magic");
    CHECK(l2t_get32(g_l2_file + 0x0Cu) == Z8P_L2_HEADER, "L2 header_bytes");
    CHECK(l2t_get32(g_l2_file + 0x10u) == Z8P_L2_SNAP_BYTES, "L2 snap_bytes");
    CHECK(l2t_get32(g_l2_file + 0x18u) == 1u, "L2 count field");
    CHECK(l2t_get32(g_l2_file + 0x6Cu) == 1u, "L2 table_valid");
    CHECK(l2t_get32(g_l2_file + 0x70u) == 1u, "L2 bias_valid");
    CHECK(l2t_get32(g_l2_file + Z8P_L2_H_STATIC_FLAGS) ==
          Z8P_L2_SF_EXPECTED, "L2 static_flags=0x%X",
          l2t_get32(g_l2_file + Z8P_L2_H_STATIC_FLAGS));
    CHECK((l2t_get32(g_l2_file + 0x2Cu) & 0x67u) == 0x67u,
          "L2 ptr_flags=0x%X", l2t_get32(g_l2_file + 0x2Cu));
    CHECK(l2t_get32(g_l2_file + len - 4u) == z8p_crc32(g_l2_file, len - 4u),
          "L2 CRC32");
    CHECK(l2t_get32(g_l2_file + Z8P_L2_HEADER + Z8P_L2_S_REASON) ==
          Z8P_L2_R_BOOT, "L2 BOOT reason");
    CHECK(l2t_get32(g_l2_file + Z8P_L2_HEADER + Z8P_L2_S_D0 + 4u) == 5u,
          "L2 D0 mode");
    CHECK(l2t_get32(g_l2_file + Z8P_L2_HEADER + Z8P_L2_S_D2 + 0x14u) == 0x3A9u,
          "L2 D2 score");
    CHECK(get16(g_l2_file + Z8P_L2_HEADER + Z8P_L2_S_A + 0x40u) == 11u,
          "L2 A box1 x");
    CHECK(l2t_get32(g_l2_file + Z8P_L2_HEADER + Z8P_L2_S_CONTAF + 0x84u) ==
          2u, "L2 a3 full u32");
    {
        const uint8_t *h9 = g_l2_file + Z8P_L2_H_TABLE +
                            9u * Z8P_L2_TABLE_STRIDE;
        const uint8_t *s9 = g_l2_file + Z8P_L2_HEADER +
                            Z8P_L2_S_TABLE;
        CHECK(l2t_get32(h9 + 0x18u) == 4992u &&
              l2t_get32(h9 + 0x1Cu) == 96u &&
              l2t_get32(h9 + 0x24u) == 2756u &&
              l2t_get32(h9 + 0x28u) == 1836u &&
              l2t_get32(h9 + 0x2Cu) == 96u,
              "L2 header table09 is not the untouched original");
        CHECK(l2t_get32(s9 + 0x18u) == 3744u &&
              l2t_get32(s9 + 0x1Cu) == 72u &&
              l2t_get32(s9 + 0x20u) == 104u &&
              l2t_get32(s9 + 0x24u) == 2756u &&
              l2t_get32(s9 + 0x28u) == 1836u &&
              l2t_get32(s9 + 0x2Cu) == 72u &&
              l2t_get32(s9 + 0x30u) == 104u,
              "L2 snapshot table09 is not 72/104/3744");
        CHECK(l2t_get32(g_l2_ddr + (Z8P_L2_TABLE09 - L2T_MOCK_BASE) +
                        0x18u) == 3744u &&
              l2t_get32(g_l2_ddr + (Z8P_L2_TABLE09 - L2T_MOCK_BASE) +
                        0x1Cu) == 72u,
              "L2 live table09 was not patched");
    }
    CHECK(get16(g_l2_file + Z8P_L2_HEADER + Z8P_L2_S_AUX + 0x0Cu) == 0x1234u,
          "L2 lens0 aux");

    CHECK(z8p_l2_write(c) == 1, "L2 write #1");
    CHECK(c->l2.writes == 1u, "L2 writes=%u", c->l2.writes);
    CHECK(l2t_file_bytes() == len, "L2 file size=%u expected=%u",
          l2t_file_bytes(), len);
    CHECK(l2t_file_crc_ok(len) == 1, "L2 file CRC");

    snprintf(file, sizeof(file), "%s/Z8BR_L2AF.BIN", g_outdir);
    snprintf(json, sizeof(json), "%s/l2af_parse.json", g_outdir);
    snprintf(cmd, sizeof(cmd), "%s %s %s --json \"%s\" --quiet --strict",
             python, parser, file, json);
    CHECK(system(cmd) == 0, "L2 parser failed rc");
    f = fopen(json, "rb");
    CHECK(f != NULL, "missing %s", json);
    if (f == NULL) return;
    fseek(f, 0, SEEK_END);
    n = ftell(f);
    rewind(f);
    js = (uint8_t *)malloc((size_t)n + 1u);
    if (js == NULL || fread(js, 1, (size_t)n, f) != (size_t)n) {
        fprintf(stderr, "read %s\n", json);
        exit(2);
    }
    fclose(f);
    js[n] = 0;
    CHECK(strstr((char *)js, "\"verdict\": \"PASS\"") != NULL,
          "L2 parser verdict");
    CHECK(strstr((char *)js, "\"magic\": true") != NULL ||
          strstr((char *)js, "\"magic\"") != NULL, "L2 parser magic");
    free(js);
    printf("L2 boot container/parser round-trip PASS len=%u crc=OK\n", len);
}

static void test_l2_state_changes(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    const uint64_t a = 0xA037602A8ull;
    const uint64_t d0 = 0xA03757080ull;
    const uint64_t rec = 0xA037513B0ull;
    uint32_t r;

    l2t_setup(1u);
    CHECK(z8p_l2_poll(c) == 1, "L2 changes boot");
    CHECK(c->l2.static_flags == Z8P_L2_SF_EXPECTED,
          "L2 changes static_flags=0x%X", c->l2.static_flags);

    /* D[2] edge + A+0x40 + sub78 + rec_slot (same table_idx) in one poll:
     * the D[2] edge is a real transition and captures; pixel jitter and
     * record churn contribute neither BOX nor REC_SEQ. */
    l2t_advance_ms(1100u);
    l2t_w8(0xA03757280ull + 0x44u, 0u);
    l2t_w16(a + 0x40u, 0x7777u);
    l2t_w16(d0 + 0x80u, 0x7777u);
    l2t_w16(0xA037513ACull, 1u);
    CHECK(z8p_l2_poll(c) == 1, "L2 D2 edge change");
    CHECK(c->l2.count == 2u, "L2 change count=%u", c->l2.count);
    r = l2t_get32(g_l2_file + Z8P_L2_HEADER + Z8P_L2_SNAP_BYTES + 8u);
    CHECK((r & Z8P_L2_R_D2_ACTIVE) != 0u, "L2 D2 edge reason=0x%X", r);
    CHECK((r & (Z8P_L2_R_BOX | Z8P_L2_R_REC_SEQ)) == 0u,
          "L2 jitter/rec churn leaked into reason=0x%X", r);

    /* Jitter-only changes MUST NOT consume a reserved slot. */
    l2t_advance_ms(1100u);
    l2t_w16(a + 0x40u, 0x8888u);
    l2t_w16(d0 + 0x80u, 0x8888u);
    l2t_w16(0xA037513ACull, 0u);
    CHECK(z8p_l2_poll(c) == 0, "L2 jitter-only poll captured");
    CHECK(c->l2.count == 2u, "L2 jitter-only count=%u", c->l2.count);

    /* Full u32 a3: byte1 (w20) and byte2 (mode flags) changes must trigger
     * even though byte0 (the a3 menu byte) is unchanged. */
    l2t_advance_ms(1100u);
    l2t_w32(0xA037D3B10ull + 0x84u, 0x00000102u);
    CHECK(z8p_l2_poll(c) == 1, "L2 a3 byte1 change");
    CHECK(c->l2.count == 3u, "L2 a3 count=%u", c->l2.count);
    CHECK((l2t_get32(g_l2_file + Z8P_L2_HEADER + 2u * Z8P_L2_SNAP_BYTES +
                     8u) & Z8P_L2_R_A3) != 0u, "L2 a3 byte1 reason");

    l2t_advance_ms(1100u);
    l2t_w32(0xA037D3B10ull + 0x84u, 0x00010102u);
    /* R3: an A3-only change inside the 6 s window is parked, not captured. */
    CHECK(z8p_l2_poll(c) == 0, "L2 a3 byte2 change ignored the 6 s limit");
    CHECK(c->l2.count == 3u, "L2 a3 byte2 count=%u", c->l2.count);

    /* D[0] mode -> AF_AREA (not sub78).  The parked A3 rides along, so this
     * is still a real transition and captures immediately. */
    l2t_advance_ms(1100u);
    l2t_w32(d0 + 0x04u, 6u);
    CHECK(z8p_l2_poll(c) == 1, "L2 D0 mode change");
    CHECK(c->l2.count == 4u, "L2 D0 mode count=%u", c->l2.count);
    CHECK((l2t_get32(g_l2_file + Z8P_L2_HEADER + 3u * Z8P_L2_SNAP_BYTES +
                     8u) & Z8P_L2_R_AF_AREA) != 0u, "L2 AF_AREA reason");
    CHECK((l2t_get32(g_l2_file + Z8P_L2_HEADER + 3u * Z8P_L2_SNAP_BYTES +
                     8u) & Z8P_L2_R_A3) != 0u, "L2 parked A3 not merged");

    /* All three deadband fields independently trigger. */
    l2t_advance_ms(1100u);
    l2t_w16(a + 0xD0u, 0x2222u);
    CHECK(z8p_l2_poll(c) == 1, "L2 D0 deadband change");
    CHECK((l2t_get32(g_l2_file + Z8P_L2_HEADER + 4u * Z8P_L2_SNAP_BYTES +
                     8u) & Z8P_L2_R_DEADBAND) != 0u, "L2 deadband D0 reason");
    l2t_advance_ms(1100u);
    l2t_w16(a + 0xC4u, 101u);
    CHECK(z8p_l2_poll(c) == 1, "L2 C4 deadband change");
    l2t_advance_ms(1100u);
    l2t_w16(a + 0xC6u, 201u);
    CHECK(z8p_l2_poll(c) == 1, "L2 C6 deadband change");

    /* table_idx -> new TABLE bit; the captured table entry is still the
     * patched runtime table[09] (72 / 104 / 3744), not table[idx]. */
    l2t_advance_ms(1100u);
    l2t_w32(rec + 0x1FCu, 40u);
    CHECK(z8p_l2_poll(c) == 1, "L2 table_idx change");
    CHECK(c->l2.count == 8u, "L2 table_idx count=%u", c->l2.count);
    r = l2t_get32(g_l2_file + Z8P_L2_HEADER + 7u * Z8P_L2_SNAP_BYTES + 8u);
    CHECK((r & Z8P_L2_R_TABLE) != 0u, "L2 TABLE reason=0x%X", r);
    CHECK(l2t_get32(g_l2_file + Z8P_L2_HEADER + 7u * Z8P_L2_SNAP_BYTES +
                    Z8P_L2_S_TABLE + 0x18u) == 3744u &&
          l2t_get32(g_l2_file + Z8P_L2_HEADER + 7u * Z8P_L2_SNAP_BYTES +
                    Z8P_L2_S_TABLE + 0x1Cu) == 72u,
          "L2 table_idx snapshot lost patched table09");

    /* A change inside the 1 s spacing is parked, not lost; both parked
     * reasons appear in one high-priority snapshot. */
    l2t_advance_ms(200u);
    l2t_w32(0xA037D3B10ull + 0x84u, 0x00020102u);
    CHECK(z8p_l2_poll(c) == 0, "L2 spacing ignored");
    l2t_advance_ms(900u);
    l2t_w32(d0 + 0x04u, 7u);
    CHECK(z8p_l2_poll(c) == 1, "L2 parked change");
    CHECK(c->l2.count == 9u, "L2 parked count=%u", c->l2.count);
    r = l2t_get32(g_l2_file + Z8P_L2_HEADER + 8u * Z8P_L2_SNAP_BYTES + 8u);
    CHECK((r & (Z8P_L2_R_A3 | Z8P_L2_R_AF_AREA)) ==
          (Z8P_L2_R_A3 | Z8P_L2_R_AF_AREA), "L2 parked reason=0x%X", r);

    /* D[2] edges are rate-limited to >= 4 s when they are the only reason. */
    l2t_advance_ms(1100u);
    l2t_w8(0xA03757280ull + 0x44u, 1u);
    CHECK(z8p_l2_poll(c) == 1, "L2 D2 rising edge");
    CHECK(c->l2.count == 10u, "L2 D2 rising count=%u", c->l2.count);
    l2t_advance_ms(1100u);
    l2t_w8(0xA03757280ull + 0x44u, 0u);
    CHECK(z8p_l2_poll(c) == 0, "L2 D2 edge ignored inside 4 s");
    l2t_advance_ms(3000u);
    CHECK(z8p_l2_poll(c) == 1, "L2 parked D2 edge");
    CHECK(c->l2.count == 11u, "L2 parked D2 count=%u", c->l2.count);
    CHECK((l2t_get32(g_l2_file + Z8P_L2_HEADER + 10u * Z8P_L2_SNAP_BYTES +
                     8u) & Z8P_L2_R_D2_ACTIVE) != 0u, "L2 parked D2 reason");

    /* Hard cap at 16 snapshots, never 17. */
    {
        int i;
        for (i = 0; i < 20; i++) {
            l2t_advance_ms(1100u);
            l2t_w32(d0 + 0x04u, (uint32_t)(0x40u + i));
            (void)z8p_l2_poll(c);
        }
    }
    CHECK(c->l2.count == Z8P_L2_MAX_SNAPS, "L2 cap count=%u", c->l2.count);
    printf("L2 state-change/cap PASS reasons=0x%X count=%u t9=72/104/3744\n",
           c->l2.last_reason, c->l2.count);
}

static void test_l2_milestone_writes(const char *parser, const char *python)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    static const uint32_t want_counts[Z8P_L2_MAX_WRITES] =
        {2u, 5u, 9u, 13u, 16u};
    uint32_t i, last_writes = 0u, got = 0u, len16 = 0u;
    char file[1024], json[1024], cmd[4096];
    FILE *f;
    long n;
    uint8_t *js;

    l2t_setup(1u);
    CHECK(z8p_l2_poll(c) == 1, "L2 milestone boot");
    for (i = 2u; i <= Z8P_L2_MAX_SNAPS; i++) {
        l2t_advance_ms(1100u);
        l2t_w32(0xA03757080ull + 0x04u, i);
        (void)z8p_l2_poll(c);
        if (c->l2.writes != last_writes) {
            uint32_t len = l2t_file_bytes();
            CHECK(c->l2.writes == last_writes + 1u,
                  "L2 writes jumped %u -> %u", last_writes, c->l2.writes);
            CHECK(got < Z8P_L2_MAX_WRITES &&
                  c->l2.count == want_counts[got],
                  "L2 write#%u at count=%u expected=%u",
                  c->l2.writes, c->l2.count,
                  got < Z8P_L2_MAX_WRITES ? want_counts[got] : 0u);
            CHECK(len == Z8P_L2_HEADER +
                         c->l2.count * Z8P_L2_SNAP_BYTES + 4u,
                  "L2 write#%u len=%u count=%u",
                  c->l2.writes, len, c->l2.count);
            CHECK(l2t_file_crc_ok(len) == 1,
                  "L2 write#%u CRC", c->l2.writes);
            if (c->l2.count == 16u) len16 = len;
            last_writes = c->l2.writes;
            got++;
        }
    }
    CHECK(c->l2.writes == Z8P_L2_MAX_WRITES,
          "L2 milestone writes=%u", c->l2.writes);
    CHECK(got == Z8P_L2_MAX_WRITES, "L2 milestone count=%u", got);
    CHECK(len16 == Z8P_L2_FILE_BYTES, "L2 full size=%u expected=%u",
          len16, Z8P_L2_FILE_BYTES);

    snprintf(file, sizeof(file), "%s/Z8BR_L2AF.BIN", g_outdir);
    snprintf(json, sizeof(json), "%s/l2af_parse16.json", g_outdir);
    snprintf(cmd, sizeof(cmd), "%s %s %s --json \"%s\" --quiet --strict",
             python, parser, file, json);
    CHECK(system(cmd) == 0, "L2 16-snapshot parser rc");
    f = fopen(json, "rb");
    CHECK(f != NULL, "missing %s", json);
    if (f == NULL) return;
    fseek(f, 0, SEEK_END);
    n = ftell(f);
    rewind(f);
    js = (uint8_t *)malloc((size_t)n + 1u);
    if (js == NULL || fread(js, 1, (size_t)n, f) != (size_t)n) {
        fprintf(stderr, "read %s\n", json);
        exit(2);
    }
    fclose(f);
    js[n] = 0;
    CHECK(strstr((char *)js, "\"verdict\": \"PASS\"") != NULL,
          "L2 16 parser verdict");
    CHECK(strstr((char *)js, "\"count\": 16") != NULL, "L2 parser count");
    CHECK(strstr((char *)js, "\"table09_patched\": true") != NULL,
          "L2 16 parser table09_patched");
    free(js);
    printf("L2 milestones/16-snapshot parser PASS counts=2/5/9/13/16 "
           "len16=%u\n", len16);
}

static void test_l2_idle_write(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    uint32_t len;

    l2t_setup(0u);              /* D[2] inactive -> no periodic snapshot */
    CHECK(z8p_l2_poll(c) == 1, "L2 idle boot");
    CHECK(c->l2.count == 1u, "L2 idle count=%u", c->l2.count);
    l2t_advance_ms(7999u);
    CHECK(z8p_l2_poll(c) == 0, "L2 idle wrote before 8 s");
    CHECK(c->l2.writes == 0u, "L2 idle early writes=%u", c->l2.writes);
    l2t_advance_ms(300u);              /* pass the 250 ms poll throttle */
    CHECK(z8p_l2_poll(c) == 1, "L2 idle 8 s write poll");
    CHECK(c->l2.writes == 1u, "L2 idle writes=%u", c->l2.writes);
    len = l2t_file_bytes();
    CHECK(len == Z8P_L2_HEADER + 1u * Z8P_L2_SNAP_BYTES + 4u,
          "L2 idle len=%u", len);
    CHECK(l2t_file_crc_ok(len) == 1, "L2 idle CRC");

    /* No new snapshot -> no repeated write. */
    l2t_advance_ms(5000u);
    CHECK(z8p_l2_poll(c) == 0, "L2 idle rewrote unchanged count");
    CHECK(c->l2.writes == 1u, "L2 idle repeat writes=%u", c->l2.writes);

    /* Count 2 is a milestone; count 3 is not.  After an 8 s quiet period the
     * non-milestone count is flushed by the idle path. */
    l2t_advance_ms(1100u);
    l2t_w32(0xA037D3B10ull + 0x84u, 0x00000102u);
    CHECK(z8p_l2_poll(c) == 1, "L2 idle A3 capture");
    CHECK(c->l2.count == 2u && c->l2.writes == 1u,
          "L2 idle count/writes=%u/%u", c->l2.count, c->l2.writes);
    l2t_advance_ms(1100u);
    l2t_w32(0xA03757080ull + 0x04u, 6u);
    CHECK(z8p_l2_poll(c) == 1, "L2 idle AF_AREA capture");
    CHECK(c->l2.count == 3u && c->l2.writes == 1u,
          "L2 idle count/writes=%u/%u", c->l2.count, c->l2.writes);
    l2t_advance_ms(8000u);
    CHECK(z8p_l2_poll(c) == 1, "L2 idle flush at count 3");
    CHECK(c->l2.writes == 2u, "L2 idle flush writes=%u", c->l2.writes);
    len = l2t_file_bytes();
    CHECK(len == Z8P_L2_HEADER + 3u * Z8P_L2_SNAP_BYTES + 4u,
          "L2 idle flush len=%u", len);
    CHECK(l2t_file_crc_ok(len) == 1, "L2 idle flush CRC");
    printf("L2 idle-write PASS 8 s flush count=%u len=%u\n",
           c->l2.count, len);
}

/* Stage L2-T1: the 7-word guard must perform ZERO writes on any mismatch and
 * exactly three coupled u32 writes on the exact Run #11 signature, exactly
 * once.  The header 32-entry copy is taken BEFORE the patch. */
static void l2t_table_snapshot(uint8_t *dst)
{
    memcpy(dst, g_l2_ddr + (Z8P_L2_TABLE - L2T_MOCK_BASE),
           Z8P_L2_TABLE_BYTES);
}

static uint32_t l2t_table_diff(const uint8_t *before, const uint8_t *after,
                               uint32_t *offs)
{
    uint32_t i, n = 0u;
    for (i = 0u; i < Z8P_L2_TABLE_BYTES; i += 4u) {
        if (memcmp(before + i, after + i, 4u) != 0) {
            if (offs != NULL && n < 16u) offs[n] = i;
            n++;
        }
    }
    return n;
}

static void test_l2_table09_guard(void)
{
    static const uint32_t orig[7] = {4992u, 96u, 104u, 2756u, 1836u,
                                      96u, 104u};
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    uint8_t before[Z8P_L2_TABLE_BYTES], after[Z8P_L2_TABLE_BYTES];
    uint32_t offs[16], n, k;
    const uint64_t t9 = Z8P_L2_TABLE09;
    const uint8_t *h9;

    /* Matching signature: thr/x1/x2 change; y1/y2 are also written with the
     * same 104 but are byte-identical, so the diff sees exactly 3 words. */
    l2t_setup(1u);
    CHECK(c->l2.static_flags ==
          (Z8P_L2_SF_DEADBAND_12X | Z8P_L2_SF_ADAPTIVE_GEARS),
          "L2 guard pre flags=0x%X", c->l2.static_flags);
    l2t_table_snapshot(before);
    CHECK(z8p_l2_poll(c) == 1, "L2 guard boot");
    l2t_table_snapshot(after);
    n = l2t_table_diff(before, after, offs);
    CHECK(n == 3u, "L2 guard changed %u words, expected 3", n);
    CHECK(n >= 3u && offs[0] == 9u * Z8P_L2_TABLE_STRIDE + 0x18u &&
          offs[1] == 9u * Z8P_L2_TABLE_STRIDE + 0x1Cu &&
          offs[2] == 9u * Z8P_L2_TABLE_STRIDE + 0x2Cu,
          "L2 guard touched wrong offsets %u/%u/%u",
          n > 0u ? offs[0] : 0u, n > 1u ? offs[1] : 0u,
          n > 2u ? offs[2] : 0u);
    CHECK(c->l2.table09_done == 1u && c->l2.table09_patched == 1u &&
          c->l2.table09_writes == 5u,
          "L2 guard done/patched/writes=%u/%u/%u",
          c->l2.table09_done, c->l2.table09_patched,
          c->l2.table09_writes);
    CHECK(c->l2.adapt.table_x == 72u && c->l2.adapt.table_y == 104u,
          "L2 guard mirror=%u/%u", c->l2.adapt.table_x,
          c->l2.adapt.table_y);
    CHECK(c->l2.static_flags == Z8P_L2_SF_EXPECTED,
          "L2 guard post flags=0x%X", c->l2.static_flags);
    CHECK(l2t_get32(g_l2_ddr + (t9 - L2T_MOCK_BASE) + 0x18u) == 3744u &&
          l2t_get32(g_l2_ddr + (t9 - L2T_MOCK_BASE) + 0x1Cu) == 72u &&
          l2t_get32(g_l2_ddr + (t9 - L2T_MOCK_BASE) + 0x20u) == 104u &&
          l2t_get32(g_l2_ddr + (t9 - L2T_MOCK_BASE) + 0x24u) == 2756u &&
          l2t_get32(g_l2_ddr + (t9 - L2T_MOCK_BASE) + 0x28u) == 1836u &&
          l2t_get32(g_l2_ddr + (t9 - L2T_MOCK_BASE) + 0x2Cu) == 72u &&
          l2t_get32(g_l2_ddr + (t9 - L2T_MOCK_BASE) + 0x30u) == 104u,
          "L2 guard live table09 is not 72/104/3744");
    h9 = g_l2_file + Z8P_L2_H_TABLE + 9u * Z8P_L2_TABLE_STRIDE;
    CHECK(l2t_get32(h9 + 0x18u) == 4992u &&
          l2t_get32(h9 + 0x1Cu) == 96u &&
          l2t_get32(h9 + 0x24u) == 2756u &&
          l2t_get32(h9 + 0x28u) == 1836u &&
          l2t_get32(h9 + 0x2Cu) == 96u,
          "L2 guard header table09 was not the pre-patch original");

    /* A later table manipulation must not produce a second patch. */
    l2t_advance_ms(1100u);
    l2t_w32(t9 + 0x18u, 4992u);
    l2t_w32(t9 + 0x1Cu, 96u);
    l2t_w32(t9 + 0x2Cu, 96u);
    (void)z8p_l2_poll(c);
    CHECK(c->l2.table09_writes == 5u,
          "L2 guard patched more than once writes=%u",
          c->l2.table09_writes);

    /* Every one of the seven guard words independently rejects with zero
     * table writes.  Restoring the expected value afterwards must not patch,
     * because the guard is evaluated exactly once. */
    for (k = 0u; k < 7u; k++) {
        l2t_setup(1u);
        l2t_w32(t9 + 0x18u + 4u * k, orig[k] + 1u);
        l2t_table_snapshot(before);
        CHECK(z8p_l2_poll(c) == 1, "L2 guard[%u] boot", k);
        l2t_table_snapshot(after);
        CHECK(memcmp(before, after, Z8P_L2_TABLE_BYTES) == 0,
              "L2 guard[%u] wrote on mismatch", k);
        CHECK(c->l2.table09_done == 0u &&
              c->l2.table09_patched == 0u &&
              c->l2.table09_writes == 0u,
              "L2 guard[%u] state=%u/%u/%u", k,
              c->l2.table09_done, c->l2.table09_patched,
              c->l2.table09_writes);
        CHECK(c->l2.static_flags ==
              (Z8P_L2_SF_DEADBAND_12X | Z8P_L2_SF_ADAPTIVE_GEARS),
              "L2 guard[%u] flags=0x%X", k, c->l2.static_flags);
        if (k == 0u) {
            l2t_w32(t9 + 0x18u, 4992u);
            l2t_table_snapshot(before);
            l2t_advance_ms(1100u);
            (void)z8p_l2_poll(c);
            l2t_table_snapshot(after);
            CHECK(memcmp(before, after, Z8P_L2_TABLE_BYTES) == 0,
                  "L2 guard retried after one-shot reject");
        }
    }
    printf("L2 table09 strict 7-word guard PASS 5 writes once, "
           "7/7 mismatches rejected\n");
}

/* ------------------------------------------------------------------ */
/* Phase R2-Adapt / R7: coarse-to-fine adaptive PDAF window            */
/* ------------------------------------------------------------------ */
/* R7/R14 absolute-dwell timers:
 *   Gear 0 enter   mean < 28 || grad < 4       for 300 ms
 *   Gear 0 leave   mean >= 44 && grad >= 7     for 300 ms
 *   Gear 2 enter   Bird + mean >= 64 && grad >= 14 for 150 ms
 *   Gear 2 hold    Bird + mean >= 48 && grad >= 8; drop after 300 ms
 *   spacing        every gear change is >= 600 ms apart
 *   defocus        |err| > 1800 -> instant Gear 0 (bypasses spacing)
 * Gear 2 is Bird-only; the full-frame LiveView source is capped at Gear 1.
 * The oscillation ring is still exported, but R7 no longer rebounds on it.
 * This test drives the exact 300 ms boundaries plus the 600 ms spacing. */
static void test_l2_adapt_gears(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    const uint64_t t9 = Z8P_L2_TABLE09;
    uint8_t *base = g_l2_file;
    uint32_t writes_before;
    uint32_t i;

    l2t_setup(1u);
    l2t_w32(0xA037D3B10ull + 0x18u, 0u);      /* focus error = 0 */

    /* 1. Initial Gear 1 (72 / 3744). */
    CHECK(z8p_l2_capture_at(c, Z8P_L2_R_BOOT, 1000u) == 1,
          "R14 BOOT capture");
    CHECK(c->l2.adapt_cur_gear == 1u, "R14 initial gear=%u",
          c->l2.adapt_cur_gear);
    CHECK(c->l2.adapt_max_gear == 1u, "R14 initial max=%u",
          c->l2.adapt_max_gear);
    CHECK(l2t_get32(g_l2_ddr + (t9 - L2T_MOCK_BASE) + 0x18u) == 3744u &&
          l2t_get32(g_l2_ddr + (t9 - L2T_MOCK_BASE) + 0x1Cu) == 72u,
          "R14 initial table09 is not 72/3744");

    /* 2. Dark eye crop: 300 ms dwell, but the 600 ms gear cooldown keeps
     *    Gear 1 until t=1600 even though the dwell expires at t=1345. */
    z8p_l2_ff_publish(c, 10u, 2u, 40u, 1020u);
    (void)z8p_l2_adapt_poll_at(c, 1045u);     /* start the 300 ms timer */
    CHECK(c->l2.adapt_cur_gear == 1u, "R14 dark changed gear on entry");
    (void)z8p_l2_adapt_poll_at(c, 1320u);     /* 275 ms: still Gear 1 */
    CHECK(c->l2.adapt_cur_gear == 1u, "R14 dark left Gear 1 before 300 ms");
    (void)z8p_l2_adapt_poll_at(c, 1345u);     /* dwell done, cooldown 345 */
    CHECK(c->l2.adapt_cur_gear == 1u,
          "R14 dark ignored the 600 ms gear cooldown (%u)",
          c->l2.adapt_cur_gear);
    CHECK(z8p_l2_adapt_poll_at(c, 1600u) == 1, "R14 dark cooldown poll");
    CHECK(c->l2.adapt_cur_gear == 0u, "R14 dark gear=%u",
          c->l2.adapt_cur_gear);
    CHECK(c->l2.adapt_max_gear == 2u, "R14 dark max=%u (Bird source)",
          c->l2.adapt_max_gear);
    CHECK(c->l2.adapt_ff_widens == 1u, "R14 dark ff_widens=%u",
          c->l2.adapt_ff_widens);
    CHECK(l2t_get32(g_l2_ddr + (t9 - L2T_MOCK_BASE) + 0x18u) == 4992u &&
          l2t_get32(g_l2_ddr + (t9 - L2T_MOCK_BASE) + 0x1Cu) == 96u &&
          l2t_get32(g_l2_ddr + (t9 - L2T_MOCK_BASE) + 0x2Cu) == 96u,
          "R14 table09 is not 96/4992 after dark widen");
    CHECK(z8p_l2_capture_at(c, Z8P_L2_R_TABLE, 1601u) == 1,
          "R14 dark snapshot");

    /* 3. Bright Bird eye crop: Gear 0 -> 1 at the 600 ms cooldown, then
     *    Gear 1 -> 2 after 150 ms dwell + 600 ms cooldown. */
    z8p_l2_ff_publish(c, 100u, 30u, 40u, 1650u);
    (void)z8p_l2_adapt_poll_at(c, 1675u);     /* start the 300 ms timer */
    (void)z8p_l2_adapt_poll_at(c, 1950u);     /* 275 ms: still Gear 0 */
    CHECK(c->l2.adapt_cur_gear == 0u,
          "R14 bright left Gear 0 before 300 ms");
    (void)z8p_l2_adapt_poll_at(c, 1975u);     /* dwell done, cooldown 375 */
    CHECK(c->l2.adapt_cur_gear == 0u,
          "R14 bright ignored the 600 ms gear cooldown");
    CHECK(z8p_l2_adapt_poll_at(c, 2200u) == 1, "R14 bright cooldown poll");
    CHECK(c->l2.adapt_cur_gear == 1u, "R14 gear after 300 ms=%u",
          c->l2.adapt_cur_gear);
    CHECK(c->l2.adapt_tightens == 1u, "R14 tightens=%u",
          c->l2.adapt_tightens);

    z8p_l2_ff_publish(c, 100u, 30u, 40u, 2250u);
    (void)z8p_l2_adapt_poll_at(c, 2275u);     /* start the 150 ms timer */
    (void)z8p_l2_adapt_poll_at(c, 2425u);     /* 150 ms, cooldown 225 */
    CHECK(c->l2.adapt_cur_gear == 1u,
          "R14 gear2 ignored the 600 ms cooldown");
    CHECK(z8p_l2_adapt_poll_at(c, 2800u) == 1, "R14 gear2 cooldown poll");
    CHECK(c->l2.adapt_cur_gear == 2u, "R14 gear after second tighten=%u",
          c->l2.adapt_cur_gear);
    CHECK(c->l2.adapt_tightens == 2u, "R14 tightens=%u",
          c->l2.adapt_tightens);
    CHECK(l2t_get32(g_l2_ddr + (t9 - L2T_MOCK_BASE) + 0x18u) == 2912u &&
          l2t_get32(g_l2_ddr + (t9 - L2T_MOCK_BASE) + 0x1Cu) == 56u &&
          l2t_get32(g_l2_ddr + (t9 - L2T_MOCK_BASE) + 0x20u) == 104u &&
          l2t_get32(g_l2_ddr + (t9 - L2T_MOCK_BASE) + 0x24u) == 2756u &&
          l2t_get32(g_l2_ddr + (t9 - L2T_MOCK_BASE) + 0x28u) == 1836u &&
          l2t_get32(g_l2_ddr + (t9 - L2T_MOCK_BASE) + 0x2Cu) == 56u &&
          l2t_get32(g_l2_ddr + (t9 - L2T_MOCK_BASE) + 0x30u) == 104u,
          "R14 table09 is not 56/104/2912");
    CHECK(c->l2.adapt.table_x == 56u && c->l2.adapt.table_y == 104u,
          "R14 gear2 mirror=%u/%u", c->l2.adapt.table_x,
          c->l2.adapt.table_y);
    CHECK(z8p_l2_capture_at(c, Z8P_L2_R_TABLE, 2801u) == 1,
          "R14 56 snapshot");

    /* 4. Gear 2 hold: mean 35 / grad 10 fails the 48 floor, but the drop
     *    to Gear 1 happens only after 300 ms AND the 600 ms cooldown. */
    z8p_l2_ff_publish(c, 35u, 10u, 40u, 2830u);
    (void)z8p_l2_adapt_poll_at(c, 2855u);     /* start the 300 ms timer */
    (void)z8p_l2_adapt_poll_at(c, 3130u);     /* 275 ms: still Gear 2 */
    CHECK(c->l2.adapt_cur_gear == 2u, "R14 Gear 2 dropped before 300 ms");
    (void)z8p_l2_adapt_poll_at(c, 3155u);     /* dwell done, cooldown 355 */
    CHECK(c->l2.adapt_cur_gear == 2u,
          "R14 Gear 2 ignored the 600 ms cooldown");
    (void)z8p_l2_adapt_poll_at(c, 3400u);
    CHECK(c->l2.adapt_cur_gear == 1u, "R14 Gear 2 hold drop=%u",
          c->l2.adapt_cur_gear);
    CHECK(c->l2.adapt_ff_widens == 2u, "R14 hold ff_widens=%u",
          c->l2.adapt_ff_widens);
    CHECK(l2t_get32(g_l2_ddr + (t9 - L2T_MOCK_BASE) + 0x18u) == 3744u &&
          l2t_get32(g_l2_ddr + (t9 - L2T_MOCK_BASE) + 0x1Cu) == 72u,
          "R14 hold table09 is not 72/3744");
    CHECK(z8p_l2_capture_at(c, Z8P_L2_R_TABLE, 3401u) == 1,
          "R14 hold snapshot");

    /* 5. Large defocus (> 1800) -> instant widest 96 at 0 ms, bypassing
     *    the 600 ms cooldown. */
    l2t_w32(0xA037D3B10ull + 0x18u, 2500u);
    CHECK(z8p_l2_adapt_poll_at(c, 3430u) == 1, "R14 defocus widen poll");
    CHECK(c->l2.adapt_cur_gear == 0u, "R14 defocus gear=%u",
          c->l2.adapt_cur_gear);
    CHECK(c->l2.adapt_defocus_widens == 1u, "R14 defocus widens=%u",
          c->l2.adapt_defocus_widens);
    CHECK(l2t_get32(g_l2_ddr + (t9 - L2T_MOCK_BASE) + 0x18u) == 4992u &&
          l2t_get32(g_l2_ddr + (t9 - L2T_MOCK_BASE) + 0x1Cu) == 96u,
          "R14 defocus table09 is not 96/4992");
    CHECK(z8p_l2_capture_at(c, Z8P_L2_R_TABLE, 3421u) == 1,
          "R14 defocus snapshot");

    /* 6. Strict 7-word guard: a corrupted W word rejects the 96 -> 72
     *    transition with ZERO stores and a 1 s block.  After restoring the
     *    signature and the block, the same transition succeeds. */
    l2t_w32(0xA037D3B10ull + 0x18u, 0u);
    l2t_w32(t9 + 0x24u, 2757u);
    z8p_l2_ff_publish(c, 100u, 30u, 40u, 3445u);
    writes_before = c->l2.adapt_writes;
    (void)z8p_l2_adapt_poll_at(c, 3470u);     /* start the 300 ms timer */
    z8p_l2_ff_publish(c, 100u, 30u, 40u, 3760u);
    (void)z8p_l2_adapt_poll_at(c, 3770u);     /* dwell done, cooldown 340 */
    CHECK(c->l2.adapt_cur_gear == 0u,
          "R14 guard ignored the 600 ms cooldown");
    z8p_l2_ff_publish(c, 100u, 30u, 40u, 4020u);
    (void)z8p_l2_adapt_poll_at(c, 4050u);     /* 600 ms -> guard rejects */
    CHECK(c->l2.adapt_guard_fail >= 1u, "R14 guard_fail=%u",
          c->l2.adapt_guard_fail);
    CHECK(c->l2.adapt_writes == writes_before, "R14 guard wrote table (%u)",
          c->l2.adapt_writes);
    CHECK(c->l2.adapt_cur_gear == 0u, "R14 guard changed gear=%u",
          c->l2.adapt_cur_gear);
    CHECK(l2t_get32(g_l2_ddr + (t9 - L2T_MOCK_BASE) + 0x24u) == 2757u,
          "R14 guard corrupted W was rewritten");
    CHECK(c->l2.adapt_guard_block_until == 5050u,
          "R14 guard block=%u", c->l2.adapt_guard_block_until);
    CHECK(z8p_l2_capture_at(c, Z8P_L2_R_TABLE, 4051u) == 1,
          "R14 guard snapshot");

    l2t_w32(t9 + 0x24u, 2756u);
    z8p_l2_ff_publish(c, 100u, 30u, 40u, 5180u);
    CHECK(z8p_l2_adapt_poll_at(c, 5200u) == 1, "R14 post-guard poll");
    CHECK(c->l2.adapt_cur_gear == 1u, "R14 post-guard gear=%u",
          c->l2.adapt_cur_gear);
    CHECK(c->l2.adapt_tightens == 3u, "R14 post-guard tightens=%u",
          c->l2.adapt_tightens);
    CHECK(c->l2.adapt_rb_fail == 0u, "R14 readback fail=%u",
          c->l2.adapt_rb_fail);
    CHECK(c->l2.adapt_writes == writes_before + 5u,
          "R14 post-guard writes=%u", c->l2.adapt_writes);
    CHECK(z8p_l2_capture_at(c, Z8P_L2_R_TABLE, 5201u) == 1,
          "R14 final snapshot");

    /* 7. Build the container and verify the R14 header telemetry. */
    CHECK(z8p_l2_build(c) ==
          Z8P_L2_HEADER + 7u * Z8P_L2_SNAP_BYTES + 4u,
          "R14 build length");
    CHECK(c->l2.count == 7u, "R14 snapshots=%u", c->l2.count);
    CHECK(l2t_get32(base + Z8P_L2_H_AD_CUR) == 1u,
          "R14 header cur=%u", l2t_get32(base + Z8P_L2_H_AD_CUR));
    CHECK(l2t_get32(base + Z8P_L2_H_AD_MAX) == 2u,
          "R14 header max=%u", l2t_get32(base + Z8P_L2_H_AD_MAX));
    CHECK(l2t_get32(base + Z8P_L2_H_AD_TIGHTENS) == 3u,
          "R14 header tightens=%u",
          l2t_get32(base + Z8P_L2_H_AD_TIGHTENS));
    CHECK(l2t_get32(base + Z8P_L2_H_AD_REBOUNDS) == 0u,
          "R14 header rebounds=%u",
          l2t_get32(base + Z8P_L2_H_AD_REBOUNDS));
    CHECK(l2t_get32(base + Z8P_L2_H_AD_DEFOCUS) == 1u,
          "R14 header defocus=%u",
          l2t_get32(base + Z8P_L2_H_AD_DEFOCUS));
    CHECK(l2t_get32(base + Z8P_L2_H_AD_FF_WIDENS) == 2u,
          "R14 header ff_widens=%u",
          l2t_get32(base + Z8P_L2_H_AD_FF_WIDENS));
    CHECK(l2t_get32(base + Z8P_L2_H_AD_GUARD_FAIL) >= 1u,
          "R14 header guard_fail=%u",
          l2t_get32(base + Z8P_L2_H_AD_GUARD_FAIL));
    CHECK(l2t_get32(base + Z8P_L2_H_AD_TABLE_X) == 72u &&
          l2t_get32(base + Z8P_L2_H_AD_TABLE_THR) == 3744u,
          "R14 header table=%u/%u",
          l2t_get32(base + Z8P_L2_H_AD_TABLE_X),
          l2t_get32(base + Z8P_L2_H_AD_TABLE_THR));
    CHECK(l2t_get32(base + Z8P_L2_H_STATIC_FLAGS) == Z8P_L2_SF_EXPECTED,
          "R14 header flags=0x%X",
          l2t_get32(base + Z8P_L2_H_STATIC_FLAGS));

    /* Per-snapshot gear evidence: 72 -> 96 -> 56 -> 72 -> 96 -> 96 -> 72.
     * y1/y2 are the proven stock 104 on ALL three gears. */
    {
        static const uint32_t want_gear[7] = {1u, 0u, 2u, 1u, 0u, 0u, 1u};
        static const uint32_t want_x[7] =
            {72u, 96u, 56u, 72u, 96u, 96u, 72u};
        static const uint32_t want_thr[7] =
            {3744u, 4992u, 2912u, 3744u, 4992u, 4992u, 3744u};
        for (i = 0u; i < 7u; i++) {
            const uint8_t *s = base + Z8P_L2_HEADER +
                               (uint64_t)i * Z8P_L2_SNAP_BYTES;
            CHECK(l2t_get32((uint8_t *)s + Z8P_L2_SA_CUR) == want_gear[i],
                  "R14 snap%u gear=%u", i,
                  l2t_get32((uint8_t *)s + Z8P_L2_SA_CUR));
            CHECK(l2t_get32((uint8_t *)s + Z8P_L2_SA_TABLE_X) == want_x[i],
                  "R14 snap%u table_x=%u", i,
                  l2t_get32((uint8_t *)s + Z8P_L2_SA_TABLE_X));
            CHECK(l2t_get32((uint8_t *)s + Z8P_L2_SA_TABLE_THR) ==
                  want_thr[i], "R14 snap%u table_thr=%u", i,
                  l2t_get32((uint8_t *)s + Z8P_L2_SA_TABLE_THR));
            CHECK(l2t_get32((uint8_t *)s + Z8P_L2_S_TABLE + 0x20u) == 104u &&
                  l2t_get32((uint8_t *)s + Z8P_L2_S_TABLE + 0x30u) == 104u,
                  "R14 snap%u table y=%u/%u", i,
                  l2t_get32((uint8_t *)s + Z8P_L2_S_TABLE + 0x20u),
                  l2t_get32((uint8_t *)s + Z8P_L2_S_TABLE + 0x30u));
        }
        CHECK(l2t_get32(base + Z8P_L2_HEADER +
                        3u * Z8P_L2_SNAP_BYTES + Z8P_L2_SA_REBOUNDS) == 0u,
              "R14 snap3 rebound count is not zero");
        CHECK(l2t_get32(base + Z8P_L2_HEADER +
                        4u * Z8P_L2_SNAP_BYTES + Z8P_L2_SA_DEFOCUS) == 1u,
              "R14 snap4 defocus count");
        CHECK(l2t_get32(base + Z8P_L2_HEADER +
                        5u * Z8P_L2_SNAP_BYTES + Z8P_L2_SA_GUARD_FAIL) >= 1u,
              "R14 snap5 guard_fail count");
    }

    printf("R14 adaptive gears PASS 72->96(300ms+600ms cooldown)"
           "->56(150ms+600ms)->72(300ms+600ms)->96(defocus 0ms), "
           "rebounds=0, snaps=%u writes=%u guard_fail=%u\n",
           c->l2.count, c->l2.adapt_writes, c->l2.adapt_guard_fail);
}

/* ------------------------------------------------------------------ */
/* Phase R7 focused unit tests                                         */
/* ------------------------------------------------------------------ */
/* Exact 300 ms dwell boundaries plus the R14 600 ms gear cooldown. */
static void test_r7_gear_hysteresis(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;

    l2t_setup(1u);
    l2t_w32(0xA037D3B10ull + 0x18u, 0u);
    CHECK(z8p_l2_capture_at(c, Z8P_L2_R_BOOT, 1000u) == 1,
          "R14 hyst BOOT");

    /* Gear 1 -> 2: 150 ms dwell, then the 600 ms cooldown. */
    z8p_l2_ff_publish(c, 100u, 30u, 40u, 1010u);
    (void)z8p_l2_adapt_poll_at(c, 1035u);
    (void)z8p_l2_adapt_poll_at(c, 1285u);
    CHECK(c->l2.adapt_cur_gear == 1u,
          "R14 hyst ignored the 600 ms cooldown");
    CHECK(z8p_l2_adapt_poll_at(c, 1600u) == 1, "R14 hyst gear2 poll");
    CHECK(c->l2.adapt_cur_gear == 2u, "R14 hyst gear2=%u",
          c->l2.adapt_cur_gear);

    /* Gear 2 hold: 275 ms below the 48 floor is not enough. */
    z8p_l2_ff_publish(c, 35u, 10u, 40u, 1620u);
    (void)z8p_l2_adapt_poll_at(c, 1645u);
    (void)z8p_l2_adapt_poll_at(c, 1920u);
    CHECK(c->l2.adapt_cur_gear == 2u, "R14 hyst hold dropped at 275 ms");
    (void)z8p_l2_adapt_poll_at(c, 1945u);
    CHECK(c->l2.adapt_cur_gear == 2u,
          "R14 hyst hold ignored the 600 ms cooldown");
    (void)z8p_l2_adapt_poll_at(c, 2200u);
    CHECK(c->l2.adapt_cur_gear == 1u, "R14 hyst hold drop=%u",
          c->l2.adapt_cur_gear);

    /* Gear 1 -> 0 after 300 ms of dark/plain + 600 ms cooldown. */
    z8p_l2_ff_publish(c, 10u, 2u, 40u, 2220u);
    (void)z8p_l2_adapt_poll_at(c, 2245u);
    (void)z8p_l2_adapt_poll_at(c, 2520u);
    CHECK(c->l2.adapt_cur_gear == 1u, "R14 hyst dark entered at 275 ms");
    (void)z8p_l2_adapt_poll_at(c, 2545u);
    CHECK(c->l2.adapt_cur_gear == 1u,
          "R14 hyst dark ignored the 600 ms cooldown");
    (void)z8p_l2_adapt_poll_at(c, 2800u);
    CHECK(c->l2.adapt_cur_gear == 0u, "R14 hyst dark gear=%u",
          c->l2.adapt_cur_gear);

    /* Gear 0 -> 1 after 300 ms of usable scene + 600 ms cooldown. */
    z8p_l2_ff_publish(c, 100u, 30u, 40u, 2820u);
    (void)z8p_l2_adapt_poll_at(c, 2845u);
    (void)z8p_l2_adapt_poll_at(c, 3120u);
    CHECK(c->l2.adapt_cur_gear == 0u, "R14 hyst left gear0 at 275 ms");
    (void)z8p_l2_adapt_poll_at(c, 3145u);
    CHECK(c->l2.adapt_cur_gear == 0u,
          "R14 hyst leave ignored the 600 ms cooldown");
    (void)z8p_l2_adapt_poll_at(c, 3400u);
    CHECK(c->l2.adapt_cur_gear == 1u, "R14 hyst leave gear0=%u",
          c->l2.adapt_cur_gear);

    CHECK(c->l2.adapt_tightens == 2u && c->l2.adapt_ff_widens == 2u,
          "R14 hyst counters tightens=%u ff_widens=%u",
          c->l2.adapt_tightens, c->l2.adapt_ff_widens);
    printf("R14 300 ms dwell + 600 ms cooldown PASS hold/dark/leave\n");
}

/* ------------------------------------------------------------------ */
/* Phase R14 Change #1: clean indoor/forest Gear-2 floor (64 / 48)      */
/* ------------------------------------------------------------------ */
/* Gear 2 is back to 56 x 104 (threshold 2912), so y1/y2 stay stock 104.
 * Run #23's indoor sample (mean 69 / grad 45) clears the clean 64 floor;
 * mean 50 holds; mean 47 drops after the full 300 ms dwell.  A large
 * |err| > 1800 still bypasses the 600 ms cooldown at 0 ms. */
static void test_r14_gear2_clean_floor(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    const uint64_t t9 = Z8P_L2_TABLE09;

    CHECK(Z8P_L2_GEAR2_X == 56u && Z8P_L2_GEAR2_Y == 104u &&
          Z8P_L2_GEAR2_THR == 2912u && Z8P_L2_GEAR_MIN_MS == 600u &&
          Z8P_L2_G2_ENTER_MEAN == 64u && Z8P_L2_G2_HOLD_MEAN == 48u,
          "R14 Gear2 geometry/floor %u/%u/%u min=%u floor=%u/%u",
          Z8P_L2_GEAR2_X, Z8P_L2_GEAR2_Y, Z8P_L2_GEAR2_THR,
          Z8P_L2_GEAR_MIN_MS, Z8P_L2_G2_ENTER_MEAN,
          Z8P_L2_G2_HOLD_MEAN);
    l2t_setup(1u);
    l2t_w32(0xA037D3B10ull + 0x18u, 0u);
    CHECK(z8p_l2_capture_at(c, Z8P_L2_R_BOOT, 1000u) == 1,
          "R14 clean-floor BOOT");
    CHECK(c->l2.adapt_cur_gear == 1u, "R14 clean-floor initial gear=%u",
          c->l2.adapt_cur_gear);

    /* Run #23 indoor eye crop: 69 >= 64 and 45 >= 14 after 150 ms, then
     * the 600 ms cooldown from the BOOT write releases at t=1600. */
    z8p_l2_ff_publish(c, 69u, 45u, 40u, 1010u);
    (void)z8p_l2_adapt_poll_at(c, 1035u);
    (void)z8p_l2_adapt_poll_at(c, 1185u);
    CHECK(c->l2.adapt_cur_gear == 1u,
          "R14 clean-floor ignored the 600 ms cooldown");
    CHECK(z8p_l2_adapt_poll_at(c, 1600u) == 1, "R14 clean-floor gear2 poll");
    CHECK(c->l2.adapt_cur_gear == 2u &&
          c->l2.adapt.table_x == 56u && c->l2.adapt.table_y == 104u,
          "R14 Run #23 mean=69/grad=45 did not enter Gear 2 (%u %u/%u)",
          c->l2.adapt_cur_gear, c->l2.adapt.table_x, c->l2.adapt.table_y);
    CHECK(l2t_get32(g_l2_ddr + (t9 - L2T_MOCK_BASE) + 0x18u) == 2912u &&
          l2t_get32(g_l2_ddr + (t9 - L2T_MOCK_BASE) + 0x1Cu) == 56u &&
          l2t_get32(g_l2_ddr + (t9 - L2T_MOCK_BASE) + 0x20u) == 104u &&
          l2t_get32(g_l2_ddr + (t9 - L2T_MOCK_BASE) + 0x2Cu) == 56u &&
          l2t_get32(g_l2_ddr + (t9 - L2T_MOCK_BASE) + 0x30u) == 104u,
          "R14 clean-floor table09 is not 56x104/2912");

    /* mean 50: above the clean 48 hold floor -> Gear 2 holds past 300 ms. */
    z8p_l2_ff_publish(c, 50u, 10u, 40u, 1620u);
    (void)z8p_l2_adapt_poll_at(c, 1645u);
    (void)z8p_l2_adapt_poll_at(c, 1920u);
    CHECK(c->l2.adapt_cur_gear == 2u, "R14 mean 50 dropped before 300 ms");
    (void)z8p_l2_adapt_poll_at(c, 1945u);
    CHECK(c->l2.adapt_cur_gear == 2u,
          "R14 mean 50 did not hold Gear 2 (gear=%u)",
          c->l2.adapt_cur_gear);
    CHECK(c->l2.adapt_ff_widens == 0u,
          "R14 mean 50 counted a widen (%u)", c->l2.adapt_ff_widens);

    /* mean 47: below 48 -> Gear 1 after the full 300 ms, never earlier. */
    z8p_l2_ff_publish(c, 47u, 10u, 40u, 1960u);
    (void)z8p_l2_adapt_poll_at(c, 1985u);
    (void)z8p_l2_adapt_poll_at(c, 2260u);
    CHECK(c->l2.adapt_cur_gear == 2u, "R14 mean 47 dropped before 300 ms");
    (void)z8p_l2_adapt_poll_at(c, 2285u);
    CHECK(c->l2.adapt_cur_gear == 1u,
          "R14 mean 47 did not drop to Gear 1 (gear=%u)",
          c->l2.adapt_cur_gear);
    CHECK(l2t_get32(g_l2_ddr + (t9 - L2T_MOCK_BASE) + 0x18u) == 3744u &&
          l2t_get32(g_l2_ddr + (t9 - L2T_MOCK_BASE) + 0x1Cu) == 72u,
          "R14 clean-floor drop table09 is not 72x104/3744");

    /* Urgent |err| > 1800 must bypass the 600 ms cooldown at 0 ms. */
    l2t_w32(0xA037D3B10ull + 0x18u, 2500u);
    CHECK(z8p_l2_adapt_poll_at(c, 2320u) == 1, "R14 urgent widen poll");
    CHECK(c->l2.adapt_cur_gear == 0u,
          "R14 urgent widen did not bypass the cooldown (gear=%u)",
          c->l2.adapt_cur_gear);
    CHECK(c->l2.adapt_defocus_widens == 1u,
          "R14 urgent widen counter=%u", c->l2.adapt_defocus_widens);
    CHECK(l2t_get32(g_l2_ddr + (t9 - L2T_MOCK_BASE) + 0x18u) == 4992u &&
          l2t_get32(g_l2_ddr + (t9 - L2T_MOCK_BASE) + 0x1Cu) == 96u,
          "R14 urgent table09 is not 96x104/4992");
    printf("R14 clean Gear-2 floor PASS 64/48, 56x104/2912, "
           "enter 69/45, hold 50, drop 47, urgent 2500 -> Gear 0 at 0 ms\n");
}


static void r7_sampler_frames(void)
{
    uint32_t i;
    alloc_frames();
    g_span_lo = 0u;
    g_span_hi = 0u;
    for (i = 0u; i < 4u; i++) {
        span_cover(g_y[i], 1024u * 680u);
        span_cover(g_uv[i], 1024u * 340u);
    }
}

static void test_r7_liveview_sampler(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    uint8_t *base;
    uint64_t pub;
    uint32_t frames, misc, now, i;

    l2t_setup(1u);
    r7_sampler_frames();
    setup_chain();
    for (i = 0u; i < 4u; i++) fill_frame_neutral(i);
    base = g_l2_file;
    CHECK(c->l2.ready == 1u && c->l2.buf_ptr != 0ull,
          "R7 LV L2 image not attached");
    {
        z8p_chain_t ch;
        CHECK(z8p_crop_full_chain(&ch) == 0,
              "R7 LV chain setup failed status=0x%X w=%u h=%u stride=%u",
              ch.status, ch.src_w, ch.src_h, ch.src_stride);
    }

    /* 1. No eye sample: the full-frame 12x16 grid publishes (16, 0). */
    z8p_af_publish_liveview_quality(c);
    CHECK(l2t_get32(base + Z8P_L2_H_LV_FRAMES) == 1u,
          "R7 LV frames=%u", l2t_get32(base + Z8P_L2_H_LV_FRAMES));
    pub = __atomic_load_n(&c->l2.ff_pub, __ATOMIC_ACQUIRE);
    CHECK((pub & 0xFFu) == 16u && ((pub >> 8) & 0xFFu) == 0u,
          "R7 LV mean/grad=%u/%u", (uint32_t)(pub & 0xFFu),
          (uint32_t)((pub >> 8) & 0xFFu));
    CHECK(z8p_l2_ff_source(c) == Z8P_L2_FF_SRC_FULL,
          "R7 LV source=%u", z8p_l2_ff_source(c));

    /* 2. A fresh Bird eye crop (< 450 ms, R14: was 200) keeps priority. */
    now = (uint32_t)(z8p_test_cv / 1000000ull);
    z8p_l2_ff_publish(c, 120u, 30u, 500u, now);
    z8p_test_cv += 449000000ull;
    z8p_af_publish_liveview_quality(c);
    misc = l2t_get32(base + Z8P_L2_H_LV_MISC);
    CHECK((misc & 0xFFFFu) == 1u, "R7 LV eye skip=%u", misc & 0xFFFFu);
    CHECK(l2t_get32(base + Z8P_L2_H_LV_FRAMES) == 1u,
          "R7 LV sampled over a fresh eye crop");
    pub = __atomic_load_n(&c->l2.ff_pub, __ATOMIC_ACQUIRE);
    CHECK(z8p_l2_ff_source(c) == Z8P_L2_FF_SRC_EYE &&
          (pub & 0xFFu) == 120u,
          "R7 LV eye priority lost source=%u mean=%u",
          z8p_l2_ff_source(c), (uint32_t)(pub & 0xFFu));

    /* 3. At exactly 450 ms (R14 gate) the eye sample is stale: sample the
     *    full frame and publish the FULL source (Gear 2 is then capped at
     *    Gear 1). */
    z8p_test_cv += 1000000ull;
    z8p_af_publish_liveview_quality(c);
    CHECK(l2t_get32(base + Z8P_L2_H_LV_FRAMES) == 2u,
          "R7 LV full-frame after 450 ms frames=%u",
          l2t_get32(base + Z8P_L2_H_LV_FRAMES));
    CHECK(z8p_l2_ff_source(c) == Z8P_L2_FF_SRC_FULL,
          "R7 LV 450 ms source=%u", z8p_l2_ff_source(c));

    /* 4. Hook #6 accepts mode 1 and mode 2 only. */
    frames = l2t_get32(base + Z8P_L2_H_LV_FRAMES);
    z8p_b2_cand_tap(NULL, 0u, 0u, NULL, NULL);
    CHECK(l2t_get32(base + Z8P_L2_H_LV_FRAMES) == frames,
          "R7 LV mode 0 sampled");
    z8p_b2_cand_tap(NULL, 0u, 3u, NULL, NULL);
    CHECK(l2t_get32(base + Z8P_L2_H_LV_FRAMES) == frames,
          "R7 LV mode 3 sampled");
    z8p_b2_cand_tap(NULL, 0u, 1u, NULL, NULL);
    CHECK(l2t_get32(base + Z8P_L2_H_LV_FRAMES) == frames + 1u,
          "R7 LV mode 1 not sampled");
    z8p_b2_cand_tap(NULL, 0u, 2u, NULL, NULL);
    CHECK(l2t_get32(base + Z8P_L2_H_LV_FRAMES) == frames + 2u,
          "R7 LV mode 2 not sampled");
    CHECK(c->b2p.cand_calls == 1u, "R7 LV cand_calls=%u",
          (unsigned)c->b2p.cand_calls);

    /* 5. Chain resolve failure increments the failure counter and never
     *    publishes a fabricated (0,0). */
    frames = l2t_get32(base + Z8P_L2_H_LV_FRAMES);
    misc = l2t_get32(base + Z8P_L2_H_LV_MISC);
    pub = __atomic_load_n(&c->l2.ff_pub, __ATOMIC_ACQUIRE);
    memset(z8p_test_ctx, 0, sizeof(z8p_test_ctx));
    z8p_af_publish_liveview_quality(c);
    CHECK(l2t_get32(base + Z8P_L2_H_LV_FRAMES) == frames,
          "R7 LV failure published a frame");
    CHECK(((l2t_get32(base + Z8P_L2_H_LV_MISC) >> 16) & 0xFFFFu) ==
          (((misc >> 16) + 1u) & 0xFFFFu),
          "R7 LV failure counter=0x%X",
          l2t_get32(base + Z8P_L2_H_LV_MISC));
    CHECK(__atomic_load_n(&c->l2.ff_pub, __ATOMIC_ACQUIRE) == pub,
          "R7 LV failure overwrote ff_pub with (0,0)");

    printf("R7 LiveView sampler PASS full-frame 12x16, eye<450ms priority, "
           "mode 1/2 gate, chain failure never publishes (0,0)\n");
}


/* Phase R11: shared 56x72 eye/head sampler publishes EYE (Gear 2). */
static void test_r11_eye56_sampler(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    uint64_t pub;
    uint32_t i, x, row;

    l2t_setup(1u);
    alloc_frames();
    setup_chain();
    for (i = 0u; i < 4u; i++) {
        for (row = 0u; row < 680u; row++) {
            for (x = 0u; x < 1024u; x++) {
                g_y[i][(uint64_t)row * 1024u + x] =
                    (x >= 376u && x < 432u) ? (uint8_t)(x - 304u) : 100u;
            }
        }
        memset(g_uv[i], 128, 1024u * 340u);
    }
    c->l2.ff_updates = 0u;
    c->l2.ff_src = Z8P_L2_FF_SRC_FULL;
    c->l2.ff_gear = 1u;
    c->l2.ff_pub = 0ull;

    CHECK(z8p_af_sample_eye_56x72(c, 404u, 205u) == 1,
          "R11 eye56 sampler rejected a valid chain");
    pub = __atomic_load_n(&c->l2.ff_pub, __ATOMIC_ACQUIRE);
    CHECK((pub & 0xFFu) == 100u && ((pub >> 8) & 0xFFu) == 2u,
          "R11 eye56 mean/grad=%u/%u",
          (uint32_t)(pub & 0xFFu), (uint32_t)((pub >> 8) & 0xFFu));
    CHECK(z8p_l2_ff_source(c) == Z8P_L2_FF_SRC_EYE &&
          c->l2.ff_gear == 2u && c->l2.ff_updates == 1u,
          "R11 eye56 source=%u cap=%u updates=%u",
          z8p_l2_ff_source(c), c->l2.ff_gear, c->l2.ff_updates);

    /* Bottom-right clamp: x0 = 968, y0 = 608, still inside 1024x680. */
    CHECK(z8p_af_sample_eye_56x72(c, 5000u, 5000u) == 1,
          "R11 eye56 clamp sample failed");
    CHECK(c->l2.ff_updates == 2u, "R11 eye56 clamp updates=%u",
          c->l2.ff_updates);

    /* No chain: never publish a fabricated (0,0). */
    memset(z8p_test_ctx, 0, sizeof(z8p_test_ctx));
    pub = __atomic_load_n(&c->l2.ff_pub, __ATOMIC_ACQUIRE);
    CHECK(z8p_af_sample_eye_56x72(c, 404u, 205u) == 0,
          "R11 eye56 sampled a missing chain");
    CHECK(__atomic_load_n(&c->l2.ff_pub, __ATOMIC_ACQUIRE) == pub,
          "R11 eye56 overwrote ff_pub on chain failure");

    printf("R11 56x72 eye/head sampler PASS mean/grad 100/2, EYE cap=2, "
           "clamp + chain-failure fail-safe\n");
}

/* ------------------------------------------------------------------ */
/* Phase R5: adaptive AF-box gear colour state machine                 */
/* ------------------------------------------------------------------ */
static void l2t_set_gear_x(uint32_t gear)
{
    const uint64_t t9 = Z8P_L2_TABLE09;
    l2t_w32(t9 + 0x18u, z8p_l2_gear_thr(gear));
    l2t_w32(t9 + 0x1Cu, z8p_l2_gear_x(gear));
    l2t_w32(t9 + 0x20u, z8p_l2_gear_y(gear));
    l2t_w32(t9 + 0x2Cu, z8p_l2_gear_x(gear));
    l2t_w32(t9 + 0x30u, z8p_l2_gear_y(gear));
}

/* ------------------------------------------------------------------ */
/* Phase R6: cand26 high DDR aperture 0xE00000000..0xF00000000         */
/* ------------------------------------------------------------------ */
/* Run #17 (real camera) recorded the 26-slot candidate array pointer as
 * 0xE1A991A00; the stock continuation at 0x410F5C3C walks 26 slots of 0x50
 * from it and completed, so the aperture is mapped.  The shipped cand tap
 * also guards ctx = cand26 - 0x8be0, whose +0x1b28 window the old 0xA..0xB
 * predicate rejected.  Both windows must behave identically otherwise. */
static void test_r6_cand26_high_window(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;

    memset(c, 0, sizeof(*c));
    c->magic = 0x5A385035u;
    CHECK(z8p_b2_ptr_ok(c, 0xE1A991A00ull, 0x830u) == 1,
          "R6 AF suite: Run #17 cand26 0xE1A991A00 rejected");
    CHECK(z8p_b2_ptr_ok(c, 0xE1A991A00ull - 0x8BE0ull + 0x1B28ull, 0x810u) == 1,
          "R6 AF suite: cand26-0x8be0 ctx + 0x1b28 rejected");
    CHECK(z8p_b2_ptr_ok(c, 0xE00000000ull, 4u) == 1,
          "R6 AF suite: 0xE00000000 low bound rejected");
    CHECK(z8p_b2_ptr_ok(c, 0xF00000000ull, 4u) == 0,
          "R6 AF suite: 0xF00000000 exclusive high bound accepted");
    CHECK(z8p_b2_ptr_ok(c, 0xE1A991A02ull, 4u) == 0,
          "R6 AF suite: unaligned 0xE pointer accepted");
    CHECK(z8p_b2_ptr_ok(c, 0xEFFFFFFFCull, 8u) == 0,
          "R6 AF suite: ptr > end - len accepted in the 0xE window");
    CHECK(z8p_b2_ptr_ok(c, 0xA00000000ull, 4u) == 1 &&
          z8p_b2_ptr_ok(c, 0xB00000000ull, 4u) == 0,
          "R6 AF suite: 0xA window regression");
    printf("R6 AF ptr window PASS 0xE1A991A00 accepted, 0xA unchanged\n");
}

static void test_r5_theme_color_state(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;

    l2t_setup(1u);
    CHECK(z8p_l2_table09_apply(c) == 1, "R5 color table09 apply");
    CHECK(c->l2.table09_patched == 1u, "R5 color table09 patched");
    CHECK(c->r5_theme.af_color_rgba == Z8P_R5_AF_COLOR_STOCK,
          "R5 color not stock after attach");
    /* Phase R15: the old 500 ms af_color_rgba hysteresis is retired.  The
     * pure mapping helper is retained for compatibility; the live flag
     * honours only the RAW D[2] byte + table09 + patched gate (0-ms). */
    CHECK(z8p_r5_color_for_table_x(56u) == Z8P_R5_AF_COLOR_CYAN,
          "R5 color 56 mapping");
    CHECK(z8p_r5_color_for_table_x(72u) == Z8P_R5_AF_COLOR_STOCK,
          "R5 color 72 mapping");
    CHECK(z8p_r5_color_for_table_x(96u) == Z8P_R5_AF_COLOR_PINK,
          "R5 color 96 mapping");
    CHECK(z8p_r5_color_for_table_x(0u) == Z8P_R5_AF_COLOR_STOCK,
          "R5 color unknown mapping");

    l2t_set_gear_x(2u);
    z8p_r5_theme_step_at(c, 9u, 1u, 1000u);
    CHECK(c->r5_theme.af_live == 1u, "R5 af_live gear2 not set");
    CHECK(c->r5_theme.af_color_rgba == Z8P_R5_AF_COLOR_STOCK,
          "R15 af_color_rgba not stock (retired)");
    /* 0-ms release: the very next idle tick clears af_live. */
    z8p_r5_theme_step_at(c, 9u, 0u, 1001u);
    CHECK(c->r5_theme.af_live == 0u, "R15 af_live not 0-ms released");
    /* Only table_idx 9 and a patched table may set it. */
    z8p_r5_theme_step_at(c, 8u, 1u, 1002u);
    CHECK(c->r5_theme.af_live == 0u, "R5 af_live non-table09");
    z8p_r5_theme_step_at(c, 9u, 1u, 1003u);
    CHECK(c->r5_theme.af_live == 1u, "R5 af_live table09");
    c->l2.table09_patched = 0u;
    z8p_r5_theme_step_at(c, 9u, 1u, 1004u);
    CHECK(c->r5_theme.af_live == 0u, "R5 af_live unpatched");
    c->l2.table09_patched = 1u;

    /* Integration through the 25 ms adapt poll: the SAME gate holds. */
    l2t_setup(1u);
    CHECK(z8p_l2_table09_apply(c) == 1, "R5 adapt table09 apply");
    c->l2.r_table_idx = 9u;
    l2t_set_gear_x(2u);
    l2t_w8(Z8P_L2_D2 + 0x44u, 1u);
    (void)z8p_l2_adapt_poll_at(c, 2025u);
    CHECK(c->r5_theme.af_live == 1u, "R5 adapt active af_live");
    l2t_w8(Z8P_L2_D2 + 0x44u, 0u);
    (void)z8p_l2_adapt_poll_at(c, 2050u);
    CHECK(c->r5_theme.af_live == 0u, "R5 adapt 25 ms release af_live");
    CHECK(c->r5_theme.af_color_rgba == Z8P_R5_AF_COLOR_STOCK,
          "R15 adapt color retired");
    printf("R15 adaptive AF live-flag PASS 0-ms release, table09 gate, "
           "af_color retired\n");
}


/* ------------------------------------------------------------------ */
/* Phase R3 / R7: mandatory GEAR snapshots and the A3-alone 6 s limit   */
/* ------------------------------------------------------------------ */
static void r3_adapt_steps(z8p_control_t *c, uint32_t n)
{
    uint32_t i;
    for (i = 0u; i < n; i++) {
        l2t_advance_ms(25u);
        (void)z8p_l2_adapt_poll(c);
    }
}

static void test_l2_r3_gear_capture(const char *parser, const char *python)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    uint8_t *base = g_l2_file;
    uint64_t t[4];
    uint32_t gear[4];
    uint32_t i;
    char path[2048], json[2048], cmd[8192];
    FILE *f;
    char *text;
    long n;

    l2t_setup(1u);
    l2t_w32(0xA037D3B10ull + 0x18u, 0u);
    CHECK(z8p_l2_poll(c) == 1, "R3 gear BOOT capture");
    CHECK(c->l2.count == 1u, "R3 gear count after BOOT=%u", c->l2.count);
    CHECK((l2t_get32(base + Z8P_L2_HEADER + Z8P_L2_S_REASON) &
           Z8P_L2_R_BOOT) != 0u, "R3 gear BOOT reason");

    /* 72 -> 56: fresh bright Bird eye crop.  R7 needs the 150 ms Gear-2
     * dwell AND the R14 600 ms gear cooldown; the first 25 ms poll starts
     * the timer at 2025 ms, so the earliest legal transition is 2600 ms. */
    z8p_l2_ff_publish(c, 100u, 30u, 40u, 2010u);
    r3_adapt_steps(c, 24u);                    /* 2000 -> 2600 ms */
    CHECK(c->l2.adapt_cur_gear == 2u, "R3 gear after dwell+cooldown=%u",
          c->l2.adapt_cur_gear);
    l2t_advance_ms(260u);                      /* 2860 ms */
    CHECK(z8p_l2_poll(c) == 1, "R3 56 GEAR capture");
    CHECK(c->l2.count == 2u, "R3 gear count after 56=%u", c->l2.count);

    /* 56 -> 72: Gear 2 hold fails (mean 35 < 48) for a full 300 ms and the
     * 600 ms cooldown from 2600 must also expire (earliest 3260 ms). */
    z8p_l2_ff_publish(c, 35u, 10u, 40u, 2870u);
    r3_adapt_steps(c, 16u);                    /* 2860 -> 3260 ms */
    CHECK(c->l2.adapt_cur_gear == 1u, "R3 gear after hold drop=%u",
          c->l2.adapt_cur_gear);
    CHECK(c->l2.adapt_ff_widens == 1u, "R3 ff_widens=%u",
          c->l2.adapt_ff_widens);
    l2t_advance_ms(260u);                      /* 3520 ms */
    CHECK(z8p_l2_poll(c) == 1, "R3 72 GEAR capture");
    CHECK(c->l2.count == 3u, "R3 gear count after 72=%u", c->l2.count);

    /* 72 -> 96: large defocus is an instant widen (bypasses spacing). */
    l2t_w32(0xA037D3B10ull + 0x18u, 2500u);
    r3_adapt_steps(c, 1u);                     /* 3545 ms */
    CHECK(c->l2.adapt_cur_gear == 0u, "R3 gear after defocus=%u",
          c->l2.adapt_cur_gear);
    CHECK(c->l2.adapt_defocus_widens == 1u, "R3 defocus widens=%u",
          c->l2.adapt_defocus_widens);
    l2t_advance_ms(260u);                      /* 3805 ms */
    CHECK(z8p_l2_poll(c) == 1, "R3 96 GEAR capture");
    CHECK(c->l2.count == 4u, "R3 gear count after 96=%u", c->l2.count);

    for (i = 0u; i < 4u; i++) {
        const uint8_t *s = base + Z8P_L2_HEADER +
                           (uint64_t)i * Z8P_L2_SNAP_BYTES;
        t[i] = l2t_get64(s + Z8P_L2_S_CNTVCT);
        gear[i] = l2t_get32((uint8_t *)s + Z8P_L2_SA_CUR);
    }
    CHECK(gear[0] == 1u && gear[1] == 2u && gear[2] == 1u && gear[3] == 0u,
          "R3 gear snapshots=%u/%u/%u/%u", gear[0], gear[1], gear[2], gear[3]);
    for (i = 1u; i < 4u; i++) {
        uint32_t reason = l2t_get32(base + Z8P_L2_HEADER +
                                    (uint64_t)i * Z8P_L2_SNAP_BYTES +
                                    Z8P_L2_S_REASON);
        CHECK((reason & Z8P_L2_R_GEAR) != 0u, "R3 snap%u reason=0x%X lacks GEAR",
              i, reason);
        CHECK(t[i] >= t[i - 1u] &&
              t[i] - t[i - 1u] >= (uint64_t)Z8P_L2_GEAR_GAP_MS * 1000000ull,
              "R3 GEAR spacing %u->%u = %llu ticks", i - 1u, i,
              (unsigned long long)(t[i] - t[i - 1u]));
        CHECK(l2t_get32(base + Z8P_L2_HEADER +
                        (uint64_t)i * Z8P_L2_SNAP_BYTES +
                        Z8P_L2_SA_TABLE_X) ==
                  (gear[i] == 0u ? 96u : (gear[i] == 1u ? 72u : 56u)),
              "R3 snap%u table_x=%u", i,
              l2t_get32(base + Z8P_L2_HEADER +
                        (uint64_t)i * Z8P_L2_SNAP_BYTES +
                        Z8P_L2_SA_TABLE_X));
    }

    CHECK(z8p_l2_write(c) == 1, "R3 gear L2 write");
    snprintf(path, sizeof(path), "%s/Z8BR_L2AF.BIN", g_outdir);
    snprintf(json, sizeof(json), "%s/l2_r3_gear_parse.json", g_outdir);
    snprintf(cmd, sizeof(cmd), "%s %s %s --json \"%s\" --quiet --strict",
             python, parser, path, json);
    CHECK(system(cmd) == 0, "R3 gear parser failed: %s", cmd);
    f = fopen(json, "rb");
    CHECK(f != NULL, "R3 gear parser JSON missing");
    if (f != NULL) {
        fseek(f, 0, SEEK_END);
        n = ftell(f);
        rewind(f);
        text = (char *)malloc((size_t)n + 1u);
        if (text != NULL && fread(text, 1, (size_t)n, f) == (size_t)n) {
            text[n] = 0;
            CHECK(strstr(text, "\"ADAPTIVE_GEAR_CHANGE\"") != NULL,
                  "parser did not decode the GEAR reason");
            CHECK(strstr(text, "\"gear_change\": true") != NULL,
                  "parser did not set gear_change");
            CHECK(strstr(text, "\"verdict\": \"PASS\"") != NULL,
                  "parser verdict is not PASS");
            free(text);
        } else {
            CHECK(0, "R3 gear parser JSON read failed");
            free(text);
        }
        fclose(f);
    }
    printf("R3 GEAR capture PASS 72->56(150+250ms)->72(300ms)->96(defocus), "
           "spacing >=250 ms, parser decoded GEAR\n");
}

static void test_l2_r3_a3_rate_limit(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    uint8_t *base = g_l2_file;
    uint64_t t1, t2;
    uint32_t i, reason;

    l2t_setup(1u);
    l2t_w32(0xA037D3B10ull + 0x18u, 0u);
    CHECK(z8p_l2_poll(c) == 1, "R3 A3 BOOT capture");
    CHECK(c->l2.count == 1u, "R3 A3 count after BOOT=%u", c->l2.count);

    /* First A3-only transition: captured after the generic 1 s gap. */
    l2t_w32(0xA037D3B10ull + 0x84u, 3u);
    l2t_advance_ms(1100u);
    CHECK(z8p_l2_poll(c) == 1, "R3 first A3 capture");
    CHECK(c->l2.count == 2u, "R3 A3 count=%u", c->l2.count);

    /* Second A3-only transition 1.1 s later: the 6 s rate limit drops it. */
    l2t_w32(0xA037D3B10ull + 0x84u, 4u);
    l2t_advance_ms(1100u);
    CHECK(z8p_l2_poll(c) == 0, "R3 A3 6 s limit ignored");
    CHECK(c->l2.count == 2u, "R3 A3 captured inside the 6 s window (%u)",
          c->l2.count);

    /* After 6.1 s from the first A3 capture it is accepted. */
    l2t_advance_ms(5000u);
    CHECK(z8p_l2_poll(c) == 1, "R3 A3 post-limit capture");
    CHECK(c->l2.count == 3u, "R3 A3 count after limit=%u", c->l2.count);

    for (i = 0u; i < 3u; i++) {
        const uint8_t *s = base + Z8P_L2_HEADER +
                           (uint64_t)i * Z8P_L2_SNAP_BYTES;
        reason = l2t_get32((uint8_t *)s + Z8P_L2_S_REASON);
        if (i == 0u) {
            CHECK((reason & Z8P_L2_R_BOOT) != 0u, "R3 A3 snap0 reason=0x%X",
                  reason);
        } else {
            CHECK((reason & Z8P_L2_R_A3) != 0u, "R3 A3 snap%u reason=0x%X",
                  i, reason);
        }
    }
    t1 = l2t_get64(base + Z8P_L2_HEADER + Z8P_L2_SNAP_BYTES +
                   Z8P_L2_S_CNTVCT);
    t2 = l2t_get64(base + Z8P_L2_HEADER + 2u * Z8P_L2_SNAP_BYTES +
                   Z8P_L2_S_CNTVCT);
    CHECK(t2 >= t1 && t2 - t1 >= (uint64_t)Z8P_L2_A3_GAP_MS * 1000000ull,
          "R3 A3 spacing=%llu ticks", (unsigned long long)(t2 - t1));

    /* A3 riding with a real deadband transition is still captured at the
     * 1 s generic spacing even inside the A3-alone 6 s window. */
    l2t_w32(0xA037D3B10ull + 0x84u, 5u);
    l2t_w16(0xA03760004ull + 0x2A4u + 0xC4u, 101u);
    l2t_advance_ms(1100u);
    CHECK(z8p_l2_poll(c) == 1, "R3 A3+deadband capture");
    CHECK(c->l2.count == 4u, "R3 A3+deadband count=%u", c->l2.count);
    reason = l2t_get32(base + Z8P_L2_HEADER + 3u * Z8P_L2_SNAP_BYTES +
                       Z8P_L2_S_REASON);
    CHECK((reason & Z8P_L2_R_A3) != 0u &&
          (reason & Z8P_L2_R_DEADBAND) != 0u,
          "R3 A3+deadband reason=0x%X", reason);
    printf("R3 A3-alone 6 s limit PASS first=%llums second=%llums, "
           "riding transition captured\n",
           (unsigned long long)(t1 / 1000000ull),
           (unsigned long long)(t2 / 1000000ull));
}


/* Host mirror of the 3-instruction register-only trampoline.  The real
 * trampoline is disassembled and executed in QEMU Part B; this proves the
 * arithmetic and the exact Run #11 scaled values. */
static void test_deadband_math(void)
{
    uint32_t stock = Z8P_L2_DEADBAND_STOCK_16X(86u);
    uint32_t gentle = Z8P_L2_DEADBAND_12X(86u);
    uint32_t stock_scaled = Z8P_L2_DEADBAND_SCALED(stock, 288u, 188u);
    uint32_t gentle_scaled = Z8P_L2_DEADBAND_SCALED(gentle, 288u, 188u);

    CHECK(stock == 1376u, "deadband stock 86*16=%u", stock);
    CHECK(gentle == 1032u, "deadband 12x 86*12=%u", gentle);
    CHECK(stock_scaled == 898u, "deadband stock scaled=%u", stock_scaled);
    CHECK(gentle_scaled == 673u, "deadband 12x scaled=%u", gentle_scaled);
    CHECK(gentle == Z8P_L2_DEADBAND_12X(86u) &&
          gentle * 4u == stock * 3u,
          "deadband 12x is not exactly -25%%");
    CHECK(Z8P_L2_DEADBAND_12X(0u) == 0u &&
          Z8P_L2_DEADBAND_12X(0xFFFFu) == 12u * 0xFFFFu,
          "deadband 12x boundary");
    printf("L2 deadband 12x math PASS 86*12=%u (stock %u), "
           "scaled %u (stock %u)\n", gentle, stock,
           gentle_scaled, stock_scaled);
}

/* 60 s simulated bird-AF session:
 *   - periodic tracking fills exactly six reserved slots at 6/12/18/24/30/36 s;
 *   - then nine real state transitions (a3 full u32, table_idx, C4/C6/D0
 *     deadband, D[0] mode) fill the ten reserved high-priority slots;
 *   - SD writes happen at counts 2/5/9/13/16, never more;
 *   - a further transition at 58 s cannot exceed the hard 16-slot cap. */
static void test_l2_60s_reserved_slots(const char *parser, const char *python)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    const uint64_t a = 0xA037602A8ull;
    const uint64_t d0 = 0xA03757080ull;
    const uint64_t rec = 0xA037513B0ull;
    static const uint32_t want_counts[Z8P_L2_MAX_WRITES] =
        {2u, 5u, 9u, 13u, 16u};
    uint32_t wr = 0u, sec, i, mask = 0u;
    uint32_t got_counts[Z8P_L2_MAX_WRITES] = {0u, 0u, 0u, 0u, 0u};
    uint32_t got_lens[Z8P_L2_MAX_WRITES] = {0u, 0u, 0u, 0u, 0u};
    char file[1024], json[1024], cmd[4096];
    FILE *f;
    long n;
    uint8_t *js;

    l2t_setup(1u);
    CHECK(z8p_l2_poll(c) == 1, "L2 60s boot");
    for (sec = 1u; sec <= 60u; sec++) {
        l2t_advance_ms(1000u);
        if (sec >= 40u && sec <= 56u && ((sec - 40u) % 2u) == 0u) {
            switch (((sec - 40u) / 2u) % 5u) {
            case 0u: l2t_w32(0xA037D3B10ull + 0x84u, 0x100u + sec); break;
            case 1u: l2t_w32(rec + 0x1FCu, 40u + sec); break;
            case 2u: l2t_w16(a + 0xC4u, (uint16_t)(100u + sec)); break;
            case 3u: l2t_w32(d0 + 0x04u, 5u + sec); break;
            case 4u: l2t_w16(a + 0xD0u, (uint16_t)(50u + sec)); break;
            default: break;
            }
        }
        if (sec == 58u) {
            /* Slots are already full at 16: this transition must be dropped. */
            l2t_w32(0xA037D3B10ull + 0x84u, 0x700u);
        }
        (void)z8p_l2_poll(c);
        if (c->l2.writes != wr) {
            CHECK(wr < Z8P_L2_MAX_WRITES, "L2 60s extra write #%u",
                  c->l2.writes);
            if (wr < Z8P_L2_MAX_WRITES) {
                got_counts[wr] = c->l2.count;
                got_lens[wr] = l2t_file_bytes();
            }
            wr = c->l2.writes;
        }
    }
    CHECK(c->l2.count == Z8P_L2_MAX_SNAPS,
          "L2 60s count=%u", c->l2.count);
    CHECK(c->l2.periodic_count == Z8P_L2_PERIODIC_MAX,
          "L2 60s periodic_count=%u", c->l2.periodic_count);
    CHECK(c->l2.writes == Z8P_L2_MAX_WRITES,
          "L2 60s writes=%u", c->l2.writes);
    for (i = 0u; i < Z8P_L2_MAX_WRITES; i++) {
        CHECK(got_counts[i] == want_counts[i],
              "L2 60s write#%u count=%u expected=%u", i + 1u,
              got_counts[i], want_counts[i]);
        CHECK(got_lens[i] == Z8P_L2_HEADER +
                             got_counts[i] * Z8P_L2_SNAP_BYTES + 4u,
              "L2 60s write#%u len=%u", i + 1u, got_lens[i]);
    }
    /* Snapshot 0 is BOOT, 1..6 are the six periodic timers, 7..15 are the
     * nine reserved high-priority transitions. */
    for (i = 1u; i <= 6u; i++) {
        uint32_t r = l2t_get32(g_l2_file + Z8P_L2_HEADER +
                               i * Z8P_L2_SNAP_BYTES + Z8P_L2_S_REASON);
        uint64_t cv = l2t_get64(g_l2_file + Z8P_L2_HEADER +
                                i * Z8P_L2_SNAP_BYTES + Z8P_L2_S_CNTVCT);
        uint64_t prev = l2t_get64(g_l2_file + Z8P_L2_HEADER +
                                  (i - 1u) * Z8P_L2_SNAP_BYTES +
                                  Z8P_L2_S_CNTVCT);
        CHECK((r & Z8P_L2_R_PERIODIC) != 0u &&
              (r & Z8P_L2_R_HIGH) == 0u,
              "L2 60s snapshot[%u] reason=0x%X not pure periodic", i, r);
        CHECK(cv >= prev && cv - prev >= 6000000000ull,
              "L2 60s periodic gap[%u]=%llu", i,
              (unsigned long long)(cv - prev));
    }
    for (i = 7u; i < Z8P_L2_MAX_SNAPS; i++) {
        uint32_t r = l2t_get32(g_l2_file + Z8P_L2_HEADER +
                               i * Z8P_L2_SNAP_BYTES + Z8P_L2_S_REASON);
        uint64_t cv = l2t_get64(g_l2_file + Z8P_L2_HEADER +
                                i * Z8P_L2_SNAP_BYTES + Z8P_L2_S_CNTVCT);
        uint64_t prev = l2t_get64(g_l2_file + Z8P_L2_HEADER +
                                  (i - 1u) * Z8P_L2_SNAP_BYTES +
                                  Z8P_L2_S_CNTVCT);
        CHECK((r & Z8P_L2_R_HIGH) != 0u && (r & Z8P_L2_R_PERIODIC) == 0u,
              "L2 60s snapshot[%u] reason=0x%X not high-priority", i, r);
        CHECK(cv >= prev && cv - prev >= 1000000000ull,
              "L2 60s high gap[%u]=%llu", i,
              (unsigned long long)(cv - prev));
        mask |= r;
    }
    CHECK((mask & (Z8P_L2_R_A3 | Z8P_L2_R_TABLE | Z8P_L2_R_DEADBAND |
                   Z8P_L2_R_AF_AREA)) ==
          (Z8P_L2_R_A3 | Z8P_L2_R_TABLE | Z8P_L2_R_DEADBAND |
           Z8P_L2_R_AF_AREA),
          "L2 60s reserved slots missed a transition mask=0x%X", mask);
    CHECK(l2t_get32(g_l2_file + Z8P_L2_H_COUNT) == 16u &&
          l2t_get32(g_l2_file + Z8P_L2_H_STATIC_FLAGS) ==
          Z8P_L2_SF_EXPECTED,
          "L2 60s final header count/flags wrong");
    CHECK(l2t_get32(g_l2_file + Z8P_L2_HEADER +
                    (Z8P_L2_MAX_SNAPS - 1u) * Z8P_L2_SNAP_BYTES +
                    Z8P_L2_S_TABLE + 0x18u) == 3744u,
          "L2 60s final table09 not patched");

    snprintf(file, sizeof(file), "%s/Z8BR_L2AF.BIN", g_outdir);
    snprintf(json, sizeof(json), "%s/l2af_parse60.json", g_outdir);
    snprintf(cmd, sizeof(cmd), "%s %s %s --json \"%s\" --quiet --strict",
             python, parser, file, json);
    CHECK(system(cmd) == 0, "L2 60s parser rc");
    f = fopen(json, "rb");
    CHECK(f != NULL, "missing %s", json);
    if (f == NULL) return;
    fseek(f, 0, SEEK_END);
    n = ftell(f);
    rewind(f);
    js = (uint8_t *)malloc((size_t)n + 1u);
    if (js == NULL || fread(js, 1, (size_t)n, f) != (size_t)n) {
        fprintf(stderr, "read %s\n", json);
        exit(2);
    }
    fclose(f);
    js[n] = 0;
    CHECK(strstr((char *)js, "\"verdict\": \"PASS\"") != NULL,
          "L2 60s parser verdict");
    CHECK(strstr((char *)js, "\"count\": 16") != NULL,
          "L2 60s parser count");
    CHECK(strstr((char *)js, "\"periodic_snapshots\": 6") != NULL,
          "L2 60s parser periodic_snapshots");
    free(js);
    printf("L2 60 s reserved-slot PASS periodic=6 high=9 count=16 "
           "writes=2/5/9/13/16\n");
}

static void test_af6b_write2_gating(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;

    reset_probe_state();
    c->af.frames_seen = 10u;
    c->af.applied_frames = 5u;      /* Write #1 */
    z8p_test_cv = 3000000000ull;
    CHECK(z8p_af_file_try(c) == 1, "AF6B write#1");
    CHECK(c->af.af_file_writes == 1u, "AF6B write#1 count");

    c->af.applied_frames = 14u;
    c->af.worker_runs = 9u;
    z8p_test_cv += 6000000000ull;
    CHECK(z8p_af_file_try(c) == 0, "AF6B write#2 fired at 14/9");
    CHECK(c->af.af_file_writes == 1u, "AF6B write#2 early count");

    c->af.worker_runs = 10u;        /* or-condition per spec */
    CHECK(z8p_af_file_try(c) == 1, "AF6B write#2 worker=10");
    CHECK(c->af.af_file_writes == 2u, "AF6B write#2 count");

    reset_probe_state();
    c->af.frames_seen = 10u;
    c->af.applied_frames = 5u;
    z8p_test_cv = 4000000000ull;
    CHECK(z8p_af_file_try(c) == 1, "AF6B applied-path write#1");
    c->af.applied_frames = 15u;
    c->af.worker_runs = 9u;
    z8p_test_cv += 4900000000ull;
    CHECK(z8p_af_file_try(c) == 0, "AF6B write#2 ignored 4.9 s cooldown");
    z8p_test_cv += 200000000ull;
    CHECK(z8p_af_file_try(c) == 1, "AF6B write#2 after 5.1 s");
    CHECK(c->af.af_file_writes == 2u, "AF6B applied-path writes");
    z8p_test_cv += 6000000000ull;
    CHECK(z8p_af_file_try(c) == 0, "AF6B exceeded 2 writes");
    printf("AF6B Write#2 gating PASS applied>=15 / worker>=10, 5 s cooldown\n");
}


/* Real-silicon regression: base is 8/16-byte aligned, so A = base + 0x2A4
 * and B = base + 0x1404 are only 4-byte aligned.  The old 8-byte predicate
 * rejected both on real Z8 and captured zero snapshots.  Also drives a
 * 4-aligned ctx_rec so l2_rd64() must split into two 32-bit loads. */
static void test_l2_real_silicon_alignment(const char *parser, const char *python)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    const uint64_t base = 0xA03800000ull;
    const uint64_t a = base + 0x2A4u;
    const uint64_t b = base + 0x1404u;
    const uint64_t ctx_rec4 = 0xA03A00004ull;
    uint32_t flags, len, i;
    char file[1024], json[1024], cmd[4096];
    FILE *f;
    long n;
    uint8_t *js;

    l2t_setup_base(1u, base);
    CHECK((base & 7ull) == 0ull, "L2 regression base not 8-aligned");
    CHECK((a & 7ull) == 4ull, "L2 regression A is not 4-aligned");
    CHECK((b & 7ull) == 4ull, "L2 regression B is not 4-aligned");
    CHECK(z8p_l2_ptr_ok(a) == 1, "L2 rejected 4-aligned A");
    CHECK(z8p_l2_ptr_ok(b) == 1, "L2 rejected 4-aligned B");
    CHECK(z8p_l2_ptr_ok(base + 0x2A2ull) == 0, "L2 accepted 2-aligned ptr");
    CHECK(z8p_l2_ptr_ok(base + 0x2A6ull) == 0, "L2 accepted 6-aligned ptr");

    CHECK(z8p_l2_poll(c) == 1, "L2 4-byte-align BOOT poll");
    CHECK(c->l2.count == 1u, "L2 4-byte-align count=%u", c->l2.count);
    len = z8p_l2_build(c);
    CHECK(len == Z8P_L2_HEADER + Z8P_L2_SNAP_BYTES + 4u,
          "L2 4-byte-align boot len=%u", len);
    flags = l2t_get32(g_l2_file + 0x2Cu);
    CHECK((flags & 0x67u) == 0x67u,
          "L2 4-byte-align flags=0x%X lack A/B/base/valid", flags);
    CHECK((flags & 0x3000u) == 0x3000u,
          "L2 4-byte-align flags=0x%X lack aligned bits", flags);
    CHECK(l2t_get64(g_l2_file + 0x48u) == a,
          "L2 header A=%llX expected=%llX",
          (unsigned long long)l2t_get64(g_l2_file + 0x48u),
          (unsigned long long)a);
    CHECK(l2t_get64(g_l2_file + 0x50u) == b,
          "L2 header B=%llX expected=%llX",
          (unsigned long long)l2t_get64(g_l2_file + 0x50u),
          (unsigned long long)b);
    CHECK(get16(g_l2_file + Z8P_L2_HEADER + Z8P_L2_S_A + 0x40u) == 11u,
          "L2 4-byte-align A data missing");

    /* A 4-aligned ctx_rec makes +0xA8/+0xB0 4-aligned: exercise the split. */
    l2t_w64(0xA034F7998ull, ctx_rec4);
    l2t_w64(ctx_rec4 + 0xA8u, a);
    l2t_w64(ctx_rec4 + 0xB0u, b);
    l2t_advance_ms(1100u);
    l2t_w32(0xA03757080ull + 0x04u, 6u);
    CHECK(z8p_l2_poll(c) == 1, "L2 split rd64 poll");
    CHECK(c->l2.count == 2u, "L2 split rd64 count=%u", c->l2.count);
    len = z8p_l2_build(c);
    CHECK(len == Z8P_L2_HEADER + 2u * Z8P_L2_SNAP_BYTES + 4u,
          "L2 split rd64 len=%u", len);
    flags = l2t_get32(g_l2_file + 0x2Cu);
    CHECK((flags & 0xC00u) == 0xC00u,
          "L2 split rd64 A/B rec-eq flags=0x%X", flags);
    CHECK(get16(g_l2_file + Z8P_L2_HEADER + Z8P_L2_SNAP_BYTES +
                Z8P_L2_S_A + 0x40u) == 11u,
          "L2 split rd64 lost A");
    CHECK(l2t_get32(g_l2_file + Z8P_L2_HEADER + Z8P_L2_SNAP_BYTES +
                    Z8P_L2_S_B + 0x04u) == 5u,
          "L2 split rd64 lost B");

    /* Restore the real ctx and fill all 16 snapshots. */
    l2t_w64(0xA034F7998ull, 0xA037D9650ull);
    for (i = c->l2.count; i < Z8P_L2_MAX_SNAPS && i < 32u; i++) {
        l2t_advance_ms(1100u);
        l2t_w32(0xA03757080ull + 0x04u, 0x80u + i);
        (void)z8p_l2_poll(c);
    }
    CHECK(c->l2.count == Z8P_L2_MAX_SNAPS,
          "L2 4-byte-align cap count=%u", c->l2.count);
    len = z8p_l2_build(c);
    CHECK(len == Z8P_L2_FILE_BYTES, "L2 4-byte-align full len=%u", len);
    flags = l2t_get32(g_l2_file + 0x2Cu);
    CHECK((flags & 0x67u) == 0x67u && (flags & 0x3000u) == 0x3000u,
          "L2 final flags=0x%X", flags);
    CHECK(z8p_l2_write(c) == 1, "L2 4-byte-align full write");

    snprintf(file, sizeof(file), "%s/Z8BR_L2AF.BIN", g_outdir);
    snprintf(json, sizeof(json), "%s/l2af_align16_parse.json", g_outdir);
    snprintf(cmd, sizeof(cmd), "%s %s %s --json \"%s\" --quiet --strict",
             python, parser, file, json);
    CHECK(system(cmd) == 0, "L2 4-byte-align parser rc");
    f = fopen(json, "rb");
    CHECK(f != NULL, "missing %s", json);
    if (f == NULL) return;
    fseek(f, 0, SEEK_END);
    n = ftell(f);
    rewind(f);
    js = (uint8_t *)malloc((size_t)n + 1u);
    if (js == NULL || fread(js, 1, (size_t)n, f) != (size_t)n) {
        fprintf(stderr, "read %s\n", json);
        exit(2);
    }
    fclose(f);
    js[n] = 0;
    CHECK(strstr((char *)js, "\"verdict\": \"PASS\"") != NULL,
          "L2 4-byte-align parser verdict");
    CHECK(strstr((char *)js, "\"count\": 16") != NULL,
          "L2 4-byte-align parser count");
    free(js);
    printf("L2 real-silicon 8-aligned base -> 4-aligned A/B PASS "
           "flags=0x%X count=16\n", flags);
}

/* No usable Nikon pointers: after exactly 5 s one diagnostic BOOT snapshot
 * must still be safe (A/B zero-filled), with the runtime table captured even
 * though AF frames_seen/applied/worker_runs are all zero. */
static void test_l2_diag_fallback(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    uint32_t len;

    l2t_setup_base(1u, 0xA03800000ull);
    c->af.frames_seen = 0u;
    c->af.applied_frames = 0u;
    c->af.worker_runs = 0u;
    l2t_w64(0xA034F7998ull, 0ull);
    l2t_w64(0xA037D9650ull + 0xA8u, 0ull);
    l2t_w64(0xA037D9650ull + 0xB0u, 0ull);
    l2t_w64(0xA03751398ull, 0ull);

    CHECK(z8p_l2_poll(c) == 0, "L2 diag captured before 5 s");
    CHECK(c->l2.count == 0u, "L2 diag early count=%u", c->l2.count);
    l2t_advance_ms(4999u);
    CHECK(z8p_l2_poll(c) == 0, "L2 diag captured at 4.999 s");
    l2t_advance_ms(300u);              /* pass the 250 ms poll throttle */
    CHECK(z8p_l2_poll(c) == 1, "L2 diag no fallback after 5 s");
    CHECK(c->l2.count == 1u, "L2 diag count=%u", c->l2.count);
    l2t_advance_ms(300u);
    CHECK(z8p_l2_poll(c) == 0, "L2 diag duplicate snapshot");

    len = z8p_l2_build(c);
    CHECK(len == Z8P_L2_HEADER + Z8P_L2_SNAP_BYTES + 4u,
          "L2 diag len=%u", len);
    CHECK((l2t_get32(g_l2_file + 0x2Cu) & 0x60u) == 0u,
          "L2 diag claimed A/B valid flags=0x%X",
          l2t_get32(g_l2_file + 0x2Cu));
    CHECK(l2t_get64(g_l2_file + 0x48u) == 0ull &&
          l2t_get64(g_l2_file + 0x50u) == 0ull,
          "L2 diag A/B header not NULL");
    CHECK(l2t_get32(g_l2_file + 0x6Cu) == 1u,
          "L2 diag table_valid=%u", l2t_get32(g_l2_file + 0x6Cu));
    CHECK(l2t_get32(g_l2_file + 0x70u) == 1u,
          "L2 diag bias_valid=%u", l2t_get32(g_l2_file + 0x70u));
    CHECK(l2t_get32(g_l2_file + Z8P_L2_HEADER + Z8P_L2_S_REASON) ==
          Z8P_L2_R_BOOT, "L2 diag reason");
    CHECK(l2t_get32(g_l2_file + Z8P_L2_HEADER + Z8P_L2_S_A + 0x40u) == 0u,
          "L2 diag A slice not zero-filled");
    CHECK(l2t_get32(g_l2_file + Z8P_L2_HEADER + Z8P_L2_S_D0 + 4u) == 5u,
          "L2 diag D0 mode not captured");
    CHECK(l2t_get32(g_l2_file + Z8P_L2_HEADER + Z8P_L2_S_D2 + 0x14u) ==
          0x3A9u, "L2 diag D2 score not captured");
    CHECK(l2t_get32(g_l2_file + Z8P_L2_H_STATIC_FLAGS) ==
          Z8P_L2_SF_EXPECTED, "L2 diag static_flags=0x%X",
          l2t_get32(g_l2_file + Z8P_L2_H_STATIC_FLAGS));
    {
        const uint8_t *h9 = g_l2_file + Z8P_L2_H_TABLE +
                            9u * Z8P_L2_TABLE_STRIDE;
        const uint8_t *s9 = g_l2_file + Z8P_L2_HEADER + Z8P_L2_S_TABLE;
        CHECK(l2t_get32(h9 + 0x18u) == 4992u &&
              l2t_get32(h9 + 0x1Cu) == 96u &&
              l2t_get32(h9 + 0x2Cu) == 96u,
              "L2 diag header table09 is not the original");
        CHECK(l2t_get32(s9 + 0x18u) == 3744u &&
              l2t_get32(s9 + 0x1Cu) == 72u &&
              l2t_get32(s9 + 0x20u) == 104u &&
              l2t_get32(s9 + 0x2Cu) == 72u &&
              l2t_get32(s9 + 0x30u) == 104u,
              "L2 diag snapshot table09 is not 72/104/3744");
    }
    printf("L2 diagnostic 5 s fallback PASS count=1 ptrs=NULL "
           "table09=72/104/3744 flags=0x3\n");
}


/* ------------------------------------------------------------------ */
/* Phase R8: Z8BRL2 five-word defocus telemetry (0xA029EA0C0)          */
/* ------------------------------------------------------------------ */
static void test_r8_defocus_telemetry(const char *l2_parser,
                                      const char *python)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    static const int32_t words[5] = { 1234, -5, 2147483632, 96, -1800 };
    uint8_t *img;
    uint32_t len, i;
    char path[2048], json[4096], cmd[8192];
    FILE *f;
    char *text = NULL;
    long sz;

    l2t_setup_base(1u, 0xA03751398ull);
    /* Publish one real BOOT snapshot so the container is non-empty: the
     * standalone parser rejects count == 0 (2084-byte header-only image). */
    CHECK(z8p_l2_poll(c) == 1, "R8 defocus BOOT poll");
    CHECK(c->l2.count == 1u, "R8 defocus count=%u", c->l2.count);
    img = g_l2_file;
    for (i = 0u; i < 5u; i++) {
        l2t_w32(0xA029EA0C0ull + 4u * i, (uint32_t)words[i]);
    }
    len = z8p_l2_build(c);
    CHECK(len == Z8P_L2_HEADER + Z8P_L2_SNAP_BYTES + 4u,
          "R8 L2 build len=%u", len);
    CHECK(l2t_get32(img + 0x7DCu) == 0x314C3852u, "R8 defocus magic=0x%08X",
          l2t_get32(img + 0x7DCu));
    for (i = 0u; i < 5u; i++) {
        CHECK((int32_t)l2t_get32(img + 0x7E0u + 4u * i) == words[i],
              "R8 defocus[%u]=%d", i,
              (int32_t)l2t_get32(img + 0x7E0u + 4u * i));
    }
    CHECK(l2t_get32(img + 0x7F4u) == 1u && l2t_get32(img + 0x7F8u) == 1u,
          "R8 defocus valid/live flags");

    snprintf(path, sizeof(path), "%s/Z8BR_L2AF.BIN", g_outdir);
    f = fopen(path, "wb");
    CHECK(f != NULL, "R8 defocus file open failed");
    if (f == NULL) return;
    CHECK(fwrite(img, 1u, len, f) == len, "R8 defocus short write");
    fclose(f);

    snprintf(json, sizeof(json), "%s/l2_parse_r8.json", g_outdir);
    {
        char err[2048];
        int rc;

        snprintf(err, sizeof(err), "%s/l2_parse_r8.err", g_outdir);
        snprintf(cmd, sizeof(cmd),
                 "%s %s \"%s\" --json \"%s\" >/dev/null 2>\"%s\"",
                 python, l2_parser, path, json, err);
        rc = system(cmd);
        if (rc != 0) {
            char fail[2048], cpy[4096];
            FILE *ef = fopen(err, "rb");
            fprintf(stderr, "R8 parse_l2af rc=%d\n", rc);
            if (ef != NULL) {
                char ebuf[1024];
                size_t en = fread(ebuf, 1u, sizeof(ebuf) - 1u, ef);
                ebuf[en] = 0;
                fprintf(stderr, "R8 parse_l2af stderr: %s\n", ebuf);
                fclose(ef);
            }
            /* Preserve the exact rejected image for offline diagnosis. */
            snprintf(fail, sizeof(fail), "%s/Z8BR_L2AF.failed.bin",
                     g_outdir);
            snprintf(cpy, sizeof(cpy), "cp \"%s\" \"%s\"", path, fail);
            (void)system(cpy);
        }
        CHECK(rc == 0, "R8 parse_l2af failed rc=%d: %s", rc, cmd);
    }
    f = fopen(json, "rb");
    CHECK(f != NULL, "R8 defocus JSON missing");
    if (f != NULL) {
        fseek(f, 0, SEEK_END);
        sz = ftell(f);
        fseek(f, 0, SEEK_SET);
        if (sz > 0 && sz < 2000000) {
            text = (char *)malloc((size_t)sz + 1u);
        }
        if (text != NULL) {
            CHECK(fread(text, 1u, (size_t)sz, f) == (size_t)sz,
                  "R8 defocus JSON read");
            text[sz] = 0;
            CHECK(strstr(text, "\"defocus\"") != NULL,
                  "R8 JSON defocus block missing");
            {
                const char *w = strstr(text, "\"words\": [");
                int ok = (w != NULL);

                if (ok) {
                    int32_t got[5];
                    w += strlen("\"words\": [");
                    for (i = 0u; i < 5u && ok; i++) {
                        char *end = NULL;
                        long v = strtol(w, &end, 10);
                        if (end == w) { ok = 0; break; }
                        got[i] = (int32_t)v;
                        w = end;
                        while (*w == ' ' || *w == '\n' || *w == '\r' ||
                               *w == '\t') {
                            w++;
                        }
                        if (i < 4u) {
                            if (*w != ',') { ok = 0; break; }
                            w++;
                        }
                    }
                    for (i = 0u; ok && i < 5u; i++) {
                        if (got[i] != words[i]) ok = 0;
                    }
                }
                CHECK(ok, "R8 JSON defocus words missing");
            }
            CHECK(strstr(text, "\"magic_ok\": true") != NULL,
                  "R8 JSON defocus magic not ok");
            free(text);
        }
        fclose(f);
    }
    printf("R8 defocus telemetry PASS 5 x s32 @0xA029EA0C0, header+parser\n");
}

/* ------------------------------------------------------------------ */
/* Phase R8 Grade-A: cand26 slot header -> 0x2E0 pool rescue (AF suite) */
/* ------------------------------------------------------------------ */
static uint8_t g_af_b2_ddr[0x80000] __attribute__((aligned(64)));
static uint8_t g_af_b2_cap[Z8P_B2P_FILE_BYTES + 64]
    __attribute__((aligned(64)));
static uint8_t g_af_b2_file[Z8P_B2P_FILE_BYTES + 64]
    __attribute__((aligned(64)));

static uint32_t af_get32(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static uint16_t af_get16(const uint8_t *p)
{
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static void af_r8_bird(uint8_t *ctx, uint32_t seq, uint32_t cx)
{
    uint8_t *rec = ctx + Z8P_B2P_BIRD_REC0_OFF;
    uint8_t *d = rec + 0x20u + 3u * 0x14u;

    memset(rec, 0, 0x100u);
    put32(rec + 0x00u, seq);
    put32(rec + 0x04u, 1u);
    put32(rec + 0x08u, 1u);
    put32(rec + 0x10u, 2u);
    put32(rec + 0x14u, 1u);
    put32(rec + 0x18u, 1u);
    put32(rec + 0x1Cu, 900u);
    put16(d + 0x00u, 4u);
    put16(d + 0x04u, (uint16_t)cx);
    put16(d + 0x06u, 300u);
    put16(d + 0x08u, 100u);
    put16(d + 0x0Au, 80u);
    put16(d + 0x0Cu, 900u);
    put16(d + 0x0Eu, 0u);
    put32(rec + 0xF0u, 0xC0DE0000u);
}

static void af_r8_obj(uint8_t *obj, uint32_t pos, uint32_t sz,
                      uint32_t cx, uint32_t cy, uint32_t w, uint32_t h,
                      uint32_t score, uint32_t sel)
{
    memset(obj, 0, Z8P_R8_POOL_OBJ_BYTES);
    put32(obj + Z8P_R8_OBJ_CLASS_OFF, 2u);   /* R9 Bird class predicate */
    put32(obj + Z8P_R8_OBJ_POS_MODE_OFF, pos);
    put32(obj + Z8P_R8_OBJ_SIZE_MODE_OFF, sz);
    put32(obj + Z8P_R8_OBJ_SEL_SCORE, sel);
    if (pos == 0u) {
        put16(obj + Z8P_R8_OBJ_POS0_CX, (uint16_t)cx);
        put16(obj + Z8P_R8_OBJ_POS0_CY, (uint16_t)cy);
    } else if (pos == 1u) {
        put16(obj + Z8P_R8_OBJ_POS1_CX, (uint16_t)cx);
        put16(obj + Z8P_R8_OBJ_POS1_CY, (uint16_t)cy);
    } else if (pos == 2u) {
        put16(obj + Z8P_R8_OBJ_POS2_CX, (uint16_t)cx);
        put16(obj + Z8P_R8_OBJ_POS2_CY, (uint16_t)cy);
    }
    if (sz == 1u) {
        put16(obj + Z8P_R8_OBJ_SIZE1_W, (uint16_t)w);
        put16(obj + Z8P_R8_OBJ_SIZE1_H, (uint16_t)h);
        put16(obj + Z8P_R8_OBJ_SIZE1_SCORE, (uint16_t)score);
    } else if (sz == 2u) {
        put16(obj + Z8P_R8_OBJ_SIZE2_W, (uint16_t)w);
        put16(obj + Z8P_R8_OBJ_SIZE2_H, (uint16_t)h);
        put16(obj + Z8P_R8_OBJ_SIZE2_SCORE, (uint16_t)score);
    }
}

static void af_r8_slot(uint8_t *c26, uint32_t idx, int p3)
{
    uint8_t *h = c26 + Z8P_B2P_SLOT_ARRAY_OFF +
                 (uint64_t)idx * Z8P_B2P_SLOT_STRIDE;

    h[Z8P_R8_SLOT_P0_IDX_OFF] = (uint8_t)(int8_t)-1;
    h[Z8P_R8_SLOT_P1_IDX_OFF] = (uint8_t)(int8_t)-1;
    h[Z8P_R8_SLOT_P3_IDX_OFF] = (uint8_t)(int8_t)p3;
    h[Z8P_R8_SLOT_P4_IDX_OFF] = (uint8_t)(int8_t)-1;
    put32(h + Z8P_R8_SLOT_STATE_OFF, 2u);
    put32(h + Z8P_R8_SLOT_STATUS_OFF, 2u);
}

/* R9: explicit P0/P3 slot, with -1 meaning absent. */
static void af_r9_slot(uint8_t *c26, uint32_t idx, int p0, int p3)
{
    uint8_t *h = c26 + Z8P_B2P_SLOT_ARRAY_OFF +
                 (uint64_t)idx * Z8P_B2P_SLOT_STRIDE;

    h[Z8P_R8_SLOT_P0_IDX_OFF] = (uint8_t)(int8_t)p0;
    h[Z8P_R8_SLOT_P1_IDX_OFF] = (uint8_t)(int8_t)-1;
    h[Z8P_R8_SLOT_P3_IDX_OFF] = (uint8_t)(int8_t)p3;
    h[Z8P_R8_SLOT_P4_IDX_OFF] = (uint8_t)(int8_t)-1;
    put32(h + Z8P_R8_SLOT_STATE_OFF, (p0 < 0 && p3 < 0) ? 0u : 2u);
    put32(h + Z8P_R8_SLOT_STATUS_OFF, (p0 < 0 && p3 < 0) ? 0u : 2u);
}

/* R9: pool object with an explicit obj+0x2B4 class word. */
static void af_r9_obj_cls(uint8_t *obj, uint32_t cls, uint32_t pos,
                          uint32_t sz, uint32_t cx, uint32_t cy,
                          uint32_t w, uint32_t h, uint32_t score,
                          uint32_t sel)
{
    af_r8_obj(obj, pos, sz, cx, cy, w, h, score, sel);
    put32(obj + Z8P_R8_OBJ_CLASS_OFF, cls);
}

/* R9: write alias record idx (af_r8_bird always writes rec0 of its base). */
static void af_r9_bird_idx(uint8_t *ctx, uint32_t idx, uint32_t seq,
                           uint32_t cls, uint32_t cx)
{
    uint8_t *rec = ctx + Z8P_B2P_BIRD_REC0_OFF +
                   (uint64_t)idx * Z8P_B2P_BIRD_REC_BYTES;

    af_r8_bird(ctx + (uint64_t)idx * Z8P_B2P_BIRD_REC_BYTES, seq, cx);
    put32(rec + 0x14u, cls);
}

static void test_r9_cand26_fixes(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    const uint32_t seq = 0x9C9Cu;
    uint8_t *ctx = g_af_b2_ddr + 0x0800u;
    uint8_t *c26 = g_af_b2_ddr + 0x6000u;
    uint8_t *scale = g_af_b2_ddr + 0x7000u;
    uint8_t *pool = g_af_b2_ddr + 0x10000u;
    uint8_t *rec0, *rec1;
    uint8_t *r3;
    uint64_t mock = (uint64_t)(uintptr_t)g_af_b2_ddr;
    uint32_t rescues;

    reset_probe_state();
    memset(g_af_b2_ddr, 0, sizeof(g_af_b2_ddr));
    z8p_test_cv = 4000000000ull;
    CHECK(z8p_b2_attach(c, g_af_b2_cap, g_af_b2_file,
                        Z8P_B2P_CAP_BYTES, mock,
                        (uint32_t)sizeof(g_af_b2_ddr)) == 1,
          "R9 AF b2 attach failed");
    c->b2p.d2_va = mock + 0x0500u;
    c->b2p.d0_va = mock + 0x0480u;
    put32(g_af_b2_ddr + 0x0500u + 0x44u, 1u);
    put32(g_af_b2_ddr + 0x0480u + 0x04u, 6u);
    put16(scale + Z8P_R8_SCALE_W_OFF, 5512u);
    put16(scale + Z8P_R8_SCALE_H_OFF, 3672u);
    c->b2p.scale_va = (uint64_t)(uintptr_t)scale;

    rec0 = ctx + Z8P_B2P_BIRD_REC0_OFF;
    rec1 = rec0 + Z8P_B2P_BIRD_REC_BYTES;
    put32(ctx + Z8P_B2P_BIRD_SEQ_OFF, seq);
    af_r8_bird(ctx, seq, 400u);
    z8p_b2_cand_tap(ctx, 0u, 2u, NULL, NULL);
    CHECK(c->b2p.reid.locked == 1u && c->b2p.reid.locked_part == 3u,
          "R9 AF first lock failed");

    /* Class 2 is a live Bird; class 4 is not.  The class-4 object is the
     * LAST decode failure, so last_bad_raw must be 0x02000004. */
    af_r9_obj_cls(pool + Z8P_R8_POOL_P3_BASE + 1u * Z8P_R8_POOL_OBJ_STRIDE,
                  2u, 1u, 1u, 840u, 620u, 200u, 160u, 910u, 4242u);
    af_r9_obj_cls(pool + Z8P_R8_POOL_P3_BASE + 2u * Z8P_R8_POOL_OBJ_STRIDE,
                  4u, 0u, 2u, 800u, 600u, 200u, 160u, 700u, 111u);
    af_r9_slot(c26, 7u, -1, 1);
    af_r9_slot(c26, 8u, -1, 2);
    z8p_test_cv += 100000000ull;
    z8p_b2_cand_tap(ctx, 0u, 2u, c26, pool);
    CHECK(c->b2p.cand26_obj_ok >= 1u && c->b2p.cand26_bad_cls >= 1u,
          "R9 AF cls2 ok=%u bad_cls=%u", c->b2p.cand26_obj_ok,
          c->b2p.cand26_bad_cls);
    CHECK(c->b2p.cand26_last_bad_raw == 0x02000004u,
          "R9 AF last_bad_raw=0x%08X", c->b2p.cand26_last_bad_raw);
    CHECK(c->b2p.pool_cal_ok == 1u,
          "R9 AF calibration=%u", c->b2p.pool_cal_ok);

    /* A P0-only cand26 slot (same bird) must rescue the jumped P3 lock. */
    af_r8_obj(pool + Z8P_R8_POOL_P0_BASE + 1u * Z8P_R8_POOL_OBJ_STRIDE,
              0u, 2u, 800u, 600u, 200u, 160u, 905u, 500u);
    af_r9_slot(c26, 7u, 1, -1);
    af_r9_slot(c26, 8u, -1, -1);          /* deactivate the class-4 slot */
    af_r8_bird(ctx, seq, 3000u);          /* Nikon jumps away */
    z8p_test_cv += 100000000ull;
    z8p_b2_cand_tap(ctx, 0u, 2u, c26, pool);
    CHECK(c->b2p.cand26_rescues == 1u,
          "R9 AF P0-only rescue=%u", c->b2p.cand26_rescues);
    CHECK(af_get32(rec0 + 0x10u) == 2u &&
          af_get32(rec0 + 0x14u) == 1u &&
          af_get32(rec0 + 0x18u) == 1u,
          "R9 AF rescue header type=%u cls=%u valid=%u",
          af_get32(rec0 + 0x10u), af_get32(rec0 + 0x14u),
          af_get32(rec0 + 0x18u));
    CHECK(af_get16(rec0 + 0x20u + 0u * 0x14u + 0x04u) == 400u &&
          af_get16(rec0 + 0x20u + 0u * 0x14u + 0x06u) == 300u &&
          af_get16(rec0 + 0x20u + 0u * 0x14u + 0x08u) == 100u &&
          af_get16(rec0 + 0x20u + 0u * 0x14u + 0x0Au) == 80u &&
          af_get16(rec0 + 0x20u + 0u * 0x14u + 0x0Eu) == 0u,
          "R9 AF rescued P0 body box wrong");
    CHECK(af_get16(rec0 + 0x20u + 3u * 0x14u + 0x0Eu) == 1u,
          "R9 AF absent P3 not deactivated");

    /* valid0 == 0: cand26 rescue is impossible, rec[1] carries the locked
     * Bird and must be promoted into rec[0]. */
    af_r9_bird_idx(ctx, 0u, seq, 4u, 400u);
    af_r9_bird_idx(ctx, 1u, seq, 1u, 402u);
    c->b2p.pool_cal_ok = 0u;
    rescues = c->b2p.cand26_rescues;
    z8p_test_cv += 100000000ull;
    z8p_b2_cand_tap(ctx, 1u, 2u, c26, pool);
    CHECK(c->b2p.cand26_rescues == rescues,
          "R9 AF alias frame rescued unexpectedly");
    CHECK(c->b2p.reid.swaps == 1u && c->b2p.reid.last_k == 1u,
          "R9 AF alias not promoted (swaps=%llu last_k=%u)",
          (unsigned long long)c->b2p.reid.swaps, c->b2p.reid.last_k);
    CHECK(af_get32(rec0 + 0x00u) == seq && af_get32(rec0 + 0x10u) == 2u &&
          af_get32(rec0 + 0x14u) == 1u && af_get32(rec0 + 0x18u) == 1u,
          "R9 AF promoted rec0 header wrong");
    CHECK(af_get16(rec0 + 0x20u + 3u * 0x14u + 0x04u) == 402u,
          "R9 AF promoted P3 cx=%u",
          af_get16(rec0 + 0x20u + 3u * 0x14u + 0x04u));
    CHECK(af_get32(rec1 + 0x10u) == 7u,
          "R9 AF promoted alias type=%u", af_get32(rec1 + 0x10u));

    /* File container tail: 28,420 B with the R9 decode breakdown + R19T. */
    CHECK(z8p_b2_write(c) == 1, "R10 AF b2 write failed");
    CHECK(af_get32(g_af_b2_file + Z8P_B2P_H_FILE_BYTES) == 28420u,
          "R19 AF file_bytes=%u",
          af_get32(g_af_b2_file + Z8P_B2P_H_FILE_BYTES));
    r3 = g_af_b2_file + Z8P_B2P_REID_OFF;
    CHECK(af_get32(r3 + Z8P_R3_BYTES) == 0xB80u &&
          af_get32(r3 + Z8P_R9_CAND26_BAD_CLS) == 1u &&
          af_get32(r3 + Z8P_R9_CAND26_LAST_BAD_RAW) == 0x02000004u,
          "R19 AF file tail bytes=%u cls=%u raw=0x%08X",
          af_get32(r3 + Z8P_R3_BYTES),
          af_get32(r3 + Z8P_R9_CAND26_BAD_CLS),
          af_get32(r3 + Z8P_R9_CAND26_LAST_BAD_RAW));
    CHECK(af_get32(r3 + Z8P_R19_T_MAGIC_OFF) == Z8P_R19_T_MAGIC_VAL &&
          af_get32(r3 + Z8P_R19_T_VERSION_OFF) == Z8P_R19_T_VERSION &&
          af_get32(r3 + Z8P_R19_T_SIZE_OFF) == Z8P_R19_T_BYTES &&
          af_get32(r3 + Z8P_R19_T_VOTE_CALLS_OFF) == c->r19.vote.calls &&
          af_get32(r3 + Z8P_R19_T_COAST_CALLS_OFF) == c->r19.coast.calls &&
          af_get32(r3 + Z8P_R19_T_NEON_RUNS_OFF) == c->r19.ai.neon_runs &&
          af_get32(r3 + Z8P_R19_T_ANIMAL_WORKER_RUNS_OFF) ==
              c->r19.ai.animal_worker_runs,
          "R19 AF R19T telemetry block mismatch");
    {
        uint32_t off;
        uint32_t tail_bad = 0u;

        for (off = Z8P_R19_T_END; off < 0xB80u; off += 4u) {
            if (af_get32(r3 + off) != 0u) tail_bad++;
        }
        CHECK(tail_bad == 0u,
              "R19 AF retired GR15/R16T tail not zero (%u words)", tail_bad);
    }
    printf("R10 AF fixes PASS cls2/3 bird, cls4 counted, P0-only rescue, "
           "P3<->P0 immunity, rec[1] promote, 28,420 B R19T tail\n");
}

static void test_r8_cand26_rescue(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    const uint32_t seq = 0x8B8Bu;
    uint8_t *ctx = g_af_b2_ddr + 0x0800u;
    uint8_t *c26 = g_af_b2_ddr + 0x6000u;
    uint8_t *scale = g_af_b2_ddr + 0x7000u;
    uint8_t *pool = g_af_b2_ddr + 0x10000u;
    uint8_t *rec0;
    uint8_t *p3;
    uint8_t *obj;
    uint64_t mock = (uint64_t)(uintptr_t)g_af_b2_ddr;
    uint32_t rescues;

    reset_probe_state();
    memset(g_af_b2_ddr, 0, sizeof(g_af_b2_ddr));
    z8p_test_cv = 3000000000ull;
    CHECK(z8p_b2_attach(c, g_af_b2_cap, g_af_b2_file,
                        Z8P_B2P_CAP_BYTES, mock,
                        (uint32_t)sizeof(g_af_b2_ddr)) == 1,
          "R8 AF b2 attach failed");
    c->b2p.d2_va = mock + 0x0500u;
    c->b2p.d0_va = mock + 0x0480u;
    put32(g_af_b2_ddr + 0x0500u + 0x44u, 1u);
    put32(g_af_b2_ddr + 0x0480u + 0x04u, 6u);
    put16(scale + Z8P_R8_SCALE_W_OFF, 5512u);   /* exactly 2x 2756 */
    put16(scale + Z8P_R8_SCALE_H_OFF, 3672u);   /* exactly 2x 1836 */
    c->b2p.scale_va = (uint64_t)(uintptr_t)scale;

    rec0 = ctx + Z8P_B2P_BIRD_REC0_OFF;
    put32(ctx + Z8P_B2P_BIRD_SEQ_OFF, seq);
    af_r8_bird(ctx, seq, 400u);
    put32(rec0 + 0xB4u, 0x54524B32u);
    put32(rec0 + 0xD0u, 0x434C5332u);
    z8p_b2_cand_tap(ctx, 0u, 2u, NULL, NULL);
    CHECK(c->b2p.reid.locked == 1u, "R8 AF first lock failed");

    /* P3 eye/AF object: raw 840,620,200,160 maps to 420,310,100,80. */
    obj = pool + Z8P_R8_POOL_P3_BASE +
          1u * Z8P_R8_POOL_OBJ_STRIDE;
    af_r8_obj(obj, 1u, 1u, 840u, 620u, 200u, 160u, 910u, 4242u);
    af_r8_slot(c26, 7u, 1);

    z8p_test_cv += 100000000ull;
    z8p_b2_cand_tap(ctx, 0u, 2u, c26, pool);
    CHECK(c->b2p.pool_cal_ok == 1u,
          "R8 AF calibration latch=%u", c->b2p.pool_cal_ok);

    af_r8_bird(ctx, seq, 3000u);          /* Nikon jumps away */
    put32(rec0 + 0xB4u, 0x54524B32u);
    put32(rec0 + 0xD0u, 0x434C5332u);
    z8p_test_cv += 100000000ull;
    z8p_b2_cand_tap(ctx, 0u, 2u, c26, pool);
    CHECK(c->b2p.cand26_rescues == 1u && c->b2p.cand26_obj_ok != 0u,
          "R8 AF rescue=%u obj_ok=%u", c->b2p.cand26_rescues,
          c->b2p.cand26_obj_ok);
    p3 = rec0 + 0x20u + 3u * 0x14u;
    CHECK(af_get16(p3 + 0x04u) == 420u && af_get16(p3 + 0x06u) == 310u &&
          af_get16(p3 + 0x08u) == 100u && af_get16(p3 + 0x0Au) == 80u &&
          af_get16(p3 + 0x0Cu) == 910u && af_get16(p3 + 0x0Eu) == 0u,
          "R8 AF rescued P3 box/flag wrong");
    CHECK(af_get32(rec0 + 0x10u) == 2u &&
          af_get32(rec0 + 0x100u + 0x10u) == 7u,
          "R8 AF rescued header/alias wrong");
    CHECK(af_get32(rec0 + 0xB4u) == 0x54524B32u &&
          af_get32(rec0 + 0xD0u) == 0x434C5332u,
          "R8 AF rescue did not preserve track_id/class_id");

    /* Uncalibrated scale: the next jump must NOT rescue. */
    rescues = c->b2p.cand26_rescues;
    put16(scale + Z8P_R8_SCALE_W_OFF, 32u);
    put16(scale + Z8P_R8_SCALE_H_OFF, 32u);
    af_r8_bird(ctx, seq, 400u);
    z8p_test_cv += 100000000ull;
    z8p_b2_cand_tap(ctx, 0u, 2u, c26, pool);   /* gate clears cal_ok */
    CHECK(c->b2p.pool_cal_ok == 0u,
          "R8 AF uncal latch=%u", c->b2p.pool_cal_ok);
    af_r8_bird(ctx, seq, 3000u);
    z8p_test_cv += 100000000ull;
    z8p_b2_cand_tap(ctx, 0u, 2u, c26, pool);
    CHECK(c->b2p.cand26_rescues == rescues,
          "R8 AF uncalibrated rescue wrote rec0 (%u -> %u)", rescues,
          c->b2p.cand26_rescues);

    /* 0-ms override. */
    put32(g_af_b2_ddr + 0x0480u + 0x04u, 5u);
    z8p_test_cv += 100000000ull;
    z8p_b2_cand_tap(ctx, 0u, 2u, c26, pool);
    CHECK(c->b2p.reid.locked == 0u && c->b2p.mode_overrides == 1u,
          "R8 AF 0-ms override locked=%u ovr=%u", c->b2p.reid.locked,
          c->b2p.mode_overrides);
    put32(g_af_b2_ddr + 0x0480u + 0x04u, 6u);

    /* D[2] inactive > 500 ms releases the re-latched lock. */
    af_r8_bird(ctx, seq, 400u);
    z8p_b2_cand_tap(ctx, 0u, 2u, NULL, NULL);
    CHECK(c->b2p.reid.locked == 1u, "R8 AF re-lock failed");
    put32(g_af_b2_ddr + 0x0500u + 0x44u, 0u);
    z8p_test_cv += 600000000ull;
    z8p_b2_cand_tap(ctx, 0u, 2u, NULL, NULL);
    CHECK(c->b2p.reid.locked == 0u, "R8 AF >500 ms D[2] release failed");
    printf("R8 AF cand26/pool rescue PASS calibrated 0x2E0 object, "
           "flag=0, track/class preserved, uncal fail-safe, 0-ms override, "
           ">500 ms release\n");
}

/* Phase R10 Upgrade #2: Bird Slim yields on a tight, high-confidence native
 * P3 eye/head box, but still refines a larger P3 head and a P0 body. */
static void test_r10_tight_p3_yield(void)
{
    static uint8_t box[Z8P_RESULT_BYTES];
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;

    reset_probe_state();
    make_d2_r_pattern();
    alloc_frames();
    setup_chain();
    fill_frames_from_cr1_shift(16u, 0);
    seed_ff(c, 4385u, 2605u, 100u, 100u, 20, -10,
            1000000000ull);
    CHECK(c->af.ff.valid == 1u, "R10 yield fixture ff not valid");

    /* P3 180x160 score 880: native IPU already has a tight eye. */
    make_active_result(box, 4385u, 2605u, 180u, 160u, 880u);
    arm_box(c, box);
    z8p_test_cv = 1000000000ull;
    CHECK(z8p_af_worker_step(c) == 0, "R10 tight P3 did not yield");
    CHECK(c->af.ff.valid == 0u, "R10 tight P3 left a stale feed-forward");
    CHECK(c->af.worker_ok == 0ull, "R10 tight P3 ran the Slim refiner");
    CHECK(c->l2.ff_updates >= 1u &&
          z8p_l2_ff_source(c) == Z8P_L2_FF_SRC_EYE &&
          c->l2.ff_gear == 2u,
          "R11 tight P3 did not publish EYE (updates=%u src=%u cap=%u)",
          c->l2.ff_updates, z8p_l2_ff_source(c), c->l2.ff_gear);

    /* P3 300x216 score 925: larger than the 240 px gate -> Slim refines. */
    fill_frames_from_cr1_shift(16u, 0);
    make_active_result(box, 4385u, 2605u, 300u, 216u, 925u);
    arm_box(c, box);
    z8p_test_cv += 1000000ull;
    CHECK(z8p_af_worker_step(c) == 1, "R10 large P3 did not refine");
    CHECK(c->af.ff.valid == 1u && c->af.ff.head_w == 300u &&
          c->af.ff.head_h == 216u && c->af.ff.src_slot == Z8P_AF_SRC_P3,
          "R10 large P3 ff=%u head=%ux%u src=%u", c->af.ff.valid,
          c->af.ff.head_w, c->af.ff.head_h, c->af.ff.src_slot);

    /* P0 400x300 body fallback score 925: unaffected by the P3 gate. */
    fill_frames_from_cr1_shift(0u, 0);
    make_body_result(box, 4385u, 2605u, 400u, 300u, 925u);
    arm_box(c, box);
    z8p_test_cv += 1000000ull;
    CHECK(z8p_af_worker_step(c) == 1, "R10 P0 body fallback did not refine");
    CHECK(c->af.ff.valid == 1u && c->af.ff.head_w == 400u &&
          c->af.ff.src_slot == Z8P_AF_SRC_P0,
          "R10 P0 fallback ff=%u head_w=%u src=%u", c->af.ff.valid,
          c->af.ff.head_w, c->af.ff.src_slot);

    printf("R10 Bird Slim tight-P3 yield PASS 180x160/880 cleared, "
           "300x216/925 and P0 400x300 refined\n");
}

/* Phase R14 Upgrade #3: large-bird multi-scale ROI -> Bird Slim 96x64 ->
 * synthetic tight P3, with VetoNet-64 skipped on both the CPU1 inline path
 * and the CPU2 veto worker.  Only P3 0x60..0x6F + rec+0x1C may change; the
 * huge P0 body centre is never shifted (no Recipe R2). */
static int diff_is_large_p3(const uint8_t *a, const uint8_t *b)
{
    uint32_t i;

    for (i = 0u; i < Z8P_RESULT_BYTES; i++) {
        uint32_t off, ro;
        if (a[i] == b[i]) continue;
        if (i < 0x10u) return 0;
        off = i - 0x10u;
        if (off / 0x100u >= 4u) return 0;
        ro = off % 0x100u;
        if (!((ro >= 0x60u && ro < 0x70u) ||
              (ro >= 0x1Cu && ro < 0x20u))) return 0;
    }
    return 1;
}

static void test_r14_large_bird_roi(void)
{
    static uint8_t box[Z8P_RESULT_BYTES];
    static uint8_t pre[Z8P_RESULT_BYTES];
    static uint8_t cur[Z8P_RESULT_BYTES];
    static uint8_t veto_box[Z8P_RESULT_BYTES] __attribute__((aligned(64)));
    static uint8_t veto_scratch[36864] __attribute__((aligned(64)));
    static uint8_t veto_rgb[12288] __attribute__((aligned(64)));
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    uint16_t cx, cy, w, h;
    uint32_t score, seq, src, p0s;
    uint32_t rx0, ry0, rw, rh, i, lo_x, hi_x, lo_y, hi_y;

    /* --- Upper bound: 5500x4500 is a LARGE P0 (p0_small == 0). */
    make_body_result(box, 2750u, 2250u, 5500u, 4500u, 900u);
    CHECK(z8p_af_is_active(box, &cx, &cy, &w, &h, &score, &seq,
                           &src, &p0s) == 1 &&
          src == Z8P_AF_SRC_P0 && p0s == 0u &&
          cx == 2750u && cy == 2250u && w == 5500u && h == 4500u,
          "R14 5500x4500 large P0 src=%u p0=%u %u,%u %ux%u",
          src, p0s, cx, cy, w, h);
    CHECK(z8p_crop_roi_geom(cx, cy, w, h, &rx0, &ry0, &rw, &rh) == 1 &&
          rw >= 96u && rw <= 1020u && rh >= 64u && rh <= 680u &&
          rx0 + rw <= 1024u && ry0 + rh <= 680u,
          "R14 5500x4500 ROI %u,%u %ux%u outside the preview",
          rx0, ry0, rw, rh);

    /* --- Worker: 750x500 large P0 whose 3:2 ROI is filled by the real Run #4
     * CR1 crop rescaled to the ROI, so the 2.52M Slim model still locks. */
    reset_probe_state();
    make_d2_r_pattern();
    alloc_frames();
    setup_chain();
    make_body_result(box, 4414u, 2623u, 750u, 500u, 900u);
    CHECK(z8p_crop_roi_geom(4414u, 2623u, 750u, 500u,
                            &rx0, &ry0, &rw, &rh) == 1, "R14 re-geom");
    fill_frames_roi_from_cr1(rx0, ry0, rw, rh);
    arm_box(c, box);
    z8p_test_cv = 1000000000ull;
    {
        int rc_dbg = z8p_af_worker_step(c);
        CHECK(rc_dbg == 1, "R14 large-bird Slim did not publish");
    }
    CHECK(c->af.worker_runs == 1u && c->af.ff.valid == 1u &&
          c->af.ff.src_slot == Z8P_AF_SRC_P0 &&
          c->af.ff.head_w == 750u && c->af.ff.head_h == 500u,
          "R14 large-bird ff valid=%u src=%u head=%ux%u runs=%u",
          c->af.ff.valid, c->af.ff.src_slot, c->af.ff.head_w,
          c->af.ff.head_h, c->af.worker_runs);
    CHECK(c->af.veto_runs == 0u && c->af.veto_streak == 0u &&
          c->af.veto.valid == 0u,
          "R14 large-bird inline VetoNet ran (runs=%u streak=%u)",
          c->af.veto_runs, c->af.veto_streak);
    /* The published eye must be the exact back-projection of a point inside
     * the 3:2 ROI (96x64 Q8 domain), not of the old centred 96x64 crop. */
    CHECK(z8p_crop_roi_geom(4414u, 2623u, 750u, 500u,
                            &rx0, &ry0, &rw, &rh) == 1, "R14 re-geom");
    z8p_crop_roi_eye_to_full(rx0, ry0, rw, rh, 0, 0, &lo_x, &lo_y);
    z8p_crop_roi_eye_to_full(rx0, ry0, rw, rh, 256, 256, &hi_x, &hi_y);
    CHECK(c->af.ff.eye_cx >= lo_x && c->af.ff.eye_cx <= hi_x &&
          c->af.ff.eye_cy >= lo_y && c->af.ff.eye_cy <= hi_y,
          "R14 large eye %u,%u outside ROI %u..%u,%u..%u",
          c->af.ff.eye_cx, c->af.ff.eye_cy, lo_x, hi_x, lo_y, hi_y);

    /* --- Synthetic P3 on apply: 96..360, R1 only, no R2 P0 shift. */
    memcpy(pre, box, sizeof(pre));
    memcpy(cur, box, sizeof(cur));
    z8p_test_cv = c->af.ff.cv;
    CHECK(z8p_af_try_apply(c, cur) == 1, "R14 large-bird apply failed");
    CHECK(c->af.trace_count == 0u && c->af.applied_frames == 1u,
          "R15 large-bird trace/applied=%u/%u (R2 must be absent)",
          c->af.trace_count, c->af.applied_frames);
    CHECK(diff_is_large_p3(pre, cur),
          "R14 large-bird writeback escaped P3 R1");
    for (i = 0u; i < 4u; i++) {
        const uint8_t *p = cur + 0x10u + i * 0x100u;
        uint32_t sw = get16(p + 0x64u);
        uint32_t sh = get16(p + 0x66u);

        CHECK(sw >= Z8P_AF_SYN_LARGE_MIN && sw <= Z8P_AF_SYN_LARGE_MAX &&
              sh >= Z8P_AF_SYN_LARGE_MIN && sh <= Z8P_AF_SYN_LARGE_MAX,
              "R14 large-bird rec%u synthetic P3 %ux%u outside 96..360",
              i, sw, sh);
        CHECK(sw == 96u && sh == 96u,
              "R14 large-bird rec%u synthetic P3 %ux%u (want 96x96)",
              i, sw, sh);
        CHECK(get16(p + 0x60u) == c->af.ff.eye_cx &&
              get16(p + 0x62u) == c->af.ff.eye_cy,
              "R14 large-bird rec%u P3 centre %u,%u want eye %u,%u",
              i, get16(p + 0x60u), get16(p + 0x62u),
              c->af.ff.eye_cx, c->af.ff.eye_cy);
        CHECK(get16(p + 0x24u) == 4414u && get16(p + 0x26u) == 2623u,
              "R14 large-bird rec%u P0 centre shifted to %u,%u",
              i, get16(p + 0x24u), get16(p + 0x26u));
        CHECK(get16(p + 0x28u) == 750u && get16(p + 0x2Au) == 500u,
              "R14 large-bird rec%u P0 geometry %ux%u changed",
              i, get16(p + 0x28u), get16(p + 0x2Au));
        CHECK(get16(p + 0x1Cu) == 900u,
              "R14 large-bird rec%u score mirror=%u", i, get16(p + 0x1Cu));
    }

    /* --- CPU2 VetoNet worker: a large P0 with a sub-925 score is skipped
     * without a single inference; a small P0 still runs it. */
    reset_probe_state();
    make_d2_r_pattern();
    alloc_frames();
    setup_chain();
    fill_all_neutral();
    c->veto_scratch_ptr = (uint64_t)(uintptr_t)veto_scratch;
    c->veto_rgb_ptr = (uint64_t)(uintptr_t)veto_rgb;
    make_body_result(veto_box, 4414u, 2623u, 750u, 500u, 700u);
    arm_box(c, veto_box);
    z8p_test_cv = 1000000000ull;
    CHECK(z8p_af_veto_step(c) == 1, "R14 CPU2 large-bird veto not skipped");
    CHECK(c->af.veto_runs == 0u && c->af.veto_streak == 0u &&
          c->af.veto.valid == 0u,
          "R14 CPU2 large-bird veto runs=%u streak=%u valid=%u",
          c->af.veto_runs, c->af.veto_streak, c->af.veto.valid);
    make_body_result(veto_box, 4385u, 2605u, 400u, 300u, 700u);
    arm_box(c, veto_box);
    CHECK(z8p_af_veto_step(c) >= 2 && c->af.veto_runs == 1u,
          "R14 CPU2 small-bird veto did not run (runs=%u)",
          c->af.veto_runs);

    printf("R14 large-bird ROI PASS 750x500 -> 3:2 ROI -> Slim -> P3 96x96 "
           "R1-only no-R2, VetoNet skipped (CPU1+CPU2)\n");
}

static void make_animal_result(uint8_t *r, uint16_t p0cx, uint16_t p0cy,
                               uint16_t p0w, uint16_t p0h,
                               uint16_t p4cx, uint16_t p4cy,
                               uint16_t p4w, uint16_t p4h,
                               uint32_t p4score, uint32_t p4flag)
{
    uint32_t i;

    make_body_result(r, p0cx, p0cy, p0w, p0h, 900u);
    put32(r + 0x00u, 1u);                 /* mode 1: Animal              */
    put32(r + 0x10u + 0x10u, 2u);         /* rec0.type  == 2             */
    put32(r + 0x10u + 0x14u, 2u);         /* rec0.class == 2             */
    put32(r + 0x10u + 0x18u, 1u);         /* rec0.valid != 0             */
    for (i = 0u; i < 4u; i++) {
        uint8_t *rec = r + 0x10u + (uint64_t)i * 0x100u;
        put16(rec + 0x74u, 0u);
        put16(rec + 0x76u, 0u);
        put16(rec + 0x78u, 0u);
        put16(rec + 0x7Au, 0u);
        put16(rec + 0x7Cu, 0u);
        put16(rec + 0x7Eu, 1u);
    }
    put16(r + 0x10u + 0x74u, p4cx);
    put16(r + 0x10u + 0x76u, p4cy);
    put16(r + 0x10u + 0x78u, p4w);
    put16(r + 0x10u + 0x7Au, p4h);
    put16(r + 0x10u + 0x7Cu, (uint16_t)p4score);
    put16(r + 0x10u + 0x7Eu, (uint16_t)p4flag);
}

static void test_r19_animal_worker(void)
{
    static uint8_t animal[Z8P_RESULT_BYTES];
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    uint16_t before[8];
    uint32_t i;

    reset_probe_state();
    make_d2_r_pattern();
    alloc_frames();
    setup_chain();
    fill_frames_from_cr1(1, 0);
    make_animal_result(animal, 4385u, 2605u, 276u, 258u,
                       4400u, 2610u, 200u, 200u, 900u, 0u);
    z8p_test_cv = 2000000000ull;
    arm_box(c, animal);

    /* CPU1 Z8BRslim path (snapshot + real integer NEON). */
    CHECK(z8p_af_slim_step(c) == 1, "R19 animal worker run failed");
    CHECK(c->af.ff.valid == 1u && (c->af.ff.seq & 1u) == 0u &&
          c->af.ff.animal == 1u && c->af.ff.src_slot == Z8P_AF_SRC_P4,
          "R19 animal ff valid=%u animal=%u src=%u", c->af.ff.valid,
          c->af.ff.animal, c->af.ff.src_slot);
    CHECK(c->af.ff.head_cx == 4385u && c->af.ff.head_cy == 2605u &&
          c->af.ff.head_w == 276u && c->af.ff.head_h == 258u,
          "R19 animal crop anchor head=%u/%u %ux%u", c->af.ff.head_cx,
          c->af.ff.head_cy, c->af.ff.head_w, c->af.ff.head_h);
    CHECK(c->r19.ai.animal_worker_runs == 1u && c->r19.ai.neon_runs == 1u,
          "R19 animal worker/neon counters %u/%u/%u",
          c->r19.ai.animal_worker_runs, c->r19.ai.neon_runs,
          c->r19.ai.neon_last_us);
    CHECK((int32_t)c->af.ff.dx_eye ==
              (int32_t)c->af.ff.eye_cx - (int32_t)c->af.ff.head_cx &&
          (int32_t)c->af.ff.dy_eye ==
              (int32_t)c->af.ff.eye_cy - (int32_t)c->af.ff.head_cy,
          "R19 animal offset is not P0-anchored");

    /* P4 writeback through the Hook #5 CPU0 apply path. */
    for (i = 0u; i < 8u; i++) before[i] = af_get16(animal + 0x10u +
                                                   0x74u + 2u * i);
    CHECK(z8p_r19_animal_try_apply(c, animal, c->af.ff.cv) == 1,
          "R19 animal worker P4 apply failed");
    CHECK(af_get16(animal + 0x10u + 0x74u) ==
              (uint16_t)(4385 + (int32_t)c->af.ff.dx_eye) &&
          af_get16(animal + 0x10u + 0x76u) ==
              (uint16_t)(2605 + (int32_t)c->af.ff.dy_eye),
          "R19 animal worker P4 centre not written");
    CHECK(af_get16(animal + 0x10u + 0x78u) == before[2] &&
          af_get16(animal + 0x10u + 0x7Au) == before[3] &&
          af_get16(animal + 0x10u + 0x7Cu) == before[4] &&
          af_get16(animal + 0x10u + 0x7Eu) == before[5],
          "R19 animal worker touched P4 w/h/score/flag");
    CHECK(c->r19.ai.animal_write_p4 == 1u && c->r19.ai.animal_write_p0 == 0u,
          "R19 animal worker write counters %u/%u",
          c->r19.ai.animal_write_p4, c->r19.ai.animal_write_p0);

    /* mode==0 Human immunity through the CPU0 entry: no publish, no write. */
    {
        uint32_t calls0 = c->r19.ai.animal_mode_calls;
        uint32_t writes0 = c->r19.ai.animal_write_p4 +
                           c->r19.ai.animal_write_p0;
        put32(animal + 0x00u, 0u);
        CHECK(z8p_r19_animal_cpu0(c, animal) == 0,
              "R19 animal cpu0 accepted mode 0");
        CHECK(c->r19.ai.animal_mode_calls == calls0 &&
              c->r19.ai.animal_write_p4 + c->r19.ai.animal_write_p0 ==
                  writes0,
              "R19 animal mode 0 changed state");
    }
    printf("R19 animal worker PASS P0 crop anchor, real NEON, P4 writeback, "
           "mode0 immunity\n");
}

/* R19: only P1.cx/cy (rec+0x38..0x3B) may change on a highres_body write. */
static int diff_is_p1_centre_only(const uint8_t *a, const uint8_t *b)
{
    uint32_t i;
    for (i = 0u; i < Z8P_RESULT_BYTES; i++) {
        if (a[i] == b[i]) continue;
        if (i < 0x10u + 0x38u || i >= 0x10u + 0x3Cu) return 0;
    }
    return 1;
}

static void make_p1_animal_result(uint8_t *r, uint16_t p1cx, uint16_t p1cy,
                                  uint16_t p1w, uint16_t p1h,
                                  uint32_t p1score)
{
    uint32_t rec;
    uint8_t *p;

    /* P0/P4 inactive, P1 active.  make_body_result sets every descriptor
     * flag=1, which is exactly the Run #28 `P0/P4 flag=1, P1 flag=0` shape. */
    make_body_result(r, 0u, 0u, 0u, 0u, 0u);
    put32(r + 0x00u, 1u);                 /* mode 1: Animal              */
    put32(r + 0x04u, 1234u);              /* result seq                  */
    put32(r + 0x10u + 0x10u, 2u);         /* rec0.type  == 2             */
    put32(r + 0x10u + 0x14u, 2u);         /* rec0.class == 2             */
    put32(r + 0x10u + 0x18u, 1u);         /* rec0.valid != 0             */
    for (rec = 0u; rec < 4u; rec++) {
        p = r + 0x10u + (uint64_t)rec * 0x100u;
        put16(p + 0x2Eu, 1u);             /* P0 flag=1 (inactive)        */
        put16(p + 0x7Eu, 1u);             /* P4 flag=1 (inactive)        */
        put16(p + 0x42u, 1u);             /* P1 flag=1 (empty default)   */
    }
    p = r + 0x10u;
    put16(p + 0x38u, p1cx);
    put16(p + 0x3Au, p1cy);
    put16(p + 0x3Cu, p1w);
    put16(p + 0x3Eu, p1h);
    put16(p + 0x40u, (uint16_t)p1score);
    put16(p + 0x42u, 0u);                 /* P1 active                   */
}

/* Phase R19 acceptance: Fix #1 (a rejected mode==2 must never refresh the
 * Bird priority and block mode==1/class==2) and Feature #3 (P1 highres_body
 * crop -> real NEON Slim -> P1.cx/cy-only writeback, 45% clamp, mode 0
 * immunity). */
static void test_r19_fix1_highres_body(void)
{
    static uint8_t bird[Z8P_RESULT_BYTES];
    static uint8_t rejected[Z8P_RESULT_BYTES];
    static uint8_t animal[Z8P_RESULT_BYTES];
    static uint8_t cur[Z8P_RESULT_BYTES];
    static uint8_t pre[Z8P_RESULT_BYTES];
    static uint8_t both[Z8P_RESULT_BYTES];
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    uint16_t cx, cy, w, h;
    uint32_t score, src, seq, rx0, ry0, rw, rh;
    uint32_t t0, calls0, writes0;
    const uint16_t p1cx = 4414u, p1cy = 2623u;
    const uint16_t p1w = 700u, p1h = 400u;

    reset_probe_state();
    make_d2_r_pattern();
    alloc_frames();
    setup_chain();
    c->cntfrq = 62500000ull;
    z8p_test_cv = 1000000000ull;

    /* 1) A genuinely active mode-2 Bird frame owns latest_box. */
    make_active_result(bird, 4385u, 2605u, 300u, 216u, 900u);
    z8p_result_hook(bird, NULL);
    CHECK(c->latest_box_valid == 1u && c->r19.latest_box_mode == 2u &&
          c->latest_box_seq == 1u,
          "R19 fix1 active bird latch valid/mode/seq=%u/%u/%u",
          c->latest_box_valid, c->r19.latest_box_mode, c->latest_box_seq);
    t0 = (uint32_t)c->latest_box_cv;

    /* 2) 200 ms later a REJECTED mode-2 frame (bad header, class 6) arrives.
     * R17 published it and refreshed the 100 ms Bird priority; R19 must not. */
    z8p_test_cv += 12500000ull;           /* 200 ms at 62.5 MHz */
    memcpy(rejected, bird, sizeof(rejected));
    put32(rejected + 0x08u, 0u);          /* header mismatch */
    put32(rejected + 0x10u + 0x14u, 6u);  /* class 6, not Bird class 1 */
    z8p_result_hook(rejected, NULL);
    CHECK(c->latest_box_valid == 1u && c->r19.latest_box_mode == 2u &&
          (uint32_t)c->latest_box_cv == t0 && c->latest_box_seq == 1u,
          "R19 fix1 rejected mode2 refreshed latest_box cv/seq=%llu/%u",
          (unsigned long long)c->latest_box_cv, c->latest_box_seq);

    /* 3) The valid mode-1/class-2 P1 frame must now win the latch: the stale
     * Bird priority has expired and the rejected frame did not renew it. */
    make_p1_animal_result(animal, p1cx, p1cy, p1w, p1h, 900u);
    z8p_result_hook(animal, NULL);        /* Hook #1 never publishes mode 1 */
    CHECK(c->r19.latest_box_mode == 2u && (uint32_t)c->latest_box_cv == t0,
          "R19 fix1 Hook#1 published a mode-1 frame");
    (void)z8p_r19_animal_cpu0(c, animal); /* Hook #5 publishes mode 1 */
    CHECK(c->latest_box_valid == 1u && c->r19.latest_box_mode == 1u &&
          af_get16(c->latest_box_result) == 1u,          "R19 fix1 mode1 class2 did not latch (mode=%u)",
          c->r19.latest_box_mode);
    CHECK(c->latest_box_cv == z8p_test_cv,
          "R19 fix1 mode1 latch cv stale");

    /* 4) CPU1 NEON Bird Slim must consume the P1 highres_body ROI. */
    CHECK(z8p_crop_roi_geom(p1cx, p1cy, p1w, p1h,
                            &rx0, &ry0, &rw, &rh) == 1, "R19 P1 ROI geom");
    CHECK(rw > 96u && rh > 64u,
          "R19 P1 forced-ROI %ux%u is still the small crop", rw, rh);
    fill_frames_roi_from_cr1(rx0, ry0, rw, rh);
    CHECK(z8p_af_slim_step(c) == 1, "R19 P1 Slim run failed");
    CHECK(c->af.ff.valid == 1u && (c->af.ff.seq & 1u) == 0u &&
          c->af.ff.animal == 1u && c->af.ff.src_slot == Z8P_AF_SRC_P1_ANIMAL,
          "R19 P1 ff valid=%u animal=%u src=%u", c->af.ff.valid,
          c->af.ff.animal, c->af.ff.src_slot);
    CHECK(c->af.ff.head_cx == p1cx && c->af.ff.head_cy == p1cy &&
          c->af.ff.head_w == p1w && c->af.ff.head_h == p1h,
          "R19 P1 anchor %u/%u %ux%u", c->af.ff.head_cx, c->af.ff.head_cy,
          c->af.ff.head_w, c->af.ff.head_h);
    CHECK(c->r19.ai.animal_worker_runs == 1u && c->r19.animal.p1_runs == 1u &&
          c->r19.ai.neon_runs == 1u,
          "R19 P1 counters worker/p1/neon=%u/%u/%u",
          c->r19.ai.animal_worker_runs, c->r19.animal.p1_runs,
          c->r19.ai.neon_runs);
    CHECK(c->af.last_infer_us == c->r19.ai.neon_last_us,
          "R19 P1 last_infer_us=%u neon_last_us=%u",
          c->af.last_infer_us, c->r19.ai.neon_last_us);
    CHECK(c->r19.ai.crc_skips == 0u, "R19 P1 first-run crc_skips=%u",
          c->r19.ai.crc_skips);

    /* 5) Second inference reuses the immutable model -> crc_skips advances. */
    z8p_test_cv += 1000000ull;
    CHECK(z8p_af_slim_step(c) == 1, "R19 P1 second Slim run failed");
    CHECK(c->r19.ai.neon_runs == 2u && c->r19.ai.crc_skips == 1u &&
          c->r19.animal.p1_runs == 2u,
          "R19 P1 second-run neon/crc/p1=%u/%u/%u",
          c->r19.ai.neon_runs, c->r19.ai.crc_skips, c->r19.animal.p1_runs);

    /* 6) P1.cx/cy-only writeback through Hook #5. */
    memcpy(cur, animal, sizeof(cur));
    memcpy(pre, cur, sizeof(pre));
    CHECK(z8p_r19_animal_try_apply(c, cur, c->af.ff.cv) == 1,
          "R19 P1 apply failed");
    CHECK(diff_is_p1_centre_only(pre, cur),
          "R19 P1 writeback escaped P1.cx/cy");
    CHECK(af_get16(cur + 0x10u + 0x38u) ==
              (uint16_t)(p1cx + (int32_t)c->af.ff.dx_eye) &&
          af_get16(cur + 0x10u + 0x3Au) ==
              (uint16_t)(p1cy + (int32_t)c->af.ff.dy_eye),
          "R19 P1 centre %u,%u want %u,%u",
          af_get16(cur + 0x10u + 0x38u), af_get16(cur + 0x10u + 0x3Au),
          (unsigned)(p1cx + (int32_t)c->af.ff.dx_eye),
          (unsigned)(p1cy + (int32_t)c->af.ff.dy_eye));
    CHECK(af_get16(cur + 0x10u + 0x3Cu) == p1w &&
          af_get16(cur + 0x10u + 0x3Eu) == p1h &&
          af_get16(cur + 0x10u + 0x40u) == 900u &&
          af_get16(cur + 0x10u + 0x42u) == 0u,
          "R19 P1 touched w/h/score/flag");
    CHECK(c->r19.animal.write_p1 == 1u && c->r19.ai.animal_write_p4 == 0u &&
          c->r19.ai.animal_write_p0 == 0u,
          "R19 P1 write counters %u/%u/%u", c->r19.animal.write_p1,
          c->r19.ai.animal_write_p4, c->r19.ai.animal_write_p0);

    /* 7) 45% shift clamp on P1.w/h. */
    memcpy(cur, animal, sizeof(cur));
    c->af.ff.dx_eye = (int16_t)400;       /* > 45% of 700 = 315 */
    CHECK(z8p_r19_animal_try_apply(c, cur, c->af.ff.cv) == 0,
          "R19 P1 45%% shift bound accepted dx=400");
    CHECK(c->r19.animal.write_p1 == 1u, "R19 P1 clamp wrote P1");

    /* 8) P0 anchors still win when active; P4 needs its P0 anchor. */
    memcpy(both, animal, sizeof(both));
    put16(both + 0x10u + 0x24u, 4000u);
    put16(both + 0x10u + 0x26u, 2400u);
    put16(both + 0x10u + 0x28u, 400u);
    put16(both + 0x10u + 0x2Au, 300u);
    put16(both + 0x10u + 0x2Cu, 900u);
    put16(both + 0x10u + 0x2Eu, 0u);
    CHECK(z8p_r19_animal_is_active(both, &cx, &cy, &w, &h, &score,
                                   &src, &seq) == 1 &&
          src == Z8P_AF_SRC_P0 && cx == 4000u && w == 400u,
          "R19 P1 stole priority from an active P0 (src=%u)", src);
    put16(both + 0x10u + 0x74u, 4100u);
    put16(both + 0x10u + 0x76u, 2420u);
    put16(both + 0x10u + 0x78u, 90u);
    put16(both + 0x10u + 0x7Au, 80u);
    put16(both + 0x10u + 0x7Cu, 900u);
    put16(both + 0x10u + 0x7Eu, 0u);
    CHECK(z8p_r19_animal_is_active(both, NULL, NULL, NULL, NULL, NULL,
                                   &src, NULL) == 1 && src == Z8P_AF_SRC_P4,
          "R19 P4 did not win over P0 (src=%u)", src);
    /* P4 alone, with P0 inactive: rejected (no head anchor), never P1. */
    put16(both + 0x10u + 0x2Eu, 1u);
    CHECK(z8p_r19_animal_is_active(both, NULL, NULL, NULL, NULL, NULL,
                                   &src, NULL) == 0,
          "R19 P4 without P0 anchor was accepted");

    /* 9) Strict mode==0 immunity: no publish, no write, no counter change. */
    calls0 = c->r19.ai.animal_mode_calls;
    writes0 = c->r19.animal.write_p1 + c->r19.ai.animal_write_p4 +
              c->r19.ai.animal_write_p0;
    {
        uint32_t mode0 = c->r19.latest_box_mode;
        memcpy(cur, animal, sizeof(cur));
        put32(cur + 0x00u, 0u);
        CHECK(z8p_r19_animal_try_apply(c, cur, c->af.ff.cv) == 0,
              "R19 P1 mode0 writeback accepted");
        CHECK(z8p_r19_animal_cpu0(c, cur) == 0,
              "R19 P1 mode0 cpu0 accepted");
        CHECK(c->r19.latest_box_mode == mode0,
              "R19 P1 mode0 changed latest_box mode");
    }
    CHECK(c->r19.ai.animal_mode_calls == calls0 &&
          c->r19.animal.write_p1 + c->r19.ai.animal_write_p4 +
              c->r19.ai.animal_write_p0 == writes0,
          "R19 P1 mode0 changed counters");

    printf("R19 fix1+P1 PASS rejected mode2 no-refresh -> mode1 class2 "
           "latch, P1 ROI %ux%u, NEON runs=%u crc_skips=%u, "
           "P1.cx/cy-only writeback+45%% clamp, mode0 immunity\n",
           rw, rh, c->r19.ai.neon_runs, c->r19.ai.crc_skips);
}


/* ------------------------------------------------------------------ */
/* Release 04.53.00: zero card FS emission, RAM logic unchanged        */
/* ------------------------------------------------------------------ */
#if !Z8P_CARD_LOGS_ENABLED
extern int z8p_boot_file_try(z8p_control_t *c);

static void test_rel0453_no_card_logs(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    uint32_t calls0 = g_card_fs_calls;

    CHECK(Z8P_CARD_LOGS_ENABLED == 0, "release flag is not active");
    CHECK(z8p_card_write("A:\\Z8BRAF.BIN", z8p_test_dma, 32u) == 0,
          "z8p_card_write wrote in release mode");

    c->af.veto_worker_alive = 1u;
    c->af.af_file_writes = 0u;
    CHECK(z8p_af_file_try(c) == 0, "z8p_af_file_try did not no-op");
    CHECK(c->af.af_file_writes == 0u, "AF file write counter advanced");

    c->l2.ready = 1u;
    c->l2.count = 7u;
    CHECK(z8p_l2_write(c) == 0, "z8p_l2_write did not no-op");
    CHECK(c->l2.writes == 0u, "l2 write counter advanced");

    c->b2p.ready = 1u;
    CHECK(z8p_b2_write(c) == 0, "z8p_b2_write did not no-op");
    CHECK(c->b2p.writes == 0u, "b2p write counter advanced");

    c->boot_ok = 0u;
    c->files_ok = 0u;
    c->files_fail = 0u;
    CHECK(z8p_boot_file_try(c) == 0, "BOOT writer did not no-op");
    CHECK(c->boot_ok == 0u && c->files_ok == 0u && c->files_fail == 0u,
          "BOOT status changed in release mode");

    CHECK(g_card_fs_calls == calls0,
          "release emitted %u card FS calls",
          (unsigned)(g_card_fs_calls - calls0));
}
#endif

int main(int argc, char **argv)
{
    if (argc < 5) {
        fprintf(stderr, "usage: %s <outdir> <af6b_parser.py> <python> "
                        "<l2_parser.py>\n", argv[0]);
        return 2;
    }
    g_outdir = argv[1];
    printf("stage6d_a3_af_host start outdir=%s\n", g_outdir);
#if !Z8P_CARD_LOGS_ENABLED
    /* Release 04.53.00 subset: Gear 2 (56x104), the AF activation/apply
     * path, Bird Slim and the Animal P1 path must be identical while no
     * card FS call is made. */
    test_activation_and_helpers();
    test_success_reference_and_apply();
    test_r14_gear2_clean_floor();
    test_l2_adapt_gears();
    test_r19_animal_worker();
    test_r19_fix1_highres_body();
    test_rel0453_no_card_logs();
    CHECK(g_card_fs_calls == 0u, "release AF run made %u card FS calls",
          (unsigned)g_card_fs_calls);
    printf("r20_clean_release_af checks=%d failures=%d %s\n",
           g_checks, g_failures, (g_failures == 0) ? "PASS" : "FAIL");
    return (g_failures == 0) ? 0 : 1;
#else
    test_activation_and_helpers();
    test_success_reference_and_apply();
    test_post_publish_flush();
    test_r19_animal_worker();
    test_r19_fix1_highres_body();
    test_body_only_promotion();
    test_oversized_and_source_mismatch();
    test_p3_and_body_recipes();
    test_body_worker_55pct();
    test_zoom_invariant_scaling();
    test_ema_smoothing();
    test_new_thresholds();
    test_gate_zero_writes();
    test_worker_rejections();
    test_ff_lifecycle_policy();
    test_veto_bypass();
    test_veto_k1();
    test_veto_k2_recipe_v();
    test_veto_spatial_stale();
    test_cross_core_forward_skew();
    test_veto_deactivation();
    test_veto_presuppression_latch();
    test_af_file(argv[2], argv[3], argv[1]);
    test_l2_pointer_guard();
    test_l2_boot_and_parse(argv[4], argv[3]);
    test_l2_state_changes();
    test_l2_milestone_writes(argv[4], argv[3]);
    test_l2_idle_write();
    test_l2_real_silicon_alignment(argv[4], argv[3]);
    test_l2_diag_fallback();
    test_l2_table09_guard();
    test_l2_adapt_gears();
    test_r7_gear_hysteresis();
    test_r14_gear2_clean_floor();
    test_r7_liveview_sampler();
    test_r11_eye56_sampler();
    test_r8_defocus_telemetry(argv[4], argv[3]);
    test_r8_cand26_rescue();
    test_r9_cand26_fixes();
    test_r10_tight_p3_yield();
    test_r14_large_bird_roi();
    test_r5_theme_color_state();
    test_r6_cand26_high_window();
    test_l2_r3_gear_capture(argv[4], argv[3]);
    test_l2_r3_a3_rate_limit();
    test_deadband_math();
    test_l2_60s_reserved_slots(argv[4], argv[3]);
    test_af6b_write2_gating();
    test_smp_spawn_jitter_stress();
    test_smp_stress();
    printf("stage6d_a3_af_host checks=%d failures=%d %s\n", g_checks,
           g_failures, (g_failures == 0) ? "PASS" : "FAIL");
    return (g_failures == 0) ? 0 : 1;
#endif
}
