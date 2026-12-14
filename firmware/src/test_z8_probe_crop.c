/*
 * Stage 6C-1 host ASan+UBSan crop test.
 *
 * Proves:
 *   - Run #4 CR1/CR2/CR3 are centre-origin (cx,cy), never cx+w/2/cy+h/2;
 *   - the exact shared integer eye back-projection;
 *   - z8p_sleep_ms(ms) dispatches ms*1000 to the tear-retry hook and is a
 *     no-op without a hook (the selector never busy-waits on cntvct);
 *   - the tear-free 2,1,0,3 selector catches a simulated DMA-changing row 2
 *     and switches cleanly to stable row 1;
 *   - when every candidate changes, the selector returns TEAR without
 *     selecting a torn row (the stable flag/row words are preserved).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#include "z8_probe.h"
#include "z8_probe_crop.h"
#include "z8ai_infer.h"

extern void (*z8p_test_wait_hook)(uint32_t us);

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

/* File/task stubs required by z8_probe.c; this test never writes a file. */
int z8p_host_fw_create(const char *p, uint32_t a) { (void)p; (void)a; return -1; }
int z8p_host_fw_close(int fd) { (void)fd; return -1; }
int z8p_host_fw_write(int fd, const void *b, uint32_t n, uint32_t *w)
{ (void)fd; (void)b; (void)n; if (w) *w = 0; return -1; }
int z8p_host_fw_remove(const char *p) { (void)p; return -1; }
void z8p_host_fw_clean(const void *b, uint32_t n) { (void)b; (void)n; }
void z8p_host_task_create(void *t, void (*f)(void *), uint32_t *p)
{ (void)t; (void)f; (void)p; }
void z8p_host_task_start(void *t, void *a) { (void)t; (void)a; }
void z8p_host_sleep(uint32_t ms) { (void)ms; }

/* ------------------------------------------------------------------ */
/* Geometry against the four real Run #4 capture headers               */
/* ------------------------------------------------------------------ */
static void test_geometry(void)
{
    static const struct {
        uint32_t cx, cy, w, h;
        uint32_t px, py, x0, y0;
    } cr[3] = {
        { 4385u, 2605u, 276u, 258u, 542u, 321u, 494u, 288u },
        { 4406u, 2680u, 276u, 234u, 545u, 330u, 496u, 298u },
        { 4547u, 2680u, 300u, 276u, 562u, 330u, 514u, 298u },
    };
    uint32_t i, px, py, x0, y0, px2, py2, x02, y02;

    for (i = 0u; i < 3u; i++) {
        CHECK(z8p_crop_geom(1024u, 680u, cr[i].cx, cr[i].cy,
                            cr[i].w, cr[i].h,
                            &px, &py, &x0, &y0) == 1,
              "CR%u geometry failed", i + 1u);
        CHECK(px == cr[i].px && py == cr[i].py &&
              x0 == cr[i].x0 && y0 == cr[i].y0,
              "CR%u got %u/%u/%u/%u expected %u/%u/%u/%u", i + 1u,
              px, py, x0, y0, cr[i].px, cr[i].py, cr[i].x0, cr[i].y0);
        /* Changing w/h by +100 must not move the crop: no +w/2, +h/2. */
        CHECK(z8p_crop_geom(1024u, 680u, cr[i].cx, cr[i].cy,
                            cr[i].w + 100u, cr[i].h + 100u,
                            &px2, &py2, &x02, &y02) == 1,
              "CR%u widened geometry failed", i + 1u);
        CHECK(px2 == px && py2 == py && x02 == x0 && y02 == y0,
              "CR%u w/h moved crop %u/%u/%u/%u", i + 1u, px2, py2, x02, y02);
        /* The historical wrong interpretation added the half-size. */
        CHECK(!(px == ((cr[i].cx + cr[i].w / 2u) * 1024u + 4140u) / 8280u),
              "CR%u still used +w/2", i + 1u);
        printf("center-origin CR%u PASS cx/cy=%u/%u x0/y0=%u/%u\n", i + 1u,
               cr[i].cx, cr[i].cy, x0, y0);
    }

    {
        uint32_t ex, ey;
        z8p_crop_eye_to_full(494u, 288u, 72, 68, &ex, &ey);
        CHECK(ex == 4213u && ey == 2476u,
              "eye back-projection %u/%u expected 4213/2476", ex, ey);
        z8p_crop_eye_to_full(494u, 288u, 114, 132, &ex, &ey);
        CHECK(ex == 4340u && ey == 2606u,
              "valid eye back-projection %u/%u expected 4340/2606", ex, ey);
        printf("eye integer back-projection PASS\n");
    }
}

/* ------------------------------------------------------------------ */
/* Simulated ISP DMA writer                                            */
/* ------------------------------------------------------------------ */
static uint8_t *g_y[4];
static uint8_t *g_uv[4];
static int g_mutate_mode;    /* 0=off, 1=row2 every wait, 2=all every wait */
static uint32_t g_wait_calls;
static uint32_t g_wait_bad_us;

static void mutate_wait(uint32_t us)
{
    uint32_t i;
    g_wait_calls++;
    if (us != 1000u) g_wait_bad_us++;
    if (g_mutate_mode == 1) {
        g_y[2][(uint64_t)(288u + 24u) * 1024u + 494u + 3u] ^= 0x5Au;
    } else if (g_mutate_mode == 2) {
        for (i = 0u; i < 4u; i++) {
            g_y[i][(uint64_t)(288u + 24u) * 1024u + 494u + 3u] ^= 0x5Au;
        }
    }
}

/* Stage 6C-1: prove z8p_sleep_ms() is the only tear gap and that it yields
 * via the host hook (the firmware path calls the stock Z8P_SLEEP). */
static uint32_t g_spy_calls;
static uint32_t g_spy_us;
static void sleep_spy(uint32_t us)
{
    g_spy_calls++;
    g_spy_us = us;
}

static void test_sleep_ms_dispatch(void)
{
    g_spy_calls = 0u;
    g_spy_us = 0u;
    z8p_test_wait_hook = sleep_spy;
    z8p_sleep_ms(1u);
    CHECK(g_spy_calls == 1u && g_spy_us == 1000u,
          "sleep_ms(1) hook calls=%u us=%u", g_spy_calls, g_spy_us);
    z8p_sleep_ms(3u);
    CHECK(g_spy_calls == 2u && g_spy_us == 3000u,
          "sleep_ms(3) hook calls=%u us=%u", g_spy_calls, g_spy_us);
    z8p_sleep_ms(0u);
    CHECK(g_spy_calls == 2u, "sleep_ms(0) dispatched");
    z8p_test_wait_hook = 0;
    z8p_sleep_ms(1u);                 /* must return immediately, no spin */
    CHECK(g_spy_calls == 2u, "sleep_ms without hook dispatched");
    printf("sleep_ms yielding dispatch PASS 1000/3000 us, 0 busy-wait\n");
}

static void alloc_frames(void)
{
    uint32_t i, r, c;
    for (i = 0u; i < 4u; i++) {
        uint8_t *ry = (uint8_t *)malloc(1024u * 680u + 31u);
        uint8_t *ruv = (uint8_t *)malloc(1024u * 340u + 31u);
        if (ry == NULL || ruv == NULL) {
            fprintf(stderr, "frame malloc\n");
            exit(2);
        }
        g_y[i] = (uint8_t *)(((uintptr_t)ry + 31u) & ~(uintptr_t)31u);
        g_uv[i] = (uint8_t *)(((uintptr_t)ruv + 31u) & ~(uintptr_t)31u);
        span_cover(g_y[i], 1024u * 680u);
        span_cover(g_uv[i], 1024u * 340u);
        for (r = 0u; r < 680u; r++) {
            for (c = 0u; c < 1024u; c++) {
                g_y[i][(uint64_t)r * 1024u + c] =
                    (uint8_t)(i * 17u + r * 3u + c * 5u);
            }
        }
        for (r = 0u; r < 340u; r++) {
            for (c = 0u; c < 1024u; c++) {
                g_uv[i][(uint64_t)r * 1024u + c] =
                    (uint8_t)(i * 29u + r * 7u + c * 11u);
            }
        }
    }
}

static void setup_chain(void)
{
    uintptr_t cb = (uintptr_t)z8p_test_ctx;
    uint32_t i;
    memset(z8p_test_ctx, 0, sizeof(z8p_test_ctx));
    *(uint64_t *)(z8p_test_ctx + 0x98u + 0x48u) = cb + 0x168u;
    *(uint64_t *)(z8p_test_ctx + 0x98u + 0x80u) = cb + 0x1E8u;
    for (i = 0u; i < 4u; i++) {
        *(uint64_t *)(z8p_test_ctx + 0x168u + 8u * i) =
            (uint64_t)(uintptr_t)g_y[i];
        *(uint64_t *)(z8p_test_ctx + 0x1E8u + 8u * i) =
            (uint64_t)(uintptr_t)g_uv[i];
    }
}

static void test_tear_selector(void)
{
    z8p_chain_t ch;
    uint32_t retries, reject;

    alloc_frames();
    setup_chain();
    z8p_test_wait_hook = 0;
    g_mutate_mode = 0;
    g_wait_calls = 0u;
    z8p_test_civac_calls = 0u;
    z8p_test_civac_bytes = 0u;
    retries = reject = 0u;
    CHECK(z8p_chain_select_stable(z8p_test_ctx, sizeof(z8p_test_ctx),
                                  z8p_test_span_ok, 494u, 288u, &ch,
                                  &retries, &reject) == 0,
          "stable baseline rejected status=%u", ch.status);
    CHECK(ch.status == Z8P_CHAIN_OK && ch.row == 2u,
          "baseline did not pick row 2 (status=%u row=%u)", ch.status,
          ch.row);
    CHECK(retries == 0u && reject == 0u, "baseline tear counters");
    CHECK((ch.flags & Z8P_CROP_FLAG_STABLE) != 0u, "stable flag missing");
    CHECK(z8p_test_civac_calls == 2u && z8p_test_civac_bytes == 2u * 65536u,
          "baseline invalidation %u/%u", z8p_test_civac_calls,
          z8p_test_civac_bytes);
    printf("tear selector baseline row 2 PASS\n");

    /* The active DMA row 2 changes on every 1 ms wait. */
    setup_chain();
    g_mutate_mode = 1;
    g_wait_calls = 0u;
    g_wait_bad_us = 0u;
    retries = reject = 0u;
    z8p_test_wait_hook = mutate_wait;
    CHECK(z8p_chain_select_stable(z8p_test_ctx, sizeof(z8p_test_ctx),
                                  z8p_test_span_ok, 494u, 288u, &ch,
                                  &retries, &reject) == 0,
          "row2->row1 switch failed status=%u", ch.status);
    CHECK(ch.row == 1u, "selector kept torn row %u", ch.row);
    CHECK(retries == 1u && reject == 0u,
          "switch counters retries=%u reject=%u", retries, reject);
    CHECK(g_wait_calls == 2u, "switch waits=%u", g_wait_calls);
    CHECK(g_wait_bad_us == 0u, "switch used a non-1000 us gap (%u)",
          g_wait_bad_us);
    printf("tear selector row2->row1 PASS retries=%u sleep_ms(1)\n", retries);

    /* Every candidate changes on every wait: no row may be selected. */
    setup_chain();
    g_mutate_mode = 2;
    g_wait_calls = 0u;
    g_wait_bad_us = 0u;
    retries = reject = 0u;
    CHECK(z8p_chain_select_stable(z8p_test_ctx, sizeof(z8p_test_ctx),
                                  z8p_test_span_ok, 494u, 288u, &ch,
                                  &retries, &reject) != 0,
          "all-tear selector returned success");
    CHECK(ch.status == Z8P_CHAIN_ERR_TEAR, "all-tear status=%u", ch.status);
    CHECK(retries == 4u && reject == 1u,
          "all-tear counters retries=%u reject=%u", retries, reject);
    CHECK(g_wait_calls == 4u, "all-tear waits=%u", g_wait_calls);
    CHECK(g_wait_bad_us == 0u, "all-tear used a non-1000 us gap (%u)",
          g_wait_bad_us);
    CHECK((ch.flags & Z8P_CROP_FLAG_STABLE) == 0u,
          "torn row marked STABLE flags=0x%X", ch.flags);
    CHECK(ch.status == Z8P_CHAIN_ERR_TEAR,
          "torn selection not reported as TEAR status=%u", ch.status);
    printf("tear selector all-row reject PASS retries=%u reject=%u "
           "sleep_ms(1)\n", retries, reject);
    z8p_test_wait_hook = 0;
}

/* ------------------------------------------------------------------ */
/* Stage 6F-b4: VetoNet-64 Box-Scaled 2.0x 64x64 cropper               */
/* ------------------------------------------------------------------ */
#define VETO_REF_BIN "build6g/veto_crop_ref.bin"
#define VETO_REF_REC 0xC0u
#define VETO_REF_HDR 0x100u
#define VETO_REF_COUNT 6u

extern int z8ai_infer_guarded(const uint8_t *model, size_t model_len,
                              const uint8_t *rgb_u8, int32_t *out_int32_q12,
                              uint8_t *scratch, size_t scratch_len,
                              z8ai_trace_t *trace, uint32_t flags);
extern const unsigned char z8_probe_veto_blob[];

static uint32_t ref_u32(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static int32_t ref_i32(const uint8_t *p)
{
    return (int32_t)ref_u32(p);
}

/* Paste one 96x64 container into a neutral 1024x680 preview frame at its own
 * stored origin, with a 32-pixel edge-replicated apron (the same synthetic
 * frame veto_crop_ref.py uses). */
static void build_veto_frame(uint8_t *fy, uint8_t *fuv, const uint8_t *cr,
                             uint32_t fx0, uint32_t fy0)
{
    const uint8_t *cy = cr + Z8P_CROP_Y_OFF;
    const uint8_t *cuv = cr + Z8P_CROP_UV_OFF;
    int32_t r, c;

    memset(fy, 16, 1024u * 680u);
    memset(fuv, 128, 1024u * 340u);
    for (r = -32; r < 96; r++) {
        for (c = -32; c < 128; c++) {
            int32_t sr = r < 0 ? 0 : (r > 63 ? 63 : r);
            int32_t sc = c < 0 ? 0 : (c > 95 ? 95 : c);
            fy[(uint64_t)(fy0 + r) * 1024u + fx0 + c] = cy[sr * 96 + sc];
        }
    }
    for (r = -16; r < 48; r++) {
        for (c = -16; c < 112; c++) {
            int32_t sr = r < 0 ? 0 : (r > 31 ? 31 : r);
            int32_t sc = c < 0 ? 0 : (c > 95 ? 95 : c);
            fuv[(uint64_t)(fy0 / 2u + r) * 1024u + fx0 + c] =
                cuv[sr * 96 + sc];
        }
    }
}

static void test_veto_crop_64(void)
{
    FILE *f;
    long n;
    uint8_t *man, *rgb_all, *cr = NULL;
    uint8_t *fy = NULL, *fuv = NULL;
    uint8_t out[Z8P_VETO_RGB_BYTES];
    uint32_t count, rgb_bytes, crc, i, calls0, bytes0;
    uint32_t worst = 0u;
    int32_t total_diff_bytes = 0;

    f = fopen(VETO_REF_BIN, "rb");
    if (f == NULL) {
        fprintf(stderr, "cannot open %s\n", VETO_REF_BIN);
        exit(2);
    }
    fseek(f, 0, SEEK_END);
    n = ftell(f);
    rewind(f);
    if (n <= 0) {
        fprintf(stderr, "empty %s\n", VETO_REF_BIN);
        exit(2);
    }
    man = (uint8_t *)malloc((size_t)n);
    if (man == NULL || fread(man, 1, (size_t)n, f) != (size_t)n) {
        fprintf(stderr, "read %s\n", VETO_REF_BIN);
        exit(2);
    }
    fclose(f);

    CHECK(memcmp(man, "Z8VREF64", 8) == 0, "veto ref magic");
    CHECK(ref_u32(man + 0x08) == 1u, "veto ref version");
    count = ref_u32(man + 0x0C);
    rgb_bytes = ref_u32(man + 0x10);
    CHECK(count == VETO_REF_COUNT, "veto ref count=%u", count);
    CHECK(rgb_bytes == Z8P_VETO_RGB_BYTES, "veto ref rgb_bytes=%u",
          rgb_bytes);
    CHECK((size_t)n == VETO_REF_HDR + (size_t)count * VETO_REF_REC +
                        (size_t)count * rgb_bytes,
          "veto ref file size %ld", n);
    CHECK(ref_i32(man + 0x14) == Z8P_AF_VETO_MARGIN_MIN,
          "veto ref margin_min=%d", ref_i32(man + 0x14));
    rgb_all = man + VETO_REF_HDR + count * VETO_REF_REC;
    crc = z8p_crc32(rgb_all, count * Z8P_VETO_RGB_BYTES);
    CHECK(crc == ref_u32(man + 0x18), "veto ref rgb crc 0x%08X != 0x%08X",
          crc, ref_u32(man + 0x18));

    fy = (uint8_t *)malloc(1024u * 680u + 31u);
    fuv = (uint8_t *)malloc(1024u * 340u + 31u);
    cr = (uint8_t *)malloc(Z8P_CROP_TOTAL);
    if (fy == NULL || fuv == NULL || cr == NULL) {
        fprintf(stderr, "veto frame malloc\n");
        exit(2);
    }

    for (i = 0u; i < count; i++) {
        const uint8_t *rec = man + VETO_REF_HDR + i * VETO_REF_REC;
        const char *path = (const char *)(const void *)rec;
        const uint8_t *ref = rgb_all + i * Z8P_VETO_RGB_BYTES;
        uint32_t fx0 = ref_u32(rec + 0x60), fy0 = ref_u32(rec + 0x64);
        uint32_t bx = ref_u32(rec + 0x68), by = ref_u32(rec + 0x6C);
        uint32_t bw = ref_u32(rec + 0x70), bh = ref_u32(rec + 0x74);
        uint32_t epx = ref_u32(rec + 0x78), epy = ref_u32(rec + 0x7C);
        uint32_t ex0 = ref_u32(rec + 0x80), ey0 = ref_u32(rec + 0x84);
        uint32_t eside = ref_u32(rec + 0x88);
        int32_t el0 = ref_i32(rec + 0x8C), el1 = ref_i32(rec + 0x90);
        int32_t logits[2] = { 0, 0 };
        uint32_t px = 0u, py = 0u, x0 = 0u, y0 = 0u, side = 0u;
        uint32_t d, refmax = 0u;
        int32_t ndiff = 0;
        int rc;

        f = fopen(path, "rb");
        if (f == NULL) {
            fprintf(stderr, "cannot open %s\n", path);
            exit(2);
        }
        if (fread(cr, 1, Z8P_CROP_TOTAL, f) != Z8P_CROP_TOTAL) {
            fprintf(stderr, "short read %s\n", path);
            exit(2);
        }
        fclose(f);
        CHECK(memcmp(cr, "Z8BRCROP", 8) == 0, "%s magic", path);

        CHECK(z8p_veto_geom_64((uint16_t)bx, (uint16_t)by, (uint16_t)bw,
                               (uint16_t)bh, &px, &py, &x0, &y0, &side) == 1,
              "%s veto geom failed", path);
        CHECK(px == epx && py == epy && x0 == ex0 && y0 == ey0 &&
              side == eside,
              "%s veto geom %u/%u/%u/%u/%u expected %u/%u/%u/%u/%u", path,
              px, py, x0, y0, side, epx, epy, ex0, ey0, eside);
        CHECK((x0 & 1u) == 0u && (y0 & 1u) == 0u && (side & 1u) == 0u,
              "%s veto ROI not NV12-even %u/%u/%u", path, x0, y0, side);

        build_veto_frame(fy, fuv, cr, fx0, fy0);
        memset(out, 0xAA, sizeof(out));
        calls0 = z8p_test_civac_calls;
        bytes0 = z8p_test_civac_bytes;
        CHECK(z8p_veto_crop_64(fy, fuv, 1024u, 680u, 1024u,
                               (uint16_t)bx, (uint16_t)by, (uint16_t)bw,
                               (uint16_t)bh, out) == 0,
              "%s veto crop failed", path);
        CHECK(z8p_test_civac_calls - calls0 == 2u &&
              z8p_test_civac_bytes - bytes0 ==
                  side * 1024u + (side / 2u) * 1024u,
              "%s veto invalidate calls=%u bytes=%u (expect 2/%u)", path,
              z8p_test_civac_calls - calls0, z8p_test_civac_bytes - bytes0,
              side * 1024u + (side / 2u) * 1024u);

        for (d = 0u; d < Z8P_VETO_RGB_BYTES; d++) {
            int diff = (int)out[d] - (int)ref[d];
            uint32_t ad = (uint32_t)(diff < 0 ? -diff : diff);
            if (ad != 0u) ndiff++;
            if (ad > refmax) refmax = ad;
        }
        if (refmax > worst) worst = refmax;
        total_diff_bytes += ndiff;
        CHECK(refmax <= 2u, "%s RGB max_abs_diff=%u > 2", path, refmax);

        rc = z8ai_infer_guarded(z8_probe_veto_blob, Z8P_VETO_BYTES, out,
                                logits, z8p_test_scratch, Z8P_SCRATCH_BYTES,
                                0, 0);
        CHECK(rc == 0, "%s veto infer rc=%d", path, rc);
        CHECK(logits[0] == el0 && logits[1] == el1,
              "%s veto logits %d/%d expected %d/%d", path, logits[0],
              logits[1], el0, el1);
        CHECK(((logits[0] - logits[1]) < Z8P_AF_VETO_MARGIN_MIN) ==
              ((el0 - el1) < Z8P_AF_VETO_MARGIN_MIN),
              "%s veto decision differs", path);
        printf("veto crop %s PASS geom=%u,%u,%u side=%u rgb_maxdiff=%u "
               "n=%d logits=%d/%d margin=%d\n", path, ex0, ey0, px, side,
               refmax, (int)ndiff, logits[0], logits[1], logits[0] - logits[1]);
    }

    /* Chunked invalidation: the largest allowed ROI (680 rows) is 0xAA000
     * bytes of Y, i.e. two <= 0x80000 calls plus one UV call. */
    {
        uint32_t calls, bytes, px, py, x0, y0, side;
        memset(fy, 16, 1024u * 680u);
        memset(fuv, 128, 1024u * 340u);
        CHECK(z8p_veto_geom_64(4140u, 2760u, 8270u, 5510u, &px, &py,
                               &x0, &y0, &side) == 1,
              "max ROI geom failed");
        CHECK(side == 680u, "max ROI side=%u", side);
        calls = z8p_test_civac_calls;
        bytes = z8p_test_civac_bytes;
        CHECK(z8p_veto_crop_64(fy, fuv, 1024u, 680u, 1024u, 4140u, 2760u,
                               8270u, 5510u, out) == 0,
              "max ROI crop failed");
        CHECK(z8p_test_civac_calls - calls == 3u,
              "max ROI invalidate calls=%u (expect 3 chunked)",
              z8p_test_civac_calls - calls);
        CHECK(z8p_test_civac_bytes - bytes ==
              680u * 1024u + 340u * 1024u,
              "max ROI invalidate bytes=%u", z8p_test_civac_bytes - bytes);
    }

    /* Argument rejection: undersized frame, zero box, null buffers. */
    CHECK(z8p_veto_crop_64(fy, fuv, 1023u, 680u, 1024u, 4385u, 2605u, 276u,
                           258u, out) == -1, "undersized src_w accepted");
    CHECK(z8p_veto_crop_64(fy, fuv, 1024u, 680u, 1023u, 4385u, 2605u, 276u,
                           258u, out) == -1, "short stride accepted");
    CHECK(z8p_veto_crop_64(fy, fuv, 1024u, 680u, 1024u, 4385u, 2605u, 0u,
                           258u, out) == -1, "zero box accepted");
    CHECK(z8p_veto_crop_64(NULL, fuv, 1024u, 680u, 1024u, 4385u, 2605u,
                           276u, 258u, out) == -1, "null Y accepted");
    CHECK(z8p_veto_crop_64(fy, fuv, 1024u, 680u, 1024u, 8279u, 5519u,
                           4000u, 4000u, out) == 0,
          "in-frame clamped ROI rejected");
    printf("veto crop Stage 6F-b4 PASS 6 real crops rgb_maxdiff=%u "
           "diff_bytes=%d chunked_invalidate=3\n", worst, (int)total_diff_bytes);

    free(man);
    free(cr);
    free(fy);
    free(fuv);
}

int main(void)
{
    printf("stage6c1_crop_host start\n");
    test_sleep_ms_dispatch();
    test_geometry();
    test_tear_selector();
    test_veto_crop_64();
    printf("stage6c1_crop_host checks=%d failures=%d %s\n", g_checks,
           g_failures, (g_failures == 0) ? "PASS" : "FAIL");
    return (g_failures == 0) ? 0 : 1;
}
