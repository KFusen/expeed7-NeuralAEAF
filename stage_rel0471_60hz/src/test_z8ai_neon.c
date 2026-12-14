/*
 * Stage 5A-1 parity + speed harness for the ARMv8.0 integer NEON Z8AI kernel.
 *
 * The same source is built twice:
 *   - x86_64 host ASan+UBSan: exercises the scalar fallback of
 *     z8ai_infer_neon.c (there is no NEON on x86) against the reference
 *     z8ai_infer.c, plus the whole probe/parser pipeline.
 *   - aarch64 (qemu-aarch64 user mode): exercises the real NEON kernels
 *     against the reference scalar kernel, asserts max_abs_diff == 0 and
 *     measures the relative throughput.
 *
 * The reference and NEON entry points are linked side by side by compiling
 * z8ai_infer_neon.c with -DZ8AI_NEON_NAMESPACE (renames to *_neon).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>

#include "z8ai_infer.h"

extern const unsigned char z8_probe_slim_blob[];
extern const unsigned char z8_probe_tile[];
extern const unsigned char z8_probe_veto_blob[];
extern const unsigned char z8_probe_land5_blob[];

int z8ai_infer_guarded(const uint8_t *model, size_t model_len,
                       const uint8_t *rgb_u8, int32_t *out_int32_q12,
                       uint8_t *scratch, size_t scratch_len,
                       z8ai_trace_t *trace, uint32_t flags);

int z8ai_infer_neon(const uint8_t *model, size_t model_len,
                    const uint8_t *rgb_u8, int32_t *out_int32_q12,
                    uint8_t *scratch, size_t scratch_len, z8ai_trace_t *trace);
int z8ai_validate_neon(const uint8_t *model, size_t model_len,
                       z8ai_info_t *info);

#define SLIM_BYTES 41096u
#define TILE_BYTES 18432u
#define IN_W 96
#define IN_H 64
#define IN_C 3
#define NEG_SLIM_CRC 0x084F2EA9u

#define NTILES 18
#define OUT_DIM 82

/* Stage 6F-b4 VetoNet-64: 64x64 RGB888 -> 2 logits, 32 KiB scratch. */
#define VETO_BYTES 23488u
#define VETO_IN_BYTES 12288u
#define VETO_OUT_DIM 2
#define VETO_TILES 18
#define VETO_REAL 6
#define LAND5_BYTES 5936u

static uint8_t g_vtiles[VETO_TILES][VETO_IN_BYTES];
static uint8_t g_vreal[VETO_REAL][VETO_IN_BYTES];
static int32_t g_vreal_logits[VETO_REAL][2];
static int g_vreal_loaded;

static uint32_t crc_table[256];
static uint8_t g_tiles[NTILES][TILE_BYTES];
static const char *g_tile_name[NTILES] = {
    "probe_tile(samples.bin[0])",
    "zeros",
    "saturation_255",
    "mid_128",
    "alt_0_255",
    "alt_255_0",
    "checker_16",
    "grad_x",
    "grad_y",
    "rand_seed_1",
    "rand_seed_2",
    "rand_seed_deadbeef",
    "rand_binary_0_1",
    "rand_sat_254_255",
    "rgb_ramp",
    "impulse_0_0",
    "impulse_center_border",
    "rand_low_nibble",
};

static void crc_init(void)
{
    uint32_t i, k;
    for (i = 0; i < 256u; i++) {
        uint32_t c = i;
        for (k = 0; k < 8u; k++) {
            c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
        }
        crc_table[i] = c;
    }
}

static uint32_t crc32_of(const void *data, size_t len)
{
    const uint8_t *p = (const uint8_t *)data;
    uint32_t c = 0xFFFFFFFFu;
    size_t i;
    for (i = 0; i < len; i++) {
        c = (c >> 8) ^ crc_table[(c ^ p[i]) & 0xFFu];
    }
    return ~c;
}

static uint32_t g_rng;

static uint32_t xs32(void)
{
    uint32_t x = g_rng;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    g_rng = x;
    return x;
}

static void build_tiles(void)
{
    size_t i;
    int y;
    int x;
    int c;

    memcpy(g_tiles[0], z8_probe_tile, TILE_BYTES);

    memset(g_tiles[1], 0, TILE_BYTES);
    memset(g_tiles[2], 255, TILE_BYTES);
    memset(g_tiles[3], 128, TILE_BYTES);

    for (i = 0; i < TILE_BYTES; i++) {
        g_tiles[4][i] = (uint8_t)((i & 1u) ? 255u : 0u);
        g_tiles[5][i] = (uint8_t)((i & 1u) ? 0u : 255u);
    }

    for (y = 0; y < IN_H; y++) {
        for (x = 0; x < IN_W; x++) {
            for (c = 0; c < IN_C; c++) {
                size_t o = ((size_t)y * IN_W + (size_t)x) * IN_C + (size_t)c;
                int bx = x >> 4;
                int by = y >> 4;
                g_tiles[6][o] = (uint8_t)((((bx + by) & 1) ? 240 : 15));
                g_tiles[7][o] = (uint8_t)((x * 255) / (IN_W - 1));
                g_tiles[8][o] = (uint8_t)((y * 255) / (IN_H - 1));
                g_tiles[14][o] = (c == 0) ? (uint8_t)((x * 255) / (IN_W - 1))
                                : (c == 1) ? (uint8_t)((y * 255) / (IN_H - 1))
                                           : (uint8_t)(255 - ((x * 255) / (IN_W - 1)));
            }
        }
    }

    g_rng = 1u;
    for (i = 0; i < TILE_BYTES; i++) g_tiles[9][i] = (uint8_t)(xs32() >> 24);
    g_rng = 2u;
    for (i = 0; i < TILE_BYTES; i++) g_tiles[10][i] = (uint8_t)(xs32() >> 16);
    g_rng = 0xDEADBEEFu;
    for (i = 0; i < TILE_BYTES; i++) g_tiles[11][i] = (uint8_t)(xs32() >> 8);
    g_rng = 0x1234u;
    for (i = 0; i < TILE_BYTES; i++) g_tiles[12][i] = (uint8_t)(xs32() & 1u);
    g_rng = 0x5678u;
    for (i = 0; i < TILE_BYTES; i++) g_tiles[13][i] = (uint8_t)(254u + (xs32() & 1u));
    g_rng = 0x9ABCu;
    for (i = 0; i < TILE_BYTES; i++) g_tiles[17][i] = (uint8_t)(xs32() & 0x0Fu);

    memset(g_tiles[15], 0, TILE_BYTES);
    g_tiles[15][0] = 255;
    g_tiles[15][1] = 255;
    g_tiles[15][2] = 255;

    memset(g_tiles[16], 0, TILE_BYTES);
    for (y = 0; y < IN_H; y++) {
        for (x = 0; x < IN_W; x++) {
            size_t o = ((size_t)y * IN_W + (size_t)x) * IN_C;
            int border = (x == 0 || y == 0 || x == IN_W - 1 || y == IN_H - 1);
            int centre = (x == IN_W / 2 || x == IN_W / 2 - 1) &&
                         (y == IN_H / 2 || y == IN_H / 2 - 1);
            if (border || centre) {
                g_tiles[16][o + 0] = 255;
                g_tiles[16][o + 1] = 255;
                g_tiles[16][o + 2] = 255;
            }
        }
    }
}

static uint64_t now_ns(void)
{
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0ull;
    }
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

/* Left 64 columns of each 96x64 tile: 18 diverse 64x64 RGB888 inputs. */
static void build_veto_tiles(void)
{
    int t, y;
    for (t = 0; t < VETO_TILES; t++) {
        for (y = 0; y < 64; y++) {
            memcpy(&g_vtiles[t][(size_t)y * 64u * 3u],
                   &g_tiles[t][(size_t)y * IN_W * 3u], 64u * 3u);
        }
    }
}

/* Load the six real-Z8 reference crops + expected logits from the native
 * python manifest (build6f/veto_crop_ref.bin). */
static void load_veto_real(void)
{
    static uint8_t man[0x100 + VETO_REAL * 0xC0 + VETO_REAL * VETO_IN_BYTES];
    FILE *f = fopen("build6f/veto_crop_ref.bin", "rb");
    size_t n;

    if (f == NULL) {
        printf("veto_real manifest missing (6 real crops not loaded)\n");
        return;
    }
    n = fread(man, 1, sizeof(man), f);
    fclose(f);
    if (n != sizeof(man) || memcmp(man, "Z8VREF64", 8) != 0) {
        printf("veto_real manifest bad n=%lu\n", (unsigned long)n);
        return;
    }
    for (int i = 0; i < VETO_REAL; i++) {
        const uint8_t *rec = man + 0x100 + i * 0xC0;
        memcpy(g_vreal[i], man + 0x100 + VETO_REAL * 0xC0 + i * VETO_IN_BYTES,
               VETO_IN_BYTES);
        g_vreal_logits[i][0] = (int32_t)((uint32_t)rec[0x8C] |
            ((uint32_t)rec[0x8D] << 8) | ((uint32_t)rec[0x8E] << 16) |
            ((uint32_t)rec[0x8F] << 24));
        g_vreal_logits[i][1] = (int32_t)((uint32_t)rec[0x90] |
            ((uint32_t)rec[0x91] << 8) | ((uint32_t)rec[0x92] << 16) |
            ((uint32_t)rec[0x93] << 24));
    }
    g_vreal_loaded = 1;
}

static int veto_parity(int32_t *maxdiff, int *fails, int verbose)
{
    static int32_t vr[VETO_OUT_DIM], vn[VETO_OUT_DIM];
    static uint8_t vs[65536];
    int t, k, bad = 0;
    int32_t worst = 0;

    for (t = 0; t < VETO_TILES + (g_vreal_loaded ? VETO_REAL : 0); t++) {
        const uint8_t *img = (t < VETO_TILES) ? g_vtiles[t]
                                              : g_vreal[t - VETO_TILES];
        int32_t d = 0;
        memset(vr, 0, sizeof(vr));
        memset(vn, 0, sizeof(vn));
        memset(vs, 0, sizeof(vs));
        if (z8ai_infer(z8_probe_veto_blob, VETO_BYTES, img, vr, vs,
                       sizeof(vs), NULL) != Z8AI_OK) {
            printf("FAIL veto ref infer %d\n", t);
            bad++;
            continue;
        }
        memset(vs, 0, sizeof(vs));
        if (z8ai_infer_neon(z8_probe_veto_blob, VETO_BYTES, img, vn, vs,
                            sizeof(vs), NULL) != Z8AI_OK) {
            printf("FAIL veto neon infer %d\n", t);
            bad++;
            continue;
        }
        for (k = 0; k < VETO_OUT_DIM; k++) {
            int64_t dd = (int64_t)vr[k] - (int64_t)vn[k];
            if (dd < 0) dd = -dd;
            if (dd > d) d = (int32_t)dd;
        }
        if (t >= VETO_TILES) {
            /* On the real crops, also match the native-python manifest. */
            if (vr[0] != g_vreal_logits[t - VETO_TILES][0] ||
                vr[1] != g_vreal_logits[t - VETO_TILES][1]) {
                printf("FAIL veto real %d scalar %d/%d manifest %d/%d\n", t,
                       vr[0], vr[1], g_vreal_logits[t - VETO_TILES][0],
                       g_vreal_logits[t - VETO_TILES][1]);
                bad++;
            }
        }
        if (d != 0) {
            printf("FAIL veto tile %d max_abs_diff=%d (%d/%d vs %d/%d)\n", t,
                   (int)d, vr[0], vr[1], vn[0], vn[1]);
            bad++;
        }
        if (d > worst) worst = d;
        if (verbose) {
            printf("veto %s %2d max_abs_diff=%d logits=%d/%d crc=0x%08X %s\n",
                   (t < VETO_TILES) ? "tile" : "real",
                   (t < VETO_TILES) ? t : t - VETO_TILES, (int)d, vn[0], vn[1],
                   crc32_of(vn, sizeof(vn)), d == 0 ? "OK" : "MISMATCH");
        }
    }
    *maxdiff = worst;
    *fails += bad;
    return bad;
}

int main(int argc, char **argv)
{
    static uint8_t scratch[65536];
    static int32_t out_ref[OUT_DIM];
    static int32_t out_neon[OUT_DIM];
    int32_t max_abs_diff = 0;
    int failures = 0;
    int tile;
    int i;
    int reps = 40;
    z8ai_info_t info;
    uint32_t crc_probe_ref;
    uint32_t crc_probe_neon;
    uint64_t t0;
    uint64_t t_ref = 0;
    uint64_t t_neon = 0;

    if (argc > 1) {
        reps = atoi(argv[1]);
        if (reps < 1) reps = 1;
    }

    crc_init();
    build_tiles();
    build_veto_tiles();

    printf("stage5a1_neon slim_bytes=%u tile_bytes=%u tiles=%d reps=%d\n",
           (unsigned)SLIM_BYTES, (unsigned)TILE_BYTES, NTILES, reps);

    if (z8ai_validate(z8_probe_slim_blob, SLIM_BYTES, &info) != Z8AI_OK) {
        printf("FAIL reference validate rejected the embedded Slim blob\n");
        return 2;
    }
    if (z8ai_validate_neon(z8_probe_slim_blob, SLIM_BYTES, NULL) != Z8AI_OK) {
        printf("FAIL NEON validate rejected the embedded Slim blob\n");
        return 2;
    }
    printf("validate ref=OK neon=OK layers=%u scratch=%u max_tensor=%u\n",
           (unsigned)info.num_layers, (unsigned)info.scratch_bytes,
           (unsigned)info.max_tensor_bytes);
    if (info.scratch_bytes > sizeof(scratch)) {
        printf("FAIL scratch too small\n");
        return 2;
    }

    /* Reference on the on-camera probe tile: must be 0x084F2EA9. */
    memset(out_ref, 0, sizeof(out_ref));
    if (z8ai_infer(z8_probe_slim_blob, SLIM_BYTES, z8_probe_tile, out_ref,
                   scratch, sizeof(scratch), NULL) != Z8AI_OK) {
        printf("FAIL reference inference on probe tile\n");
        return 2;
    }
    crc_probe_ref = crc32_of(out_ref, sizeof(out_ref));
    printf("probe_tile ref_crc=0x%08X expected=0x%08X %s\n",
           crc_probe_ref, NEG_SLIM_CRC,
           crc_probe_ref == NEG_SLIM_CRC ? "OK" : "MISMATCH");
    if (crc_probe_ref != NEG_SLIM_CRC) failures++;

    for (tile = 0; tile < NTILES; tile++) {
        int32_t tile_diff = 0;
        uint32_t crc_r;
        uint32_t crc_n;

        memset(out_ref, 0, sizeof(out_ref));
        memset(out_neon, 0, sizeof(out_neon));
        if (z8ai_infer(z8_probe_slim_blob, SLIM_BYTES, g_tiles[tile], out_ref,
                       scratch, sizeof(scratch), NULL) != Z8AI_OK) {
            printf("FAIL ref infer tile %d\n", tile);
            failures++;
            continue;
        }
        memset(scratch, 0, sizeof(scratch));
        if (z8ai_infer_neon(z8_probe_slim_blob, SLIM_BYTES, g_tiles[tile],
                            out_neon, scratch, sizeof(scratch), NULL) != Z8AI_OK) {
            printf("FAIL neon infer tile %d\n", tile);
            failures++;
            continue;
        }
        for (i = 0; i < OUT_DIM; i++) {
            int64_t d = (int64_t)out_ref[i] - (int64_t)out_neon[i];
            if (d < 0) d = -d;
            if (d > tile_diff) tile_diff = (int32_t)d;
        }
        crc_r = crc32_of(out_ref, sizeof(out_ref));
        crc_n = crc32_of(out_neon, sizeof(out_ref));
        if (tile_diff > max_abs_diff) max_abs_diff = tile_diff;
        if (tile_diff != 0 || crc_r != crc_n) failures++;
        printf("tile %2d %-26s max_abs_diff=%d crc_ref=0x%08X crc_neon=0x%08X %s\n",
               tile, g_tile_name[tile], (int)tile_diff, crc_r, crc_n,
               (tile_diff == 0 && crc_r == crc_n) ? "OK" : "MISMATCH");
    }

    /* Probe-tile CRC through the NEON kernel. */
    memset(out_neon, 0, sizeof(out_neon));
    memset(scratch, 0, sizeof(scratch));
    (void)z8ai_infer_neon(z8_probe_slim_blob, SLIM_BYTES, z8_probe_tile,
                          out_neon, scratch, sizeof(scratch), NULL);
    crc_probe_neon = crc32_of(out_neon, sizeof(out_neon));
    printf("probe_tile neon_crc=0x%08X expected=0x%08X %s\n",
           crc_probe_neon, NEG_SLIM_CRC,
           crc_probe_neon == NEG_SLIM_CRC ? "OK" : "MISMATCH");
    if (crc_probe_neon != NEG_SLIM_CRC) failures++;

    /* Relative throughput: identical input, identical scratch reset rule. */
    for (i = 0; i < 3; i++) {
        (void)z8ai_infer(z8_probe_slim_blob, SLIM_BYTES, z8_probe_tile, out_ref,
                         scratch, sizeof(scratch), NULL);
        (void)z8ai_infer_neon(z8_probe_slim_blob, SLIM_BYTES, z8_probe_tile,
                              out_neon, scratch, sizeof(scratch), NULL);
    }
    memset(scratch, 0, sizeof(scratch));
    t0 = now_ns();
    for (i = 0; i < reps; i++) {
        (void)z8ai_infer(z8_probe_slim_blob, SLIM_BYTES, g_tiles[i % NTILES],
                         out_ref, scratch, sizeof(scratch), NULL);
    }
    t_ref = now_ns() - t0;
    memset(scratch, 0, sizeof(scratch));
    t0 = now_ns();
    for (i = 0; i < reps; i++) {
        (void)z8ai_infer_neon(z8_probe_slim_blob, SLIM_BYTES, g_tiles[i % NTILES],
                              out_neon, scratch, sizeof(scratch), NULL);
    }
    t_neon = now_ns() - t0;

    printf("timing reps=%d scalar_ns=%llu neon_ns=%llu speedup=%.3f "
           "scalar_ms_per_crop=%.4f neon_ms_per_crop=%.4f\n",
           reps, (unsigned long long)t_ref, (unsigned long long)t_neon,
           (t_neon != 0ull) ? (double)t_ref / (double)t_neon : 0.0,
           (double)t_ref / (1.0e6 * (double)reps),
           (double)t_neon / (1.0e6 * (double)reps));

    /* ------------------------------------------------------------------ */
    /* Stage 6F-b4: VetoNet-64 real AArch64 NEON vs scalar parity          */
    /* ------------------------------------------------------------------ */
    {
        int32_t vdiff = 0;
        int vfails = 0;
        z8ai_info_t vinfo;

        printf("stage6f_b4_vetonet bytes=%u in=%u out=%d tiles=%d real=%d\n",
               (unsigned)VETO_BYTES, (unsigned)VETO_IN_BYTES, VETO_OUT_DIM,
               VETO_TILES, VETO_REAL);
        if (z8ai_validate(z8_probe_veto_blob, VETO_BYTES, &vinfo) != Z8AI_OK) {
            printf("FAIL reference validate rejected the embedded VetoNet\n");
            failures++;
        } else {
            printf("veto validate ref=OK layers=%u scratch=%u max_tensor=%u\n",
                   (unsigned)vinfo.num_layers,
                   (unsigned)vinfo.scratch_bytes,
                   (unsigned)vinfo.max_tensor_bytes);
            if (vinfo.in_w != 64u || vinfo.in_h != 64u || vinfo.in_c != 3u ||
                vinfo.out_dim != VETO_OUT_DIM ||
                vinfo.scratch_bytes > sizeof(scratch)) {
                printf("FAIL veto contract w=%u h=%u c=%u out=%u scratch=%u\n",
                       (unsigned)vinfo.in_w, (unsigned)vinfo.in_h,
                       (unsigned)vinfo.in_c, (unsigned)vinfo.out_dim,
                       (unsigned)vinfo.scratch_bytes);
                failures++;
            }
        }
        if (z8ai_validate_neon(z8_probe_veto_blob, VETO_BYTES, NULL) !=
            Z8AI_OK) {
            printf("FAIL NEON validate rejected the embedded VetoNet\n");
            failures++;
        }
        load_veto_real();
        (void)veto_parity(&vdiff, &vfails, 1);
        if (vfails != 0) failures += vfails;
        if (vdiff > max_abs_diff) max_abs_diff = vdiff;
        printf("stage6f_b4_vetonet_parity tiles=%d real=%d max_abs_diff=%d "
               "failures=%d %s\n", VETO_TILES,
               g_vreal_loaded ? VETO_REAL : 0, (int)vdiff, vfails,
               (vfails == 0 && vdiff == 0) ? "PASS" : "FAIL");
        if (!g_vreal_loaded) failures++;
    }

    /* ------------------------------------------------------------------ */
    /* R16: immutable-model CRC-skip flag (bit 1) must stay bit-exact.     */
    /* ------------------------------------------------------------------ */
    {
        int32_t skip_out[OUT_DIM];
        int32_t d = 0;

        memset(out_ref, 0, sizeof(out_ref));
        memset(scratch, 0, sizeof(scratch));
        if (z8ai_infer(z8_probe_slim_blob, SLIM_BYTES, g_tiles[9], out_ref,
                       scratch, sizeof(scratch), NULL) != Z8AI_OK) {
            printf("FAIL R16 CRC-skip reference inference\n");
            failures++;
        }
        memset(skip_out, 0, sizeof(skip_out));
        memset(scratch, 0, sizeof(scratch));
        if (z8ai_infer_guarded(z8_probe_slim_blob, SLIM_BYTES,
                               g_tiles[9], skip_out, scratch,
                               sizeof(scratch), NULL, 2u) != Z8AI_OK) {
            printf("FAIL R16 CRC-skip inference\n");
            failures++;
        } else {
            for (i = 0; i < OUT_DIM; i++) {
                int64_t dd = (int64_t)skip_out[i] - (int64_t)out_ref[i];
                if (dd < 0) dd = -dd;
                if (dd > d) d = (int32_t)dd;
            }
            printf("R16 crc_skip max_abs_diff=%d %s\n", (int)d,
                   d == 0 ? "OK" : "MISMATCH");
        }
        if (d != 0) failures++;
        if (d > max_abs_diff) max_abs_diff = d;
    }

    /* ------------------------------------------------------------------ */
    /* R16: land5 People/Animal model NEON-vs-scalar parity.               */
    /* ------------------------------------------------------------------ */
    {
        static uint8_t limg[64 * 64 * 3];
        static int32_t lref[32], lneon[32];
        z8ai_info_t li;
        int lt, lk, lfails = 0;
        int32_t lworst = 0;
        size_t lin = 0;

        printf("R16 land5 bytes=%u\n", (unsigned)LAND5_BYTES);
        if (z8ai_validate(z8_probe_land5_blob, LAND5_BYTES, &li) != Z8AI_OK) {
            printf("FAIL land5 reference validate\n");
            failures++;
        } else {
            lin = (size_t)li.in_w * (size_t)li.in_h * (size_t)li.in_c;
            if (lin == 0 || lin > sizeof(limg) || li.out_dim > 32u ||
                li.scratch_bytes > sizeof(scratch)) {
                printf("FAIL land5 contract in=%u out=%u scratch=%u\n",
                       (unsigned)lin, (unsigned)li.out_dim,
                       (unsigned)li.scratch_bytes);
                failures++;
            } else {
                for (lt = 0; lt < 4; lt++) {
                    size_t q;
                    int32_t ld = 0;
                    if (lt == 0) memset(limg, 0, lin);
                    else if (lt == 1) memset(limg, 128, lin);
                    else if (lt == 2) memset(limg, 255, lin);
                    else {
                        g_rng = 0xA5A5A5A5u;
                        for (q = 0; q < lin; q++) {
                            limg[q] = (uint8_t)(xs32() >> 24);
                        }
                    }
                    memset(lref, 0, sizeof(lref));
                    memset(lneon, 0, sizeof(lneon));
                    if (z8ai_infer(z8_probe_land5_blob, LAND5_BYTES, limg,
                                   lref, scratch, sizeof(scratch), NULL) !=
                            Z8AI_OK ||
                        z8ai_infer_neon(z8_probe_land5_blob, LAND5_BYTES, limg,
                                        lneon, scratch, sizeof(scratch),
                                        NULL) != Z8AI_OK) {
                        printf("FAIL land5 infer %d\n", lt);
                        lfails++;
                        continue;
                    }
                    for (lk = 0; lk < (int)li.out_dim; lk++) {
                        int64_t dd = (int64_t)lref[lk] - (int64_t)lneon[lk];
                        if (dd < 0) dd = -dd;
                        if (dd > ld) ld = (int32_t)dd;
                    }
                    if (ld > lworst) lworst = ld;
                    if (ld != 0) lfails++;
                }
                printf("R16 land5_parity in=%u out=%u max_abs_diff=%d "
                       "failures=%d %s\n", (unsigned)lin,
                       (unsigned)li.out_dim, (int)lworst, lfails,
                       (lfails == 0 && lworst == 0) ? "PASS" : "FAIL");
            }
        }
        if (lfails != 0) failures += lfails;
        if (lworst > max_abs_diff) max_abs_diff = lworst;
    }

    printf("stage5a1_neon checks_tiles=%d max_abs_diff=%d failures=%d %s\n",
           NTILES, (int)max_abs_diff, failures,
           (failures == 0 && max_abs_diff == 0) ? "PASS" : "FAIL");
    return (failures == 0 && max_abs_diff == 0) ? 0 : 1;
}