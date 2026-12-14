/* 04.85.00 Z8-NPDNet-v1 workspace inference parity test.
 *
 * Reads parity_vectors.bin (16 held-out real Z 8 4x4 frames = 256 windows)
 * and verifies, using the caller-provided z8_npd_workspace_t only:
 *   1) raw L/R -> q7 normalization bit-exact vs Python canonical q7;
 *   2) scalar kernel vs Python exact-integer reference (max_abs_diff == 0);
 *   3) NEON Batch-8 kernel vs Python reference and vs scalar (on ARM64).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include "z8_npd_infer.h"

typedef struct {
    int32_t max_score_single;
    int32_t max_quality;
    int32_t max_score_fused;
    int32_t max_valid;
    int32_t max_disp_single;
    int32_t max_disp_fused;
    long mismatches;
} diff_stat_t;

static int32_t iabs32(int32_t x) { return x < 0 ? -x : x; }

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

static void print_stat(const char *label, const diff_stat_t *st)
{
    printf("%s: score_single=%d quality=%d score_fused=%d valid=%d "
           "disp_single_q8=%d disp_fused_q8=%d overall=%d mismatches=%ld\n",
           label,
           (int)st->max_score_single, (int)st->max_quality,
           (int)st->max_score_fused, (int)st->max_valid,
           (int)st->max_disp_single, (int)st->max_disp_fused,
           (int)stat_overall(st), st->mismatches);
}

int main(int argc, char **argv)
{
    const char *path = (argc > 1) ? argv[1] : "parity_vectors.bin";
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "cannot open %s\n", path);
        return 2;
    }
    char magic[8];
    if (fread(magic, 1, 8, f) != 8 || memcmp(magic, "Z8NPDPV1", 8) != 0) {
        fprintf(stderr, "bad parity magic\n");
        fclose(f);
        return 2;
    }
    uint32_t hdr[4];
    if (fread(hdr, sizeof(uint32_t), 4, f) != 4) {
        fprintf(stderr, "short header\n");
        fclose(f);
        return 2;
    }
    uint32_t n_frames = hdr[0], n_win = hdr[1], n_lag = hdr[2], n_feat = hdr[3];
    if (n_frames != 16 || n_win != 16 || n_lag != 65 || n_feat != 4) {
        fprintf(stderr, "unexpected dims %u %u %u %u\n",
                n_frames, n_win, n_lag, n_feat);
        fclose(f);
        return 2;
    }

    static z8_npd_workspace_t ws_scalar;
#if defined(__aarch64__)
    static z8_npd_workspace_t ws_neon;
#endif
    diff_stat_t st_scalar = {0};
#if defined(__aarch64__)
    diff_stat_t st_neon = {0};
    diff_stat_t st_neon_vs_scalar = {0};
#endif
    int32_t max_norm_diff = 0;
    long norm_mismatches = 0;
    long gated_windows = 0;

    for (uint32_t fi = 0; fi < n_frames; fi++) {
        uint32_t meta[4];
        if (fread(meta, sizeof(uint32_t), 4, f) != 4) {
            fprintf(stderr, "short frame meta\n");
            fclose(f);
            return 2;
        }
        int32_t L[16][65], R[16][65];
        if (fread(L, sizeof(int32_t), 16 * 65, f) != 16 * 65) {
            fprintf(stderr, "short L\n");
            fclose(f);
            return 2;
        }
        if (fread(R, sizeof(int32_t), 16 * 65, f) != 16 * 65) {
            fprintf(stderr, "short R\n");
            fclose(f);
            return 2;
        }
        uint8_t exp_q7[16][4][65];
        if (fread(exp_q7, 1, 16 * 4 * 65, f) != 16 * 4 * 65) {
            fprintf(stderr, "short q7\n");
            fclose(f);
            return 2;
        }
        z8_npd_frame_out_t ref;
        memset(&ref, 0, sizeof(ref));
        if (fread(ref.score_single, 1, 16 * 65, f) != 16 * 65) {
            fprintf(stderr, "short score_single\n");
            fclose(f);
            return 2;
        }
        if (fread(ref.quality, 1, 16, f) != 16) {
            fprintf(stderr, "short quality\n");
            fclose(f);
            return 2;
        }
        if (fread(ref.score_fused, 1, 16 * 65, f) != 16 * 65) {
            fprintf(stderr, "short score_fused\n");
            fclose(f);
            return 2;
        }
        if (fread(ref.valid, 1, 16, f) != 16) {
            fprintf(stderr, "short valid\n");
            fclose(f);
            return 2;
        }
        if (fread(ref.disp_single_q8, sizeof(int32_t), 16, f) != 16) {
            fprintf(stderr, "short disp_single\n");
            fclose(f);
            return 2;
        }
        if (fread(ref.disp_fused_q8, sizeof(int32_t), 16, f) != 16) {
            fprintf(stderr, "short disp_fused\n");
            fclose(f);
            return 2;
        }

        for (int w = 0; w < 16; w++) {
            z8_npd_normalize_window(L[w], R[w], ws_scalar.q7[w]);
        }
        for (int w = 0; w < 16; w++) {
            for (int c = 0; c < 4; c++) {
                for (int l = 0; l < 65; l++) {
                    int32_t d = iabs32((int32_t)ws_scalar.q7[w][c][l]
                                       - (int32_t)exp_q7[w][c][l]);
                    if (d > max_norm_diff) max_norm_diff = d;
                    if (d != 0) norm_mismatches++;
                }
            }
        }
        uint8_t gated[16];
        z8_npd_compute_gate(ws_scalar.q7, gated);
        for (int w = 0; w < 16; w++) gated_windows += gated[w];

        z8_npd_frame_out_t out_s;
        memset(&out_s, 0, sizeof(out_s));
        z8_npd_infer_q7_scalar(ws_scalar.q7, &out_s, &ws_scalar);
        compare_out(&out_s, &ref, &st_scalar);

#if defined(__aarch64__)
        for (int w = 0; w < 16; w++) {
            z8_npd_normalize_window(L[w], R[w], ws_neon.q7[w]);
        }
        z8_npd_frame_out_t out_n;
        memset(&out_n, 0, sizeof(out_n));
        z8_npd_infer_q7_neon(ws_neon.q7, &out_n, &ws_neon);
        compare_out(&out_n, &ref, &st_neon);
        compare_out(&out_n, &out_s, &st_neon_vs_scalar);
#endif
    }
    fclose(f);

    printf("Z8-NPD workspace parity: frames=%u windows=%u gated_windows=%ld\n",
           n_frames, n_frames * 16, gated_windows);
    printf("normalization L/R -> q7: max_abs_diff=%d mismatches=%ld\n",
           (int)max_norm_diff, norm_mismatches);
    print_stat("scalar vs python", &st_scalar);
#if defined(__aarch64__)
    print_stat("NEON Batch-8 vs python", &st_neon);
    print_stat("NEON Batch-8 vs scalar", &st_neon_vs_scalar);
#else
    printf("NEON Batch-8: not run on x86_64 host (ARM64-only intrinsics)\n");
#endif
    int32_t overall = stat_overall(&st_scalar);
#if defined(__aarch64__)
    if (stat_overall(&st_neon) > overall) overall = stat_overall(&st_neon);
    if (stat_overall(&st_neon_vs_scalar) > overall)
        overall = stat_overall(&st_neon_vs_scalar);
#endif
    if (max_norm_diff > overall) overall = max_norm_diff;
    long total_mis = norm_mismatches + st_scalar.mismatches;
#if defined(__aarch64__)
    total_mis += st_neon.mismatches + st_neon_vs_scalar.mismatches;
#endif
    printf("RESULT: %s  max_abs_diff = %d  total_mismatches = %ld\n",
           (overall == 0 && total_mis == 0) ? "PASS" : "FAIL",
           (int)overall, total_mis);
    return (overall == 0 && total_mis == 0) ? 0 : 1;
}
