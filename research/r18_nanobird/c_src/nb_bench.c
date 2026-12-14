/*
 * stage_r18_nanobird instruction-count / wall-clock bench.
 *
 * usage: nb_bench model.z8ai which reps
 *   which = 0 scalar engine, 1 NEON engine (when HAVE_NEON_TWIN)
 *
 * The input is generated deterministically so the reps=1 minus reps=0
 * instruction-count difference is exactly one inference.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>

#include "z8ai_infer.h"

#ifdef HAVE_NEON_TWIN
int z8ai_validate_neon(const uint8_t *model, size_t model_len, z8ai_info_t *info);
int z8ai_infer_neon(const uint8_t *model, size_t model_len, const uint8_t *rgb_u8,
                    int32_t *out_int32_q12, uint8_t *scratch, size_t scratch_len,
                    z8ai_trace_t *trace);
#endif

static uint8_t *read_file(const char *path, size_t *len)
{
    FILE *f = fopen(path, "rb");
    long n;
    uint8_t *buf;
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    n = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (n <= 0) { fclose(f); return NULL; }
    buf = (uint8_t *)malloc((size_t)n);
    if (!buf || fread(buf, 1, (size_t)n, f) != (size_t)n) {
        free(buf); fclose(f); return NULL;
    }
    fclose(f);
    *len = (size_t)n;
    return buf;
}

static uint32_t crc32_bytes(const uint8_t *p, size_t n)
{
    uint32_t crc = 0xFFFFFFFFu;
    size_t i;
    int k;
    for (i = 0; i < n; ++i) {
        crc ^= p[i];
        for (k = 0; k < 8; ++k)
            crc = (crc >> 1) ^ (0xEDB88320u & (uint32_t)(-(int32_t)(crc & 1u)));
    }
    return ~crc;
}

int main(int argc, char **argv)
{
    size_t model_len = 0;
    uint8_t *model, *rgb, *scratch;
    uint32_t in_bytes;
    int32_t *out;
    z8ai_info_t info;
    int which, reps, i, rc;
    uint32_t state = 0x1234ABCDu;
    clock_t t0, t1;
    double secs = 0.0;
    if (argc != 4) {
        fprintf(stderr, "usage: %s model.z8ai which reps\n", argv[0]);
        return 2;
    }
    which = atoi(argv[2]);
    reps = atoi(argv[3]);
    model = read_file(argv[1], &model_len);
    if (!model) return 2;
    rc = z8ai_validate(model, model_len, &info);
    if (rc != Z8AI_OK) { fprintf(stderr, "validate rc=%d\n", rc); return 3; }
    in_bytes = (uint32_t)info.in_w * info.in_h * info.in_c;
    rgb = (uint8_t *)malloc(in_bytes);
    scratch = (uint8_t *)malloc((size_t)info.scratch_bytes + 64u);
    out = (int32_t *)malloc((size_t)info.out_dim * 4u);
    if (!rgb || !scratch || !out) return 4;
    for (i = 0; i < (int)in_bytes; ++i) {
        state ^= state << 13; state ^= state >> 17; state ^= state << 5;
        rgb[i] = (uint8_t)(state >> 24);
    }
    memset(out, 0, (size_t)info.out_dim * 4u);
    t0 = clock();
    for (i = 0; i < reps; ++i) {
#ifdef HAVE_NEON_TWIN
        if (which == 1) {
            rc = z8ai_infer_neon(model, model_len, rgb, out, scratch,
                                 (size_t)info.scratch_bytes + 64u, NULL);
        } else {
            rc = z8ai_infer(model, model_len, rgb, out, scratch,
                            (size_t)info.scratch_bytes + 64u, NULL);
        }
#else
        (void)which;
        rc = z8ai_infer(model, model_len, rgb, out, scratch,
                        (size_t)info.scratch_bytes + 64u, NULL);
#endif
        if (rc != Z8AI_OK) { fprintf(stderr, "infer rc=%d\n", rc); return 5; }
    }
    t1 = clock();
    if (reps > 0) secs = (double)(t1 - t0) / (double)CLOCKS_PER_SEC;
    printf("which=%d reps=%d out_dim=%u out0=%d crc=0x%08x cpu_us_per_infer=%.2f\n",
           which, reps, info.out_dim, out[0],
           crc32_bytes((const uint8_t *)out, (size_t)info.out_dim * 4u),
           1e6 * secs / (double)reps);
    free(model); free(rgb); free(scratch); free(out);
    return 0;
}
