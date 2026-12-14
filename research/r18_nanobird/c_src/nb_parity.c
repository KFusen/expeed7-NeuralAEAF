/*
 * stage_r18_nanobird parity harness.
 *
 * Runs the exact scalar c_engine reference and, when linked with the ARMv8.0
 * NEON twin, the NEON engine on the same int8 inputs and reports the maximum
 * absolute difference.  Input file layout:
 *
 *   u32 n, u32 in_w, u32 in_h, u32 in_c, n*in_h*in_w*in_c RGB bytes
 *
 * Output file: n*out_dim int32 Q12 values from the scalar engine.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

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
    if (!f) { fprintf(stderr, "open %s failed\n", path); return NULL; }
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
    size_t model_len = 0, in_len = 0;
    uint8_t *model, *in;
    uint32_t n, w, h, c, i, j;
    size_t input_bytes, out_bytes;
    int32_t *out_ref, *out_neon;
    uint8_t *scratch_ref, *scratch_neon;
    z8ai_info_t info, info_neon;
    long max_abs = 0;
    int rc;
    FILE *fo;

    if (argc != 4) {
        fprintf(stderr, "usage: %s model.z8ai inputs.bin out.bin\n", argv[0]);
        return 2;
    }
    model = read_file(argv[1], &model_len);
    in = read_file(argv[2], &in_len);
    if (!model || !in) return 2;
    if (in_len < 16) return 2;
    memcpy(&n, in, 4); memcpy(&w, in + 4, 4);
    memcpy(&h, in + 8, 4); memcpy(&c, in + 12, 4);
    input_bytes = (size_t)h * w * c;
    if (in_len != 16 + (size_t)n * input_bytes) {
        fprintf(stderr, "input length mismatch\n"); return 2;
    }
    rc = z8ai_validate(model, model_len, &info);
    if (rc != Z8AI_OK) { fprintf(stderr, "validate rc=%d\n", rc); return 3; }
    if (info.in_w != w || info.in_h != h || info.in_c != c) {
        fprintf(stderr, "shape mismatch model=%ux%ux%u input=%ux%ux%u\n",
                info.in_w, info.in_h, info.in_c, w, h, c); return 3;
    }
    out_bytes = (size_t)n * info.out_dim * 4u;
    out_ref = (int32_t *)malloc(out_bytes);
    out_neon = (int32_t *)malloc(out_bytes);
    scratch_ref = (uint8_t *)malloc((size_t)info.scratch_bytes + 64u);
    scratch_neon = (uint8_t *)malloc((size_t)info.scratch_bytes + 64u);
    if (!out_ref || !out_neon || !scratch_ref || !scratch_neon) return 4;

    for (i = 0; i < n; ++i) {
        const uint8_t *rgb = in + 16 + (size_t)i * input_bytes;
        rc = z8ai_infer(model, model_len, rgb, out_ref + (size_t)i * info.out_dim,
                        scratch_ref, (size_t)info.scratch_bytes + 64u, NULL);
        if (rc != Z8AI_OK) { fprintf(stderr, "scalar infer rc=%d\n", rc); return 5; }
    }
#ifdef HAVE_NEON_TWIN
    rc = z8ai_validate_neon(model, model_len, &info_neon);
    if (rc != Z8AI_OK) { fprintf(stderr, "neon validate rc=%d\n", rc); return 6; }
    for (i = 0; i < n; ++i) {
        const uint8_t *rgb = in + 16 + (size_t)i * input_bytes;
        rc = z8ai_infer_neon(model, model_len, rgb,
                             out_neon + (size_t)i * info.out_dim,
                             scratch_neon, (size_t)info.scratch_bytes + 64u, NULL);
        if (rc != Z8AI_OK) { fprintf(stderr, "neon infer rc=%d\n", rc); return 7; }
        for (j = 0; j < info.out_dim; ++j) {
            long d = (long)out_ref[(size_t)i * info.out_dim + j] -
                     (long)out_neon[(size_t)i * info.out_dim + j];
            if (d < 0) d = -d;
            if (d > max_abs) max_abs = d;
        }
    }
#else
    memset(out_neon, 0, out_bytes);
#endif

    fo = fopen(argv[3], "wb");
    if (!fo) return 8;
    fwrite(out_ref, 4, (size_t)n * info.out_dim, fo);
    fclose(fo);

    printf("model bytes=%zu layers=%u in=%ux%ux%u out=%u scratch=%u\n",
           model_len, info.num_layers, info.in_w, info.in_h, info.in_c,
           info.out_dim, info.scratch_bytes);
    printf("samples=%u crc_ref=0x%08x crc_neon=0x%08x max_abs_diff=%ld %s\n",
           n, crc32_bytes((const uint8_t *)out_ref, out_bytes),
#ifdef HAVE_NEON_TWIN
           crc32_bytes((const uint8_t *)out_neon, out_bytes),
#else
           0u,
#endif
           max_abs,
#ifdef HAVE_NEON_TWIN
           (max_abs == 0) ? "PARITY_OK" : "PARITY_FAIL"
#else
           "SCALAR_ONLY"
#endif
    );
    printf("out0[0]=%d out0[1]=%d out0[2]=%d out0[3]=%d\n",
           out_ref[0], out_ref[1], out_ref[2], out_ref[3]);
    free(model); free(in); free(out_ref); free(out_neon);
    free(scratch_ref); free(scratch_neon);
    return (max_abs == 0) ? 0 : 9;
}
