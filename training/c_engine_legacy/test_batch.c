/*
 * Host-only batch evaluator for a fixed-size frame corpus.
 *
 * Usage:
 *   test_batch model.z8ai inputs.raw frame_count out.csv [bench_frames]
 *
 * `inputs.raw` is a concatenation of `frame_count` RGB NHWC frames, each
 * info.in_w * info.in_h * info.in_c bytes.  The tool prints one CSV row per
 * frame and then a line with the measured inference-only wall time.
 *
 * This file may use libc and malloc; the engine itself may not.
 */
#define _POSIX_C_SOURCE 200809L

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "z8ai_infer.h"

static uint8_t *read_file(const char *path, size_t *out_len)
{
    FILE *fp;
    long length;
    uint8_t *data;
    size_t got;
    if (path == NULL || out_len == NULL) {
        return NULL;
    }
    fp = fopen(path, "rb");
    if (fp == NULL) {
        fprintf(stderr, "error: cannot open %s\n", path);
        return NULL;
    }
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return NULL;
    }
    length = ftell(fp);
    if (length < 0) {
        fclose(fp);
        return NULL;
    }
    if (fseek(fp, 0, SEEK_SET) != 0) {
        fclose(fp);
        return NULL;
    }
    data = (uint8_t *)malloc((size_t)length + 1u);
    if (data == NULL) {
        fclose(fp);
        return NULL;
    }
    got = fread(data, 1u, (size_t)length, fp);
    fclose(fp);
    if (got != (size_t)length) {
        free(data);
        return NULL;
    }
    *out_len = (size_t)length;
    return data;
}

static double now_ms(void)
{
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0.0;
    }
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1000000.0;
}

int main(int argc, char **argv)
{
    uint8_t *model = NULL;
    uint8_t *raw = NULL;
    uint8_t *scratch = NULL;
    int32_t *output = NULL;
    FILE *csv = NULL;
    size_t model_len = 0;
    size_t raw_len = 0;
    size_t input_bytes;
    size_t required;
    long frame_count;
    long bench_frames = 0;
    long i;
    int rc;
    z8ai_info_t info;
    double t0;
    double t1;

    if (argc < 5 || argc > 6) {
        fprintf(stderr,
                "usage: %s model.z8ai inputs.raw frame_count out.csv "
                "[bench_frames]\n",
                argv[0]);
        return 2;
    }
    frame_count = strtol(argv[3], NULL, 10);
    if (frame_count <= 0) {
        fprintf(stderr, "error: frame_count must be positive\n");
        return 2;
    }
    if (argc == 6) {
        bench_frames = strtol(argv[5], NULL, 10);
        if (bench_frames < 0) {
            bench_frames = 0;
        }
    }
    model = read_file(argv[1], &model_len);
    if (model == NULL) {
        return 2;
    }
    rc = z8ai_validate(model, model_len, &info);
    if (rc != Z8AI_OK) {
        fprintf(stderr, "error: z8ai_validate failed: %d\n", rc);
        free(model);
        return 2;
    }
    input_bytes = (size_t)info.in_w * (size_t)info.in_h * (size_t)info.in_c;
    required = input_bytes * (size_t)frame_count;
    raw = read_file(argv[2], &raw_len);
    if (raw == NULL) {
        free(model);
        return 2;
    }
    if (raw_len < required) {
        fprintf(stderr,
                "error: raw corpus has %zu bytes, need %zu for %ld frames\n",
                raw_len, required, frame_count);
        free(raw);
        free(model);
        return 2;
    }
    scratch = (uint8_t *)malloc((size_t)info.scratch_bytes);
    output = (int32_t *)malloc((size_t)info.out_dim * sizeof(int32_t));
    if (scratch == NULL || output == NULL) {
        fprintf(stderr, "error: out of memory\n");
        free(output);
        free(scratch);
        free(raw);
        free(model);
        return 2;
    }
    csv = fopen(argv[4], "w");
    if (csv == NULL) {
        fprintf(stderr, "error: cannot write %s\n", argv[4]);
        free(output);
        free(scratch);
        free(raw);
        free(model);
        return 2;
    }
    fprintf(csv, "idx");
    for (i = 0; i < (long)info.out_dim; ++i) {
        fprintf(csv, ",out%ld", i);
    }
    fprintf(csv, "\n");

    t0 = now_ms();
    for (i = 0; i < frame_count; ++i) {
        long j;
        rc = z8ai_infer(model, model_len, raw + (size_t)i * input_bytes, output,
                        scratch, (size_t)info.scratch_bytes, NULL);
        if (rc != Z8AI_OK) {
            fprintf(stderr, "error: infer frame %ld failed: %d\n", i, rc);
            fclose(csv);
            free(output);
            free(scratch);
            free(raw);
            free(model);
            return 2;
        }
        fprintf(csv, "%ld", i);
        for (j = 0; j < (long)info.out_dim; ++j) {
            fprintf(csv, ",%d", (int)output[j]);
        }
        fprintf(csv, "\n");
    }
    t1 = now_ms();
    fclose(csv);

    printf("frames=%ld inference_ms=%.3f ms_per_frame=%.6f\n", frame_count,
           t1 - t0, (t1 - t0) / (double)frame_count);
    if (bench_frames > 0) {
        double b0;
        double b1;
        long warm = 10;
        long k;
        for (k = 0; k < warm; ++k) {
            rc = z8ai_infer(model, model_len, raw, output, scratch,
                            (size_t)info.scratch_bytes, NULL);
            if (rc != Z8AI_OK) {
                fprintf(stderr, "error: warmup inference failed: %d\n", rc);
                free(output);
                free(scratch);
                free(raw);
                free(model);
                return 2;
            }
        }
        b0 = now_ms();
        for (k = 0; k < bench_frames; ++k) {
            rc = z8ai_infer(model, model_len, raw, output, scratch,
                            (size_t)info.scratch_bytes, NULL);
            if (rc != Z8AI_OK) {
                fprintf(stderr, "error: bench inference failed: %d\n", rc);
                free(output);
                free(scratch);
                free(raw);
                free(model);
                return 2;
            }
        }
        b1 = now_ms();
        printf("bench_frames=%ld bench_ms_per_frame=%.6f\n", bench_frames,
               (b1 - b0) / (double)bench_frames);
    }
    free(output);
    free(scratch);
    free(raw);
    free(model);
    return 0;
}
