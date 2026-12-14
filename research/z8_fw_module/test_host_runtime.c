/*
 * Host ASan+UBSan parity harness for the Stage-2A freestanding runtime.
 * Uses the same deterministic vectors that are embedded for qemu-aarch64.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "z8_bird_refine_runtime.h"

#define NSAMPLES 16
#define NFRAMES 4
#define SAMPLE_BYTES (96u * 64u * 3u)
#define FRAME_BYTES SAMPLE_BYTES
#define NV12_FRAME_BYTES (96u * 64u + 96u * 32u)
#define POLICY_FIELDS 13

static uint8_t *read_file(const char *path, size_t expected, size_t *actual)
{
    FILE *file = fopen(path, "rb");
    uint8_t *data;
    long size;
    if (file == NULL) {
        fprintf(stderr, "cannot open %s\n", path);
        exit(2);
    }
    if (fseek(file, 0, SEEK_END) != 0) {
        fprintf(stderr, "seek %s\n", path);
        exit(2);
    }
    size = ftell(file);
    if (size < 0) {
        fprintf(stderr, "tell %s\n", path);
        exit(2);
    }
    rewind(file);
    data = (uint8_t *)malloc((size_t)size + 1u);
    if (data == NULL) {
        fprintf(stderr, "malloc %s\n", path);
        exit(2);
    }
    if (fread(data, 1, (size_t)size, file) != (size_t)size) {
        fprintf(stderr, "read %s\n", path);
        exit(2);
    }
    fclose(file);
    if (actual != NULL) {
        *actual = (size_t)size;
    }
    if (expected != 0u && (size_t)size != expected) {
        fprintf(stderr, "size %s=%ld expected=%zu\n", path, size, expected);
        exit(2);
    }
    return data;
}

static int32_t max_i32_abs(int32_t a, int32_t b)
{
    int64_t d = (int64_t)a - (int64_t)b;
    if (d < 0) {
        d = -d;
    }
    return (int32_t)d;
}

int main(void)
{
    const char *base = "selftrain/z8_fw_module/vectors/";
    char path[256];
    uint8_t *samples;
    uint8_t *expected;
    uint8_t *policy;
    uint8_t *expected_crc;
    uint8_t *frames;
    uint8_t *boxes;
    uint8_t *expected_rgb;
    uint8_t *expected_nv12;
    uint8_t *nv12;
    uint8_t *roi_case;
    uint8_t *roi_expected;
    uint8_t scratch[Z8_BIRD_REFINE_SCRATCH_BYTES];
    uint8_t crop[Z8_BIRD_REFINE_IN_W * Z8_BIRD_REFINE_IN_H * 3];
    z8_bird_refine_info_t info;
    z8_bird_refine_result_t result;
    z8_bird_refine_result_t entry_result;
    uint32_t entry_ok = 1;
    z8_safe_decision_t decision;
    z8_pcnnp_lock_t lock;
    z8_roi_map_t roi;
    z8_roi_map_t roi_actual;
    z8_roi_box_t box;
    z8_pcnnp_box_t pcnnp_box;
    int32_t max_q12 = 0;
    int32_t max_rgb = 0;
    int32_t max_nv12 = 0;
    uint32_t q12_mismatches = 0;
    uint32_t policy_mismatches = 0;
    uint32_t crc_mismatches = 0;
    uint32_t roi_mismatches = 0;
    uint32_t i;
    uint32_t j;
    uint32_t k;

    snprintf(path, sizeof(path), "%ssamples.bin", base);
    samples = read_file(path, NSAMPLES * SAMPLE_BYTES, NULL);
    snprintf(path, sizeof(path), "%sexpected.bin", base);
    expected = read_file(path, NSAMPLES * 82u * 4u, NULL);
    snprintf(path, sizeof(path), "%spolicy.bin", base);
    policy = read_file(path, NSAMPLES * POLICY_FIELDS * 4u, NULL);
    snprintf(path, sizeof(path), "%sexpected_crc.bin", base);
    expected_crc = read_file(path, NSAMPLES * 4u, NULL);
    snprintf(path, sizeof(path), "%sframes.bin", base);
    frames = read_file(path, NFRAMES * FRAME_BYTES, NULL);
    snprintf(path, sizeof(path), "%sboxes.bin", base);
    boxes = read_file(path, NFRAMES * 4u * 4u, NULL);
    snprintf(path, sizeof(path), "%sexpected_rgb.bin", base);
    expected_rgb = read_file(path, NFRAMES * FRAME_BYTES, NULL);
    snprintf(path, sizeof(path), "%sexpected_nv12.bin", base);
    expected_nv12 = read_file(path, NFRAMES * FRAME_BYTES, NULL);
    snprintf(path, sizeof(path), "%snv12.bin", base);
    nv12 = read_file(path, NFRAMES * NV12_FRAME_BYTES, NULL);
    snprintf(path, sizeof(path), "%sroi_case.bin", base);
    roi_case = read_file(path, 4u * 4u, NULL);
    snprintf(path, sizeof(path), "%sroi_expected.bin", base);
    roi_expected = read_file(path, 6u * 4u, NULL);

    if (z8_bird_refine_info(&info) != 0 || info.in_w != 96u || info.in_h != 64u ||
        info.in_c != 3u || info.out_dim != 82u || info.scratch_bytes != 49152u ||
        info.num_layers != 11u || info.payload_bytes != 83880u ||
        info.header_crc32 != 0xa7c9dc6fu || info.payload_crc32 != 0x553ad061u) {
        fprintf(stderr, "info mismatch\n");
        return 1;
    }
    if (z8_bird_refine_selftest_entry(samples, scratch, sizeof(scratch),
                                      &entry_result) != 0) {
        entry_ok = 0u;
    } else {
        const int32_t *exp0 = (const int32_t *)expected;
        for (j = 0; j < 82u; ++j) {
            if (entry_result.outputs[j] != exp0[j]) {
                entry_ok = 0u;
            }
        }
    }

    for (i = 0; i < NSAMPLES; ++i) {
        const int32_t *exp = (const int32_t *)(expected + (size_t)i * 82u * 4u);        const int32_t *pol = (const int32_t *)(policy + (size_t)i * POLICY_FIELDS * 4u);
        const uint32_t *exp_crc = (const uint32_t *)(expected_crc + (size_t)i * 4u);
        if (z8_bird_refine_run_roi(samples + (size_t)i * SAMPLE_BYTES, scratch,
                                   sizeof(scratch), &result) != 0) {
            fprintf(stderr, "run_roi status sample %u\n", i);
            return 1;
        }
        if (result.output_crc32 != *exp_crc) {
            crc_mismatches += 1u;
        }
        for (j = 0; j < 82u; ++j) {
            int32_t d = max_i32_abs(result.outputs[j], exp[j]);
            if (d > max_q12) {
                max_q12 = d;
            }
            if (d != 0) {
                q12_mismatches += 1u;
            }
        }
        lock.present = (uint32_t)pol[0];
        lock.slot3_score = (uint32_t)pol[1];
        lock.raw_x_q16 = pol[2];
        lock.raw_y_q16 = pol[3];
        roi.frame_w = 384u;
        roi.frame_h = 256u;
        roi.x0_q16 = pol[4];
        roi.y0_q16 = pol[5];
        roi.w_q16 = pol[6];
        roi.h_q16 = pol[7];
        if (z8_bird_refine_apply_safe_policy(&result, &roi, &lock, &decision) != 0) {
            fprintf(stderr, "policy status sample %u\n", i);
            return 1;
        }
        if ((int32_t)decision.locked != pol[8] ||
            (int32_t)decision.refined != pol[9] ||
            (int32_t)decision.recovered != pol[10] ||
            decision.eye_x_q16 != pol[11] ||
            decision.eye_y_q16 != pol[12]) {
            policy_mismatches += 1u;
            fprintf(stderr,
                    "policy mismatch %u actual=%d,%d,%d,%d,%d expected=%d,%d,%d,%d,%d "
                    "logit=%d gate=%u xq16=%d yq16=%d curv=%d margin=%d\n",
                    i, (int)decision.locked, (int)decision.refined,
                    (int)decision.recovered, decision.eye_x_q16,
                    decision.eye_y_q16, pol[8], pol[9], pol[10], pol[11],
                    pol[12], result.bird_logit_q12, result.peak_gate,
                    result.x_q16, result.y_q16, result.peak_curvature_q12,
                    result.peak_margin_q12);
        }
    }

    for (i = 0; i < NFRAMES; ++i) {
        const int32_t *b = (const int32_t *)(boxes + (size_t)i * 4u * 4u);
        const uint8_t *exp_rgb = expected_rgb + (size_t)i * FRAME_BYTES;
        const uint8_t *exp_nv12 = expected_nv12 + (size_t)i * FRAME_BYTES;
        const uint8_t *frame = frames + (size_t)i * FRAME_BYTES;
        const uint8_t *nv = nv12 + (size_t)i * NV12_FRAME_BYTES;
        box.x0_q16 = b[0];
        box.y0_q16 = b[1];
        box.x1_q16 = b[2];
        box.y1_q16 = b[3];
        if (z8_bird_refine_crop_rgb888(frame, 96u, 64u, 96u * 3u, &box, crop) != 0) {
            fprintf(stderr, "crop_rgb status %u\n", i);
            return 1;
        }
        for (j = 0; j < FRAME_BYTES; ++j) {
            int32_t d = max_i32_abs(crop[j], exp_rgb[j]);
            if (d > max_rgb) {
                max_rgb = d;
            }
        }
        if (z8_bird_refine_crop_nv12(nv, nv + 96u * 64u, 96u, 64u, 96u, 96u,
                                     &box, crop) != 0) {
            fprintf(stderr, "crop_nv12 status %u\n", i);
            return 1;
        }
        for (j = 0; j < FRAME_BYTES; ++j) {
            int32_t d = max_i32_abs(crop[j], exp_nv12[j]);
            if (d > max_nv12) {
                max_nv12 = d;
            }
        }
    }

    pcnnp_box.cx_q16 = (int32_t)((const int32_t *)roi_case)[0];
    pcnnp_box.cy_q16 = (int32_t)((const int32_t *)roi_case)[1];
    pcnnp_box.w_q16 = (int32_t)((const int32_t *)roi_case)[2];
    pcnnp_box.h_q16 = (int32_t)((const int32_t *)roi_case)[3];
    if (z8_bird_refine_make_roi(&pcnnp_box, 384u, 256u, 0u, &roi_actual) != 0) {
        fprintf(stderr, "make_roi status\n");
        return 1;
    }
    for (j = 0; j < 6u; ++j) {
        if ((int32_t)(&roi_actual.frame_w)[j] != ((const int32_t *)roi_expected)[j]) {
            roi_mismatches += 1u;
        }
    }

    printf("stage2a_host samples=%u q12_mismatches=%u max_q12=%d "
           "policy_mismatches=%u crc_mismatches=%u max_rgb=%d max_nv12=%d "
           "roi_mismatches=%u entry_ok=%u\n",
           NSAMPLES, q12_mismatches, max_q12, policy_mismatches, crc_mismatches,
           max_rgb, max_nv12, roi_mismatches, entry_ok);
    (void)k;
    free(samples);
    free(expected);
    free(policy);
    free(expected_crc);
    free(frames);
    free(boxes);
    free(expected_rgb);
    free(expected_nv12);
    free(nv12);
    free(roi_case);
    free(roi_expected);
    return (q12_mismatches == 0u && policy_mismatches == 0u &&
            crc_mismatches == 0u && max_rgb == 0 && max_nv12 <= 1 &&
            roi_mismatches == 0u && entry_ok != 0u) ? 0 : 1;
}
