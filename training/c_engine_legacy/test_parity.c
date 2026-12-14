/*
 * Host-only parity CLI for the Z8AI engine.
 *
 * This tool may use libc (the engine itself may not).  It reads a .z8ai
 * model plus one raw RGB NHWC .bin input, runs the inference, and prints
 * the int32 Q12 output, per-layer byte counts and CRC32 checksums in a
 * line-oriented format that run_verify.py parses.
 *
 * Usage: test_parity model.z8ai input.bin
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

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
        fprintf(stderr, "error: cannot seek %s\n", path);
        return NULL;
    }
    length = ftell(fp);
    if (length < 0) {
        fclose(fp);
        fprintf(stderr, "error: cannot tell %s\n", path);
        return NULL;
    }
    if (fseek(fp, 0, SEEK_SET) != 0) {
        fclose(fp);
        fprintf(stderr, "error: cannot rewind %s\n", path);
        return NULL;
    }
    data = (uint8_t *)malloc((size_t)length + 1u);
    if (data == NULL) {
        fclose(fp);
        fprintf(stderr, "error: out of memory reading %s\n", path);
        return NULL;
    }
    got = fread(data, 1u, (size_t)length, fp);
    fclose(fp);
    if (got != (size_t)length) {
        free(data);
        fprintf(stderr, "error: short read on %s\n", path);
        return NULL;
    }
    *out_len = (size_t)length;
    return data;
}

/* ------------------------------------------------------------------ */
/* Host-only self-test for rectangular kernels and boundary rejects    */
/* ------------------------------------------------------------------ */

#define SELFTEST_LAYERS 2u
#define SELFTEST_PAYLOAD 36u
#define SELFTEST_IN_W 3
#define SELFTEST_IN_H 2
#define SELFTEST_INPUT_BYTES 6

static const int8_t selftest_w0[6] = {1, -1, 2, -2, 0, 1};

static uint32_t selftest_crc32(const uint8_t *data, size_t len)
{
    uint32_t crc = 0xFFFFFFFFu;
    size_t i;
    for (i = 0; i < len; ++i) {
        uint32_t byte = (uint32_t)data[i];
        uint32_t j;
        crc ^= byte;
        for (j = 0; j < 8u; ++j) {
            uint32_t mask = 0u - (crc & 1u);
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return crc ^ 0xFFFFFFFFu;
}

static int64_t selftest_round_shift(int64_t value, int32_t shift)
{
    uint64_t magnitude;
    uint64_t half;
    if (shift <= 0) {
        return value;
    }
    half = (uint64_t)1u << (uint32_t)(shift - 1);
    magnitude = (value >= 0) ? (uint64_t)value : (uint64_t)(-value);
    magnitude = (magnitude + half) >> (uint32_t)shift;
    return (value >= 0) ? (int64_t)magnitude : -(int64_t)magnitude;
}

static int32_t selftest_quantize(uint8_t value, int32_t scale_q16,
                                 int32_t zero_point)
{
    int64_t den = 255LL * (int64_t)scale_q16;
    int64_t num = (int64_t)value * 65536LL;
    int64_t q = (num + den / 2) / den + (int64_t)zero_point;
    if (q < -128) {
        q = -128;
    }
    if (q > 127) {
        q = 127;
    }
    return (int32_t)q;
}

static size_t selftest_build_model(uint8_t *model, size_t cap)
{
    const size_t total =
        (size_t)Z8AI_HEADER_SIZE + (size_t)SELFTEST_LAYERS * Z8AI_LAYER_SIZE +
        (size_t)SELFTEST_PAYLOAD;
    z8ai_header_t *h;
    z8ai_layer_t *l0;
    z8ai_layer_t *l1;
    uint8_t *payload;
    int8_t w1 = 1;
    int32_t zero = 0;
    int32_t mult0 = 1;
    int32_t shift0 = 4;
    int32_t mult1 = 4096;
    int32_t shift1 = 0;

    if (model == NULL || cap < total) {
        return 0u;
    }
    memset(model, 0, total);
    h = (z8ai_header_t *)(void *)model;
    l0 = (z8ai_layer_t *)(void *)(model + Z8AI_HEADER_SIZE);
    l1 = (z8ai_layer_t *)(void *)(model + Z8AI_HEADER_SIZE + Z8AI_LAYER_SIZE);
    payload = model + Z8AI_HEADER_SIZE + SELFTEST_LAYERS * Z8AI_LAYER_SIZE;

    h->magic[0] = (uint8_t)Z8AI_MAGIC0;
    h->magic[1] = (uint8_t)Z8AI_MAGIC1;
    h->magic[2] = (uint8_t)Z8AI_MAGIC2;
    h->magic[3] = (uint8_t)Z8AI_MAGIC3;
    h->version = Z8AI_VERSION;
    h->model_kind = Z8AI_MODEL_BIRD_REFINE;
    h->in_w = SELFTEST_IN_W;
    h->in_h = SELFTEST_IN_H;
    h->in_c = 1;
    h->num_layers = SELFTEST_LAYERS;
    h->out_dim = 1;
    h->head1_dim = 1;
    h->head2_dim = 0;
    h->flags = 0;
    h->scratch_bytes = 2u * (uint32_t)(SELFTEST_IN_W * SELFTEST_IN_H);
    h->payload_bytes = SELFTEST_PAYLOAD;
    h->in_scale_q16 = 257;
    h->in_zp = -128;
    h->out_scale_q16 = 4096;
    h->out_zp = 0;

    l0->op = Z8AI_OP_DWCONV2D;
    l0->in_c = 1;
    l0->out_c = 1;
    l0->k = (uint16_t)Z8AI_KERNEL_ENCODE(2, 3);
    l0->stride = 1;
    l0->pad = 0;
    l0->activation = Z8AI_ACT_NONE;
    l0->flags = 0;
    l0->in_zp = -128;
    l0->out_zp = 0;
    l0->weight_off = 0;
    l0->weight_bytes = 6;
    l0->bias_off = 8;
    l0->bias_bytes = 4;
    l0->mult_off = 12;
    l0->shift_off = 16;

    l1->op = Z8AI_OP_LINEAR;
    l1->in_c = 1;
    l1->out_c = 1;
    l1->k = 1;
    l1->stride = 1;
    l1->pad = 0;
    l1->activation = Z8AI_ACT_NONE;
    l1->flags = (uint16_t)Z8AI_LAYER_FLAG_OUT_Q12;
    l1->in_zp = 0;
    l1->out_zp = 0;
    l1->weight_off = 20;
    l1->weight_bytes = 1;
    l1->bias_off = 24;
    l1->bias_bytes = 4;
    l1->mult_off = 28;
    l1->shift_off = 32;

    memcpy(payload + 0, selftest_w0, 6u);
    memcpy(payload + 8, &zero, 4u);
    memcpy(payload + 12, &mult0, 4u);
    memcpy(payload + 16, &shift0, 4u);
    memcpy(payload + 20, &w1, 1u);
    memcpy(payload + 24, &zero, 4u);
    memcpy(payload + 28, &mult1, 4u);
    memcpy(payload + 32, &shift1, 4u);

    h->payload_crc32 = selftest_crc32(payload, SELFTEST_PAYLOAD);
    h->header_crc32 = selftest_crc32(model, Z8AI_HEADER_CRC_OFFSET);
    return total;
}

static int selftest_fail(const char *what)
{
    printf("selftest=fail case=%s\n", what);
    return 1;
}

static int selftest_run(void)
{
    uint8_t model[Z8AI_HEADER_SIZE + SELFTEST_LAYERS * Z8AI_LAYER_SIZE +
                  SELFTEST_PAYLOAD];
    uint8_t input[SELFTEST_INPUT_BYTES] = {0, 255, 0, 255, 0, 255};
    uint8_t scratch[2u * SELFTEST_INPUT_BYTES];
    int32_t out[1] = {0};
    z8ai_info_t info;
    z8ai_trace_t trace;
    z8ai_layer_t *l0;
    size_t model_len;
    int rc;
    int64_t acc = 0;
    int64_t scaled;
    int32_t expected;
    int i;
    int negative_cases = 0;
    uint16_t saved_k;

    model_len = selftest_build_model(model, sizeof(model));
    if (model_len == 0u) {
        return selftest_fail("build");
    }
    rc = z8ai_validate(model, model_len, &info);
    if (rc != Z8AI_OK) {
        return selftest_fail("validate-valid-rect");
    }
    if (info.scratch_bytes != sizeof(scratch) ||
        info.max_tensor_bytes != (uint32_t)SELFTEST_INPUT_BYTES) {
        return selftest_fail("scratch-size");
    }
    rc = z8ai_infer(model, model_len, input, out, scratch, sizeof(scratch),
                    &trace);
    if (rc != Z8AI_OK) {
        return selftest_fail("infer-valid-rect");
    }
    if (trace.num_layers != SELFTEST_LAYERS ||
        trace.layers[0].op != Z8AI_OP_DWCONV2D ||
        trace.layers[0].out_bytes != 1u ||
        trace.layers[1].op != Z8AI_OP_LINEAR ||
        trace.layers[1].out_bytes != 4u) {
        return selftest_fail("trace-shape");
    }

    for (i = 0; i < SELFTEST_INPUT_BYTES; ++i) {
        int32_t q = selftest_quantize(input[i], 257, -128);
        acc += ((int64_t)q - (-128)) * (int64_t)selftest_w0[i];
    }
    scaled = selftest_round_shift(acc * 1, 4);
    if (scaled < -128) {
        scaled = -128;
    }
    if (scaled > 127) {
        scaled = 127;
    }
    expected = (int32_t)scaled * 4096;
    if (out[0] != expected) {
        return selftest_fail("rect-value");
    }
    /* The 2x3 kernel on this input must produce a negative ACT_NONE value. */
    if (scaled >= 0) {
        return selftest_fail("signed-act-none");
    }

    l0 = (z8ai_layer_t *)(void *)(model + Z8AI_HEADER_SIZE);
    saved_k = l0->k;

    l0->k = 0u;
    rc = z8ai_validate(model, model_len, &info);
    if (rc == Z8AI_OK) {
        return selftest_fail("reject-k0");
    }
    negative_cases += 1;

    l0->k = (uint16_t)Z8AI_KERNEL_ENCODE(4, 5);
    rc = z8ai_validate(model, model_len, &info);
    if (rc == Z8AI_OK) {
        return selftest_fail("reject-empty-out");
    }
    negative_cases += 1;

    l0->k = 0x0202u; /* kh == kw == 2 but stored non-canonically */
    rc = z8ai_validate(model, model_len, &info);
    if (rc == Z8AI_OK) {
        return selftest_fail("reject-noncanonical-k");
    }
    negative_cases += 1;

    l0->k = saved_k;
    l0->stride = 0;
    rc = z8ai_validate(model, model_len, &info);
    if (rc == Z8AI_OK) {
        return selftest_fail("reject-stride0");
    }
    negative_cases += 1;
    l0->stride = 1;

    l0->weight_bytes = 5;
    rc = z8ai_validate(model, model_len, &info);
    if (rc == Z8AI_OK) {
        return selftest_fail("reject-weight-bytes");
    }
    negative_cases += 1;
    l0->weight_bytes = 6;

    rc = z8ai_validate(model, model_len, &info);
    if (rc != Z8AI_OK) {
        return selftest_fail("restore-valid");
    }

    printf("selftest=ok\n");
    printf("selftest_kernel=%u\n", (unsigned)Z8AI_KERNEL_ENCODE(2, 3));
    printf("selftest_out=%d\n", (int)out[0]);
    printf("selftest_expected=%d\n", (int)expected);
    printf("selftest_negative_cases=%d\n", negative_cases);
    return 0;
}

int main(int argc, char **argv)
{
    uint8_t *model = NULL;
    uint8_t *input = NULL;
    uint8_t *scratch = NULL;
    int32_t *output = NULL;
    size_t model_len = 0;
    size_t input_len = 0;
    size_t expected_input;
    z8ai_info_t info;
    z8ai_trace_t trace;
    int rc;
    uint32_t i;

    if (argc == 2 && strcmp(argv[1], "--selftest") == 0) {
        return selftest_run();
    }
    if (argc == 3 && strcmp(argv[1], "--validate") == 0) {
        model = read_file(argv[2], &model_len);
        if (model == NULL) {
            return 2;
        }
        rc = z8ai_validate(model, model_len, &info);
        printf("validate_rc=%d\n", rc);
        free(model);
        return (rc == Z8AI_OK) ? 0 : 3;
    }
    if (argc != 3 && argc != 4) {
        fprintf(stderr,
                "usage: %s model.z8ai input.bin [--dump]\n"
                "       %s --validate model.z8ai\n"
                "       %s --selftest\n",
                argv[0], argv[0], argv[0]);
        return 2;
    }
    model = read_file(argv[1], &model_len);
    if (model == NULL) {
        return 2;
    }
    input = read_file(argv[2], &input_len);
    if (input == NULL) {
        free(model);
        return 2;
    }

    rc = z8ai_validate(model, model_len, &info);
    if (rc != Z8AI_OK) {
        fprintf(stderr, "error: z8ai_validate failed: %d\n", rc);
        free(input);
        free(model);
        return 2;
    }
    expected_input = (size_t)info.in_w * (size_t)info.in_h * (size_t)info.in_c;
    if (input_len != expected_input) {
        fprintf(stderr, "error: input length %zu != expected %zu\n", input_len,
                expected_input);
        free(input);
        free(model);
        return 2;
    }
    scratch = (uint8_t *)malloc((size_t)info.scratch_bytes);
    output = (int32_t *)malloc((size_t)info.out_dim * sizeof(int32_t));
    if (scratch == NULL || output == NULL) {
        fprintf(stderr, "error: out of memory\n");
        free(output);
        free(scratch);
        free(input);
        free(model);
        return 2;
    }

    rc = z8ai_infer(model, model_len, input, output, scratch,
                    (size_t)info.scratch_bytes, &trace);
    if (rc != Z8AI_OK) {
        fprintf(stderr, "error: z8ai_infer failed: %d\n", rc);
        free(output);
        free(scratch);
        free(input);
        free(model);
        return 2;
    }

    printf("ok=1\n");
    printf("version=%u\n", (unsigned)info.version);
    printf("model_kind=%u\n", (unsigned)info.model_kind);
    printf("in_w=%u\n", (unsigned)info.in_w);
    printf("in_h=%u\n", (unsigned)info.in_h);
    printf("in_c=%u\n", (unsigned)info.in_c);
    printf("out_dim=%u\n", (unsigned)info.out_dim);
    printf("head1_dim=%u\n", (unsigned)info.head1_dim);
    printf("head2_dim=%u\n", (unsigned)info.head2_dim);
    printf("num_layers=%u\n", (unsigned)info.num_layers);
    printf("scratch_bytes=%u\n", (unsigned)info.scratch_bytes);
    printf("max_tensor_bytes=%u\n", (unsigned)info.max_tensor_bytes);
    printf("payload_bytes=%u\n", (unsigned)info.payload_bytes);
    printf("model_bytes=%zu\n", model_len);
    printf("out=");
    for (i = 0; i < (uint32_t)info.out_dim; ++i) {
        printf("%s%d", (i == 0u) ? "" : ",", (int)output[i]);
    }
    printf("\n");
    if (trace.num_layers != (uint32_t)info.num_layers) {
        fprintf(stderr, "error: trace layer count mismatch\n");
        free(output);
        free(scratch);
        free(input);
        free(model);
        return 2;
    }
    printf("out_checksum=0x%08x\n", (unsigned)trace.output_checksum);
    printf("trace_layers=%u\n", (unsigned)trace.num_layers);
    for (i = 0; i < trace.num_layers; ++i) {
        printf("layer=%u op=%u out_bytes=%u checksum=0x%08x\n", (unsigned)i,
               (unsigned)trace.layers[i].op,
               (unsigned)trace.layers[i].out_bytes,
               (unsigned)trace.layers[i].checksum);
    }
    if (argc == 4) {
        const uint8_t *dump = scratch + info.max_tensor_bytes;
        uint32_t limit = trace.layers[0].out_bytes;
        if (limit > 256u) {
            limit = 256u;
        }
        printf("dump=");
        for (i = 0; i < limit; ++i) {
            printf("%s%u", (i == 0u) ? "" : ",", (unsigned)dump[i]);
        }
        printf("\n");
    }

    free(output);
    free(scratch);
    free(input);
    free(model);
    return 0;
}
