/*
 * Bare-metal aarch64 qemu user-mode parity harness for Stage 2A.
 * Uses raw Linux write/exit syscalls; no libc.
 */
#include <stddef.h>
#include <stdint.h>

#include "z8_bird_refine_runtime.h"

extern const uint8_t samples_data[];
extern const uint8_t expected_data[];
extern const uint8_t policy_data[];
extern const uint8_t expected_crc_data[];

#define NSAMPLES 16u
#define SAMPLE_BYTES (96u * 64u * 3u)
#define POLICY_FIELDS 13u

static uint8_t scratch[Z8_BIRD_REFINE_SCRATCH_BYTES];
static char text[4096];

static char *put_str(char *p, const char *s)
{
    while (*s != '\0') {
        *p++ = *s++;
    }
    return p;
}

static char *put_u32(char *p, uint32_t value)
{
    char tmp[10];
    uint32_t count = 0;
    if (value == 0u) {
        *p++ = '0';
        return p;
    }
    while (value != 0u) {
        tmp[count++] = (char)('0' + (value % 10u));
        value /= 10u;
    }
    while (count != 0u) {
        *p++ = tmp[--count];
    }
    return p;
}

static char *put_i32(char *p, int32_t value)
{
    uint32_t magnitude;
    if (value < 0) {
        *p++ = '-';
        magnitude = (uint32_t)(-(int64_t)value);
    } else {
        magnitude = (uint32_t)value;
    }
    return put_u32(p, magnitude);
}

static long syscall3(long number, long a0, long a1, long a2)
{
    register long x8 __asm__("x8") = number;
    register long x0 __asm__("x0") = a0;
    register long x1 __asm__("x1") = a1;
    register long x2 __asm__("x2") = a2;
    __asm__ volatile("svc 0" : "+r"(x0) : "r"(x8), "r"(x1), "r"(x2) : "memory");
    return x0;
}

static long syscall1(long number, long a0)
{
    register long x8 __asm__("x8") = number;
    register long x0 __asm__("x0") = a0;
    __asm__ volatile("svc 0" : "+r"(x0) : "r"(x8) : "memory");
    return x0;
}

static void write_stdout(const char *data, size_t length)
{
    size_t offset = 0;
    while (offset < length) {
        long written = syscall3(64, 1, (long)(const void *)(data + offset),
                                (long)(length - offset));
        if (written <= 0) {
            break;
        }
        offset += (size_t)written;
    }
}

void _start(void)
{
    z8_bird_refine_info_t info;
    z8_bird_refine_result_t result;
    z8_bird_refine_result_t entry_result;
    uint32_t entry_ok = 1u;
    z8_safe_decision_t decision;
    z8_pcnnp_lock_t lock;
    z8_roi_map_t roi;
    const int32_t *expected = (const int32_t *)(const void *)expected_data;
    const int32_t *policy = (const int32_t *)(const void *)policy_data;
    const uint32_t *crc = (const uint32_t *)(const void *)expected_crc_data;
    uint32_t i;
    uint32_t j;
    uint32_t q12_mismatches = 0u;
    uint32_t policy_mismatches = 0u;
    uint32_t crc_mismatches = 0u;
    int32_t max_q12 = 0;
    char *p;
    int32_t rc;

    rc = z8_bird_refine_info(&info);
    if (rc != 0 || info.in_w != 96u || info.in_h != 64u || info.in_c != 3u ||
        info.out_dim != 82u || info.scratch_bytes != 49152u ||
        info.header_crc32 != 0xa7c9dc6fu || info.payload_crc32 != 0x553ad061u) {
        p = text;
        p = put_str(p, "info_error=");
        p = put_i32(p, rc);
        p = put_str(p, "\n");
        write_stdout(text, (size_t)(p - text));
        syscall1(93, 2);
        for (;;) {
        }
    }
    rc = z8_bird_refine_selftest_entry(samples_data, scratch, sizeof(scratch),
                                       &entry_result);
    if (rc != 0) {
        entry_ok = 0u;
    } else {
        for (j = 0u; j < 82u; ++j) {
            if (entry_result.outputs[j] != expected[j]) {
                entry_ok = 0u;
            }
        }
    }
    for (i = 0u; i < NSAMPLES; ++i) {
        const int32_t *exp = expected + (size_t)i * 82u;
        const int32_t *pol = policy + (size_t)i * POLICY_FIELDS;
        rc = z8_bird_refine_run_roi(samples_data + (size_t)i * SAMPLE_BYTES,
                                    scratch, sizeof(scratch), &result);
        if (rc != 0) {
            q12_mismatches += 1u;
            continue;
        }
        if (result.output_crc32 != crc[i]) {
            crc_mismatches += 1u;
        }
        for (j = 0u; j < 82u; ++j) {
            int64_t d = (int64_t)result.outputs[j] - (int64_t)exp[j];
            if (d < 0) {
                d = -d;
            }
            if (d > max_q12) {
                max_q12 = (int32_t)d;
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
        rc = z8_bird_refine_apply_safe_policy(&result, &roi, &lock, &decision);
        if (rc != 0 || (int32_t)decision.locked != pol[8] ||
            (int32_t)decision.refined != pol[9] ||
            (int32_t)decision.recovered != pol[10] ||
            decision.eye_x_q16 != pol[11] || decision.eye_y_q16 != pol[12]) {
            policy_mismatches += 1u;
        }
    }
    p = text;
    p = put_str(p, "stage2a_qemu samples=");
    p = put_u32(p, NSAMPLES);
    p = put_str(p, " q12_mismatches=");
    p = put_u32(p, q12_mismatches);
    p = put_str(p, " max_q12=");
    p = put_i32(p, max_q12);
    p = put_str(p, " policy_mismatches=");
    p = put_u32(p, policy_mismatches);
    p = put_str(p, " crc_mismatches=");
    p = put_u32(p, crc_mismatches);
    p = put_str(p, " entry_ok=");
    p = put_u32(p, entry_ok);
    p = put_str(p, "\n");
    write_stdout(text, (size_t)(p - text));
    syscall1(93, (q12_mismatches == 0u && policy_mismatches == 0u &&
                  crc_mismatches == 0u && entry_ok != 0u) ? 0 : 1);
    for (;;) {
    }
}
