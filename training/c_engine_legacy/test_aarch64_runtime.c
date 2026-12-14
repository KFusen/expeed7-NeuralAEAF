/*
 * Bare-metal AArch64 runtime parity harness.
 *
 * This is linked with z8ai_infer.c and a generated .S file that embeds one
 * .z8ai model and one raw RGB input via .incbin.  It uses raw Linux
 * write/exit syscalls so it can run under qemu-aarch64 without any libc.
 *
 * The scalar build is compiled with -mgeneral-regs-only; the NEON build is
 * compiled with -DZ8AI_ENABLE_NEON.  Both must print identical text.
 */
#include <stddef.h>
#include <stdint.h>

#include "z8ai_infer.h"

extern const uint8_t model_data[];
extern const uint8_t model_end[];
extern const uint8_t input_data[];
extern const uint8_t input_end[];

static uint8_t scratch[131072];
static int32_t output[512];
static char text[32768];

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

static char *put_hex8(char *p, uint32_t value)
{
    static const char digits[] = "0123456789abcdef";
    int shift;
    for (shift = 28; shift >= 0; shift -= 4) {
        *p++ = digits[(value >> (uint32_t)shift) & 0xFu];
    }
    return p;
}

static long syscall3(long number, long a0, long a1, long a2)
{
    register long x8 __asm__("x8") = number;
    register long x0 __asm__("x0") = a0;
    register long x1 __asm__("x1") = a1;
    register long x2 __asm__("x2") = a2;
    __asm__ volatile("svc 0"
                     : "+r"(x0)
                     : "r"(x8), "r"(x1), "r"(x2)
                     : "memory");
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
        long written =
            syscall3(64, 1, (long)(const void *)(data + offset), (long)(length - offset));
        if (written <= 0) {
            break;
        }
        offset += (size_t)written;
    }
}

void _start(void)
{
    z8ai_info_t info;
    z8ai_trace_t trace;
    size_t model_len = (size_t)(model_end - model_data);
    size_t input_len = (size_t)(input_end - input_data);
    char *p = text;
    int rc;
    uint32_t i;

    rc = z8ai_validate(model_data, model_len, &info);
    if (rc != Z8AI_OK) {
        p = put_str(p, "error=");
        p = put_i32(p, rc);
        p = put_str(p, "\n");
        write_stdout(text, (size_t)(p - text));
        syscall1(93, 2);
        for (;;) {
        }
    }
    if (input_len != (size_t)info.in_w * (size_t)info.in_h * (size_t)info.in_c ||
        (size_t)info.scratch_bytes > sizeof(scratch) ||
        (size_t)info.out_dim > sizeof(output) / sizeof(output[0])) {
        p = put_str(p, "error=-99\n");
        write_stdout(text, (size_t)(p - text));
        syscall1(93, 2);
        for (;;) {
        }
    }

    rc = z8ai_infer(model_data, model_len, input_data, output, scratch,
                    sizeof(scratch), &trace);
    if (rc != Z8AI_OK) {
        p = put_str(p, "error=");
        p = put_i32(p, rc);
        p = put_str(p, "\n");
        write_stdout(text, (size_t)(p - text));
        syscall1(93, 2);
        for (;;) {
        }
    }

    p = put_str(p, "ok=1\nout=");
    for (i = 0; i < (uint32_t)info.out_dim; ++i) {
        if (i != 0u) {
            *p++ = ',';
        }
        p = put_i32(p, output[i]);
    }
    p = put_str(p, "\nout_checksum=0x");
    p = put_hex8(p, trace.output_checksum);
    p = put_str(p, "\ntrace_layers=");
    p = put_u32(p, trace.num_layers);
    p = put_str(p, "\n");
    for (i = 0; i < trace.num_layers; ++i) {
        p = put_str(p, "layer=");
        p = put_u32(p, i);
        p = put_str(p, " op=");
        p = put_u32(p, trace.layers[i].op);
        p = put_str(p, " out_bytes=");
        p = put_u32(p, trace.layers[i].out_bytes);
        p = put_str(p, " checksum=0x");
        p = put_hex8(p, trace.layers[i].checksum);
        p = put_str(p, "\n");
    }
    write_stdout(text, (size_t)(p - text));
    syscall1(93, 0);
    for (;;) {
    }
}
