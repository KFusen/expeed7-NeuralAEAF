/*
 * Z8AI v1 binary container definitions.
 *
 * This header is shared by the freestanding inference engine and the host
 * parity test.  It only needs <stdint.h> and <stddef.h>.
 *
 * Layout (little-endian):
 *   offset 0   : z8ai_header_t                 64 bytes
 *   offset 64  : z8ai_layer_t[num_layers]      48 bytes each
 *   offset ... : payload                       payload_bytes
 *
 * The compiler-independent layout is locked down with _Static_assert below.
 */
#ifndef Z8AI_FORMAT_H
#define Z8AI_FORMAT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define Z8AI_MAGIC0 0x5Au /* 'Z' */
#define Z8AI_MAGIC1 0x38u /* '8' */
#define Z8AI_MAGIC2 0x41u /* 'A' */
#define Z8AI_MAGIC3 0x49u /* 'I' */

#define Z8AI_VERSION 1u
#define Z8AI_HEADER_SIZE 64u
#define Z8AI_LAYER_SIZE 48u
#define Z8AI_HEADER_CRC_OFFSET 60u
#define Z8AI_MAX_LAYERS 64u
#define Z8AI_MAX_DIM 4096u
#define Z8AI_MAX_KERNEL 64u

/*
 * Backward-compatible rectangular kernel encoding in the 16-bit `k` field.
 *
 *   kh = k & 0xFF
 *   kw = (k >> 8) ? ((k >> 8) & 0xFF) : kh
 *
 * Square kernels store kh directly, so historical k = 1/3/5/7 models are
 * bit-for-bit unchanged.  Rectangular kernels store (kw << 8) | kh, e.g.
 * 8 x 12 -> 0x0C08.  GAP uses k = 0 and LINEAR uses k = 1.
 */
#define Z8AI_KERNEL_KH(k) ((int)((k) & 0xFFu))
#define Z8AI_KERNEL_KW(k) \
    ((((k) >> 8) != 0u) ? (int)(((k) >> 8) & 0xFFu) : (int)((k) & 0xFFu))
#define Z8AI_KERNEL_ENCODE(kh, kw)                       \
    (((kh) == (kw))                                      \
         ? (uint16_t)(kh)                                \
         : (uint16_t)((((uint16_t)(kw)) << 8) | (uint16_t)(kh)))

#define Z8AI_OP_CONV2D 1u
#define Z8AI_OP_DWCONV2D 2u
#define Z8AI_OP_GAP 3u
#define Z8AI_OP_LINEAR 4u

#define Z8AI_ACT_NONE 0u
#define Z8AI_ACT_RELU6_Q 1u

#define Z8AI_LAYER_FLAG_OUT_Q12 1u

#define Z8AI_MODEL_BIRD_REFINE 1u
#define Z8AI_MODEL_LAND5 2u
#define Z8AI_MODEL_FACE_VIP_DUAL 3u

#pragma pack(push, 1)
typedef struct z8ai_header {
    uint8_t magic[4];
    uint16_t version;
    uint16_t model_kind;
    uint16_t in_w;
    uint16_t in_h;
    uint16_t in_c;
    uint16_t num_layers;
    uint16_t out_dim;
    uint16_t head1_dim;
    uint16_t head2_dim;
    uint16_t flags;
    uint32_t scratch_bytes;
    uint32_t payload_bytes;
    uint32_t payload_crc32;
    int32_t in_scale_q16;
    int32_t in_zp;
    int32_t out_scale_q16;
    int32_t out_zp;
    uint16_t reserved16;
    uint16_t reserved16b;
    uint32_t reserved32;
    uint32_t header_crc32;
} z8ai_header_t;

typedef struct z8ai_layer {
    uint16_t op;
    uint16_t in_c;
    uint16_t out_c;
    uint16_t k;
    uint16_t stride;
    uint16_t pad;
    uint16_t activation;
    uint16_t flags;
    int32_t in_zp;
    int32_t out_zp;
    uint32_t weight_off;
    uint32_t weight_bytes;
    uint32_t bias_off;
    uint32_t bias_bytes;
    uint32_t mult_off;
    uint32_t shift_off;
} z8ai_layer_t;
#pragma pack(pop)

_Static_assert(sizeof(z8ai_header_t) == Z8AI_HEADER_SIZE,
               "Z8AI header must be exactly 64 bytes");
_Static_assert(sizeof(z8ai_layer_t) == Z8AI_LAYER_SIZE,
               "Z8AI layer descriptor must be exactly 48 bytes");

_Static_assert(offsetof(z8ai_header_t, magic) == 0, "header.magic offset");
_Static_assert(offsetof(z8ai_header_t, version) == 4, "header.version offset");
_Static_assert(offsetof(z8ai_header_t, model_kind) == 6,
               "header.model_kind offset");
_Static_assert(offsetof(z8ai_header_t, in_w) == 8, "header.in_w offset");
_Static_assert(offsetof(z8ai_header_t, in_h) == 10, "header.in_h offset");
_Static_assert(offsetof(z8ai_header_t, in_c) == 12, "header.in_c offset");
_Static_assert(offsetof(z8ai_header_t, num_layers) == 14,
               "header.num_layers offset");
_Static_assert(offsetof(z8ai_header_t, out_dim) == 16,
               "header.out_dim offset");
_Static_assert(offsetof(z8ai_header_t, head1_dim) == 18,
               "header.head1_dim offset");
_Static_assert(offsetof(z8ai_header_t, head2_dim) == 20,
               "header.head2_dim offset");
_Static_assert(offsetof(z8ai_header_t, flags) == 22, "header.flags offset");
_Static_assert(offsetof(z8ai_header_t, scratch_bytes) == 24,
               "header.scratch_bytes offset");
_Static_assert(offsetof(z8ai_header_t, payload_bytes) == 28,
               "header.payload_bytes offset");
_Static_assert(offsetof(z8ai_header_t, payload_crc32) == 32,
               "header.payload_crc32 offset");
_Static_assert(offsetof(z8ai_header_t, in_scale_q16) == 36,
               "header.in_scale_q16 offset");
_Static_assert(offsetof(z8ai_header_t, in_zp) == 40, "header.in_zp offset");
_Static_assert(offsetof(z8ai_header_t, out_scale_q16) == 44,
               "header.out_scale_q16 offset");
_Static_assert(offsetof(z8ai_header_t, out_zp) == 48, "header.out_zp offset");
_Static_assert(offsetof(z8ai_header_t, header_crc32) == 60,
               "header.header_crc32 offset");

_Static_assert(offsetof(z8ai_layer_t, op) == 0, "layer.op offset");
_Static_assert(offsetof(z8ai_layer_t, in_c) == 2, "layer.in_c offset");
_Static_assert(offsetof(z8ai_layer_t, out_c) == 4, "layer.out_c offset");
_Static_assert(offsetof(z8ai_layer_t, k) == 6, "layer.k offset");
_Static_assert(offsetof(z8ai_layer_t, stride) == 8, "layer.stride offset");
_Static_assert(offsetof(z8ai_layer_t, pad) == 10, "layer.pad offset");
_Static_assert(offsetof(z8ai_layer_t, activation) == 12,
               "layer.activation offset");
_Static_assert(offsetof(z8ai_layer_t, flags) == 14, "layer.flags offset");
_Static_assert(offsetof(z8ai_layer_t, in_zp) == 16, "layer.in_zp offset");
_Static_assert(offsetof(z8ai_layer_t, out_zp) == 20, "layer.out_zp offset");
_Static_assert(offsetof(z8ai_layer_t, weight_off) == 24,
               "layer.weight_off offset");
_Static_assert(offsetof(z8ai_layer_t, weight_bytes) == 28,
               "layer.weight_bytes offset");
_Static_assert(offsetof(z8ai_layer_t, bias_off) == 32,
               "layer.bias_off offset");
_Static_assert(offsetof(z8ai_layer_t, bias_bytes) == 36,
               "layer.bias_bytes offset");
_Static_assert(offsetof(z8ai_layer_t, mult_off) == 40,
               "layer.mult_off offset");
_Static_assert(offsetof(z8ai_layer_t, shift_off) == 44,
               "layer.shift_off offset");

#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__)
_Static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__,
               "Z8AI v1 requires a little-endian target");
#endif

#ifdef __cplusplus
}
#endif

#endif /* Z8AI_FORMAT_H */
