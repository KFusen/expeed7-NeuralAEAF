/*
 * Z8AI v1 freestanding inference engine.
 *
 * Hard constraints:
 *   - no malloc/free, no heap use at all;
 *   - no writable static or global storage (.data == 0, .bss == 0);
 *   - no libc I/O and no floating point;
 *   - caller supplies a ping-pong scratch buffer of at least
 *     header->scratch_bytes bytes; the engine validates the length first;
 *   - optional NEON acceleration is compiled in only when both
 *     Z8AI_ENABLE_NEON and __ARM_NEON are defined.  The NEON path is
 *     bit-exact with the scalar path by construction (integer additions
 *     are exact; only the order in which exact integer partial sums are
 *     combined changes).
 *
 * The scalar build is intended to be compiled with -mgeneral-regs-only so
 * that an EL1 integration cannot accidentally clobber floating point/SIMD
 * state.
 */
#ifndef Z8AI_INFER_H
#define Z8AI_INFER_H

#include <stddef.h>
#include <stdint.h>

#include "z8ai_format.h"

#ifdef __cplusplus
extern "C" {
#endif

#define Z8AI_OK 0
#define Z8AI_ERR_ARG (-1)
#define Z8AI_ERR_MAGIC (-2)
#define Z8AI_ERR_VERSION (-3)
#define Z8AI_ERR_HEADER_CRC (-4)
#define Z8AI_ERR_PAYLOAD_CRC (-5)
#define Z8AI_ERR_LENGTH (-6)
#define Z8AI_ERR_LIMIT (-7)
#define Z8AI_ERR_SCRATCH (-8)
#define Z8AI_ERR_LAYER (-9)
#define Z8AI_ERR_BOUNDS (-10)
#define Z8AI_ERR_ALIGN (-11)
#define Z8AI_ERR_QUANT (-12)
#define Z8AI_ERR_SPACE (-13)

typedef struct z8ai_info {
    uint16_t version;
    uint16_t model_kind;
    uint16_t in_w;
    uint16_t in_h;
    uint16_t in_c;
    uint16_t out_dim;
    uint16_t head1_dim;
    uint16_t head2_dim;
    uint32_t num_layers;
    uint32_t scratch_bytes;
    uint32_t max_tensor_bytes;
    uint32_t payload_bytes;
} z8ai_info_t;

typedef struct z8ai_layer_trace {
    uint32_t op;
    uint32_t out_bytes;
    uint32_t checksum; /* IEEE CRC32 over the raw output bytes */
} z8ai_layer_trace_t;

typedef struct z8ai_trace {
    uint32_t num_layers;
    uint32_t out_bytes;
    uint32_t output_checksum;
    z8ai_layer_trace_t layers[Z8AI_MAX_LAYERS];
} z8ai_trace_t;

/*
 * Validate magic, version, both CRC32s, the layer table, every payload
 * offset/length, the scratch requirement and the output contract.
 *
 * `info` may be NULL.  Returns Z8AI_OK or a negative Z8AI_ERR_* code.
 */
int z8ai_validate(const uint8_t *model, size_t model_len, z8ai_info_t *info);

/*
 * Run a complete inference.
 *
 * model/model_len : validated .z8ai bytes
 * rgb_u8          : in_h * in_w * in_c RGB bytes, NHWC
 * out_int32_q12   : out_dim int32 values in Q12 (divide by 4096 for float)
 * scratch         : caller-owned ping-pong workspace
 * scratch_len     : must be >= header.scratch_bytes
 * trace           : optional per-layer byte counts / CRC32 checksums
 *
 * Returns Z8AI_OK or a negative error code.  No state is retained.
 */
int z8ai_infer(const uint8_t *model, size_t model_len, const uint8_t *rgb_u8,
               int32_t *out_int32_q12, uint8_t *scratch, size_t scratch_len,
               z8ai_trace_t *trace);

#ifdef __cplusplus
}
#endif

#endif /* Z8AI_INFER_H */
