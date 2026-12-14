/*
 * Freestanding BIRD_REFINE v2.1 ROM runtime API.
 *
 * Everything here is integer-only.  The implementation is linked as a single
 * translation unit with z8ai_infer.c and the generated model blob; it uses no
 * heap, no libc, no writable static storage, and no floating point.
 */
#ifndef Z8_BIRD_REFINE_RUNTIME_H
#define Z8_BIRD_REFINE_RUNTIME_H

#include <stddef.h>
#include <stdint.h>

#include "../c_engine/z8ai_infer.h"

#ifdef __cplusplus
extern "C" {
#endif

#define Z8_BIRD_REFINE_IN_W 96u
#define Z8_BIRD_REFINE_IN_H 64u
#define Z8_BIRD_REFINE_IN_C 3u
#define Z8_BIRD_REFINE_OUT_DIM 82u
#define Z8_BIRD_REFINE_SCRATCH_BYTES 49152u
#define Z8_BIRD_REFINE_REFINE_LOGIT_Q12 (-2535) /* p_bird >= 0.35 */
#define Z8_BIRD_REFINE_RECOVER_LOGIT_Q12 (2536) /* p_bird >= 0.65 */
#define Z8_BIRD_REFINE_PEAK_GATE_Q12 256

typedef struct z8_bird_refine_info {
    uint32_t version;
    uint32_t model_kind;
    uint32_t in_w;
    uint32_t in_h;
    uint32_t in_c;
    uint32_t out_dim;
    uint32_t head1_dim;
    uint32_t head2_dim;
    uint32_t num_layers;
    uint32_t scratch_bytes;
    uint32_t payload_bytes;
    uint32_t payload_crc32;
    uint32_t header_crc32;
} z8_bird_refine_info_t;

typedef struct z8_bird_refine_result {
    int32_t status;
    int32_t bird_logit_q12;
    int32_t vis_logit_q12;
    uint32_t x_q12; /* normalised 0..4096 */
    uint32_t y_q12; /* normalised 0..4096 */
    int32_t x_q16;  /* normalised Q16 used for projection */
    int32_t y_q16;
    int32_t peak_curvature_q12;
    int32_t peak_margin_q12;
    uint32_t peak_gate; /* 1 when >=256 on both axes */
    uint32_t output_crc32;
    uint32_t out_dim;
    int32_t outputs[Z8_BIRD_REFINE_OUT_DIM];
} z8_bird_refine_result_t;

typedef struct z8_roi_box {
    int32_t x0_q16;
    int32_t y0_q16;
    int32_t x1_q16;
    int32_t y1_q16;
} z8_roi_box_t;

typedef struct z8_roi_map {
    uint32_t frame_w;
    uint32_t frame_h;
    int32_t x0_q16;
    int32_t y0_q16;
    int32_t w_q16;
    int32_t h_q16;
} z8_roi_map_t;

typedef struct z8_pcnnp_box {
    int32_t cx_q16;
    int32_t cy_q16;
    int32_t w_q16;
    int32_t h_q16;
} z8_pcnnp_box_t;

typedef struct z8_pcnnp_lock {
    uint32_t present; /* caller asserts slot3 >= 801 */
    uint32_t slot3_score;
    int32_t raw_x_q16;
    int32_t raw_y_q16;
} z8_pcnnp_lock_t;

typedef struct z8_safe_decision {
    uint32_t locked;
    uint32_t refined;
    uint32_t recovered;
    uint32_t used_raw;
    int32_t eye_x_q16;
    int32_t eye_y_q16;
} z8_safe_decision_t;

/* Validate the embedded blob and return model geometry/CRC32s. */
int32_t z8_bird_refine_info(z8_bird_refine_info_t *out);

/* Build a 3:2 head ROI from slot1 (direct) or slot3 (4x expansion). */
int32_t z8_bird_refine_make_roi(const z8_pcnnp_box_t *box, uint32_t frame_w,
                                uint32_t frame_h, uint32_t from_slot3,
                                z8_roi_map_t *out);

/* Pure-integer bilinear RGB888 crop to 96x64x3, bounds-clamped. */
int32_t z8_bird_refine_crop_rgb888(const uint8_t *frame, uint32_t frame_w,
                                   uint32_t frame_h, uint32_t stride,
                                   const z8_roi_box_t *box, uint8_t *dst_rgb);

/* Pure-integer NV12 crop with integer BT.601 YUV->RGB to 96x64x3. */
int32_t z8_bird_refine_crop_nv12(const uint8_t *y_plane,
                                 const uint8_t *uv_plane, uint32_t frame_w,
                                 uint32_t frame_h, uint32_t y_stride,
                                 uint32_t uv_stride,
                                 const z8_roi_box_t *box, uint8_t *dst_rgb);

/* Run the ROM-embedded model and decode SimCC into Q12/Q16 + peak stats. */
int32_t z8_bird_refine_run_roi(const uint8_t *rgb96, uint8_t *scratch,
                               size_t scratch_len,
                               z8_bird_refine_result_t *out);

/* Production-safe refine/recover policy in pure integer Q12/Q16 math. */
int32_t z8_bird_refine_apply_safe_policy(const z8_bird_refine_result_t *result,
                                         const z8_roi_map_t *roi,
                                         const z8_pcnnp_lock_t *lock,
                                         z8_safe_decision_t *decision);

/* Bare-metal .text.entry self-test entry point. */
int32_t z8_bird_refine_selftest_entry(const uint8_t *rgb96, uint8_t *scratch,
                                      size_t scratch_len,
                                      z8_bird_refine_result_t *out)
    __attribute__((section(".text.entry"), used, noinline));

#ifdef __cplusplus
}
#endif

#endif /* Z8_BIRD_REFINE_RUNTIME_H */
