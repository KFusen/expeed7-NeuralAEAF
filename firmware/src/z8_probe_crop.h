/*
 * Stage 5B-2a read-only live 96x64 bird-head crop + NEON 2.52M Slim dump.
 *
 * Container Z8BR_CROP v4 (little-endian):
 *   0x000 header (0x340 bytes)
 *   0x340 96x64 Y      (6144 bytes)
 *   0x1B40 48x32 UV    (3072 bytes, interleaved)
 *   0x2740 96x64 RGB   (18432 bytes)
 *   0x6F40 IEEE CRC32 of 0x000..0x6F3F
 *   total 0x6F44 (28484 bytes, 27.8 KiB)
 *
 * Every field is fixed-width so the PC parser can decode a hardware file
 * without guessing.  Zero pixels + crop_status != 0 is a valid diagnostic
 * container; the chain words are always present.
 */
#ifndef Z8_PROBE_CROP_H
#define Z8_PROBE_CROP_H

#include <stdint.h>
#include "z8_probe.h"

#define Z8P_CROP_MAGIC       "Z8BRCROP"
#define Z8P_CROP_HEADER      0x340u
#define Z8P_CROP_Y_OFF       Z8P_CROP_HEADER
#define Z8P_CROP_UV_OFF      (Z8P_CROP_Y_OFF + 6144u)
#define Z8P_CROP_RGB_OFF     (Z8P_CROP_UV_OFF + 3072u)
#define Z8P_CROP_CRC_OFF     (Z8P_CROP_RGB_OFF + 18432u)
#define Z8P_CROP_TOTAL       (Z8P_CROP_CRC_OFF + 4u)
#define Z8P_CROP_W           96u
#define Z8P_CROP_H           64u
#define Z8P_CROP_Y_BYTES     6144u
#define Z8P_CROP_UV_BYTES    3072u
#define Z8P_CROP_RGB_BYTES   18432u
#define Z8P_CROP_FULL_W      8280u
#define Z8P_CROP_FULL_H      5520u
#define Z8P_CROP_FMT_NV12    1u

/* Header offsets. */
#define Z8C_MAGIC        0x000u
#define Z8C_VERSION      0x008u
#define Z8C_HEADER       0x00Cu
#define Z8C_TOTAL        0x010u
#define Z8C_CROP_NO      0x014u
#define Z8C_STATUS       0x018u
#define Z8C_FLAGS        0x01Cu
#define Z8C_CNTFRQ       0x020u
#define Z8C_CROP_CV      0x028u
#define Z8C_INFER_TICKS  0x030u
#define Z8C_INFER_US     0x038u
#define Z8C_INFER_RC     0x03Cu
#define Z8C_RESULT_SEQ   0x040u
#define Z8C_RESULT_MODE  0x044u
#define Z8C_CHAIN_IDX    0x048u
#define Z8C_CHAIN_CH     0x04Cu
#define Z8C_CHAIN_ROW    0x050u
#define Z8C_CHAIN_FLAGS  0x054u
#define Z8C_CTX_BASE     0x058u
#define Z8C_JOB_PTR      0x060u
#define Z8C_Y_ARRAY      0x068u
#define Z8C_UV_ARRAY     0x070u
#define Z8C_Y_VA         0x078u
#define Z8C_UV_VA        0x080u
#define Z8C_Y_RAW        0x088u   /* 4 x u64 */
#define Z8C_UV_RAW       0x0A8u   /* 4 x u64 */
#define Z8C_SRC_W        0x0C8u
#define Z8C_SRC_H        0x0CCu
#define Z8C_SRC_STRIDE   0x0D0u
#define Z8C_SRC_FORMAT   0x0D4u
#define Z8C_BOX_KIND     0x0D8u
#define Z8C_BOX_X        0x0DCu
#define Z8C_BOX_Y        0x0DEu
#define Z8C_BOX_W        0x0E0u
#define Z8C_BOX_H        0x0E2u
#define Z8C_BOX_SCORE    0x0E4u
#define Z8C_FULL_W       0x0E6u
#define Z8C_FULL_H       0x0E8u
#define Z8C_PX           0x0ECu
#define Z8C_PY           0x0F0u
#define Z8C_X0           0x0F4u
#define Z8C_Y0           0x0F8u
#define Z8C_CROP_W       0x0FCu
#define Z8C_CROP_H       0x100u
#define Z8C_Y_BYTES      0x104u
#define Z8C_UV_BYTES     0x108u
#define Z8C_RGB_BYTES    0x10Cu
#define Z8C_Y_CRC        0x110u
#define Z8C_UV_CRC       0x114u
#define Z8C_RGB_CRC      0x118u
#define Z8C_LOGITS_CRC   0x11Cu
#define Z8C_BIRD_LOGIT   0x120u
#define Z8C_VIS_LOGIT    0x124u
#define Z8C_EYE_X_Q8     0x128u
#define Z8C_EYE_Y_Q8     0x12Cu
#define Z8C_EYE_X_FULL   0x130u
#define Z8C_EYE_Y_FULL   0x134u
#define Z8C_HEAD_CX_FULL 0x138u
#define Z8C_HEAD_CY_FULL 0x13Cu
#define Z8C_BOX_X_FULL   0x140u
#define Z8C_BOX_Y_FULL   0x144u
#define Z8C_CHAIN_STATUS 0x148u
#define Z8C_CROP_FLAGS   0x14Cu
#define Z8C_RAW_CHAIN    0x150u   /* 16 x u64 */
#define Z8C_LOGITS       0x1D0u   /* 82 x i32 */
#define Z8C_RESERVED     0x318u   /* 10 x u32 -> 0x340 */

/* crop_status values. 0 = complete success. */
#define Z8P_CROP_OK            0u
#define Z8P_CROP_ERR_NO_BOX    1u
#define Z8P_CROP_ERR_CHAIN     2u
#define Z8P_CROP_ERR_Y_BOUNDS  3u
#define Z8P_CROP_ERR_UV_BOUNDS 4u
#define Z8P_CROP_ERR_CROP_BOUNDS 5u
#define Z8P_CROP_ERR_INFER     6u
#define Z8P_CROP_ERR_WRITE     7u
#define Z8P_CROP_ERR_CAP       8u
#define Z8P_CROP_ERR_ALIGN     9u
#define Z8P_CROP_ERR_TEAR      10u

/* chain_status values. */
#define Z8P_CHAIN_OK           0u
#define Z8P_CHAIN_ERR_NOT_FOUND 1u
#define Z8P_CHAIN_ERR_NO_JOB   2u
#define Z8P_CHAIN_ERR_Y        3u
#define Z8P_CHAIN_ERR_UV       4u
#define Z8P_CHAIN_ERR_TEAR     5u

/* flags */
#define Z8P_CROP_FLAG_ZERO_PIXELS 0x1u
#define Z8P_CROP_FLAG_ALIAS       0x2u
#define Z8P_CROP_FLAG_JOB_VALID   0x4u
#define Z8P_CROP_FLAG_STABLE      0x8u

typedef struct z8p_chain {
    uint32_t status;
    uint32_t flags;
    uint32_t idx;
    uint32_t ch;
    uint32_t row;
    uint64_t ctx_base;
    uint64_t job_ptr;
    uint64_t y_array;
    uint64_t uv_array;
    uint64_t y_va;
    uint64_t uv_va;
    uint64_t y_raw[4];
    uint64_t uv_raw[4];
    uint64_t raw[16];
    uint32_t src_w;
    uint32_t src_h;
    uint32_t src_stride;
} z8p_chain_t;

typedef struct z8p_crop_meta {
    uint32_t crop_no;
    uint32_t status;
    uint32_t flags;
    uint64_t cntfrq;
    uint64_t crop_cv;
    uint64_t infer_ticks;
    uint32_t infer_us;
    uint32_t infer_rc;
    uint32_t result_seq;
    uint32_t result_mode;
    uint32_t box_kind;
    uint32_t box_x;
    uint32_t box_y;
    uint32_t box_w;
    uint32_t box_h;
    uint32_t box_score;
    uint32_t px;
    uint32_t py;
    uint32_t x0;
    uint32_t y0;
    int32_t  logits[82];
} z8p_crop_meta_t;

/* Span validator supplied by the caller (firmware: the two real DRAM
 * windows; host tests: the synthetic buffer windows). */
typedef int (*z8p_span_ok_fn)(uint64_t va, uint64_t len);

/* Resolve the stage-5B-2a chain from a context array.  Kept as the raw
 * resolver; the write path uses z8p_crop_chain_select() below. */
int z8p_chain_resolve(const uint8_t *ctx, uint32_t ctx_len,
                      z8p_span_ok_fn span_ok, z8p_chain_t *out);

/* Stage 6B-1 tear-free selector.  Candidate rows are tested in the exact
 * order 2, 1, 0, 3.  For each valid row the 8 sample Y lines at crop rows
 * 0,8,...,56 are hashed, the cache is invalidated, z8p_sleep_ms(1) yields the
 * core for one EVF DMA row burst, the cache is invalidated again and the same
 * 8 lines are hashed.  Only an identical pair is accepted.  Changed rows
 * increment *tear_retries; if no row is stable *reject_tear is incremented and
 * Z8P_CHAIN_ERR_TEAR is returned.  This selector performs no MMIO access and
 * never busy-waits. */
int z8p_chain_select_stable(const uint8_t *ctx, uint32_t ctx_len,
                            z8p_span_ok_fn span_ok, uint32_t x0, uint32_t y0,
                            z8p_chain_t *out, uint32_t *tear_retries,
                            uint32_t *reject_tear);

/* Firmware/host wrapper around the selector using the pinned 0xA03B694D8
 * context and the correct span validator. */
int z8p_crop_chain_select(uint32_t x0, uint32_t y0, z8p_chain_t *out,
                          uint32_t *tear_retries, uint32_t *reject_tear);

/* Phase R7: fast full-frame resolver for the Hook #6 LiveView Y sampler.
 * No tear hashing and no 1 ms yield (Hook #6 is a hot CPU0 path); it returns
 * the first valid completed row and validates the full 1024x680 span. */
int z8p_crop_full_chain(z8p_chain_t *out);

/* LED-safe host/firmware wait in microseconds.  On the host this is a no-op
 * unless z8p_test_wait_hook is installed (the tear test uses it to simulate
 * an active ISP DMA writer). */
void z8p_wait_us(uint32_t us);

/* Result-record box decoder: rec0+0x60 head, fallback rec0+0x24 body.
 * All boxes are centre-origin: (u16[0],u16[1]) = (cx,cy), not top-left. */
int z8p_crop_box(const uint8_t *result, uint32_t result_bytes,
                 uint32_t *kind, uint32_t *x, uint32_t *y, uint32_t *w,
                 uint32_t *h, uint32_t *score);

/* Map a full-res centre-origin box to the 1024x680 crop origin.  cx and cy
 * are used directly; the function never adds w/2 or h/2. */
int z8p_crop_geom(uint32_t src_w, uint32_t src_h,
                  uint32_t bx, uint32_t by, uint32_t bw, uint32_t bh,
                  uint32_t *px, uint32_t *py, uint32_t *x0, uint32_t *y0);

/* R14 large-bird ROI (P0 > 700x470).  Maps a head/body box from the 8280x5520
 * Nikon grid to the 1024x680 preview, expands it by 1.20x, forces the exact
 * 96:64 (3:2) aspect, clamps to [96..1020]x[64..680] and even-aligns the ROI
 * inside the preview.  Returns 1 on success. */
int z8p_crop_roi_geom(uint32_t bx, uint32_t by, uint32_t bw, uint32_t bh,
                      uint32_t *rx0, uint32_t *ry0, uint32_t *rw,
                      uint32_t *rh);

/* Exact back-projection of a Bird Slim eye (xq, yq in Q8, 0..256 across the
 * whole 96x64 input) from an ROI (rx0, ry0, rw, rh) to the 8280x5520 grid. */
void z8p_crop_roi_eye_to_full(uint32_t rx0, uint32_t ry0, uint32_t rw,
                              uint32_t rh, int32_t xq, int32_t yq,
                              uint32_t *ex, uint32_t *ey);

/* R14 shared cache clean+invalidate of NV12 rows (chunked DC CIVAC). */
void z8p_inv_rows(uint64_t base, uint32_t stride, uint32_t y, uint32_t rows);

/* Peak-bin Q8 eye coordinates and exact integer back-projection from the
 * 96x64 crop origin.  Shared by the container finalizer and AF worker. */
void z8p_crop_eye_q8(const int32_t *logits, int32_t *xq, int32_t *yq);
void z8p_crop_eye_to_full(uint32_t x0, uint32_t y0, int32_t xq, int32_t yq,
                          uint32_t *ex, uint32_t *ey);

/* Integer BT.601 NV12 -> RGB888, shared by the crop container and AF path. */
void z8p_crop_nv12_to_rgb(const uint8_t *y, const uint8_t *uv, uint8_t *rgb,
                          uint32_t w, uint32_t h, uint32_t y_stride,
                          uint32_t uv_stride);

/* Phase R3: pure-integer Q10 bilinear NV12 ROI -> ow x oh RGB888.
 * The ROI is (x,y,rw,rh) inside the src_w x src_h NV12 frame; it is clamped
 * to the frame.  Used by the CPU1 land5 shadow path (48x48).  The caller
 * invalidates the exact Y/UV row spans first.  No SIMD/FP, no allocation. */
int z8p_crop_nv12_roi_rgb(const uint8_t *yp, const uint8_t *uv, uint32_t stride,
                          uint32_t src_w, uint32_t src_h,
                          uint32_t x, uint32_t y, uint32_t rw, uint32_t rh,
                          uint8_t *out_rgb, uint32_t ow, uint32_t oh);

/* Stage 6F-b4 VetoNet-64 Box-Scaled 2.0x ROI.
 *
 * Geometry (pure integer, exactly the s6f_common.py rule):
 *   px = (cx*1024 + 4140)/8280            py = (cy*680 + 2760)/5520
 *   pw = (w *1024 + 4140)/8280            ph = (h *680 + 2760)/5520
 *   side = clamp(2*max(pw,ph), 24, 680)   (even)
 *   x0 = px - side/2, y0 = py - side/2    (clamped into 1024x680, even)
 */
#define Z8P_VETO_OUT_W      64u
#define Z8P_VETO_OUT_H      64u
#define Z8P_VETO_RGB_BYTES  12288u
#define Z8P_VETO_MIN_SIDE   24u
#define Z8P_VETO_MAX_SIDE   680u

int z8p_veto_geom_64(uint16_t cx, uint16_t cy, uint16_t box_w, uint16_t box_h,
                     uint32_t *px, uint32_t *py, uint32_t *x0, uint32_t *y0,
                     uint32_t *side);

/* Pure-integer Q10 bilinear 2.0x box-scaled NV12 ROI -> 64x64 RGB888
 * (12,288 B).  Invalidates the exact Y and UV row spans (chunked at
 * 0x80000 B) before reading.  No FP, no NEON, no inference.  Returns 0 on
 * success, -1 on a rejected argument/geometry. */
int z8p_veto_crop_64(const uint8_t *y_plane, const uint8_t *uv_plane,
                     uint32_t src_w, uint32_t src_h, uint32_t stride,
                     uint16_t cx, uint16_t cy, uint16_t box_w, uint16_t box_h,
                     uint8_t *out_rgb64);

/* Encoded ring pointer -> physical DRAM address (C/E high nibble alias). */
uint64_t z8p_crop_alias_decode(uint64_t v);

/* Build header + raw pixel planes + RGB888; no inference, no cache ops.
 * y_src/uv_src point at the first byte of the 96/48-pixel crop; each row is
 * src_stride bytes apart.  NULL y_src zero-fills the payload (diagnostic). */
uint32_t z8p_crop_prepare(uint8_t *out, uint32_t cap, const z8p_chain_t *ch,
                          const uint8_t *result, uint32_t result_bytes,
                          const uint8_t *y_src, const uint8_t *uv_src,
                          z8p_crop_meta_t *m);

/* Fill inference timing/logits, compute CRCs, append trailing CRC. */
uint32_t z8p_crop_finalize(uint8_t *out, uint32_t cap, z8p_crop_meta_t *m);

/* Firmware worker entry: resolve, crop, infer, write A:/B: Z8BR_CR<n>.BIN. */
int z8p_crop_capture(uint32_t crop_no);

#endif /* Z8_PROBE_CROP_H */
