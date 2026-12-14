/* 04.62.00 Feature #5: ultra-lightweight 4 KiB portrait / 20 fps burst
 * verification probe (`Z8BRPPL.BIN`).
 *
 * Z8P_CARD_LOGS_ENABLED stays 0, so BOOT/DUMP/AF/L2/B2P remain compiled out.
 * Only this dedicated probe is enabled:
 *
 *   A:\Z8BRPPL.BIN  (fallback B:\Z8BRPPL.BIN), exactly 4,096 bytes,
 *   magic "Z8PPL001", IEEE CRC32 trailer at 0xFFC.
 *
 * Storage (zero Pool-0 heap, zero .bss, zero growth of z8p_control_t):
 *   - the 4 KiB file image is staged directly in the existing Z8P_DMA
 *     staging alias (offset 0x0000, unused by this CPU1 call);
 *   - the persistent live counters + compact trace ring live in a separate
 *     4 KiB workspace inside the SAME already-mapped 32 KiB Z8P_DMA region.
 *
 * Live-workspace offset: DMA + 0x7000.
 *
 * Why not DMA + 0x1000: the release-mode Bird/Animal AF path stages its
 * 96x64 NV12+RGB crop at DMA + 0x340 .. DMA + 0x6F44 (Z8P_CROP_TOTAL).
 * DMA + 0x1000 sits inside that crop's Y plane, so a CPU0 Hook #9 counter
 * would corrupt a live Bird inference.  DMA + 0x7000 .. DMA + 0x8000 is the
 * only 4 KiB window that never overlaps the crop (verified: max crop end
 * 0x6F44 < 0x7000) and it is still inside the same 32 KiB mapped alias.
 */
#ifndef Z8_PROBE_PPL_H
#define Z8_PROBE_PPL_H

#include <stdint.h>

#ifndef Z8P_PPL_PROBE_ENABLED
#define Z8P_PPL_PROBE_ENABLED 1
#endif

/* Standalone hook-only test links (e.g. test_z8_probe_rev) do not pull the
 * probe module; compile the counter calls out there. */
#if defined(Z8P_PPL_NO_MODULE)
#undef Z8P_PPL_PROBE_ENABLED
#define Z8P_PPL_PROBE_ENABLED 0
#endif

#define Z8P_PPL_FILE_BYTES   4096u
#define Z8P_PPL_WS_OFF       0x7000u   /* inside the 32 KiB Z8P_DMA alias */
#define Z8P_PPL_WS_BYTES     4096u
#define Z8P_PPL_MAGIC        "Z8PPL001"
#define Z8P_PPL_VERSION      1u
#define Z8P_PPL_FW_TAG       "04.62.00"

/* ---- header offsets (0x000..0x100) ------------------------------- */
#define Z8P_PPL_H_MAGIC      0x000u   /* 8 B  "Z8PPL001"                */
#define Z8P_PPL_H_VERSION    0x008u   /* u32                            */
#define Z8P_PPL_H_HDR_BYTES  0x00Cu   /* u32 0x100                      */
#define Z8P_PPL_H_FW_TAG     0x010u   /* 8 B  "04.62.00"                */
#define Z8P_PPL_H_CNTFRQ     0x018u   /* u32                            */
#define Z8P_PPL_H_MODE1PPL  0x01Cu   /* u32 mode==1 && cls==1 calls (was
                                      * `reserved`; same offset, same size,
                                      * so the 4,096 B file stays exact and
                                      * 04.59 parsers keep working)        */
#define Z8P_PPL_H_BOOT_CV    0x020u   /* u64                            */
#define Z8P_PPL_H_WRITE_CV   0x028u   /* u64                            */
#define Z8P_PPL_H_WRITES     0x030u   /* u32                            */
#define Z8P_PPL_H_PEOPLE     0x034u   /* u32 people_calls               */
#define Z8P_PPL_H_MODE0      0x038u   /* u32 mode0_calls                */
#define Z8P_PPL_H_CLS        0x03Cu   /* u32 cls_counts[6]              */
#define Z8P_PPL_H_C_P3       0x054u   /* p3_anchor_hits                 */
#define Z8P_PPL_H_C_P0       0x058u
#define Z8P_PPL_H_C_P1       0x05Cu
#define Z8P_PPL_H_C_P4       0x060u   /* p4_native_hits                 */
#define Z8P_PPL_H_C_FLAG512  0x064u
#define Z8P_PPL_H_C_RUNS     0x068u   /* land5_runs                     */
#define Z8P_PPL_H_C_OK       0x06Cu   /* land5_ok                       */
#define Z8P_PPL_H_C_IMIN     0x070u   /* land5_infer_us_min             */
#define Z8P_PPL_H_C_IMAX     0x074u   /* land5_infer_us_max             */
#define Z8P_PPL_H_C_ISUM     0x078u   /* land5_infer_us_sum             */
#define Z8P_PPL_H_C_TEAR     0x07Cu   /* tear_rejects                   */
#define Z8P_PPL_H_C_CROPFAIL 0x080u   /* crop_fail                      */
#define Z8P_PPL_H_C_VISFAIL  0x084u   /* vis_gate_fail                  */
#define Z8P_PPL_H_C_SYNTHPUB 0x088u   /* synth_pub                      */
#define Z8P_PPL_H_C_SYNTHAPP 0x08Cu   /* synth_apply                    */
#define Z8P_PPL_H_C_REFPUB   0x090u   /* refine_pub                     */
#define Z8P_PPL_H_C_REFAPP   0x094u   /* refine_apply                   */
#define Z8P_PPL_H_C_STALE    0x098u   /* apply_stale_drop               */
#define Z8P_PPL_H_C_DRIFT    0x09Cu   /* apply_drift_drop               */
#define Z8P_PPL_H_C_AGEMAX   0x0A0u   /* apply_age_ms_max               */
#define Z8P_PPL_H_C_AGESUM   0x0A4u   /* apply_age_ms_sum               */
#define Z8P_PPL_H_C_H7SPLIT  0x0A8u   /* hook7_ppl_splits               */
#define Z8P_PPL_H_C_H7OVER   0x0ACu   /* hook7_ppl_overrides            */
#define Z8P_PPL_H_C_H9CALLS  0x0B0u   /* hook9_calls                    */
#define Z8P_PPL_H_C_H9OP3    0x0B4u   /* hook9_op3_calls                */
#define Z8P_PPL_H_C_H9BRAKE  0x0B8u   /* hook9_brakes                   */
#define Z8P_PPL_H_C_H9MICRO  0x0BCu   /* hook9_micro_skips              */
#define Z8P_PPL_H_C_H4HOLDS  0x0C0u   /* hook4_holds                    */
#define Z8P_PPL_H_C_H4DAMPS  0x0C4u   /* hook4_damps                    */
#define Z8P_PPL_H_C_FAST     0x0C8u   /* cpu1_fast_sleeps               */
#define Z8P_PPL_H_C_WARM     0x0CCu   /* cpu1_warm_sleeps               */
#define Z8P_PPL_H_C_IDLE     0x0D0u   /* cpu1_idle_sleeps               */
#define Z8P_PPL_H_C_REC      0x0D4u   /* rec_count                      */
#define Z8P_PPL_H_RING_SEQ   0x0D8u
#define Z8P_PPL_H_BUCKET     0x0DCu   /* u32 bucket_head[3]             */
#define Z8P_PPL_H_LAST_PEOPLE 0x0E8u  /* u32 low CNTVCT of last People  */
#define Z8P_PPL_H_LAST_WRITE 0x0ECu   /* u32 ms of last write           */
#define Z8P_PPL_H_PROOF      0x0F0u   /* u32 early proof write done     */
#define Z8P_PPL_H_ACTIVE_MS  0x0F4u   /* u32 ms of last activity        */
#define Z8P_PPL_H_BOOT_MS    0x0F8u   /* u32 ms of probe init           */
#define Z8P_PPL_H_PAD        0x0FCu

/* Counter index space shared by z8p_ppl_count(): offset = C_P3 + 4*idx. */
enum {
    Z8P_PPLC_P3 = 0, Z8P_PPLC_P0, Z8P_PPLC_P1, Z8P_PPLC_P4, Z8P_PPLC_FLAG512,
    Z8P_PPLC_RUNS, Z8P_PPLC_OK, Z8P_PPLC_IMIN, Z8P_PPLC_IMAX, Z8P_PPLC_ISUM,
    Z8P_PPLC_TEAR, Z8P_PPLC_CROPFAIL, Z8P_PPLC_VISFAIL, Z8P_PPLC_SYNTHPUB,
    Z8P_PPLC_SYNTHAPP, Z8P_PPLC_REFPUB, Z8P_PPLC_REFAPP, Z8P_PPLC_STALE,
    Z8P_PPLC_DRIFT, Z8P_PPLC_AGEMAX, Z8P_PPLC_AGESUM, Z8P_PPLC_H7SPLIT,
    Z8P_PPLC_H7OVER, Z8P_PPLC_H9CALLS, Z8P_PPLC_H9OP3, Z8P_PPLC_H9BRAKE,
    Z8P_PPLC_H9MICRO, Z8P_PPLC_H4HOLDS, Z8P_PPLC_H4DAMPS, Z8P_PPLC_FAST,
    Z8P_PPLC_WARM, Z8P_PPLC_IDLE, Z8P_PPLC_REC,
    Z8P_PPLC_MAX
};

/* ---- trace ring (0x100..0xFB0): 24 slots x 156 B ------------------ */
#define Z8P_PPL_TRACE_OFF    0x100u
#define Z8P_PPL_SLOT_BYTES   156u
#define Z8P_PPL_SLOTS        24u
#define Z8P_PPL_BUCKET_SLOTS 8u
#define Z8P_PPL_BUCKETS      3u
#define Z8P_PPL_FOOTER_OFF   0xFFCu

/* Buckets: 0 = no-P4 tree-peek snapshot, 1 = synth/refine applied snapshot,
 * 2 = vis_fail / stale-drop / drift-drop snapshot. */
#define Z8P_PPL_B_PEEK       0u
#define Z8P_PPL_B_APPLY      1u
#define Z8P_PPL_B_FAIL       2u

/* Slot field offsets (all 4 B unless stated). */
#define Z8P_PPLS_TICK        0x00u
#define Z8P_PPLS_SEQ         0x04u
#define Z8P_PPLS_CLS         0x08u
#define Z8P_PPLS_RECSCORE    0x0Cu
#define Z8P_PPLS_W8HDR       0x10u
#define Z8P_PPLS_ANCHOR      0x14u
#define Z8P_PPLS_ACTION      0x18u
#define Z8P_PPLS_GRADY0      0x1Cu
#define Z8P_PPLS_GRADY1      0x20u
#define Z8P_PPLS_AGE         0x24u
#define Z8P_PPLS_DX          0x28u   /* i32 */
#define Z8P_PPLS_DY          0x2Cu   /* i32 */
#define Z8P_PPLS_EYEX        0x30u
#define Z8P_PPLS_EYEY        0x34u
#define Z8P_PPLS_ACX         0x38u   /* 04.62.00: live rec.type (was 0)  */
#define Z8P_PPLS_ACY         0x3Cu   /* 04.62.00: live rec.valid (was 0) */
#define Z8P_PPLS_AW          0x40u
#define Z8P_PPLS_AH          0x44u
#define Z8P_PPLS_BOX         0x48u   /* raw P0/P1/P3/P4, 4 x 6 u16 */
#define Z8P_PPLS_BOX_BYTES   48u
#define Z8P_PPLS_PAD         0x78u   /* 36 B zero */
#define Z8P_PPLS_END         Z8P_PPL_SLOT_BYTES

/* Action codes. */
#define Z8P_PPL_A_PEEK        1u   /* P1 body-only tree-peek scan          */
#define Z8P_PPL_A_SYNTH_PUB   2u
#define Z8P_PPL_A_REFINE_PUB  3u
#define Z8P_PPL_A_SYNTH_APP   4u
#define Z8P_PPL_A_REFINE_APP  5u
#define Z8P_PPL_A_VIS_FAIL    6u
#define Z8P_PPL_A_STALE       7u
#define Z8P_PPL_A_DRIFT       8u
#define Z8P_PPL_A_FLAG512     9u
#define Z8P_PPL_A_P1          10u
/* 04.62.00 BUG #4: early-rejection diagnostics.  Every land5 run now leaves
 * at least one trace slot, so `trace_slots == 0` with `land5_runs > 0` can
 * never happen again for a real People frame. */
#define Z8P_PPL_A_EARLY       11u  /* mode/cls/valid early gate            */
#define Z8P_PPL_A_SCORE       12u  /* effective score < 150                */
#define Z8P_PPL_A_TARGET      13u  /* land5 target / eye conversion failed */
#define Z8P_PPL_A_ANCHOR      14u  /* no P0/P1/P3 anchor                   */

/* Write policy (CPU1 only). */
#define Z8P_PPL_SETTLE_MS    500u
#define Z8P_PPL_EARLY_MS     8000u
#define Z8P_PPL_PROOF_MS     500u
#define Z8P_PPL_IDLE_MS      800u
#define Z8P_PPL_GAP_MS       4000u
#define Z8P_PPL_MAX_WRITES   8u

struct z8p_control;

#if Z8P_PPL_PROBE_ENABLED
#define Z8P_PPL_PATH_A "A:\\Z8BRPPL.BIN"
#define Z8P_PPL_PATH_B "B:\\Z8BRPPL.BIN"

/* Live workspace pointer (Z8P_DMA + 0x7000).  Never NULL on camera silicon
 * or in the host harness (z8p_test_dma is a real 32 KiB array). */
uint8_t *z8p_ppl_ws(void);
void z8p_ppl_init(void);

/* Count one event in the header counter block. */
void z8p_ppl_count(uint32_t idx);
void z8p_ppl_people(const uint8_t *result, uint32_t mode);
void z8p_ppl_infer(uint32_t us, uint32_t ok);

/* Append one trace slot to `bucket` (0..2).  `snap` is the 0x110-byte Nikon
 * result snapshot (may be NULL for fail-only slots). */
void z8p_ppl_trace(uint32_t bucket, const uint8_t *snap, uint32_t action,
                   uint32_t anchor_slot, uint32_t rec_score, uint32_t w8_hdr,
                   uint32_t grad_y0, uint32_t grad_y1, uint32_t age_ms,
                   int32_t dx, int32_t dy, uint32_t eye_x, uint32_t eye_y);

/* CPU1 write-policy poll: called once per Z8BRslim iteration. */
void z8p_ppl_poll(struct z8p_control *c);

/* Dedicated tiny writer (the legacy write_file() stays disabled). */
int z8p_ppl_write_file(struct z8p_control *c);
#else
static inline uint8_t *z8p_ppl_ws(void) { return (uint8_t *)0; }
static inline void z8p_ppl_init(void) {}
static inline void z8p_ppl_count(uint32_t i) { (void)i; }
static inline void z8p_ppl_people(const uint8_t *r, uint32_t m)
{ (void)r; (void)m; }
static inline void z8p_ppl_infer(uint32_t u, uint32_t o)
{ (void)u; (void)o; }
static inline void z8p_ppl_trace(uint32_t b, const uint8_t *s, uint32_t a,
                                 uint32_t an, uint32_t rs, uint32_t w,
                                 uint32_t g0, uint32_t g1, uint32_t ag,
                                 int32_t dx, int32_t dy, uint32_t ex,
                                 uint32_t ey)
{ (void)b; (void)s; (void)a; (void)an; (void)rs; (void)w; (void)g0;
  (void)g1; (void)ag; (void)dx; (void)dy; (void)ex; (void)ey; }
static inline void z8p_ppl_poll(struct z8p_control *c) { (void)c; }
#endif

#endif /* Z8_PROBE_PPL_H */
