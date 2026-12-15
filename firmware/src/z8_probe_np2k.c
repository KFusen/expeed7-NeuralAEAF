/* 04.66.00 H1/H2/H3 dual-skeleton concurrent NeuPro-S probe.
 *
 * Byte-verified against official Nikon Z8 C 3.11 (main-stock.bin):
 *   - H1 @ 0x40FEBA20 (`ldr w8, [x19, #40]`): runs inside 0x40FEB8B8 right
 *     after 0x40FED500 registers the 384x256 YUV420 stream and right before
 *     the native IPU + NeuPro-S launchers (0x40FEBC24..0x40FEBCD4).  H1 does
 *     ZERO Nikon function calls 窶・it only ORs bit 4 (0x10 = NeuPro-S 0x1F
 *     People skeleton) in People mode (mode==2) or bit 2 (0x04 = NeuPro-S
 *     0x20 Bird skeleton) in Bird mode (mode==5) into *(u32*)(ctx + 0x28)
 *     when no conflicting IPU/NP2K slot is active.  Nikon's own 0x40FEBC24
 *     and 0x40FE9F8C then handle DSP session boot, 0x1D weight load, w2=1
 *     ELF3 parallel launch, completion wait, and standby teardown natively!
 *   - H2 @ 0x40FE76A8 (`sub sp, sp, #0xa0`): checks *(u32*)(0xA03BD1DE8+0x3F0).
 *     When 0 (IPU 740 Animal / 744 Bird), returns untouched.  When 1 (ELF3
 *     NeuPro-S 0x1F People 10-pt skeleton), reads desc=*(u64*)(+0x410),
 *     count=*(u16*)(desc+0), boxes=*(u64*)(desc+8) (12B stride: u16 x,y,w,h,
 *     score; i16 cls), latches non-empty frames into c->np2k_dual, and zeroes
 *     *(u16*)(desc+0) = 0 so stock Animal UI draws zero dog/cat boxes.
 *   - H3 @ 0x40FE7E68 (`sub sp, sp, #0xb0`): checks *(u32*)(0xA03BD1DE8+0x5B8).
 *     When 0 (IPU 750/754/770 Vehicle/Plane), returns untouched.  When 1
 *     (ELF3 NeuPro-S 0x20 Bird 7-pt skeleton), reads desc=*(u64*)(+0x5D8),
 *     latches non-empty 12B boxes, and zeroes *(u16*)(desc+0) = 0 so stock
 *     Vehicle UI draws zero car/plane boxes.
 *
 * Safety contract:
 *   - every dereference is alignment- and DDR-aperture-checked (never MMIO);
 *   - no Nikon function calls from H1/H2/H3;
 *   - IPU 740/744/750/754/770 thresholds (+0x598/+0x760) are READ-ONLY;
 *   - no `at s1e1r` / `par_el1`, no NEON/FP, no division, `dmb ish` only.
 */
#include "z8_probe.h"
#include "z8_probe_np2k.h"

#if Z8P_NP2K_ENABLED

#ifdef Z8_PROBE_HOST_TEST
__attribute__((weak)) const uint8_t *z8p_test_np2k_map(uint64_t va)
{
    (void)va;
    return 0;
}
#endif

static inline void np2k_dmb(void)
{
#if defined(__aarch64__)
    __asm__ volatile("dmb ish" ::: "memory");
#endif
}

/* 04.68.00: three real-Z8-validated RAM apertures.  The C 4.66 hardware
 * dump proved that valid Expeed 7 DDR lives OUTSIDE the old primary window:
 * np2k_ptr0 was 0xE19421800 (high cached alias) and the H1 ctx/frame/cfg
 * chain can sit in low cached RAM (0x40000000..0x80000000, already proven by
 * z8_probe_r19.c).  Accept all three, reject everything else (especially
 * MMIO 0x10000000 and 0xB80000000), and never let a range wrap the end. */
#define NP2K_RAM_LOW_LO    0x40000000ull
#define NP2K_RAM_LOW_HI    0x80000000ull
#define NP2K_RAM_PRI_LO    0x840000000ull
#define NP2K_RAM_PRI_HI    0xB00000000ull
#define NP2K_RAM_CACHE_LO  0xC40000000ull
#define NP2K_RAM_CACHE_HI  0xF00000000ull

__attribute__((noinline))
static void np2k_memzero(void *dst, uint32_t n)
{
    uint8_t *p = (uint8_t *)dst;
    while (n-- != 0u) *p++ = 0u;
}

__attribute__((noinline))
static void np2k_memcpy(void *dst, const void *src, uint32_t n)
{
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    while (n-- != 0u) *d++ = *s++;
}

__attribute__((noinline))
static int np2k_ram_ok_m(uint64_t p, uint32_t n, uint64_t mask)
{
    uint64_t hi;

    if ((p & mask) != 0ull) return 0;
    if (p >= NP2K_RAM_LOW_LO && p < NP2K_RAM_LOW_HI) {
        hi = NP2K_RAM_LOW_HI;
    } else if (p >= NP2K_RAM_PRI_LO && p < NP2K_RAM_PRI_HI) {
        hi = NP2K_RAM_PRI_HI;
    } else if (p >= NP2K_RAM_CACHE_LO && p < NP2K_RAM_CACHE_HI) {
        hi = NP2K_RAM_CACHE_HI;
    } else {
        return 0;
    }
    return (uint64_t)n <= (hi - p);
}

static int np2k_ram_ok(uint64_t p, uint32_t n)
{
    return np2k_ram_ok_m(p, n, 3ull);
}

static int np2k_ram_ok2(uint64_t p, uint32_t n)
{
    return np2k_ram_ok_m(p, n, 1ull);
}

static int np2k_ptr0_ok(uint64_t p)
{
    return np2k_ram_ok_m(p, 4u, 3ull);
}

__attribute__((noinline))
static int np2k_cp2(uint8_t *d, uint64_t va, uint32_t n)
{
    const uint8_t *s;

    if (np2k_ram_ok2(va, n) == 0) return 0;
#ifdef Z8_PROBE_HOST_TEST
    if (n == 0u) return 1;
    s = z8p_test_np2k_map(va);
    if (s == 0) return 0;
#else
    s = (const uint8_t *)(uintptr_t)va;
#endif
    np2k_memcpy(d, s, n);
    return 1;
}

__attribute__((noinline))
static int np2k_cp(uint8_t *d, uint64_t va, uint32_t n)
{
    if (np2k_ram_ok(va, n) == 0) return 0;
    return np2k_cp2(d, va, n);
}

/* 04.76 SP74: the 0x78AC0-byte CDNN block gate must also prove the HOST mock
 * arena actually backs the whole span.  np2k_ram_ok only validates the real
 * Z8 DDR aperture; the 16 KiB host arena would otherwise pass that gate and
 * silently yield an all-zero raw probe. */
static int np2k_block_mapped(uint64_t va)
{
#ifdef Z8_PROBE_HOST_TEST
    if (z8p_test_np2k_map(va) == 0) return 0;
    if (z8p_test_np2k_map(va + 0x78ABFull) == 0) return 0;
#endif
    (void)va;
    return 1;
}

__attribute__((noinline))
static int np2k_ld16(uint64_t va, uint16_t *out)
{
    uint8_t b[2];
    if (np2k_cp2(b, va, 2u) == 0) return 0;
    *out = (uint16_t)((uint16_t)b[0] | ((uint16_t)b[1] << 8));
    return 1;
}

static int np2k_ld32(uint64_t va, uint32_t *out)
{
    return np2k_cp((uint8_t *)(void *)out, va, 4u);
}

static int np2k_ld64(uint64_t va, uint64_t *out)
{
    return np2k_cp((uint8_t *)(void *)out, va, 8u);
}

static int np2k_ld8(uint64_t va, uint8_t *out)
{
    return np2k_cp(out, va, 1u);
}

__attribute__((noinline))
static int np2k_ld8_u(uint64_t va, uint8_t *out)
{
    const uint8_t *s;
    if (np2k_ram_ok_m(va, 1u, 0ull) == 0) return 0;
#ifdef Z8_PROBE_HOST_TEST
    s = z8p_test_np2k_map(va);
    if (s == 0) return 0;
#else
    s = (const uint8_t *)(uintptr_t)va;
#endif
    *out = *s;
    return 1;
}

__attribute__((noinline))
static int np2k_st8(uint64_t va, uint8_t v)
{
    if (np2k_ram_ok_m(va, 1u, 0ull) == 0) return 0;
    np2k_dmb();
#ifdef Z8_PROBE_HOST_TEST
    {
        const uint8_t *m = z8p_test_np2k_map(va);
        uint8_t *p = (uint8_t *)(uintptr_t)m;
        if (p == 0) return 0;
        *p = v;
    }
#else
    *(volatile uint8_t *)(uintptr_t)va = v;
#endif
    np2k_dmb();
    return 1;
}

__attribute__((noinline))
static int np2k_st32(uint64_t va, uint32_t v)
{
    if (np2k_ram_ok(va, 4u) == 0) return 0;
    np2k_dmb();
#ifdef Z8_PROBE_HOST_TEST
    {
        const uint8_t *m = z8p_test_np2k_map(va);
        uint8_t *p = (uint8_t *)(uintptr_t)m;
        if (p == 0) return 0;
        p[0] = (uint8_t)v;
        p[1] = (uint8_t)(v >> 8);
        p[2] = (uint8_t)(v >> 16);
        p[3] = (uint8_t)(v >> 24);
    }
#else
    *(volatile uint32_t *)(uintptr_t)va = v;
#endif
    np2k_dmb();
    return 1;
}

static int np2k_st16(uint64_t va, uint16_t v)
{
    if (np2k_ram_ok2(va, 2u) == 0) return 0;
    np2k_dmb();
#ifdef Z8_PROBE_HOST_TEST
    {
        const uint8_t *m = z8p_test_np2k_map(va);
        uint8_t *p = (uint8_t *)(uintptr_t)m;
        if (p == 0) return 0;
        p[0] = (uint8_t)v;
        p[1] = (uint8_t)(v >> 8);
    }
#else
    *(volatile uint16_t *)(uintptr_t)va = v;
#endif
    np2k_dmb();
    return 1;
}

uint64_t z8p_np2k_ticks(void)
{
#ifdef Z8_PROBE_HOST_TEST
    return z8p_read_cv();
#else
    uint64_t v;
    __asm__ volatile("mrs %0, cntpct_el0" : "=r"(v));
    return v;
#endif
}

/* 04.68 live fusion state lives in the DMA tail.  CPU0 is the only writer
 * and reader, while the H2/H3 seqlocks make the hand-off robust if Nikon
 * ever schedules those taps on another core. */
z8p_np2k_live_t *z8p_np2k_live(void)
{
    uint8_t *dma = z8p_get_dma();
    if (dma == 0) return 0;
    return (z8p_np2k_live_t *)(void *)(dma + Z8P_NP2K_LIVE_OFF);
}

z8p_np2k_ipu_probe_t *z8p_np2k_ipu_probe(void)
{
    uint8_t *dma = z8p_get_dma();
    if (dma == 0) return 0;
    return (z8p_np2k_ipu_probe_t *)(void *)(dma + Z8P_NP2K_IPU_PROBE_OFF);
}

/* Exact 384x256 -> 8256x5504 sensor mapping: 8256/384 = 5504/256 = 43/2. */
uint32_t z8p_np2k_map_x(uint32_t x)
{
    uint32_t v = (x * 43u + 1u) >> 1;
    return (v > 8255u) ? 8255u : v;
}

uint32_t z8p_np2k_map_y(uint32_t y)
{
    uint32_t v = (y * 43u + 1u) >> 1;
    return (v > 5503u) ? 5503u : v;
}

/* Warm-boot reset: every field below belongs to the previous power-on.  The
 * persistent Z8BRNP2K.BIN state magic is cleared so the next poll restarts
 * `writes` at zero without a battery pull. */
void z8p_np2k_reset(z8p_control_t *c)
{
    uint8_t *dma;

    if (c == 0) return;
    np2k_memzero(&c->np2k_dual, (uint32_t)sizeof(c->np2k_dual));
    dma = z8p_get_dma();
    if (dma == 0) return;
    np2k_memzero(dma + Z8P_NP2K_LIVE_OFF, Z8P_NP2K_LIVE_BYTES);
    np2k_memzero(dma + Z8P_NP2K_IPU_PROBE_OFF, Z8P_NP2K_IPU_PROBE_BYTES);
    ((z8p_np2k_state_t *)(void *)(dma + Z8P_NP2K_STATE_OFF))->magic = 0u;
    np2k_dmb();
}

/* Store one canonical 16 B box as the live fusion's compact {x,y,w,h,score,
 * cls} tuple.  The highest byte of the ELF3 class is always zero on real Z8
 * data, so the score keeps its full 16-bit range. */
static void np2k_live_box(uint16_t dst[6], const uint8_t b16[16])
{
    dst[0] = (uint16_t)((uint16_t)b16[0] | ((uint16_t)b16[1] << 8));
    dst[1] = (uint16_t)((uint16_t)b16[2] | ((uint16_t)b16[3] << 8));
    dst[2] = (uint16_t)((uint16_t)b16[4] | ((uint16_t)b16[5] << 8));
    dst[3] = (uint16_t)((uint16_t)b16[6] | ((uint16_t)b16[7] << 8));
    dst[4] = (uint16_t)((uint16_t)b16[12] | ((uint16_t)b16[13] << 8));
    dst[5] = (uint16_t)((uint16_t)b16[8] | ((uint16_t)b16[9] << 8));
}

/* Publish one fresh frame under its even/odd seqlock.  `n == 0` is a real
 * empty frame and MUST clear the count so fusion never consumes stale eyes. */
static void np2k_live_publish(uint32_t which, uint64_t cv, uint32_t n,
                              const uint16_t boxes[Z8P_NP2K_MAX_BOXES][6])
{
    z8p_np2k_live_t *live = z8p_np2k_live();
    volatile uint32_t *seqp;
    uint64_t *cvp;
    uint32_t *np;
    void *bp;

    if (live == 0) return;
    live->magic = Z8P_NP2K_LIVE_MAGIC;
    if (which == 1u) {
        seqp = &live->seq_1f; cvp = &live->cv_1f;
        np = &live->n_1f; bp = live->boxes_1f;
    } else {
        seqp = &live->seq_20; cvp = &live->cv_20;
        np = &live->n_20; bp = live->boxes_20;
    }
    (*seqp)++;
    np2k_dmb();
    *cvp = cv;
    *np = n;
    np2k_memcpy(bp, boxes, (uint32_t)(Z8P_NP2K_MAX_BOXES * 6u * 2u));
    np2k_dmb();
    (*seqp)++;
    np2k_dmb();
}

/* Unpack one 12-byte ELF3 output box {u16 x, y, w, h, score; i16 cls}
 * (verified at 0x40FE771C..0x40FE781C & 0x40FE7EE0..0x40FE7FF0) into our
 * canonical 16-byte slot {u16 x, y, w, h; u32 cls; u32 score}. */
static uint32_t np2k_unpack_box12(uint8_t dst[16], const uint8_t raw[12])
{
    uint32_t i, nz = 0u;
    uint32_t sc = (uint32_t)raw[8] | ((uint32_t)raw[9] << 8);
    uint32_t cl = (uint32_t)raw[10] | ((uint32_t)raw[11] << 8);

    for (i = 0u; i < 8u; i++) {
        dst[i] = raw[i];
        if (raw[i] != 0u) nz = 1u;
    }
    dst[8]  = (uint8_t)cl;
    dst[9]  = (uint8_t)(cl >> 8);
    dst[10] = 0u;
    dst[11] = 0u;
    dst[12] = (uint8_t)sc;
    dst[13] = (uint8_t)(sc >> 8);
    dst[14] = 0u;
    dst[15] = 0u;
    if (sc != 0u || cl != 0u) nz = 1u;
    return nz;
}

/* First active 0xA03BD4340 stream slot: W at +0x34[31:16], H at +0x38[15:0]. */
static void np2k_stream_wh(uint32_t *w_out, uint32_t *h_out)
{
    uint64_t s = Z8P_NP2K_STREAM_VA + Z8P_NP2K_STREAM_OFF;
    uint32_t i;

    *w_out = 0u;
    *h_out = 0u;
    for (i = 0u; i < 6u; i++, s += Z8P_NP2K_STREAM_STRIDE) {
        uint32_t w4 = 0u, h4 = 0u;
        uint32_t w, h;
        (void)np2k_ld32(s + 0x34u, &w4);
        (void)np2k_ld32(s + 0x38u, &h4);
        w = w4 >> 16;
        h = h4 & 0xFFFFu;
        if (w != 0u && h != 0u) {
            *w_out = w;
            *h_out = h;
            return;
        }
    }
}

/* 04.68 per-box calibration statistics.  `b16` is the canonical 16-byte
 * unpacked slot (class at +8, score at +12).  Histograms saturate at 255. */
static void np2k_stat(z8p_np2k_dual_t *d, const uint8_t b16[16], uint32_t which)
{
    uint32_t cls = (uint32_t)b16[8] | ((uint32_t)b16[9] << 8);
    uint32_t sc = (uint32_t)b16[12] | ((uint32_t)b16[13] << 8);
    uint8_t *hist = (which == 1u) ? d->cls_hits_1f : d->cls_hits_20;
    uint16_t *pk = (which == 1u) ? &d->peak_score_1f : &d->peak_score_20;
    uint32_t lim = (which == 1u) ? 10u : 8u;

    if (cls < lim && hist[cls] < 255u) hist[cls]++;
    if (sc > (uint32_t)*pk) *pk = (uint16_t)sc;
}

/* ------------------------------------------------------------------ */
/* 04.72 Upstream Native IPU-700 People Bucket Injection (Zero Hooks)  */
/*                                                                     */
/* Verified against Nikon C 3.11 (0x40FE6B04 / 0x40FE7128 / 0x40FE76A8 */
/* / 0x40FE9E10 / 0x40FEEDF4 / 0x40FF8A48 / 0x4100B004):               */
/*   H2 x0          = frame_ctx + 0x29A8                               */
/*   [H2 x0 + 0x10] = u16 img_w, [H2 x0 + 0x12] = u16 img_h            */
/*   [H2 x0 + 0x20] = s64 off_x, +0x28 = s64 off_y, +0x30 = s64 scale  */
/*   [H2 x0 + 0x40] = buckets_base (== frame_ctx + 0x60)               */
/*   Bucket 0 (FaceInd, raw_cls=1), Bucket 1 (BodyInd, raw_cls=0),     */
/*   Bucket 2 (HeadInd, raw_cls=2), Bucket 4 (LEyeInd, raw_cls=0),     */
/*   Bucket 5 (REyeInd, raw_cls=1); stride 0x148, count at +0x140.     */
/*   done_flags[0..4] live at frame_ctx + 0x26D0..0x26D4.              */
/* ------------------------------------------------------------------ */
static z8p_np2k_live_t *np2k_live_ready(void);
static uint32_t np2k_dist(uint32_t x1, uint32_t y1, uint32_t x2, uint32_t y2);
static uint32_t np2k_absdiff(uint32_t a, uint32_t b);
static uint32_t np2k_max32(uint32_t a, uint32_t b);
static uint32_t np2k_clamp32(uint32_t v, uint32_t lo, uint32_t hi);
static int32_t np2k_clamp_s32(int32_t v, int32_t lo, int32_t hi);
static uint64_t np2k_ms_ticks(const z8p_control_t *c, uint32_t ms);
static int np2k_fresh(const z8p_control_t *c, uint64_t cv, uint32_t ms);
static uint32_t np2k_get16(const uint8_t *p);
static uint32_t np2k_get32(const uint8_t *p);
static void np2k_set16(uint8_t *p, uint32_t v);
static void np2k_set32(uint8_t *p, uint32_t v);

static void np2k_inc_pack(uint32_t *w, uint32_t shift)
{
    uint32_t cur = (*w >> shift) & 0xFFu;
    if (cur < 255u) *w = (*w & ~(0xFFu << shift)) | ((cur + 1u) << shift);
}

/* Exact Nikon Q10 round-half-away-from-zero / 1024 (pure GPR, zero div/UB). */
static int32_t np2k_q10_round(int64_t v)
{
    int neg = (v < 0);
    uint64_t mag = neg ? (uint64_t)(-v) : (uint64_t)v;
    mag = (mag + 512ull) >> 10;
    return neg ? -(int32_t)mag : (int32_t)mag;
}

__attribute__((noinline))
static int np2k_bkt_append(uint64_t buckets_va, uint32_t bkt_idx,
                           uint32_t raw_cls, int32_t rx, int32_t ry,
                           int32_t rw, int32_t rh, int64_t off_x,
                           int64_t off_y, int64_t scale, int32_t img_w,
                           int32_t img_h, uint32_t score, uint32_t is_eye)
{
    uint64_t bkt_va = buckets_va + (uint64_t)bkt_idx * 0x148ull;
    uint32_t cnt = 0u;
    uint64_t e_va;
    int32_t cx, cy, bw, bh;

    if (np2k_ld32(bkt_va + 0x140ull, &cnt) == 0 || cnt >= 10u) return 0;
    cx = np2k_q10_round((int64_t)rx * scale + off_x);
    cy = np2k_q10_round((int64_t)ry * scale + off_y);
    if (cx < 1) cx = 1;
    if (cx > img_w - 2) cx = img_w - 2;
    if (cy < 1) cy = 1;
    if (cy > img_h - 2) cy = img_h - 2;
    if (is_eye != 0u) {
        bw = 0;
        bh = 0;
    } else {
        int32_t max_hw = (cx < (img_w - 1 - cx)) ? cx : (img_w - 1 - cx);
        int32_t max_hh = (cy < (img_h - 1 - cy)) ? cy : (img_h - 1 - cy);
        bw = np2k_q10_round((int64_t)rw * scale);
        bh = np2k_q10_round((int64_t)rh * scale);
        if (bw > max_hw * 2) bw = max_hw * 2;
        if (bh > max_hh * 2) bh = max_hh * 2;
        if (bw < 12) bw = 12;
        if (bh < 12) bh = 12;
    }
    e_va = bkt_va + (uint64_t)cnt * 32ull;
    if (np2k_st32(e_va + 0x00ull, (uint32_t)cx) == 0) return 0;
    (void)np2k_st32(e_va + 0x04ull, (uint32_t)cy);
    (void)np2k_st32(e_va + 0x08ull, (uint32_t)bw);
    (void)np2k_st32(e_va + 0x0Cull, (uint32_t)bh);
    (void)np2k_st32(e_va + 0x10ull, 0u);
    (void)np2k_st32(e_va + 0x14ull, score);
    (void)np2k_st32(e_va + 0x18ull, bkt_idx);
    (void)np2k_st32(e_va + 0x1Cull, raw_cls);
    (void)np2k_st32(bkt_va + 0x140ull, cnt + 1u);
    /* Write Nikon bucket threshold slot (+0x144) for ALL injected buckets
     * (matching 0x40FE6CA4..0x40FE6CB0 for Face/Body/Head & 0x40FF0338 Eyes). */
    (void)np2k_st16(bkt_va + 0x144ull, 500u);
    return 1;
}

typedef struct np2k_up_cand {
    uint32_t tier;       /* 1=eye, 2=head+part, 3=shldr/PAF, 4=2f-lone-head */
    uint32_t base_score;
    uint32_t hx, hy, hw, hh;
    uint32_t has_face, has_body, has_le, has_re, is_ext;
    uint32_t lex, ley, rex, rey;
    uint32_t bx, by, bw, bh;
} np2k_up_cand_t;

static void np2k_up_add_cand(np2k_up_cand_t cands[4], uint32_t *nc,
                             const np2k_up_cand_t *cand)
{
    uint32_t k, worst = 0u, worst_s = 0xFFFFFFFFu;
    for (k = 0u; k < *nc; k++) {
        if (np2k_dist(cands[k].hx, cands[k].hy, cand->hx, cand->hy) <= 32u) {
            if (cand->tier < cands[k].tier ||
                (cand->tier == cands[k].tier &&
                 cand->base_score > cands[k].base_score)) {
                np2k_memcpy(&cands[k], cand, (uint32_t)sizeof(*cand));
            }
            return;
        }
    }
    if (*nc < 4u) {
        np2k_memcpy(&cands[(*nc)++], cand, (uint32_t)sizeof(*cand));
        return;
    }
    for (k = 0u; k < 4u; k++) {
        uint32_t s = cands[k].base_score + ((4u - cands[k].tier) << 8);
        if (s < worst_s) { worst_s = s; worst = k; }
    }
    if (cand->base_score + ((4u - cand->tier) << 8) > worst_s) {
        np2k_memcpy(&cands[worst], cand, (uint32_t)sizeof(*cand));
    }
}

/* Same-source 0x1F upstream velocity filter (384x256 space, Q4 fixed point).
 * Strictly fed ONLY by 0x1F detections (never mixed with IPU eyes). */
static void np2k_up_vel_update(z8p_np2k_live_t *live, const z8p_control_t *c,
                               uint32_t hx, uint32_t hy, uint64_t now_cv)
{
    uint64_t lo = np2k_ms_ticks(c, 8u);
    uint64_t hi = np2k_ms_ticks(c, 120u);

    if (live->up_vel_valid == 0u || now_cv < live->up_vel_cv ||
        (now_cv - live->up_vel_cv) > hi) {
        live->up_vel_vx = 0; live->up_vel_vy = 0;
        live->up_vel_sx = 0u; live->up_vel_sy = 0u;
        live->up_vel_x = (uint16_t)hx;
        live->up_vel_y = (uint16_t)hy;
        live->up_vel_cv = now_cv;
        live->up_vel_valid = 1u;
        return;
    }
    if ((now_cv - live->up_vel_cv) >= lo) {
        int32_t dx = (int32_t)hx - (int32_t)live->up_vel_x;
        int32_t dy = (int32_t)hy - (int32_t)live->up_vel_y;
        int32_t adx = (dx < 0) ? -dx : dx;
        int32_t ady = (dy < 0) ? -dy : dy;
        live->up_vel_x = (uint16_t)hx;
        live->up_vel_y = (uint16_t)hy;
        live->up_vel_cv = now_cv;
        if (adx > 64 || ady > 48) {
            live->up_vel_vx = 0; live->up_vel_vy = 0;
            live->up_vel_sx = 0u; live->up_vel_sy = 0u;
            return;
        }
        if (adx < 2) {
            live->up_vel_vx = (int16_t)(live->up_vel_vx >> 1);
            live->up_vel_sx = 0u;
        } else {
            int32_t vx = (int32_t)live->up_vel_vx;
            if ((dx > 0 && vx > 0) || (dx < 0 && vx < 0)) {
                if (live->up_vel_sx < 255u) live->up_vel_sx++;
                vx = (vx + dx * 16) >> 1;
            } else {
                live->up_vel_sx = 1u;
                vx = dx * 8;
            }
            live->up_vel_vx = (int16_t)np2k_clamp_s32(vx, -320, 320);
        }
        if (ady < 2) {
            live->up_vel_vy = (int16_t)(live->up_vel_vy >> 1);
            live->up_vel_sy = 0u;
        } else {
            int32_t vy = (int32_t)live->up_vel_vy;
            if ((dy > 0 && vy > 0) || (dy < 0 && vy < 0)) {
                if (live->up_vel_sy < 255u) live->up_vel_sy++;
                vy = (vy + dy * 16) >> 1;
            } else {
                live->up_vel_sy = 1u;
                vy = dy * 8;
            }
            live->up_vel_vy = (int16_t)np2k_clamp_s32(vy, -240, 240);
        }
    }
}

static int np2k_ppl_part_ok(uint32_t x, uint32_t y, uint32_t score)
{
    if ((y <= 8u || y >= 226u || x <= 6u || x >= 378u) && score < 360u)
        return 0;
    return 1;
}

__attribute__((noinline))
static void np2k_upstream_people_inject(const z8p_control_t *c,
                                        z8p_np2k_dual_t *d, uint64_t h2_arg,
                                        uint32_t n,
                                        const uint16_t lb[Z8P_NP2K_MAX_BOXES][6])
{
    z8p_np2k_live_t *live;
    z8p_np2k_upin_stats_t *up;
    z8p_np2k_up73_stats_t *u73;
    uint64_t frame_ctx, buckets_va = 0ull, u_ox = 0ull, u_oy = 0ull, u_sc = 0ull;
    uint64_t now_cv;
    int64_t off_x, off_y, scale;
    uint16_t raw_w = 0u, raw_h = 0u;
    uint16_t lf[Z8P_NP2K_MAX_BOXES][6];
    uint32_t ctx_mask = 0u, cnt0 = 0u, cnt1 = 0u, cnt2 = 0u, cnt4 = 0u, cnt5 = 0u;
    uint32_t ipu_sched, eyes_safe, i, j, k, nf = 0u;
    uint32_t lock_fresh = 0u, plx = 0u, ply = 0u, lone_eye_seen = 0u;
    uint32_t cold_start = 0u;
    uint32_t prev_eye_streak;
    uint64_t bkt_ptr_2720 = 0ull;
    int bkt_ptr_ok = 0, bkt_eye_block = 0;
    uint8_t done0 = 0u, done4 = 0u, skip0 = 0u, skip4 = 0u;
    np2k_up_cand_t cands[4];
    np2k_up_cand_t sel;
    uint32_t ncand = 0u;
    uint32_t wrote = 0u, wrote_eye = 0u, fast_pan = 0u, odd60_head_only = 0u;

    if (c == 0 || d == 0 || h2_arg == 0ull || n == 0u) return;
    if (d->mode_2c94 != 2u && d->mode_2c94 != 1u) return;
    live = np2k_live_ready();
    if (live == 0) return;
    up = &live->upin;
    u73 = &live->up73;
    up->up_calls++;
    now_cv = z8p_read_cv();
    /* Hook #13 corroborated-eye streak: preserve the previous value, clear
     * the live field for every non-selected path, and restore + increment it
     * only when a corroborated Tier 1 eye (is_ext == 0, score >= 300) wins. */
    prev_eye_streak = live->up_eye_streak;
    live->up_eye_streak = 0u;
    if (live->up_lone_eye_cv != 0ull &&
        np2k_fresh(c, live->up_lone_eye_cv, 80u) == 0) {
        live->up_lone_eye_streak = 0u;
    }

    /* Triple structural proof: h2_arg == h1_last_ctx + 0x29A8 AND
     * *(u64*)(h2_arg + 0x40) == frame_ctx + 0x60. */
    if (h2_arg < 0x29A8ull || np2k_ram_ok(h2_arg, 0x50u) == 0) {
        np2k_inc_pack(&up->up_skip_pack, 0u);
        return;
    }
    frame_ctx = h2_arg - 0x29A8ull;
    if (frame_ctx != d->h1_last_ctx ||
        np2k_ram_ok(frame_ctx, 0x2A00u) == 0 ||
        np2k_ld64(h2_arg + 0x40ull, &buckets_va) == 0 ||
        buckets_va != frame_ctx + 0x60ull ||
        np2k_ld16(h2_arg + 0x10ull, &raw_w) == 0 ||
        np2k_ld16(h2_arg + 0x12ull, &raw_h) == 0 ||
        raw_w < 160u || raw_w > 16384u || raw_h < 120u || raw_h > 16384u ||
        np2k_ld64(h2_arg + 0x20ull, &u_ox) == 0 ||
        np2k_ld64(h2_arg + 0x28ull, &u_oy) == 0 ||
        np2k_ld64(h2_arg + 0x30ull, &u_sc) == 0 ||
        np2k_ld32(frame_ctx + 0x28ull, &ctx_mask) == 0 ||
        np2k_ld8_u(frame_ctx + 0x26D0ull, &done0) == 0 ||
        np2k_ld8_u(frame_ctx + 0x26D4ull, &done4) == 0 ||
        np2k_ld8_u(frame_ctx + 0x2730ull, &skip0) == 0 ||
        np2k_ld8_u(frame_ctx + 0x2734ull, &skip4) == 0 ||
        np2k_ld32(buckets_va + 0ull * 0x148ull + 0x140ull, &cnt0) == 0 ||
        np2k_ld32(buckets_va + 1ull * 0x148ull + 0x140ull, &cnt1) == 0 ||
        np2k_ld32(buckets_va + 2ull * 0x148ull + 0x140ull, &cnt2) == 0 ||
        np2k_ld32(buckets_va + 4ull * 0x148ull + 0x140ull, &cnt4) == 0 ||
        np2k_ld32(buckets_va + 5ull * 0x148ull + 0x140ull, &cnt5) == 0 ||
        cnt0 > 10u || cnt1 > 10u || cnt2 > 10u || cnt4 > 10u || cnt5 > 10u) {
        np2k_inc_pack(&up->up_skip_pack, 0u);
        return;
    }
    off_x = (int64_t)u_ox;
    off_y = (int64_t)u_oy;
    scale = (int64_t)u_sc;
    if (scale <= 0ll || scale > 0x40000ll) {
        np2k_inc_pack(&up->up_skip_pack, 0u);
        return;
    }
    /* 04.74 BKT-B2: validate Nikon's own bucket-base pointer at frame+0x2720.
     * A mismatch must never let us corrupt Buckets 4/5; mock frames that do
     * not populate +0x2720 (zero) still allow the normal 0/1/2 injection. */
    bkt_ptr_ok = np2k_ld64(frame_ctx + 0x2720ull, &bkt_ptr_2720);
    if (bkt_ptr_ok != 0) {
        if (bkt_ptr_2720 == buckets_va) {
            live->sp74_flags |= 8u;
        } else if (bkt_ptr_2720 != 0ull) {
            live->sp74_bkt_mismatch++;
        }
    }
    bkt_eye_block = (bkt_ptr_ok != 0 && bkt_ptr_2720 != 0ull &&
                     bkt_ptr_2720 != buckets_va) ? 1 : 0;
    /* Locked-target freshness + same-source predicted position, shared by the
     * Tier 1b lone tree-peek eye and the Tier 3 spatial weld. */
    lock_fresh = (live->up_lock_valid != 0u &&
                  np2k_fresh(c, live->up_lock_cv, 350u) != 0) ? 1u : 0u;
    if (lock_fresh != 0u) {
        plx = (uint32_t)np2k_clamp_s32(
            (int32_t)live->up_lock_x + ((int32_t)live->up_vel_vx >> 4), 0, 383);
        ply = (uint32_t)np2k_clamp_s32(
            (int32_t)live->up_lock_y + ((int32_t)live->up_vel_vy >> 4), 0, 255);
    }

    if ((ctx_mask & 0x80u) != 0u) {
        u73->up_odd60_yield++;
        live->up_eye_streak = (uint8_t)prev_eye_streak;
        return;
    }
    ipu_sched = (ctx_mask & 0x02u) != 0u ? 1u : 0u;
    /* Cold start: no locked person AND Nikon stock sees no person. */
    cold_start = (lock_fresh == 0u &&
                  !(ipu_sched != 0u && (cnt0 != 0u || cnt2 != 0u))) ? 1u : 0u;
    if (ipu_sched != 0u && done0 == 0u) {
        np2k_inc_pack(&up->up_skip_pack, 8u);
        live->up_eye_streak = (uint8_t)prev_eye_streak;
        /* 04.81: defer this exact 0x1F skeleton frame to Hook #13, which
         * runs right after Stage 1 sets done0 = 1 and BEFORE Stage 2. */
        live->up_pend_fctx = frame_ctx;
        live->up_pend_n = n;
        return;
    }

    /* 04.76: drop 384x256 border-padding artifacts before any tier. */
    for (i = 0u; i < n; i++) {
        if (np2k_ppl_part_ok(lb[i][0], lb[i][1], lb[i][4]) != 0) {
            np2k_memcpy(lf[nf], lb[i], 12u);
            nf++;
        }
    }
    lb = lf;
    n = nf;

    /* ---- Collect up to 4 distinct human candidates across 4 tiers ---- */
    /* Tier 1: corroborated eye (cls 0/1 >= 240 + 2nd human part >= 205
     * within 128 px).  Elbows 7/8 corroborate too (tree-occluded torso). */
    for (i = 0u; i < n; i++) {
        uint32_t cl = lb[i][5], sc = lb[i][4], corr = 0u;
        uint32_t mh_sc = 0u, mhx = 0u, mhy = 0u, mhw = 0u, mhh = 0u;
        uint32_t oe_sc = 0u, oex = 0u, oey = 0u;
        np2k_up_cand_t cand;
        if (cl > 1u || sc < (cold_start != 0u ? 320u : 240u)) continue;
        for (j = 0u; j < n; j++) {
            uint32_t c2 = lb[j][5], s2 = lb[j][4];
            if (j == i || s2 < (cold_start != 0u ? 260u : 205u)) continue;
            if (c2 > 9u) continue;
            /* 04.76: shoulders/elbows must sit anatomically below the eye. */
            if (c2 >= 5u && c2 <= 8u && lb[j][1] < lb[i][1] + 10u) continue;
            if (np2k_dist(lb[j][0], lb[j][1], lb[i][0], lb[i][1]) > 128u) continue;
            corr = 1u;
            if (c2 == 9u && s2 > mh_sc &&
                np2k_dist(lb[j][0], lb[j][1], lb[i][0], lb[i][1]) <= 64u) {
                mh_sc = s2; mhx = lb[j][0]; mhy = lb[j][1];
                mhw = lb[j][2]; mhh = lb[j][3];
            } else if (c2 == (1u - cl) && s2 > oe_sc &&
                       np2k_dist(lb[j][0], lb[j][1], lb[i][0], lb[i][1]) <= 48u) {
                oe_sc = s2; oex = lb[j][0]; oey = lb[j][1];
            }
        }
        if (corr == 0u) {
            /* NEW Tier 1b: tree-peek single eye (cls 0/1 >= 245) with no
             * corroborating part.  Accept only when the locked target is
             * fresh and near (<=56 px) OR confirmed across >= 2 consecutive
             * frames within 32 px (`up_lone_eye_*`).  Disabled on cold start. */
            if (cold_start == 0u && sc >= 245u) {
                uint32_t accept = 0u;
                if (lock_fresh != 0u &&
                    np2k_dist(lb[i][0], lb[i][1], plx, ply) <= 56u) {
                    accept = 1u;
                }
                if (live->up_lone_eye_cv != 0ull &&
                    np2k_fresh(c, live->up_lone_eye_cv, 80u) != 0 &&
                    np2k_dist(lb[i][0], lb[i][1], live->up_lone_eye_x,
                              live->up_lone_eye_y) <= 32u) {
                    if (live->up_lone_eye_streak < 255u)
                        live->up_lone_eye_streak++;
                } else {
                    live->up_lone_eye_streak = 1u;
                }
                live->up_lone_eye_x = lb[i][0];
                live->up_lone_eye_y = lb[i][1];
                live->up_lone_eye_cv = now_cv;
                lone_eye_seen = 1u;
                if (accept == 0u && live->up_lone_eye_streak >= 2u) accept = 1u;
                if (accept != 0u) {
                    uint32_t sz = np2k_clamp32(
                        np2k_max32((uint32_t)lb[i][2] * 4u, 28u), 24u, 96u);
                    np2k_memzero(&cand, (uint32_t)sizeof(cand));
                    cand.tier = 1u;
                    cand.is_ext = 1u;
                    cand.base_score = sc;
                    cand.has_face = 1u;
                    cand.hx = lb[i][0]; cand.hy = lb[i][1];
                    cand.hw = sz; cand.hh = sz;
                    if (cl == 0u) {
                        cand.has_le = 1u; cand.lex = lb[i][0]; cand.ley = lb[i][1];
                    } else {
                        cand.has_re = 1u; cand.rex = lb[i][0]; cand.rey = lb[i][1];
                    }
                    np2k_up_add_cand(cands, &ncand, &cand);
                }
            }
            continue;
        }
        np2k_memzero(&cand, (uint32_t)sizeof(cand));
        cand.tier = 1u;
        cand.base_score = sc + (mh_sc != 0u ? 60u : 0u) + (oe_sc != 0u ? 40u : 0u);
        cand.has_face = 1u;
        if (cl == 0u) {
            cand.has_le = 1u; cand.lex = lb[i][0]; cand.ley = lb[i][1];
            if (oe_sc != 0u) { cand.has_re = 1u; cand.rex = oex; cand.rey = oey; }
        } else {
            cand.has_re = 1u; cand.rex = lb[i][0]; cand.rey = lb[i][1];
            if (oe_sc != 0u) { cand.has_le = 1u; cand.lex = oex; cand.ley = oey; }
        }
        if (mh_sc != 0u) {
            cand.hx = mhx; cand.hy = mhy; cand.hw = mhw; cand.hh = mhh;
        } else {
            uint32_t sz = np2k_clamp32(np2k_max32((uint32_t)lb[i][2] * 4u, 28u), 24u, 96u);
            cand.hx = (oe_sc != 0u) ? ((lb[i][0] + oex) >> 1) : lb[i][0];
            cand.hy = (oe_sc != 0u) ? ((lb[i][1] + oey) >> 1) : lb[i][1];
            cand.hw = sz; cand.hh = sz;
        }
        np2k_up_add_cand(cands, &ncand, &cand);
    }

    /* Tier 2: semi-occluded/profile head_box (cls 9 >= 240 + any part >= 205)
     * plus a synthesized estimated eye at the nose/eye line. */
    for (i = 0u; i < n; i++) {
        uint32_t sc = lb[i][4], corr = 0u, fcue = 0u;
        uint32_t has_nose = 0u, has_ear = 0u, nx = 0u, ear_y = 0u;
        np2k_up_cand_t cand;
        if (lb[i][5] != 9u || sc < (cold_start != 0u ? 330u : 240u)) continue;
        for (j = 0u; j < n; j++) {
            uint32_t c2 = lb[j][5], s2 = lb[j][4];
            if (c2 < 2u || c2 > 8u || s2 < (cold_start != 0u ? 260u : 205u)) continue;
            if (cold_start != 0u && c2 > 4u) continue; /* face cue only */
            if (np2k_dist(lb[j][0], lb[j][1], lb[i][0], lb[i][1]) > 120u) continue;
            corr = 1u;
            if (c2 <= 4u) fcue = 1u;
            if (c2 == 2u) { has_nose = 1u; nx = lb[j][0]; }
            else if (c2 == 3u || c2 == 4u) { has_ear = 1u; ear_y = lb[j][1]; }
        }
        if (corr == 0u) continue;
        np2k_memzero(&cand, (uint32_t)sizeof(cand));
        cand.tier = 2u;
        cand.base_score = sc;
        cand.has_face = (fcue != 0u || sc >= 255u) ? 1u : 0u;
        cand.hx = lb[i][0]; cand.hy = lb[i][1];
        cand.hw = lb[i][2]; cand.hh = lb[i][3];
        cand.has_le = 1u;
        cand.lex = (has_nose != 0u) ? ((nx + lb[i][0]) >> 1) : lb[i][0];
        cand.ley = (has_ear != 0u) ? ear_y
                 : ((lb[i][1] > (lb[i][3] >> 3))
                    ? (uint32_t)(lb[i][1] - (lb[i][3] >> 3)) : (uint32_t)lb[i][1]);
        np2k_up_add_cand(cands, &ncand, &cand);
    }

    /* NEW Tier 2b: nose (cls 2 >= 240) + ear/shoulder/elbow (cls 3..8 >= 205
     * within 120 px) -> synthesize a small head + eye slightly above nose. */
    for (i = 0u; i < n; i++) {
        uint32_t nx = lb[i][0], ny = lb[i][1], sc = lb[i][4];
        uint32_t best = 0u, best_sc = 0u, dd = 0u;
        np2k_up_cand_t cand;
        if (cold_start != 0u) break; /* Tier 2b disabled on cold start */
        if (lb[i][5] != 2u || sc < 240u) continue;
        for (j = 0u; j < n; j++) {
            uint32_t c2 = lb[j][5], s2 = lb[j][4], d2;
            if (c2 < 3u || c2 > 8u || s2 < 205u) continue;
            d2 = np2k_dist(lb[j][0], lb[j][1], nx, ny);
            if (d2 > 120u) continue;
            if (s2 > best_sc) { best = 1u; best_sc = s2; dd = d2; }
        }
        if (best == 0u) continue;
        np2k_memzero(&cand, (uint32_t)sizeof(cand));
        cand.tier = 2u;
        cand.is_ext = 1u;
        cand.base_score = sc;
        cand.hx = nx;
        cand.hy = (ny > 6u) ? (ny - 4u) : 0u;
        cand.hw = np2k_clamp32(dd >> 1, 24u, 72u);
        cand.hh = cand.hw;
        cand.has_face = 1u;
        cand.has_le = 1u;
        cand.lex = nx;
        cand.ley = (ny > 8u) ? (ny - 6u) : ny;
        np2k_up_add_cand(cands, &ncand, &cand);
    }
    if (lone_eye_seen == 0u) live->up_lone_eye_streak = 0u;

    /* Tier 3a: dual shoulders (ls/rs >= 240, spx >= 8) + 3rd part or min>=255. */
    {
        uint32_t ls = 0u, rs = 0u, lx = 0u, ly = 0u, rx2 = 0u, ry2 = 0u;
        uint32_t sh_min = (cold_start != 0u) ? 320u : 240u;
        for (i = 0u; i < n; i++) {
            if (lb[i][5] == 5u && lb[i][4] >= sh_min && lb[i][4] > ls) {
                ls = lb[i][4]; lx = lb[i][0]; ly = lb[i][1];
            } else if (lb[i][5] == 6u && lb[i][4] >= sh_min && lb[i][4] > rs) {
                rs = lb[i][4]; rx2 = lb[i][0]; ry2 = lb[i][1];
            }
        }
        if (ls != 0u && rs != 0u) {
            uint32_t spx = np2k_absdiff(lx, rx2);
            uint32_t spy = np2k_absdiff(ly, ry2);
            if (spx >= 8u && spx <= 220u && spy <= np2k_max32(spx, 48u)) {
                uint32_t mx = (lx + rx2) >> 1;
                uint32_t my = (ly + ry2) >> 1;
                uint32_t third = 0u, has_ear = 0u, ex2 = 0u, ey2 = 0u, es2 = 0u;
                for (j = 0u; j < n; j++) {
                    uint32_t c2 = lb[j][5], s2 = lb[j][4];
                    if (s2 < (cold_start != 0u ? 260u : 215u) ||
                        c2 == 5u || c2 == 6u) continue;
                    if (np2k_dist(lb[j][0], lb[j][1], mx, my) > 96u) continue;
                    third = 1u;
                    if ((c2 == 3u || c2 == 4u) && s2 > es2 &&
                        np2k_dist(lb[j][0], lb[j][1], mx, my) <= 64u) {
                        has_ear = 1u; ex2 = lb[j][0]; ey2 = lb[j][1]; es2 = s2;
                    }
                }
                if (cold_start != 0u ? (third != 0u)
                                     : ((ls >= 255u && rs >= 255u) || third != 0u)) {
                    uint32_t up_dy = np2k_clamp32((spx * 140u) >> 8, 12u, 72u);
                    np2k_up_cand_t cand;
                    np2k_memzero(&cand, (uint32_t)sizeof(cand));
                    cand.tier = 3u;
                    cand.base_score = (ls < rs) ? ls : rs;
                    cand.has_face = 1u;
                    cand.hx = (has_ear != 0u) ? ((mx + ex2) >> 1) : mx;
                    cand.hy = (has_ear != 0u) ? ey2
                                              : ((my > up_dy) ? (my - up_dy) : 0u);
                    cand.hw = np2k_clamp32(np2k_max32(spx, 24u), 24u, 96u);
                    cand.hh = cand.hw;
                    cand.has_body = 1u;
                    cand.bx = mx; cand.by = my + (spx >> 1);
                    cand.bw = np2k_clamp32(spx * 2u, 36u, 180u);
                    cand.bh = cand.bw;
                    np2k_up_add_cand(cands, &ncand, &cand);
                }
            }
        }
    }

    /* Tier 3b (04.73 a7R6-style PAF limb chain): half-body behind tree trunk!
     * Single shoulder (>= 245) paired with ear above/near (>= 220) OR elbow
     * strictly below (>= 230, vertical upper-arm geometry). */
    for (i = 0u; i < n; i++) {
        uint32_t cl = lb[i][5], sc = lb[i][4], sx = lb[i][0], sy = lb[i][1];
        uint32_t ear_sc = 0u, eax = 0u, eay = 0u;
        uint32_t elb_sc = 0u, elx = 0u, ely = 0u;
        uint32_t near_existing = 0u;
        if (cold_start != 0u) break; /* Tier 3b disabled on cold start */
        if ((cl != 5u && cl != 6u) || sc < 245u) continue;
        for (k = 0u; k < ncand; k++) {
            if (np2k_dist(cands[k].hx, cands[k].hy, sx, sy) <= 56u) {
                near_existing = 1u;
                break;
            }
        }
        if (near_existing != 0u) continue;
        for (j = 0u; j < n; j++) {
            uint32_t c2 = lb[j][5], s2 = lb[j][4];
            if ((c2 == 3u || c2 == 4u) && s2 >= 220u &&
                lb[j][1] <= sy + 12u &&
                np2k_dist(lb[j][0], lb[j][1], sx, sy) <= 72u && s2 > ear_sc) {
                ear_sc = s2; eax = lb[j][0]; eay = lb[j][1];
            } else if ((c2 == 7u || c2 == 8u) && s2 >= 230u &&
                       lb[j][1] >= sy + 6u &&
                       np2k_absdiff(lb[j][0], sx) <= 56u &&
                       np2k_dist(lb[j][0], lb[j][1], sx, sy) <= 96u &&
                       s2 > elb_sc) {
                elb_sc = s2; elx = lb[j][0]; ely = lb[j][1];
            }
        }
        if (ear_sc != 0u || elb_sc != 0u) {
            uint32_t hsz = np2k_clamp32(np2k_max32((uint32_t)lb[i][2], 28u), 24u, 88u);
            np2k_up_cand_t cand;
            np2k_memzero(&cand, (uint32_t)sizeof(cand));
            cand.tier = 3u;
            cand.is_ext = 1u;
            cand.base_score = (sc + (ear_sc != 0u ? ear_sc : elb_sc)) >> 1;
            if (ear_sc != 0u) {
                cand.hx = eax; cand.hy = eay;
            } else {
                uint32_t dy = ely - sy;
                uint32_t up_dy = np2k_clamp32((dy * 179u) >> 8, 14u, 52u);
                cand.hx = (sx + elx) >> 1;
                cand.hy = (sy > up_dy) ? (sy - up_dy) : 0u;
            }
            cand.has_face = 1u;
            cand.hw = hsz; cand.hh = hsz;
            cand.has_body = 1u;
            cand.bx = sx; cand.by = sy + (hsz >> 1);
            cand.bw = np2k_clamp32(hsz * 2u, 36u, 160u);
            cand.bh = cand.bw;
            np2k_up_add_cand(cands, &ncand, &cand);
        }
    }

    /* Tier 4 (04.73 temporal hysteresis): lone head_box (>= 250) confirmed
     * across >= 2 consecutive frames within 48 px (rejects 1-frame flicker;
     * 04.81 relaxed 28 -> 48 px for fast H20 whip-pan re-acquisition). */
    if (ncand == 0u && cold_start == 0u) {
        uint32_t best_sc = 0u, lx = 0u, ly = 0u, lw = 0u, lh = 0u;
        for (i = 0u; i < n; i++) {
            if (lb[i][5] == 9u && lb[i][4] >= 250u &&
                lb[i][2] >= 6u && lb[i][3] >= 6u &&
                lb[i][2] <= 140u && lb[i][3] <= 140u &&
                lb[i][4] > best_sc) {
                best_sc = lb[i][4];
                lx = lb[i][0]; ly = lb[i][1]; lw = lb[i][2]; lh = lb[i][3];
            }
        }
        if (best_sc != 0u) {
            if (live->up_lone_cv != 0ull &&
                np2k_fresh(c, live->up_lone_cv, 160u) != 0 &&
                np2k_dist(lx, ly, live->up_lone_x, live->up_lone_y) <= 48u) {
                if (live->up_lone_streak < 255u) live->up_lone_streak++;
            } else {
                live->up_lone_streak = 1u;
            }
            live->up_lone_x = (uint16_t)lx;
            live->up_lone_y = (uint16_t)ly;
            live->up_lone_cv = now_cv;
            if (live->up_lone_streak >= 2u) {
                np2k_up_cand_t cand;
                np2k_memzero(&cand, (uint32_t)sizeof(cand));
                cand.tier = 4u;
                cand.is_ext = 1u;
                cand.base_score = best_sc;
                cand.has_face = 1u;
                cand.hx = lx; cand.hy = ly;
                cand.hw = np2k_max32(lw, 16u);
                cand.hh = np2k_max32(lh, 16u);
                np2k_up_add_cand(cands, &ncand, &cand);
            }
        }
    }

    /* ---- State 0 (NATIVE_LOCK): IPU-700 already found Face or Head ----
     * Weld our Locked Target ID to IPU-700's primary bkt0[0]/bkt2[0], then:
     *   - if Stage 2 already produced a native eye (cnt4/cnt5) -> 100% yield;
     *   - else promote our corroborated 0x1F eye into Buckets 4 & 5 (Hook #13
     *     may have cleanly skipped Stage 2 on exactly this steady eye lock);
     *   - BODY-B4 appends the missing Body behind a tree even when yielding. */
    if (ipu_sched != 0u && (cnt0 != 0u || cnt2 != 0u)) {
        uint64_t ibkt = buckets_va + ((cnt0 != 0u) ? 0ull : (2ull * 0x148ull));
        uint32_t u_icx = 0u, u_icy = 0u, u_ibw = 0u;
        uint32_t best_k = 0u, found = 0u;
        live->native_case1_cv = now_cv;
        if (ncand != 0u &&
            np2k_ld32(ibkt + 0x00ull, &u_icx) != 0 &&
            np2k_ld32(ibkt + 0x04ull, &u_icy) != 0 &&
            np2k_ld32(ibkt + 0x08ull, &u_ibw) != 0) {
            int32_t icx = (int32_t)u_icx, icy = (int32_t)u_icy;
            uint32_t best_d = 0xFFFFFFFFu;
            uint32_t gate = np2k_max32(u_ibw * 2u, 160u);
            for (k = 0u; k < ncand; k++) {
                int32_t cx_img = np2k_q10_round((int64_t)cands[k].hx * scale + off_x);
                int32_t cy_img = np2k_q10_round((int64_t)cands[k].hy * scale + off_y);
                int32_t dx = cx_img - icx, dy = cy_img - icy;
                uint32_t dd = (uint32_t)((dx < 0 ? -dx : dx) + (dy < 0 ? -dy : dy));
                if (dd <= gate && dd < best_d) {
                    best_d = dd; best_k = k; found = 1u;
                }
            }
            if (found != 0u) {
                np2k_memcpy(&sel, &cands[best_k], (uint32_t)sizeof(sel));
                live->up_last_ok_cv = now_cv;
                live->up_lock_x = (uint16_t)sel.hx;
                live->up_lock_y = (uint16_t)sel.hy;
                live->up_lock_w = (uint16_t)sel.hw;
                live->up_lock_h = (uint16_t)sel.hh;
                live->up_lock_valid = 1u;
                live->up_lock_cv = now_cv;
                live->up_lone_x = (uint16_t)sel.hx;
                live->up_lone_y = (uint16_t)sel.hy;
                live->up_lone_cv = now_cv;
                live->up_lone_streak = 2u;
                np2k_up_vel_update(live, c, sel.hx, sel.hy, now_cv);
                if (sel.tier == 1u && sel.is_ext == 0u && sel.base_score >= 250u) {
                    live->up_eye_cv = now_cv;
                    live->up_eye_streak = (prev_eye_streak < 255u)
                                          ? (prev_eye_streak + 1u) : 255u;
                } else {
                    live->up_eye_streak = 0u;
                }
            } else {
                live->up_eye_streak = 0u;
            }
        } else {
            live->up_eye_streak = 0u;
        }
        if (live->up_native_streak < 255u) live->up_native_streak++;
        if (live->up_native_streak >= 2u) live->up_miss_active = 0u;
        np2k_inc_pack(&up->up_skip_pack, 16u);

        /* BODY-B4: Nikon missed the Body behind the tree -> append it. */
        if (cnt1 == 0u && found != 0u && sel.has_body != 0u) {
            (void)np2k_bkt_append(
                buckets_va, 1u, 0u, (int32_t)sel.bx, (int32_t)sel.by,
                (int32_t)sel.bw, (int32_t)sel.bh, off_x, off_y, scale,
                (int32_t)raw_w, (int32_t)raw_h, 940u, 0u);
        }

        if ((done4 != 0u || live->up_s2_skipped_flag != 0u) &&
            cnt4 == 0u && cnt5 == 0u) {
            /* Stage 2 completed empty or was skipped: promote our 0x1F eye. */
            if (found != 0u && (sel.has_le != 0u || sel.has_re != 0u) &&
                bkt_eye_block == 0) {
                uint32_t promoted = 0u;
                if (sel.has_le != 0u) {
                    promoted |= (uint32_t)np2k_bkt_append(
                        buckets_va, 4u, 0u, (int32_t)sel.lex, (int32_t)sel.ley,
                        0, 0, off_x, off_y, scale, (int32_t)raw_w,
                        (int32_t)raw_h, 920u, 1u);
                }
                if (sel.has_re != 0u) {
                    promoted |= (uint32_t)np2k_bkt_append(
                        buckets_va, 5u, 1u, (int32_t)sel.rex, (int32_t)sel.rey,
                        0, 0, off_x, off_y, scale, (int32_t)raw_w,
                        (int32_t)raw_h, 920u, 1u);
                }
                if (promoted != 0u) {
                    if (skip4 != 0u) (void)np2k_st8(frame_ctx + 0x2734ull, 0u);
                    if (done4 == 0u) {
                        (void)np2k_st16(frame_ctx + 0x2780ull, 0u);
                        (void)np2k_st32(frame_ctx + 0x2784ull, 0u);
                        (void)np2k_st16(frame_ctx + 0x2788ull, 1u);
                        (void)np2k_st8(frame_ctx + 0x26D4ull, 1u);
                    }
                    up->up_inject_promote++;
                    up->up_inject_total++;
                    if (sel.tier == 1u) np2k_inc_pack(&up->up_tier_pack, 0u);
                    else if (sel.tier == 2u) np2k_inc_pack(&up->up_tier_pack, 8u);
                    else np2k_inc_pack(&up->up_tier_pack, 16u);
                    np2k_inc_pack(&up->up_tier_pack, 24u);
                    if (sel.is_ext != 0u) u73->up_tree_ext_hits++;
                }
            }
        }
        return;
    }

    /* Even frame where IPU-700 missed Face & Head -> enter State 1/2! */
    if (ipu_sched != 0u) {
        live->up_native_streak = 0u;
        live->up_miss_active = 1u;
    }

    if (ncand == 0u) {
        live->up_eye_streak = 0u;
        np2k_inc_pack(&up->up_skip_pack, 24u);
        return;
    }

    /* ---- Target-ID Welded Candidate Selection (Tier 3 spatial + scale) ---- */
    {
        uint32_t best_k = 0u, best_rank = 0u, welded = 0u, scale_ok = 0u;
        for (k = 0u; k < ncand; k++) {
            uint32_t rank = cands[k].base_score;
            uint32_t w_hit = 0u, s_hit = 0u;
            if (cands[k].tier == 1u) rank += 140u;
            else if (cands[k].tier == 2u) rank += 80u;
            else if (cands[k].tier == 3u) rank += 20u;
            if (lock_fresh != 0u) {
                uint32_t dd = np2k_dist(cands[k].hx, cands[k].hy, plx, ply);
                /* Decisive spatial-continuity weld: locked person behind a
                 * tree MUST never be hijacked by a brighter distant bystander! */
                if (dd <= 36u) { rank += 600u; w_hit = 1u; }
                else if (dd <= 72u) { rank += 380u; w_hit = 1u; }
                else if (dd <= 120u) { rank += 180u; w_hit = 1u; }
                if (live->up_lock_w != 0u && cands[k].hw != 0u &&
                    cands[k].hw * 2u >= live->up_lock_w &&
                    live->up_lock_w * 2u >= cands[k].hw) {
                    rank += 80u;
                    s_hit = 1u;
                }
            }
            if (k == 0u || rank > best_rank) {
                best_rank = rank; best_k = k;
                welded = w_hit; scale_ok = s_hit;
            }
        }
        np2k_memcpy(&sel, &cands[best_k], (uint32_t)sizeof(sel));
        if (welded != 0u) {
            u73->up_id_welds++;
            if (scale_ok != 0u) np2k_inc_pack(&u73->up_diag_pack, 8u);
        }
    }

    /* 04.76 Hook #13: only a genuinely corroborated Tier 1 eye (is_ext == 0,
     * score >= 250: ELF3's lowered 240 floor) feeds the steady lock; every
     * other selection resets it. */
    if (sel.tier == 1u && sel.is_ext == 0u && sel.base_score >= 250u) {
        live->up_eye_cv = now_cv;
        live->up_eye_streak = (prev_eye_streak < 255u)
                              ? (prev_eye_streak + 1u) : 255u;
    } else {
        live->up_eye_streak = 0u;
    }

    /* Update same-source 0x1F velocity first so fast_pan is evaluated cleanly;
     * do NOT overwrite up_lock when calmly yielding an odd60 frame! */
    np2k_up_vel_update(live, c, sel.hx, sel.hy, now_cv);

    /* Pack quantized velocity into upper 2 bytes of up_diag_pack for Z8BRNP2K. */
    {
        int32_t svx = np2k_clamp_s32((int32_t)live->up_vel_vx >> 4, -127, 127);
        int32_t svy = np2k_clamp_s32((int32_t)live->up_vel_vy >> 4, -127, 127);
        u73->up_diag_pack = (u73->up_diag_pack & 0x0000FFFFu) |
                            (((uint32_t)(uint8_t)(int8_t)svx) << 16) |
                            (((uint32_t)(uint8_t)(int8_t)svy) << 24);
    }

    /* ---- Odd-skip 60 Hz gating (H20 Red-Box Elimination!) ----
     * In State 0 (NATIVE_LOCK, calm motion), YIELD cleanly on odd60 so Nikon's
     * native 60Hz optical tracker + Stage 2 sub-pixel eye NEVER sees 30Hz
     * quantized-eye jitter!  Inject on odd60 when:
     *   - State 1/2 (up_miss_active != 0: tree occlusion!) -> full 60 fps;
     *   - Cold start (up_native_streak == 0)               -> full 60 fps;
     *   - Fast coherent whip-pan (2-frame streak, >=6 px)  -> Head+Face ONLY! */
    {
        int32_t avx = live->up_vel_vx < 0 ? -live->up_vel_vx : live->up_vel_vx;
        int32_t avy = live->up_vel_vy < 0 ? -live->up_vel_vy : live->up_vel_vy;
        if ((live->up_vel_sx >= 2u || live->up_vel_sy >= 2u) &&
            (avx + avy) >= 96) {
            fast_pan = 1u;
        }
        if (ipu_sched == 0u && live->up_miss_active == 0u &&
            live->up_native_streak != 0u) {
            if (fast_pan == 0u) {
                u73->up_odd60_yield++;
                return;
            }
            odd60_head_only = 1u;
        }
        live->up_lock_x = (uint16_t)sel.hx;
        live->up_lock_y = (uint16_t)sel.hy;
        live->up_lock_w = (uint16_t)sel.hw;
        live->up_lock_h = (uint16_t)sel.hh;
        live->up_lock_valid = 1u;
        live->up_lock_cv = now_cv;
        live->up_lone_x = (uint16_t)sel.hx;
        live->up_lone_y = (uint16_t)sel.hy;
        live->up_lone_cv = now_cv;
        if (sel.tier <= 3u) live->up_lone_streak = 2u;
        /* PDAF-safe clamped upstream motion lead (2-frame coherent, <= hw/2). */
        if ((live->up_vel_sx >= 2u || live->up_vel_sy >= 2u) &&
            (avx + avy) >= 48) {
            int32_t lx = ((int32_t)live->up_vel_vx * 5) >> 8;
            int32_t ly = ((int32_t)live->up_vel_vy * 5) >> 8;
            int32_t ml_x = (int32_t)np2k_clamp32(sel.hw >> 1, 4u, 10u);
            int32_t ml_y = (int32_t)np2k_clamp32(sel.hh >> 1, 4u, 8u);
            lx = np2k_clamp_s32(lx, -ml_x, ml_x);
            ly = np2k_clamp_s32(ly, -ml_y, ml_y);
            if (lx != 0 || ly != 0) {
                sel.hx = (uint32_t)np2k_clamp_s32((int32_t)sel.hx + lx, 0, 383);
                sel.hy = (uint32_t)np2k_clamp_s32((int32_t)sel.hy + ly, 0, 255);
                if (sel.has_le != 0u) {
                    sel.lex = (uint32_t)np2k_clamp_s32((int32_t)sel.lex + lx, 0, 383);
                    sel.ley = (uint32_t)np2k_clamp_s32((int32_t)sel.ley + ly, 0, 255);
                }
                if (sel.has_re != 0u) {
                    sel.rex = (uint32_t)np2k_clamp_s32((int32_t)sel.rex + lx, 0, 383);
                    sel.rey = (uint32_t)np2k_clamp_s32((int32_t)sel.rey + ly, 0, 255);
                }
                if (sel.has_body != 0u) {
                    sel.bx = (uint32_t)np2k_clamp_s32((int32_t)sel.bx + lx, 0, 383);
                    sel.by = (uint32_t)np2k_clamp_s32((int32_t)sel.by + ly, 0, 255);
                }
                u73->up_vel_leads++;
            }
        }
    }

    /* Derive Body box from matching shoulders if not already computed. */
    if (sel.has_body == 0u && cnt1 == 0u) {
        uint32_t ls = 0u, rs = 0u, lx = 0u, ly = 0u, rx2 = 0u, ry2 = 0u;
        for (i = 0u; i < n; i++) {
            if (np2k_dist(lb[i][0], lb[i][1], sel.hx, sel.hy) > 140u) continue;
            if (lb[i][5] == 5u && lb[i][4] >= 240u && lb[i][4] > ls) {
                ls = lb[i][4]; lx = lb[i][0]; ly = lb[i][1];
            } else if (lb[i][5] == 6u && lb[i][4] >= 240u && lb[i][4] > rs) {
                rs = lb[i][4]; rx2 = lb[i][0]; ry2 = lb[i][1];
            }
        }
        if (ls != 0u && rs != 0u) {
            uint32_t spx = np2k_absdiff(lx, rx2);
            sel.bx = (lx + rx2) >> 1;
            sel.by = ((ly + ry2) >> 1) + (spx >> 1);
            sel.bw = np2k_clamp32(np2k_max32(spx * 2u, sel.hw * 2u), 36u, 200u);
            sel.bh = sel.bw;
            sel.has_body = 1u;
        } else {
            sel.bx = sel.hx; sel.by = sel.hy + sel.hh;
            sel.bw = np2k_clamp32(sel.hw * 2u, 36u, 200u);
            sel.bh = np2k_clamp32(sel.hh * 2u, 36u, 200u);
            sel.has_body = 1u;
        }
    }

    /* Write Nikon native buckets: Face(0), Head(2), Body(1). */
    if (sel.has_face != 0u) {
        wrote |= (uint32_t)np2k_bkt_append(
            buckets_va, 0u, 1u, (int32_t)sel.hx, (int32_t)sel.hy,
            (int32_t)sel.hw, (int32_t)sel.hh, off_x, off_y, scale,
            (int32_t)raw_w, (int32_t)raw_h,
            (sel.tier == 1u) ? 920u : ((sel.tier == 2u) ? 900u : 880u),
            0u);
    }
    wrote |= (uint32_t)np2k_bkt_append(
        buckets_va, 2u, 2u, (int32_t)sel.hx, (int32_t)sel.hy,
        (int32_t)sel.hw, (int32_t)sel.hh, off_x, off_y, scale,
        (int32_t)raw_w, (int32_t)raw_h,
        (sel.tier <= 2u) ? 920u : 900u, 0u);
    if (cnt1 == 0u && sel.has_body != 0u) {
        wrote |= (uint32_t)np2k_bkt_append(
            buckets_va, 1u, 0u, (int32_t)sel.bx, (int32_t)sel.by,
            (int32_t)sel.bw, (int32_t)sel.bh, off_x, off_y, scale,
            (int32_t)raw_w, (int32_t)raw_h, 940u, 0u);
    }

    /* Eyes (Buckets 4/5): ONLY in Tier 1, NOT in odd60_head_only whip-pan,
     * ONLY when Stage 2 0x40FE7128 cannot overwrite them, and NEVER when the
     * validated BKT-B2 bucket pointer disagrees with our base. */
    eyes_safe = (ipu_sched == 0u || (done0 != 0u && cnt0 == 0u) ||
                 done4 != 0u) ? 1u : 0u;
    if (sel.tier == 1u && odd60_head_only == 0u && eyes_safe != 0u &&
        bkt_eye_block == 0 && cnt4 == 0u && cnt5 == 0u) {
        if (sel.has_le != 0u) {
            wrote_eye |= (uint32_t)np2k_bkt_append(
                buckets_va, 4u, 0u, (int32_t)sel.lex, (int32_t)sel.ley, 0, 0,
                off_x, off_y, scale, (int32_t)raw_w, (int32_t)raw_h, 920u, 1u);
        }
        if (sel.has_re != 0u) {
            wrote_eye |= (uint32_t)np2k_bkt_append(
                buckets_va, 5u, 1u, (int32_t)sel.rex, (int32_t)sel.rey, 0, 0,
                off_x, off_y, scale, (int32_t)raw_w, (int32_t)raw_h, 920u, 1u);
        }
    }

    if (wrote == 0u && wrote_eye == 0u) return;
    live->up_last_ok_cv = now_cv;

    /* Clean Nikon 0x40FE9E10 handoff: clear skip_flags (+0x2730/+0x2734) and
     * arm done_flags (+0x26D0/+0x26D4) so 0x40FEEDF4 ALWAYS consumes them! */
    if (skip0 != 0u) {
        np2k_inc_pack(&u73->up_diag_pack, 0u);
        (void)np2k_st8(frame_ctx + 0x2730ull, 0u);
    }
    if (ipu_sched == 0u || done0 == 0u) {
        (void)np2k_st8(frame_ctx + 0x26D0ull, 1u);
    }
    if (wrote_eye != 0u) {
        if (skip4 != 0u) (void)np2k_st8(frame_ctx + 0x2734ull, 0u);
        if (done4 == 0u) {
            (void)np2k_st16(frame_ctx + 0x2780ull, 0u);
            (void)np2k_st32(frame_ctx + 0x2784ull, 0u);
            (void)np2k_st16(frame_ctx + 0x2788ull, 1u);
            (void)np2k_st8(frame_ctx + 0x26D4ull, 1u);
        }
    }

    up->up_inject_total++;
    if (ipu_sched == 0u) up->up_inject_odd60++;
    else if (cnt1 != 0u) up->up_inject_promote++;
    else up->up_inject_miss++;
    if (sel.tier == 1u) np2k_inc_pack(&up->up_tier_pack, 0u);
    else if (sel.tier == 2u) np2k_inc_pack(&up->up_tier_pack, 8u);
    else np2k_inc_pack(&up->up_tier_pack, 16u);
    if (wrote_eye != 0u) np2k_inc_pack(&up->up_tier_pack, 24u);
    if (sel.is_ext != 0u) u73->up_tree_ext_hits++;
}

/* ------------------------------------------------------------------ */
/* Shared H2 (0x1F People) / H3 (0x20 Bird) capture + UI suppression  */
/* ------------------------------------------------------------------ */
__attribute__((noinline))
static void np2k_capture_common(uint32_t which, uint64_t h2_arg)
{
    z8p_control_t *c = z8p_get_control();
    z8p_np2k_dual_t *d;
    z8p_np2k_live_t *live;
    z8p_np2k_ipu_probe_t *ip;
    uint64_t np2k = Z8P_NP2K_CTX_VA;
    uint64_t desc = 0ull, boxes = 0ull;
    uint32_t is_np2k = 0u, n = 0u, i, nz = 0u, now, latch, lpub = 0u;
    uint16_t raw_n = 0u;
    uint16_t lb[Z8P_NP2K_MAX_BOXES][6];
    uint8_t b12[12], b16[16];
    uint32_t is_off = (which == 1u) ? Z8P_NP2K_IS_NP2K_1F_OFF
                                    : Z8P_NP2K_IS_NP2K_20_OFF;
    uint32_t out_off = (which == 1u) ? Z8P_NP2K_OUT_1F_OFF
                                     : Z8P_NP2K_OUT_20_OFF;
    volatile uint32_t *last_h_cv, *min_all, *max_seen, *last_cnt, *last_cv, *min_dt;
    volatile uint32_t *hits_p, *nz_p;
    uint64_t *desc_p;
    uint8_t (*dst_boxes)[16];

    if (c == 0) return;
    d = &c->np2k_dual;
    live = np2k_live_ready();
    ip = z8p_np2k_ipu_probe();
    /* 05.14: stock IPU completions (is_np2k == 0) must pass untouched, so the
     * NP2K check comes before any skip[] write. */
    if (np2k_ld32(np2k + is_off, &is_np2k) == 0) return;
    if (is_np2k != 1u) {
        if (is_np2k == 0u && ip != 0) {
            if (which == 1u) {
                ip->h2_ipu_pass++;
                ip->h2_ipu_mode_mask |= (1u << (d->mode_2c94 & 15u));
            } else {
                ip->h3_ipu_pass++;
                ip->h3_ipu_mode_mask |= (1u << (d->mode_2c94 & 15u));
            }
        }
        return;
    }
    /* 04.79.00 clean-merge-af: stop the 0x40FEEDF4 Animal-merger poisoning.
     * On every 0x1F H2 completion (even lpub == 0 or done0 == 0), set
     * skip[2] = 1 at frame_ctx + 0x2732 so Nikon's 0x40FE9E10 immediately
     * writes valid[2] = 0 and 0x40FEEDF4 skips the bogus Animal merger. */
    if (which == 1u && h2_arg >= 0x29A8ull) {
        uint64_t fctx = h2_arg - 0x29A8ull;
        if (fctx == d->h1_last_ctx &&
            np2k_ram_ok(fctx, 0x2A00u) != 0) {
            if (np2k_st8(fctx + 0x2732ull, 1u) != 0 && ip != 0)
                ip->h2_np2k_skip++;
        }
    } else if (which == 2u && h2_arg >= 0x29F8ull) {
        /* 04.82.00 bird-clean-merge: mirror the 04.79 People H2 fix for the
         * 0x20 Bird H3 completion.  Set skip[3] = 1 at frame_ctx + 0x2733 so
         * Nikon's 0x40FE9E10 forces valid[3] = 0 and 0x40FEFF24 skips the two
         * Vehicle-bucket memset + full Vehicle association passes. */
        uint64_t fctx = h2_arg - 0x29F8ull;
        if (fctx == d->h1_last_ctx &&
            np2k_ram_ok(fctx, 0x2A00u) != 0) {
            if (np2k_st8(fctx + 0x2733ull, 1u) != 0 && ip != 0)
                ip->h3_np2k_skip++;
        }
    }
    if (which == 1u) {
        hits_p = &d->h2_hits; nz_p = &d->h2_nonzero_hits;
        last_h_cv = &d->last_h2_cv_lo; min_all = &d->min_dt_1f_all;
        desc_p = &d->desc_1f; max_seen = &d->max_1f_seen;
        last_cnt = &d->last_1f_count; last_cv = &d->last_1f_cv_lo;
        min_dt = &d->min_dt_1f; dst_boxes = d->last_1f_boxes;
    } else {
        hits_p = &d->h3_hits; nz_p = &d->h3_nonzero_hits;
        last_h_cv = &d->last_h3_cv_lo; min_all = &d->min_dt_20_all;
        desc_p = &d->desc_20; max_seen = &d->max_20_seen;
        last_cnt = &d->last_20_count; last_cv = &d->last_20_cv_lo;
        min_dt = &d->min_dt_20; dst_boxes = d->last_20_boxes;
    }
    now = (uint32_t)z8p_np2k_ticks();
    if (which == 1u && live != 0 && live->h1_start_cv_lo != 0u &&
        live->h1_start_was_1f != 0u) {
        uint32_t dt = now - live->h1_start_cv_lo;
        if (dt > 0u && (uint64_t)dt < np2k_ms_ticks(c, 1000u)) {
            if (live->f1_dt_min == 0u || dt < live->f1_dt_min)
                live->f1_dt_min = dt;
            if (dt > live->f1_dt_max) live->f1_dt_max = dt;
            live->f1_dt_last = dt;
        }
    }
    (*hits_p)++;
    if (*last_h_cv != 0u) {
        uint32_t dt = now - *last_h_cv;
        if (dt != 0u) {
            if (*min_all == 0u || dt < *min_all) *min_all = dt;
            d->diag_flags |= (which == 1u) ? Z8P_NP2K_DIAG_H2_CADENCE
                                           : Z8P_NP2K_DIAG_H3_CADENCE;
        }
    }
    *last_h_cv = now;
    if (np2k_ld64(np2k + out_off, &desc) == 0 ||
        np2k_ram_ok(desc, 0x10u) == 0) return;
    *desc_p = desc;
    np2k_dmb();
    if (np2k_ld16(desc, &raw_n) == 0 ||
        np2k_ld64(desc + 8u, &boxes) == 0) return;
    n = (uint32_t)raw_n;
    if (n > Z8P_NP2K_MAX_BOXES) n = Z8P_NP2K_MAX_BOXES;
    if (n > *max_seen) *max_seen = n;

    np2k_memzero(lb, (uint32_t)sizeof(lb));
    if (n != 0u && np2k_ram_ok2(boxes, 12u * n) != 0) {
        lpub = n;
        latch = (n >= *last_cnt) ? 1u : 0u;
        for (i = 0u; i < n; i++) {
            if (np2k_cp2(b12, boxes + 12ull * i, 12u) == 0) {
                lb[i][0] = 0u;
                continue;
            }
            nz |= np2k_unpack_box12(b16, b12);
            np2k_stat(d, b16, which);
            np2k_live_box(lb[i], b16);
            if (latch != 0u) np2k_memcpy(dst_boxes[i], b16, 16u);
        }
        if (latch != 0u) {
            if (n < Z8P_NP2K_MAX_BOXES) {
                np2k_memzero(dst_boxes[n], 16u * (Z8P_NP2K_MAX_BOXES - n));
            }
            *last_cnt = n;
        }
        if (nz != 0u) {
            (*nz_p)++;
            d->diag_flags |= (which == 1u) ? Z8P_NP2K_DIAG_1F_SEEN
                                           : Z8P_NP2K_DIAG_20_SEEN;
            if (*last_cv != 0u) {
                uint32_t dt = now - *last_cv;
                if (dt != 0u && (*min_dt == 0u || dt < *min_dt)) *min_dt = dt;
            }
            *last_cv = now;
        }
    }
    np2k_live_publish(which, z8p_read_cv(), lpub, lb);
    /* 04.76 SP74: one-shot read-only Stage-2 / raw CDNN INT16 tensor probe.
     * The CEVA DSP rewrites *(u64*)(desc+0x18), so the validated 0xD0-byte
     * copy is only the fallback.  The real CDNN feature maps live in the
     * 0x78AC0-byte block at desc-0x40: Buffer 1 at +0x260..+0x78C0 and
     * Buffer 2 at +0x78C0 (30xint16 NCHW + 26xint16 NHWC at the winning
     * 24-cell / 12-cell grid position). */
    if (which == 1u && lpub != 0u && live != 0 &&
        (live->sp74_flags & 2u) == 0u && np2k_ram_ok(desc, 0x20u) != 0) {
        uint64_t block_va = desc - 0x40ull;
        uint64_t ptr_438 = 0ull, ptr_d08 = 0ull, ptr_d18 = 0ull, buf2_va = 0ull;
        uint32_t best = 0u, best_sc = 0u, have_eye = 0u, k;
        for (k = 0u; k < lpub; k++) {
            if (lb[k][5] <= 1u && (have_eye == 0u || lb[k][4] >= best_sc)) {
                best_sc = lb[k][4];
                best = k;
                have_eye = 1u;
            }
        }
        if (have_eye == 0u) {
            for (k = 0u; k < lpub; k++) {
                if (lb[k][4] >= best_sc) { best_sc = lb[k][4]; best = k; }
            }
        }
        for (k = 0u; k < 6u; k++) live->sp74_box[k] = lb[best][k];
        (void)np2k_ld64(Z8P_NP2K_CTX_VA + 0x438ull, &ptr_438);
        (void)np2k_ld64(desc + 0x08ull, &ptr_d08);
        (void)np2k_ld64(desc + 0x18ull, &ptr_d18);
        if (np2k_ram_ok(block_va, 0x78AC0u) != 0 &&
            np2k_block_mapped(block_va) != 0) {
            uint32_t cell24 = ((uint32_t)(lb[best][1] >> 4) * 24u) +
                              (uint32_t)(lb[best][0] >> 4);
            uint32_t cell12 = ((uint32_t)(lb[best][1] >> 5) * 12u) +
                              (uint32_t)(lb[best][0] >> 5);
            uint32_t off, off2, nz1_q = 0u, nz2_q = 0xFFFFu, ch;
            if (cell24 >= 384u) cell24 = 383u;
            if (cell12 >= 96u) cell12 = 95u;
            live->sp74_buf2_va = block_va;
            np2k_memzero(live->sp74_buf2, 208u);
            np2k_set32(live->sp74_buf2 + 0x00u, (uint32_t)ptr_438);
            np2k_set32(live->sp74_buf2 + 0x04u, (uint32_t)(ptr_438 >> 32));
            np2k_set32(live->sp74_buf2 + 0x08u, (uint32_t)ptr_d08);
            np2k_set32(live->sp74_buf2 + 0x0Cu, (uint32_t)(ptr_d08 >> 32));
            np2k_set32(live->sp74_buf2 + 0x10u, (uint32_t)ptr_d18);
            np2k_set32(live->sp74_buf2 + 0x14u, (uint32_t)(ptr_d18 >> 32));
            np2k_set16(live->sp74_buf2 + 0x18u, cell24);
            np2k_set16(live->sp74_buf2 + 0x1Au, cell12);
            for (off = 0x260u; off < 0x78C0u; off += 16u) {
                uint64_t w0 = 0ull, w1 = 0ull;
                if (np2k_ld64(block_va + off, &w0) != 0 &&
                    np2k_ld64(block_va + off + 8u, &w1) != 0 &&
                    (w0 | w1) != 0ull) {
                    nz1_q = (uint16_t)(off >> 4);
                    (void)np2k_cp2(live->sp74_buf2 + 32u, block_va + off, 64u);
                    break;
                }
            }
            for (off2 = 0u; off2 < 0x10000u; off2 += 16u) {
                uint64_t w0 = 0ull, w1 = 0ull;
                uint64_t b2 = block_va + 0x78C0ull + (uint64_t)off2;
                if (np2k_ld64(b2, &w0) != 0 &&
                    np2k_ld64(b2 + 8u, &w1) != 0 && (w0 | w1) != 0ull) {
                    nz2_q = (uint16_t)(off2 >> 4);
                    break;
                }
            }
            np2k_set16(live->sp74_buf2 + 0x1Cu, nz1_q);
            np2k_set16(live->sp74_buf2 + 0x1Eu, nz2_q);
            for (ch = 0u; ch < 30u; ch++) {
                (void)np2k_cp2(live->sp74_buf2 + 96u + 2u * ch,
                               block_va + 0x78C0ull + (uint64_t)ch * 768ull +
                               (uint64_t)cell24 * 2ull, 2u);
            }
            (void)np2k_cp2(live->sp74_buf2 + 156u,
                           block_va + 0x78C0ull + (uint64_t)cell24 * 60ull, 52u);
            live->sp74_flags |= 3u;
            if (ptr_438 == block_va) live->sp74_flags |= 16u;
        } else if (np2k_ld64(desc + 0x18ull, &buf2_va) != 0 &&
                   np2k_ram_ok(buf2_va, 0xD0u) != 0 &&
                   np2k_cp2(live->sp74_buf2, buf2_va, 0xD0u) != 0) {
            /* Small host-mock arena / unreadable block: keep the proven
             * 04.74 *(u64*)(desc+0x18) 0xD0-byte snapshot fallback. */
            live->sp74_buf2_va = buf2_va;
            live->sp74_flags |= 3u;
        }
    }
    if (which == 1u && h2_arg != 0ull && lpub != 0u) {
        np2k_upstream_people_inject(c, d, h2_arg, lpub, lb);
    }
    (void)np2k_st16(desc, 0u);
}

void z8p_h2_people_capture(uint64_t h2_arg) { np2k_capture_common(1u, h2_arg); }
void z8p_h3_bird_capture(uint64_t h3_arg)   { np2k_capture_common(2u, h3_arg); }

/* ------------------------------------------------------------------ */
/* H1 @ 0x40FEBA20: native bitmask injector (zero Nikon calls!)        */
/* ------------------------------------------------------------------ */
static z8p_np2k_live_t *np2k_live_ready(void);
static int np2k_fresh(const z8p_control_t *c, uint64_t cv, uint32_t ms);

void z8p_h1_safe_launch(uint64_t ctx, uint64_t x21)
{
    z8p_control_t *c = z8p_get_control();
    z8p_np2k_dual_t *d;
    z8p_np2k_live_t *live;
    uint64_t frame = 0ull, cfg = 0ull, np2k = Z8P_NP2K_CTX_VA, ptr0 = 0ull;
    uint32_t mode = 0u, mask = 0u, w = 0u, h = 0u;
    uint32_t smode = 0u, pack = 0u;
    uint8_t pend = 0u, booted = 0u;

    if (c == 0) return;
    d = &c->np2k_dual;
    d->h1_hits++;
    live = np2k_live_ready();
    if (live != 0) {
        live->h1_start_cv_lo = 0u;
        live->h1_start_was_1f = 0u;
        /* 04.81: a previous frame's deferred 0x1F skeleton must NEVER leak
         * across frames; every new H1 launch clears the pending relay. */
        live->up_pend_fctx = 0ull;
        live->up_pend_n = 0u;
    }

    /* 04.68 REAL-Z8 FIX H1: record the entry context immediately and take
     * the side-band snapshots BEFORE any early return on ctx/frame/cfg.
     * The C 4.66 camera dump showed H1 hits=533 but mode=0/ptr0=0/launch=0
     * simply because the old aperture check bailed out silently. */
    d->h1_last_ctx = ctx;
    d->diag_flags |= Z8P_NP2K_DIAG_CTX_SEEN;

    (void)np2k_ld64(np2k, &ptr0);
    d->np2k_ptr0 = ptr0;
    if (np2k_ram_ok(x21, 0x1D54u) != 0) {
        /* Verified 0x40FEB810 & 0x40FEBC24: both live off x21. */
        if (np2k_ld8(x21 + Z8P_NP2K_PEND_1D_OFF, &pend) != 0) {
            d->init_flag_1d50 = pend;
        }
        if (np2k_ld8(x21 + Z8P_NP2K_BOOT_FLAG_OFF, &booted) != 0) {
            d->np2k_0x1d_loaded = booted;
        }
        if (booted != 0u && d->h1_cmd1d_calls == 0u) d->h1_cmd1d_calls = 1u;
    }
    np2k_stream_wh(&w, &h);
    d->stream_w = w;
    d->stream_h = h;

    /* Guard bit0..6: unified fail exit saves ~120 B. */
    {
        uint32_t fail = 0u, launch = 0u, next_mask = mask;

        if (np2k_ram_ok(ctx, 0x60u) == 0) { fail = Z8P_NP2K_H1_FAIL_CTX; goto h1_fail; }
        if (np2k_ram_ok(x21, 0x1D54u) == 0) { fail = Z8P_NP2K_H1_FAIL_X21; goto h1_fail; }
        if (np2k_ld64(ctx + 0x58u, &frame) == 0 ||
            np2k_ram_ok(frame, 0x9E8u) == 0) {
            d->h1_last_frame = frame;
            fail = Z8P_NP2K_H1_FAIL_FRAME;
            goto h1_fail;
        }
        d->h1_last_frame = frame;
        d->diag_flags |= Z8P_NP2K_DIAG_FRAME_SEEN;
        if (np2k_ld64(frame + 0x9E0ull, &cfg) == 0 ||
            np2k_ram_ok(cfg, 0x2C98u) == 0) {
            d->h1_last_cfg = cfg;
            fail = Z8P_NP2K_H1_FAIL_CFG;
            goto h1_fail;
        }
        d->h1_last_cfg = cfg;
        d->diag_flags |= Z8P_NP2K_DIAG_CFG_SEEN;
        if (np2k_ld32(cfg + 0x2C94u, &mode) == 0 ||
            np2k_ld32(ctx + 0x28u, &mask) == 0) {
            fail = Z8P_NP2K_H1_FAIL_MODE;
            goto h1_fail;
        }
        d->mode_2c94 = mode;
        d->mode_seen_mask |= (1u << (mode & 15u));
        d->ctx_mask = mask;
        if (c->r16.lv_on == 0u) { fail = Z8P_NP2K_H1_FAIL_LV_OFF; goto h1_fail; }
        if (np2k_ram_ok(ptr0, 4u) == 0) { fail = Z8P_NP2K_H1_FAIL_PTR0_BAD; goto h1_fail; }

        /* 04.71 read-only H20/LiveView shooting mode ID + scheduler cadence
         * telemetry: *(u32*)(*(u64*)(ctx+16)+4) and x21+0x218..0x224. */
        if (live != 0) {
            uint64_t mptr = 0ull;
            uint32_t sa = 0u, sb = 0u, sc = 0u;
            uint8_t ss = 0u;
            if (np2k_ld64(ctx + 0x10u, &mptr) != 0 &&
                np2k_ram_ok(mptr, 8u) != 0 &&
                np2k_ld32(mptr + 4u, &smode) != 0) {
                live->hz60.shoot_mode_last = smode;
                if (smode >= 0x200u && smode < 0x220u) {
                    live->hz60.shoot_mode_mask |= (1u << (smode - 0x200u));
                }
            }
            (void)np2k_ld32(x21 + 0x218u, &sa);
            (void)np2k_ld32(x21 + 0x21Cu, &sb);
            (void)np2k_ld32(x21 + 0x220u, &sc);
            (void)np2k_ld8(x21 + 0x224u, &ss);
            pack = (sa & 0xFFu) | ((sb & 0xFFu) << 8) |
                   ((sc & 0xFFu) << 16) | ((uint32_t)ss << 24);
            if (smode != 0x200u ||
                (live->hz60.sched_cfg_last != 0u &&
                 pack != live->hz60.sched_cfg_last)) {
                live->hz60.sched_cfg_alt = pack;
            }
            live->hz60.sched_cfg_last = pack;
        }

        if (live != 0) {
            uint8_t d2_act = 0u;
            if (mode == 2u) live->h1_mask_or |= mask;
            if (np2k_ld8(0xA03757280ull + 0x44ull, &d2_act) != 0 &&
                d2_act != 0u) {
                live->h1_d2_on_hits++;
                if ((mask & 0x80u) != 0u) live->h1_d2_mask80_hits++;
            }
        }
        {
            z8p_np2k_ipu_probe_t *ip = z8p_np2k_ipu_probe();
            if (ip != 0) {
                if ((mask & 0x10u) != 0u) {
                    ip->h1_stock_1f_hits++;
                    ip->h1_stock_np2k_mask |= (1u << (mode & 15u));
                }
                if ((mask & 0x04u) != 0u) {
                    ip->h1_stock_20_hits++;
                    ip->h1_stock_np2k_mask |= (1u << (mode & 15u));
                }
            }
        }
        next_mask = mask;
        if (live != 0) live->up_s2_skipped_flag = 0u;
        if ((mask & 0x80u) != 0u) {
            /* 04.76: IPU-760 120 Hz correlation tracker (bit 7) must stay
             * 100% stock.  Attaching 0x10 stalls 0x40FEA0D4 4x! */
            if (live != 0) {
                live->ipu760_last_cv = z8p_read_cv();
                live->sp74_h1_vsync_saves++;
            }
        } else if (mode == 5u) {
            if ((mask & 0x1Cu) == 0u) { next_mask = mask | 0x04u; launch = 2u; }
        } else if (mode == 2u) {
            if ((mask & 0x02u) != 0u && (mask & 0x34u) == 0u) {
                /* 04.78 people-clean-af: ALWAYS launch 0x1F continuously in
                 * People mode, including H20 full-press.  C 4.77 #2 proved
                 * 0x1F + Stage 2 runs at 16.68 ms (59.95 fps); the old open
                 * view suppression dropped the skeleton exactly when the
                 * perched-bird hooks were active.  Keep the continuous
                 * skeleton active for half-head behind-tree occlusion.
                 *
                 * 04.80 h20-pressure-guard: closed-loop silicon DDR-pressure
                 * pacing.  Only a real measured Stage-1 latency (H1 -> Hook
                 * #13) above 11.0 ms arms a pure-stock 0x703 relief frame,
                 * strictly alternating 1-on/1-off so the 0x1F skeleton stays
                 * continuously hot.  Behind-tree occlusion (native_case1_cv
                 * == 0 or stale > 60 ms) never skips.  Zero shoot_mode
                 * guessing, zero division. */
                uint64_t hp_thr = np2k_ms_ticks(c, 11u);
                uint32_t pressure_hi =
                    (live != 0 && live->s1_dt_cv != 0ull &&
                     np2k_fresh(c, live->s1_dt_cv, 200u) != 0 &&
                     (uint64_t)live->s1_dt_last > hp_thr) ? 1u : 0u;
                uint32_t native_ok =
                    (live != 0 && live->native_case1_cv != 0ull &&
                     np2k_fresh(c, live->native_case1_cv, 60u) != 0) ? 1u : 0u;
                if (pressure_hi != 0u && native_ok != 0u &&
                    live->h1_hp_skip_next != 0u) {
                    /* Pure-stock relief frame: ctx_mask 0x703 stays intact.
                     * Strict 1-on/1-off: clear the arm so the very next
                     * frame ALWAYS launches 0x1F. */
                    live->h1_hp_skip_next = 0u;
                    live->h1_hp_skips++;
                    live->h1_start_cv_lo =
                        ((uint32_t)z8p_np2k_ticks()) | 1u;
                    live->h1_start_was_1f = 0u;
                } else {
                    next_mask = mask | 0x10u;
                    launch = 1u;
                    if (live != 0) {
                        live->h1_hp_skip_next =
                            (pressure_hi != 0u && native_ok != 0u) ? 1u : 0u;
                        live->h1_start_cv_lo =
                            ((uint32_t)z8p_np2k_ticks()) | 1u;
                        live->h1_start_was_1f = 1u;
                    }
                }
            }
        } else if (mode == 1u && (mask & 0x14u) == 0u) {
            if ((d->h1_hits & 1u) == 0u && (mask & 0x02u) != 0u &&
                (mask & 0x34u) == 0u) {
                next_mask = mask | 0x10u; launch = 1u;
            } else if ((mask & 0x1Cu) == 0u) {
                next_mask = mask | 0x04u; launch = 2u;
            }
        }
        if (launch != 0u) {
            (void)np2k_st32(ctx + 0x28u, next_mask);
            d->ctx_mask = next_mask;
            if (launch == 1u) d->h1_launch_1f++;
            else d->h1_launch_20++;
        }
        /* The H1 launch tick (h1_start_cv_lo | 1u sentinel + h1_start_was_1f)
         * is stamped where the 0x1F / pure-stock relief frame is chosen so a
         * relief frame is never overwritten back to the "not sampled" state. */
        return;

    h1_fail:
        d->h1_fail_mask |= fail;
        d->diag_flags |= Z8P_NP2K_DIAG_H1_FAILED;
        return;
    }
}

/* 04.79.00 Hook #13 @ 0x40FEA1E0: native Stage-2 is NEVER skipped in People
 * mode.  C 4.78 proved Hook #13 replaced sub-pixel Stage 2 eyes with quantized
 * 0x1F eyes 24 times (UPIN promote = 22).  The hook still refreshes
 * native_case1_cv from the IPU-700 cnt0/cnt2 read and records the Stage-1
 * hardware latency (H1 launch -> Hook #13) for H20D profiling. */
uint32_t z8p_s2_should_skip(uint64_t frame_ctx)
{
    z8p_control_t *c = z8p_get_control();
    z8p_np2k_live_t *live;
    uint32_t cnt0 = 0u, cnt2 = 0u;

    if (c == 0) return 0u;
    if (c->r16.lv_on == 0u) return 0u;
    /* People mode ONLY (mode==2): Bird/Animal never skip. */
    if (c->np2k_dual.mode_2c94 != 2u) return 0u;
    live = np2k_live_ready();
    if (live == 0) return 0u;
    live->hz60.h1_ppl_60hz_elig++;
    if (live->h1_start_cv_lo != 0u) {
        uint32_t now_lo = (uint32_t)z8p_np2k_ticks();
        uint32_t dt = now_lo - live->h1_start_cv_lo;
        if (dt > 0u && (uint64_t)dt < np2k_ms_ticks(c, 1000u)) {
            if (live->h1_start_was_1f != 0u) {
                if (live->s1_dt_min == 0u || dt < live->s1_dt_min)
                    live->s1_dt_min = dt;
                if (dt > live->s1_dt_max) live->s1_dt_max = dt;
                live->s1_dt_last = dt;
                live->s1_dt_cv = z8p_read_cv();
            } else {
                /* Pure-stock 0x703 relief frame: record the stock Stage-1
                 * latency for direct A/B silicon comparison.  Never touch
                 * s1_dt_last so the steady 1-on/1-off pacing holds. */
                if (live->s1_stk_min == 0u || dt < live->s1_stk_min)
                    live->s1_stk_min = dt;
                if (dt > live->s1_stk_max) live->s1_stk_max = dt;
                live->s1_stk_last = dt;
            }
        }
    }
    if (frame_ctx != 0ull && frame_ctx == c->np2k_dual.h1_last_ctx &&
        np2k_ram_ok(frame_ctx, 0x2A00u) != 0 &&
        np2k_ld32(frame_ctx + 0x60ull + 0x140ull, &cnt0) != 0 &&
        np2k_ld32(frame_ctx + 0x60ull + 2ull * 0x148ull + 0x140ull, &cnt2) != 0) {
        /* 04.76: Hook #13 runs right after pure native IPU-700 Stage 1
         * (0x40FE6B04) and BEFORE H2/UPIN injects.  Refresh native_case1_cv on
         * a true IPU-700 Face/Head hit, and clear it immediately on a native
         * miss so H1 enters Subcase A 60Hz tree rescue on the very next frame! */
        if ((cnt0 >= 1u && cnt0 <= 10u) || (cnt2 >= 1u && cnt2 <= 10u)) {
            live->native_case1_cv = z8p_read_cv();
        } else {
            live->native_case1_cv = 0ull;
        }
    }
    /* 04.81 exact same-frame d0_0 relay: H2 ran while Stage 1 was still
     * pending (done0 == 0) and deferred the already-finished 0x1F skeleton.
     * Hook #13 runs immediately after Stage 1 sets done0 = 1 and BEFORE
     * 0x40FE6DF0 Stage 2, so relay the exact same-frame skeleton ONLY when
     * Stage 1 missed (cnt0 == 0 && cnt2 == 0).  Never skip native Stage 2. */
    if (live->up_pend_fctx != 0ull && live->up_pend_fctx == frame_ctx) {
        uint32_t pn = live->up_pend_n;
        live->up_pend_fctx = 0ull;
        live->up_pend_n = 0u;
        if (pn != 0u && pn <= Z8P_NP2K_MAX_BOXES &&
            cnt0 == 0u && cnt2 == 0u) {
            uint16_t lb_pend[Z8P_NP2K_MAX_BOXES][6];
            uint32_t before_tot = live->upin.up_inject_total;
            np2k_memcpy(lb_pend, live->boxes_1f, (uint32_t)sizeof(lb_pend));
            np2k_upstream_people_inject(c, &c->np2k_dual,
                                        frame_ctx + 0x29A8ull, pn, lb_pend);
            if (live->upin.up_inject_total != before_tot) {
                live->up_d0_relays++;
            }
        }
    }
    live->hz60.h1_ppl_60hz_bail++;
    live->up_s2_skipped_flag = 0u;
    return 0u;
}

/* ================================================================== */
/* 04.68 direct CPU0 dual-skeleton AF fusion                           */
/* Pure GPR, zero integer division, zero NEON/FP.                      */
/* ================================================================== */
typedef struct np2k_fbox {
    uint32_t x, y, w, h, score, cls;
} np2k_fbox_t;

__attribute__((noinline))
static uint32_t np2k_get16(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8);
}

__attribute__((noinline))
static uint32_t np2k_get32(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

__attribute__((noinline))
static void np2k_set16(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8);
}

__attribute__((noinline))
static void np2k_set32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8);
    p[2] = (uint8_t)(v >> 16);
    p[3] = (uint8_t)(v >> 24);
}

static uint32_t np2k_absdiff(uint32_t a, uint32_t b)
{
    return (a >= b) ? (a - b) : (b - a);
}

static uint32_t np2k_max32(uint32_t a, uint32_t b)
{
    return (a >= b) ? a : b;
}

static uint32_t np2k_clamp32(uint32_t v, uint32_t lo, uint32_t hi)
{
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

__attribute__((noinline))
static z8p_np2k_live_t *np2k_live_ready(void)
{
    z8p_np2k_live_t *live = z8p_np2k_live();

    if (live == 0) return 0;
    if (live->magic != Z8P_NP2K_LIVE_MAGIC) {
        np2k_memzero(live, (uint32_t)sizeof(*live));
        live->magic = Z8P_NP2K_LIVE_MAGIC;
    }
    return live;
}

static uint64_t np2k_ms_ticks(const z8p_control_t *c, uint32_t ms)
{
    uint64_t f = (c != 0 && c->cntfrq != 0ull) ? c->cntfrq : 62500000ull;
    return (((f * 4294967ull) + 2147483648ull) >> 32) * (uint64_t)ms;
}

static int np2k_fresh(const z8p_control_t *c, uint64_t cv, uint32_t ms)
{
    uint64_t f, fresh, skew;
    if (cv == 0ull) return 0;
    f = (c != 0 && c->cntfrq != 0ull) ? c->cntfrq : 62500000ull;
    fresh = np2k_ms_ticks(c, ms);
    /* Division-free exact f/1000 for every real cntfrq (<= 4.29 GHz):
     * the reciprocal 274877907 / 2^38 is bit-exact for all 32-bit values.
     * This keeps np2k_fresh GPR-only with zero sdiv/udiv. */
    {
        uint64_t ff = (f > 0xFFFFFFFFull) ? 62500000ull : f;
        skew = ((ff * 274877907ull) >> 38) *
               (uint64_t)Z8P_SMP_SKEW_ALLOW_MS;
    }
    return z8p_age_ok(z8p_read_cv(), cv, fresh, skew);
}

static int32_t np2k_clamp_s32(int32_t v, int32_t lo, int32_t hi)
{
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

__attribute__((noinline))
static uint32_t np2k_dist(uint32_t x1, uint32_t y1, uint32_t x2, uint32_t y2)
{
    return np2k_absdiff(x1, x2) + np2k_absdiff(y1, y2);
}

__attribute__((noinline))
static void np2k_set_xy(uint8_t *p, uint32_t x, uint32_t y)
{
    np2k_set16(p, x);
    np2k_set16(p + 2u, y);
}

static int32_t np2k_vel_1d(int32_t v, int32_t d, int32_t lim)
{
    int32_t ad = (d < 0) ? -d : d;
    if (ad < 16) v = 0;
    else if ((d > 0 && v < 0) || (d < 0 && v > 0)) v = d >> 2;
    else v = (v + d) >> 1;
    return np2k_clamp_s32(v, -lim, lim);
}

/* Pure-integer, zero-division kinematic velocity EMA + latency lead. */
__attribute__((noinline))
static void np2k_vel_step(z8p_np2k_vel_t *vel, const z8p_control_t *c,
                          uint32_t raw_x, uint32_t raw_y,
                          uint32_t *out_x, uint32_t *out_y,
                          uint32_t *lead_cnt, uint32_t *vxy_out,
                          int observe_only)
{
    uint64_t now = z8p_read_cv();
    uint64_t lo = np2k_ms_ticks(c, 8u);
    uint64_t hi = np2k_ms_ticks(c, 120u);
    int32_t vx = (int32_t)vel->vx, vy = (int32_t)vel->vy;
    int32_t lx, ly;

    *out_x = raw_x;
    *out_y = raw_y;
    if (vel->valid == 0u || now < vel->last_cv ||
        (now - vel->last_cv) > hi) {
        vel->vx = 0; vel->vy = 0;
        vel->streak_x = 0u; vel->streak_y = 0u;
        vel->last_x = (uint16_t)raw_x;
        vel->last_y = (uint16_t)raw_y;
        vel->last_cv = now;
        vel->valid = 1u;
        goto done_v;
    }
    if ((now - vel->last_cv) >= lo) {
        int32_t dx = (int32_t)raw_x - (int32_t)vel->last_x;
        int32_t dy = (int32_t)raw_y - (int32_t)vel->last_y;
        int32_t adx = (dx < 0) ? -dx : dx;
        int32_t ady = (dy < 0) ? -dy : dy;
        vel->last_x = (uint16_t)raw_x;
        vel->last_y = (uint16_t)raw_y;
        vel->last_cv = now;
        vel->valid = 1u;
        if (adx > 1600 || ady > 1100) {
            vel->vx = 0; vel->vy = 0;
            vel->streak_x = 0u; vel->streak_y = 0u;
            goto done_v;
        }
        if (adx < 24) {
            vel->streak_x = 0u;
        } else if ((dx > 0 && vx > 0) || (dx < 0 && vx < 0)) {
            if (vel->streak_x < 255u) vel->streak_x++;
        } else {
            vel->streak_x = 1u;
        }
        if (ady < 24) {
            vel->streak_y = 0u;
        } else if ((dy > 0 && vy > 0) || (dy < 0 && vy < 0)) {
            if (vel->streak_y < 255u) vel->streak_y++;
        } else {
            vel->streak_y = 1u;
        }
        vx = np2k_vel_1d(vx, dx, 360);
        vy = np2k_vel_1d(vy, dy, 240);
        vel->vx = (int16_t)vx;
        vel->vy = (int16_t)vy;
    }
    /* 04.73 PDAF-safe lead: require >= 2 consecutive same-direction frames
     * and cap gently at 0.25x (<= +-64/48 sensor px) so PDAF never falls off. */
    if (observe_only == 0 && (vel->streak_x >= 2u || vel->streak_y >= 2u)) {
        lx = (vel->streak_x >= 2u) ? np2k_clamp_s32(vx >> 2, -64, 64) : 0;
        ly = (vel->streak_y >= 2u) ? np2k_clamp_s32(vy >> 2, -48, 48) : 0;
        if (lx != 0 || ly != 0) {
            *out_x = (uint32_t)np2k_clamp_s32((int32_t)raw_x + lx, 0, 8255);
            *out_y = (uint32_t)np2k_clamp_s32((int32_t)raw_y + ly, 0, 5503);
            if (lead_cnt != 0) (*lead_cnt)++;
        }
    }
done_v:
    *vxy_out = (uint32_t)(uint16_t)vel->vx | ((uint32_t)(uint16_t)vel->vy << 16);
}

__attribute__((noinline))
static int np2k_snap_boxes_ms(const z8p_control_t *c, uint32_t which,
                              uint32_t max_ms,
                              np2k_fbox_t out[Z8P_NP2K_MAX_BOXES],
                              uint32_t *n_out)
{
    z8p_np2k_live_t *live = z8p_np2k_live();
    const uint16_t (*src)[6];
    uint32_t s1, s2, n, i;
    uint64_t cv;

    *n_out = 0u;
    if (live == 0 || live->magic != Z8P_NP2K_LIVE_MAGIC) return 0;
    s1 = (which == 1u) ? live->seq_1f : live->seq_20;
    if ((s1 & 1u) != 0u) return 0;
    np2k_dmb();
    cv = (which == 1u) ? live->cv_1f : live->cv_20;
    n = (which == 1u) ? live->n_1f : live->n_20;
    src = (which == 1u) ? live->boxes_1f : live->boxes_20;
    if (n > Z8P_NP2K_MAX_BOXES) n = Z8P_NP2K_MAX_BOXES;
    for (i = 0u; i < n; i++) {
        out[i].x = src[i][0];
        out[i].y = src[i][1];
        out[i].w = src[i][2];
        out[i].h = src[i][3];
        out[i].score = src[i][4];
        out[i].cls = src[i][5];
    }
    np2k_dmb();
    s2 = (which == 1u) ? live->seq_1f : live->seq_20;
    if (s1 != s2 || (s2 & 1u) != 0u) return 0;
    if (n != 0u && np2k_fresh(c, cv, max_ms) == 0) return 0;
    *n_out = n;
    return 1;
}

__attribute__((noinline))
static int np2k_snap_boxes(const z8p_control_t *c, uint32_t which,
                           np2k_fbox_t out[Z8P_NP2K_MAX_BOXES],
                           uint32_t *n_out)
{
    return np2k_snap_boxes_ms(c, which, 180u, out, n_out);
}

static int np2k_ppl_part(const uint8_t *rec, uint32_t slot,
                         uint32_t *cx, uint32_t *cy, uint32_t *w,
                         uint32_t *h, uint32_t *score, uint32_t *flag)
{
    const uint8_t *d;
    uint32_t fl;
    if (slot > 5u) return 0;
    d = rec + 0x24u + 0x14u * slot;
    *cx = np2k_get16(d + 0x00u);
    *cy = np2k_get16(d + 0x02u);
    *w = np2k_get16(d + 0x04u);
    *h = np2k_get16(d + 0x06u);
    if (score != 0) *score = np2k_get16(d + 0x08u);
    fl = np2k_get16(d + 0x0Au);
    if (flag != 0) *flag = fl;
    return ((fl == 0u || fl == 512u) && *w != 0u && *h != 0u) ? 1 : 0;
}

static int np2k_ppl_anchor(const uint8_t *rec, uint32_t *cx, uint32_t *cy,
                           uint32_t *w, uint32_t *h, uint32_t *score,
                           uint32_t *slot_out)
{
    static const uint8_t order[3] = {0u, 1u, 3u};
    uint32_t i;
    for (i = 0u; i < 3u; i++) {
        uint32_t sc = 0u;
        if (np2k_ppl_part(rec, order[i], cx, cy, w, h, &sc, 0) != 0) {
            if (score != 0) *score = sc;
            if (slot_out != 0) *slot_out = order[i];
            return 1;
        }
    }
    return 0;
}

static int np2k_ppl_native_eye(const uint8_t *rec, uint32_t off,
                               uint32_t *cx, uint32_t *cy, uint32_t *w,
                               uint32_t *h, uint32_t *score)
{
    uint32_t fl;
    *cx = np2k_get16(rec + off + 0x00u);
    *cy = np2k_get16(rec + off + 0x02u);
    *w = np2k_get16(rec + off + 0x04u);
    *h = np2k_get16(rec + off + 0x06u);
    *score = np2k_get16(rec + off + 0x08u);
    fl = np2k_get16(rec + off + 0x0Au);
    return ((fl == 0u || fl == 512u) && *w >= 24u && *h >= 24u) ? 1 : 0;
}

typedef struct np2k_pose {
    uint32_t tier;     /* 1=eye, 2=head/geom, 3=shoulders/body */
    uint32_t ex, ey;   /* mapped 8256x5504 target */
    uint32_t score;
    uint32_t corr;
    uint32_t hx, hy, hw, hh, has_head;
} np2k_pose_t;

static uint32_t np2k_ppl_eye_width(uint32_t aw, uint32_t aslot)
{
    uint32_t ew = (aslot == 0u) ? ((aw * 43u) >> 8) : (aw >> 3);
    return np2k_clamp32(ew, 48u, 256u);
}

__attribute__((noinline))
static void np2k_write_part(uint8_t *rec, uint32_t slot, uint32_t cx,
                            uint32_t cy, uint32_t w, uint32_t h,
                            uint32_t score, uint32_t flag)
{
    uint8_t *d = rec + 0x24u + 0x14u * slot;
    np2k_set16(d + 0x00u, cx);
    np2k_set16(d + 0x02u, cy);
    np2k_set16(d + 0x04u, w);
    np2k_set16(d + 0x06u, h);
    np2k_set16(d + 0x08u, score);
    np2k_set16(d + 0x0Au, flag);
    /* 04.73: clear trailing 2 status bytes (+0x0C..+0x0D) checked by
     * Nikon 0x40DFF488..0x40DFF608 whenever activating a part! */
    if (flag == 0u) np2k_set16(d + 0x0Cu, 0u);
    np2k_dmb();
}

static void np2k_write_p4(uint8_t *rec, uint32_t ex, uint32_t ey,
                          uint32_t ew, uint32_t score)
{
    np2k_write_part(rec, 4u, ex, ey, ew, ew, np2k_clamp32(score, 420u, 999u), 0u);
}

__attribute__((noinline))
static void np2k_reconstruct_rec(uint8_t *result, const uint8_t *saved,
                                 uint32_t cls, uint32_t score)
{
    uint8_t *rec = result + 0x10u;
    uint32_t seq = np2k_get32(result + 0x04u);
    uint32_t st0, k;
    if (saved != 0) {
        np2k_memcpy(rec, saved, 0x100u);
        /* 04.76: ALWAYS deactivate every saved part 0..4 before any new pose
         * write.  A 1.5 s old P1/P2/P3/P4 must never leak frozen ghost
         * coordinates into the reconstructed bridge record. */
        for (k = 0u; k < 5u; k++) {
            np2k_set16(rec + 0x24u + 0x14u * k + 0x0Au, 1u);
        }
        st0 = np2k_get32(rec + 0x0Cu);
        if (st0 == 3u) st0 = 1u;
    } else {
        np2k_memzero(rec, 0x100u);
        for (k = 0u; k < 5u; k++) {
            np2k_set16(rec + 0x24u + 0x14u * k + 0x0Au, 1u);
        }
        st0 = 1u;
    }
    np2k_set32(rec + 0x00u, seq);
    rec[8] = 0u;                     /* clear Nikon drop_flag            */
    np2k_set32(rec + 0x0Cu, st0);    /* preserve valid Nikon state (!=3) */
    np2k_set32(rec + 0x10u, 2u);     /* type = 2                         */
    np2k_set32(rec + 0x14u, cls);
    np2k_set32(rec + 0x18u, 1u);
    if (score != 0u) np2k_set16(rec + 0x1Cu, np2k_clamp32(score, 420u, 999u));
    /* Only rec0 is reconstructed: never falsely advertise dirty rec1/rec2! */
    result[8] = 1u;
    result[9] = 0u;
    result[10] = 0u;
    result[11] = 0u;
}

typedef struct np2k_roi {
    uint32_t has, x, y, rx, ry, ylo, yhi, yband;
    uint32_t rx2, ry2, lone_yhi;
} np2k_roi_t;

__attribute__((noinline))
static void np2k_roi_init(np2k_roi_t *r, uint32_t has, uint32_t x,
                          uint32_t y, uint32_t rx, uint32_t ry)
{
    np2k_memzero(r, (uint32_t)sizeof(*r));
    r->has = has; r->x = x; r->y = y;
    r->rx = rx; r->ry = ry; r->rx2 = rx; r->ry2 = ry;
}

__attribute__((noinline))
static void np2k_roi_vel_init(np2k_roi_t *r, const z8p_np2k_vel_t *v,
                              uint16_t cx, uint16_t cy,
                              uint32_t rx, uint32_t ry)
{
    uint32_t x = (uint32_t)np2k_clamp_s32((int32_t)cx + (int32_t)(v->vx >> 1), 0, 8255);
    uint32_t y = (uint32_t)np2k_clamp_s32((int32_t)cy + (int32_t)(v->vy >> 1), 0, 5503);
    np2k_roi_init(r, 1u, x, y, rx, ry);
}

__attribute__((noinline))
static int np2k_in_roi(const np2k_roi_t *r, uint32_t x, uint32_t y,
                       uint32_t wide)
{
    uint32_t rx, ry;
    if (r->has == 0u) return 1;
    rx = (wide != 0u) ? r->rx2 : r->rx;
    ry = (wide != 0u) ? r->ry2 : r->ry;
    if (np2k_absdiff(x, r->x) > rx) return 0;
    if (r->yband != 0u) return (y >= r->ylo && y <= r->yhi) ? 1 : 0;
    return (np2k_absdiff(y, r->y) <= ry) ? 1 : 0;
}

__attribute__((noinline))
static void np2k_write_p0(uint8_t *rec, uint32_t x, uint32_t y,
                          uint32_t w, uint32_t h, uint32_t score)
{
    np2k_write_part(rec, 0u, x, y, np2k_clamp32(w, 48u, 8255u),
                    np2k_clamp32(h, 48u, 5503u),
                    np2k_clamp32(score, 420u, 999u), 0u);
}

/* 04.71 3-tier (+tier4 lone-head) People Skeleton-Master pose solver. */
__attribute__((noinline))
static uint32_t np2k_ppl_pose_solve(const np2k_fbox_t *b, uint32_t n,
                                    const np2k_roi_t *roi, uint32_t min_eye,
                                    uint32_t req_corr, uint32_t corr_rad,
                                    np2k_pose_t *out)
{
    np2k_fbox_t bf[Z8P_NP2K_MAX_BOXES];
    uint32_t bf_n = 0u, bi;
    uint32_t i, j, best_rank = 0u;
    uint32_t lsc = 0u, lhx = 0u, lhy = 0u, lhw = 0u, lhh = 0u;

    np2k_memzero(out, (uint32_t)sizeof(*out));
    for (bi = 0u; bi < n; bi++) {
        if (np2k_ppl_part_ok(b[bi].x, b[bi].y, b[bi].score) != 0) {
            np2k_memcpy(&bf[bf_n], &b[bi], (uint32_t)sizeof(bf[0]));
            bf_n++;
        }
    }
    b = bf;
    n = bf_n;

    /* Tier 1: direct eye (cls 0/1) + anatomical corroboration. */
    for (i = 0u; i < n; i++) {
        uint32_t ex, ey, corr = 0u, rank;
        uint32_t hx = 0u, hy = 0u, hw = 0u, hh = 0u, hsc = 0u;
        if (b[i].cls > 1u || b[i].score < min_eye) continue;
        ex = z8p_np2k_map_x(b[i].x);
        ey = z8p_np2k_map_y(b[i].y);
        if (np2k_in_roi(roi, ex, ey, 0u) == 0) continue;
        for (j = 0u; j < n; j++) {
            uint32_t c2 = b[j].cls;
            if (j == i) continue;
            if (c2 > 9u) continue;
            /* 04.76: shoulders/elbows must sit anatomically below the eye. */
            if (c2 >= 5u && c2 <= 8u && b[j].y < b[i].y + 10u) continue;
            if (np2k_dist(b[j].x, b[j].y, b[i].x, b[i].y) > corr_rad) continue;
            if (c2 == 9u && b[j].score >= 205u) {
                corr = 1u;
                if (b[j].score > hsc) {
                    hsc = b[j].score;
                    hx = z8p_np2k_map_x(b[j].x); hy = z8p_np2k_map_y(b[j].y);
                    hw = z8p_np2k_map_x(b[j].w); hh = z8p_np2k_map_y(b[j].h);
                }
            } else if (b[j].score >= 205u) {
                corr = 1u;
            }
        }
        /* Case 1 runs inside Nikon's own live head/body ROI, so an
         * uncorroborated tree-peek eye is allowed from 245; Case 2 requires
         * anatomical corroboration. */
        if (corr == 0u && (req_corr != 0u || b[i].score < 245u)) continue;
        rank = b[i].score + (corr != 0u ? 60u : 0u);
        if (out->tier == 0u || rank > best_rank) {
            out->tier = 1u; out->ex = ex; out->ey = ey;
            out->score = b[i].score; out->corr = corr;
            out->has_head = (hsc != 0u) ? 1u : 0u;
            out->hx = hx; out->hy = hy; out->hw = hw; out->hh = hh;
            best_rank = rank;
        }
    }
    if (out->tier != 0u) return 1u;

    /* Tier 2: semi-occluded / profile face via head_box (>= 240) + nose/ear/
     * shoulder/elbow (>= 205).  Also tracks lone head_box (tier 4) when
     * lone_yhi != 0.  Synthesizes an estimated eye on the nose/eye line. */
    for (i = 0u; i < n; i++) {
        uint32_t hx, hy, hw, hh, corr = 0u, nx = 0u, ey_384, ex_384;
        uint32_t has_nose = 0u, has_ear = 0u, ear_y = 0u;
        if (b[i].cls != 9u || b[i].score < 240u) continue;
        hx = z8p_np2k_map_x(b[i].x);
        hy = z8p_np2k_map_y(b[i].y);
        if (np2k_in_roi(roi, hx, hy, 0u) == 0) continue;
        hw = z8p_np2k_map_x(b[i].w);
        hh = z8p_np2k_map_y(b[i].h);
        if (roi->lone_yhi != 0u && b[i].score >= 280u &&
            hy <= roi->lone_yhi && b[i].score > lsc) {
            lsc = b[i].score; lhx = hx; lhy = hy; lhw = hw; lhh = hh;
        }
        for (j = 0u; j < n; j++) {
            uint32_t c2 = b[j].cls;
            if (c2 < 2u || c2 > 8u || b[j].score < 205u) continue;
            if (np2k_dist(b[j].x, b[j].y, b[i].x, b[i].y) > 120u) continue;
            corr = 1u;
            if (c2 == 2u) { has_nose = 1u; nx = b[j].x; }
            else if (c2 == 3u || c2 == 4u) { has_ear = 1u; ear_y = b[j].y; }
        }
        if (corr == 0u) continue;
        ex_384 = (has_nose != 0u) ? ((nx + b[i].x) >> 1) : b[i].x;
        ey_384 = (has_ear != 0u) ? ear_y
               : ((b[i].y > (b[i].h >> 3)) ? (b[i].y - (b[i].h >> 3)) : b[i].y);
        if (out->tier == 0u || b[i].score > out->score) {
            out->tier = 2u;
            out->ex = z8p_np2k_map_x(ex_384);
            out->ey = z8p_np2k_map_y(ey_384);
            out->score = b[i].score; out->corr = 1u; out->has_head = 1u;
            out->hx = hx; out->hy = hy; out->hw = hw; out->hh = hh;
        }
    }

    /* Tier 2b: nose (>= 240) + ear/shoulder/elbow (>= 205 within 120 px) ->
     * synthesize a small head and an eye slightly above the nose. */
    for (i = 0u; i < n; i++) {
        uint32_t nx, ny, best = 0u, best_sc = 0u;
        if (b[i].cls != 2u || b[i].score < 240u) continue;
        nx = b[i].x; ny = b[i].y;
        for (j = 0u; j < n; j++) {
            uint32_t c2 = b[j].cls;
            if (c2 < 3u || c2 > 8u || b[j].score < 205u) continue;
            if (np2k_dist(b[j].x, b[j].y, nx, ny) > 120u) continue;
            if (b[j].score > best_sc) { best = 1u; best_sc = b[j].score; }
        }
        if (best == 0u) continue;
        if (out->tier == 0u || b[i].score > out->score) {
            uint32_t ex384 = nx;
            uint32_t ey384 = (ny > 8u) ? (ny - 6u) : ny;
            uint32_t hw = np2k_clamp32(np2k_max32(b[i].w, 16u), 16u, 96u);
            out->tier = 2u;
            out->ex = z8p_np2k_map_x(ex384);
            out->ey = z8p_np2k_map_y(ey384);
            out->score = b[i].score; out->corr = 1u; out->has_head = 1u;
            out->hx = z8p_np2k_map_x(nx); out->hy = z8p_np2k_map_y(ny);
            out->hw = hw; out->hh = hw;
        }
    }
    if (out->tier != 0u) return 2u;

    /* Tier 3: back-turned / heavy tree occlusion via both shoulders (>= 240,
     * spx >= 8) with ear-anchored head or neck-up projection. */
    {
        uint32_t ls = 0u, rs = 0u, lx = 0u, ly = 0u, rx2 = 0u, ry2 = 0u;
        for (i = 0u; i < n; i++) {
            if (b[i].cls == 5u && b[i].score >= 240u && b[i].score > ls) {
                ls = b[i].score; lx = b[i].x; ly = b[i].y;
            } else if (b[i].cls == 6u && b[i].score >= 240u && b[i].score > rs) {
                rs = b[i].score; rx2 = b[i].x; ry2 = b[i].y;
            }
        }
        if (ls != 0u && rs != 0u) {
            uint32_t spx = np2k_absdiff(lx, rx2);
            uint32_t spy = np2k_absdiff(ly, ry2);
            if (spx >= 8u && spx <= 220u && spy <= np2k_max32(spx, 48u)) {
                uint32_t mx = (lx + rx2) >> 1;
                uint32_t my = (ly + ry2) >> 1;
                uint32_t third = 0u, has_ear = 0u, ear_x = 0u, ear_y = 0u, es2 = 0u;
                for (j = 0u; j < n; j++) {
                    uint32_t c2 = b[j].cls;
                    if (b[j].score < 215u || c2 == 5u || c2 == 6u) continue;
                    if (np2k_dist(b[j].x, b[j].y, mx, my) > 96u) continue;
                    third = 1u;
                    if ((c2 == 3u || c2 == 4u) && b[j].score > es2 &&
                        np2k_dist(b[j].x, b[j].y, mx, my) <= 64u) {
                        has_ear = 1u; ear_x = b[j].x; ear_y = b[j].y; es2 = b[j].score;
                    }
                }
                if ((ls >= 255u && rs >= 255u) || third != 0u) {
                    uint32_t up = np2k_clamp32((spx * 140u) >> 8, 12u, 72u);
                    uint32_t ex = z8p_np2k_map_x((has_ear != 0u) ? ((mx + ear_x) >> 1) : mx);
                    uint32_t ey = z8p_np2k_map_y((has_ear != 0u) ? ear_y
                                                 : ((my > up) ? (my - up) : 0u));
                    if (np2k_in_roi(roi, ex, ey, 0u) != 0) {
                        uint32_t hw = np2k_clamp32(z8p_np2k_map_x(np2k_max32(spx, 24u)), 180u, 2200u);
                        out->tier = 3u; out->ex = ex; out->ey = ey;
                        out->score = (ls < rs) ? ls : rs;
                        out->corr = 1u; out->has_head = 1u;
                        out->hx = ex; out->hy = ey; out->hw = hw; out->hh = hw;
                        return 3u;
                    }
                }
            }
        }
    }
    /* Tier 3b: half-body tree occlusion mirrors UPIN.  A single shoulder
     * (>= 245) paired with an ear above/near (>= 220, <= sy+12, dist <= 72)
     * OR an elbow strictly below (>= 230, >= sy+6, dx <= 56, dist <= 96)
     * yields a mapped eye that must still fall inside the live ROI. */
    for (i = 0u; i < n; i++) {
        uint32_t cl = b[i].cls, sc = b[i].score;
        uint32_t sx = b[i].x, sy = b[i].y;
        uint32_t ear_sc = 0u, eax = 0u, eay = 0u;
        uint32_t elb_sc = 0u, elx = 0u, ely = 0u;
        uint32_t ex, ey, hsz, hw;
        if ((cl != 5u && cl != 6u) || sc < 245u) continue;
        for (j = 0u; j < n; j++) {
            uint32_t c2 = b[j].cls, s2 = b[j].score;
            if ((c2 == 3u || c2 == 4u) && s2 >= 220u &&
                b[j].y <= sy + 12u &&
                np2k_dist(b[j].x, b[j].y, sx, sy) <= 72u && s2 > ear_sc) {
                ear_sc = s2; eax = b[j].x; eay = b[j].y;
            } else if ((c2 == 7u || c2 == 8u) && s2 >= 230u &&
                       b[j].y >= sy + 6u &&
                       np2k_absdiff(b[j].x, sx) <= 56u &&
                       np2k_dist(b[j].x, b[j].y, sx, sy) <= 96u &&
                       s2 > elb_sc) {
                elb_sc = s2; elx = b[j].x; ely = b[j].y;
            }
        }
        if (ear_sc == 0u && elb_sc == 0u) continue;
        if (ear_sc != 0u) {
            ex = z8p_np2k_map_x(eax);
            ey = z8p_np2k_map_y(eay);
        } else {
            uint32_t dy = ely - sy;
            uint32_t up_dy = np2k_clamp32((dy * 179u) >> 8, 14u, 52u);
            ex = z8p_np2k_map_x((sx + elx) >> 1);
            ey = z8p_np2k_map_y((sy > up_dy) ? (sy - up_dy) : 0u);
        }
        if (np2k_in_roi(roi, ex, ey, 0u) == 0) continue;
        hsz = np2k_clamp32(np2k_max32(b[i].w, 28u), 24u, 88u);
        hw = np2k_clamp32(z8p_np2k_map_x(hsz), 180u, 2200u);
        out->tier = 3u;
        out->ex = ex; out->ey = ey;
        out->score = (sc + ((ear_sc != 0u) ? ear_sc : elb_sc)) >> 1;
        out->corr = 1u; out->has_head = 1u;
        out->hx = ex; out->hy = ey; out->hw = hw; out->hh = hw;
        return 3u;
    }
    if (lsc != 0u) {
        out->tier = 4u; out->score = lsc; out->has_head = 1u;
        out->hx = lhx; out->hy = lhy; out->hw = lhw; out->hh = lhh;
        return 4u;
    }
    return 0u;
}

/* ---- People 0x1F Skeleton-Master fusion --------------------------- */
int z8p_np2k_people_fuse(z8p_control_t *c, uint8_t *result)
{
    z8p_np2k_live_t *live;
    z8p_np2k_fuse_stats_t *st;
    z8p_np2k_skm_stats_t *sk;
    np2k_fbox_t b[Z8P_NP2K_MAX_BOXES];
    np2k_pose_t pose;
    np2k_roi_t roi;
    uint8_t *rec;
    uint32_t cls, valid, mode, n = 0u, ppl_bg_ok;
    uint32_t acx = 0u, acy = 0u, aw = 0u, ah = 0u, ascore = 0u, aslot = 0u;
    uint32_t rec_score, px, py;
    uint32_t native_cx = 0u, native_cy = 0u, nw = 0u, nh = 0u, ns = 0u;

    if (c == 0 || result == 0) return 0;
    live = np2k_live_ready();
    if (live == 0) return 0;
    st = &live->fuse;
    sk = &live->skm;
    st->ppl_calls++;

    rec = result + 0x10u;
    cls = np2k_get32(rec + 0x14u);
    valid = np2k_get32(rec + 0x18u);
    mode = np2k_get32(result);

    /* 04.76: live non-People active records (Bird/Animal/vehicle) must never
     * be hijacked by the People fusion.  04.77: in People mode, a live active
     * cls != 1 record IS Nikon's active 3D/correlation tracker lock; stamp it
     * so the same-frame b2_is_idle_bg sub-pass cannot enter Case 2. */
    if (result[8] != 0u && rec[8] == 0u && valid != 0u && cls != 1u) {
        if (c->np2k_dual.mode_2c94 == 2u) {
            live->last_case1_live_cv = z8p_read_cv();
        }
        st->ppl_reject_gate++;
        sk->ppl_rej_mode++;
        return 0;
    }

    /* Case 1: genuinely active People record (has_rec0 != 0 && drop_flag == 0).
     * 04.72 fix: when Nikon drops a subject behind a tree, 0x40DFEBE0 leaves
     * stale rec0 bytes with result[8]==0 and rec[8]==1; never treat that as live! */
    if (result[8] != 0u && rec[8] == 0u && cls == 1u && valid != 0u) {
        live->last_case1_live_cv = z8p_read_cv();
        rec_score = np2k_get16(rec + 0x1Cu);
        np2k_memcpy(live->saved_ppl_rec, rec, 0x100u);
        live->saved_ppl_cv = z8p_read_cv();
        live->saved_ppl_has_tmpl = 1u;
        live->saved_ppl_bridge_run = 0u;
        live->saved_ppl_cold_run = 0u;
        live->saved_ppl_valid = 0u;

        /* 04.74: ONLY a genuinely active P4 native eye yields (04.73 also
         * yielded on P3, which silently disabled eye synthesis behind trees
         * and during fast head motion).  A P3-only record must synthesize P4. */
        if (np2k_ppl_native_eye(rec, 0x74u, &native_cx, &native_cy,
                                &nw, &nh, &ns) != 0) {
            live->saved_ppl_valid = 1u;
            live->saved_ppl_cx = (uint16_t)native_cx;
            live->saved_ppl_cy = (uint16_t)native_cy;
            np2k_vel_step(&live->vel_ppl, c, native_cx, native_cy,
                          &px, &py, 0, &sk->last_ppl_vxy, 1);
            st->ppl_yield_native++;
            return 0;
        }

        if (np2k_ppl_anchor(rec, &acx, &acy, &aw, &ah, &ascore, &aslot) == 0) {
            st->ppl_reject_gate++; sk->ppl_rej_anchor++;
            return 0;
        }
        live->saved_ppl_valid = 1u;
        live->saved_ppl_cx = (uint16_t)acx;
        live->saved_ppl_cy = (uint16_t)acy;
        if ((aslot != 0u && aslot != 1u && aslot != 3u) ||
            np2k_max32(rec_score, ascore) < 150u) {
            st->ppl_reject_gate++; sk->ppl_rej_anchor++;
            return 0;
        }
        if (np2k_snap_boxes_ms(c, 1u, 65u, b, &n) == 0 || n == 0u) {
            st->ppl_reject_gate++; sk->ppl_rej_stale++;
            return 0;
        }
        st->ppl_fresh_1f++;

        {
            uint32_t rx, ry;
            uint32_t tier;
            if (aslot == 3u) {
                /* 04.74 P3 head-anchored ROI: generous enough that fast head
                 * motion (and a tree trunk edge) cannot escape between frames. */
                rx = np2k_max32((aw * 280u) >> 8, 960u);
                ry = np2k_max32((ah * 260u) >> 8, 840u);
            } else {
                rx = (aslot == 0u) ? ((aw * 218u) >> 8) : ((aw * 192u) >> 8);
                ry = (ah * 179u) >> 8;
            }
            np2k_roi_init(&roi, 1u, acx, acy, rx, ry);
            roi.ylo = (acy > ((ah * 282u) >> 8)) ? acy - ((ah * 282u) >> 8) : 0u;
            roi.yhi = acy + ((ah * 51u) >> 8);
            roi.yband = (aslot == 1u) ? 1u : 0u;
            roi.lone_yhi = (aslot == 1u) ? (acy + ((ah * 38u) >> 8)) : 0u;
            tier = np2k_ppl_pose_solve(b, n, &roi, 240u, 0u, 128u, &pose);
            if (tier == 1u || tier == 2u) {
                uint32_t ew;
                uint32_t es = pose.score + (pose.corr ? 60u : 0u);
                uint32_t sc_w = np2k_max32(rec_score, es);
                if (aslot == 3u) {
                    ew = (aw > 280u)
                         ? np2k_clamp32((aw * 43u) >> 8, 56u, 240u)
                         : np2k_clamp32(aw, 56u, 220u);
                } else {
                    ew = np2k_ppl_eye_width(aw, aslot);
                }
                /* 04.73: place PDAF eye cleanly at exact skeleton coordinate
                 * (observe velocity only; never fling PDAF off the face!). */
                np2k_vel_step(&live->vel_ppl, c, pose.ex, pose.ey,
                              &px, &py, 0, &sk->last_ppl_vxy, 1);
                px = pose.ex; py = pose.ey;
                /* ALWAYS synthesize P4.  Mirror to P3 only when P3 is empty:
                 * never shrink an already-valid P3 head box. */
                np2k_write_p4(rec, px, py, ew, sc_w);
                if (mode == 2u &&
                    (np2k_get16(rec + 0x6Au) != 0u || np2k_get16(rec + 0x64u) == 0u)) {
                    np2k_write_part(rec, 3u, px, py, ew, ew,
                                    np2k_clamp32(sc_w, 420u, 999u), 0u);
                }
                if (tier == 2u) {
                    sk->ppl_tier2_head++;
                    if (aslot == 1u && pose.has_head != 0u) {
                        np2k_write_p0(rec, pose.hx, pose.hy, pose.hw, pose.hh,
                                      pose.score);
                    }
                } else {
                    st->ppl_synth_p4++;
                }
                live->saved_ppl_cx = (uint16_t)px;
                live->saved_ppl_cy = (uint16_t)py;
                st->ppl_last_eye_xy = px | (py << 16);
                st->ppl_last_eye_score = es;
                return 1;
            }
            if (tier == 3u || tier == 4u) {
                np2k_write_p0(rec, pose.hx, pose.hy, pose.hw, pose.hh,
                              pose.score);
                if (tier == 3u) sk->ppl_tier3_shldr++;
                st->ppl_head_promote++;
                return 1;
            }
        }
        st->ppl_reject_gate++; sk->ppl_rej_roi++;
        return 0;
    }

    /* Case 2: 04.73 clean short drop bridge (<= 30 frames) + Cold Peek-Out.
     * Long behind-tree tracking is owned upstream inside Nikon's native
     * tracker via UPIN; downstream bridge only cushions brief drops safely. */
    /* 04.79.00 clean-merge-af: NEVER overwrite Nikon's active mode == 1 or
     * mode == 2 tracker records with a synthetic bridge.  Only mode == 0u
     * (idle background) may use the short drop bridge. */
    ppl_bg_ok = (mode == 0u) ? 1u : 0u;
    if (ppl_bg_ok != 0u) {
        uint32_t bridge;
        uint32_t warm_ok, cold_ok, tier = 0u;
        /* 04.76 active-frame guard: Nikon calls 0x40DFF66C ~4x per frame;
         * a same-frame idle-bg sub-pass right after a live Case 1 / native
         * IPU-700 / IPU-760 lock must cleanly return 0, never bridge. */
        if ((live->last_case1_live_cv != 0ull &&
             np2k_fresh(c, live->last_case1_live_cv, 28u) != 0) ||
            (live->native_case1_cv != 0ull &&
             np2k_fresh(c, live->native_case1_cv, 28u) != 0) ||
            (live->ipu760_last_cv != 0ull &&
             np2k_fresh(c, live->ipu760_last_cv, 28u) != 0)) {
            return 0;
        }
        bridge = live->saved_ppl_bridge_run;
        /* 04.76: never permanently exhaust the cold peek-out run.  After a
         * real >350 ms gap with no warm/cold bridge at all, restart the budget
         * so a new tree encounter is not locked out for the whole session. */
        if (live->saved_ppl_cv != 0ull &&
            np2k_fresh(c, live->saved_ppl_cv, 350u) == 0) {
            live->saved_ppl_cold_run = 0u;
        }
        warm_ok = (live->saved_ppl_valid != 0u && bridge < 90u &&
                   np2k_fresh(c, live->saved_ppl_cv, 1500u) != 0)
                  ? 1u : 0u;
        cold_ok = (warm_ok == 0u && live->saved_ppl_cold_run < 90u) ? 1u : 0u;

        if (warm_ok == 0u && cold_ok == 0u) {
            st->ppl_reject_gate++; sk->ppl_rej_bridge++;
            return 0;
        }
        if (np2k_snap_boxes_ms(c, 1u, 65u, b, &n) == 0 || n == 0u) {
            st->ppl_reject_gate++; sk->ppl_rej_stale++;
            return 0;
        }
        st->ppl_fresh_1f++;

        if (warm_ok != 0u) {
            np2k_roi_vel_init(&roi, &live->vel_ppl, live->saved_ppl_cx,
                              live->saved_ppl_cy, 3400u, 2200u);
            tier = np2k_ppl_pose_solve(b, n, &roi, 245u, 1u, 128u, &pose);
        } else {
            np2k_roi_init(&roi, 0u, 0u, 0u, 0u, 0u);
            tier = np2k_ppl_pose_solve(b, n, &roi, 245u, 1u, 128u, &pose);
            if (tier == 4u) tier = 0u;
        }
        if (tier == 0u) {
            st->ppl_reject_gate++; sk->ppl_rej_bridge++;
            return 0;
        }

        np2k_reconstruct_rec(
            result,
            (live->saved_ppl_has_tmpl != 0u) ? live->saved_ppl_rec : 0,
            1u, pose.score);
        px = pose.ex; py = pose.ey;
        if (tier <= 2u) {
            uint32_t acx2, acy2, aw2, ah2, asc2, asl2, ew = 84u;
            /* 04.79.00: observe velocity only; NEVER extrapolate the bridge
             * eye.  On a sudden head reversal a lead flung the box in the old
             * direction.  px/py stay exact pose.ex/pose.ey and ppl_vel_lead
             * stays 0. */
            np2k_vel_step(&live->vel_ppl, c, pose.ex, pose.ey,
                          &px, &py, &sk->ppl_vel_lead, &sk->last_ppl_vxy, 1);
            px = pose.ex; py = pose.ey;
            /* 04.76: reconstruct_rec deactivated every saved part, so read the
             * eye-width hint straight from the untouched saved prototype. */
            if (live->saved_ppl_has_tmpl != 0u &&
                np2k_ppl_anchor(live->saved_ppl_rec, &acx2, &acy2, &aw2,
                                &ah2, &asc2, &asl2) != 0 && asl2 <= 1u) {
                ew = np2k_ppl_eye_width(aw2, asl2);
            }
            np2k_write_p4(rec, px, py, ew, pose.score);
            /* 04.76: mirror P3 in BOTH mode 1 and mode 2 so the bridge eye
             * keeps a continuous head anchor instead of a frozen ghost. */
            if (mode == 1u || mode == 2u) {
                np2k_write_part(rec, 3u, px, py, ew, ew,
                                np2k_clamp32(pose.score, 420u, 999u), 0u);
            }
            if (pose.has_head != 0u) {
                np2k_write_p0(rec, pose.hx, pose.hy, pose.hw, pose.hh,
                              pose.score);
            } else {
                np2k_write_p0(rec, px, py, 384u, 384u, pose.score);
            }
        } else {
            /* All modes 0/1/2 already saw P0..P4 deactivated by
             * np2k_reconstruct_rec; re-arm only the promoted head/body P0. */
            uint32_t hx = (pose.has_head != 0u) ? pose.hx : px;
            uint32_t hy = (pose.has_head != 0u) ? pose.hy : py;
            np2k_write_p0(rec, hx, hy, pose.hw, pose.hh, pose.score);
        }
        live->saved_ppl_cx = (uint16_t)px;
        live->saved_ppl_cy = (uint16_t)py;
        live->saved_ppl_valid = 1u;
        st->ppl_last_eye_xy = px | (py << 16);
        st->ppl_last_eye_score = pose.score;
        if (warm_ok != 0u) {
            live->saved_ppl_bridge_run = bridge + 1u;
            live->saved_ppl_cv = z8p_read_cv();
            st->ppl_bridge_drop++;
            if (mode == 1u || mode == 2u) sk->ppl_bridge_m1++;
            if (tier == 2u) sk->ppl_tier2_head++;
            else if (tier == 3u) sk->ppl_tier3_shldr++;
        } else {
            live->saved_ppl_cold_run++;
            live->saved_ppl_cv = z8p_read_cv();
            sk->ppl_cold_peek++;
            if (tier == 2u) sk->ppl_tier2_head++;
            else if (tier == 3u) sk->ppl_tier3_shldr++;
        }
        return 1;
    }
    st->ppl_reject_gate++; sk->ppl_rej_mode++;
    return 0;
}

/* ---- Bird 0x20 61.7 fps Skeleton-Master fusion -------------------- */
__attribute__((noinline))
static uint32_t np2k_bird_pose_solve(const np2k_fbox_t *b, uint32_t n,
                                     const np2k_roi_t *roi, uint32_t req_corr,
                                     np2k_pose_t *out)
{
    uint32_t i, j, best_rank = 0u;
    uint32_t bx = 0u, by = 0u, bs = 0u, cx = 0u, cy = 0u, cs = 0u;
    uint32_t bdx = 0u, bdy = 0u, bds = 0u;

    np2k_memzero(out, (uint32_t)sizeof(*out));

    /* Tier 1: direct Bird eye (cls 0/1) with corroboration-gated wide ROI. */
    for (i = 0u; i < n; i++) {
        uint32_t ex, ey, corr = 0u, rank;
        if (b[i].cls > 1u || b[i].score < 360u) continue;
        for (j = 0u; j < n; j++) {
            uint32_t c2 = b[j].cls;
            if ((c2 < 2u || c2 == 6u || c2 > 7u) || b[j].score < 340u) continue;
            if (np2k_dist(b[j].x, b[j].y, b[i].x, b[i].y) <= 90u) {
                corr = 1u;
                break;
            }
        }
        if (req_corr != 0u && corr == 0u) continue;
        ex = z8p_np2k_map_x(b[i].x);
        ey = z8p_np2k_map_y(b[i].y);
        if (np2k_in_roi(roi, ex, ey, corr) == 0) continue;
        rank = b[i].score + (corr != 0u ? 60u : 0u);
        if (out->tier == 0u || rank > best_rank) {
            out->tier = 1u; out->ex = ex; out->ey = ey;
            out->score = b[i].score; out->corr = corr;
            best_rank = rank;
        }
    }
    if (out->tier != 0u) return 1u;

    /* Single scan for Tier 2 (0.6*crown + 0.4*beak) & Tier 3 (crown/beak+body). */
    for (i = 0u; i < n; i++) {
        uint32_t ex = z8p_np2k_map_x(b[i].x);
        uint32_t ey = z8p_np2k_map_y(b[i].y);
        uint32_t cl = b[i].cls, sc = b[i].score;
        if (np2k_in_roi(roi, ex, ey, 1u) == 0) continue;
        if (cl == 2u && sc >= 380u && sc > bs) { bx = b[i].x; by = b[i].y; bs = sc; }
        else if (cl == 3u && sc >= 380u && sc > cs) { cx = b[i].x; cy = b[i].y; cs = sc; }
        else if ((cl == 4u || cl == 5u || cl == 7u) && sc >= 360u && sc > bds) {
            bdx = b[i].x; bdy = b[i].y; bds = sc;
        }
    }
    if (bs != 0u && cs != 0u && np2k_dist(bx, by, cx, cy) <= 45u) {
        out->tier = 2u; out->corr = 1u;
        out->ex = z8p_np2k_map_x(((3u * cx + 2u * bx) * 51u) >> 8);
        out->ey = z8p_np2k_map_y(((3u * cy + 2u * by) * 51u) >> 8);
        out->score = (bs < cs) ? bs : cs;
        return 2u;
    }
    if (cs >= 440u && bds != 0u && np2k_dist(cx, cy, bdx, bdy) <= 120u) {
        out->tier = 3u; out->corr = 1u;
        out->ex = z8p_np2k_map_x(cx); out->ey = z8p_np2k_map_y(cy);
        out->score = cs;
        return 3u;
    }
    if (bs >= 400u && bds >= 400u && np2k_dist(bx, by, bdx, bdy) <= 90u) {
        out->tier = 3u; out->corr = 1u;
        out->ex = z8p_np2k_map_x((3u * bx + bdx) >> 2);
        out->ey = z8p_np2k_map_y((3u * by + bdy) >> 2);
        out->score = (bs < bds) ? bs : bds;
        return 3u;
    }
    return 0u;
}

static uint32_t np2k_syn_dim(uint32_t cur, uint32_t k)
{
    uint32_t hi = (cur * 166u) >> 8;
    if (hi < 48u) return cur;
    return np2k_clamp32((cur * k + 128u) >> 8, 48u, hi);
}

int z8p_np2k_bird_fuse(z8p_control_t *c, uint8_t *result)
{
    z8p_np2k_live_t *live;
    z8p_np2k_fuse_stats_t *st;
    z8p_np2k_skm_stats_t *sk;
    np2k_fbox_t b[Z8P_NP2K_MAX_BOXES];
    np2k_pose_t pose;
    np2k_roi_t roi;
    uint8_t *rec;
    uint32_t mode, cls, n = 0u, i, tier, px, py;
    uint32_t cur_cx = 0u, cur_cy = 0u, cur_w = 0u, cur_h = 0u;
    uint32_t cur_score = 0u, cur_src = Z8P_AF_SRC_P3, p0_small = 0u;
    uint32_t seq = 0u, eye_x = 0u, eye_y = 0u, eye_s = 0u;
    uint32_t rx_t, ry_t, rx_w, ry_w;
    int active = 0;

    if (c == 0 || result == 0) return 0;
    live = np2k_live_ready();
    if (live == 0) return 0;
    st = &live->fuse;
    sk = &live->skm;
    st->bird_calls++;

    mode = np2k_get32(result);
    rec = result + 0x10u;
    cls = np2k_get32(rec + 0x14u);
    if (mode == 2u) {
        uint16_t ax = 0u, ay = 0u, aw = 0u, ah = 0u;
        active = z8p_af_is_active(result, &ax, &ay, &aw, &ah,
                                  &cur_score, &seq, &cur_src, &p0_small);
        cur_cx = ax; cur_cy = ay; cur_w = aw; cur_h = ah;
    } else if (mode == 1u && cls == 2u) {
        uint16_t ax = 0u, ay = 0u, aw = 0u, ah = 0u;
        active = z8p_r19_animal_is_active(result, &ax, &ay, &aw, &ah,
                                          &cur_score, &cur_src, &seq);
        cur_cx = ax; cur_cy = ay; cur_w = aw; cur_h = ah;
        p0_small = (aw >= 48u && aw <= Z8P_AF_P0_MAX_W &&
                    ah >= 48u && ah <= Z8P_AF_P0_MAX_H) ? 1u : 0u;
    }

    /* Case 2: 30-frame 61.7 fps persistent Bird H20 fast-pan drop bridge. */
    if (active == 0 || cur_w == 0u || cur_h == 0u) {
        uint32_t br_ok = ((mode == 1u && c->np2k_dual.mode_2c94 == 5u &&
                           live->saved_bird_mode == 1u) ||
                          (mode == 2u && live->saved_bird_mode == 2u))
                         ? 1u : 0u;
        if (br_ok == 0u || live->saved_bird_valid == 0u ||
            live->saved_bird_bridge_run >= 30u ||
            np2k_fresh(c, live->saved_bird_cv, 1000u) == 0 ||
            np2k_snap_boxes(c, 2u, b, &n) == 0 || n == 0u) {
            st->bird_reject_gate++;
            return 0;
        }
        st->bird_fresh_20++;
        np2k_roi_vel_init(&roi, &live->vel_bird, live->saved_bird_cx,
                          live->saved_bird_cy, 3800u, 2600u);
        tier = np2k_bird_pose_solve(b, n, &roi, 1u, &pose);
        if (tier == 0u) {
            st->bird_reject_gate++;
            return 0;
        }
        np2k_vel_step(&live->vel_bird, c, pose.ex, pose.ey,
                      &px, &py, &sk->bird_vel_lead, &sk->last_bird_vxy, 0);
        np2k_reconstruct_rec(result, live->saved_bird_rec,
                             (mode == 1u) ? 2u : 1u, pose.score);
        if (mode == 1u) {
            uint32_t ew = np2k_get16(rec + 0x78u);
            if (ew < 48u || ew > 256u) ew = 84u;
            np2k_write_p4(rec, px, py, ew, pose.score);
        } else {
            uint32_t pw = np2k_get16(rec + 0x64u);
            if (pw < 48u || pw > 300u) pw = 100u;
            np2k_write_part(rec, 3u, px, py, pw, pw,
                            np2k_clamp32(pose.score, 420u, 999u), 0u);
        }
        np2k_set_xy(rec + 0x24u, px, py);
        np2k_dmb();
        live->saved_bird_cx = (uint16_t)px;
        live->saved_bird_cy = (uint16_t)py;
        live->saved_bird_cv = z8p_read_cv();
        live->saved_bird_bridge_run++;
        sk->bird_bridge_drop++;
        if (tier == 2u) sk->bird_tier2_geom++;
        else if (tier == 3u) sk->bird_tier3_hold++;
        st->bird_last_eye_xy = px | (py << 16);
        st->bird_last_eye_score = pose.score;
        return 1;
    }

    /* Active Bird frame: latch prototype for H20 fast-panning drop bridge. */
    np2k_memcpy(live->saved_bird_rec, rec, 0x100u);
    live->saved_bird_cv = z8p_read_cv();
    live->saved_bird_valid = 1u;
    live->saved_bird_bridge_run = 0u;
    live->saved_bird_cx = (uint16_t)cur_cx;
    live->saved_bird_cy = (uint16_t)cur_cy;
    live->saved_bird_mode = mode;

    if (np2k_snap_boxes(c, 2u, b, &n) == 0 || n == 0u) {
        st->bird_reject_gate++;
        return 0;
    }
    st->bird_fresh_20++;

    rx_t = (cur_src == Z8P_AF_SRC_P3) ? cur_w : ((cur_w * 179u) >> 8);
    ry_t = (cur_src == Z8P_AF_SRC_P3) ? cur_h : ((cur_h * 179u) >> 8);
    rx_w = (cur_w < 240u && cur_h < 240u) ? rx_t
                                          : np2k_max32((cur_w * 320u) >> 8, 600u);
    ry_w = (cur_w < 240u && cur_h < 240u) ? ry_t
                                          : np2k_max32((cur_h * 320u) >> 8, 480u);
    np2k_roi_init(&roi, 1u, cur_cx, cur_cy, rx_t, ry_t);
    roi.rx2 = rx_w; roi.ry2 = ry_w;

    tier = np2k_bird_pose_solve(b, n, &roi, 0u, &pose);
    if (tier == 0u) {
        st->bird_reject_gate++;
        return 0;
    }
    eye_s = pose.score;
    np2k_vel_step(&live->vel_bird, c, pose.ex, pose.ey,
                  &eye_x, &eye_y, &sk->bird_vel_lead, &sk->last_bird_vxy, 0);

    {
        uint32_t mx = (pose.corr != 0u) ? rx_w : ((cur_w * 141u) >> 8);
        uint32_t my = (pose.corr != 0u) ? ry_w : ((cur_h * 141u) >> 8);
        uint32_t dx = np2k_absdiff(eye_x, cur_cx);
        uint32_t dy = np2k_absdiff(eye_y, cur_cy);
        if (dx > mx || dy > my) {
            eye_x = pose.ex; eye_y = pose.ey;
            dx = np2k_absdiff(eye_x, cur_cx);
            dy = np2k_absdiff(eye_y, cur_cy);
        }
        if (dx > mx || dy > my || eye_x > 8255u || eye_y > 5503u) {
            st->bird_reject_gate++;
            return 0;
        }
        if (pose.corr != 0u &&
            (dx > ((cur_w * 141u) >> 8) || dy > ((cur_h * 141u) >> 8))) {
            sk->bird_wide_roi++;
        }
    }
    if (tier == 2u) sk->bird_tier2_geom++;
    else if (tier == 3u) sk->bird_tier3_hold++;
    live->saved_bird_cx = (uint16_t)eye_x;
    live->saved_bird_cy = (uint16_t)eye_y;
    st->bird_last_eye_xy = eye_x | (eye_y << 16);
    st->bird_last_eye_score = eye_s;

    if (mode == 2u && cur_src == Z8P_AF_SRC_P3) {
        for (i = 0u; i < 4u; i++) {
            uint8_t *r = result + 0x10u + (uint64_t)i * 0x100u;
            if (np2k_get32(r + 0x14u) != 1u ||
                np2k_get16(r + 0x64u) != cur_w ||
                np2k_get16(r + 0x66u) != cur_h) continue;
            np2k_set_xy(r + 0x60u, eye_x, eye_y);
            if (p0_small != 0u) {
                uint32_t p0cx = np2k_get16(r + 0x24u);
                uint32_t p0cy = np2k_get16(r + 0x26u);
                uint32_t p0w = np2k_get16(r + 0x28u);
                uint32_t p0h = np2k_get16(r + 0x2Au);
                if (p0w >= 48u && p0w <= Z8P_AF_P0_MAX_W &&
                    p0h >= 48u && p0h <= Z8P_AF_P0_MAX_H &&
                    np2k_absdiff(eye_x, p0cx) <= ((p0w * 141u) >> 8) &&
                    np2k_absdiff(eye_y, p0cy) <= ((p0h * 141u) >> 8)) {
                    np2k_set_xy(r + 0x24u, eye_x, eye_y);
                }
            }
        }
        st->bird_refine_p3++;
        np2k_dmb();
        return 1;
    }

    if (mode == 2u && cur_src == Z8P_AF_SRC_P0) {
        uint32_t syn_w, syn_h, syn_score;
        if (p0_small != 0u) {
            syn_w = np2k_syn_dim(cur_w, 115u);
            syn_h = np2k_syn_dim(cur_h, 128u);
        } else {
            syn_w = np2k_clamp32((cur_w * 31u + 128u) >> 8,
                                 Z8P_AF_SYN_LARGE_MIN, Z8P_AF_SYN_LARGE_MAX);
            syn_h = np2k_clamp32((cur_h * 36u + 128u) >> 8,
                                 Z8P_AF_SYN_LARGE_MIN, Z8P_AF_SYN_LARGE_MAX);
        }
        syn_score = np2k_clamp32(cur_score, 1u, 1000u);
        for (i = 0u; i < 4u; i++) {
            uint8_t *r = result + 0x10u + (uint64_t)i * 0x100u;
            if (np2k_get32(r + 0x14u) != 1u ||
                np2k_get16(r + 0x28u) != cur_w ||
                np2k_get16(r + 0x2Au) != cur_h) continue;
            np2k_write_part(r, 3u, eye_x, eye_y, syn_w, syn_h, syn_score, 0u);
            np2k_set32(r + 0x6Cu, 0u);
            np2k_set32(r + 0x1Cu, syn_score);
            if (p0_small != 0u) np2k_set_xy(r + 0x24u, eye_x, eye_y);
        }
        st->bird_promote_p3++;
        np2k_dmb();
        return 1;
    }

    if (mode == 1u && cls == 2u) {
        uint32_t ew = np2k_get16(rec + 0x78u);
        uint32_t eh = np2k_get16(rec + 0x7Au);
        uint32_t ef = np2k_get16(rec + 0x7Eu);
        if (ef == 0u && ew > 0u && eh > 0u) {
            np2k_set_xy(rec + 0x74u, eye_x, eye_y);
        } else {
            uint32_t sw = np2k_clamp32((cur_w * 43u) >> 8, 48u, 220u);
            uint32_t sc = np2k_max32(cur_score, eye_s);
            np2k_write_p4(rec, eye_x, eye_y, sw, sc);
            sk->bird_p4_synth++;
            if (cur_src == Z8P_AF_SRC_P1_ANIMAL) {
                uint32_t pw = np2k_clamp32(cur_w >> 1, 96u, 1200u);
                np2k_write_p0(rec, eye_x, eye_y, pw, pw, sc);
            }
        }
        st->bird_fullarea_apply++;
        np2k_dmb();
        return 1;
    }

    st->bird_reject_gate++;
    return 0;
}

/* ------------------------------------------------------------------ */
/* Z8BRNP2K.BIN v2 builder                                             */
/* ------------------------------------------------------------------ */
uint32_t z8p_np2k_build(uint8_t *dst, uint8_t *state)
{
    z8p_np2k_file_t *f = (z8p_np2k_file_t *)(void *)dst;
    z8p_np2k_state_t *s = (z8p_np2k_state_t *)(void *)state;
    z8p_control_t *c = z8p_get_control();
    z8p_np2k_dual_t *d = (c != 0) ? &c->np2k_dual : 0;
    uint64_t now = z8p_np2k_ticks();
    uint32_t flags = 0u;

    if (dst == 0 || state == 0) return 0u;
    if (s->magic != Z8P_NP2K_STATE_MAGIC) {
        np2k_memzero(s, (uint32_t)sizeof(*s));
        s->magic = Z8P_NP2K_STATE_MAGIC;
    }
    np2k_memzero(dst, Z8P_NP2K_FILE_BYTES);
    *(uint32_t *)(void *)f->magic = 0x4B32504Eu;   /* "NP2K" */
    f->version = (uint16_t)Z8P_NP2K_VERSION;
    f->hdr_bytes = (uint16_t)Z8P_NP2K_HDR_BYTES;
    f->total_bytes = Z8P_NP2K_FILE_BYTES;
    f->cntfrq = (c != 0 && c->cntfrq != 0ull) ? (uint32_t)c->cntfrq
                                             : 62500000u;
    f->sample_ticks = now;
    f->writes = s->writes;
    if (d == 0) {
        f->crc32 = z8p_crc32(f, 0x7FCu);
        return Z8P_NP2K_FILE_BYTES;
    }

    f->mode_2c94 = d->mode_2c94;
    f->mode_seen_mask = d->mode_seen_mask;
    f->ctx_mask = d->ctx_mask;
    f->np2k_ptr0 = d->np2k_ptr0;
    f->init_flag_1d50 = d->init_flag_1d50;
    f->stream_w = d->stream_w;
    f->stream_h = d->stream_h;
    f->h1_hits = d->h1_hits;
    f->h1_cmd1d_calls = d->h1_cmd1d_calls;
    f->h1_launch_1f = d->h1_launch_1f;
    f->h1_launch_20 = d->h1_launch_20;
    f->h2_hits = d->h2_hits;
    f->h2_nonzero_hits = d->h2_nonzero_hits;
    f->h3_hits = d->h3_hits;
    f->h3_nonzero_hits = d->h3_nonzero_hits;
    f->min_dt_1f = d->min_dt_1f;
    f->min_dt_20 = d->min_dt_20;
    f->last_1f_count = d->last_1f_count;
    f->last_20_count = d->last_20_count;
    f->last_1f_cv = d->last_1f_cv_lo;
    f->last_20_cv = d->last_20_cv_lo;
    f->np2k_0x1d_loaded = d->np2k_0x1d_loaded;
    f->max_1f_seen = d->max_1f_seen;
    f->max_20_seen = d->max_20_seen;
    f->desc_1f = d->desc_1f;
    f->desc_20 = d->desc_20;
    /* 04.68 DIG1 calibration diagnostics. */
    f->diag_magic = Z8P_NP2K_DIAG_MAGIC;
    f->h1_fail_mask = d->h1_fail_mask;
    f->h1_last_ctx = d->h1_last_ctx;
    f->h1_last_frame = d->h1_last_frame;
    f->h1_last_cfg = d->h1_last_cfg;
    f->min_dt_1f_all = d->min_dt_1f_all;
    f->min_dt_20_all = d->min_dt_20_all;
    f->peak_score_1f = d->peak_score_1f;
    f->peak_score_20 = d->peak_score_20;
    np2k_memcpy(f->cls_hits_1f, d->cls_hits_1f, 10u);
    np2k_memcpy(f->cls_hits_20, d->cls_hits_20, 8u);
    /* 04.68 FUS1 + 04.71 SKM1 + HZ60 + 04.72 UPIN + 04.73 UP73 (0x340..0x457). */
    {
        z8p_np2k_live_t *live = z8p_np2k_live();
        f->fuse_magic = Z8P_NP2K_FUSE_MAGIC;
        f->skm_magic = Z8P_NP2K_SKM_MAGIC;
        f->hz60_magic = Z8P_NP2K_HZ60_MAGIC;
        f->upin_magic = Z8P_NP2K_UPIN_MAGIC;
        f->up73_magic = Z8P_NP2K_UP73_MAGIC;
        if (live != 0 && live->magic == Z8P_NP2K_LIVE_MAGIC) {
            np2k_memcpy(&f->fuse, &live->fuse, (uint32_t)sizeof(f->fuse));
            np2k_memcpy(&f->skm, &live->skm, (uint32_t)sizeof(f->skm));
            np2k_memcpy(&f->hz60, &live->hz60, (uint32_t)sizeof(f->hz60));
            np2k_memcpy(&f->upin, &live->upin, (uint32_t)sizeof(f->upin));
            np2k_memcpy(&f->up73, &live->up73, (uint32_t)sizeof(f->up73));
        }
        /* 04.76 SP74 one-shot Stage-2 / raw CDNN tensor probe (0x460..0x55F). */
        f->sp74.magic = Z8P_NP2K_SP74_MAGIC;
        if (live != 0 && live->magic == Z8P_NP2K_LIVE_MAGIC) {
            f->sp74.flags = live->sp74_flags;
            f->sp74.buf2_va = live->sp74_buf2_va;
            f->sp74.s2_skip_cnt = live->hz60.h1_ppl_60hz_skips;
            f->sp74.bkt_mismatch = live->sp74_bkt_mismatch;
            f->sp74.h1_vsync_saves = live->sp74_h1_vsync_saves;
            np2k_memcpy(f->sp74.box, live->sp74_box,
                        (uint32_t)sizeof(f->sp74.box));
            np2k_memcpy(f->sp74.buf2, live->sp74_buf2,
                        (uint32_t)sizeof(f->sp74.buf2));
        }
        /* 04.78/04.79/04.80 H20D live shutter/AF + hardware latency +
         * pressure-guard block in the SP74 buf2 tail [144..207] (64 B).
         * sp74.buf2[0..143] stays the untouched Stage-2 / CDNN snapshot;
         * every D[2] read is aperture+mock guarded. */
        {
            uint8_t *h20d = f->sp74.buf2 + 144u;
            uint32_t mask_or = 0u, d2_on = 0u, d2_m80 = 0u;
            uint32_t s1_min = 0u, s1_max = 0u, s1_last = 0u;
            uint32_t f1_min = 0u, f1_max = 0u, f1_last = 0u;
            uint32_t hp_skips = 0u, stk_min = 0u, stk_max = 0u,
                     stk_last = 0u, d0_relays = 0u;
            uint32_t v;
            if (live != 0 && live->magic == Z8P_NP2K_LIVE_MAGIC) {
                mask_or = live->h1_mask_or;
                d2_on = live->h1_d2_on_hits;
                d2_m80 = live->h1_d2_mask80_hits;
                s1_min = live->s1_dt_min;
                s1_max = live->s1_dt_max;
                s1_last = live->s1_dt_last;
                f1_min = live->f1_dt_min;
                f1_max = live->f1_dt_max;
                f1_last = live->f1_dt_last;
                hp_skips = live->h1_hp_skips;
                stk_min = live->s1_stk_min;
                stk_max = live->s1_stk_max;
                stk_last = live->s1_stk_last;
                d0_relays = live->up_d0_relays;
            }
            np2k_set32(h20d + 0u, Z8P_NP2K_H20D_MAGIC);
            np2k_set32(h20d + 4u, mask_or);
            np2k_set32(h20d + 8u, d2_on);
            np2k_set32(h20d + 12u, d2_m80);
            np2k_set32(h20d + 16u, s1_min);
            np2k_set32(h20d + 20u, s1_max);
            np2k_set32(h20d + 24u, s1_last);
            np2k_set32(h20d + 28u, f1_min);
            np2k_set32(h20d + 32u, f1_max);
            np2k_set32(h20d + 36u, f1_last);
            np2k_set32(h20d + 40u, hp_skips);
            np2k_set32(h20d + 44u, stk_min);
            np2k_set32(h20d + 48u, stk_max);
            np2k_set32(h20d + 52u, stk_last);
            np2k_set32(h20d + 56u, d0_relays);
            v = 0u;
            (void)np2k_ld32(0xA03757280ull + 0x4Cull, &v);
            np2k_set32(h20d + 60u, v);
        }
        {
            uint64_t pself = 0ull;
            if (np2k_ld64(0xA03870C80ull + 0x8B178ull, &pself) != 0) {
                f->sp74.p_self_ptr = pself;
                if (pself == 0xA03870C80ull) f->sp74.flags |= 4u;
            }
        }

        /* 04.74 PD74 read-only phase-detect profile snapshot (0x560..0x7DF).
         * Filled entirely on CPU1, zero live bytes, every read guarded. */
        f->pd74.magic = Z8P_NP2K_PD74_MAGIC;
        {
            uint64_t pool = 0ull;
            uint32_t l0 = 0u, l1 = 0u, r0 = 0u, r1 = 0u;
            uint32_t pd_flags = 0u;
            static const uint16_t cidx[4] = { 245u, 246u, 247u, 275u };
            uint32_t k;
            if (np2k_ld64(0xA037D2FD0ull + 0x38ull, &pool) != 0) {
                f->pd74.pool_base = pool;
                pd_flags |= 2u;
            }
            if (np2k_ld32(0xA037D2D90ull + 0x104ull, &l0) != 0 &&
                np2k_ld32(0xA037D2D90ull + 0x108ull, &l1) != 0 &&
                np2k_ld32(0xA037D2EA0ull + 0x104ull, &r0) != 0 &&
                np2k_ld32(0xA037D2EA0ull + 0x108ull, &r1) != 0) {
                pd_flags |= 1u;
            }
            f->pd74.l_meta0 = l0; f->pd74.l_meta1 = l1;
            f->pd74.r_meta0 = r0; f->pd74.r_meta1 = r1;
            if ((l0 | l1 | r0 | r1) != 0u) pd_flags |= 4u;
            if (np2k_cp2((uint8_t *)(void *)f->pd74.l_prof,
                         0xA037D2D90ull, (uint32_t)sizeof(f->pd74.l_prof)) != 0 &&
                np2k_cp2((uint8_t *)(void *)f->pd74.r_prof,
                         0xA037D2EA0ull, (uint32_t)sizeof(f->pd74.r_prof)) != 0) {
                uint32_t nz_lr = 0u;
                for (k = 0u; k < 65u; k++) {
                    nz_lr |= (uint32_t)f->pd74.l_prof[k] |
                             (uint32_t)f->pd74.r_prof[k];
                }
                if (nz_lr != 0u) pd_flags |= 4u;
            }
            {
                /* Byte-verified field-major 493-window grid at 0xA03870C80:
                 * A(s32)+0x73930, B(s32)+0x740E4, C(u16)+0x74898,
                 * D(u16)+0x74C72, E(u16)+0x7504C, F(s32)+0x75428. */
                int grid_ok = 1;
                for (k = 0u; k < 4u; k++) {
                    uint64_t idx = (uint64_t)cidx[k];
                    uint32_t va_a = 0u, va_b = 0u, va_f = 0u;
                    uint16_t va_c = 0u, va_d = 0u, va_e = 0u;
                    uint8_t *dst = f->pd74.centers + 20u * k;
                    if (np2k_ld32(0xA03870C80ull + 0x73930ull + 4ull * idx, &va_a) == 0 ||
                        np2k_ld32(0xA03870C80ull + 0x740E4ull + 4ull * idx, &va_b) == 0 ||
                        np2k_ld16(0xA03870C80ull + 0x74898ull + 2ull * idx, &va_c) == 0 ||
                        np2k_ld16(0xA03870C80ull + 0x74C72ull + 2ull * idx, &va_d) == 0 ||
                        np2k_ld16(0xA03870C80ull + 0x7504Cull + 2ull * idx, &va_e) == 0 ||
                        np2k_ld32(0xA03870C80ull + 0x75428ull + 4ull * idx, &va_f) == 0) {
                        grid_ok = 0;
                    } else {
                        np2k_set32(dst + 0u, va_a);
                        np2k_set32(dst + 4u, va_b);
                        np2k_set16(dst + 8u, va_c);
                        np2k_set16(dst + 10u, va_d);
                        np2k_set16(dst + 12u, va_e);
                        np2k_set16(dst + 14u, 0u);
                        np2k_set32(dst + 16u, va_f);
                    }
                }
                if (grid_ok != 0) pd_flags |= 8u;
            }
            f->pd74.flags = pd_flags;
        }
    }
    f->ani_count = d->last_1f_count;
    f->veh_count = d->last_20_count;
    np2k_memcpy(f->ani_boxes, d->last_1f_boxes, (uint32_t)sizeof(f->ani_boxes));
    np2k_memcpy(f->veh_boxes, d->last_20_boxes, (uint32_t)sizeof(f->veh_boxes));

    /* Read-only snapshot of Nikon's IPU threshold tables (+0x598 / +0x760). */
    if (np2k_ptr0_ok(d->np2k_ptr0) != 0) {
        if (np2k_cp2((uint8_t *)(void *)f->thr_1f,
                     Z8P_NP2K_CTX_VA + Z8P_NP2K_THR_1F_OFF,
                     2u * Z8P_NP2K_THR1F_COUNT) != 0) {
            flags |= Z8P_NP2K_FL_THR1F;
        }
        if (np2k_cp2((uint8_t *)(void *)f->thr_20,
                     Z8P_NP2K_CTX_VA + Z8P_NP2K_THR_20_OFF,
                     2u * Z8P_NP2K_THR20_COUNT) != 0) {
            flags |= Z8P_NP2K_FL_THR20;
        }
    }

    if (d->init_flag_1d50 != 0u || d->np2k_0x1d_loaded != 0u) {
        flags |= Z8P_NP2K_FL_INIT;
    }
    if (d->h1_hits != 0u) flags |= Z8P_NP2K_FL_H1;
    if (d->h2_hits != 0u) flags |= Z8P_NP2K_FL_H2;
    if (d->h3_hits != 0u) flags |= Z8P_NP2K_FL_H3;
    if (d->last_1f_count != 0u) flags |= Z8P_NP2K_FL_CAP1F;
    if (d->last_20_count != 0u) flags |= Z8P_NP2K_FL_CAP20;
    if (d->stream_w != 0u && d->stream_h != 0u) flags |= Z8P_NP2K_FL_STREAM;
    /* The DIG1 block is detected by its 0x300 magic, so the 0x000..0x2FF
     * header flags keep their exact 04.66 meaning (no new bit). */

    if ((flags & (Z8P_NP2K_FL_CAP1F | Z8P_NP2K_FL_CAP20)) != 0u ||
        d->h1_hits >= Z8P_NP2K_H1_IDLE_HITS) {
        flags |= Z8P_NP2K_FL_LIVE;
        if (s->first_live == 0ull) s->first_live = now;
    }
    f->flags = flags;
    f->crc32 = z8p_crc32(f, 0x7FCu);
    return Z8P_NP2K_FILE_BYTES;
}

void z8p_np2k_poll(z8p_control_t *c)
{
#if !Z8P_NP2K_CARD_LOG_ENABLED
    (void)c;
    return;
#else
    uint8_t *dma = z8p_get_dma();
    z8p_np2k_state_t *s;
    z8p_np2k_file_t *f;
    z8p_np2k_dual_t *d;
    uint64_t now, refresh;
    uint32_t flags, mode, live;

    if (c == 0 || dma == 0) return;
    s = (z8p_np2k_state_t *)(void *)(dma + Z8P_NP2K_STATE_OFF);
    f = (z8p_np2k_file_t *)(void *)(dma + Z8P_NP2K_IMAGE_OFF);
    d = &c->np2k_dual;
    if (s->magic != Z8P_NP2K_STATE_MAGIC) {
        np2k_memzero(s, (uint32_t)sizeof(*s));
        s->magic = Z8P_NP2K_STATE_MAGIC;
    }
    (void)z8p_np2k_build((uint8_t *)(void *)f, (uint8_t *)(void *)s);
    flags = f->flags;
    if ((flags & Z8P_NP2K_FL_LIVE) == 0u) return;
    if (s->writes >= Z8P_NP2K_MAX_WRITES) return;

    live = (d->last_1f_count != 0u || d->last_20_count != 0u ||
            d->h1_hits >= Z8P_NP2K_H1_IDLE_HITS) ? 1u : 0u;
    if (live == 0u) return;

    now = z8p_np2k_ticks();
    mode = d->mode_2c94;
    refresh = (uint64_t)f->cntfrq * Z8P_NP2K_REFRESH_S;
    if (s->writes != 0u) {
        if (mode == s->last_mode &&
            now - s->last_write_cv < refresh) {
            return;
        }
    }

    s->writes++;
    d->writes = s->writes;
    (void)z8p_np2k_build((uint8_t *)(void *)f, (uint8_t *)(void *)s);
    if (z8p_card_emit(Z8P_NP2K_PATH_A, Z8P_NP2K_PATH_B,
                      dma + Z8P_NP2K_IMAGE_OFF, Z8P_NP2K_FILE_BYTES) == 0) {
        s->writes--;
        d->writes = s->writes;
        return;
    }
    s->last_write_cv = now;
    s->last_mode = mode;
    d->last_written_mode = mode;
    d->last_write_cv_lo = (uint32_t)now;
#endif /* Z8P_NP2K_CARD_LOG_ENABLED */
}

#endif /* Z8P_NP2K_ENABLED */
