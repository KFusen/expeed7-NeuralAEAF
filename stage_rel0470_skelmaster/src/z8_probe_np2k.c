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

static int np2k_ram_ok(uint64_t p, uint32_t n)
{
    uint64_t hi;

    if ((p & 3ull) != 0ull) return 0;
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

static int np2k_ram_ok2(uint64_t p, uint32_t n)
{
    uint64_t hi;

    if ((p & 1ull) != 0ull) return 0;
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

/* np2k_ptr0 (0xA03BD1DE8[0]) lives in low cached RAM, primary DDR or the
 * high cached alias on real Z8 (0xE19421800 observed on C 4.65/4.66). */
static int np2k_ptr0_ok(uint64_t p)
{
    return np2k_ram_ok(p, 4u);
}

static int np2k_cp2(uint8_t *d, uint64_t va, uint32_t n)
{
    const uint8_t *s;
    uint32_t i;

    if (np2k_ram_ok2(va, n) == 0) return 0;
#ifdef Z8_PROBE_HOST_TEST
    if (n == 0u) return 1;
    s = z8p_test_np2k_map(va);
    if (s == 0) return 0;
#else
    s = (const uint8_t *)(uintptr_t)va;
#endif
    for (i = 0u; i < n; i++) d[i] = s[i];
    return 1;
}

static int np2k_cp(uint8_t *d, uint64_t va, uint32_t n)
{
    if (np2k_ram_ok(va, n) == 0) return 0;
    return np2k_cp2(d, va, n);
}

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
    uint32_t i;

    if (c == 0) return;
    for (i = 0u; i < sizeof(c->np2k_dual); i++) {
        ((uint8_t *)(void *)&c->np2k_dual)[i] = 0u;
    }
    dma = z8p_get_dma();
    if (dma == 0) return;
    for (i = 0u; i < Z8P_NP2K_LIVE_BYTES; i++) {
        dma[Z8P_NP2K_LIVE_OFF + i] = 0u;
    }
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

static void np2k_live_clear_boxes(uint16_t boxes[Z8P_NP2K_MAX_BOXES][6])
{
    uint32_t i, j;
    for (i = 0u; i < Z8P_NP2K_MAX_BOXES; i++) {
        for (j = 0u; j < 6u; j++) boxes[i][j] = 0u;
    }
}

/* Publish one fresh frame under its even/odd seqlock.  `n == 0` is a real
 * empty frame and MUST clear the count so fusion never consumes stale eyes. */
static void np2k_live_publish(uint32_t which, uint64_t cv, uint32_t n,
                              const uint16_t boxes[Z8P_NP2K_MAX_BOXES][6])
{
    z8p_np2k_live_t *live = z8p_np2k_live();
    uint32_t i, j;

    if (live == 0) return;
    live->magic = Z8P_NP2K_LIVE_MAGIC;
    if (which == 1u) {
        live->seq_1f++;
        np2k_dmb();
        live->cv_1f = cv;
        live->n_1f = n;
        for (i = 0u; i < Z8P_NP2K_MAX_BOXES; i++) {
            for (j = 0u; j < 6u; j++) live->boxes_1f[i][j] = boxes[i][j];
        }
        np2k_dmb();
        live->seq_1f++;
    } else {
        live->seq_20++;
        np2k_dmb();
        live->cv_20 = cv;
        live->n_20 = n;
        for (i = 0u; i < Z8P_NP2K_MAX_BOXES; i++) {
            for (j = 0u; j < 6u; j++) live->boxes_20[i][j] = boxes[i][j];
        }
        np2k_dmb();
        live->seq_20++;
    }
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
static void np2k_stat_1f(z8p_np2k_dual_t *d, const uint8_t b16[16])
{
    uint32_t cls = (uint32_t)b16[8] | ((uint32_t)b16[9] << 8);
    uint32_t sc = (uint32_t)b16[12] | ((uint32_t)b16[13] << 8);

    if (cls < 10u && d->cls_hits_1f[cls] < 255u) d->cls_hits_1f[cls]++;
    if (sc > (uint32_t)d->peak_score_1f) d->peak_score_1f = (uint16_t)sc;
}

static void np2k_stat_20(z8p_np2k_dual_t *d, const uint8_t b16[16])
{
    uint32_t cls = (uint32_t)b16[8] | ((uint32_t)b16[9] << 8);
    uint32_t sc = (uint32_t)b16[12] | ((uint32_t)b16[13] << 8);

    if (cls < 8u && d->cls_hits_20[cls] < 255u) d->cls_hits_20[cls]++;
    if (sc > (uint32_t)d->peak_score_20) d->peak_score_20 = (uint16_t)sc;
}

/* ------------------------------------------------------------------ */
/* H2: 0x1F NeuPro-S People skeleton capture + UI suppression          */
/* ------------------------------------------------------------------ */
void z8p_h2_people_capture(void)
{
    z8p_control_t *c = z8p_get_control();
    z8p_np2k_dual_t *d;
    uint64_t np2k = Z8P_NP2K_CTX_VA;
    uint64_t desc = 0ull, boxes = 0ull;
    uint32_t is_np2k = 0u, n = 0u, i, nz = 0u, now, latch, lpub = 0u;
    uint16_t raw_n = 0u;
    uint16_t lb[Z8P_NP2K_MAX_BOXES][6];
    uint8_t b12[12], b16[16];

    if (c == 0) return;
    /* Only intercept NeuPro-S ELF3 0x1F (w2==1).  IPU 740/744 (w2==0) MUST
     * stay 100% untouched so native Bird/Animal AF keeps working. */
    if (np2k_ld32(np2k + Z8P_NP2K_IS_NP2K_1F_OFF, &is_np2k) == 0 ||
        is_np2k != 1u) {
        return;
    }
    d = &c->np2k_dual;
    now = (uint32_t)z8p_np2k_ticks();
    d->h2_hits++;
    /* 04.68: TRUE frame-to-frame cadence across EVERY H2 hit, not only the
     * non-empty / latched ones (the old min_dt_1f skipped empty frames). */
    if (d->last_h2_cv_lo != 0u) {
        uint32_t dt = now - d->last_h2_cv_lo;
        if (dt != 0u) {
            if (d->min_dt_1f_all == 0u || dt < d->min_dt_1f_all) {
                d->min_dt_1f_all = dt;
            }
            d->diag_flags |= Z8P_NP2K_DIAG_H2_CADENCE;
        }
    }
    d->last_h2_cv_lo = now;
    if (np2k_ld64(np2k + Z8P_NP2K_OUT_1F_OFF, &desc) == 0) return;
    if (np2k_ram_ok(desc, 0x10u) == 0) return;
    d->desc_1f = desc;
    np2k_dmb();
    if (np2k_ld16(desc, &raw_n) == 0) return;
    if (np2k_ld64(desc + 8u, &boxes) == 0) return;
    n = (uint32_t)raw_n;
    if (n > Z8P_NP2K_MAX_BOXES) n = Z8P_NP2K_MAX_BOXES;
    if (n > d->max_1f_seen) d->max_1f_seen = n;

    np2k_live_clear_boxes(lb);
    if (n != 0u && np2k_ram_ok2(boxes, 12u * n) != 0) {
        lpub = n;
        /* 04.68 richest-frame latch: a trailing 1-box frame must NEVER erase
         * an earlier 6/8-box skeleton capture.  Equal counts still refresh. */
        latch = (n >= d->last_1f_count) ? 1u : 0u;
        for (i = 0u; i < n; i++) {
            if (np2k_cp2(b12, boxes + 12ull * i, 12u) == 0) {
                lb[i][0] = 0u;
                continue;
            }
            nz |= np2k_unpack_box12(b16, b12);
            /* Per-class histogram + peak score over EVERY decoded box. */
            np2k_stat_1f(d, b16);
            /* 04.68 live fresh-frame buffer: independent of the richest
             * diagnostic latch above, so AF sees this exact frame. */
            np2k_live_box(lb[i], b16);
            if (latch != 0u) {
                uint32_t j;
                for (j = 0u; j < 16u; j++) d->last_1f_boxes[i][j] = b16[j];
            }
        }
        if (latch != 0u) {
            uint32_t j;
            for (i = n; i < Z8P_NP2K_MAX_BOXES; i++) {
                for (j = 0u; j < 16u; j++) d->last_1f_boxes[i][j] = 0u;
            }
            d->last_1f_count = n;
        }
        if (nz != 0u) {
            d->h2_nonzero_hits++;
            d->diag_flags |= Z8P_NP2K_DIAG_1F_SEEN;
            if (d->last_1f_cv_lo != 0u) {
                uint32_t dt = now - d->last_1f_cv_lo;
                if (dt != 0u && (d->min_dt_1f == 0u || dt < d->min_dt_1f)) {
                    d->min_dt_1f = dt;
                }
            }
            d->last_1f_cv_lo = now;
        }
    }
    /* n == 0 is committed as a zero-count frame; stale eyes are impossible. */
    np2k_live_publish(1u, z8p_read_cv(), lpub, lb);
    /* Zero *(u16*)desc so 0x40FE76EC skips the Animal UI box-merge loop.
     * This is reached ONLY when is_np2k == 1; IPU 740/744 returned above. */
    (void)np2k_st16(desc, 0u);
}

/* ------------------------------------------------------------------ */
/* H3: 0x20 NeuPro-S Bird skeleton capture + UI suppression            */
/* ------------------------------------------------------------------ */
void z8p_h3_bird_capture(void)
{
    z8p_control_t *c = z8p_get_control();
    z8p_np2k_dual_t *d;
    uint64_t np2k = Z8P_NP2K_CTX_VA;
    uint64_t desc = 0ull, boxes = 0ull;
    uint32_t is_np2k = 0u, n = 0u, i, nz = 0u, now, latch, lpub = 0u;
    uint16_t raw_n = 0u;
    uint16_t lb[Z8P_NP2K_MAX_BOXES][6];
    uint8_t b12[12], b16[16];

    if (c == 0) return;
    /* Only intercept NeuPro-S ELF3 0x20 (w2==1).  IPU 750/754/770 (w2==0)
     * MUST stay 100% untouched. */
    if (np2k_ld32(np2k + Z8P_NP2K_IS_NP2K_20_OFF, &is_np2k) == 0 ||
        is_np2k != 1u) {
        return;
    }
    d = &c->np2k_dual;
    now = (uint32_t)z8p_np2k_ticks();
    d->h3_hits++;
    /* 04.68: TRUE frame-to-frame cadence across EVERY H3 hit. */
    if (d->last_h3_cv_lo != 0u) {
        uint32_t dt = now - d->last_h3_cv_lo;
        if (dt != 0u) {
            if (d->min_dt_20_all == 0u || dt < d->min_dt_20_all) {
                d->min_dt_20_all = dt;
            }
            d->diag_flags |= Z8P_NP2K_DIAG_H3_CADENCE;
        }
    }
    d->last_h3_cv_lo = now;
    if (np2k_ld64(np2k + Z8P_NP2K_OUT_20_OFF, &desc) == 0) return;
    if (np2k_ram_ok(desc, 0x10u) == 0) return;
    d->desc_20 = desc;
    np2k_dmb();
    if (np2k_ld16(desc, &raw_n) == 0) return;
    if (np2k_ld64(desc + 8u, &boxes) == 0) return;
    n = (uint32_t)raw_n;
    if (n > Z8P_NP2K_MAX_BOXES) n = Z8P_NP2K_MAX_BOXES;
    if (n > d->max_20_seen) d->max_20_seen = n;

    np2k_live_clear_boxes(lb);
    if (n != 0u && np2k_ram_ok2(boxes, 12ull * n) != 0) {
        lpub = n;
        /* Same richest-frame latch as 0x1F. */
        latch = (n >= d->last_20_count) ? 1u : 0u;
        for (i = 0u; i < n; i++) {
            if (np2k_cp2(b12, boxes + 12ull * i, 12u) == 0) {
                lb[i][0] = 0u;
                continue;
            }
            nz |= np2k_unpack_box12(b16, b12);
            np2k_stat_20(d, b16);
            /* 04.68 live fresh-frame buffer: separate from the latch. */
            np2k_live_box(lb[i], b16);
            if (latch != 0u) {
                uint32_t j;
                for (j = 0u; j < 16u; j++) d->last_20_boxes[i][j] = b16[j];
            }
        }
        if (latch != 0u) {
            uint32_t j;
            for (i = n; i < Z8P_NP2K_MAX_BOXES; i++) {
                for (j = 0u; j < 16u; j++) d->last_20_boxes[i][j] = 0u;
            }
            d->last_20_count = n;
        }
        if (nz != 0u) {
            d->h3_nonzero_hits++;
            d->diag_flags |= Z8P_NP2K_DIAG_20_SEEN;
            if (d->last_20_cv_lo != 0u) {
                uint32_t dt = now - d->last_20_cv_lo;
                if (dt != 0u && (d->min_dt_20 == 0u || dt < d->min_dt_20)) {
                    d->min_dt_20 = dt;
                }
            }
            d->last_20_cv_lo = now;
        }
    }
    /* n == 0 commits an empty fresh frame, never a stale eye. */
    np2k_live_publish(2u, z8p_read_cv(), lpub, lb);
    /* Zero *(u16*)desc so 0x40FE7EAC skips the Vehicle UI box-merge loop.
     * This is reached ONLY when is_np2k == 1; IPU 750/754/770 returned above. */
    (void)np2k_st16(desc, 0u);
}

/* ------------------------------------------------------------------ */
/* H1 @ 0x40FEBA20: native bitmask injector (zero Nikon calls!)        */
/* ------------------------------------------------------------------ */
void z8p_h1_safe_launch(uint64_t ctx, uint64_t x21)
{
    z8p_control_t *c = z8p_get_control();
    z8p_np2k_dual_t *d;
    uint64_t frame = 0ull, cfg = 0ull, np2k = Z8P_NP2K_CTX_VA, ptr0 = 0ull;
    uint32_t mode = 0u, mask = 0u, w = 0u, h = 0u;
    uint8_t pend = 0u, booted = 0u;

    if (c == 0) return;
    d = &c->np2k_dual;
    d->h1_hits++;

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

    /* Guard bit0: ctx itself. */
    if (np2k_ram_ok(ctx, 0x60u) == 0) {
        d->h1_fail_mask |= Z8P_NP2K_H1_FAIL_CTX;
        d->diag_flags |= Z8P_NP2K_DIAG_H1_FAILED;
        return;
    }
    /* Guard bit1: x21 (0xA03BD25D0 on real Z8, low/high RAM in tests). */
    if (np2k_ram_ok(x21, 0x1D54u) == 0) {
        d->h1_fail_mask |= Z8P_NP2K_H1_FAIL_X21;
        d->diag_flags |= Z8P_NP2K_DIAG_H1_FAILED;
        return;
    }
    /* Guard bit2: frame = *(u64*)(ctx + 0x58). */
    if (np2k_ld64(ctx + 0x58u, &frame) == 0 ||
        np2k_ram_ok(frame, 0x9E8u) == 0) {
        d->h1_last_frame = frame;
        d->h1_fail_mask |= Z8P_NP2K_H1_FAIL_FRAME;
        d->diag_flags |= Z8P_NP2K_DIAG_H1_FAILED;
        return;
    }
    d->h1_last_frame = frame;
    d->diag_flags |= Z8P_NP2K_DIAG_FRAME_SEEN;
    /* Verified 0x40FEC0A0 / 0x40FEA3B0: cfg = *(u64*)(frame + 0x9E0). */
    if (np2k_ld64(frame + 0x9E0ull, &cfg) == 0 ||
        np2k_ram_ok(cfg, 0x2C98u) == 0) {
        d->h1_last_cfg = cfg;
        d->h1_fail_mask |= Z8P_NP2K_H1_FAIL_CFG;
        d->diag_flags |= Z8P_NP2K_DIAG_H1_FAILED;
        return;
    }
    d->h1_last_cfg = cfg;
    d->diag_flags |= Z8P_NP2K_DIAG_CFG_SEEN;
    if (np2k_ld32(cfg + 0x2C94u, &mode) == 0 ||
        np2k_ld32(ctx + 0x28u, &mask) == 0) {
        d->h1_fail_mask |= Z8P_NP2K_H1_FAIL_MODE;
        d->diag_flags |= Z8P_NP2K_DIAG_H1_FAILED;
        return;
    }

    d->mode_2c94 = mode;
    d->mode_seen_mask |= (1u << (mode & 15u));
    d->ctx_mask = mask;

    /* Guard bit5: LiveView must be active. */
    if (c->r16.lv_on == 0u) {
        d->h1_fail_mask |= Z8P_NP2K_H1_FAIL_LV_OFF;
        d->diag_flags |= Z8P_NP2K_DIAG_H1_FAILED;
        return;
    }
    /* Guard bit6: np2k_ptr0 must itself be a valid aligned RAM pointer. */
    if (np2k_ram_ok(ptr0, 4u) == 0) {
        d->h1_fail_mask |= Z8P_NP2K_H1_FAIL_PTR0_BAD;
        d->diag_flags |= Z8P_NP2K_DIAG_H1_FAILED;
        return;
    }

    /* Inject the matching NeuPro-S bit into ctx+0x28 only when stock did NOT
     * already schedule a NeuPro-S job (bits 2/4) AND no conflicting IPU slot
     * shares the same 0xA03BD1DE8 descriptor (+0x3F0 for 0x1F/bit5, +0x5B8
     * for 0x20/bit3).  Nikon's own 0x40FEBC24 & 0x40FE9F8C then run ELF3 in
     * true hardware parallel with IPU and clear bits 2/4 if 0x1D is pending. */
    if (mode == 5u) {
        /* Bird mode: IPU 744 (bit 5 = 0x20) + NeuPro-S 0x20 Bird (bit 2 = 0x04). */
        if ((mask & 0x1Cu) == 0u) {
            mask |= 0x04u;
            (void)np2k_st32(ctx + 0x28u, mask);
            d->ctx_mask = mask;
            d->h1_launch_20++;
        }
    } else if (mode == 2u) {
        /* People mode: IPU 700 (bit 1 = 0x02) + NeuPro-S 0x1F People (bit 4 = 0x10). */
        if ((mask & 0x34u) == 0u) {
            mask |= 0x10u;
            (void)np2k_st32(ctx + 0x28u, mask);
            d->ctx_mask = mask;
            d->h1_launch_1f++;
        }
    } else if (mode == 1u && (mask & 0x14u) == 0u) {
        /* Auto mode fallback (if stock table omitted bits 2/4): alternate safely. */
        if ((d->h1_hits & 1u) == 0u && (mask & 0x34u) == 0u) {
            mask |= 0x10u;
            (void)np2k_st32(ctx + 0x28u, mask);
            d->ctx_mask = mask;
            d->h1_launch_1f++;
        } else if ((mask & 0x1Cu) == 0u) {
            mask |= 0x04u;
            (void)np2k_st32(ctx + 0x28u, mask);
            d->ctx_mask = mask;
            d->h1_launch_20++;
        }
    }
}

/* ================================================================== */
/* 04.68 direct CPU0 dual-skeleton AF fusion                           */
/* Pure GPR, zero integer division, zero NEON/FP.                      */
/* ================================================================== */
typedef struct np2k_fbox {
    uint32_t x, y, w, h, score, cls;
} np2k_fbox_t;

static uint32_t np2k_get16(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8);
}

static uint32_t np2k_get32(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static void np2k_set16(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8);
}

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

static int32_t np2k_abs32(int32_t v)
{
    return (v < 0) ? -v : v;
}

static int32_t np2k_clamp_i32(int32_t v, int32_t lo, int32_t hi)
{
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

/* Signed lead application with saturation at the sensor bounds. */
static uint32_t np2k_apply_lead(uint32_t v, int32_t lead, uint32_t hi)
{
    int32_t s = (int32_t)v + lead;
    if (s < 0) return 0u;
    if ((uint32_t)s > hi) return hi;
    return (uint32_t)s;
}

static uint32_t np2k_ms_ticks(const z8p_control_t *c, uint32_t ms)
{
    uint64_t f = (c != 0 && c->cntfrq != 0ull) ? c->cntfrq : 62500000ull;
    return (uint32_t)((((f * 4294967ull) + 2147483648ull) >> 32) *
                      (uint64_t)ms);
}

static void np2k_vel_lead_get(const z8p_np2k_vel_t *v,
                              uint32_t max_lx, uint32_t max_ly,
                              int32_t *lx, int32_t *ly)
{
    int32_t x = (v != 0 && v->valid != 0u) ? (v->vx >> 1) : 0;
    int32_t y = (v != 0 && v->valid != 0u) ? (v->vy >> 1) : 0;
    *lx = np2k_clamp_i32(x, -(int32_t)max_lx, (int32_t)max_lx);
    *ly = np2k_clamp_i32(y, -(int32_t)max_ly, (int32_t)max_ly);
}

/* Zero-division kinematic EMA.  Returns 1 when a new integration happened,
 * 0 when the <8 ms sample reused the existing velocity, and -1 when a reset
 * (scene cut / stale) zeroed the lead. */
static int np2k_vel_update(z8p_np2k_vel_t *v, const z8p_control_t *c,
                           uint32_t x, uint32_t y, uint64_t now,
                           uint32_t max_lx, uint32_t max_ly,
                           uint32_t observe_only, int32_t *lx, int32_t *ly)
{
    uint32_t dt, win_lo, win_hi;
    int32_t dx, dy;

    *lx = 0;
    *ly = 0;
    if (v == 0) return -1;
    win_lo = np2k_ms_ticks(c, 8u);
    win_hi = np2k_ms_ticks(c, 120u);
    if (v->valid == 0u || v->cv == 0ull) {
        v->vx = 0;
        v->vy = 0;
        v->last_x = x;
        v->last_y = y;
        v->cv = now;
        v->valid = 1u;
        return 1;
    }
    if (now <= v->cv) {
        dt = 0u;
    } else {
        uint64_t d64 = now - v->cv;
        dt = (d64 > 0xFFFFFFFFull) ? 0xFFFFFFFFu : (uint32_t)d64;
    }
    if (dt > win_hi || dt == 0u) {
        v->vx = 0;
        v->vy = 0;
        v->last_x = x;
        v->last_y = y;
        v->cv = now;
        return -1;
    }
    if (dt < win_lo) {
        if (observe_only == 0u) np2k_vel_lead_get(v, max_lx, max_ly, lx, ly);
        return 0;
    }

    dx = (int32_t)x - (int32_t)v->last_x;
    dy = (int32_t)y - (int32_t)v->last_y;
    if (np2k_abs32(dx) > 1600 || np2k_abs32(dy) > 1100) {
        v->vx = 0;
        v->vy = 0;
        v->last_x = x;
        v->last_y = y;
        v->cv = now;
        return -1;
    }
    if (np2k_abs32(dx) < 16) {
        v->vx = 0;
    } else if (v->vx != 0 && ((dx < 0) != (v->vx < 0))) {
        v->vx = dx >> 2;
    } else {
        v->vx = (v->vx + dx) >> 1;
    }
    if (np2k_abs32(dy) < 16) {
        v->vy = 0;
    } else if (v->vy != 0 && ((dy < 0) != (v->vy < 0))) {
        v->vy = dy >> 2;
    } else {
        v->vy = (v->vy + dy) >> 1;
    }
    v->vx = np2k_clamp_i32(v->vx, -(int32_t)(max_lx << 1),
                           (int32_t)(max_lx << 1));
    v->vy = np2k_clamp_i32(v->vy, -(int32_t)(max_ly << 1),
                           (int32_t)(max_ly << 1));
    v->last_x = x;
    v->last_y = y;
    v->cv = now;
    if (observe_only == 0u) np2k_vel_lead_get(v, max_lx, max_ly, lx, ly);
    return 1;
}

static void np2k_ppl_write_p0(uint8_t *rec, uint32_t x, uint32_t y,
                              uint32_t w, uint32_t h, uint32_t score)
{
    np2k_set16(rec + 0x24u, x);
    np2k_set16(rec + 0x26u, y);
    np2k_set16(rec + 0x28u, np2k_clamp32(w, 48u, 8255u));
    np2k_set16(rec + 0x2Au, np2k_clamp32(h, 48u, 5503u));
    np2k_set16(rec + 0x2Cu, np2k_clamp32(score, 420u, 999u));
    np2k_set16(rec + 0x2Eu, 0u);
}

static void np2k_ppl_clear_p4(uint8_t *rec)
{
    np2k_set16(rec + 0x7Eu, 1u);
}

static void np2k_recon_ppl(uint8_t *result, const z8p_np2k_live_t *live,
                           uint32_t seq)
{
    uint8_t *rec = result + 0x10u;
    uint32_t i;
    for (i = 0u; i < 0x100u; i++) rec[i] = live->saved_ppl_rec[i];
    np2k_set32(rec + 0x00u, seq);
    np2k_set32(rec + 0x14u, 1u);
    np2k_set32(rec + 0x18u, 1u);
    np2k_set32(result + 0x08u, 0x00010101u);
}

static void np2k_recon_bird(uint8_t *result, const z8p_np2k_live_t *live,
                            uint32_t seq)
{
    uint8_t *rec = result + 0x10u;
    uint32_t i;
    for (i = 0u; i < 0x100u; i++) rec[i] = live->saved_bird_rec[i];
    np2k_set32(rec + 0x00u, seq);
    np2k_set32(rec + 0x18u, 1u);
    np2k_set32(result + 0x08u, 0x00010101u);
}

/* ---- compact 3-tier pose solvers ---------------------------------- */
typedef struct np2k_pose {
    uint32_t tier;
    uint32_t ex, ey;
    uint32_t sc;
    uint32_t corr;
    uint32_t hx, hy, hw, hh;
    uint32_t has_head;
} np2k_pose_t;

static void np2k_pose_copy(np2k_pose_t *dst, const np2k_pose_t *src)
{
    dst->tier = src->tier;
    dst->ex = src->ex;
    dst->ey = src->ey;
    dst->sc = src->sc;
    dst->corr = src->corr;
    dst->hx = src->hx;
    dst->hy = src->hy;
    dst->hw = src->hw;
    dst->hh = src->hh;
    dst->has_head = src->has_head;
}

static int np2k_ppl_corr(const np2k_fbox_t *b, uint32_t n,
                         uint32_t x, uint32_t y, uint32_t radius,
                         uint32_t min_score, uint32_t head_min,
                         uint32_t *hx, uint32_t *hy,
                         uint32_t *hw, uint32_t *hh)
{
    uint32_t i, corr = 0u, best = 0u;
    for (i = 0u; i < n; i++) {
        uint32_t cls = b[i].cls;
        uint32_t ok = (cls == 9u || (cls >= 2u && cls <= 6u)) ? 1u : 0u;
        if (ok == 0u || b[i].score < min_score) continue;
        if (np2k_absdiff(b[i].x, x) + np2k_absdiff(b[i].y, y) > radius) continue;
        corr = 1u;
        if (cls == 9u && b[i].score >= head_min && b[i].score >= best) {
            best = b[i].score;
            *hx = b[i].x;
            *hy = b[i].y;
            *hw = b[i].w;
            *hh = b[i].h;
        }
    }
    return corr != 0u ? 1 : 0;
}

/* Full solver with independent upper/lower ROI radius so the P1 torso anchor
 * can use Nikon's exact [-1.10h .. +0.20h] window. */
static void np2k_ppl_pose_solve_win(const np2k_fbox_t *b, uint32_t n,
                                    uint32_t has_ref, uint32_t ref_x,
                                    uint32_t ref_y, uint32_t rx,
                                    uint32_t ry_lo, uint32_t ry_hi,
                                    np2k_pose_t *out)
{
    uint32_t i, j;
    uint32_t best = 0u, best_r = 0u, best_corr = 0u;
    uint32_t best_x = 0u, best_y = 0u, best_s = 0u;
    uint32_t best_hx = 0u, best_hy = 0u, best_hw = 0u, best_hh = 0u;
    uint32_t best_have = 0u;

    out->tier = 0u;
    out->ex = 0u;
    out->ey = 0u;
    out->sc = 0u;
    out->corr = 0u;
    out->hx = 0u;
    out->hy = 0u;
    out->hw = 0u;
    out->hh = 0u;
    out->has_head = 0u;

    /* Tier 1: direct eye. */
    for (i = 0u; i < n; i++) {
        uint32_t ex, ey, corr, rank, hx = 0u, hy = 0u, hw = 0u, hh = 0u;
        if (b[i].cls > 1u || b[i].score < 320u) continue;
        ex = z8p_np2k_map_x(b[i].x);
        ey = z8p_np2k_map_y(b[i].y);
        if (has_ref != 0u) {
            if (np2k_absdiff(ex, ref_x) > rx) continue;
            if (ey < ref_y) {
                if (ref_y - ey > ry_lo) continue;
            } else if (ey - ref_y > ry_hi) {
                continue;
            }
        }
        corr = (uint32_t)np2k_ppl_corr(b, n, b[i].x, b[i].y, 120u,
                                       340u, 360u, &hx, &hy, &hw, &hh);
        if (corr == 0u && b[i].score < 360u) continue;
        rank = b[i].score + ((corr != 0u) ? 60u : 0u);
        if (best == 0u || rank > best_r) {
            best = 1u;
            best_r = rank;
            best_corr = corr;
            best_x = ex;
            best_y = ey;
            best_s = b[i].score;
            best_have = (corr != 0u && hw != 0u) ? 1u : 0u;
            best_hx = hx;
            best_hy = hy;
            best_hw = hw;
            best_hh = hh;
        }
    }
    if (best != 0u) {
        out->tier = 1u;
        out->ex = best_x;
        out->ey = best_y;
        out->sc = best_s;
        out->corr = best_corr;
        out->has_head = best_have;
        if (best_have != 0u) {
            out->hx = z8p_np2k_map_x(best_hx);
            out->hy = z8p_np2k_map_y(best_hy);
            out->hw = z8p_np2k_map_x(best_hw);
            out->hh = z8p_np2k_map_y(best_hh);
        }
        return;
    }

    /* Tier 2: head box + nose/ear projection. */
    {
        uint32_t hb = 0u, hs = 0u, hbx = 0u, hby = 0u, hbw = 0u, hbh = 0u;
        for (i = 0u; i < n; i++) {
            uint32_t hx, hy, corr;
            if (b[i].cls != 9u || b[i].score < 380u) continue;
            hx = z8p_np2k_map_x(b[i].x);
            hy = z8p_np2k_map_y(b[i].y);
            if (has_ref != 0u &&
                (np2k_absdiff(hx, ref_x) > rx ||
                 np2k_absdiff(hy, ref_y) >
                     np2k_max32(ry_lo, ry_hi))) continue;
            corr = (uint32_t)np2k_ppl_corr(b, n, b[i].x, b[i].y, 96u,
                                           340u, 380u, &hbx, &hby,
                                           &hbw, &hbh);
            if (corr == 0u) continue;
            if (hb == 0u || b[i].score > hs) {
                hb = 1u;
                hs = b[i].score;
                hbx = b[i].x;
                hby = b[i].y;
                hbw = b[i].w;
                hbh = b[i].h;
            }
        }
        if (hb != 0u) {
            uint32_t has_nose = 0u, has_ear = 0u, nx = 0u, exy = 0u;
            uint32_t ns = 0u, es = 0u;
            for (i = 0u; i < n; i++) {
                if (b[i].score < 340u) continue;
                if (np2k_absdiff(b[i].x, hbx) +
                    np2k_absdiff(b[i].y, hby) > 96u) continue;
                if (b[i].cls == 2u && (has_nose == 0u || b[i].score > ns)) {
                    has_nose = 1u;
                    ns = b[i].score;
                    nx = b[i].x;
                } else if ((b[i].cls == 3u || b[i].cls == 4u) &&
                           (has_ear == 0u || b[i].score > es)) {
                    has_ear = 1u;
                    es = b[i].score;
                    exy = b[i].y;
                }
            }
            {
                uint32_t wx = (has_nose != 0u) ? ((nx + hbx) >> 1) : hbx;
                uint32_t wy;
                if (has_ear != 0u) {
                    wy = exy;
                } else if (hby > (hbh >> 3)) {
                    wy = hby - (hbh >> 3);
                } else {
                    wy = hby;
                }
                out->tier = 2u;
                out->ex = z8p_np2k_map_x(wx);
                out->ey = z8p_np2k_map_y(wy);
                out->sc = hs;
                out->corr = 1u;
                out->hx = z8p_np2k_map_x(hbx);
                out->hy = z8p_np2k_map_y(hby);
                out->hw = z8p_np2k_map_x(hbw);
                out->hh = z8p_np2k_map_y(hbh);
                out->has_head = 1u;
                if (has_ref != 0u &&
                    (np2k_absdiff(out->ex, ref_x) > rx ||
                     np2k_absdiff(out->ey, ref_y) >
                         np2k_max32(ry_lo, ry_hi))) {
                    out->tier = 0u;
                }
                if (out->tier != 0u) return;
            }
        }
    }

    /* Tier 3: shoulders -> neck-up head anchor. */
    {
        uint32_t best_pair = 0u, best_pair_s = 0u;
        for (i = 0u; i < n; i++) {
            if (b[i].cls != 5u || b[i].score < 420u) continue;
            for (j = 0u; j < n; j++) {
                uint32_t span, yspan, minsc, midx, midy, neck, py;
                uint32_t ex, ey;
                if (b[j].cls != 6u || b[j].score < 420u) continue;
                span = np2k_absdiff(b[i].x, b[j].x);
                if (span < 12u || span > 220u) continue;
                yspan = np2k_absdiff(b[i].y, b[j].y);
                if (yspan > np2k_max32(span, 48u)) continue;
                midx = (b[i].x + b[j].x) >> 1;
                midy = (b[i].y + b[j].y) >> 1;
                neck = (span * 140u) >> 8;
                if (neck < 12u) neck = 12u;
                if (neck > 72u) neck = 72u;
                py = (midy > neck) ? (midy - neck) : 0u;
                ex = z8p_np2k_map_x(midx);
                ey = z8p_np2k_map_y(py);
                if (has_ref != 0u &&
                    (np2k_absdiff(ex, ref_x) > rx ||
                     np2k_absdiff(ey, ref_y) >
                         np2k_max32(ry_lo, ry_hi))) continue;
                minsc = (b[i].score < b[j].score) ? b[i].score : b[j].score;
                if (best_pair == 0u || minsc > best_pair_s) {
                    best_pair = 1u;
                    best_pair_s = minsc;
                    out->ex = ex;
                    out->ey = ey;
                    out->sc = minsc;
                    out->hw = np2k_clamp32(z8p_np2k_map_x(span),
                                           180u, 2200u);
                    out->hh = out->hw;
                }
            }
        }
        if (best_pair != 0u) {
            out->tier = 3u;
            out->corr = 1u;
            out->hx = out->ex;
            out->hy = out->ey;
            out->has_head = 1u;
            return;
        }
    }
    out->tier = 0u;
}

/* Public-form contract: symmetric ROI. */
static void np2k_ppl_pose_solve(const np2k_fbox_t *b, uint32_t n,
                                uint32_t has_ref, uint32_t ref_x,
                                uint32_t ref_y, uint32_t rx, uint32_t ry,
                                np2k_pose_t *out)
{
    np2k_ppl_pose_solve_win(b, n, has_ref, ref_x, ref_y, rx, ry, ry, out);
}

static int np2k_bird_corr(const np2k_fbox_t *b, uint32_t n,
                          uint32_t x, uint32_t y, uint32_t radius,
                          uint32_t min_score)
{
    uint32_t i;
    for (i = 0u; i < n; i++) {
        uint32_t cls = b[i].cls;
        uint32_t ok = (cls == 2u || cls == 3u ||
                       cls == 4u || cls == 5u || cls == 7u) ? 1u : 0u;
        if (ok == 0u || b[i].score < min_score) continue;
        if (np2k_absdiff(b[i].x, x) + np2k_absdiff(b[i].y, y) <= radius) {
            return 1;
        }
    }
    return 0;
}

static void np2k_bird_pose_solve(const np2k_fbox_t *b, uint32_t n,
                                 uint32_t has_ref, uint32_t ref_x,
                                 uint32_t ref_y, uint32_t rx_tight,
                                 uint32_t ry_tight, uint32_t rx_wide,
                                 uint32_t ry_wide, np2k_pose_t *out)
{
    uint32_t i;
    uint32_t best = 0u, best_s = 0u, best_x = 0u, best_y = 0u;
    uint32_t best_corr = 0u;

    out->tier = 0u;
    out->ex = 0u;
    out->ey = 0u;
    out->sc = 0u;
    out->corr = 0u;
    out->hx = 0u;
    out->hy = 0u;
    out->hw = 0u;
    out->hh = 0u;
    out->has_head = 0u;

    for (i = 0u; i < n; i++) {
        uint32_t ex, ey, corr, rx, ry;
        if (b[i].cls > 1u || b[i].score < 360u) continue;
        ex = z8p_np2k_map_x(b[i].x);
        ey = z8p_np2k_map_y(b[i].y);
        corr = (uint32_t)np2k_bird_corr(b, n, b[i].x, b[i].y, 90u, 340u);
        rx = (corr != 0u) ? rx_wide : rx_tight;
        ry = (corr != 0u) ? ry_wide : ry_tight;
        if (has_ref != 0u &&
            (np2k_absdiff(ex, ref_x) > rx ||
             np2k_absdiff(ey, ref_y) > ry)) continue;
        if (best == 0u || b[i].score > best_s) {
            best = 1u;
            best_s = b[i].score;
            best_x = ex;
            best_y = ey;
            best_corr = corr;
        }
    }
    if (best != 0u) {
        out->tier = 1u;
        out->ex = best_x;
        out->ey = best_y;
        out->sc = best_s;
        out->corr = best_corr;
        return;
    }

    /* Tier 2: beak + crown, geometric eye line. */
    {
        uint32_t has_b = 0u, has_c = 0u, bx = 0u, by = 0u, bs = 0u;
        uint32_t cx = 0u, cy = 0u, cs = 0u;
        for (i = 0u; i < n; i++) {
            if (b[i].score < 380u) continue;
            if (b[i].cls == 2u) {
                if (has_b == 0u || b[i].score > bs) {
                    has_b = 1u; bx = b[i].x; by = b[i].y; bs = b[i].score;
                }
            } else if (b[i].cls == 3u) {
                if (has_c == 0u || b[i].score > cs) {
                    has_c = 1u; cx = b[i].x; cy = b[i].y; cs = b[i].score;
                }
            }
        }
        if (has_b != 0u && has_c != 0u &&
            np2k_absdiff(bx, cx) + np2k_absdiff(by, cy) <= 45u) {
            uint32_t wx = ((3u * cx + 2u * bx) * 51u) >> 8;
            uint32_t wy = ((3u * cy + 2u * by) * 51u) >> 8;
            uint32_t ex = z8p_np2k_map_x(wx);
            uint32_t ey = z8p_np2k_map_y(wy);
            if (has_ref == 0u ||
                (np2k_absdiff(ex, ref_x) <= rx_wide &&
                 np2k_absdiff(ey, ref_y) <= ry_wide)) {
                out->tier = 2u;
                out->ex = ex;
                out->ey = ey;
                out->sc = (bs < cs) ? bs : cs;
                out->corr = 1u;
                return;
            }
        }
    }

    /* Tier 3a: crown corroborated by wing/body. */
    {
        uint32_t best_c = 0u, bx = 0u, by = 0u, bs = 0u;
        for (i = 0u; i < n; i++) {
            uint32_t ex, ey;
            if (b[i].cls != 3u || b[i].score < 440u) continue;
            ex = z8p_np2k_map_x(b[i].x);
            ey = z8p_np2k_map_y(b[i].y);
            if (has_ref != 0u &&
                (np2k_absdiff(ex, ref_x) > rx_wide ||
                 np2k_absdiff(ey, ref_y) > ry_wide)) continue;
            if (np2k_bird_corr(b, n, b[i].x, b[i].y, 120u, 360u) == 0) continue;
            if (best_c == 0u || b[i].score > bs) {
                best_c = 1u; bx = ex; by = ey; bs = b[i].score;
            }
        }
        if (best_c != 0u) {
            out->tier = 3u;
            out->ex = bx;
            out->ey = by;
            out->sc = bs;
            out->corr = 1u;
            return;
        }
    }

    /* Tier 3b: beak biased 25% toward bird_body. */
    {
        uint32_t has_b = 0u, has_body = 0u, bx = 0u, by = 0u, bs = 0u;
        uint32_t ox = 0u, oy = 0u, os = 0u;
        for (i = 0u; i < n; i++) {
            if (b[i].score < 400u) continue;
            if (b[i].cls == 2u) {
                if (has_b == 0u || b[i].score > bs) {
                    has_b = 1u; bx = b[i].x; by = b[i].y; bs = b[i].score;
                }
            } else if (b[i].cls == 7u) {
                if (has_body == 0u || b[i].score > os) {
                    has_body = 1u; ox = b[i].x; oy = b[i].y; os = b[i].score;
                }
            }
        }
        if (has_b != 0u && has_body != 0u &&
            np2k_absdiff(bx, ox) + np2k_absdiff(by, oy) <= 90u) {
            uint32_t wx = (3u * bx + ox) >> 2;
            uint32_t wy = (3u * by + oy) >> 2;
            uint32_t ex = z8p_np2k_map_x(wx);
            uint32_t ey = z8p_np2k_map_y(wy);
            if (has_ref == 0u ||
                (np2k_absdiff(ex, ref_x) <= rx_wide &&
                 np2k_absdiff(ey, ref_y) <= ry_wide)) {
                out->tier = 3u;
                out->ex = ex;
                out->ey = ey;
                out->sc = (bs < os) ? bs : os;
                out->corr = 1u;
                return;
            }
        }
    }
    out->tier = 0u;
}

static z8p_np2k_live_t *np2k_live_ready(void)
{
    z8p_np2k_live_t *live = z8p_np2k_live();
    uint32_t i;

    if (live == 0) return 0;
    if (live->magic != Z8P_NP2K_LIVE_MAGIC) {
        for (i = 0u; i < sizeof(*live); i++) {
            ((uint8_t *)(void *)live)[i] = 0u;
        }
        live->magic = Z8P_NP2K_LIVE_MAGIC;
    }
    return live;
}

static int np2k_fresh(const z8p_control_t *c, uint64_t cv, uint32_t ms)
{
    uint64_t f, fresh, skew;
    if (cv == 0ull) return 0;
    f = (c != 0 && c->cntfrq != 0ull) ? c->cntfrq : 62500000ull;
    fresh = (((f * 4294967ull) + 2147483648ull) >> 32) * (uint64_t)ms;
    skew = z8p_skew_ticks(f);
    return z8p_age_ok(z8p_read_cv(), cv, fresh, skew);
}

static int np2k_snap_boxes(const z8p_control_t *c, uint32_t which,
                           np2k_fbox_t out[Z8P_NP2K_MAX_BOXES],
                           uint32_t *n_out)
{
    z8p_np2k_live_t *live = z8p_np2k_live();
    uint32_t s1, s2, n, i, j;
    uint64_t cv;

    *n_out = 0u;
    if (live == 0 || live->magic != Z8P_NP2K_LIVE_MAGIC) return 0;
    s1 = (which == 1u) ? live->seq_1f : live->seq_20;
    if ((s1 & 1u) != 0u) return 0;
    np2k_dmb();
    cv = (which == 1u) ? live->cv_1f : live->cv_20;
    n = (which == 1u) ? live->n_1f : live->n_20;
    if (n > Z8P_NP2K_MAX_BOXES) n = Z8P_NP2K_MAX_BOXES;
    for (i = 0u; i < n; i++) {
        for (j = 0u; j < 6u; j++) {
            uint16_t v = (which == 1u) ? live->boxes_1f[i][j]
                                       : live->boxes_20[i][j];
            if (j == 0u) out[i].x = v;
            else if (j == 1u) out[i].y = v;
            else if (j == 2u) out[i].w = v;
            else if (j == 3u) out[i].h = v;
            else if (j == 4u) out[i].score = v;
            else out[i].cls = v;
        }
    }
    np2k_dmb();
    s2 = (which == 1u) ? live->seq_1f : live->seq_20;
    if (s1 != s2 || (s2 & 1u) != 0u) return 0;
    if (n != 0u && np2k_fresh(c, cv, 90u) == 0) return 0;
    *n_out = n;
    return 1;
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

/* Nikon writes flag==1 on empty P0..P4 slots. */
static int np2k_is_idle_bg(const uint8_t *result)
{
    const uint8_t *rec = result + 0x10u;
    return (np2k_get32(rec + 0x14u) == 6u &&
            np2k_get32(rec + 0x18u) == 0u &&
            np2k_get32(rec + 0x10u) == 7u) ? 1 : 0;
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

static uint32_t np2k_ppl_eye_width(uint32_t aw, uint32_t aslot)
{
    uint32_t ew = (aslot == 0u) ? ((aw * 43u) >> 8) : (aw >> 3);
    return np2k_clamp32(ew, 48u, 256u);
}

static void np2k_write_p4(uint8_t *rec, uint32_t ex, uint32_t ey,
                          uint32_t ew, uint32_t score)
{
    volatile uint32_t *p4 = (volatile uint32_t *)(void *)(rec + 0x74u);
    uint32_t h = ew;
    uint32_t sc = np2k_clamp32(score, 420u, 999u);
    p4[0] = (ex & 0xFFFFu) | ((ey & 0xFFFFu) << 16);
    p4[1] = (ew & 0xFFFFu) | ((h & 0xFFFFu) << 16);
    p4[2] = (sc & 0xFFFFu);
    np2k_dmb();
}

/* ---- People 0x1F Skeleton-Master direct fusion -------------------- */
static __attribute__((noinline)) int np2k_ppl_cold_eye(const np2k_fbox_t *b, uint32_t n, np2k_pose_t *out)
{
    uint32_t i, best = 0u, bs = 0u, bx = 0u, by = 0u;
    uint32_t hx = 0u, hy = 0u, hw = 0u, hh = 0u, have = 0u;

    for (i = 0u; i < n; i++) {
        uint32_t j, corr = 0u, thx = 0u, thy = 0u, thw = 0u, thh = 0u;
        if (b[i].cls > 1u || b[i].score < 460u) continue;
        for (j = 0u; j < n; j++) {
            uint32_t cls = b[j].cls, need, ok = 0u;
            if (np2k_absdiff(b[j].x, b[i].x) +
                np2k_absdiff(b[j].y, b[i].y) > 96u) continue;
            if (cls == 9u) {
                need = 400u;
                if (b[j].score >= need) {
                    ok = 1u;
                    if (thw == 0u || b[j].score >= bs) {
                        thx = b[j].x; thy = b[j].y;
                        thw = b[j].w; thh = b[j].h;
                    }
                }
            } else if (cls == 2u) {
                need = 400u;
                if (b[j].score >= need) ok = 1u;
            } else if (cls == 5u || cls == 6u) {
                need = 420u;
                if (b[j].score >= need) ok = 1u;
            } else {
                continue;
            }
            if (ok != 0u) corr = 1u;
        }
        if (corr == 0u) continue;
        if (best == 0u || b[i].score > bs) {
            best = 1u;
            bs = b[i].score;
            bx = z8p_np2k_map_x(b[i].x);
            by = z8p_np2k_map_y(b[i].y);
            have = 0u;
            if (thw != 0u) {
                hx = z8p_np2k_map_x(thx);
                hy = z8p_np2k_map_y(thy);
                hw = z8p_np2k_map_x(thw);
                hh = z8p_np2k_map_y(thh);
                have = 1u;
            }
        }
    }
    if (best == 0u) {
        out->tier = 0u;
        return 0;
    }
    out->tier = 1u;
    out->ex = bx;
    out->ey = by;
    out->sc = bs;
    out->corr = 1u;
    out->has_head = have;
    out->hx = have ? hx : bx;
    out->hy = have ? hy : by;
    out->hw = have ? hw : 384u;
    out->hh = have ? hh : 384u;
    return 1;
}

int z8p_np2k_people_fuse(z8p_control_t *c, uint8_t *result)
{
    z8p_np2k_live_t *live;
    z8p_np2k_fuse_stats_t *st;
    z8p_np2k_skm_stats_t *skm;
    np2k_fbox_t b[Z8P_NP2K_MAX_BOXES];
    np2k_pose_t pose;
    uint8_t *rec;
    uint64_t now;
    uint32_t cls, valid, mode, n = 0u, i;
    uint32_t acx = 0u, acy = 0u, aw = 0u, ah = 0u, ascore = 0u, aslot = 0u;
    uint32_t rec_score, eff, speed, divd;
    uint32_t native_cx = 0u, native_cy = 0u, nw = 0u, nh = 0u, ns = 0u;
    int32_t lx = 0, ly = 0;

    if (c == 0 || result == 0) return 0;
    live = np2k_live_ready();
    if (live == 0) return 0;
    st = &live->fuse;
    skm = &live->skm;
    st->ppl_calls++;
    now = z8p_read_cv();

    rec = result + 0x10u;
    cls = np2k_get32(rec + 0x14u);
    valid = np2k_get32(rec + 0x18u);
    mode = np2k_get32(result);

    /* ---------------- active People record ---------------- */
    if (cls == 1u && valid != 0u) {
        rec_score = np2k_get16(rec + 0x1Cu);
        for (i = 0u; i < 0x100u; i++) live->saved_ppl_rec[i] = rec[i];
        live->saved_ppl_cv = now;
        live->saved_ppl_bridge_run = 0u;
        live->saved_ppl_cold_run = 0u;
        live->saved_ppl_has_tmpl = 1u;

        /* Nikon already produced a native P4/P3 eye. */
        if (np2k_ppl_native_eye(rec, 0x74u, &native_cx, &native_cy,
                                &nw, &nh, &ns) != 0 ||
            np2k_ppl_native_eye(rec, 0x60u, &native_cx, &native_cy,
                                &nw, &nh, &ns) != 0) {
            int32_t take = 0;
            uint32_t have_eye = 0u, ex = 0u, ey = 0u, escore = 0u;
            live->saved_ppl_valid = 1u;
            live->saved_ppl_cx = (uint16_t)native_cx;
            live->saved_ppl_cy = (uint16_t)native_cy;
            if (np2k_snap_boxes(c, 1u, b, &n) != 0 && n != 0u) {
                np2k_ppl_pose_solve(b, n, 1u, native_cx, native_cy,
                                    2200u, 1600u, &pose);
                if (pose.tier == 1u && pose.corr != 0u && pose.sc >= 400u) {
                    have_eye = 1u;
                    ex = pose.ex;
                    ey = pose.ey;
                    escore = pose.sc;
                }
            }
            if (have_eye != 0u) {
                speed = (uint32_t)(np2k_abs32(live->vel_ppl.vx) +
                                   np2k_abs32(live->vel_ppl.vy));
                divd = np2k_absdiff(ex, native_cx) +
                       np2k_absdiff(ey, native_cy);
                if ((speed >= 70u && divd >= 140u) ||
                    (divd >= 320u && escore >= 460u)) {
                    take = 1;
                }
            }
            if (take != 0) {
                uint32_t ew = np2k_clamp32(nw, 48u, 256u);
                uint32_t sc = np2k_max32(rec_score, escore);
                (void)np2k_vel_update(&live->vel_ppl, c, ex, ey, now,
                                      180u, 120u, 0u, &lx, &ly);
                ex = np2k_apply_lead(ex, lx, 8255u);
                ey = np2k_apply_lead(ey, ly, 5503u);
                np2k_write_p4(rec, ex, ey, ew, sc);
                live->saved_ppl_cx = (uint16_t)ex;
                live->saved_ppl_cy = (uint16_t)ey;
                skm->ppl_master_takeover++;
                if (lx != 0 || ly != 0) skm->ppl_vel_lead++;
                skm->last_ppl_vxy = speed;
                st->ppl_last_eye_xy = ex | (ey << 16);
                st->ppl_last_eye_score = escore;
                np2k_dmb();
                return 1;
            }
            (void)np2k_vel_update(&live->vel_ppl, c, native_cx, native_cy,
                                  now, 180u, 120u, 1u, &lx, &ly);
            skm->last_ppl_vxy = (uint32_t)(np2k_abs32(live->vel_ppl.vx) +
                                           np2k_abs32(live->vel_ppl.vy));
            st->ppl_yield_native++;
            return 0;
        }

        if (np2k_ppl_anchor(rec, &acx, &acy, &aw, &ah, &ascore,
                            &aslot) == 0) {
            skm->ppl_rej_anchor++;
            st->ppl_reject_gate++;
            return 0;
        }
        if (aslot != 0u && aslot != 1u) {
            skm->ppl_rej_anchor++;
            st->ppl_reject_gate++;
            return 0;
        }
        eff = np2k_max32(rec_score, ascore);
        if (eff < 150u) {
            skm->ppl_rej_anchor++;
            st->ppl_reject_gate++;
            return 0;
        }
        live->saved_ppl_valid = 1u;
        live->saved_ppl_cx = (uint16_t)acx;
        live->saved_ppl_cy = (uint16_t)acy;
        if (np2k_snap_boxes(c, 1u, b, &n) == 0 || n == 0u) {
            skm->ppl_rej_stale++;
            st->ppl_reject_gate++;
            return 0;
        }
        st->ppl_fresh_1f++;

        speed = (uint32_t)(np2k_abs32(live->vel_ppl.vx) +
                           np2k_abs32(live->vel_ppl.vy));
        if (aslot == 0u) {
            np2k_ppl_pose_solve(b, n, 1u, acx, acy,
                                (aw * 218u) >> 8, (ah * 179u) >> 8, &pose);
        } else {
            np2k_ppl_pose_solve_win(b, n, 1u, acx, acy,
                                    (aw * 192u) >> 8,
                                    (ah * 282u) >> 8,
                                    (ah * 51u) >> 8, &pose);
        }
        if (pose.tier == 0u && speed >= 70u) {
            np2k_pose_t wp;
            if (aslot == 0u) {
                np2k_ppl_pose_solve(b, n, 1u, acx, acy,
                                    (aw * 282u) >> 8,
                                    (ah * 230u) >> 8, &wp);
            } else {
                np2k_ppl_pose_solve_win(b, n, 1u, acx, acy,
                                        (aw * 282u) >> 8,
                                        (ah * 282u) >> 8,
                                        (ah * 51u) >> 8, &wp);
            }
            if (wp.tier == 1u && wp.corr != 0u) np2k_pose_copy(&pose, &wp);
        }
        if (pose.tier == 0u) {
            skm->ppl_rej_roi++;
            st->ppl_reject_gate++;
            return 0;
        }

        if (pose.tier == 1u || pose.tier == 2u) {
            uint32_t ew = np2k_ppl_eye_width(aw, aslot);
            uint32_t sc = np2k_max32(rec_score, pose.sc);
            (void)np2k_vel_update(&live->vel_ppl, c, pose.ex, pose.ey, now,
                                  180u, 120u, 0u, &lx, &ly);
            pose.ex = np2k_apply_lead(pose.ex, lx, 8255u);
            pose.ey = np2k_apply_lead(pose.ey, ly, 5503u);
            if (lx != 0 || ly != 0) skm->ppl_vel_lead++;
            np2k_write_p4(rec, pose.ex, pose.ey, ew, sc);
            if (pose.tier == 1u) {
                st->ppl_synth_p4++;
            } else {
                skm->ppl_tier2_head++;
                if (aslot == 1u && pose.has_head != 0u) {
                    np2k_ppl_write_p0(rec, pose.hx, pose.hy,
                                      pose.hw, pose.hh, pose.sc);
                }
            }
            live->saved_ppl_cx = (uint16_t)pose.ex;
            live->saved_ppl_cy = (uint16_t)pose.ey;
        } else {
            np2k_ppl_write_p0(rec, pose.ex, pose.ey,
                              pose.hw, pose.hh, pose.sc);
            skm->ppl_tier3_shldr++;
            st->ppl_head_promote++;
            live->saved_ppl_cx = (uint16_t)pose.ex;
            live->saved_ppl_cy = (uint16_t)pose.ey;
        }
        skm->last_ppl_vxy = (uint32_t)(np2k_abs32(live->vel_ppl.vx) +
                                       np2k_abs32(live->vel_ppl.vy));
        st->ppl_last_eye_xy = pose.ex | (pose.ey << 16);
        st->ppl_last_eye_score = pose.sc;
        np2k_dmb();
        return 1;
    }

    /* ------- persistent People skeleton lock / cold peek-out ------- */
    if (!(mode == 0u ||
          (mode == 1u && c->np2k_dual.mode_2c94 == 2u))) {
        skm->ppl_rej_mode++;
        st->ppl_reject_gate++;
        return 0;
    }
    if (np2k_is_idle_bg(result) == 0 && valid != 0u) {
        st->ppl_reject_gate++;
        return 0;
    }

    if (live->saved_ppl_valid != 0u &&
        live->saved_ppl_bridge_run < 30u &&
        np2k_fresh(c, live->saved_ppl_cv, 1000u) != 0) {
        uint32_t seq, accept = 0u, tier = 0u;
        uint32_t pred_x, pred_y, hx = 0u, hy = 0u, hw = 0u, hh = 0u;
        if (np2k_snap_boxes(c, 1u, b, &n) == 0 || n == 0u) {
            skm->ppl_rej_stale++;
            st->ppl_reject_gate++;
            return 0;
        }
        np2k_vel_lead_get(&live->vel_ppl, 180u, 120u, &lx, &ly);
        pred_x = np2k_apply_lead(live->saved_ppl_cx, lx, 8255u);
        pred_y = np2k_apply_lead(live->saved_ppl_cy, ly, 5503u);
        np2k_ppl_pose_solve(b, n, 1u, pred_x, pred_y, 3600u, 2400u, &pose);
        if (pose.tier == 1u && pose.corr != 0u && pose.sc >= 380u) {
            accept = 1u;
            tier = 1u;
        } else if (pose.tier == 2u && pose.corr != 0u && pose.sc >= 400u) {
            accept = 1u;
            tier = 2u;
        } else if (pose.tier == 3u && pose.sc >= 440u) {
            accept = 1u;
            tier = 3u;
        }
        if (accept == 0u) {
            skm->ppl_rej_roi++;
            st->ppl_reject_gate++;
            return 0;
        }
        seq = np2k_get32(result + 0x04u);
        np2k_recon_ppl(result, live, seq);
        rec = result + 0x10u;
        if (tier != 3u) {
            (void)np2k_vel_update(&live->vel_ppl, c, pose.ex, pose.ey, now,
                                  180u, 120u, 0u, &lx, &ly);
            pose.ex = np2k_apply_lead(pose.ex, lx, 8255u);
            pose.ey = np2k_apply_lead(pose.ey, ly, 5503u);
            if (lx != 0 || ly != 0) skm->ppl_vel_lead++;
            np2k_write_p4(rec, pose.ex, pose.ey,
                          (tier == 2u) ? np2k_clamp32(pose.hw, 48u, 256u)
                                       : 64u, pose.sc);
            if (pose.has_head != 0u) {
                hx = pose.hx; hy = pose.hy;
                hw = pose.hw; hh = pose.hh;
            } else {
                hx = pose.ex; hy = pose.ey; hw = 384u; hh = 384u;
            }
            np2k_ppl_write_p0(rec, hx, hy, hw, hh, pose.sc);
            live->saved_ppl_cv = now;
            if (tier == 2u) skm->ppl_tier2_head++;
        } else {
            np2k_ppl_clear_p4(rec);
            np2k_ppl_write_p0(rec, pose.ex, pose.ey,
                              pose.hw, pose.hh, pose.sc);
            skm->ppl_tier3_shldr++;
        }
        live->saved_ppl_cx = (uint16_t)pose.ex;
        live->saved_ppl_cy = (uint16_t)pose.ey;
        live->saved_ppl_bridge_run++;
        st->ppl_bridge_drop++;
        st->ppl_fresh_1f++;
        if (mode == 1u) skm->ppl_bridge_m1++;
        st->ppl_last_eye_xy = pose.ex | (pose.ey << 16);
        st->ppl_last_eye_score = pose.sc;
        np2k_dmb();
        return 1;
    }

    {
        uint32_t cv_fresh = np2k_fresh(c, live->saved_ppl_cv, 1000u);
        if (live->saved_ppl_has_tmpl != 0u &&
            live->saved_ppl_cold_run < 12u &&
            (live->saved_ppl_valid == 0u || cv_fresh == 0)) {
            uint32_t seq;
            if (np2k_snap_boxes(c, 1u, b, &n) == 0 || n == 0u) {
                skm->ppl_rej_stale++;
                st->ppl_reject_gate++;
                return 0;
            }
            if (np2k_ppl_cold_eye(b, n, &pose) == 0) {
                skm->ppl_rej_bridge++;
                st->ppl_reject_gate++;
                return 0;
            }
            seq = np2k_get32(result + 0x04u);
            np2k_recon_ppl(result, live, seq);
            rec = result + 0x10u;
            (void)np2k_vel_update(&live->vel_ppl, c, pose.ex, pose.ey, now,
                                  180u, 120u, 0u, &lx, &ly);
            pose.ex = np2k_apply_lead(pose.ex, lx, 8255u);
            pose.ey = np2k_apply_lead(pose.ey, ly, 5503u);
            np2k_write_p4(rec, pose.ex, pose.ey, 64u, pose.sc);
            if (pose.has_head != 0u) {
                np2k_ppl_write_p0(rec, pose.hx, pose.hy,
                                  pose.hw, pose.hh, pose.sc);
            } else {
                np2k_ppl_write_p0(rec, pose.ex, pose.ey, 384u, 384u,
                                  pose.sc);
            }
            live->saved_ppl_cx = (uint16_t)pose.ex;
            live->saved_ppl_cy = (uint16_t)pose.ey;
            live->saved_ppl_valid = 1u;
            live->saved_ppl_cv = now;
            live->saved_ppl_cold_run++;
            live->saved_ppl_bridge_run = 0u;
            skm->ppl_cold_peek++;
            st->ppl_fresh_1f++;
            st->ppl_last_eye_xy = pose.ex | (pose.ey << 16);
            st->ppl_last_eye_score = pose.sc;
            np2k_dmb();
            return 1;
        }
    }
    if (live->saved_ppl_valid != 0u) skm->ppl_rej_stale++;
    st->ppl_reject_gate++;
    return 0;
}

/* ---- Bird 0x20 Skeleton-Master direct fusion ---------------------- */
int z8p_np2k_bird_fuse(z8p_control_t *c, uint8_t *result)
{
    z8p_np2k_live_t *live;
    z8p_np2k_fuse_stats_t *st;
    z8p_np2k_skm_stats_t *skm;
    np2k_fbox_t b[Z8P_NP2K_MAX_BOXES];
    np2k_pose_t pose;
    uint8_t *rec;
    uint64_t now;
    uint32_t mode, cls, n = 0u, i;
    uint32_t cur_cx = 0u, cur_cy = 0u, cur_w = 0u, cur_h = 0u;
    uint32_t cur_score = 0u, cur_src = Z8P_AF_SRC_P3, p0_small = 0u;
    uint32_t seq = 0u, rx_tight, ry_tight, rx_wide, ry_wide;
    int active = 0, tiny_bird = 0;
    int32_t lx = 0, ly = 0;

    if (c == 0 || result == 0) return 0;
    live = np2k_live_ready();
    if (live == 0) return 0;
    st = &live->fuse;
    skm = &live->skm;
    st->bird_calls++;
    now = z8p_read_cv();

    mode = np2k_get32(result);
    rec = result + 0x10u;
    cls = np2k_get32(rec + 0x14u);
    if (mode == 2u) {
        uint16_t ax = 0u, ay = 0u, aw = 0u, ah = 0u;
        active = z8p_af_is_active(result, &ax, &ay, &aw, &ah,
                                  &cur_score, &seq, &cur_src, &p0_small);
        cur_cx = ax; cur_cy = ay; cur_w = aw; cur_h = ah;
    } else if (mode == 1u) {
        if (cls == 2u) {
            uint16_t ax = 0u, ay = 0u, aw = 0u, ah = 0u;
            active = z8p_r19_animal_is_active(result, &ax, &ay, &aw, &ah,
                                              &cur_score, &cur_src, &seq);
            cur_cx = ax; cur_cy = ay; cur_w = aw; cur_h = ah;
            p0_small = (aw >= 48u && aw <= Z8P_AF_P0_MAX_W &&
                        ah >= 48u && ah <= Z8P_AF_P0_MAX_H) ? 1u : 0u;
        }
        if (active == 0 && c->np2k_dual.mode_2c94 != 5u) {
            skm->bird_tier3_hold += 0u;
            st->bird_reject_gate++;
            return 0;
        }
    } else {
        st->bird_reject_gate++;
        return 0;
    }

    if (active != 0 && cur_w != 0u && cur_h != 0u) {
        for (i = 0u; i < 0x100u; i++) live->saved_bird_rec[i] = rec[i];
        live->saved_bird_valid = 1u;
        live->saved_bird_bridge_run = 0u;
        live->saved_bird_cv = now;
        live->saved_bird_cx = (uint16_t)cur_cx;
        live->saved_bird_cy = (uint16_t)cur_cy;
        live->saved_bird_mode = mode;
        if (np2k_snap_boxes(c, 2u, b, &n) == 0 || n == 0u) {
            st->bird_reject_gate++;
            return 0;
        }
        st->bird_fresh_20++;
        tiny_bird = (cur_w < 320u && cur_h < 320u) ? 1 : 0;
        rx_tight = (cur_w * 179u) >> 8;
        ry_tight = (cur_h * 179u) >> 8;
        if (tiny_bird != 0) {
            rx_wide = rx_tight;
            ry_wide = ry_tight;
        } else {
            rx_wide = np2k_max32((cur_w * 320u) >> 8, 600u);
            ry_wide = np2k_max32((cur_h * 320u) >> 8, 480u);
        }
        np2k_bird_pose_solve(b, n, 1u, cur_cx, cur_cy,
                             rx_tight, ry_tight, rx_wide, ry_wide, &pose);
        if (pose.tier == 0u) {
            st->bird_reject_gate++;
            return 0;
        }
        if (np2k_absdiff(pose.ex, cur_cx) > rx_tight ||
            np2k_absdiff(pose.ey, cur_cy) > ry_tight) {
            skm->bird_wide_roi++;
        }
        if (pose.tier == 2u) skm->bird_tier2_geom++;
        if (pose.tier == 3u) skm->bird_tier3_hold++;
        (void)np2k_vel_update(&live->vel_bird, c, pose.ex, pose.ey, now,
                              180u, 120u, 0u, &lx, &ly);
        pose.ex = np2k_apply_lead(pose.ex, lx, 8255u);
        pose.ey = np2k_apply_lead(pose.ey, ly, 5503u);
        {
            uint32_t rx = (pose.corr != 0u) ? rx_wide : rx_tight;
            uint32_t ry = (pose.corr != 0u) ? ry_wide : ry_tight;
            uint32_t lo = (cur_cx > rx) ? cur_cx - rx : 0u;
            uint32_t hi = (cur_cx + rx < 8255u) ? cur_cx + rx : 8255u;
            if (pose.ex < lo) pose.ex = lo;
            if (pose.ex > hi) pose.ex = hi;
            lo = (cur_cy > ry) ? cur_cy - ry : 0u;
            hi = (cur_cy + ry < 5503u) ? cur_cy + ry : 5503u;
            if (pose.ey < lo) pose.ey = lo;
            if (pose.ey > hi) pose.ey = hi;
        }
        if (lx != 0 || ly != 0) skm->bird_vel_lead++;
        skm->last_bird_vxy = (uint32_t)(np2k_abs32(live->vel_bird.vx) +
                                        np2k_abs32(live->vel_bird.vy));
        st->bird_last_eye_xy = pose.ex | (pose.ey << 16);
        st->bird_last_eye_score = pose.sc;

        if (mode == 1u && cls == 2u) {
            uint32_t ew = np2k_get16(rec + 0x78u);
            uint32_t eh = np2k_get16(rec + 0x7Au);
            uint32_t ef = np2k_get16(rec + 0x7Eu);
            if (ef == 0u && ew > 0u && eh > 0u) {
                np2k_set16(rec + 0x74u, pose.ex);
                np2k_set16(rec + 0x76u, pose.ey);
                np2k_set16(rec + 0x78u, ew);
                np2k_set16(rec + 0x7Au, eh);
            } else {
                uint32_t syn_w = np2k_clamp32((cur_w * 43u) >> 8,
                                              48u, 220u);
                uint32_t syn_s = np2k_clamp32(
                    np2k_max32(cur_score, pose.sc), 420u, 999u);
                np2k_set16(rec + 0x74u, pose.ex);
                np2k_set16(rec + 0x76u, pose.ey);
                np2k_set16(rec + 0x78u, syn_w);
                np2k_set16(rec + 0x7Au, syn_w);
                np2k_set16(rec + 0x7Cu, syn_s);
                np2k_set16(rec + 0x7Eu, 0u);
                skm->bird_p4_synth++;
                if (cur_src == Z8P_AF_SRC_P1_ANIMAL) {
                    uint32_t pw = np2k_clamp32(cur_w >> 1, 96u, 1200u);
                    np2k_set16(rec + 0x24u, pose.ex);
                    np2k_set16(rec + 0x26u, pose.ey);
                    np2k_set16(rec + 0x28u, pw);
                    np2k_set16(rec + 0x2Au, pw);
                    np2k_set16(rec + 0x2Cu, syn_s);
                    np2k_set16(rec + 0x2Eu, 0u);
                }
            }
            st->bird_fullarea_apply++;
            np2k_dmb();
            return 1;
        }

        if (mode == 2u && cur_src == Z8P_AF_SRC_P3) {
            for (i = 0u; i < 4u; i++) {
                uint8_t *r = result + 0x10u + (uint64_t)i * 0x100u;
                if (np2k_get32(r + 0x14u) != 1u) continue;
                if (np2k_get16(r + 0x64u) != cur_w ||
                    np2k_get16(r + 0x66u) != cur_h) continue;
                np2k_set16(r + 0x60u, pose.ex);
                np2k_set16(r + 0x62u, pose.ey);
                if (p0_small != 0u) {
                    uint32_t p0cx = np2k_get16(r + 0x24u);
                    uint32_t p0cy = np2k_get16(r + 0x26u);
                    uint32_t p0w = np2k_get16(r + 0x28u);
                    uint32_t p0h = np2k_get16(r + 0x2Au);
                    if (p0w >= 48u && p0w <= Z8P_AF_P0_MAX_W &&
                        p0h >= 48u && p0h <= Z8P_AF_P0_MAX_H &&
                        np2k_absdiff(pose.ex, p0cx) <= ((p0w * 141u) >> 8) &&
                        np2k_absdiff(pose.ey, p0cy) <= ((p0h * 141u) >> 8)) {
                        np2k_set16(r + 0x24u, pose.ex);
                        np2k_set16(r + 0x26u, pose.ey);
                    }
                }
            }
            st->bird_refine_p3++;
            np2k_dmb();
            return 1;
        }

        if (mode == 2u && cur_src == Z8P_AF_SRC_P0) {
            uint32_t syn_w, syn_h, hi, v, syn_score;
            if (p0_small != 0u) {
                hi = (cur_w * 166u) >> 8;
                if (hi < 48u) syn_w = cur_w;
                else {
                    v = (cur_w * 115u + 128u) >> 8;
                    if (v < 48u) v = 48u;
                    syn_w = (v > hi) ? hi : v;
                }
                hi = (cur_h * 166u) >> 8;
                if (hi < 48u) syn_h = cur_h;
                else {
                    v = (cur_h * 128u + 128u) >> 8;
                    if (v < 48u) v = 48u;
                    syn_h = (v > hi) ? hi : v;
                }
            } else {
                syn_w = (cur_w * 31u + 128u) >> 8;
                syn_h = (cur_h * 36u + 128u) >> 8;
                syn_w = np2k_clamp32(syn_w, Z8P_AF_SYN_LARGE_MIN,
                                     Z8P_AF_SYN_LARGE_MAX);
                syn_h = np2k_clamp32(syn_h, Z8P_AF_SYN_LARGE_MIN,
                                     Z8P_AF_SYN_LARGE_MAX);
            }
            syn_score = (cur_score > 1000u) ? 1000u :
                        ((cur_score == 0u) ? 1u : cur_score);
            for (i = 0u; i < 4u; i++) {
                uint8_t *r = result + 0x10u + (uint64_t)i * 0x100u;
                if (np2k_get32(r + 0x14u) != 1u) continue;
                if (np2k_get16(r + 0x28u) != cur_w ||
                    np2k_get16(r + 0x2Au) != cur_h) continue;
                np2k_set16(r + 0x60u, pose.ex);
                np2k_set16(r + 0x62u, pose.ey);
                np2k_set16(r + 0x64u, syn_w);
                np2k_set16(r + 0x66u, syn_h);
                np2k_set16(r + 0x68u, syn_score);
                np2k_set16(r + 0x6Au, 0u);
                np2k_set32(r + 0x6Cu, 0u);
                np2k_set32(r + 0x1Cu, syn_score);
                if (p0_small != 0u) {
                    np2k_set16(r + 0x24u, pose.ex);
                    np2k_set16(r + 0x26u, pose.ey);
                }
            }
            st->bird_promote_p3++;
            np2k_dmb();
            return 1;
        }
    }

    /* ---- 30-frame 61.7 fps persistent drop bridge ---- */
    if (active == 0 &&
        ((mode == 1u && c->np2k_dual.mode_2c94 == 5u &&
          live->saved_bird_mode == 1u) ||
         (mode == 2u && live->saved_bird_mode == 2u)) &&
        live->saved_bird_valid != 0u &&
        live->saved_bird_bridge_run < 30u &&
        np2k_fresh(c, live->saved_bird_cv, 1000u) != 0) {
        uint32_t pred_x, pred_y;
        if (np2k_snap_boxes(c, 2u, b, &n) == 0 || n == 0u) {
            st->bird_reject_gate++;
            return 0;
        }
        np2k_vel_lead_get(&live->vel_bird, 180u, 120u, &lx, &ly);
        pred_x = np2k_apply_lead(live->saved_bird_cx, lx, 8255u);
        pred_y = np2k_apply_lead(live->saved_bird_cy, ly, 5503u);
        np2k_bird_pose_solve(b, n, 1u, pred_x, pred_y,
                             3800u, 2600u, 3800u, 2600u, &pose);
        if (pose.tier == 0u || pose.corr == 0u) {
            st->bird_reject_gate++;
            return 0;
        }
        (void)np2k_vel_update(&live->vel_bird, c, pose.ex, pose.ey, now,
                              180u, 120u, 0u, &lx, &ly);
        pose.ex = np2k_apply_lead(pose.ex, lx, 8255u);
        pose.ey = np2k_apply_lead(pose.ey, ly, 5503u);
        if (lx != 0 || ly != 0) skm->bird_vel_lead++;
        seq = np2k_get32(result + 0x04u);
        np2k_recon_bird(result, live, seq);
        rec = result + 0x10u;
        if (mode == 1u) {
            uint32_t ew = np2k_get16(rec + 0x78u);
            uint32_t eh = np2k_get16(rec + 0x7Au);
            uint32_t sc = np2k_clamp32(
                np2k_max32(np2k_get16(rec + 0x7Cu), pose.sc),
                420u, 999u);
            if (ew == 0u) ew = 64u;
            if (eh == 0u) eh = 64u;
            np2k_set16(rec + 0x74u, pose.ex);
            np2k_set16(rec + 0x76u, pose.ey);
            np2k_set16(rec + 0x78u, ew);
            np2k_set16(rec + 0x7Au, eh);
            np2k_set16(rec + 0x7Cu, sc);
            np2k_set16(rec + 0x7Eu, 0u);
            np2k_set16(rec + 0x24u, pose.ex);
            np2k_set16(rec + 0x26u, pose.ey);
        } else {
            uint32_t pw = np2k_get16(rec + 0x64u);
            uint32_t ph = np2k_get16(rec + 0x66u);
            uint32_t sc = np2k_clamp32(
                np2k_max32(np2k_get16(rec + 0x68u), pose.sc),
                420u, 999u);
            if (pw == 0u) pw = 64u;
            if (ph == 0u) ph = 64u;
            np2k_set16(rec + 0x60u, pose.ex);
            np2k_set16(rec + 0x62u, pose.ey);
            np2k_set16(rec + 0x64u, pw);
            np2k_set16(rec + 0x66u, ph);
            np2k_set16(rec + 0x68u, sc);
            np2k_set16(rec + 0x6Au, 0u);
            np2k_set16(rec + 0x24u, pose.ex);
            np2k_set16(rec + 0x26u, pose.ey);
        }
        live->saved_bird_cx = (uint16_t)pose.ex;
        live->saved_bird_cy = (uint16_t)pose.ey;
        live->saved_bird_cv = now;
        live->saved_bird_bridge_run++;
        skm->bird_bridge_drop++;
        skm->last_bird_vxy = (uint32_t)(np2k_abs32(live->vel_bird.vx) +
                                        np2k_abs32(live->vel_bird.vy));
        st->bird_last_eye_xy = pose.ex | (pose.ey << 16);
        st->bird_last_eye_score = pose.sc;
        np2k_dmb();
        return 1;
    }

    st->bird_reject_gate++;
    return 0;
}

/* Hook #1 fast-pan override: only a fresh corroborated Tier-1 0x20 eye and
 * genuine >90 px/frame Bird motion may pre-empt a successful Slim apply. */
int z8p_np2k_bird_fast_ready(z8p_control_t *c)
{
    z8p_np2k_live_t *live;
    np2k_fbox_t b[Z8P_NP2K_MAX_BOXES];
    np2k_pose_t pose;
    uint32_t n = 0u, speed;

    if (c == 0) return 0;
    live = np2k_live_ready();
    if (live == 0) return 0;
    speed = (uint32_t)(np2k_abs32(live->vel_bird.vx) +
                       np2k_abs32(live->vel_bird.vy));
    if (speed < 90u) return 0;
    if (np2k_snap_boxes(c, 2u, b, &n) == 0 || n == 0u) return 0;
    np2k_bird_pose_solve(b, n, 0u, 0u, 0u, 0u, 0u, 0u, 0u, &pose);
    return (pose.tier == 1u && pose.corr != 0u) ? 1 : 0;
}

#ifdef Z8_PROBE_HOST_TEST
static void np2k_test_to_fbox(const uint8_t *boxes, uint32_t n,
                              np2k_fbox_t *out)
{
    uint32_t i;
    for (i = 0u; i < n && i < Z8P_NP2K_MAX_BOXES; i++) {
        const uint8_t *p = boxes + 12u * i;
        out[i].x = (uint32_t)p[0] | ((uint32_t)p[1] << 8);
        out[i].y = (uint32_t)p[2] | ((uint32_t)p[3] << 8);
        out[i].w = (uint32_t)p[4] | ((uint32_t)p[5] << 8);
        out[i].h = (uint32_t)p[6] | ((uint32_t)p[7] << 8);
        out[i].score = (uint32_t)p[8] | ((uint32_t)p[9] << 8);
        out[i].cls = (uint32_t)p[10] | ((uint32_t)p[11] << 8);
    }
}

static void np2k_test_from_pose(const np2k_pose_t *p,
                                z8p_np2k_test_pose_t *out)
{
    out->tier = p->tier;
    out->ex = p->ex;
    out->ey = p->ey;
    out->sc = p->sc;
    out->corr = p->corr;
    out->hx = p->hx;
    out->hy = p->hy;
    out->hw = p->hw;
    out->hh = p->hh;
    out->has_head = p->has_head;
}

int z8p_np2k_test_ppl_pose(const uint8_t *boxes, uint32_t n,
                           uint32_t has_ref, uint32_t ref_x, uint32_t ref_y,
                           uint32_t rx, uint32_t ry,
                           z8p_np2k_test_pose_t *out)
{
    np2k_fbox_t b[Z8P_NP2K_MAX_BOXES];
    np2k_pose_t p;
    if (boxes == 0 || out == 0 || n > Z8P_NP2K_MAX_BOXES) return 0;
    np2k_test_to_fbox(boxes, n, b);
    np2k_ppl_pose_solve(b, n, has_ref, ref_x, ref_y, rx, ry, &p);
    np2k_test_from_pose(&p, out);
    return 1;
}

int z8p_np2k_test_bird_pose(const uint8_t *boxes, uint32_t n,
                            uint32_t has_ref, uint32_t ref_x, uint32_t ref_y,
                            uint32_t rx_tight, uint32_t ry_tight,
                            uint32_t rx_wide, uint32_t ry_wide,
                            z8p_np2k_test_pose_t *out)
{
    np2k_fbox_t b[Z8P_NP2K_MAX_BOXES];
    np2k_pose_t p;
    if (boxes == 0 || out == 0 || n > Z8P_NP2K_MAX_BOXES) return 0;
    np2k_test_to_fbox(boxes, n, b);
    np2k_bird_pose_solve(b, n, has_ref, ref_x, ref_y,
                         rx_tight, ry_tight, rx_wide, ry_wide, &p);
    np2k_test_from_pose(&p, out);
    return 1;
}

int z8p_np2k_test_vel(z8p_np2k_vel_t *v, uint32_t x, uint32_t y,
                      uint64_t now, uint32_t max_lx, uint32_t max_ly,
                      uint32_t observe_only, int32_t *lx, int32_t *ly)
{
    if (v == 0) return -1;
    return np2k_vel_update(v, z8p_get_control(), x, y, now,
                           max_lx, max_ly, observe_only, lx, ly);
}
#endif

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
    uint32_t flags = 0u, i;

    if (dst == 0 || state == 0) return 0u;
    if (s->magic != Z8P_NP2K_STATE_MAGIC) {
        for (i = 0u; i < sizeof(*s); i++) ((uint8_t *)(void *)s)[i] = 0u;
        s->magic = Z8P_NP2K_STATE_MAGIC;
    }
    for (i = 0u; i < Z8P_NP2K_FILE_BYTES; i++) dst[i] = 0u;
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
    for (i = 0u; i < 10u; i++) f->cls_hits_1f[i] = d->cls_hits_1f[i];
    for (i = 0u; i < 8u; i++) f->cls_hits_20[i] = d->cls_hits_20[i];
    f->pad_diag[0] = 0u;
    f->pad_diag[1] = 0u;
    /* 04.68 FUS1 direct-AF fusion counters (0x340..0x39F). */
    {
        z8p_np2k_live_t *live = z8p_np2k_live();
        f->fuse_magic = Z8P_NP2K_FUSE_MAGIC;
        if (live != 0 && live->magic == Z8P_NP2K_LIVE_MAGIC) {
            for (i = 0u; i < sizeof(f->fuse); i++) {
                ((uint8_t *)(void *)&f->fuse)[i] =
                    ((const uint8_t *)(const void *)&live->fuse)[i];
            }
        }
        for (i = 0u; i < sizeof(f->fuse_pad); i++) f->fuse_pad[i] = 0u;
        /* 04.70 SKM1 Skeleton-Master telemetry (0x3A0..0x3FF). */
        f->skm_magic = Z8P_NP2K_SKM_MAGIC;
        if (live != 0 && live->magic == Z8P_NP2K_LIVE_MAGIC) {
            for (i = 0u; i < sizeof(f->skm); i++) {
                ((uint8_t *)(void *)&f->skm)[i] =
                    ((const uint8_t *)(const void *)&live->skm)[i];
            }
        }
    }
    f->ani_count = d->last_1f_count;
    f->veh_count = d->last_20_count;
    for (i = 0u; i < Z8P_NP2K_MAX_BOXES; i++) {
        uint32_t j;
        for (j = 0u; j < 16u; j++) {
            f->ani_boxes[i][j] = d->last_1f_boxes[i][j];
            f->veh_boxes[i][j] = d->last_20_boxes[i][j];
        }
    }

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
        uint32_t i;
        for (i = 0u; i < sizeof(*s); i++) ((uint8_t *)(void *)s)[i] = 0u;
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
}

#endif /* Z8P_NP2K_ENABLED */
