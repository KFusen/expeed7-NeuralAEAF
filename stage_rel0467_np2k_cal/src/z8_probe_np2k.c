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

/* 04.67.00: three real-Z8-validated RAM apertures.  The C 4.66 hardware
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

/* 04.67 per-box calibration statistics.  `b16` is the canonical 16-byte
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
    uint32_t is_np2k = 0u, n = 0u, i, nz = 0u, now, latch;
    uint16_t raw_n = 0u;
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
    /* 04.67: TRUE frame-to-frame cadence across EVERY H2 hit, not only the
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

    if (n != 0u && np2k_ram_ok2(boxes, 12u * n) != 0) {
        /* 04.67 richest-frame latch: a trailing 1-box frame must NEVER erase
         * an earlier 6/8-box skeleton capture.  Equal counts still refresh. */
        latch = (n >= d->last_1f_count) ? 1u : 0u;
        for (i = 0u; i < n; i++) {
            if (np2k_cp2(b12, boxes + 12ull * i, 12u) == 0) continue;
            nz |= np2k_unpack_box12(b16, b12);
            /* Per-class histogram + peak score over EVERY decoded box. */
            np2k_stat_1f(d, b16);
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
    uint32_t is_np2k = 0u, n = 0u, i, nz = 0u, now, latch;
    uint16_t raw_n = 0u;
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
    /* 04.67: TRUE frame-to-frame cadence across EVERY H3 hit. */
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

    if (n != 0u && np2k_ram_ok2(boxes, 12u * n) != 0) {
        /* Same richest-frame latch as 0x1F. */
        latch = (n >= d->last_20_count) ? 1u : 0u;
        for (i = 0u; i < n; i++) {
            if (np2k_cp2(b12, boxes + 12ull * i, 12u) == 0) continue;
            nz |= np2k_unpack_box12(b16, b12);
            np2k_stat_20(d, b16);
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

    /* 04.67 REAL-Z8 FIX H1: record the entry context immediately and take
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
    /* 04.67 DIG1 calibration diagnostics. */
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
