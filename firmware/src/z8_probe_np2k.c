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
#include "z8_probe_npd.h"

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

static uint32_t np2k_clamp32(uint32_t v, uint32_t lo, uint32_t hi);
static uint64_t np2k_ms_ticks(const z8p_control_t *c, uint32_t ms);

z8p_np2k_rev14_t *z8p_np2k_rev14(void)
{
    uint8_t *dma = z8p_get_dma();
    if (dma == 0) return 0;
    return (z8p_np2k_rev14_t *)(void *)(dma + Z8P_NP2K_REV14_OFF);
}

static z8p_np2k_rev14_t *np2k_rev14_init(void)
{
    z8p_np2k_rev14_t *r = z8p_np2k_rev14();
    if (r == 0) return 0;
    np2k_memzero(r, Z8P_NP2K_REV14_BYTES);
    np2k_dmb();
    r->magic = Z8P_NP2K_REV14_MAGIC;
    np2k_dmb();
    return r;
}

static z8p_np2k_rev14_t *np2k_rev14_get(void)
{
    z8p_np2k_rev14_t *r = z8p_np2k_rev14();
    if (r != 0 && r->magic == Z8P_NP2K_REV14_MAGIC) return r;
    return 0;
}

static uint64_t np2k_af_roi_pack_make(uint32_t mode, uint32_t x1, uint32_t y1,
                                      uint32_t x2, uint32_t y2,
                                      uint64_t now_cv)
{
    return ((uint64_t)(x1 & 0x1FFu)) |
           ((uint64_t)(y1 & 0xFFu) << 9) |
           ((uint64_t)(x2 & 0x1FFu) << 17) |
           ((uint64_t)(y2 & 0xFFu) << 26) |
           ((uint64_t)(mode & 3u) << 34) |
           (((now_cv >> 16) & 0x0FFFFFFFull) << 36);
}

static void np2k_af_roi_store(z8p_np2k_rev14_t *r, uint64_t pack)
{
    if (r == 0) return;
    np2k_dmb();
    *(volatile uint64_t *)&r->af_roi_pack = pack;
    np2k_dmb();
}

static uint32_t np2k_af_roi_read(const z8p_control_t *c,
                                 const z8p_np2k_rev14_t *r,
                                 uint32_t *x1, uint32_t *y1,
                                 uint32_t *x2, uint32_t *y2)
{
    uint64_t p;
    uint32_t mode, now28, ts28, age28, lim28;
    uint32_t ax1, ay1, ax2, ay2;

    if (r == 0) return 0u;
    p = *(const volatile uint64_t *)&r->af_roi_pack;
    mode = (uint32_t)((p >> 34) & 3u);
    if (mode == 0u || mode > 2u) return 0u;
    now28 = (uint32_t)((z8p_read_cv() >> 16) & 0x0FFFFFFFull);
    ts28 = (uint32_t)((p >> 36) & 0x0FFFFFFFull);
    age28 = (now28 - ts28) & 0x0FFFFFFFull;
    lim28 = (uint32_t)((np2k_ms_ticks(c, 60u) >> 16) + 2u);
    if (age28 > lim28 && age28 < (0x10000000u - 2u)) return 0u;
    ax1 = (uint32_t)(p & 0x1FFu);
    ay1 = (uint32_t)((p >> 9) & 0xFFu);
    ax2 = (uint32_t)((p >> 17) & 0x1FFu);
    ay2 = (uint32_t)((p >> 26) & 0xFFu);
    if (ax1 > ax2 || ax2 > 383u || ay1 > ay2 || ay2 > 255u) return 0u;
    *x1 = ax1; *y1 = ay1; *x2 = ax2; *y2 = ay2;
    return mode;
}

static uint32_t np2k_af_roi_read5(const z8p_control_t *c,
                                  const z8p_np2k_rev14_t *r,
                                  uint16_t roi5[5])
{
    uint32_t x1 = 0u, y1 = 0u, x2 = 0u, y2 = 0u, m;
    m = np2k_af_roi_read(c, r, &x1, &y1, &x2, &y2);
    roi5[0] = (uint16_t)m;
    roi5[1] = (uint16_t)x1;
    roi5[2] = (uint16_t)y1;
    roi5[3] = (uint16_t)x2;
    roi5[4] = (uint16_t)y2;
    return m;
}

static int np2k_box_overlaps_roi(uint32_t cx, uint32_t cy, uint32_t w,
                                 uint32_t h, uint32_t rx1, uint32_t ry1,
                                 uint32_t rx2, uint32_t ry2)
{
    uint32_t hw = w >> 1, hh = h >> 1;
    uint32_t bx1 = (cx > hw) ? (cx - hw) : 0u;
    uint32_t bx2 = cx + hw;
    uint32_t by1 = (cy > hh) ? (cy - hh) : 0u;
    uint32_t by2 = cy + hh;

    return (bx2 >= rx1 && bx1 <= rx2 && by2 >= ry1 && by1 <= ry2) ? 1 : 0;
}

static void np2k_roi_expand(uint32_t *x1, uint32_t *y1, uint32_t *x2,
                            uint32_t *y2, uint32_t pad)
{
    *x1 = (*x1 > pad) ? (*x1 - pad) : 0u;
    *x2 = (*x2 + pad > 383u) ? 383u : (*x2 + pad);
    *y1 = (*y1 > pad) ? (*y1 - pad) : 0u;
    *y2 = (*y2 + pad > 255u) ? 255u : (*y2 + pad);
}

static uint32_t np2k_td3_x384(uint32_t x)
{
    return np2k_clamp32((x * 9131u + 32768u) >> 16, 0u, 383u);
}

static uint32_t np2k_td3_y256(uint32_t y)
{
    return np2k_clamp32((y * 9138u + 32768u) >> 16, 0u, 255u);
}

/* Rev8/Rev14 3D-Tracking read-only probe.  The 11 core geometry fields are
 * loaded FIRST, decoupled from z8p_npd_state(); the atomic ROI word is
 * published at DMA+0x7840 even when the NPD shadow state is uninitialized.
 * A failed core load or an invalid Active-3D ROI explicitly clears the pack
 * (never falling through to stale cfg coordinates). */
__attribute__((noinline))
static void np2k_td3_probe_sample(uint64_t cfg, uint32_t subj_mode)
{
    z8p_npd_shadow_state_t *st = z8p_npd_state();
    z8p_np2k_rev14_t *rev14 = np2k_rev14_get();
    uint32_t d0_mode, cfg_mode, area_sel;
    uint16_t d0_w, d0_h, d0_cx, d0_cy;
    uint16_t cfg_x1, cfg_y1, cfg_x2, cfg_y2;
    uint8_t d2_act;
    uint32_t modes_pack, wh, cxy, xy1, xy2;
    uint32_t *p_modes, *p_wh, *p_cxy, *p_xy1, *p_xy2, *p_cxmm, *p_cymm;
    uint32_t hits16;
    uint64_t roi_pack = 0ull;

    if (np2k_ld32(0xA03757080ull + 0x04ull, &d0_mode) == 0 ||
        np2k_ld16(0xA03757080ull + 0x26ull, &d0_w) == 0 ||
        np2k_ld16(0xA03757080ull + 0x28ull, &d0_h) == 0 ||
        np2k_ld16(0xA03757080ull + 0x2Aull, &d0_cx) == 0 ||
        np2k_ld16(0xA03757080ull + 0x2Cull, &d0_cy) == 0 ||
        np2k_ld32(cfg + 0x58ull, &cfg_mode) == 0 ||
        np2k_ld16(cfg + 0x248ull, &cfg_x1) == 0 ||
        np2k_ld16(cfg + 0x24Aull, &cfg_y1) == 0 ||
        np2k_ld16(cfg + 0x24Cull, &cfg_x2) == 0 ||
        np2k_ld16(cfg + 0x24Eull, &cfg_y2) == 0 ||
        np2k_ld8(0xA03757280ull + 0x44ull, &d2_act) == 0) {
        np2k_af_roi_store(rev14, 0ull);
        return;
    }

    if ((subj_mode == 1u || subj_mode == 2u || subj_mode == 5u) &&
        d0_mode != 6u && cfg_mode != 6u) {
        if (d0_mode == 5u && cfg_mode == 5u) {
            /* Rev15 Nikon 3D-Tracking.  d2_act == 0 (3D idle/transition)
             * tracks live D[0] as an AF_ALIGN ROI and NEVER snaps back to
             * the static cfg center; cfg is only a fallback while D[0] is
             * invalid/zero.  Active 3D (d2_act != 0) is a tightened SLAVE. */
            if (d0_cx <= 2756u && d0_cy <= 1836u &&
                d0_w > 0u && d0_w <= 2756u &&
                d0_h > 0u && d0_h <= 1836u) {
                uint32_t cx = np2k_td3_x384(d0_cx);
                uint32_t cy = np2k_td3_y256(d0_cy);
                uint32_t rw = np2k_td3_x384(d0_w);
                uint32_t rh = np2k_td3_y256(d0_h);
                uint32_t hx, hy, rx1, rx2, ry1, ry2;
                if (d2_act != 0u) {
                    hx = np2k_clamp32((rw >> 1) + 16u, 26u, 52u);
                    hy = np2k_clamp32((rh >> 1) + 16u, 26u, 48u);
                } else {
                    hx = np2k_clamp32((rw >> 1) + 18u, 28u, 56u);
                    hy = np2k_clamp32((rh >> 1) + 18u, 28u, 52u);
                }
                rx1 = (cx > hx) ? (cx - hx) : 0u;
                rx2 = (cx + hx > 383u) ? 383u : (cx + hx);
                ry1 = (cy > hy) ? (cy - hy) : 0u;
                ry2 = (cy + hy > 255u) ? 255u : (cy + hy);
                roi_pack = np2k_af_roi_pack_make((d2_act != 0u) ? 2u : 1u,
                                                 rx1, ry1, rx2, ry2,
                                                 z8p_read_cv());
            } else if (d2_act == 0u) {
                if (cfg_x2 > cfg_x1 && cfg_y2 > cfg_y1 &&
                    cfg_x2 <= 2756u && cfg_y2 <= 1836u &&
                    ((uint32_t)(cfg_x2 - cfg_x1) < 2500u ||
                     (uint32_t)(cfg_y2 - cfg_y1) < 1650u)) {
                    uint32_t ax1 = np2k_td3_x384(cfg_x1);
                    uint32_t ay1 = np2k_td3_y256(cfg_y1);
                    uint32_t ax2 = np2k_td3_x384(cfg_x2);
                    uint32_t ay2 = np2k_td3_y256(cfg_y2);
                    np2k_roi_expand(&ax1, &ay1, &ax2, &ay2, 16u);
                    roi_pack = np2k_af_roi_pack_make(1u, ax1, ay1, ax2, ay2,
                                                     z8p_read_cv());
                }
            }
            /* d2_act != 0 with invalid D[0]: keep roi_pack == 0 (never
             * fall through to the stale static cfg box). */
        } else if (d0_mode <= 4u && cfg_mode <= 5u) {
            if (cfg_x2 > cfg_x1 && cfg_y2 > cfg_y1 &&
                cfg_x2 <= 2756u && cfg_y2 <= 1836u &&
                ((uint32_t)(cfg_x2 - cfg_x1) < 2500u ||
                 (uint32_t)(cfg_y2 - cfg_y1) < 1650u)) {
                uint32_t ax1 = np2k_td3_x384(cfg_x1);
                uint32_t ay1 = np2k_td3_y256(cfg_y1);
                uint32_t ax2 = np2k_td3_x384(cfg_x2);
                uint32_t ay2 = np2k_td3_y256(cfg_y2);
                np2k_roi_expand(&ax1, &ay1, &ax2, &ay2, 16u);
                roi_pack = np2k_af_roi_pack_make(1u, ax1, ay1, ax2, ay2,
                                                 z8p_read_cv());
            }
        }
    }
    np2k_af_roi_store(rev14, roi_pack);

    if (st == 0 || st->magic != Z8P_NPD_STATE_MAGIC ||
        np2k_ld32(0xA037D9650ull + 0x10ull, &area_sel) == 0) {
        return;
    }

    st->td3_samples++;
    st->td3_d0_mode_mask |=
        (d0_mode < 31u) ? (1u << d0_mode) : 0x80000000u;
    st->td3_cfg_mode_mask |=
        (cfg_mode < 31u) ? (1u << cfg_mode) : 0x80000000u;
    st->td3_area_sel_mask |=
        (area_sel < 31u) ? (1u << area_sel) : 0x80000000u;

    modes_pack = (d0_mode & 0xFFu) | ((cfg_mode & 0xFFu) << 8) |
                 ((area_sel & 0xFFu) << 16) |
                 ((subj_mode & 0xFFu) << 24);
    wh = ((uint32_t)d0_w & 0xFFFFu) | (((uint32_t)d0_h & 0xFFFFu) << 16);
    cxy = ((uint32_t)d0_cx & 0xFFFFu) | (((uint32_t)d0_cy & 0xFFFFu) << 16);
    xy1 = ((uint32_t)cfg_x1 & 0xFFFFu) | (((uint32_t)cfg_y1 & 0xFFFFu) << 16);
    xy2 = ((uint32_t)cfg_x2 & 0xFFFFu) | (((uint32_t)cfg_y2 & 0xFFFFu) << 16);

    if (d2_act == 0u) {
        p_modes = &st->td3_idle_modes;
        p_wh = &st->td3_idle_d0_wh;
        p_cxy = &st->td3_idle_d0_cxy;
        p_xy1 = &st->td3_idle_cfg_xy1;
        p_xy2 = &st->td3_idle_cfg_xy2;
        p_cxmm = &st->td3_idle_cx_mm;
        p_cymm = &st->td3_idle_cy_mm;
        hits16 = st->td3_idle_act_hits & 0xFFFFu;
    } else {
        p_modes = &st->td3_act_modes;
        p_wh = &st->td3_act_d0_wh;
        p_cxy = &st->td3_act_d0_cxy;
        p_xy1 = &st->td3_act_cfg_xy1;
        p_xy2 = &st->td3_act_cfg_xy2;
        p_cxmm = &st->td3_act_cx_mm;
        p_cymm = &st->td3_act_cy_mm;
        hits16 = st->td3_idle_act_hits >> 16;
    }

    if (hits16 == 0u ||
        ((*p_modes & 0xFFu) != (d0_mode & 0xFFu))) {
        *p_cxmm = ((uint32_t)d0_cx & 0xFFFFu) |
                  (((uint32_t)d0_cx & 0xFFFFu) << 16);
        *p_cymm = ((uint32_t)d0_cy & 0xFFFFu) |
                  (((uint32_t)d0_cy & 0xFFFFu) << 16);
    } else {
        int16_t mn, mx, v;
        mn = (int16_t)(*p_cxmm & 0xFFFFu);
        mx = (int16_t)(*p_cxmm >> 16);
        v = (int16_t)d0_cx;
        if (v < mn) mn = v;
        if (v > mx) mx = v;
        *p_cxmm = ((uint32_t)(uint16_t)mn) |
                  (((uint32_t)(uint16_t)mx) << 16);
        mn = (int16_t)(*p_cymm & 0xFFFFu);
        mx = (int16_t)(*p_cymm >> 16);
        v = (int16_t)d0_cy;
        if (v < mn) mn = v;
        if (v > mx) mx = v;
        *p_cymm = ((uint32_t)(uint16_t)mn) |
                  (((uint32_t)(uint16_t)mx) << 16);
    }
    *p_modes = modes_pack;
    *p_wh = wh;
    *p_cxy = cxy;
    *p_xy1 = xy1;
    *p_xy2 = xy2;
    if (d2_act == 0u) {
        if ((st->td3_idle_act_hits & 0xFFFFu) < 0xFFFFu) {
            st->td3_idle_act_hits++;
        }
    } else {
        if ((st->td3_idle_act_hits >> 16) < 0xFFFFu) {
            st->td3_idle_act_hits += 0x10000u;
        }
    }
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
    np2k_memzero(dma + Z8P_NP2K_H1_RING_OFF, Z8P_NP2K_H1_RING_BYTES);
    (void)np2k_rev14_init();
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

/* ---- People v4 (0x1F) class IDs ----------------------------------- */
#define NP2K_P_EYE      0u
#define NP2K_P_NOSE     1u
#define NP2K_P_EAR      2u
#define NP2K_P_HEAD     3u
#define NP2K_P_NECK     4u
#define NP2K_P_CHEST    5u
#define NP2K_P_PELVIS   6u
#define NP2K_P_SHOULDER 7u
#define NP2K_P_ELBOW    8u
#define NP2K_P_BODY     9u

/* ---- Bird v4 (0x20) class IDs ------------------------------------- */
#define NP2K_B_EYE      0u
#define NP2K_B_HEAD     1u
#define NP2K_B_BEAK     2u
#define NP2K_B_CROWN    3u
#define NP2K_B_WING     4u
#define NP2K_B_LEGS     5u
#define NP2K_B_TAIL     6u
#define NP2K_B_BODY     7u
#define NP2K_BIRD_H2_DONE_MARK 0x80000000u

/* Fresh eye/head coordinate plus its (cv >> 8) stamp for Neural PDAF #2. */
__attribute__((noinline))
static void np2k_mark_eye(uint32_t *xy, uint32_t *stamp, uint32_t x, uint32_t y)
{
    *xy = x | (y << 16);
    *stamp = (uint32_t)(z8p_read_cv() >> 8);
}

/* Point inside a centre/size box, with an 8 px margin. */
static int np2k_in_box(uint32_t x, uint32_t y, uint32_t cx, uint32_t cy,
                       uint32_t w, uint32_t h)
{
    return (np2k_absdiff(x, cx) <= (w >> 1) + 8u &&
            np2k_absdiff(y, cy) <= (h >> 1) + 8u) ? 1 : 0;
}

static int np2k_ppl_cand_in_roi(const uint16_t (*lb)[6], uint32_t n,
                                const np2k_up_cand_t *cand, uint32_t roi_mode,
                                uint32_t rx1, uint32_t ry1,
                                uint32_t rx2, uint32_t ry2)
{
    uint32_t k;

    if (np2k_box_overlaps_roi(cand->hx, cand->hy, cand->hw, cand->hh,
                              rx1, ry1, rx2, ry2) != 0) return 1;
    if (cand->has_le != 0u &&
        np2k_box_overlaps_roi(cand->lex, cand->ley, 8u, 8u,
                              rx1, ry1, rx2, ry2) != 0) return 1;
    if (cand->has_re != 0u &&
        np2k_box_overlaps_roi(cand->rex, cand->rey, 8u, 8u,
                              rx1, ry1, rx2, ry2) != 0) return 1;
    /* Rev15: only AF_ALIGN (roi_mode == 1) accepts a wide torso edge-brushing
     * the ROI; under SLAVE (roi_mode == 2) wide-torso bystanders are rejected. */
    if (roi_mode != 1u) return 0;
    if (cand->has_body != 0u &&
        np2k_box_overlaps_roi(cand->bx, cand->by, cand->bw, cand->bh,
                              rx1, ry1, rx2, ry2) != 0) return 1;
    for (k = 0u; k < n; k++) {
        if (lb[k][5] != NP2K_P_BODY || lb[k][4] < 260u) continue;
        if (np2k_in_box(cand->hx, cand->hy, lb[k][0], lb[k][1],
                        lb[k][2], lb[k][3]) != 0 &&
            np2k_box_overlaps_roi(lb[k][0], lb[k][1], lb[k][2], lb[k][3],
                                  rx1, ry1, rx2, ry2) != 0) return 1;
    }
    return 0;
}

/* Rev15: centre/size slot overlap in integer image coordinates.  A negative
 * or zero width/height is treated as a point at the slot centre. */
static int np2k_slot_overlaps(int32_t cx, int32_t cy, int32_t bw, int32_t bh,
                              int32_t ix1, int32_t iy1, int32_t ix2,
                              int32_t iy2)
{
    int32_t hw = (bw > 0) ? (bw >> 1) : 0;
    int32_t hh = (bh > 0) ? (bh >> 1) : 0;
    return (cx + hw >= ix1 && cx - hw <= ix2 &&
            cy + hh >= iy1 && cy - hh <= iy2) ? 1 : 0;
}

/* Rev15 3D-Tracking anti-hijack: reversible outside-box bystander prune for
 * one native People bucket.  Compact kept slots in place and update cnt. */
__attribute__((noinline))
static uint32_t np2k_bkt_prune_roi(uint64_t buckets_va, uint32_t bkt_idx,
                                   int32_t ix1, int32_t iy1,
                                   int32_t ix2, int32_t iy2)
{
    uint64_t bkt_va = buckets_va + (uint64_t)bkt_idx * 0x148ull;
    uint32_t cnt = 0u, m, kept = 0u;
    if (np2k_ld32(bkt_va + 0x140ull, &cnt) == 0) return 0u;
    if (cnt == 0u || cnt > 10u) return cnt;
    for (m = 0u; m < cnt; m++) {
        uint64_t e_va = bkt_va + (uint64_t)m * 32ull;
        uint32_t ucx = 0u, ucy = 0u, ubw = 0u, ubh = 0u;
        int32_t cx, cy, bw, bh;
        uint32_t w;
        if (np2k_ld32(e_va + 0x00ull, &ucx) == 0 ||
            np2k_ld32(e_va + 0x04ull, &ucy) == 0 ||
            np2k_ld32(e_va + 0x08ull, &ubw) == 0 ||
            np2k_ld32(e_va + 0x0Cull, &ubh) == 0) continue;
        cx = (int32_t)ucx; cy = (int32_t)ucy;
        bw = (int32_t)ubw; bh = (int32_t)ubh;
        if (np2k_slot_overlaps(cx, cy, bw, bh, ix1, iy1, ix2, iy2) == 0)
            continue;
        if (kept != m) {
            for (w = 0u; w < 8u; w++) {
                uint32_t v = 0u;
                if (np2k_ld32(e_va + (uint64_t)w * 4ull, &v) == 0) break;
                (void)np2k_st32(bkt_va + (uint64_t)kept * 32ull +
                                (uint64_t)w * 4ull, v);
            }
        }
        kept++;
    }
    if (kept != cnt) (void)np2k_st32(bkt_va + 0x140ull, kept);
    return kept;
}

/* Rev15 read-only check: 1 if any slot 0..cnt-1 overlaps the protection box. */
static uint32_t np2k_bkt_any_in_roi(uint64_t buckets_va, uint32_t bkt_idx,
                                    uint32_t cnt, int32_t ix1, int32_t iy1,
                                    int32_t ix2, int32_t iy2)
{
    uint64_t bkt_va = buckets_va + (uint64_t)bkt_idx * 0x148ull;
    uint32_t m;
    if (cnt > 10u) cnt = 10u;
    for (m = 0u; m < cnt; m++) {
        uint64_t e_va = bkt_va + (uint64_t)m * 32ull;
        uint32_t ucx = 0u, ucy = 0u, ubw = 0u, ubh = 0u;
        if (np2k_ld32(e_va + 0x00ull, &ucx) == 0 ||
            np2k_ld32(e_va + 0x04ull, &ucy) == 0 ||
            np2k_ld32(e_va + 0x08ull, &ubw) == 0 ||
            np2k_ld32(e_va + 0x0Cull, &ubh) == 0) continue;
        if (np2k_slot_overlaps((int32_t)ucx, (int32_t)ucy, (int32_t)ubw,
                               (int32_t)ubh, ix1, iy1, ix2, iy2) != 0)
            return 1u;
    }
    return 0u;
}

/* body_box multi-person association: two parts may be paired only if one body
 * box holds both, or if no body box claims either of them. */
__attribute__((noinline))
static int np2k_same_body(const uint16_t (*lb)[6], uint32_t n,
                          uint32_t ax, uint32_t ay, uint32_t bx, uint32_t by)
{
    uint32_t k, claimed = 0u;
    for (k = 0u; k < n; k++) {
        int a, b;
        if (lb[k][5] != NP2K_P_BODY || lb[k][4] < 260u) continue;
        a = np2k_in_box(ax, ay, lb[k][0], lb[k][1], lb[k][2], lb[k][3]);
        b = np2k_in_box(bx, by, lb[k][0], lb[k][1], lb[k][2], lb[k][3]);
        if (a != 0 && b != 0) return 1;
        if (a != 0 || b != 0) claimed = 1u;
    }
    return (claimed == 0u) ? 1 : 0;
}

/* Two merged-class shoulders: best one (index *a) plus the best other one with
 * a plausible shoulder span from it (index *b). */
__attribute__((noinline))
static int np2k_shoulder_pair(const uint16_t (*lb)[6], uint32_t n,
                              uint32_t min_sc, uint32_t *a, uint32_t *b)
{
    uint32_t k, s0 = 0u, s1 = 0u, i0 = 0u, i1 = 0u;
    for (k = 0u; k < n; k++) {
        if (lb[k][5] == NP2K_P_SHOULDER && lb[k][4] >= min_sc &&
            lb[k][4] > s0) {
            s0 = lb[k][4]; i0 = k;
        }
    }
    if (s0 == 0u) return 0;
    for (k = 0u; k < n; k++) {
        uint32_t spx, spy;
        if (k == i0 || lb[k][5] != NP2K_P_SHOULDER || lb[k][4] < min_sc ||
            lb[k][4] <= s1) continue;
        spx = np2k_absdiff(lb[k][0], lb[i0][0]);
        spy = np2k_absdiff(lb[k][1], lb[i0][1]);
        if (spx < 8u || spx > 220u || spy > np2k_max32(spx, 48u)) continue;
        if (np2k_same_body(lb, n, lb[i0][0], lb[i0][1],
                           lb[k][0], lb[k][1]) == 0) continue;
        s1 = lb[k][4]; i1 = k;
    }
    if (s1 == 0u) return 0;
    *a = i0; *b = i1;
    return 1;
}

typedef struct np2k_spine {
    uint32_t hx, hy, hsz, score;   /* projected head, 384x256 space */
    uint32_t tx, ty, span;         /* torso centre and length       */
} np2k_spine_t;

/* Tier 3s: rigid spinal-centerline head projection.  neck_base + pelvis_mid
 * (k = 96/256), else neck_base + chest_mid (k = 192/256).  Shift only, no
 * division.  The result is a head box, never an eye. */
__attribute__((noinline))
static int np2k_spine_solve(const uint16_t (*lb)[6], uint32_t n,
                            uint32_t neck_min, uint32_t part_min,
                            np2k_spine_t *out)
{
    uint32_t i, j, best = 0u;

    for (i = 0u; i < n; i++) {
        uint32_t nx = lb[i][0], ny = lb[i][1];
        uint32_t ch_sc = 0u, ch = 0u, pv_sc = 0u, pv = 0u, o, span, sc;
        int32_t k_q8, hx, hy;
        if (lb[i][5] != NP2K_P_NECK || lb[i][4] < neck_min) continue;
        for (j = 0u; j < n; j++) {
            uint32_t d;
            if (lb[j][5] != NP2K_P_CHEST || lb[j][4] < part_min ||
                lb[j][4] <= ch_sc) continue;
            d = np2k_dist(lb[j][0], lb[j][1], nx, ny);
            if (d < 8u || d > 120u ||
                np2k_same_body(lb, n, nx, ny, lb[j][0], lb[j][1]) == 0)
                continue;
            ch_sc = lb[j][4]; ch = j;
        }
        for (j = 0u; j < n; j++) {
            uint32_t d;
            if (lb[j][5] != NP2K_P_PELVIS || lb[j][4] < part_min ||
                lb[j][4] <= pv_sc) continue;
            d = np2k_dist(lb[j][0], lb[j][1], nx, ny);
            if (d < 16u || d > 220u ||
                np2k_same_body(lb, n, nx, ny, lb[j][0], lb[j][1]) == 0)
                continue;
            /* Collinearity: the chest must lie between neck and pelvis. */
            if (ch_sc != 0u &&
                np2k_dist(lb[ch][0], lb[ch][1], nx, ny) +
                np2k_dist(lb[ch][0], lb[ch][1], lb[j][0], lb[j][1]) >
                d + (d >> 2) + 16u) continue;
            pv_sc = lb[j][4]; pv = j;
        }
        if (pv_sc != 0u) {
            o = pv; sc = pv_sc; k_q8 = 96;
        } else if (ch_sc != 0u) {
            o = ch; sc = ch_sc; k_q8 = 192;
        } else {
            continue;
        }
        if (lb[i][4] < sc) sc = lb[i][4];
        if (sc <= best) continue;
        best = sc;
        span = np2k_dist(nx, ny, lb[o][0], lb[o][1]);
        hx = (int32_t)nx + ((((int32_t)nx - (int32_t)lb[o][0]) * k_q8) >> 8);
        hy = (int32_t)ny + ((((int32_t)ny - (int32_t)lb[o][1]) * k_q8) >> 8);
        out->hx = (uint32_t)np2k_clamp_s32(hx, 0, 383);
        out->hy = (uint32_t)np2k_clamp_s32(hy, 0, 255);
        out->hsz = np2k_clamp32((pv_sc != 0u) ? (span >> 2) : (span >> 1),
                                24u, 88u);
        out->score = sc;
        out->tx = (nx + lb[o][0]) >> 1;
        out->ty = (ny + lb[o][1]) >> 1;
        out->span = span;
    }
    return (best != 0u) ? 1 : 0;
}

/* C30 60 Hz: H1(N+1) can run before H2(N), so remember the last 4 H1 ctxs. */
static z8p_np2k_h1_ring_t *np2k_h1_ring_ptr(void)
{
    uint8_t *dma = z8p_get_dma();
    if (dma == 0) return 0;
    return (z8p_np2k_h1_ring_t *)(void *)(dma + Z8P_NP2K_H1_RING_OFF);
}

static void np2k_h1_ctx_record(uint64_t ctx)
{
    z8p_np2k_h1_ring_t *r = np2k_h1_ring_ptr();
    uint32_t k;
    if (r == 0 || ctx == 0ull) return;
    if (r->magic != Z8P_NP2K_H1_RING_MAGIC) {
        np2k_memzero(r, (uint32_t)sizeof(*r));
        r->magic = Z8P_NP2K_H1_RING_MAGIC;
    }
    for (k = 0u; k < 4u; k++) {
        if (r->ctx[k] == ctx) return;
    }
    r->ctx[r->idx & 3u] = ctx;
    r->idx++;
    np2k_dmb();
}

static int np2k_h1_ctx_match(const z8p_np2k_dual_t *d, uint64_t fctx)
{
    const z8p_np2k_h1_ring_t *r;
    uint32_t k;
    if (fctx == 0ull) return 0;
    if (fctx == d->h1_last_ctx) return 1;
    r = np2k_h1_ring_ptr();
    if (r == 0 || r->magic != Z8P_NP2K_H1_RING_MAGIC) return 0;
    for (k = 0u; k < 4u; k++) {
        if (r->ctx[k] == fctx) return 1;
    }
    return 0;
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
    z8p_np2k_rev14_t *rev14;
    uint64_t frame_ctx, buckets_va = 0ull, u_ox = 0ull, u_oy = 0ull, u_sc = 0ull;
    uint64_t now_cv;
    int64_t off_x, off_y, scale;
    uint16_t raw_w = 0u, raw_h = 0u;
    uint16_t lf[Z8P_NP2K_MAX_BOXES][6];
    uint32_t ctx_mask = 0u, cnt0 = 0u, cnt1 = 0u, cnt2 = 0u, cnt4 = 0u, cnt5 = 0u;
    uint32_t ipu_sched, eyes_safe, i, j, k, nf = 0u;
    uint32_t lock_fresh = 0u, plx = 0u, ply = 0u, lone_eye_seen = 0u;
    uint32_t cold_start = 0u, native_warm = 0u;
    uint32_t prev_eye_streak;
    uint64_t bkt_ptr_2720 = 0ull;
    int bkt_ptr_ok = 0, bkt_eye_block = 0;
    uint8_t done0 = 0u, done4 = 0u, skip0 = 0u, skip4 = 0u;
    np2k_up_cand_t cands[4];
    np2k_up_cand_t sel;
    uint32_t ncand = 0u;
    uint32_t wrote = 0u, wrote_eye = 0u, fast_pan = 0u, odd60_head_only = 0u;
    uint32_t roi_mode = 0u, roi_x1 = 0u, roi_y1 = 0u, roi_x2 = 0u, roi_y2 = 0u;
    uint32_t state0 = 0u, ppl_occ = 0u, roi_filter = 0u;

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

    /* Triple structural proof: h2_arg == a recent H1 ctx + 0x29A8 AND
     * *(u64*)(h2_arg + 0x40) == frame_ctx + 0x60. */
    if (h2_arg < 0x29A8ull || np2k_ram_ok(h2_arg, 0x50u) == 0) {
        np2k_inc_pack(&up->up_skip_pack, 0u);
        return;
    }
    frame_ctx = h2_arg - 0x29A8ull;
    if (np2k_h1_ctx_match(d, frame_ctx) == 0 ||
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
    /* 04.74 DSH B2: validate Nikon's own bucket-base pointer at frame+0x2720.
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
                  np2k_fresh(c, live->up_lock_cv, 700u) != 0) ? 1u : 0u;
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
    /* 05.29 cold start: no native IPU-700 person, and no warm UPIN injection
     * continuing one, within 1.5 s.  Cold injections never clear cold start. */
    native_warm = (live->up_native_seen_cv != 0ull &&
                   np2k_fresh(c, live->up_native_seen_cv, 1500u) != 0) ? 1u : 0u;
    cold_start = (native_warm == 0u &&
                  !(ipu_sched != 0u && (cnt0 != 0u || cnt2 != 0u))) ? 1u : 0u;
    if (cold_start == 0u) live->up_cold_streak = 0u;
    if (ipu_sched != 0u && done0 == 0u) {
        np2k_inc_pack(&up->up_skip_pack, 8u);
        live->up_eye_streak = (uint8_t)prev_eye_streak;
        /* 04.81: defer this exact 0x1F skeleton frame to Hook #13, which
         * runs right after Stage 1 sets done0 = 1 and BEFORE Stage 2. */
        live->up_pend_fctx = frame_ctx;
        live->up_pend_n = n;
        return;
    }

    /* Rev14 Sony AF_ALIGN / SLAVE ROI (DMA+0x7840). */
    rev14 = np2k_rev14_get();
    roi_mode = np2k_af_roi_read(c, rev14,
                                &roi_x1, &roi_y1, &roi_x2, &roi_y2);
    /* Rev15 brief-occlusion LH: 80..600 ms after the last valid UPIN pose,
     * widen the SLAVE box by 16 px so an emerging occluded target re-enters
     * before the 700 ms lock-fresh window expires. */
    ppl_occ = (live->up_last_ok_cv != 0ull &&
               np2k_fresh(c, live->up_last_ok_cv, 80u) == 0 &&
               np2k_fresh(c, live->up_last_ok_cv, 600u) != 0) ? 1u : 0u;
    if (roi_mode == 2u && ppl_occ != 0u) {
        np2k_roi_expand(&roi_x1, &roi_y1, &roi_x2, &roi_y2, 16u);
    }
    if (roi_mode != 0u && lock_fresh != 0u &&
        np2k_box_overlaps_roi(plx, ply, live->up_lock_w, live->up_lock_h,
                              roi_x1, roi_y1, roi_x2, roi_y2) == 0) {
        live->up_lock_valid = 0u;
        lock_fresh = 0u;
    }
    state0 = (ipu_sched != 0u && (cnt0 != 0u || cnt2 != 0u)) ? 1u : 0u;
    /* Rev15: candidates are always ROI-filtered under SLAVE; under AF_ALIGN
     * the Rev14 State 0 native exemption stays intact. */
    roi_filter = (roi_mode == 2u || (state0 == 0u && roi_mode == 1u)) ? 1u : 0u;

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
    /* Tier 1: corroborated eye.  Cold: eye >= 480 + head/nose/ear >= 360
     * (64 px) or neck/shoulder >= 380 (96 px).  Warm: eye >= 320 + part >= 260
     * (80 px).  A second eye within 48 px pairs but never corroborates. */
    for (i = 0u; i < n; i++) {
        uint32_t cl = lb[i][5], sc = lb[i][4], corr = 0u;
        uint32_t mh_sc = 0u, mhx = 0u, mhy = 0u, mhw = 0u, mhh = 0u;
        uint32_t oe_sc = 0u, oex = 0u, oey = 0u;
        np2k_up_cand_t cand;
        if (cl != NP2K_P_EYE || sc < (cold_start != 0u ? 450u : 250u)) continue;
        for (j = 0u; j < n; j++) {
            uint32_t c2 = lb[j][5], s2 = lb[j][4];
            uint32_t s_min = 220u, d_max = 112u;
            if (j == i) continue;
            if (c2 == NP2K_P_EYE) {
                if (s2 >= (cold_start != 0u ? 300u : 220u) && s2 > oe_sc &&
                    np2k_dist(lb[j][0], lb[j][1], lb[i][0], lb[i][1]) <= 48u) {
                    oe_sc = s2; oex = lb[j][0]; oey = lb[j][1];
                }
                continue;
            }
            if (c2 != NP2K_P_HEAD && c2 != NP2K_P_NOSE && c2 != NP2K_P_EAR &&
                c2 != NP2K_P_NECK && c2 != NP2K_P_SHOULDER &&
                !(c2 == NP2K_P_ELBOW && cold_start == 0u)) continue;
            if (cold_start != 0u) {
                if (c2 == NP2K_P_NECK || c2 == NP2K_P_SHOULDER) {
                    s_min = 320u; d_max = 96u;
                } else {
                    s_min = 300u; d_max = 80u;
                }
            }
            if (s2 < s_min) continue;
            /* 04.76: neck/shoulders/elbow must sit anatomically below the eye. */
            if ((c2 == NP2K_P_NECK || c2 == NP2K_P_SHOULDER ||
                 c2 == NP2K_P_ELBOW) &&
                lb[j][1] < lb[i][1] + 10u) continue;
            if (np2k_dist(lb[j][0], lb[j][1], lb[i][0], lb[i][1]) > d_max) continue;
            corr = 1u;
            if (c2 == NP2K_P_HEAD && s2 > mh_sc &&
                np2k_dist(lb[j][0], lb[j][1], lb[i][0], lb[i][1]) <= 64u) {
                mh_sc = s2; mhx = lb[j][0]; mhy = lb[j][1];
                mhw = lb[j][2]; mhh = lb[j][3];
            }
        }
        if (corr == 0u) {
            /* Tier 1b: tree-peek single eye (cls 0 >= 360) with no
             * corroborating part, ONLY within 40 px of the fresh locked
             * target.  Disabled on cold start. */
            if (cold_start == 0u && sc >= 280u && lock_fresh != 0u &&
                np2k_dist(lb[i][0], lb[i][1], plx, ply) <= 56u) {
                uint32_t sz = np2k_clamp32(
                    np2k_max32((uint32_t)lb[i][2] * 4u, 28u), 24u, 96u);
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
                np2k_memzero(&cand, (uint32_t)sizeof(cand));
                cand.tier = 1u;
                cand.is_ext = 1u;
                cand.base_score = sc;
                cand.has_face = 1u;
                cand.hx = lb[i][0]; cand.hy = lb[i][1];
                cand.hw = sz; cand.hh = sz;
                cand.has_le = 1u; cand.lex = lb[i][0]; cand.ley = lb[i][1];
                if (!(roi_filter != 0u &&
                      np2k_ppl_cand_in_roi(lb, n, &cand, roi_mode, roi_x1, roi_y1, roi_x2,
                                           roi_y2) == 0))
                    np2k_up_add_cand(cands, &ncand, &cand);
            }
            continue;
        }
        /* Moderate-score eyes only match near the tracked person; a >= 440
         * corroborated eye may still switch subjects. */
        if (cold_start == 0u && lock_fresh != 0u && sc < 440u &&
            np2k_dist(lb[i][0], lb[i][1], plx, ply) > 120u) continue;
        np2k_memzero(&cand, (uint32_t)sizeof(cand));
        cand.tier = 1u;
        cand.base_score = sc + (mh_sc != 0u ? 60u : 0u) + (oe_sc != 0u ? 40u : 0u);
        cand.has_face = 1u;
        /* Merged eye class: smaller x is le, larger x is re. */
        cand.has_le = 1u; cand.lex = lb[i][0]; cand.ley = lb[i][1];
        if (oe_sc != 0u) {
            cand.has_re = 1u;
            if (oex < (uint32_t)lb[i][0]) {
                cand.lex = oex; cand.ley = oey;
                cand.rex = lb[i][0]; cand.rey = lb[i][1];
            } else {
                cand.rex = oex; cand.rey = oey;
            }
        }
        if (mh_sc != 0u) {
            cand.hx = mhx; cand.hy = mhy; cand.hw = mhw; cand.hh = mhh;
        } else {
            uint32_t sz = np2k_clamp32(np2k_max32((uint32_t)lb[i][2] * 4u, 28u), 24u, 96u);
            cand.hx = (oe_sc != 0u) ? ((lb[i][0] + oex) >> 1) : lb[i][0];
            cand.hy = (oe_sc != 0u) ? ((lb[i][1] + oey) >> 1) : lb[i][1];
            cand.hw = sz; cand.hh = sz;
        }
        if (!(roi_filter != 0u &&
              np2k_ppl_cand_in_roi(lb, n, &cand, roi_mode, roi_x1, roi_y1, roi_x2, roi_y2) == 0))
            np2k_up_add_cand(cands, &ncand, &cand);
    }

    /* Tier 2: semi-occluded/profile head_box + part.  Face/Head ONLY, never
     * an eye.  Cold: head >= 500 + nose/ear >= 360 (64 px).  Warm: head >= 320
     * + nose/ear/neck/shoulder >= 260 (80 px), near the lock when Nikon sees
     * nobody. */
    for (i = 0u; i < n; i++) {
        uint32_t sc = lb[i][4], corr = 0u, fcue = 0u;
        uint32_t s_min = (cold_start != 0u) ? 320u : 230u;
        uint32_t d_max = (cold_start != 0u) ? 80u : 96u;
        np2k_up_cand_t cand;
        if (lb[i][5] != NP2K_P_HEAD || sc < (cold_start != 0u ? 440u : 280u))
            continue;
        for (j = 0u; j < n; j++) {
            uint32_t c2 = lb[j][5], s2 = lb[j][4], face;
            face = (c2 == NP2K_P_NOSE || c2 == NP2K_P_EAR) ? 1u : 0u;
            if (face == 0u && (cold_start != 0u ||
                (c2 != NP2K_P_NECK && c2 != NP2K_P_SHOULDER))) continue;
            if (s2 < s_min) continue;
            if (np2k_dist(lb[j][0], lb[j][1], lb[i][0], lb[i][1]) > d_max) continue;
            corr = 1u;
            if (face != 0u) fcue = 1u;
        }
        if (corr == 0u) continue;
        if (cold_start == 0u && lock_fresh != 0u &&
            (ipu_sched == 0u || (cnt0 == 0u && cnt2 == 0u)) &&
            np2k_dist(lb[i][0], lb[i][1], plx, ply) > 96u &&
            !(sc >= 480u && fcue != 0u)) continue;
        np2k_memzero(&cand, (uint32_t)sizeof(cand));
        cand.tier = 2u;
        cand.base_score = sc;
        cand.has_face = 1u;
        cand.hx = lb[i][0]; cand.hy = lb[i][1];
        cand.hw = lb[i][2]; cand.hh = lb[i][3];
        if (!(roi_filter != 0u &&
              np2k_ppl_cand_in_roi(lb, n, &cand, roi_mode, roi_x1, roi_y1, roi_x2, roi_y2) == 0))
            np2k_up_add_cand(cands, &ncand, &cand);
    }

    /* Tier 2b: nose (>= 320, within 80 px of the lock) + ear/neck/shoulder
     * (>= 260 within 80 px) -> small head, never an eye. */
    for (i = 0u; i < n; i++) {
        uint32_t nx = lb[i][0], ny = lb[i][1], sc = lb[i][4];
        uint32_t best = 0u, best_sc = 0u, dd = 0u;
        np2k_up_cand_t cand;
        if (cold_start != 0u || lock_fresh == 0u) break;
        if (lb[i][5] != NP2K_P_NOSE || sc < 320u ||
            np2k_dist(nx, ny, plx, ply) > 80u) continue;
        for (j = 0u; j < n; j++) {
            uint32_t c2 = lb[j][5], s2 = lb[j][4], d2;
            if ((c2 != NP2K_P_EAR && c2 != NP2K_P_NECK &&
                 c2 != NP2K_P_SHOULDER) || s2 < 260u) continue;
            d2 = np2k_dist(lb[j][0], lb[j][1], nx, ny);
            if (d2 > 80u) continue;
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
        if (!(roi_filter != 0u &&
              np2k_ppl_cand_in_roi(lb, n, &cand, roi_mode, roi_x1, roi_y1, roi_x2, roi_y2) == 0))
            np2k_up_add_cand(cands, &ncand, &cand);
    }
    if (lone_eye_seen == 0u) live->up_lone_eye_streak = 0u;

    /* Tier 3s: back-turned / bent / crouched spine projection.  Head box
     * only (no Face bucket, no eye).  Cold candidates use higher floors and
     * still have to pass the 2-frame cold gate below. */
    {
        np2k_spine_t sp;
        if (np2k_spine_solve(lb, n, cold_start != 0u ? 400u : 300u,
                             cold_start != 0u ? 380u : 280u, &sp) != 0 &&
            (cold_start != 0u || lock_fresh == 0u ||
             np2k_dist(sp.hx, sp.hy, plx, ply) <= 120u)) {
            np2k_up_cand_t cand;
            np2k_memzero(&cand, (uint32_t)sizeof(cand));
            cand.tier = 3u;
            cand.is_ext = 1u;
            cand.base_score = sp.score;
            cand.hx = sp.hx; cand.hy = sp.hy;
            cand.hw = sp.hsz; cand.hh = sp.hsz;
            cand.has_body = 1u;
            cand.bx = sp.tx; cand.by = sp.ty;
            cand.bw = np2k_clamp32(sp.span, 36u, 200u);
            cand.bh = cand.bw;
            if (!(roi_filter != 0u &&
                  np2k_ppl_cand_in_roi(lb, n, &cand, roi_mode, roi_x1, roi_y1, roi_x2,
                                       roi_y2) == 0))
                np2k_up_add_cand(cands, &ncand, &cand);
        }
    }

    /* Tier 3a (warm + lock only): dual shoulders (>= 300, spx >= 8) + 3rd
     * part >= 250 or both >= 340, midpoint within 112 px of the lock. */
    if (cold_start == 0u && lock_fresh != 0u) {
        uint32_t ia = 0u, ib = 0u;
        if (np2k_shoulder_pair(lb, n, 300u, &ia, &ib) != 0) {
            uint32_t ls = lb[ia][4], lx = lb[ia][0], ly = lb[ia][1];
            uint32_t rs = lb[ib][4], rx2 = lb[ib][0], ry2 = lb[ib][1];
            uint32_t spx = np2k_absdiff(lx, rx2);
            {
                uint32_t mx = (lx + rx2) >> 1;
                uint32_t my = (ly + ry2) >> 1;
                uint32_t third = 0u, has_ear = 0u, ex2 = 0u, ey2 = 0u, es2 = 0u;
                for (j = 0u; j < n; j++) {
                    uint32_t c2 = lb[j][5], s2 = lb[j][4];
                    if (s2 < 250u || c2 == NP2K_P_SHOULDER) continue;
                    if (np2k_dist(lb[j][0], lb[j][1], mx, my) > 80u) continue;
                    third = 1u;
                    if (c2 == NP2K_P_EAR && s2 > es2 &&
                        np2k_dist(lb[j][0], lb[j][1], mx, my) <= 64u) {
                        has_ear = 1u; ex2 = lb[j][0]; ey2 = lb[j][1]; es2 = s2;
                    }
                }
                if (((ls >= 340u && rs >= 340u) || third != 0u) &&
                    np2k_dist(mx, my, plx, ply) <= 112u) {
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
                    if (!(roi_filter != 0u &&
                          np2k_ppl_cand_in_roi(lb, n, &cand, roi_mode, roi_x1, roi_y1,
                                               roi_x2, roi_y2) == 0))
                        np2k_up_add_cand(cands, &ncand, &cand);
                }
            }
        }
    }

    /* Tier 3b (04.73 a7R6-style PAF limb chain): half-body behind tree trunk!
     * Single shoulder (>= 320) paired with ear above/near (>= 270) OR elbow
     * strictly below (>= 280), predicted head within 96 px of the lock. */
    for (i = 0u; i < n; i++) {
        uint32_t cl = lb[i][5], sc = lb[i][4], sx = lb[i][0], sy = lb[i][1];
        uint32_t ear_sc = 0u, eax = 0u, eay = 0u;
        uint32_t elb_sc = 0u, elx = 0u, ely = 0u;
        uint32_t near_existing = 0u;
        if (cold_start != 0u || lock_fresh == 0u) break;
        if (cl != NP2K_P_SHOULDER || sc < 320u) continue;
        for (k = 0u; k < ncand; k++) {
            if (np2k_dist(cands[k].hx, cands[k].hy, sx, sy) <= 56u) {
                near_existing = 1u;
                break;
            }
        }
        if (near_existing != 0u) continue;
        for (j = 0u; j < n; j++) {
            uint32_t c2 = lb[j][5], s2 = lb[j][4];
            if (c2 == NP2K_P_EAR && s2 >= 270u &&
                lb[j][1] <= sy + 12u &&
                np2k_dist(lb[j][0], lb[j][1], sx, sy) <= 72u && s2 > ear_sc) {
                ear_sc = s2; eax = lb[j][0]; eay = lb[j][1];
            } else if (c2 == NP2K_P_ELBOW && s2 >= 280u &&
                       lb[j][1] >= sy + 6u &&
                       np2k_absdiff(lb[j][0], sx) <= 56u &&
                       np2k_dist(lb[j][0], lb[j][1], sx, sy) <= 96u &&
                       np2k_same_body(lb, n, sx, sy, lb[j][0], lb[j][1]) != 0 &&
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
            if (np2k_dist(cand.hx, cand.hy, plx, ply) <= 96u &&
                !(roi_filter != 0u &&
                  np2k_ppl_cand_in_roi(lb, n, &cand, roi_mode, roi_x1, roi_y1, roi_x2,
                                       roi_y2) == 0))
                np2k_up_add_cand(cands, &ncand, &cand);
        }
    }

    /* Tier 4 (warm + lock only): lone head_box (>= 360, within 64 px of the
     * lock) confirmed across >= 2 consecutive frames within 32 px. */
    if (ncand == 0u && cold_start == 0u && lock_fresh != 0u) {
        uint32_t best_sc = 0u, lx = 0u, ly = 0u, lw = 0u, lh = 0u;
        for (i = 0u; i < n; i++) {
            if (lb[i][5] == NP2K_P_HEAD && lb[i][4] >= 360u &&
                lb[i][2] >= 6u && lb[i][3] >= 6u &&
                lb[i][2] <= 140u && lb[i][3] <= 140u &&
                np2k_dist(lb[i][0], lb[i][1], plx, ply) <= 64u &&
                lb[i][4] > best_sc) {
                best_sc = lb[i][4];
                lx = lb[i][0]; ly = lb[i][1]; lw = lb[i][2]; lh = lb[i][3];
            }
        }
        if (best_sc != 0u) {
            if (live->up_lone_cv != 0ull &&
                np2k_fresh(c, live->up_lone_cv, 120u) != 0 &&
                np2k_dist(lx, ly, live->up_lone_x, live->up_lone_y) <= 32u) {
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
                if (!(roi_filter != 0u &&
                      np2k_ppl_cand_in_roi(lb, n, &cand, roi_mode, roi_x1, roi_y1, roi_x2,
                                           roi_y2) == 0))
                    np2k_up_add_cand(cands, &ncand, &cand);
            }
        }
    }

    /* ---- Rev15 3D active-tracking bystander bucket pruning ---- *
     * Only while the tracked 3D SLAVE target has a live native box does an
     * outside-ROI native bucket prove nothing is in-box; 4 consecutive such
     * frames trip the escape hatch and stop pruning.  Pruning is fully
     * reversible: the next step-1 frame re-detects native boxes. */
    if (rev14 != 0) {
        if (roi_mode != 2u) {
            rev14->ppl_slave_out_cnt = 0u;
        } else if (ipu_sched != 0u && done0 != 0u &&
                   (cnt0 != 0u || cnt1 != 0u || cnt2 != 0u ||
                    (done4 != 0u && (cnt4 != 0u || cnt5 != 0u)))) {
            uint32_t px1 = (roi_x1 > 20u) ? (roi_x1 - 20u) : 0u;
            uint32_t px2 = (roi_x2 + 20u > 383u) ? 383u : (roi_x2 + 20u);
            uint32_t py1 = (roi_y1 > 20u) ? (roi_y1 - 20u) : 0u;
            uint32_t py2 = (roi_y2 + 20u > 255u) ? 255u : (roi_y2 + 20u);
            int32_t ix1 = np2k_q10_round((int64_t)px1 * scale + off_x);
            int32_t iy1 = np2k_q10_round((int64_t)py1 * scale + off_y);
            int32_t ix2 = np2k_q10_round((int64_t)px2 * scale + off_x);
            int32_t iy2 = np2k_q10_round((int64_t)py2 * scale + off_y);
            uint32_t any_in = (ncand != 0u) ? 1u : 0u;
            if (any_in == 0u &&
                (np2k_bkt_any_in_roi(buckets_va, 0u, cnt0, ix1, iy1,
                                     ix2, iy2) != 0u ||
                 np2k_bkt_any_in_roi(buckets_va, 2u, cnt2, ix1, iy1,
                                     ix2, iy2) != 0u)) {
                any_in = 1u;
            }
            if (any_in != 0u) {
                rev14->ppl_slave_out_cnt = 0u;
            } else if (cnt0 != 0u || cnt2 != 0u) {
                if (rev14->ppl_slave_out_cnt < 255u)
                    rev14->ppl_slave_out_cnt++;
            }
            if (rev14->ppl_slave_out_cnt < 4u) {
                cnt0 = np2k_bkt_prune_roi(buckets_va, 0u, ix1, iy1, ix2, iy2);
                cnt1 = np2k_bkt_prune_roi(buckets_va, 1u, ix1, iy1, ix2, iy2);
                cnt2 = np2k_bkt_prune_roi(buckets_va, 2u, ix1, iy1, ix2, iy2);
                if (done4 != 0u) {
                    cnt4 = np2k_bkt_prune_roi(buckets_va, 4u, ix1, iy1, ix2, iy2);
                    cnt5 = np2k_bkt_prune_roi(buckets_va, 5u, ix1, iy1, ix2, iy2);
                }
            }
        }
    }

    /* ---- State 0 (NATIVE_LOCK): IPU-700 already found Face or Head ----
     * Weld our Locked Target ID to IPU-700's native buckets, then:
     *   - if Stage 2 already produced a native eye (cnt4/cnt5) -> 100% yield;
     *   - else promote our corroborated 0x1F eye into Buckets 4 & 5 (Hook #13
     *     may have cleanly skipped Stage 2 on exactly this steady eye lock);
     *   - DSH B4 appends the missing Body behind a tree even when yielding.
     * Rev15: iterate every native slot of the chosen bucket and, under an
     * active 3D SLAVE ROI, only weld to a native slot that overlaps the
     * mapped ROI (never an outside-ROI bystander). */
    if (ipu_sched != 0u && (cnt0 != 0u || cnt2 != 0u)) {
        uint32_t icnt = (cnt0 != 0u) ? cnt0 : cnt2;
        uint64_t ibkt = buckets_va + ((cnt0 != 0u) ? 0ull : (2ull * 0x148ull));
        uint32_t best_k = 0u, found = 0u, best_in_roi = 0u, m;
        uint32_t roi_restr = (roi_mode == 2u &&
                              (rev14 == 0 ||
                               rev14->ppl_slave_out_cnt < 4u)) ? 1u : 0u;
        int32_t rix1 = np2k_q10_round((int64_t)roi_x1 * scale + off_x);
        int32_t riy1 = np2k_q10_round((int64_t)roi_y1 * scale + off_y);
        int32_t rix2 = np2k_q10_round((int64_t)roi_x2 * scale + off_x);
        int32_t riy2 = np2k_q10_round((int64_t)roi_y2 * scale + off_y);
        uint32_t best_d = 0xFFFFFFFFu;
        live->native_case1_cv = now_cv;
        live->up_native_seen_cv = now_cv;
        for (m = 0u; ncand != 0u && m < icnt && m < 10u; m++) {
            uint64_t e_va = ibkt + (uint64_t)m * 32ull;
            uint32_t u_icx = 0u, u_icy = 0u, u_ibw = 0u, u_ibh = 0u;
            int32_t icx, icy;
            uint32_t gate, slot_in_roi;
            if (np2k_ld32(e_va + 0x00ull, &u_icx) == 0 ||
                np2k_ld32(e_va + 0x04ull, &u_icy) == 0 ||
                np2k_ld32(e_va + 0x08ull, &u_ibw) == 0 ||
                np2k_ld32(e_va + 0x0Cull, &u_ibh) == 0) continue;
            icx = (int32_t)u_icx; icy = (int32_t)u_icy;
            slot_in_roi = (roi_mode != 0u &&
                           np2k_slot_overlaps(icx, icy, (int32_t)u_ibw,
                                              (int32_t)u_ibh, rix1, riy1,
                                              rix2, riy2) != 0) ? 1u : 0u;
            if (roi_restr != 0u && slot_in_roi == 0u) continue;
            gate = np2k_max32(u_ibw * 2u, 160u);
            for (k = 0u; k < ncand; k++) {
                int32_t cx_img = np2k_q10_round((int64_t)cands[k].hx * scale + off_x);
                int32_t cy_img = np2k_q10_round((int64_t)cands[k].hy * scale + off_y);
                int32_t dx = cx_img - icx, dy = cy_img - icy;
                uint32_t dd = (uint32_t)((dx < 0 ? -dx : dx) + (dy < 0 ? -dy : dy));
                if (dd <= gate &&
                    (found == 0u ||
                     (slot_in_roi > best_in_roi) ||
                     (slot_in_roi == best_in_roi && dd < best_d))) {
                    best_d = dd; best_k = k; found = 1u;
                    best_in_roi = slot_in_roi;
                }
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
        if (live->up_native_streak < 255u) live->up_native_streak++;
        if (live->up_native_streak >= 2u) live->up_miss_active = 0u;
        np2k_inc_pack(&up->up_skip_pack, 16u);

        /* DSH B4: Nikon missed the Body behind the tree -> append it. */
        if (cnt1 == 0u && found != 0u && sel.has_body != 0u) {
            (void)np2k_bkt_append(
                buckets_va, 1u, 0u, (int32_t)sel.bx, (int32_t)sel.by,
                (int32_t)sel.bw, (int32_t)sel.bh, off_x, off_y, scale,
                (int32_t)raw_w, (int32_t)raw_h, 940u, 0u);
        }

        if ((done4 != 0u || live->up_s2_skipped_flag != 0u) &&
            cnt4 == 0u && cnt5 == 0u) {
            /* Stage 2 completed empty or was skipped: promote our 0x1F eye. */
            if (found != 0u && sel.tier == 1u &&
                (sel.has_le != 0u || sel.has_re != 0u) && bkt_eye_block == 0) {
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
        live->up_cold_streak = 0u;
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

    /* 05.29: cold start needs 2 consecutive frames within 32 px before any
     * bucket, lock or velocity write. */
    if (cold_start != 0u) {
        if (live->up_cold_cv != 0ull &&
            np2k_fresh(c, live->up_cold_cv, 120u) != 0 &&
            np2k_dist(sel.hx, sel.hy, live->up_cold_x, live->up_cold_y) <= 32u) {
            if (live->up_cold_streak < 255u) live->up_cold_streak++;
        } else {
            live->up_cold_streak = 1u;
        }
        live->up_cold_x = (uint16_t)sel.hx;
        live->up_cold_y = (uint16_t)sel.hy;
        live->up_cold_cv = now_cv;
        if (live->up_cold_streak < 2u) {
            np2k_inc_pack(&up->up_skip_pack, 24u);
            return;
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
        uint32_t ia = 0u, ib = 0u;
        if (np2k_shoulder_pair(lb, n, 240u, &ia, &ib) != 0 &&
            np2k_dist(lb[ia][0], lb[ia][1], sel.hx, sel.hy) <= 140u &&
            np2k_dist(lb[ib][0], lb[ib][1], sel.hx, sel.hy) <= 140u) {
            uint32_t spx = np2k_absdiff(lb[ia][0], lb[ib][0]);
            sel.bx = ((uint32_t)lb[ia][0] + lb[ib][0]) >> 1;
            sel.by = (((uint32_t)lb[ia][1] + lb[ib][1]) >> 1) + (spx >> 1);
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
     * validated DSH-B2 bucket pointer disagrees with our base. */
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
    np2k_mark_eye(&live->fuse.ppl_last_eye_xy, &live->ppl_last_eye_cv,
                  z8p_np2k_map_x(sel.has_le != 0u ? sel.lex : sel.hx),
                  z8p_np2k_map_y(sel.has_le != 0u ? sel.ley : sel.hy));

    /* Keep warm pillar/tree-occlusion tracking alive indefinitely while
     * continuously tracking a previously native-confirmed person; cold-start
     * injections never stamp up_native_seen_cv so empty-scene FPs never
     * poison warm mode. */
    if (cold_start == 0u) {
        live->up_native_seen_cv = now_cv;
    }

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
/* 05.30 / Rev13 Bird Cold-Start Upstream Injection (Bird UPIN, zero hooks) */
/*   H3 x0 = frame_ctx + 0x29F8 (same header layout as H2 x0).            */
/*   Bird buckets (stride 0x148, count +0x140, u16 min-score cutoff +0x144):*/
/*   +0x144 is Nikon's u16 min-score cutoff (800 for Bird), NOT max_score.  */
/*     Body bkt 7 raw 6, Head bkt 6 raw 7, LEye bkt 11 raw 8,             */
/*     REye bkt 10 raw 9.  IPU-744 only appends, so injecting here is     */
/*   safe whether H3 completes before or after IPU-744 (H2 slot 2).      */
/*   Cold confirmation state lives in live->h1_pad75[0] (streak) and      */
/*   live->h1_pad78 (x | y << 16, pinned to the last NATIVE position).    */
/*   live->h1_pad75[1] is the 32-frame native IPU-744 Bird warm gate.     */
/* ------------------------------------------------------------------ */
typedef struct np2k_bird_up {
    uint16_t tier, has_eye, ex, ey, es, head_corr;
    uint16_t hx, hy, hw, hh;
    uint16_t bx, by, bw, bh;
    uint16_t kx, ky;
    uint16_t corr_sc, real_body, body_sc, real_head, head_sc;
} np2k_bird_up_t;

static int np2k_bird_near_xy(uint32_t lock_xy, uint32_t x, uint32_t y);

static void np2k_bird_up_body(const uint16_t (*lb)[6], uint32_t n,
                              uint32_t px, uint32_t py, uint32_t hsz,
                              uint32_t lock_xy, np2k_bird_up_t *o)
{
    uint32_t k, best = 0u, found = 0u, best_k = 0u;
    for (k = 0u; k < n; k++) {
        uint32_t encl, rank;
        if (lb[k][5] != NP2K_B_BODY || lb[k][4] < 300u) continue;
        if (lock_xy != 0u &&
            np2k_bird_near_xy(lock_xy, lb[k][0], lb[k][1]) == 0 &&
            np2k_in_box(lock_xy & 0xFFFFu, lock_xy >> 16,
                        lb[k][0], lb[k][1], lb[k][2], lb[k][3]) == 0)
            continue;
        encl = (uint32_t)np2k_in_box(px, py, lb[k][0], lb[k][1],
                                     lb[k][2], lb[k][3]);
        if (encl == 0u && np2k_dist(lb[k][0], lb[k][1], px, py) > 128u)
            continue;
        rank = lb[k][4] + (encl != 0u ? 1000u : 0u);
        if (found == 0u || rank > best) {
            best = rank; found = 1u; best_k = k;
            o->bx = lb[k][0]; o->by = lb[k][1];
            o->bw = np2k_max32(lb[k][2], 24u);
            o->bh = np2k_max32(lb[k][3], 24u);
        }
    }
    if (found == 0u) {
        uint32_t sz = np2k_clamp32(hsz * 3u, 64u, 160u);
        o->real_body = 0u; o->body_sc = 0u;
        o->bx = px;
        o->by = np2k_clamp32(py + hsz, 0u, 255u);
        o->bw = sz; o->bh = sz;
    } else {
        o->real_body = 1u; o->body_sc = lb[best_k][4];
    }
}

static int np2k_bird_part_ok(uint32_t x, uint32_t y, uint32_t score)
{
    if ((y <= 8u || y >= 226u || x <= 6u || x >= 378u) && score < 380u)
        return 0;
    return 1;
}

/* Rev15: dual-radius lock check.  A strong eye+crown (or strong bare head +
 * strong body) may re-enter from up to 60 px during brief occlusion; all
 * other paths and the pinned anchor keep the 44 px radius. */
static int np2k_bird_near_xy_r(uint32_t lock_xy, uint32_t x, uint32_t y,
                               uint32_t rad)
{
    if (lock_xy == 0u) return 1;
    return (np2k_dist(x, y, lock_xy & 0xFFFFu, lock_xy >> 16) <= rad)
           ? 1 : 0;
}

static int np2k_bird_near_xy(uint32_t lock_xy, uint32_t x, uint32_t y)
{
    return np2k_bird_near_xy_r(lock_xy, x, y, 44u);
}

static int np2k_bird_cand_near_r(const uint16_t (*lb)[6], uint32_t n,
                                 uint32_t lock_xy, uint32_t px, uint32_t py,
                                 uint32_t rad)
{
    uint32_t k;
    if (lock_xy == 0u) return 1;
    if (np2k_bird_near_xy_r(lock_xy, px, py, rad) != 0) return 1;
    for (k = 0u; k < n; k++) {
        if (lb[k][5] != NP2K_B_BODY || lb[k][4] < 300u) continue;
        if (np2k_in_box(px, py, lb[k][0], lb[k][1],
                        lb[k][2] + 16u, lb[k][3] + 16u) != 0 &&
            np2k_bird_near_xy_r(lock_xy, lb[k][0], lb[k][1], rad) != 0)
            return 1;
    }
    return 0;
}

static int np2k_bird_cand_near(const uint16_t (*lb)[6], uint32_t n,
                               uint32_t lock_xy, uint32_t px, uint32_t py)
{
    return np2k_bird_cand_near_r(lb, n, lock_xy, px, py, 44u);
}

typedef struct np2k_bird_nb {
    uint16_t x, y, w, h;
} np2k_nb_t;

typedef struct np2k_bird_scan {
    np2k_nb_t nb[6];
    np2k_nb_t nh[6];
    uint16_t  n_nb, n_nh, ipu_has_eye, ne_x, ne_y, ne_sc;
    uint16_t  native_any, anc_prio, anc_x, anc_y;
} np2k_bird_scan_t;

typedef struct np2k_bird_geo {
    uint64_t buckets_va;
    int64_t  off_x, off_y, scale;
    int32_t  rw, rh;
} np2k_bird_geo_t;

static int np2k_bird_cand_in_roi(const uint16_t (*lb)[6], uint32_t n,
                                 const np2k_bird_scan_t *sc,
                                 const uint16_t roi[5],
                                 uint32_t px, uint32_t py,
                                 uint32_t pw, uint32_t ph)
{
    uint32_t rx1 = roi[1], ry1 = roi[2], rx2 = roi[3], ry2 = roi[4];
    uint32_t k, m;

    if (np2k_box_overlaps_roi(px, py, pw, ph, rx1, ry1, rx2, ry2) != 0)
        return 1;
    /* Rev15: under SLAVE only the candidate box and an enclosing HEAD count;
     * wide BODY edge-brushing is rejected (AF_ALIGN keeps head + body). */
    for (k = 0u; k < n; k++) {
        if (!((lb[k][5] == NP2K_B_HEAD && lb[k][4] >= 220u) ||
              (roi[0] != 2u && lb[k][5] == NP2K_B_BODY &&
               lb[k][4] >= 300u))) continue;
        if (np2k_in_box(px, py, lb[k][0], lb[k][1],
                        (uint32_t)lb[k][2] + 16u,
                        (uint32_t)lb[k][3] + 16u) != 0 &&
            np2k_box_overlaps_roi(lb[k][0], lb[k][1], lb[k][2], lb[k][3],
                                  rx1, ry1, rx2, ry2) != 0) return 1;
    }
    if (sc->n_nb != 0u) {
        for (m = 0u; m < sc->n_nb; m++) {
            if (np2k_in_box(px, py, sc->nb[m].x, sc->nb[m].y,
                            (uint32_t)sc->nb[m].w + 16u,
                            (uint32_t)sc->nb[m].h + 16u) != 0 &&
                np2k_box_overlaps_roi(sc->nb[m].x, sc->nb[m].y,
                                      sc->nb[m].w, sc->nb[m].h,
                                      rx1, ry1, rx2, ry2) != 0) return 1;
        }
    }
    return 0;
}

static uint32_t np2k_bird_match_native(const np2k_nb_t *nb, uint32_t n_nb,
                                       const np2k_nb_t *nh, uint32_t n_nh,
                                       uint32_t px, uint32_t py)
{
    uint32_t m;
    if (n_nh != 0u) {
        for (m = 0u; m < n_nh; m++) {
            if (np2k_in_box(px, py, nh[m].x, nh[m].y, nh[m].w + 16u,
                            nh[m].h + 16u) != 0 ||
                np2k_dist(px, py, nh[m].x, nh[m].y) <= 32u) return 1u;
        }
        return 0u;
    }
    if (n_nb != 0u) {
        for (m = 0u; m < n_nb; m++) {
            if (np2k_in_box(px, py, nb[m].x, nb[m].y, nb[m].w + 16u,
                            nb[m].h + 16u) != 0) return 1u;
        }
    }
    return 0u;
}

/* Solve Bird v4 in 384x256 space.  Returns tier 1 (corroborated eye),
 * 2 (buried / occluded eye: multi-part head/body) or 0.  Never fabricates
 * an eye for tier 2.  warm_bird != 0 lowers the native-warm floors. */
__attribute__((noinline))
static uint32_t np2k_bird_up_solve(const uint16_t (*lb)[6], uint32_t n,
                                   uint32_t warm_bird, uint32_t lock_xy,
                                   const np2k_bird_scan_t *bscan,
                                   const uint16_t roi[5],
                                   np2k_bird_up_t *o)
{
    const np2k_nb_t *nb = bscan->nb, *nh = bscan->nh;
    uint32_t n_nb = bscan->n_nb, n_nh = bscan->n_nh;
    uint32_t i, j, best_rank = 0u, found = 0u;
    uint32_t roi_mode = roi[0];
    uint32_t has_native = (n_nb != 0u || n_nh != 0u) ? 1u : 0u;
    uint32_t eye_min = (warm_bird != 0u) ? 250u : 460u;
    uint32_t part_min = (warm_bird != 0u) ? 220u : 320u;
    uint32_t part_rad = (warm_bird != 0u) ? 56u : 52u;
    uint32_t filter_roi = 0u;

    if (n_nh == 0u) {
        if (has_native == 0u && roi_mode != 0u) filter_roi = 1u;
        else if (n_nb != 0u && roi_mode == 2u) filter_roi = 1u;
    }
    np2k_memzero(o, (uint32_t)sizeof(*o));

    /* Tier 1: eye + local head corroboration (wing never corroborates). */
    for (i = 0u; i < n; i++) {
        uint32_t head_corr = 0u, box_corr = 0u, on_wing = 0u;
        uint32_t best_sup = 0u, rank;
        if (lb[i][5] != NP2K_B_EYE || lb[i][4] < eye_min) continue;
        for (j = 0u; j < n; j++) {
            uint32_t c2 = lb[j][5], s2 = lb[j][4], d;
            if (j == i) continue;
            d = np2k_dist(lb[j][0], lb[j][1], lb[i][0], lb[i][1]);
            if (c2 == NP2K_B_BEAK || c2 == NP2K_B_CROWN) {
                if (s2 >= part_min && d <= part_rad) {
                    head_corr = 1u;
                    if (s2 > best_sup) best_sup = s2;
                }
            } else if (c2 == NP2K_B_HEAD) {
                if (s2 >= part_min &&
                    np2k_in_box(lb[i][0], lb[i][1], lb[j][0], lb[j][1],
                                lb[j][2], lb[j][3]) != 0) {
                    box_corr = 1u;
                    if (s2 > best_sup) best_sup = s2;
                }
            } else if (c2 == NP2K_B_WING) {
                if (s2 >= 320u &&
                    (d <= 24u || np2k_in_box(lb[i][0], lb[i][1], lb[j][0],
                                             lb[j][1], lb[j][2], lb[j][3])
                                   != 0)) on_wing = 1u;
            }
        }
        if (on_wing != 0u && head_corr == 0u && box_corr == 0u) continue;
        if (head_corr == 0u && box_corr == 0u) continue;
        if (has_native != 0u) {
            if (np2k_bird_match_native(nb, n_nb, nh, n_nh, lb[i][0],
                                       lb[i][1]) == 0u) continue;
        } else if (lock_xy != 0u) {
            uint32_t rad = (lb[i][4] >= 360u && best_sup >= 260u) ? 60u : 44u;
            if (np2k_bird_cand_near_r(lb, n, lock_xy, lb[i][0], lb[i][1],
                                      rad) == 0) continue;
        }
        if (filter_roi != 0u &&
            np2k_bird_cand_in_roi(lb, n, bscan, roi,
                                  lb[i][0], lb[i][1], 8u, 8u) == 0) continue;
        rank = lb[i][4] + (head_corr != 0u ? 180u : 0u) +
               (box_corr != 0u ? 80u : 0u);
        if (found == 0u || rank > best_rank) {
            found = 1u; best_rank = rank;
            o->has_eye = 1u;
            o->ex = lb[i][0]; o->ey = lb[i][1]; o->es = lb[i][4];
            o->head_corr = 1u; o->corr_sc = best_sup;
        }
    }
    if (found != 0u) {
        uint32_t hb = 0u, hbs = 0u, pt = 0u, pts = 0u, hsz;
        uint32_t hbx = 0u, hby = 0u, hbw = 0u, hbh = 0u, ptx = 0u, pty = 0u;
        for (j = 0u; j < n; j++) {
            uint32_t c2 = lb[j][5], s2 = lb[j][4];
            if (s2 < part_min) continue;
            if (c2 == NP2K_B_HEAD &&
                np2k_in_box(o->ex, o->ey, lb[j][0], lb[j][1],
                            lb[j][2], lb[j][3]) != 0) {
                if (hb == 0u || s2 > hbs) {
                    hb = 1u; hbs = s2;
                    hbx = lb[j][0]; hby = lb[j][1];
                    hbw = lb[j][2]; hbh = lb[j][3];
                }
            } else if ((c2 == NP2K_B_CROWN || c2 == NP2K_B_BEAK) &&
                       np2k_dist(lb[j][0], lb[j][1], o->ex, o->ey) <=
                           part_rad) {
                if (pt == 0u || s2 > pts) {
                    pt = 1u; pts = s2; ptx = lb[j][0]; pty = lb[j][1];
                }
            }
        }
        if (hb != 0u) {
            o->hx = hbx; o->hy = hby;
            o->hw = np2k_clamp32(hbw, 24u, 96u);
            o->hh = np2k_clamp32(hbh, 24u, 96u);
            o->real_head = 1u; o->head_sc = hbs;
        } else {
            uint32_t sz;
            if (pt == 0u) { ptx = o->ex; pty = o->ey; }
            sz = np2k_clamp32(
                np2k_dist(ptx, pty, o->ex, o->ey) * 2u + 16u, 28u, 64u);
            o->hx = (o->ex + ptx) >> 1; o->hy = (o->ey + pty) >> 1;
            o->hw = sz; o->hh = sz;
        }
        hsz = np2k_max32(o->hw, o->hh);
        np2k_bird_up_body(lb, n, o->hx, o->hy, hsz, lock_xy, o);
        o->tier = 1u;
        if (o->real_body != 0u) { o->kx = o->bx; o->ky = o->by; }
        else { o->kx = o->ex; o->ky = o->ey; }
        return 1u;
    }

    /* Tier 2a: head_box + body/beak/crown/legs.  Cold needs body >= 420
     * within 80 px or beak/crown >= 320 within 64 px (never legs-only). */
    for (i = 0u; i < n; i++) {
        uint32_t corr = 0u, body_sup = 0u;
        if (lb[i][5] != NP2K_B_HEAD ||
            lb[i][4] < ((warm_bird != 0u) ? 320u : 440u)) continue;
        for (j = 0u; j < n; j++) {
            uint32_t c2 = lb[j][5], s2 = lb[j][4], need, rad;
            if (j == i) continue;
            if (c2 == NP2K_B_BODY) {
                need = (warm_bird != 0u) ? 360u : 460u;
                rad = (warm_bird != 0u) ? 80u : 72u;
            } else if (c2 == NP2K_B_BEAK || c2 == NP2K_B_CROWN) {
                need = (warm_bird != 0u) ? 280u : 360u;
                rad = (warm_bird != 0u) ? 80u : 56u;
            } else if (c2 == NP2K_B_LEGS) {
                if (warm_bird == 0u) continue;
                need = 300u;
                rad = 80u;
            } else continue;
            if (s2 < need) continue;
            if (np2k_dist(lb[j][0], lb[j][1], lb[i][0], lb[i][1]) > rad)
                continue;
            if (c2 == NP2K_B_BODY && s2 >= 420u) body_sup = 1u;
            corr = 1u;
        }
        if (corr == 0u) continue;
        if (has_native != 0u) {
            if (np2k_bird_match_native(nb, n_nb, nh, n_nh, lb[i][0],
                                       lb[i][1]) == 0u) continue;
        } else if (lock_xy != 0u) {
            uint32_t rad = (lb[i][4] >= 380u && body_sup != 0u) ? 60u : 44u;
            if (np2k_bird_cand_near_r(lb, n, lock_xy, lb[i][0], lb[i][1],
                                      rad) == 0) continue;
        }
        if (filter_roi != 0u &&
            np2k_bird_cand_in_roi(lb, n, bscan, roi,
                                  lb[i][0], lb[i][1], lb[i][2],
                                  lb[i][3]) == 0) continue;
        if (found == 0u || lb[i][4] > best_rank) {
            found = 1u; best_rank = lb[i][4];
            o->hx = lb[i][0]; o->hy = lb[i][1];
            o->hw = np2k_clamp32(lb[i][2], 24u, 96u);
            o->hh = np2k_clamp32(lb[i][3], 24u, 96u);
            o->real_head = 1u; o->head_sc = lb[i][4];
        }
    }
    /* Tier 2b: crown + beak.  Cold 380/380 within 44 px; warm 320/320/48. */
    if (found == 0u) {
        for (i = 0u; i < n; i++) {
            if (lb[i][5] != NP2K_B_CROWN ||
                lb[i][4] < ((warm_bird != 0u) ? 320u : 420u)) continue;
            for (j = 0u; j < n; j++) {
                uint32_t dd, sc;
                if (lb[j][5] != NP2K_B_BEAK ||
                    lb[j][4] < ((warm_bird != 0u) ? 320u : 420u)) continue;
                dd = np2k_dist(lb[j][0], lb[j][1], lb[i][0], lb[i][1]);
                if (dd > ((warm_bird != 0u) ? 48u : 40u)) continue;
                sc = (lb[i][4] < lb[j][4]) ? lb[i][4] : lb[j][4];
                {
                    uint32_t mx = (lb[i][0] + lb[j][0]) >> 1;
                    uint32_t my = (lb[i][1] + lb[j][1]) >> 1;
                    if (has_native != 0u) {
                        if (np2k_bird_match_native(nb, n_nb, nh, n_nh, mx,
                                                   my) == 0u) continue;
                    } else if (np2k_bird_cand_near(lb, n, lock_xy, mx,
                                                   my) == 0) continue;
                    if (filter_roi != 0u &&
                        np2k_bird_cand_in_roi(lb, n, bscan, roi, mx, my, 28u,
                                              28u) == 0) continue;
                }
                if (found == 0u || sc > best_rank) {
                    uint32_t sz = np2k_clamp32(dd * 2u + 16u, 28u, 64u);
                    found = 1u; best_rank = sc;
                    o->hx = (lb[i][0] + lb[j][0]) >> 1;
                    o->hy = (lb[i][1] + lb[j][1]) >> 1;
                    o->hw = sz; o->hh = sz;
                }
            }
        }
    }
    /* Tier 2a/2b result: return immediately; never fall through to Tier 2c. */
    if (found != 0u) {
        np2k_bird_up_body(lb, n, o->hx, o->hy, np2k_max32(o->hw, o->hh),
                          lock_xy, o);
        o->tier = 2u;
        if (o->real_body != 0u) { o->kx = o->bx; o->ky = o->by; }
        else { o->kx = o->hx; o->ky = o->hy; }
        return 2u;
    }
    /* No cold Tier 2c fabricated head and no Tier 2c with a native bird. */
    if (warm_bird == 0u || has_native != 0u) return 0u;

    /* Tier 2c (warm, no native Bird): body + crown/beak | legs | tail |
     * warm HEAD may support. */
    {
        uint32_t body_min = 400u;
        uint32_t pk_min = (warm_bird != 0u) ? 280u : 300u;
        uint32_t leg_min = (warm_bird != 0u) ? 300u : 330u;
        uint32_t tail_min = (warm_bird != 0u) ? 320u : 345u;
        for (i = 0u; i < n; i++) {
            uint32_t pk = 0u, pks = 0u, pkx = 0u, pky = 0u, sup = 0u;
            uint32_t bt = 0u, bty = 0u, bts = 0u;
            uint32_t hb = 0u, hbx = 0u, hby = 0u, hbw = 0u, hbh = 0u, hbs = 0u;
            if (lb[i][5] != NP2K_B_BODY || lb[i][4] < body_min) continue;
            for (j = 0u; j < n; j++) {
                uint32_t c2 = lb[j][5], s2 = lb[j][4];
                if (j == i) continue;
                if (np2k_in_box(lb[j][0], lb[j][1], lb[i][0], lb[i][1],
                                lb[i][2], lb[i][3]) == 0 &&
                    np2k_dist(lb[j][0], lb[j][1], lb[i][0], lb[i][1]) > 96u)
                    continue;
                if (c2 == NP2K_B_CROWN || c2 == NP2K_B_BEAK) {
                    if (s2 < pk_min) continue;
                    sup = 1u;
                    if (pk == 0u || s2 > pks) {
                        pk = 1u; pks = s2; pkx = lb[j][0]; pky = lb[j][1];
                    }
                } else if (c2 == NP2K_B_LEGS) {
                    if (s2 >= leg_min) sup = 1u;
                } else if (c2 == NP2K_B_TAIL) {
                    if (s2 < tail_min) continue;
                    sup = 1u;
                    if (bt == 0u || s2 > bts) {
                        bt = 1u; bts = s2; bty = lb[j][1];
                    }
                } else if (c2 == NP2K_B_HEAD) {
                    if (s2 < 220u) continue;
                    if (hb == 0u || s2 > hbs) {
                        hb = 1u; hbs = s2;
                        hbx = lb[j][0]; hby = lb[j][1];
                        hbw = lb[j][2]; hbh = lb[j][3];
                    }
                    if (warm_bird != 0u) sup = 1u;
                }
            }
            if (sup == 0u) continue;
            if (lock_xy != 0u &&
                np2k_bird_near_xy(lock_xy, lb[i][0], lb[i][1]) == 0 &&
                !(hb != 0u &&
                  np2k_bird_near_xy(lock_xy, hbx, hby) != 0) &&
                !(pk != 0u &&
                  np2k_bird_near_xy(lock_xy, pkx, pky) != 0)) continue;
            if (filter_roi != 0u &&
                np2k_bird_cand_in_roi(lb, n, bscan, roi,
                                      lb[i][0], lb[i][1], lb[i][2],
                                      lb[i][3]) == 0) continue;
            if (found != 0u && lb[i][4] <= best_rank) continue;
            found = 1u; best_rank = lb[i][4];
            if (hb != 0u && (hbs >= 260u || pk == 0u)) {
                o->hx = hbx; o->hy = hby;
                o->hw = np2k_clamp32(hbw, 24u, 96u);
                o->hh = np2k_clamp32(hbh, 24u, 96u);
                o->real_head = 1u; o->head_sc = hbs;
            } else if (pk != 0u) {
                o->hx = pkx; o->hy = pky;
                o->hw = 36u; o->hh = 36u;
                o->real_head = 0u; o->head_sc = 0u;
            } else if (bt != 0u &&
                       (bty + (uint32_t)(lb[i][3] >> 2) <=
                        (uint32_t)lb[i][1])) {
                uint32_t sz = np2k_clamp32(
                    ((lb[i][2] < lb[i][3]) ? lb[i][2] : lb[i][3]) >> 1,
                    28u, 64u);
                o->hx = lb[i][0];
                o->hy = np2k_clamp32(
                    (uint32_t)lb[i][1] + (uint32_t)(lb[i][3] >> 2),
                    0u, 255u);
                o->hw = sz; o->hh = sz;
                o->real_head = 0u; o->head_sc = 0u;
            } else {
                uint32_t sz = np2k_clamp32(
                    ((lb[i][2] < lb[i][3]) ? lb[i][2] : lb[i][3]) >> 1,
                    28u, 64u);
                o->hx = lb[i][0];
                o->hy = (lb[i][1] > (uint32_t)(lb[i][3] >> 2))
                        ? (lb[i][1] - (uint32_t)(lb[i][3] >> 2)) : 0u;
                o->hw = sz; o->hh = sz;
                o->real_head = 0u; o->head_sc = 0u;
            }
            o->bx = lb[i][0]; o->by = lb[i][1];
            o->bw = np2k_max32(lb[i][2], 24u);
            o->bh = np2k_max32(lb[i][3], 24u);
            o->real_body = 1u; o->body_sc = lb[i][4];
        }
        if (found != 0u) {
            o->tier = 2u; o->kx = o->bx; o->ky = o->by;
            return 2u;
        }
    }

    return 0u;
}

/* Append one Bird bucket entry.  +0x144 is Nikon's u16 min-score cutoff
 * (800 for Bird), NOT max_score: clamp old to <=800, default 500 on cold. */
static uint32_t np2k_bird_put(const np2k_bird_geo_t *g, uint32_t bkt,
                              uint32_t raw_cls, uint32_t x, uint32_t y,
                              uint32_t w, uint32_t h, uint32_t score)
{
    uint64_t bva = g->buckets_va + (uint64_t)bkt * 0x148ull;
    uint16_t old = 0u, thr = 0u;
    uint32_t ok;
    (void)np2k_ld16(bva + 0x144ull, &old);
    ok = (uint32_t)np2k_bkt_append(g->buckets_va, bkt, raw_cls, (int32_t)x,
                                   (int32_t)y, (int32_t)w, (int32_t)h,
                                   g->off_x, g->off_y, g->scale,
                                   g->rw, g->rh, score, 0u);
    if (ok != 0u) {
        thr = (old == 0u) ? 500u : ((old > 800u) ? 800u : old);
        (void)np2k_st16(bva + 0x144ull, thr);
    }
    return ok;
}

/* 05.30 Rev6 / Rev13: People-style cooperative Bird UPIN.  The IPU-744 raw
 * buffer is scanned read-only (classes 6..9 >= its +0x598 threshold, 800
 * fallback).  A native eye yields 100%; a native body/head without an eye
 * promotes ONLY a corroborated 0x20 eye that matches that native bird; no
 * native Bird geometry runs the cold 2-frame confirm / warm rescue injector.
 * live->h1_pad75[1] is the 32-frame native warm gate and decrements once per
 * H2 Bird frame.  H2 (0x1F entry) and H3 (0x20 Bird) rendezvous on the exact
 * same frame_ctx so the injector always sees the current frame's boxes. */
static void np2k_bird_scan_ipu744(uint64_t np2k, np2k_bird_scan_t *out)
{
    uint64_t ipu_ptr = 0ull;
    uint32_t ipu_cnt = 0u, lim = 0u, k;
    uint32_t n_nb = 0u, n_nh = 0u, ipu_has_eye = 0u;
    uint32_t ne_x = 0u, ne_y = 0u, ne_sc = 0u, native_any = 0u;
    uint32_t anc_prio = 0u, anc_sc = 0u, anc_x = 0u, anc_y = 0u;

    np2k_memzero(out, (uint32_t)sizeof(*out));
    if (np2k_ld64(np2k + 0x438ull, &ipu_ptr) != 0 &&
        np2k_ram_ok(ipu_ptr, 0x44u) != 0 &&
        np2k_ld32(ipu_ptr + 0x40ull, &ipu_cnt) != 0) {
        lim = (ipu_cnt < 16u) ? ipu_cnt : 16u;
        for (k = 0u; k < lim; k++) {
            uint64_t base = np2k + 0x490ull + (uint64_t)k * 16ull;
            uint32_t raw_cls = 0u, sc = 0u, cx, cy;
            uint16_t thr = 0u, ux = 0u, uy = 0u, uw = 0u, uh = 0u;
            int32_t rx, ry, rbw, rbh;
            if (np2k_ld32(base + 8ull, &raw_cls) == 0 ||
                np2k_ld32(base + 12ull, &sc) == 0) continue;
            if (raw_cls < 6u || raw_cls > 9u) continue;
            (void)np2k_ld16(np2k + 0x598ull + (uint64_t)raw_cls * 2ull,
                            &thr);
            if (thr == 0u) thr = 800u;
            if (sc < (uint32_t)thr) continue;
            native_any = 1u;
            if (np2k_ld16(base + 0ull, &ux) == 0 ||
                np2k_ld16(base + 2ull, &uy) == 0 ||
                np2k_ld16(base + 4ull, &uw) == 0 ||
                np2k_ld16(base + 6ull, &uh) == 0) continue;
            rx = (int32_t)(int16_t)ux;
            ry = (int32_t)(int16_t)uy;
            rbw = (int32_t)(int16_t)uw;
            rbh = (int32_t)(int16_t)uh;
            cx = (rx > 0) ? (uint32_t)rx : 0u;
            cy = (ry > 0) ? (uint32_t)ry : 0u;
            if (rbw > 0 && rbh > 0) {
                uint32_t prio = 0u;
                if (raw_cls == 6u) prio = 3u;
                else if (raw_cls == 7u) prio = 2u;
                else if (raw_cls == 8u || raw_cls == 9u) prio = 1u;
                if (prio > anc_prio || (prio == anc_prio && sc > anc_sc)) {
                    anc_prio = prio; anc_sc = sc;
                    anc_x = cx; anc_y = cy;
                }
            }
            if (raw_cls == 8u || raw_cls == 9u) {
                if (rbw > 0 && rbh > 0 &&
                    (ipu_has_eye == 0u || sc > ne_sc)) {
                    ipu_has_eye = 1u;
                    ne_x = cx; ne_y = cy; ne_sc = sc;
                }
            } else if (raw_cls == 6u) {
                if (rbw > 0 && rbh > 0 && n_nb < 6u) {
                    out->nb[n_nb].x = (uint16_t)cx;
                    out->nb[n_nb].y = (uint16_t)cy;
                    out->nb[n_nb].w = (uint16_t)rbw;
                    out->nb[n_nb].h = (uint16_t)rbh;
                    n_nb++;
                }
            } else if (raw_cls == 7u) {
                if (rbw > 0 && rbh > 0 && n_nh < 6u) {
                    out->nh[n_nh].x = (uint16_t)cx;
                    out->nh[n_nh].y = (uint16_t)cy;
                    out->nh[n_nh].w = (uint16_t)rbw;
                    out->nh[n_nh].h = (uint16_t)rbh;
                    n_nh++;
                }
            }
        }
    }
    out->n_nb = (uint16_t)n_nb; out->n_nh = (uint16_t)n_nh;
    out->ipu_has_eye = (uint16_t)ipu_has_eye;
    out->ne_x = (uint16_t)ne_x; out->ne_y = (uint16_t)ne_y;
    out->ne_sc = (uint16_t)ne_sc;
    out->native_any = (uint16_t)native_any;
    out->anc_prio = (uint16_t)anc_prio;
    out->anc_x = (uint16_t)anc_x; out->anc_y = (uint16_t)anc_y;
}

/* Rev14/Rev15 cold VERIFY miss: up to 3 consecutive empty/tier-0 frames are
 * tolerated while the post-VERIFY cold hold is active (the 4th resets it),
 * so a 35 px/frame subject survives a brief miss.  Every call clears the
 * State-0 eye verifier. */
static void np2k_bird_cold_miss_step(z8p_np2k_live_t *live,
                                     z8p_np2k_rev14_t *rev14,
                                     uint32_t warm_bird)
{
    if (rev14 != 0) {
        rev14->bird_s0_ver_cnt = 0u;
        rev14->bird_s0_fctx = 0ull;
        rev14->bird_s0_ver_cv = 0ull;
    }
    if (warm_bird == 0u && rev14 != 0 &&
        rev14->bird_cold_hold != 0u && rev14->bird_cold_miss < 3u) {
        rev14->bird_cold_miss++;
    } else {
        live->h1_pad75[0] = 0u;
        if (rev14 != 0) {
            rev14->bird_cold_hold = 0u;
            rev14->bird_cold_miss = 0u;
            rev14->bird_status = (warm_bird != 0u) ? 2u : 0u;
        }
    }
}

/* Rev13 shared same-frame Bird injector.  Called from H2 (Order 1: H3 ran
 * first) and from H3 (Order 2: H2 ran first), so the exact frame's 0x20
 * boxes and native IPU-744 snapshot are always used. */
__attribute__((noinline))
static void np2k_bird_up_run(const z8p_control_t *c,
                             z8p_np2k_dual_t *d,
                             z8p_np2k_live_t *live,
                             uint64_t arg, uint32_t from_h3,
                             uint32_t n20, uint16_t (*lb20)[6],
                             const np2k_bird_scan_t *sc)
{
    np2k_bird_up_t s;
    np2k_bird_geo_t geo;
    z8p_np2k_rev14_t *rev14 = np2k_rev14_get();
    uint64_t arg_off = (from_h3 != 0u) ? 0x29F8ull : 0x29A8ull;
    uint64_t frame_ctx;
    union { uint64_t u64; uint32_t u32; uint16_t u16; } tv;
    uint32_t cnt_head, cnt_body, cnt_reye, cnt_leye;
    uint32_t m, q, nf = 0u, tier, warm_bird, lock_xy;
    uint32_t bsc, hsc, esc0, esc12;
    uint32_t roi_mode, eff_roi_mode;
    uint16_t roi5[5];
    uint32_t n_nb = sc->n_nb, n_nh = sc->n_nh;

    if (c == 0 || d == 0 || live == 0) return;
    if (arg < arg_off) return;
    frame_ctx = arg - arg_off;
    if (np2k_h1_ctx_match(d, frame_ctx) == 0 ||
        np2k_ram_ok(frame_ctx, 0x2A00u) == 0 ||
        np2k_ld64(arg + 0x40ull, &tv.u64) == 0 ||
        tv.u64 != frame_ctx + 0x60ull) return;
    geo.buckets_va = tv.u64;
    if (np2k_ld16(arg + 0x10ull, &tv.u16) == 0 ||
        tv.u16 < 160u || tv.u16 > 16384u) return;
    geo.rw = (int32_t)tv.u16;
    if (np2k_ld16(arg + 0x12ull, &tv.u16) == 0 ||
        tv.u16 < 120u || tv.u16 > 16384u) return;
    geo.rh = (int32_t)tv.u16;
    if (np2k_ld64(arg + 0x20ull, &tv.u64) == 0) return;
    geo.off_x = (int64_t)tv.u64;
    if (np2k_ld64(arg + 0x28ull, &tv.u64) == 0) return;
    geo.off_y = (int64_t)tv.u64;
    if (np2k_ld64(arg + 0x30ull, &tv.u64) == 0) return;
    geo.scale = (int64_t)tv.u64;
    if (geo.scale <= 0ll || geo.scale > 0x40000ll) return;
    if (np2k_ld32(geo.buckets_va + 6ull * 0x148ull + 0x140ull, &tv.u32) == 0 ||
        tv.u32 > 10u) return;
    cnt_head = tv.u32;
    if (np2k_ld32(geo.buckets_va + 7ull * 0x148ull + 0x140ull, &tv.u32) == 0 ||
        tv.u32 > 10u) return;
    cnt_body = tv.u32;
    if (np2k_ld32(geo.buckets_va + 10ull * 0x148ull + 0x140ull, &tv.u32) == 0 ||
        tv.u32 > 10u) return;
    cnt_reye = tv.u32;
    if (np2k_ld32(geo.buckets_va + 11ull * 0x148ull + 0x140ull, &tv.u32) == 0 ||
        tv.u32 > 10u) return;
    cnt_leye = tv.u32;
    if (from_h3 != 0u) {
        uint64_t h2_hdr = frame_ctx + 0x29A8ull;
        if (np2k_ram_ok(h2_hdr, 0x50u) == 0 ||
            np2k_ld64(h2_hdr + 0x40ull, &tv.u64) == 0 ||
            tv.u64 != geo.buckets_va ||
            np2k_ld16(h2_hdr + 0x10ull, &tv.u16) == 0 ||
            (int32_t)tv.u16 != geo.rw ||
            np2k_ld16(h2_hdr + 0x12ull, &tv.u16) == 0 ||
            (int32_t)tv.u16 != geo.rh ||
            np2k_ld64(h2_hdr + 0x20ull, &tv.u64) == 0 ||
            (int64_t)tv.u64 != geo.off_x ||
            np2k_ld64(h2_hdr + 0x28ull, &tv.u64) == 0 ||
            (int64_t)tv.u64 != geo.off_y ||
            np2k_ld64(h2_hdr + 0x30ull, &tv.u64) == 0 ||
            (int64_t)tv.u64 != geo.scale)
            return;
    }
    roi_mode = np2k_af_roi_read5(c, rev14, roi5);
    eff_roi_mode = (roi_mode == 2u && rev14 != 0 &&
                    rev14->slave_out_nat_cnt >= 3u) ? 0u : roi_mode;
    roi5[0] = (uint16_t)eff_roi_mode;
    warm_bird = (live->h1_pad75[1] != 0u) ? 1u : 0u;
    /* Rev15 brief-occlusion LH hold: while the warm gate is still live and
     * native Bird geometry vanished, widen the SLAVE box by 16 px (clamped)
     * to bridge a brief occlusion. */
    if (eff_roi_mode == 2u && warm_bird != 0u && n_nb == 0u && n_nh == 0u &&
        live->h1_pad75[1] < 30u) {
        roi5[1] = (roi5[1] > 16u) ? (uint16_t)(roi5[1] - 16u) : 0u;
        roi5[2] = (roi5[2] > 16u) ? (uint16_t)(roi5[2] - 16u) : 0u;
        roi5[3] = (roi5[3] + 16u > 383u) ? 383u : (uint16_t)(roi5[3] + 16u);
        roi5[4] = (roi5[4] + 16u > 255u) ? 255u : (uint16_t)(roi5[4] + 16u);
    }

    /* Step C: native eye present -> 100% yield. */
    if (sc->ipu_has_eye != 0u || cnt_leye != 0u || cnt_reye != 0u) {
        live->h1_pad75[0] = 0u;
        if (rev14 != 0) {
            rev14->bird_s0_ver_cnt = 0u;
            rev14->bird_s0_fctx = 0ull;
            rev14->bird_s0_ver_cv = 0ull;
            rev14->bird_cold_hold = 0u;
            rev14->bird_cold_miss = 0u;
        }
        if (sc->ipu_has_eye != 0u) {
            np2k_mark_eye(&live->fuse.bird_last_eye_xy,
                          &live->bird_last_eye_cv,
                          z8p_np2k_map_x(sc->ne_x), z8p_np2k_map_y(sc->ne_y));
            live->fuse.bird_last_eye_score = sc->ne_sc;
        }
        return;
    }

    /* Blocker 1 guard: on the H3-second path a native Bird whose raw count
     * was cleared must yield, never look like "no bird". */
    if (from_h3 != 0u && (cnt_head != 0u || cnt_body != 0u) &&
        n_nb == 0u && n_nh == 0u) {
        live->h1_pad75[0] = 0u;
        if (rev14 != 0) {
            rev14->bird_s0_ver_cnt = 0u;
            rev14->bird_s0_fctx = 0ull;
            rev14->bird_s0_ver_cv = 0ull;
            rev14->bird_cold_hold = 0u;
            rev14->bird_cold_miss = 0u;
        }
        return;
    }

    if (n20 > Z8P_NP2K_MAX_BOXES) n20 = Z8P_NP2K_MAX_BOXES;
    for (m = 0u; m < n20; m++) {
        if (np2k_bird_part_ok(lb20[m][0], lb20[m][1], lb20[m][4]) == 0)
            continue;
        for (q = 0u; q < 6u; q++) lb20[nf][q] = lb20[m][q];
        nf++;
    }
    if (nf == 0u) {
        np2k_bird_cold_miss_step(live, rev14, warm_bird);
        return;
    }
    lock_xy = (n_nb == 0u && n_nh == 0u && warm_bird != 0u)
              ? live->h1_pad78 : 0u;
    tier = np2k_bird_up_solve((const uint16_t (*)[6])lb20, nf, warm_bird,
                              lock_xy, sc, roi5, &s);
    if (tier == 0u) {
        np2k_bird_cold_miss_step(live, rev14, warm_bird);
        return;
    }

    bsc = (s.real_body != 0u && s.body_sc >= 430u) ? 840u : 810u;
    hsc = ((s.tier == 1u && s.head_corr != 0u && s.es >= 360u &&
            s.corr_sc >= 260u) ||
           (s.real_head != 0u && s.head_sc >= 350u)) ? 850u : 810u;
    esc0 = (s.head_corr != 0u && s.es >= 360u && s.corr_sc >= 260u) ? 880u
                                                                     : 810u;
    esc12 = (s.head_corr != 0u && s.es >= 360u && s.corr_sc >= 260u) ? 860u
                                                                      : 810u;

    if (n_nb != 0u || n_nh != 0u) {
        /* State 0: native body/head but no eye -> promote only matching eye. */
        uint32_t promote_eye = 0u;
        live->h1_pad75[0] = 0u;
        if (rev14 != 0) {
            rev14->bird_cold_hold = 0u;
            rev14->bird_cold_miss = 0u;
            rev14->bird_status = 5u;
        }
        if (s.has_eye != 0u &&
            np2k_bird_match_native(sc->nb, n_nb, sc->nh, n_nh,
                                   s.ex, s.ey) != 0u) {
            if (n_nh != 0u || (s.es >= 460u && s.corr_sc >= 320u)) {
                if (rev14 != 0) {
                    rev14->bird_s0_ver_cnt = 0u;
                    rev14->bird_s0_fctx = 0ull;
                    rev14->bird_s0_ver_cv = 0ull;
                }
                promote_eye = 1u;
            } else if (rev14 != 0) {
                if (rev14->bird_s0_fctx != frame_ctx) {
                    if (rev14->bird_s0_ver_cnt != 0u &&
                        np2k_fresh(c, rev14->bird_s0_ver_cv, 500u) != 0 &&
                        np2k_dist(s.ex, s.ey, rev14->bird_s0_ver_x,
                                  rev14->bird_s0_ver_y) <= 24u) {
                        if (rev14->bird_s0_ver_cnt < 255u)
                            rev14->bird_s0_ver_cnt++;
                    } else {
                        rev14->bird_s0_ver_cnt = 1u;
                    }
                    rev14->bird_s0_ver_x = (uint16_t)s.ex;
                    rev14->bird_s0_ver_y = (uint16_t)s.ey;
                    rev14->bird_s0_fctx = frame_ctx;
                    rev14->bird_s0_ver_cv = z8p_read_cv();
                }
                if (rev14->bird_s0_ver_cnt < 2u) {
                    np2k_dmb();
                    return;
                }
                promote_eye = 1u;
            } else {
                promote_eye = 1u;
            }
        } else if (rev14 != 0) {
            rev14->bird_s0_ver_cnt = 0u;
            rev14->bird_s0_fctx = 0ull;
            rev14->bird_s0_ver_cv = 0ull;
        }
        if (promote_eye != 0u) {
            if (n_nh == 0u && cnt_head == 0u) {
                (void)np2k_bird_put(&geo, 6u, 7u, s.hx, s.hy,
                                    s.hw, s.hh, hsc);
            }
            if (np2k_bird_put(&geo, 11u, 8u, s.ex, s.ey, 8u, 8u,
                              esc0) != 0u) {
                np2k_mark_eye(&live->fuse.bird_last_eye_xy,
                              &live->bird_last_eye_cv,
                              z8p_np2k_map_x(s.ex),
                              z8p_np2k_map_y(s.ey));
                live->fuse.bird_last_eye_score = s.es;
            }
        } else if (s.has_eye == 0u && s.real_head != 0u &&
                   n_nh == 0u && cnt_head == 0u &&
                   np2k_bird_match_native(sc->nb, n_nb, sc->nh, n_nh,
                                          s.hx, s.hy) != 0u) {
            (void)np2k_bird_put(&geo, 6u, 7u, s.hx, s.hy, s.hw, s.hh, hsc);
        }
        np2k_dmb();
        return;
    }

    /* State 1/2: no native Bird geometry -> cold confirm / warm rescue. */
    if (warm_bird == 0u) {
        uint32_t spec_max = (eff_roi_mode != 0u) ? 2u : 3u;
        uint32_t px = live->h1_pad78 & 0xFFFFu, py = live->h1_pad78 >> 16;
        if (rev14 != 0 && rev14->bird_cold_hold != 0u) {
            if (np2k_dist(s.kx, s.ky, px, py) <= 44u) {
                live->h1_pad78 = ((uint32_t)s.kx & 0xFFFFu) |
                                 ((uint32_t)s.ky << 16);
                rev14->bird_cold_miss = 0u;
                rev14->bird_status = 5u;
            } else {
                rev14->bird_cold_hold = 0u;
                rev14->bird_cold_miss = 0u;
                live->h1_pad75[0] = 1u;
                live->h1_pad78 = ((uint32_t)s.kx & 0xFFFFu) |
                                 ((uint32_t)s.ky << 16);
                rev14->bird_status = 4u;
                return;
            }
        } else {
            if (live->h1_pad75[0] != 0u &&
                np2k_dist(s.kx, s.ky, px, py) <= 24u) {
                if (live->h1_pad75[0] < 255u) live->h1_pad75[0]++;
            } else {
                live->h1_pad75[0] = 1u;
            }
            live->h1_pad78 = ((uint32_t)s.kx & 0xFFFFu) |
                             ((uint32_t)s.ky << 16);
            if (live->h1_pad75[0] < spec_max) {
                if (rev14 != 0) rev14->bird_status = 4u;
                return;
            }
            if (rev14 != 0) {
                rev14->bird_cold_hold = 1u;
                rev14->bird_cold_miss = 0u;
                rev14->bird_status = 5u;
            }
        }
    } else {
        live->h1_pad75[0] = 0u;
        if (rev14 != 0) {
            rev14->bird_s0_ver_cnt = 0u;
            rev14->bird_cold_hold = 0u;
            rev14->bird_cold_miss = 0u;
            rev14->bird_status = 2u;
        }
        /* Do NOT overwrite h1_pad78: keep the anchor pinned to the last
         * NATIVE IPU-744 position so multi-frame drift is impossible. */
    }

    if (cnt_body == 0u) {
        (void)np2k_bird_put(&geo, 7u, 6u, s.bx, s.by, s.bw, s.bh, bsc);
    }
    if (cnt_head == 0u) {
        (void)np2k_bird_put(&geo, 6u, 7u, s.hx, s.hy, s.hw, s.hh, hsc);
    }
    if (s.has_eye != 0u) {
        if (np2k_bird_put(&geo, 11u, 8u, s.ex, s.ey, 8u, 8u, esc12) != 0u) {
            np2k_mark_eye(&live->fuse.bird_last_eye_xy,
                          &live->bird_last_eye_cv,
                          z8p_np2k_map_x(s.ex), z8p_np2k_map_y(s.ey));
            live->fuse.bird_last_eye_score = s.es;
        }
    }
    np2k_dmb();
}

/* H2 entry (0x1F People completion, called when the 0x1F NP2K flag is 0). */
__attribute__((noinline))
static void np2k_upstream_bird_h2_inject(const z8p_control_t *c,
                                         z8p_np2k_dual_t *d,
                                         z8p_np2k_live_t *live,
                                         uint64_t np2k, uint64_t h2_arg,
                                         uint16_t (*lb)[6])
{
    np2k_bird_scan_t sc;
    z8p_np2k_rev14_t *rev14 = np2k_rev14_get();
    uint64_t frame_ctx;
    uint32_t prev_warm, roi_mode;
    uint16_t roi5[5];

    if (c == 0 || d == 0 || live == 0) return;

    /* Step A: read-only IPU-744 Bird scan (also runs when h2_arg == 0). */
    prev_warm = live->h1_pad75[1];
    if (live->h1_pad75[1] != 0u) live->h1_pad75[1]--;
    np2k_bird_scan_ipu744(np2k, &sc);
    roi_mode = np2k_af_roi_read5(c, rev14, roi5);
    if (rev14 != 0) {
        if (roi_mode == 2u) {
            if (sc.n_nh != 0u || sc.n_nb != 0u) {
                uint32_t overlap = 0u, m;
                for (m = 0u; m < sc.n_nh; m++) {
                    if (np2k_box_overlaps_roi(sc.nh[m].x, sc.nh[m].y,
                                              sc.nh[m].w, sc.nh[m].h,
                                              roi5[1], roi5[2], roi5[3],
                                              roi5[4]) != 0) {
                        overlap = 1u;
                        break;
                    }
                }
                if (overlap == 0u) {
                    for (m = 0u; m < sc.n_nb; m++) {
                        if (np2k_box_overlaps_roi(sc.nb[m].x, sc.nb[m].y,
                                                  sc.nb[m].w, sc.nb[m].h,
                                                  roi5[1], roi5[2], roi5[3],
                                                  roi5[4]) != 0) {
                            overlap = 1u;
                            break;
                        }
                    }
                }
                if (overlap != 0u) {
                    rev14->slave_out_nat_cnt = 0u;
                } else if (rev14->slave_out_nat_cnt < 255u) {
                    rev14->slave_out_nat_cnt++;
                }
            }
        } else {
            rev14->slave_out_nat_cnt = 0u;
        }
    }
    if (sc.native_any != 0u) {
        live->h1_pad75[1] = 32u;
        if (sc.anc_prio != 0u) {
            live->h1_pad78 = ((uint32_t)sc.anc_x & 0xFFFFu) |
                             ((uint32_t)sc.anc_y << 16);
        } else if (prev_warm == 0u) {
            live->h1_pad78 = 0u;
        }
        if (sc.ipu_has_eye != 0u) {
            np2k_mark_eye(&live->fuse.bird_last_eye_xy,
                          &live->bird_last_eye_cv,
                          z8p_np2k_map_x(sc.ne_x), z8p_np2k_map_y(sc.ne_y));
            live->fuse.bird_last_eye_score = sc.ne_sc;
        }
        if (rev14 != 0) {
            rev14->bird_cold_hold = 0u;
            rev14->bird_cold_miss = 0u;
            rev14->bird_status = 5u;
        }
    } else if (live->h1_pad75[1] == 0u && prev_warm != 0u) {
        live->h1_pad75[0] = 0u;
        live->h1_pad78 = 0u;
        if (rev14 != 0) {
            rev14->bird_s0_ver_cnt = 0u;
            rev14->bird_s0_fctx = 0ull;
            rev14->bird_s0_ver_cv = 0ull;
            rev14->bird_cold_hold = 0u;
            rev14->bird_cold_miss = 0u;
            rev14->bird_status = 0u;
        }
    }

    if (h2_arg < 0x29A8ull) return;
    frame_ctx = h2_arg - 0x29A8ull;
    if (live->up_pend_fctx == frame_ctx &&
        (live->up_pend_n & NP2K_BIRD_H2_DONE_MARK) == 0u) {
        /* Order 1: H3 already ran on this exact frame_ctx. */
        uint32_t pn = live->up_pend_n;
        live->up_pend_fctx = 0ull;
        live->up_pend_n = 0u;
        if (pn == 0u) {
            np2k_bird_cold_miss_step(live, rev14,
                                     (live->h1_pad75[1] != 0u) ? 1u : 0u);
            return;
        }
        if (pn > Z8P_NP2K_MAX_BOXES) pn = Z8P_NP2K_MAX_BOXES;
        np2k_memcpy(lb, live->boxes_20,
                    (uint32_t)(Z8P_NP2K_MAX_BOXES * 6u * 2u));
        np2k_bird_up_run(c, d, live, h2_arg, 0u, pn, lb, &sc);
    } else {
        /* Order 2: H2 ran first.  Never read stale boxes_20 and never touch
         * h1_pad75[0]; only mark this frame for the H3 that follows. */
        if (np2k_h1_ctx_match(d, frame_ctx) != 0) {
            live->up_pend_fctx = frame_ctx;
            live->up_pend_n = NP2K_BIRD_H2_DONE_MARK;
        }
    }
}

/* H3 (0x20 Bird completion) same-frame rendezvous with the H2 marker. */
__attribute__((noinline))
static void np2k_upstream_bird_h3_inject(const z8p_control_t *c,
                                         z8p_np2k_dual_t *d,
                                         z8p_np2k_live_t *live,
                                         uint64_t np2k, uint64_t h3_arg,
                                         uint32_t lpub,
                                         uint16_t (*lb)[6])
{
    np2k_bird_scan_t sc;
    z8p_np2k_rev14_t *rev14 = np2k_rev14_get();
    uint64_t frame_ctx;
    uint8_t done2 = 0u;
    uint32_t h2_marked;

    if (c == 0 || d == 0 || live == 0) return;
    if (h3_arg < 0x29F8ull) return;
    frame_ctx = h3_arg - 0x29F8ull;
    if (np2k_h1_ctx_match(d, frame_ctx) == 0 ||
        np2k_ram_ok(frame_ctx, 0x2A00u) == 0) return;
    if (np2k_ld8_u(frame_ctx + 0x26D2ull, &done2) == 0) return;
    h2_marked = (live->up_pend_fctx == frame_ctx &&
                 live->up_pend_n == NP2K_BIRD_H2_DONE_MARK) ? 1u : 0u;
    if (h2_marked != 0u && done2 != 0u) {
        live->up_pend_fctx = 0ull;
        live->up_pend_n = 0u;
        if (lpub == 0u) {
            np2k_bird_cold_miss_step(live, rev14,
                                     (live->h1_pad75[1] != 0u) ? 1u : 0u);
            return;
        }
        np2k_bird_scan_ipu744(np2k, &sc);
        np2k_bird_up_run(c, d, live, h3_arg, 1u, lpub, lb, &sc);
    } else if (h2_marked == 0u) {
        /* Order 1 in progress (also when done2 is stale == 1 without an H2
         * marker): H3 ALWAYS defers; H2 will consume this count on the same
         * frame_ctx. */
        live->up_pend_fctx = frame_ctx;
        live->up_pend_n = lpub;
    } else {
        /* H2 marker present but done2 still 0: clear a matching pending
         * marker and drop the incomplete frame. */
        if (live->up_pend_fctx == frame_ctx) {
            live->up_pend_fctx = 0ull;
            live->up_pend_n = 0u;
        }
        return;
    }
}

/* 04.76 SP74: one-shot read-only Stage-2 / raw CDNN INT16 tensor probe.
 * Kept out-of-line so np2k_capture_common stays lean on every H2/H3 frame. */
__attribute__((noinline))
static void np2k_sp74_capture(z8p_np2k_live_t *live, uint64_t desc,
                              uint32_t lpub,
                              const uint16_t lb[Z8P_NP2K_MAX_BOXES][6])
{
    uint64_t block_va = desc - 0x40ull;
    uint64_t ptr_438 = 0ull, ptr_d08 = 0ull, ptr_d18 = 0ull, buf2_va = 0ull;
    uint32_t best = 0u, best_sc = 0u, have_eye = 0u, k;

    for (k = 0u; k < lpub; k++) {
        if (lb[k][5] == NP2K_P_EYE &&
            (have_eye == 0u || lb[k][4] >= best_sc)) {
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
        live->sp74_buf2_va = buf2_va;
        live->sp74_flags |= 3u;
    }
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
    union { uint64_t u64; uint32_t u32; uint16_t u16; } tv;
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
    if (np2k_ld32(np2k + is_off, &tv.u32) == 0) return;
    is_np2k = tv.u32;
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
        /* 05.30 Rev6: People-style Bird UPIN at the H2 entry.  All IPU-744
         * raw-buffer access is read-only; a native eye yields 100%, native
         * body/head promotes only a matching 0x20 eye, and the cold/warm
         * rescue injects body/head/eye. */
        if (which == 1u && is_np2k == 0u && d->mode_2c94 == 5u && live != 0) {
            np2k_upstream_bird_h2_inject(c, d, live, np2k, h2_arg, lb);
        }
        return;
    }
    /* 04.79.00 clean-merge-af: stop the 0x40FEEDF4 Animal-merger poisoning.
     * On every 0x1F H2 completion (even lpub == 0 or done0 == 0), set
     * skip[2] = 1 at frame_ctx + 0x2732 so Nikon's 0x40FE9E10 immediately
     * writes valid[2] = 0 and 0x40FEEDF4 skips the bogus Animal merger. */
    if (which == 1u && h2_arg >= 0x29A8ull) {
        uint64_t fctx = h2_arg - 0x29A8ull;
        if (np2k_h1_ctx_match(d, fctx) != 0 &&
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
        if (np2k_h1_ctx_match(d, fctx) != 0 &&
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
    if (np2k_ld64(np2k + out_off, &tv.u64) == 0 ||
        np2k_ram_ok(tv.u64, 0x10u) == 0) return;
    desc = tv.u64;
    *desc_p = desc;
    np2k_dmb();
    if (np2k_ld16(desc, &tv.u16) == 0) return;
    n = (uint32_t)tv.u16;
    if (np2k_ld64(desc + 8u, &tv.u64) == 0) return;
    boxes = tv.u64;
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
    /* 05.30 Bird warm gate expiry: clear both pads when the previous 0x20
     * frame is >500 ms stale, then fade the warm gate one H2 frame at a time
     * (runs for both lpub == 0 and lpub > 0, before cv_20 is overwritten). */
    if (which == 2u && live != 0) {
        if (live->cv_20 != 0ull && np2k_fresh(c, live->cv_20, 500u) == 0) {
            z8p_np2k_rev14_t *rev14 = np2k_rev14_get();
            live->h1_pad75[0] = 0u;
            if ((live->up_pend_n & NP2K_BIRD_H2_DONE_MARK) == 0u ||
                live->h1_pad75[1] < 32u) {
                live->h1_pad75[1] = 0u;
                live->h1_pad78 = 0u;
            }
            if (rev14 != 0) {
                rev14->bird_s0_ver_cnt = 0u;
                rev14->bird_s0_fctx = 0ull;
                rev14->bird_s0_ver_cv = 0ull;
                rev14->bird_cold_hold = 0u;
                rev14->bird_cold_miss = 0u;
            }
        }
    }
    np2k_live_publish(which, z8p_read_cv(), lpub, lb);
    if (which == 1u && lpub != 0u && live != 0 &&
        (live->sp74_flags & 2u) == 0u && np2k_ram_ok(desc, 0x20u) != 0) {
        np2k_sp74_capture(live, desc, lpub, lb);
    }
    if (which == 1u && h2_arg != 0ull && lpub != 0u) {
        np2k_upstream_people_inject(c, d, h2_arg, lpub, lb);
    } else if (which == 1u && live != 0 && lpub == 0u) {
        live->up_cold_streak = 0u;   /* 05.29: empty frame breaks cold streak */
    }
    /* Rev13: always clear the 0x20 desc count BEFORE the Bird handshake runs,
     * so stock Vehicle UI can never see any injected boxes. */
    (void)np2k_st16(desc, 0u);
    if (which == 2u && live != 0 && d->mode_2c94 == 5u &&
        h2_arg >= 0x29F8ull) {
        np2k_upstream_bird_h3_inject(c, d, live, np2k, h2_arg, lpub, lb);
    }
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
    {
        z8p_np2k_rev14_t *rev14 = z8p_np2k_rev14();
        if (rev14 != 0 && rev14->magic != Z8P_NP2K_REV14_MAGIC) {
            (void)np2k_rev14_init();
        }
    }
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
    np2k_h1_ctx_record(ctx);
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
    if (w != 0u && h != 0u) {
        d->stream_w = w;
        d->stream_h = h;
    }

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
        np2k_td3_probe_sample(cfg, mode);
        if (live != 0 && mode != 5u) {
            z8p_np2k_rev14_t *rev14 = np2k_rev14_get();
            live->h1_pad75[0] = 0u;
            live->h1_pad75[1] = 0u;
            live->h1_pad78 = 0u;
            if (rev14 != 0) {
                rev14->bird_s0_ver_cnt = 0u;
                rev14->bird_s0_fctx = 0ull;
                rev14->bird_s0_ver_cv = 0ull;
                rev14->bird_cold_hold = 0u;
                rev14->bird_cold_miss = 0u;
                rev14->slave_out_nat_cnt = 0u;
                rev14->bird_status = 0u;
            }
        }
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
        np2k_af_roi_store(np2k_rev14_get(), 0ull);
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
    if (np2k_h1_ctx_match(&c->np2k_dual, frame_ctx) != 0 &&
        np2k_ram_ok(frame_ctx, 0x2A00u) != 0 &&
        np2k_ld32(frame_ctx + 0x60ull + 0x140ull, &cnt0) != 0 &&
        np2k_ld32(frame_ctx + 0x60ull + 2ull * 0x148ull + 0x140ull, &cnt2) != 0) {
        /* 04.76: Hook #13 runs right after pure native IPU-700 Stage 1
         * (0x40FE6B04) and BEFORE H2/UPIN injects.  Refresh native_case1_cv on
         * a true IPU-700 Face/Head hit, and clear it immediately on a native
         * miss so H1 enters Subcase A 60Hz tree rescue on the very next frame! */
        if ((cnt0 >= 1u && cnt0 <= 10u) || (cnt2 >= 1u && cnt2 <= 10u)) {
            live->native_case1_cv = z8p_read_cv();
            live->up_native_seen_cv = z8p_read_cv();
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
static int np2k_snap_boxes_seq(const z8p_control_t *c, uint32_t which,
                               uint32_t max_ms,
                               np2k_fbox_t out[Z8P_NP2K_MAX_BOXES],
                               uint32_t *n_out, uint32_t *seq_out)
{
    z8p_np2k_live_t *live = z8p_np2k_live();
    const uint16_t (*src)[6];
    uint32_t s1, s2, n, i;
    uint64_t cv;

    *n_out = 0u;
    if (seq_out != 0) *seq_out = 0u;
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
    if (seq_out != 0) *seq_out = s2;
    return 1;
}

static int np2k_downstream_relaxed(const z8p_control_t *c,
                                   const z8p_np2k_live_t *live,
                                   uint32_t which)
{
    uint32_t h1_relief = (which == 1u && live->h1_start_cv_lo != 0u &&
                          live->h1_start_was_1f == 0u) ? 1u : 0u;
    uint32_t ipu760_act = (live->ipu760_last_cv != 0ull &&
                           np2k_fresh(c, live->ipu760_last_cv, 60u) != 0)
                          ? 1u : 0u;
    return (c->np2k_dual.mode_2c94 == 1u || h1_relief != 0u ||
            ipu760_act != 0u) ? 1u : 0u;
}

static int np2k_downstream_seq_ok(uint32_t rseq, uint32_t s,
                                  uint32_t last_rseq, uint32_t last_s,
                                  uint32_t reuse, uint32_t relaxed)
{
    if (rseq != 0u && last_rseq != 0u && rseq != last_rseq &&
        last_s != 0u && s == last_s) {
        if (relaxed == 0u || reuse >= 1u) return 0;
    }
    return 1;
}

static void np2k_downstream_seq_stamp(uint32_t rseq, uint32_t s,
                                      uint32_t *last_rseq, uint32_t *last_s,
                                      uint32_t *reuse)
{
    if (rseq != 0u && *last_rseq != 0u && rseq != *last_rseq &&
        *last_s != 0u && s == *last_s) {
        *reuse = (*reuse < 255u) ? (*reuse + 1u) : 255u;
        *last_rseq = rseq;
    } else if (rseq == 0u || rseq != *last_rseq || s != *last_s) {
        *last_rseq = rseq;
        *last_s = s;
        *reuse = 0u;
    }
}

static int np2k_downstream_slave_ok(const z8p_control_t *c,
                                    const z8p_np2k_rev14_t *rev14,
                                    uint32_t is_bird,
                                    uint32_t tx, uint32_t ty,
                                    uint32_t bx, uint32_t by,
                                    uint32_t bw, uint32_t bh,
                                    uint32_t occ_pad)
{
    uint32_t roi_mode, rx1 = 0u, ry1 = 0u, rx2 = 0u, ry2 = 0u;
    uint32_t px1, py1, px2, py2, sx1, sy1, sx2, sy2, pad;

    roi_mode = np2k_af_roi_read(c, rev14, &rx1, &ry1, &rx2, &ry2);
    if (roi_mode != 2u) return 1;
    if (is_bird != 0u && rev14 != 0 && rev14->slave_out_nat_cnt >= 3u)
        return 1;
    pad = (occ_pad != 0u) ? 20u : 8u;
    px1 = (rx1 > pad) ? (rx1 - pad) : 0u;
    px2 = (rx2 + pad > 383u) ? 383u : (rx2 + pad);
    py1 = (ry1 > pad) ? (ry1 - pad) : 0u;
    py2 = (ry2 + pad > 255u) ? 255u : (ry2 + pad);
    sx1 = z8p_np2k_map_x(px1);
    sy1 = z8p_np2k_map_y(py1);
    sx2 = z8p_np2k_map_x(px2);
    sy2 = z8p_np2k_map_y(py2);
    if ((tx >= sx1 && tx <= sx2 && ty >= sy1 && ty <= sy2) ||
        (bw > 0u && bh > 0u &&
         np2k_box_overlaps_roi(bx, by, bw, bh, sx1, sy1, sx2, sy2) != 0))
        return 1;
    return 0;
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
    uint16_t lbm[Z8P_NP2K_MAX_BOXES][6];
    const uint16_t (*lb)[6] = (const uint16_t (*)[6])(const void *)lbm;
    uint32_t bf_n = 0u, bi;
    uint32_t i, j, best_rank = 0u;
    uint32_t lsc = 0u, lhx = 0u, lhy = 0u, lhw = 0u, lhh = 0u;

    np2k_memzero(out, (uint32_t)sizeof(*out));
    for (bi = 0u; bi < n; bi++) {
        if (np2k_ppl_part_ok(b[bi].x, b[bi].y, b[bi].score) != 0) {
            np2k_memcpy(&bf[bf_n], &b[bi], (uint32_t)sizeof(bf[0]));
            lbm[bf_n][0] = (uint16_t)b[bi].x; lbm[bf_n][1] = (uint16_t)b[bi].y;
            lbm[bf_n][2] = (uint16_t)b[bi].w; lbm[bf_n][3] = (uint16_t)b[bi].h;
            lbm[bf_n][4] = (uint16_t)b[bi].score;
            lbm[bf_n][5] = (uint16_t)b[bi].cls;
            bf_n++;
        }
    }
    b = bf;
    n = bf_n;

    /* Tier 1: direct eye (cls 0) + anatomical corroboration. */
    for (i = 0u; i < n; i++) {
        uint32_t ex, ey, corr = 0u, rank;
        uint32_t hx = 0u, hy = 0u, hw = 0u, hh = 0u, hsc = 0u;
        if (b[i].cls != NP2K_P_EYE || b[i].score < min_eye) continue;
        ex = z8p_np2k_map_x(b[i].x);
        ey = z8p_np2k_map_y(b[i].y);
        if (np2k_in_roi(roi, ex, ey, 0u) == 0) continue;
        for (j = 0u; j < n; j++) {
            uint32_t c2 = b[j].cls;
            if (j == i) continue;
            if (c2 != NP2K_P_HEAD && c2 != NP2K_P_NOSE && c2 != NP2K_P_EAR &&
                c2 != NP2K_P_NECK && c2 != NP2K_P_SHOULDER &&
                c2 != NP2K_P_ELBOW) continue;
            /* 04.76: neck/shoulders/elbow must sit anatomically below the eye. */
            if ((c2 == NP2K_P_NECK || c2 == NP2K_P_SHOULDER ||
                 c2 == NP2K_P_ELBOW) &&
                b[j].y < b[i].y + 10u) continue;
            if (np2k_dist(b[j].x, b[j].y, b[i].x, b[i].y) > corr_rad) continue;
            if (c2 == NP2K_P_HEAD && b[j].score >= 220u) {
                corr = 1u;
                if (b[j].score > hsc) {
                    hsc = b[j].score;
                    hx = z8p_np2k_map_x(b[j].x); hy = z8p_np2k_map_y(b[j].y);
                    hw = z8p_np2k_map_x(b[j].w); hh = z8p_np2k_map_y(b[j].h);
                }
            } else if (b[j].score >= 220u) {
                corr = 1u;
            }
        }
        /* Only a Case 1 live Face P0 ROI (req_corr == 0) may accept an
         * uncorroborated tree-peek eye, and only from 280. */
        if (corr == 0u && (req_corr != 0u || b[i].score < 280u)) continue;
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

    /* Tier 2: semi-occluded / profile face via head_box (>= 320) + nose/ear/
     * shoulder (>= 260).  Also tracks lone head_box (>= 360, tier 4) when
     * lone_yhi != 0.  The estimated point is never written as an eye. */
    for (i = 0u; i < n; i++) {
        uint32_t hx, hy, hw, hh, corr = 0u, nx = 0u, ey_384, ex_384;
        uint32_t has_nose = 0u, has_ear = 0u, ear_y = 0u;
        if (b[i].cls != NP2K_P_HEAD || b[i].score < 280u) continue;
        hx = z8p_np2k_map_x(b[i].x);
        hy = z8p_np2k_map_y(b[i].y);
        if (np2k_in_roi(roi, hx, hy, 0u) == 0) continue;
        hw = z8p_np2k_map_x(b[i].w);
        hh = z8p_np2k_map_y(b[i].h);
        if (roi->lone_yhi != 0u && b[i].score >= 360u &&
            hy <= roi->lone_yhi && b[i].score > lsc) {
            lsc = b[i].score; lhx = hx; lhy = hy; lhw = hw; lhh = hh;
        }
        for (j = 0u; j < n; j++) {
            uint32_t c2 = b[j].cls;
            if ((c2 != NP2K_P_NOSE && c2 != NP2K_P_EAR &&
                 c2 != NP2K_P_NECK && c2 != NP2K_P_SHOULDER) ||
                b[j].score < 230u) continue;
            if (np2k_dist(b[j].x, b[j].y, b[i].x, b[i].y) > 96u) continue;
            corr = 1u;
            if (c2 == NP2K_P_NOSE) { has_nose = 1u; nx = b[j].x; }
            else if (c2 == NP2K_P_EAR) { has_ear = 1u; ear_y = b[j].y; }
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

    /* Tier 2b: nose (>= 320, inside the ROI) + ear/shoulder (>= 260 within
     * 80 px) -> synthesize a small head. */
    for (i = 0u; i < n; i++) {
        uint32_t nx, ny, best = 0u, best_sc = 0u;
        if (b[i].cls != NP2K_P_NOSE || b[i].score < 320u) continue;
        nx = b[i].x; ny = b[i].y;
        if (np2k_in_roi(roi, z8p_np2k_map_x(nx), z8p_np2k_map_y(ny), 0u) == 0)
            continue;
        for (j = 0u; j < n; j++) {
            uint32_t c2 = b[j].cls;
            if ((c2 != NP2K_P_EAR && c2 != NP2K_P_NECK &&
                 c2 != NP2K_P_SHOULDER) || b[j].score < 260u) continue;
            if (np2k_dist(b[j].x, b[j].y, nx, ny) > 80u) continue;
            if (b[j].score > best_sc) { best = 1u; best_sc = b[j].score; }
        }
        if (best == 0u) continue;
        if (out->tier == 0u || b[i].score > out->score) {
            uint32_t ex384 = nx;
            uint32_t ey384 = (ny > 8u) ? (ny - 6u) : ny;
            uint32_t hw384 = np2k_clamp32(np2k_max32(b[i].w, 16u), 16u, 96u);
            out->tier = 2u;
            out->ex = z8p_np2k_map_x(ex384);
            out->ey = z8p_np2k_map_y(ey384);
            out->score = b[i].score; out->corr = 1u; out->has_head = 1u;
            out->hx = z8p_np2k_map_x(nx); out->hy = z8p_np2k_map_y(ny);
            out->hw = np2k_clamp32(z8p_np2k_map_x(hw384), 180u, 2200u);
            out->hh = np2k_clamp32(z8p_np2k_map_y(hw384), 180u, 2200u);
        }
    }
    if (out->tier != 0u) return 2u;

    /* Tier 3s: rigid spinal-centerline projection (head box only). */
    {
        np2k_spine_t sp;
        if (np2k_spine_solve(lb, n, 300u, 280u, &sp) != 0) {
            uint32_t ex = z8p_np2k_map_x(sp.hx);
            uint32_t ey = z8p_np2k_map_y(sp.hy);
            if (np2k_in_roi(roi, ex, ey, 0u) != 0) {
                uint32_t hw = np2k_clamp32(z8p_np2k_map_x(sp.hsz), 180u, 2200u);
                out->tier = 3u; out->ex = ex; out->ey = ey;
                out->score = sp.score; out->corr = 1u; out->has_head = 1u;
                out->hx = ex; out->hy = ey; out->hw = hw; out->hh = hw;
                return 3u;
            }
        }
    }

    /* Tier 3a: dual shoulders (>= 300, spx >= 8) with ear-anchored head or
     * neck-up projection. */
    {
        uint32_t ia = 0u, ib = 0u;
        if (np2k_shoulder_pair(lb, n, 300u, &ia, &ib) != 0) {
            uint32_t ls = lb[ia][4], lx = lb[ia][0], ly = lb[ia][1];
            uint32_t rs = lb[ib][4], rx2 = lb[ib][0], ry2 = lb[ib][1];
            uint32_t spx = np2k_absdiff(lx, rx2);
            {
                uint32_t mx = (lx + rx2) >> 1;
                uint32_t my = (ly + ry2) >> 1;
                uint32_t third = 0u, has_ear = 0u, ear_x = 0u, ear_y = 0u, es2 = 0u;
                for (j = 0u; j < n; j++) {
                    uint32_t c2 = b[j].cls;
                    if (b[j].score < 250u || c2 == NP2K_P_SHOULDER) continue;
                    if (np2k_dist(b[j].x, b[j].y, mx, my) > 80u) continue;
                    third = 1u;
                    if (c2 == NP2K_P_EAR && b[j].score > es2 &&
                        np2k_dist(b[j].x, b[j].y, mx, my) <= 64u) {
                        has_ear = 1u; ear_x = b[j].x; ear_y = b[j].y; es2 = b[j].score;
                    }
                }
                if ((ls >= 340u && rs >= 340u) || third != 0u) {
                    uint32_t up =np2k_clamp32((spx * 140u) >> 8, 12u, 72u);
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
     * (>= 320) paired with an ear above/near (>= 270, <= sy+12, dist <= 72)
     * OR an elbow strictly below (>= 280, >= sy+6, dx <= 56, dist <= 96)
     * yields a mapped eye that must still fall inside the live ROI. */
    for (i = 0u; i < n; i++) {
        uint32_t cl = b[i].cls, sc = b[i].score;
        uint32_t sx = b[i].x, sy = b[i].y;
        uint32_t ear_sc = 0u, eax = 0u, eay = 0u;
        uint32_t elb_sc = 0u, elx = 0u, ely = 0u;
        uint32_t ex, ey, hsz, hw;
        if (cl != NP2K_P_SHOULDER || sc < 320u) continue;
        for (j = 0u; j < n; j++) {
            uint32_t c2 = b[j].cls, s2 = b[j].score;
            if (c2 == NP2K_P_EAR && s2 >= 270u &&
                b[j].y <= sy + 12u &&
                np2k_dist(b[j].x, b[j].y, sx, sy) <= 72u && s2 > ear_sc) {
                ear_sc = s2; eax = b[j].x; eay = b[j].y;
            } else if (c2 == NP2K_P_ELBOW && s2 >= 280u &&
                       b[j].y >= sy + 6u &&
                       np2k_absdiff(b[j].x, sx) <= 56u &&
                       np2k_dist(b[j].x, b[j].y, sx, sy) <= 96u &&
                       np2k_same_body(lb, n, sx, sy, b[j].x, b[j].y) != 0 &&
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
    uint32_t s1f = 0u, rseq;
    z8p_np2k_rev14_t *rev14;
    uint32_t relaxed, max_ms;

    if (c == 0 || result == 0) return 0;
    live = np2k_live_ready();
    if (live == 0) return 0;
    st = &live->fuse;
    sk = &live->skm;
    st->ppl_calls++;
    rev14 = np2k_rev14_get();
    rseq = np2k_get32(result + 0x04u);
    relaxed = (uint32_t)np2k_downstream_relaxed(c, live, 1u);
    max_ms = (relaxed != 0u) ? 65u : 40u;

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
        if (np2k_snap_boxes_seq(c, 1u, max_ms, b, &n, &s1f) == 0 ||
            n == 0u) {
            st->ppl_reject_gate++; sk->ppl_rej_stale++;
            return 0;
        }
        if (rev14 != 0 &&
            np2k_downstream_seq_ok(rseq, s1f, rev14->ppl_last_rseq,
                                   rev14->ppl_last_s1f,
                                   rev14->ppl_s1f_reuse, relaxed) == 0) {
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
                rx = np2k_max32((aw * 280u) >> 8, 840u);
                ry = np2k_max32((ah * 260u) >> 8, 720u);
            } else {
                rx = (aslot == 0u) ? ((aw * 218u) >> 8) : ((aw * 192u) >> 8);
                ry = (ah * 179u) >> 8;
            }
            np2k_roi_init(&roi, 1u, acx, acy, rx, ry);
            roi.ylo = (acy > ((ah * 282u) >> 8)) ? acy - ((ah * 282u) >> 8) : 0u;
            roi.yhi = acy + ((ah * 51u) >> 8);
            roi.yband = (aslot == 1u) ? 1u : 0u;
            roi.lone_yhi = (aslot == 1u) ? (acy + ((ah * 38u) >> 8)) : 0u;
            tier = np2k_ppl_pose_solve(b, n, &roi, 250u,
                                       (aslot == 0u) ? 0u : 1u, 112u, &pose);
            if (tier != 0u &&
                np2k_downstream_slave_ok(
                    c, rev14, 0u,
                    (tier == 1u) ? pose.ex : pose.hx,
                    (tier == 1u) ? pose.ey : pose.hy,
                    acx, acy, aw, ah,
                    (live->up_miss_active != 0u || mode == 0u) ? 1u : 0u) == 0) {
                st->ppl_reject_gate++; sk->ppl_rej_roi++;
                return 0;
            }
            if (tier == 2u) {
                /* 05.29: no real eye, so never write P4.  Only a Body-only
                 * record gains a head; Face/Head records already have one. */
                if (aslot == 1u && pose.has_head != 0u) {
                    np2k_write_p0(rec, pose.hx, pose.hy, pose.hw, pose.hh,
                                  pose.score);
                    np2k_mark_eye(&st->ppl_last_eye_xy, &live->ppl_last_eye_cv,
                                  pose.hx, pose.hy);
                    sk->ppl_tier2_head++;
                    st->ppl_head_promote++;
                    if (rev14 != 0)
                        np2k_downstream_seq_stamp(
                            rseq, s1f, &rev14->ppl_last_rseq,
                            &rev14->ppl_last_s1f, &rev14->ppl_s1f_reuse);
                    return 1;
                }
                st->ppl_reject_gate++;
                return 0;
            }
            if (tier == 1u) {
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
                /* Real eye: synthesize P4.  Mirror to P3 only when P3 is empty:
                 * never shrink an already-valid P3 head box. */
                np2k_write_p4(rec, px, py, ew, sc_w);
                if (mode == 2u &&
                    (np2k_get16(rec + 0x6Au) != 0u || np2k_get16(rec + 0x64u) == 0u)) {
                    np2k_write_part(rec, 3u, px, py, ew, ew,
                                    np2k_clamp32(sc_w, 420u, 999u), 0u);
                }
                st->ppl_synth_p4++;
                live->saved_ppl_cx = (uint16_t)px;
                live->saved_ppl_cy = (uint16_t)py;
                np2k_mark_eye(&st->ppl_last_eye_xy, &live->ppl_last_eye_cv,
                              px, py);
                st->ppl_last_eye_score = es;
                if (rev14 != 0)
                    np2k_downstream_seq_stamp(
                        rseq, s1f, &rev14->ppl_last_rseq,
                        &rev14->ppl_last_s1f, &rev14->ppl_s1f_reuse);
                return 1;
            }
            if (tier == 3u || tier == 4u) {
                np2k_write_p0(rec, pose.hx, pose.hy, pose.hw, pose.hh,
                              pose.score);
                np2k_mark_eye(&st->ppl_last_eye_xy, &live->ppl_last_eye_cv,
                              pose.hx, pose.hy);
                if (tier == 3u) sk->ppl_tier3_shldr++;
                st->ppl_head_promote++;
                if (rev14 != 0)
                    np2k_downstream_seq_stamp(
                        rseq, s1f, &rev14->ppl_last_rseq,
                        &rev14->ppl_last_s1f, &rev14->ppl_s1f_reuse);
                return 1;
            }
        }
        st->ppl_reject_gate++; sk->ppl_rej_roi++;
        return 0;
    }

    /* Case 2: 05.29 short warm drop bridge only (<= 60 frames, <= 1000 ms);
     * an idle background never fabricates a People record from cold.
     * Long behind-tree tracking is owned upstream inside Nikon's native
     * tracker via UPIN; downstream bridge only cushions brief drops safely. */
    /* 04.79.00 clean-merge-af: NEVER overwrite Nikon's active mode == 1 or
     * mode == 2 tracker records with a synthetic bridge.  Only mode == 0u
     * (idle background) may use the short drop bridge. */
    ppl_bg_ok = (mode == 0u) ? 1u : 0u;
    if (ppl_bg_ok != 0u) {
        uint32_t bridge;
        uint32_t warm_ok, tier = 0u;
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
        warm_ok = (live->saved_ppl_valid != 0u && bridge < 60u &&
                   np2k_fresh(c, live->saved_ppl_cv, 1000u) != 0)
                  ? 1u : 0u;

        if (warm_ok == 0u) {
            st->ppl_reject_gate++; sk->ppl_rej_bridge++;
            return 0;
        }
        if (np2k_snap_boxes_seq(c, 1u, max_ms, b, &n, &s1f) == 0 ||
            n == 0u) {
            st->ppl_reject_gate++; sk->ppl_rej_stale++;
            return 0;
        }
        if (rev14 != 0 &&
            np2k_downstream_seq_ok(rseq, s1f, rev14->ppl_last_rseq,
                                   rev14->ppl_last_s1f,
                                   rev14->ppl_s1f_reuse, relaxed) == 0) {
            st->ppl_reject_gate++; sk->ppl_rej_stale++;
            return 0;
        }
        st->ppl_fresh_1f++;

        np2k_roi_vel_init(&roi, &live->vel_ppl, live->saved_ppl_cx,
                          live->saved_ppl_cy, 2800u, 1900u);
        tier = np2k_ppl_pose_solve(b, n, &roi, 250u, 1u, 112u, &pose);
        if (tier == 0u) {
            st->ppl_reject_gate++; sk->ppl_rej_bridge++;
            return 0;
        }
        if (np2k_downstream_slave_ok(
                c, rev14, 0u,
                (tier == 1u) ? pose.ex : pose.hx,
                (tier == 1u) ? pose.ey : pose.hy,
                live->saved_ppl_cx, live->saved_ppl_cy, 0u, 0u, 1u) == 0) {
            st->ppl_reject_gate++; sk->ppl_rej_roi++;
            return 0;
        }

        np2k_reconstruct_rec(
            result,
            (live->saved_ppl_has_tmpl != 0u) ? live->saved_ppl_rec : 0,
            1u, pose.score);
        px = pose.ex; py = pose.ey;
        if (tier == 1u) {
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
        np2k_mark_eye(&st->ppl_last_eye_xy, &live->ppl_last_eye_cv, px, py);
        st->ppl_last_eye_score = pose.score;
        live->saved_ppl_bridge_run = bridge + 1u;
        live->saved_ppl_cv = z8p_read_cv();
        st->ppl_bridge_drop++;
        if (mode == 1u || mode == 2u) sk->ppl_bridge_m1++;
        if (tier == 2u) sk->ppl_tier2_head++;
        else if (tier == 3u) sk->ppl_tier3_shldr++;
        if (rev14 != 0)
            np2k_downstream_seq_stamp(
                rseq, s1f, &rev14->ppl_last_rseq, &rev14->ppl_last_s1f,
                &rev14->ppl_s1f_reuse);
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
    uint32_t i, j, best_rank = 0u, best_i = 0u;
    const np2k_fbox_t *beak = 0, *crown = 0, *head = 0, *body = 0;

    np2k_memzero(out, (uint32_t)sizeof(*out));

    /* Tier 1: direct Bird eye scored jointly with its LOCAL head cluster.  A
     * distant head_box only fails to add a bonus; it can never veto an eye.
     * legs/tail/body only prove a bird is there.  A wing proves nothing. */
    for (i = 0u; i < n; i++) {
        uint32_t ex, ey, corr, rank;
        uint32_t head_corr = 0u, box_corr = 0u, body_corr = 0u, on_wing = 0u;
        if (b[i].cls != NP2K_B_EYE || b[i].score < 360u) continue;
        for (j = 0u; j < n; j++) {
            uint32_t c2 = b[j].cls, s2 = b[j].score, d;
            if (j == i) continue;
            d = np2k_dist(b[j].x, b[j].y, b[i].x, b[i].y);
            if ((c2 == NP2K_B_BEAK || c2 == NP2K_B_CROWN) && s2 >= 300u &&
                d <= 52u) head_corr = 1u;
            if (c2 == NP2K_B_HEAD && s2 >= 300u &&
                np2k_in_box(b[i].x, b[i].y, b[j].x, b[j].y,
                            b[j].w, b[j].h) != 0) box_corr = 1u;
            if (c2 == NP2K_B_WING && s2 >= 320u &&
                (d <= 24u || np2k_in_box(b[i].x, b[i].y, b[j].x, b[j].y,
                                         b[j].w, b[j].h) != 0)) on_wing = 1u;
            if ((c2 == NP2K_B_LEGS || c2 == NP2K_B_TAIL ||
                 c2 == NP2K_B_BODY) && s2 >= 340u && d <= 90u) body_corr = 1u;
        }
        if (on_wing != 0u && head_corr == 0u && box_corr == 0u) continue;
        corr = (head_corr | box_corr | body_corr);
        if (req_corr != 0u && corr == 0u) continue;
        ex = z8p_np2k_map_x(b[i].x);
        ey = z8p_np2k_map_y(b[i].y);
        if (np2k_in_roi(roi, ex, ey, corr) == 0) continue;
        /* Head-first ranking. */
        rank = b[i].score + (head_corr != 0u ? 180u : 0u) +
               (box_corr != 0u ? 80u : 0u) + (body_corr != 0u ? 20u : 0u);
        if (out->tier == 0u || rank > best_rank) {
            out->tier = 1u; out->ex = ex; out->ey = ey;
            out->score = b[i].score; out->corr = corr;
            best_rank = rank;
            best_i = i;
        }
    }
    if (out->tier != 0u) {
        /* Keep a head_box only if it encloses the chosen eye; otherwise
         * synthesize a tight one from eye + crown/beak. */
        const np2k_fbox_t *e = &b[best_i];
        const np2k_fbox_t *part = 0;
        for (j = 0u; j < n; j++) {
            uint32_t c2 = b[j].cls, s2 = b[j].score;
            if (s2 < 300u) continue;
            if (c2 == NP2K_B_HEAD &&
                np2k_in_box(e->x, e->y, b[j].x, b[j].y, b[j].w, b[j].h) != 0) {
                if (head == 0 || s2 > head->score) head = &b[j];
            } else if ((c2 == NP2K_B_CROWN || c2 == NP2K_B_BEAK) &&
                       np2k_dist(b[j].x, b[j].y, e->x, e->y) <= 52u) {
                if (part == 0 || s2 > part->score) part = &b[j];
            }
        }
        if (head != 0) {
            out->has_head = 1u;
            out->hx = z8p_np2k_map_x(head->x); out->hy = z8p_np2k_map_y(head->y);
            out->hw = z8p_np2k_map_x(head->w); out->hh = z8p_np2k_map_y(head->h);
        } else if (part != 0) {
            uint32_t sz = np2k_clamp32(
                np2k_dist(part->x, part->y, e->x, e->y) * 2u + 16u, 24u, 72u);
            out->has_head = 1u;
            out->hx = z8p_np2k_map_x((e->x + part->x) >> 1);
            out->hy = z8p_np2k_map_y((e->y + part->y) >> 1);
            out->hw = z8p_np2k_map_x(sz); out->hh = out->hw;
        }
        return 1u;
    }

    /* Single scan for Tier 2 / Tier 3 parts. */
    for (i = 0u; i < n; i++) {
        uint32_t ex = z8p_np2k_map_x(b[i].x);
        uint32_t ey = z8p_np2k_map_y(b[i].y);
        uint32_t cl = b[i].cls, sc = b[i].score;
        if (np2k_in_roi(roi, ex, ey, 1u) == 0) continue;
        if (cl == NP2K_B_BEAK && sc >= 380u) {
            if (beak == 0 || sc > beak->score) beak = &b[i];
        } else if (cl == NP2K_B_CROWN && sc >= 380u) {
            if (crown == 0 || sc > crown->score) crown = &b[i];
        } else if (cl == NP2K_B_HEAD && sc >= 360u) {
            if (head == 0 || sc > head->score) head = &b[i];
        } else if ((cl == NP2K_B_BODY || cl == NP2K_B_LEGS) && sc >= 360u) {
            if (body == 0 || sc > body->score) body = &b[i];
        }
    }

    /* Tier 2 (hidden eye): head_box + crown/beak, or crown + beak. */
    {
        const np2k_fbox_t *part = 0;
        uint32_t tx = 0u, ty = 0u, tw = 0u, th = 0u, sc = 0u;
        if (head != 0) {
            if (crown != 0 && np2k_dist(crown->x, crown->y,
                                        head->x, head->y) <= 52u) part = crown;
            else if (beak != 0 && np2k_dist(beak->x, beak->y,
                                            head->x, head->y) <= 52u) part = beak;
        }
        if (part != 0) {
            tx = head->x; ty = head->y; tw = head->w; th = head->h;
            sc = np2k_max32(head->score, part->score);
            if (head->score < sc) sc = head->score;
            else sc = part->score;
        } else if (beak != 0 && crown != 0 &&
                   np2k_dist(beak->x, beak->y, crown->x, crown->y) <= 45u) {
            tx = ((3u * crown->x + 2u * beak->x) * 51u) >> 8;
            ty = ((3u * crown->y + 2u * beak->y) * 51u) >> 8;
            tw = np2k_clamp32(np2k_dist(beak->x, beak->y,
                                        crown->x, crown->y) * 2u + 16u,
                              24u, 72u);
            th = tw;
            sc = (beak->score < crown->score) ? beak->score : crown->score;
        }
        if (sc != 0u) {
            out->tier = 2u; out->corr = 1u; out->has_head = 1u;
            out->ex = z8p_np2k_map_x(tx); out->ey = z8p_np2k_map_y(ty);
            out->hx = out->ex; out->hy = out->ey;
            out->hw = z8p_np2k_map_x(tw); out->hh = z8p_np2k_map_y(th);
            out->score = sc;
            return 2u;
        }
    }

    /* Tier 3 (buried head): crown/head_box + body/legs.  The target stays on
     * the head part and is never pulled toward body or legs. */
    if (body != 0) {
        const np2k_fbox_t *p = 0;
        if (crown != 0 && crown->score >= 440u &&
            np2k_dist(crown->x, crown->y, body->x, body->y) <= 120u) {
            p = crown;
            /* Without a beak, a crown under a wing box is a stripe false hit. */
            if (beak == 0) {
                for (j = 0u; j < n; j++) {
                    if (b[j].cls == NP2K_B_WING && b[j].score >= 340u &&
                        np2k_dist(b[j].x, b[j].y, crown->x, crown->y) <= 20u) {
                        p = 0;
                        break;
                    }
                }
            }
        }
        if (p == 0 && head != 0 && head->score >= 400u &&
            np2k_dist(head->x, head->y, body->x, body->y) <= 120u) p = head;
        if (p != 0) {
            uint32_t sz = np2k_clamp32(p->w, 24u, 72u);
            out->tier = 3u; out->corr = 1u; out->has_head = 1u;
            out->ex = z8p_np2k_map_x(p->x); out->ey = z8p_np2k_map_y(p->y);
            out->hx = out->ex; out->hy = out->ey;
            out->hw = z8p_np2k_map_x(sz); out->hh = out->hw;
            out->score = p->score;
            return 3u;
        }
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
    uint32_t s20 = 0u, relaxed, max_ms;
    z8p_np2k_rev14_t *rev14;
    int active = 0;

    if (c == 0 || result == 0) return 0;
    live = np2k_live_ready();
    if (live == 0) return 0;
    st = &live->fuse;
    sk = &live->skm;
    st->bird_calls++;
    rev14 = np2k_rev14_get();
    relaxed = (uint32_t)np2k_downstream_relaxed(c, live, 2u);
    max_ms = (relaxed != 0u) ? 65u : 40u;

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

    /* Rev7: no Case 2 synthetic bridge — only real active Bird records may
     * enter fusion. */
    if (active == 0 || cur_w == 0u || cur_h == 0u) {
        st->bird_reject_gate++;
        return 0;
    }

    /* Active Bird frame: latch prototype for H20 fast-panning drop bridge. */
    np2k_memcpy(live->saved_bird_rec, rec, 0x100u);
    live->saved_bird_cv = z8p_read_cv();
    live->saved_bird_valid = 1u;
    live->saved_bird_bridge_run = 0u;
    live->saved_bird_cx = (uint16_t)cur_cx;
    live->saved_bird_cy = (uint16_t)cur_cy;
    live->saved_bird_mode = mode;

    /* Yield to Nikon's native P4 eye (mode 1) or tight P3 eye box (mode 2);
     * keep the drop bridge warm and leave the record untouched. */
    if (mode == 1u && cls == 2u &&
        (cur_src == Z8P_AF_SRC_P4 ||
         (np2k_get16(rec + 0x7Eu) == 0u && np2k_get16(rec + 0x78u) > 0u &&
          np2k_get16(rec + 0x7Au) > 0u))) {
        uint32_t ncx = np2k_get16(rec + 0x74u);
        uint32_t ncy = np2k_get16(rec + 0x76u);
        live->saved_bird_cx = (uint16_t)ncx;
        live->saved_bird_cy = (uint16_t)ncy;
        np2k_vel_step(&live->vel_bird, c, ncx, ncy,
                      &px, &py, 0, &sk->last_bird_vxy, 1);
        np2k_mark_eye(&st->bird_last_eye_xy, &live->bird_last_eye_cv,
                      ncx, ncy);
        return 0;
    }
    if (mode == 2u) {
        if (np2k_get16(rec + 0x6Au) == 0u &&
            np2k_get16(rec + 0x64u) > 0u &&
            np2k_get16(rec + 0x66u) > 0u) {
            uint32_t p3x = np2k_get16(rec + 0x60u);
            uint32_t p3y = np2k_get16(rec + 0x62u);
            np2k_vel_step(&live->vel_bird, c, p3x, p3y,
                          &px, &py, 0, &sk->last_bird_vxy, 1);
            np2k_mark_eye(&st->bird_last_eye_xy, &live->bird_last_eye_cv,
                          p3x, p3y);
            return 0;
        }
        if (cur_src == Z8P_AF_SRC_P3) {
            /* Stale/flagged P3: reload anchor from live P0 (flag == 0, non-zero
             * size) so the stale P3 never steers the search; otherwise reject. */
            uint32_t p0w = np2k_get16(rec + 0x28u);
            uint32_t p0h = np2k_get16(rec + 0x2Au);
            if (np2k_get16(rec + 0x2Eu) != 0u || p0w == 0u || p0h == 0u) {
                st->bird_reject_gate++;
                return 0;
            }
            cur_cx = np2k_get16(rec + 0x24u);
            cur_cy = np2k_get16(rec + 0x26u);
            cur_w = p0w;
            cur_h = p0h;
            cur_score = np2k_get16(rec + 0x2Cu);
            p0_small = (p0w >= 48u && p0w <= Z8P_AF_P0_MAX_W &&
                        p0h >= 48u && p0h <= Z8P_AF_P0_MAX_H) ? 1u : 0u;
            cur_src = Z8P_AF_SRC_P0;
        }
    }
    if (np2k_snap_boxes_seq(c, 2u, max_ms, b, &n, &s20) == 0 || n == 0u) {
        st->bird_reject_gate++;
        return 0;
    }
    if (rev14 != 0 &&
        np2k_downstream_seq_ok(seq, s20, rev14->bird_last_rseq,
                               rev14->bird_last_s20,
                               rev14->bird_s20_reuse, relaxed) == 0) {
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
    /* Without a real eye (tier 2/3), only a missing head may be promoted:
     * Body-only P1 in mode 1, body-only P0 in mode 2. */
    if (tier != 1u &&
        !((mode == 1u && cur_src == Z8P_AF_SRC_P1_ANIMAL) ||
          (mode == 2u && cur_src == Z8P_AF_SRC_P0))) {
        st->bird_reject_gate++;
        return 0;
    }
    if (np2k_downstream_slave_ok(
            c, rev14, 1u, pose.ex, pose.ey, cur_cx, cur_cy, cur_w, cur_h,
            (live->h1_pad75[1] != 0u && live->h1_pad75[1] < 30u) ? 1u : 0u) == 0) {
        st->bird_reject_gate++;
        return 0;
    }
    {
        uint32_t mx = (pose.corr != 0u) ? rx_w : ((cur_w * 141u) >> 8);
        uint32_t my = (pose.corr != 0u) ? ry_w : ((cur_h * 141u) >> 8);
        uint32_t dx = np2k_absdiff(pose.ex, cur_cx);
        uint32_t dy = np2k_absdiff(pose.ey, cur_cy);
        if (dx > mx || dy > my || pose.ex > 8255u || pose.ey > 5503u) {
            st->bird_reject_gate++;
            return 0;
        }
        if (pose.corr != 0u &&
            (dx > ((cur_w * 141u) >> 8) || dy > ((cur_h * 141u) >> 8))) {
            sk->bird_wide_roi++;
        }
    }
    eye_s = pose.score;
    np2k_vel_step(&live->vel_bird, c, pose.ex, pose.ey,
                  &eye_x, &eye_y, 0, &sk->last_bird_vxy, 1);
    eye_x = pose.ex; eye_y = pose.ey;

    if (tier == 2u) sk->bird_tier2_geom++;
    else if (tier == 3u) sk->bird_tier3_hold++;
    live->saved_bird_cx = (uint16_t)eye_x;
    live->saved_bird_cy = (uint16_t)eye_y;
    np2k_mark_eye(&st->bird_last_eye_xy, &live->bird_last_eye_cv,
                  eye_x, eye_y);
    st->bird_last_eye_score = eye_s;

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
        {
            uint32_t wrote = 0u;
            for (i = 0u; i < 4u; i++) {
                uint8_t *r = result + 0x10u + (uint64_t)i * 0x100u;
                if (np2k_get32(r + 0x14u) != 1u ||
                    np2k_get16(r + 0x28u) != cur_w ||
                    np2k_get16(r + 0x2Au) != cur_h) continue;
                /* Never overwrite a live P3 that is already steering AF. */
                if (np2k_get16(r + 0x6Au) == 0u &&
                    np2k_get16(r + 0x64u) > 0u &&
                    np2k_get16(r + 0x66u) > 0u) continue;
                np2k_write_part(r, 3u, eye_x, eye_y, syn_w, syn_h,
                                syn_score, 0u);
                np2k_set32(r + 0x6Cu, 0u);
                np2k_set32(r + 0x1Cu, syn_score);
                /* Rev10: small P0 Bird mirrors the solved eye into P0. */
                if (p0_small != 0u) np2k_set_xy(r + 0x24u, eye_x, eye_y);
                wrote = 1u;
            }
            if (wrote != 0u) {
                st->bird_promote_p3++;
                if (rev14 != 0)
                    np2k_downstream_seq_stamp(
                        seq, s20, &rev14->bird_last_rseq,
                        &rev14->bird_last_s20, &rev14->bird_s20_reuse);
                np2k_dmb();
                return 1;
            }
        }
        st->bird_reject_gate++;
        return 0;
    }

    if (mode == 1u && cls == 2u) {
        uint32_t sc = np2k_max32(cur_score, eye_s);
        if (tier == 1u) {
            uint32_t sw = np2k_clamp32((cur_w * 43u) >> 8, 48u, 220u);
            np2k_write_p4(rec, eye_x, eye_y, sw, sc);
            sk->bird_p4_synth++;
        }
        if (cur_src == Z8P_AF_SRC_P1_ANIMAL) {
            uint32_t pw = np2k_clamp32(cur_w >> 1, 96u, 1200u);
            if (pose.has_head != 0u) {
                np2k_write_p0(rec, pose.hx, pose.hy, pose.hw, pose.hh, sc);
            } else {
                np2k_write_p0(rec, eye_x, eye_y, pw, pw, sc);
            }
        }
        st->bird_fullarea_apply++;
        if (rev14 != 0)
            np2k_downstream_seq_stamp(seq, s20, &rev14->bird_last_rseq,
                                      &rev14->bird_last_s20,
                                      &rev14->bird_s20_reuse);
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
