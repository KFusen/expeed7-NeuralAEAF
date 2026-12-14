/* 04.64.00 NP2K read-only diagnostic probe.
 *
 * Safety contract (enforced by construction and audited):
 *   - every dereference goes through np2k_ok(): the pointer must be 4-byte
 *     aligned, inside 0xA00000000..0xA80000000 and the whole [p, p+len)
 *     range must stay below 0xA80000000;
 *   - only validated DDR loads, never an MMIO address;
 *   - no store ever targets a Nikon address: the only writes are the local
 *     Z8P_DMA 1 KiB image and the 128-byte Z8P_DMA persistent state;
 *   - no `at s1e1r` / `par_el1`, no NEON/FP, no division.
 */
#include "z8_probe.h"
#include "z8_probe_np2k.h"

#if Z8P_NP2K_ENABLED

#ifdef Z8_PROBE_HOST_TEST
/* The host harness resolves the few fake DDR windows; every caller has
 * already passed np2k_ok(), so an unmapped address can never be dereferenced.
 * A weak default keeps the other host suites linkable. */
__attribute__((weak)) const uint8_t *z8p_test_np2k_map(uint64_t va)
{
    (void)va;
    return 0;
}
#endif

static int np2k_ok(uint64_t p, uint32_t n)
{
    return (p >= 0xA00000000ull) && (p < 0xA80000000ull) &&
           ((p & 3ull) == 0ull) &&
           ((uint64_t)n <= (0xA80000000ull - p));
}

static __attribute__((noinline)) int np2k_cp(uint8_t *d, uint64_t va,
                                             uint32_t n)
{
    const uint8_t *s;
    uint32_t i;

    if (np2k_ok(va, n) == 0) return 0;
#ifdef Z8_PROBE_HOST_TEST
    s = z8p_test_np2k_map(va);
    if (s == 0) return 0;
#else
    s = (const uint8_t *)(uintptr_t)va;
#endif
    for (i = 0u; i < n; i++) d[i] = s[i];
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

/* Per-subject 0x1F/0x20 snapshot. */
static __attribute__((noinline)) uint32_t
np2k_subject(z8p_np2k_subject_t *o, z8p_np2k_state_t *s, uint64_t ctx,
             uint32_t ctx_off, uint32_t d0_off, uint32_t d1_off,
             uint32_t idx, uint64_t now)
{
    uint8_t *sh = idx ? s->veh_shadow : s->ani_shadow;
    uint64_t *a = (uint64_t *)(void *)o->raw0;
    uint64_t *b = (uint64_t *)(void *)sh;
    uint32_t chg = idx ? s->veh_chg : s->ani_chg;
    uint32_t min = idx ? s->veh_min : s->ani_min;
    uint64_t last = idx ? s->veh_last : s->ani_last;
    uint32_t fl = idx ? Z8P_NP2K_FL_VEH : Z8P_NP2K_FL_ANI;
    uint32_t flags = 0u;

    (void)np2k_cp(o->raw0, ctx + ctx_off, 32u);
    (void)np2k_cp(o->raw1, ctx + ctx_off + 0x108u, 32u);
    (void)np2k_cp((uint8_t *)(void *)&o->d0, ctx + d0_off, 8u);
    (void)np2k_cp((uint8_t *)(void *)&o->d1, ctx + d1_off, 8u);

    if (np2k_cp(o->b0, o->d0, 192u) != 0) {
        o->d0_len = 192u;
        flags |= fl;
    }
    if (np2k_cp(o->b1, o->d1, 32u) != 0) {
        o->d1_len = 32u;
        flags |= fl;
    }

    if (a[0] != b[0] || a[1] != b[1]) {
        chg++;
        if (last != 0ull && now >= last) {
            uint64_t d = now - last;
            uint32_t dt = (d > 0xFFFFFFFFull) ? 0xFFFFFFFFu : (uint32_t)d;
            if (min == 0u || dt < min) min = dt;
        }
        last = now;
        b[0] = a[0];
        b[1] = a[1];
        flags |= idx ? Z8P_NP2K_FL_VEH_CHG : Z8P_NP2K_FL_ANI_CHG;
    }
    o->chg = chg;
    o->min_ticks = min;
    if (idx != 0u) {
        s->veh_chg = chg;
        s->veh_min = min;
        s->veh_last = last;
    } else {
        s->ani_chg = chg;
        s->ani_min = min;
        s->ani_last = last;
    }
    if ((a[0] | a[1]) != 0ull) flags |= fl;
    return flags;
}

static __attribute__((noinline)) uint32_t
np2k_stream(z8p_np2k_file_t *f)
{
    z8p_np2k_stream_t *o = &f->stream;
    uint64_t s = Z8P_NP2K_STREAM_VA + Z8P_NP2K_STREAM_OFF;
    uint32_t i;

    for (i = 0u; i < 6u; i++, s += Z8P_NP2K_STREAM_STRIDE) {
        uint64_t p0 = 0ull, p1 = 0ull, p2 = 0ull;
        uint32_t w4 = 0u, h4 = 0u;
        uint32_t w, h;

        /* W is at +0x36 and H at +0x38 (2-byte fields).  Read the enclosing
         * 4-byte-aligned words so the mandatory (p & 3) == 0 rule holds. */
        (void)np2k_cp((uint8_t *)(void *)&w4, s + 0x34u, 4u);
        (void)np2k_cp((uint8_t *)(void *)&h4, s + 0x38u, 4u);
        w = w4 >> 16;
        h = h4 & 0xFFFFu;
        if (w == 0u || h == 0u) continue;
        (void)np2k_cp((uint8_t *)(void *)&p0, s + 0x50u, 8u);
        if (np2k_cp(o->b0, p0, 16u) == 0) continue;
        o->flags = Z8P_NP2K_TP0;
        o->slot = i;
        o->w = w;
        o->h = h;
        o->p0 = p0;
        (void)np2k_cp((uint8_t *)(void *)&p1, s + 0x58u, 8u);
        (void)np2k_cp((uint8_t *)(void *)&p2, s + 0x60u, 8u);
        o->p1 = p1;
        o->p2 = p2;
        if (np2k_cp(o->b1, p1, 16u) != 0) o->flags |= Z8P_NP2K_TP1;
        if (np2k_cp(o->b2, p2, 16u) != 0) o->flags |= Z8P_NP2K_TP2;
        return 1u;
    }
    return 0u;
}

uint32_t z8p_np2k_build(uint8_t *dst, uint8_t *state)
{
    z8p_np2k_file_t *f = (z8p_np2k_file_t *)(void *)dst;
    z8p_np2k_state_t *s = (z8p_np2k_state_t *)(void *)state;
    z8p_control_t *c = z8p_get_control();
    uint64_t now = z8p_np2k_ticks();
    uint64_t ctx = Z8P_NP2K_CTX_VA;
    uint64_t hdr, desc, first;
    uint32_t flags = 0u, frq, i, init;
    uint8_t ib = 0u;

    if (dst == 0 || state == 0) return 0u;
    if (s->magic != Z8P_NP2K_STATE_MAGIC) {
        for (i = 0u; i < sizeof(*s); i++) ((uint8_t *)(void *)s)[i] = 0u;
        s->magic = Z8P_NP2K_STATE_MAGIC;
    }
    for (i = 0u; i < Z8P_NP2K_FILE_BYTES; i++) dst[i] = 0u;
    frq = (c != 0 && c->cntfrq != 0ull) ? (uint32_t)c->cntfrq : 62500000u;

    *(uint32_t *)(void *)f->magic = 0x4B32504Eu;   /* "NP2K" */
    f->version = (uint16_t)Z8P_NP2K_VERSION;
    f->hdr_bytes = (uint16_t)Z8P_NP2K_HDR_BYTES;
    f->total_bytes = Z8P_NP2K_FILE_BYTES;
    f->cntfrq = frq;
    (void)np2k_cp(&ib, ctx + 0x1D50u, 1u);
    init = ib;
    f->init_flag = init;
    if (init != 0u) flags |= Z8P_NP2K_FL_INIT;

    (void)np2k_cp((uint8_t *)(void *)&f->hdr_ptr, ctx, 8u);
    hdr = f->hdr_ptr;
    if (np2k_cp(f->hdr, hdr, 0x48u) != 0) flags |= Z8P_NP2K_FL_HDR;

    flags |= np2k_subject(&f->ani, s, ctx, 0x488u, 0x490u, 0x598u, 0u, now);
    flags |= np2k_subject(&f->veh, s, ctx, 0x650u, 0x658u, 0x760u, 1u, now);

    (void)np2k_cp((uint8_t *)(void *)&f->desc780, ctx + 0x780u, 8u);
    desc = f->desc780;
    (void)np2k_cp((uint8_t *)(void *)f->u16_7d0, ctx + 0x7D0u, 8u);
    if (np2k_cp(f->desc780_buf, desc, 0x28u) != 0) {
        flags |= Z8P_NP2K_FL_DESC;
        (void)np2k_cp((uint8_t *)(void *)&f->p80, desc + 0x80u, 8u);
        if (np2k_cp(f->p80_buf, f->p80, 32u) != 0) flags |= Z8P_NP2K_FL_P80;
    }

    if (np2k_stream(f) != 0u) flags |= Z8P_NP2K_FL_STREAM;
    (void)np2k_cp(f->dsps2_a, Z8P_NP2K_DSPS2_A_VA, 16u);
    (void)np2k_cp(f->dsps2_b, Z8P_NP2K_DSPS2_B_VA, 16u);

    first = s->first_live;
    if ((flags & (Z8P_NP2K_FL_INIT | Z8P_NP2K_FL_ANI | Z8P_NP2K_FL_VEH |
                  Z8P_NP2K_FL_STREAM | Z8P_NP2K_FL_DESC |
                  Z8P_NP2K_FL_P80)) != 0u) {
        flags |= Z8P_NP2K_FL_LIVE;
        if (first == 0ull) {
            first = now;
            s->first_live = now;
        }
    }
    f->flags = flags;
    f->sample_ticks = now;
    f->first_cv = first;
    f->crc32 = z8p_crc32(f, 0x3FCu);
    return Z8P_NP2K_FILE_BYTES;
}

void z8p_np2k_poll(z8p_control_t *c)
{
    uint8_t *dma = z8p_get_dma();
    z8p_np2k_state_t *s;
    z8p_np2k_file_t *f;
    uint32_t flags;

    if (c == 0 || dma == 0) return;
    s = (z8p_np2k_state_t *)(void *)(dma + Z8P_NP2K_STATE_OFF);
    f = (z8p_np2k_file_t *)(void *)(dma + Z8P_NP2K_IMAGE_OFF);
    (void)z8p_np2k_build((uint8_t *)(void *)f, (uint8_t *)(void *)s);
    flags = f->flags;
    if ((flags & Z8P_NP2K_FL_LIVE) == 0u) return;
    if (s->writes != 0u) return;
    /* Wait for at least one real output interval so min_ticks is meaningful. */
    if (s->ani_min == 0u && s->veh_min == 0u) return;
    s->writes++;
    (void)z8p_card_emit(Z8P_NP2K_PATH_A, Z8P_NP2K_PATH_B,
                        dma + Z8P_NP2K_IMAGE_OFF, Z8P_NP2K_FILE_BYTES);
}

#endif /* Z8P_NP2K_ENABLED */
