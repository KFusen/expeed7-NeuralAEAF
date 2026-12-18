/*
 * Stage L2-T1: Layer-2 precision tune + extended telemetry (Z8BR_L2AF.BIN).
 *
 * This file is the proven Stage L2-P1 read-only dumper plus exactly three
 * surgical changes:
 *   1. a one-shot, 7-word-guarded, read-back-verified patch of runtime
 *      table[09] (x1/x2 96 -> 72, threshold 4992 -> 3744);
 *   2. H_STATIC_FLAGS bit 1 advertises the register-only AF-C deadband
 *      trampoline installed at 0x40DFBD6C by this image;
 *   3. the 16-slot policy: ten slots reserved for real state transitions,
 *      periodic bird-AF tracking capped at six snapshots (>= 6 s apart),
 *      and five generous SD write milestones.
 *
 * Absolute rule: the ONLY Nikon DDR stores in this file are the three coupled
 * table[09] words, performed exactly once after the strict 7-word guard
 * matches.  Every other access is a validated read.  There is no property
 * getter call, no hook installation and no DSP-shared Block A write here.
 */
#include "z8_probe.h"

#ifdef Z8_PROBE_HOST_TEST
/* 04.53.01 P0 host instrumentation: count every mock Nikon-DDR access so the
 * dedicated standby test can prove ZERO touches while lv_on == 0. */
uint64_t z8p_test_l2_ddr_reads;
uint64_t z8p_test_l2_ddr_writes;
#define L2_NOTE_RD() \
    __atomic_fetch_add(&z8p_test_l2_ddr_reads, 1u, __ATOMIC_RELAXED)
#define L2_NOTE_WR() \
    __atomic_fetch_add(&z8p_test_l2_ddr_writes, 1u, __ATOMIC_RELAXED)
#else
#define L2_NOTE_RD() ((void)0)
#define L2_NOTE_WR() ((void)0)
#endif

static void l2_zero(void *d, uint32_t n)
{
    uint8_t *p = (uint8_t *)d;
    while (n-- != 0u) *p++ = 0u;
}

static void l2_memcpy(void *d, const void *s, uint32_t n)
{
    uint8_t *a = (uint8_t *)d;
    const uint8_t *b = (const uint8_t *)s;
    while (n-- != 0u) *a++ = *b++;
}

static void l2_put16(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8);
}

static void l2_put32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8);
    p[2] = (uint8_t)(v >> 16);
    p[3] = (uint8_t)(v >> 24);
}

static void l2_put64(uint8_t *p, uint64_t v)
{
    l2_put32(p, (uint32_t)v);
    l2_put32(p + 4u, (uint32_t)(v >> 32));
}

static void l2_dmb(void)
{
#ifdef Z8_PROBE_HOST_TEST
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
#else
    __asm__ volatile("dmb ish" ::: "memory");
#endif
}

/* ------------------------------------------------------------------ */
/* Validated read/write primitives                                     */
/* ------------------------------------------------------------------ */
int z8p_l2_ptr_ok(uint64_t ptr)
{
    /* Real Z8 silicon: base is 8/16-byte aligned, A = base + 0x2A4 and
     * B = base + 0x1404 are therefore only 4-byte aligned.  Requiring 8-byte
     * alignment here would keep PF_A_VALID/PF_B_VALID clear forever and the
     * L2AF container would never capture a snapshot.  All A/B field loads are
     * 16/32-bit or are assembled from two 32-bit loads (see l2_rd64). */
    if (ptr < Z8P_L2_DDR_BASE || ptr > Z8P_L2_DDR_END - 8ull) return 0;
    if ((ptr & 3ull) != 0ull) return 0;
#ifdef Z8P_L2_MOCK_DDR
    if (ptr < Z8P_L2_MOCK_BASE_VA ||
        ptr > Z8P_L2_MOCK_BASE_VA + (uint64_t)Z8P_L2_MOCK_SPAN - 8ull) {
        return 0;
    }
#endif
    return 1;
}

static int l2_range_ok(uint64_t va, uint32_t n)
{
    if (n == 0u) return 0;
    if (va < Z8P_L2_DDR_BASE || va >= Z8P_L2_DDR_END) return 0;
    if (va > Z8P_L2_DDR_END - (uint64_t)n) return 0;
#ifdef Z8P_L2_MOCK_DDR
    if (va < Z8P_L2_MOCK_BASE_VA ||
        va > Z8P_L2_MOCK_BASE_VA + (uint64_t)Z8P_L2_MOCK_SPAN - (uint64_t)n) {
        return 0;
    }
#endif
    return 1;
}

static uint8_t l2_rd8(const z8p_l2_state_t *st, uint64_t va)
{
#ifdef Z8P_L2_MOCK_DDR
    uint64_t off = va - Z8P_L2_MOCK_BASE_VA;
    if (off >= (uint64_t)Z8P_L2_MOCK_SPAN || st->mock_base == 0ull) return 0u;
    L2_NOTE_RD();
    return ((const uint8_t *)(uintptr_t)st->mock_base)[off];
#else
    (void)st;
    return *(const volatile uint8_t *)(uintptr_t)va;
#endif
}

/* All 16/32/64-bit L2 fields are naturally aligned: 4-aligned fixed RAM
 * fields and 8-aligned resolved pointers.  Direct loads keep the poll under
 * 10 us on CPU1 and are safe with SCTLR_EL1.A == 1. */
static uint16_t l2_rd16(const z8p_l2_state_t *st, uint64_t va)
{
#ifdef Z8P_L2_MOCK_DDR
    uint64_t off = va - Z8P_L2_MOCK_BASE_VA;
    if (off >= (uint64_t)Z8P_L2_MOCK_SPAN || st->mock_base == 0ull) return 0u;
    L2_NOTE_RD();
    return *(const uint16_t *)(uintptr_t)(st->mock_base + off);
#else
    (void)st;
    return *(const volatile uint16_t *)(uintptr_t)va;
#endif
}

static uint32_t l2_rd32(const z8p_l2_state_t *st, uint64_t va)
{
#ifdef Z8P_L2_MOCK_DDR
    uint64_t off = va - Z8P_L2_MOCK_BASE_VA;
    if (off >= (uint64_t)Z8P_L2_MOCK_SPAN || st->mock_base == 0ull) return 0u;
    L2_NOTE_RD();
    return *(const uint32_t *)(uintptr_t)(st->mock_base + off);
#else
    (void)st;
    return *(const volatile uint32_t *)(uintptr_t)va;
#endif
}

/* The only Nikon stores in this module: three u32 fields of table[09], after
 * l2_range_ok() and the strict 7-word guard.  Never used on Block A. */
static void l2_wr32(const z8p_l2_state_t *st, uint64_t va, uint32_t v)
{
#ifdef Z8P_L2_MOCK_DDR
    uint64_t off = va - Z8P_L2_MOCK_BASE_VA;
    if (off >= (uint64_t)Z8P_L2_MOCK_SPAN || st->mock_base == 0ull) return;
    L2_NOTE_WR();
    *(uint32_t *)(uintptr_t)(st->mock_base + off) = v;
#else
    (void)st;
    *(volatile uint32_t *)(uintptr_t)va = v;
#endif
}

/* A 64-bit load is only architecturally safe at an 8-byte-aligned address
 * when SCTLR_EL1.A == 1.  Resolved pointers may be 4-byte aligned (A/B are
 * base + 0x2A4 / + 0x1404), so fall back to two 32-bit loads in that case.
 * Callers pass only pointers that passed z8p_l2_ptr_ok(), which guarantees
 * 4-byte alignment and at least 8 readable bytes. */
static uint64_t l2_rd64(const z8p_l2_state_t *st, uint64_t va)
{
#ifdef Z8P_L2_MOCK_DDR
    uint64_t off = va - Z8P_L2_MOCK_BASE_VA;
    if (off >= (uint64_t)Z8P_L2_MOCK_SPAN || st->mock_base == 0ull) return 0ull;
    L2_NOTE_RD();
    if ((va & 7ull) == 0ull) {
        return *(const uint64_t *)(uintptr_t)(st->mock_base + off);
    }
    return (uint64_t)l2_rd32(st, va) |
           ((uint64_t)l2_rd32(st, va + 4ull) << 32);
#else
    (void)st;
    if ((va & 7ull) == 0ull) {
        return *(const volatile uint64_t *)(uintptr_t)va;
    }
    return (uint64_t)l2_rd32(st, va) |
           ((uint64_t)l2_rd32(st, va + 4ull) << 32);
#endif
}

static uint32_t l2_rd32_ok(const z8p_l2_state_t *st, uint64_t va, int *ok)
{
    if (!l2_range_ok(va, 4u)) {
        if (ok != 0) *ok = 0;
        return 0u;
    }
    if (ok != 0) *ok = 1;
    return l2_rd32(st, va);
}

static uint64_t l2_rd64_ok(const z8p_l2_state_t *st, uint64_t va, int *ok)
{
    if (!z8p_l2_ptr_ok(va)) {
        if (ok != 0) *ok = 0;
        return 0ull;
    }
    if (ok != 0) *ok = 1;
    return l2_rd64(st, va);
}

static int l2_copy_from(const z8p_l2_state_t *st, uint8_t *dst,
                        uint64_t va, uint32_t n)
{
    if (!l2_range_ok(va, n)) {
        l2_zero(dst, n);
        return 0;
    }
    while (n >= 4u) {
        l2_put32(dst, l2_rd32(st, va));
        dst += 4u;
        va += 4u;
        n -= 4u;
    }
    while (n-- != 0u) {
        *dst++ = l2_rd8(st, va);
        va++;
    }
    return 1;
}

/* ------------------------------------------------------------------ */
/* Pointer resolution                                                  */
/* ------------------------------------------------------------------ */
static void l2_resolve(z8p_l2_state_t *st)
{
    uint64_t base = 0ull, ctxf = Z8P_L2_CTX_FRAME, ctxr = 0ull;
    uint64_t af = 0ull, bf = 0ull, ar = 0ull, br = 0ull;
    uint32_t flags = 0u;
    int ok;

    if (l2_range_ok(Z8P_L2_BASE_SLOT, 8u)) {
        base = l2_rd64(st, Z8P_L2_BASE_SLOT);
    }
    if (z8p_l2_ptr_ok(ctxf)) {
        af = l2_rd64_ok(st, ctxf + 0xA8u, &ok);
        bf = l2_rd64_ok(st, ctxf + 0xB0u, &ok);
        flags |= Z8P_L2_PF_CTX_VALID;
    }
    if (l2_range_ok(Z8P_L2_CTX_REC_SLOT, 8u)) {
        ctxr = l2_rd64(st, Z8P_L2_CTX_REC_SLOT);
    }
    if (z8p_l2_ptr_ok(ctxr)) {
        ar = l2_rd64_ok(st, ctxr + 0xA8u, &ok);
        br = l2_rd64_ok(st, ctxr + 0xB0u, &ok);
        if (ctxr == ctxf) flags |= Z8P_L2_PF_CTX_MATCH;
    }
    if (z8p_l2_ptr_ok(base)) flags |= Z8P_L2_PF_BASE_VALID;
    if (z8p_l2_ptr_ok(af)) flags |= Z8P_L2_PF_A_VALID;
    if (z8p_l2_ptr_ok(bf)) flags |= Z8P_L2_PF_B_VALID;
    if (af != 0ull) {
        flags |= Z8P_L2_PF_A_NONNULL;
        if ((af & 3ull) == 0ull) flags |= Z8P_L2_PF_A_ALIGNED;
    }
    if (bf != 0ull) {
        flags |= Z8P_L2_PF_B_NONNULL;
        if ((bf & 3ull) == 0ull) flags |= Z8P_L2_PF_B_ALIGNED;
    }
    if (base != 0ull && af == base + 0x2A4u) flags |= Z8P_L2_PF_A_BASE;
    if (base != 0ull && bf == base + 0x1404u) flags |= Z8P_L2_PF_B_BASE;
    if (af != 0ull && af == ar) flags |= Z8P_L2_PF_A_REC_EQ;
    if (bf != 0ull && bf == br) flags |= Z8P_L2_PF_B_REC_EQ;
    if (af != 0ull || bf != 0ull || ctxr != 0ull) {
        if (z8p_l2_ptr_ok(ctxr) ||
            (af != 0ull && bf != 0ull && z8p_l2_ptr_ok(af) &&
             z8p_l2_ptr_ok(bf))) {
            /* The AF record table is a fixed, always-mapped region. */
            flags |= Z8P_L2_PF_REC_VALID;
        }
    }

    st->r_base = base;
    st->r_ctx_frame = ctxf;
    st->r_ctx_rec = ctxr;
    st->r_a_frame = af;
    st->r_b_frame = bf;
    st->r_a_rec = ar;
    st->r_b_rec = br;
    st->r_ptr_flags = flags;

    st->r_table_idx = 0u;
    st->r_ctx_6d5c = 0u;
    st->r_ctx_6a7c = 0u;
    st->r_af_enabled = 0u;
    if (z8p_l2_ptr_ok(ctxr)) {
        int ok2;
        st->r_ctx_6d5c = l2_rd32_ok(st, ctxr + Z8P_L2_CTX_6D5C, &ok2);
        st->r_ctx_6a7c = l2_rd32_ok(st, ctxr + Z8P_L2_CTX_6A7C, &ok2);
        st->r_af_enabled = l2_rd32_ok(st, ctxr + Z8P_L2_CTX_AF90, &ok2);
    }
    {
        uint32_t slot = (uint32_t)l2_rd16(st, Z8P_L2_REC_COUNT) & 7u;
        uint64_t rec = Z8P_L2_REC_BASE + (uint64_t)slot * Z8P_L2_REC_STRIDE;
        if (l2_range_ok(rec, 0x938u)) {
            st->r_table_idx = l2_rd32(st, rec + 0x1FCu);
        }
    }
}

static uint32_t l2_rec_slot(const z8p_l2_state_t *st)
{
    return (uint32_t)l2_rd16(st, Z8P_L2_REC_COUNT) & 7u;
}

static int l2_rec_ptr(const z8p_l2_state_t *st, uint64_t *out)
{
    uint32_t slot = l2_rec_slot(st);
    uint64_t rec = Z8P_L2_REC_BASE + (uint64_t)slot * Z8P_L2_REC_STRIDE;

    if (!l2_range_ok(rec, 0x938u)) return 0;
    *out = rec;
    return 1;
}

/* ------------------------------------------------------------------ */
/* Change signature                                                    */
/* ------------------------------------------------------------------ */
typedef struct l2_sig {
    uint32_t d2_active;           /* D[2] + 0x44 valid/active            */
    uint32_t d0_mode;             /* D[0] + 0x04 AF area mode            */
    uint32_t a3;                  /* full u32 at CONTAF + 0x84           */
    uint32_t table_idx;           /* rec + 0x1FC                         */
    uint16_t c4;                  /* A + 0xC4 deadband divisor           */
    uint16_t c6;                  /* A + 0xC6 deadband numerator         */
    uint16_t d0;                  /* A + 0xD0 deadband base              */
} l2_sig_t;

static void l2_sig_read(const z8p_l2_state_t *st, l2_sig_t *s)
{
    l2_zero(s, (uint32_t)sizeof(*s));
    s->d2_active = (l2_rd8(st, Z8P_L2_D2 + 0x44u) != 0u) ? 1u : 0u;
    s->d0_mode = l2_rd32(st, Z8P_L2_D0 + 0x04u);
    s->a3 = l2_rd32(st, Z8P_L2_CONTAF + Z8P_L2_CTX_A3);
    s->table_idx = st->r_table_idx;
    if (z8p_l2_ptr_ok(st->r_a_frame) &&
        l2_range_ok(st->r_a_frame, 0x160u)) {
        s->c4 = l2_rd16(st, st->r_a_frame + 0xC4u);
        s->c6 = l2_rd16(st, st->r_a_frame + 0xC6u);
        s->d0 = l2_rd16(st, st->r_a_frame + 0xD0u);
    }
}

/* ------------------------------------------------------------------ */
/* Snapshot capture                                                    */
/* ------------------------------------------------------------------ */
static void l2_snap_aux(const z8p_l2_state_t *st, uint8_t *s)
{
    uint8_t *aux = s + Z8P_L2_S_AUX;
    uint64_t state_ptr = 0ull;
    uint32_t flags = 0u;
    int ok;

    l2_zero(aux, 0x20u);
    if (l2_range_ok(Z8P_L2_CONTAF + 0x28u, 8u)) {
        state_ptr = l2_rd64(st, Z8P_L2_CONTAF + 0x28u);
        l2_put64(aux + Z8P_L2_AUX_STATE_PTR, state_ptr);
    }
    if (z8p_l2_ptr_ok(state_ptr)) {
        uint32_t v14c = l2_rd32_ok(st, state_ptr + 0x14Cu, &ok);
        if (ok != 0) {
            l2_put32(aux + Z8P_L2_AUX_STATE_14C, v14c);
            aux[Z8P_L2_AUX_STATE_3A] = (uint8_t)l2_rd8(st, state_ptr + 0x3Au);
            aux[Z8P_L2_AUX_STATE_3B] = (uint8_t)l2_rd8(st, state_ptr + 0x3Bu);
            flags |= Z8P_L2_AUXF_STATE;
        }
    }
    if (l2_range_ok(Z8P_L2_LENS0, 2u) && l2_range_ok(Z8P_L2_LENS1, 2u)) {
        l2_put16(aux + Z8P_L2_AUX_LENS0, l2_rd16(st, Z8P_L2_LENS0));
        l2_put16(aux + Z8P_L2_AUX_LENS1, l2_rd16(st, Z8P_L2_LENS1));
        flags |= Z8P_L2_AUXF_LENS;
    }
    if (z8p_l2_ptr_ok(st->r_a_frame) &&
        l2_range_ok(st->r_a_frame, 0x160u)) {
        l2_put16(aux + Z8P_L2_AUX_A_C0,
                 l2_rd16(st, st->r_a_frame + 0xC0u));
        l2_put16(aux + Z8P_L2_AUX_A_C2,
                 l2_rd16(st, st->r_a_frame + 0xC2u));
        l2_put16(aux + Z8P_L2_AUX_A_C8,
                 l2_rd16(st, st->r_a_frame + 0xC8u));
        flags |= Z8P_L2_AUXF_A_C0C2 | Z8P_L2_AUXF_A_C8;
    }
    l2_put32(aux + Z8P_L2_AUX_FLAGS, flags);
}

static void l2_snap_adapt(const z8p_l2_state_t *st, uint8_t *s,
                          uint64_t cv, uint64_t freq)
{
    uint64_t pub;
    uint32_t now_ms;

    if (freq == 0ull) freq = 62500000ull;
    now_ms = (uint32_t)((cv * 1000ull) / freq);
    l2_put32(s + Z8P_L2_SA_CUR, st->adapt_cur_gear);
    l2_put32(s + Z8P_L2_SA_MAX, st->adapt_max_gear);
    pub = __atomic_load_n(&st->ff_pub, __ATOMIC_ACQUIRE);
    l2_put32(s + Z8P_L2_SA_MEAN_Y, (uint32_t)(pub & 0xFFu));
    l2_put32(s + Z8P_L2_SA_GRAD_X, (uint32_t)((pub >> 8) & 0xFFu));
    l2_put32(s + Z8P_L2_SA_CV, (uint32_t)((pub >> 16) & 0xFFFFu));
    l2_put32(s + Z8P_L2_SA_FF_AGE_MS,
             st->ff_updates ? (uint32_t)(now_ms - (uint32_t)(pub >> 32))
                            : 0xFFFFFFFFu);
    l2_put32(s + Z8P_L2_SA_TIGHTENS, st->adapt_tightens);
    l2_put32(s + Z8P_L2_SA_REBOUNDS, st->adapt_rebounds);
    l2_put32(s + Z8P_L2_SA_DEFOCUS, st->adapt_defocus_widens);
    l2_put32(s + Z8P_L2_SA_GUARD_FAIL, st->adapt_guard_fail);
    if (l2_range_ok(Z8P_L2_TABLE09, 0x38u)) {
        l2_put32(s + Z8P_L2_SA_TABLE_X, l2_rd32(st, Z8P_L2_TABLE09 + 0x1Cu));
        l2_put32(s + Z8P_L2_SA_TABLE_THR,
                 l2_rd32(st, Z8P_L2_TABLE09 + 0x18u));
    }
}

static void l2_snap_store(const z8p_control_t *c, const z8p_l2_state_t *st,
                          uint8_t *s, uint32_t reason, uint64_t cv,
                          const l2_sig_t *sig)
{
    uint64_t rec = 0ull;

    l2_zero(s, Z8P_L2_SNAP_BYTES);
    l2_put64(s + Z8P_L2_S_CNTVCT, cv);
    l2_put32(s + Z8P_L2_S_REASON, reason);
    l2_put16(s + Z8P_L2_S_REC_SLOT, l2_rec_slot(st));
    l2_put16(s + Z8P_L2_S_FLAGS, st->static_flags);
    l2_put32(s + Z8P_L2_S_TABLE_IDX, st->r_table_idx);
    l2_put32(s + Z8P_L2_S_CTX_6D5C, st->r_ctx_6d5c);
    l2_put32(s + Z8P_L2_S_CTX_6A7C, st->r_ctx_6a7c);
    l2_put32(s + Z8P_L2_S_AF_ENABLED, st->r_af_enabled);
    (void)l2_copy_from(st, s + Z8P_L2_S_D0, Z8P_L2_D0, 0xC0u);
    (void)l2_copy_from(st, s + Z8P_L2_S_D2, Z8P_L2_D2, 0x50u);
    (void)l2_copy_from(st, s + Z8P_L2_S_A, st->r_a_frame, 0x160u);
    (void)l2_copy_from(st, s + Z8P_L2_S_B, st->r_b_frame, 0xC8u);
    if (l2_rec_ptr(st, &rec)) {
        (void)l2_copy_from(st, s + Z8P_L2_S_REC + Z8P_L2_S_REC_158,
                           rec + 0x158u, 8u);
        (void)l2_copy_from(st, s + Z8P_L2_S_REC + Z8P_L2_S_REC_1F0,
                           rec + 0x1F0u, 0x18u);
        (void)l2_copy_from(st, s + Z8P_L2_S_REC + Z8P_L2_S_REC_900,
                           rec + 0x900u, 0x38u);
    }
    (void)l2_copy_from(st, s + Z8P_L2_S_CONTAF, Z8P_L2_CONTAF, 0xA0u);
    /* Re-read runtime table[09] on every snapshot: the full 5-word R11 tuple
     * (thr / x1 / y1 / x2 / y2) must stick and must never be silently
     * overwritten back to 96 / 104 / 4992.  The parser verifies all three
     * accepted tuples: 96/104/4992, 72/104/3744 and 56/104/2912. */
    if (l2_range_ok(Z8P_L2_TABLE09, 0x38u)) {
        (void)l2_copy_from(st, s + Z8P_L2_S_TABLE,
                           Z8P_L2_TABLE09, 0x38u);
    }
    l2_snap_aux(st, s);
    l2_snap_adapt(st, s, cv, c->cntfrq ? c->cntfrq : 62500000ull);
    (void)sig;
}

static void l2_prev_store(z8p_l2_state_t *st, const l2_sig_t *sig)
{
    st->prev_d2_active = sig->d2_active;
    st->prev_d0_mode = sig->d0_mode;
    st->prev_a3 = sig->a3;
    st->prev_table_idx = sig->table_idx;
    st->prev_c4 = sig->c4;
    st->prev_c6 = sig->c6;
    st->prev_ad0 = sig->d0;
    st->prev_rec_slot = l2_rec_slot(st);
}

static int l2_capture_now(z8p_control_t *c, uint32_t reason, uint64_t cv)
{
    z8p_l2_state_t *st = &c->l2;
    l2_sig_t sig;
    uint8_t *base;

    if (st->ready == 0u || st->buf_ptr == 0ull || st->count >= Z8P_L2_MAX_SNAPS) {
        return 0;
    }
    base = (uint8_t *)(uintptr_t)st->buf_ptr;
    l2_sig_read(st, &sig);
    l2_snap_store(c, st, base + Z8P_L2_HEADER +
                  (uint64_t)st->count * Z8P_L2_SNAP_BYTES,
                  reason, cv, &sig);
    st->count++;
    st->last_snap_cv = cv;
    st->last_reason = reason;
    st->pending_reason = 0u;
    l2_prev_store(st, &sig);
    return 1;
}

static void l2_static_capture(z8p_control_t *c);

/* Host-only deterministic capture entry points.  They are never part of the
 * firmware probe: the production worker uses z8p_l2_poll(), so excluding
 * them keeps the first-128 KiB cave budget for the R5 hooks. */
#ifdef Z8_PROBE_HOST_TEST
int z8p_l2_capture(z8p_control_t *c, uint32_t reason)
{
    if (c == 0) return 0;
    if (c->l2.ready == 0u && !z8p_l2_init(c)) return 0;
    l2_resolve(&c->l2);
    (void)l2_static_capture(c);
    (void)z8p_l2_adapt_poll(c);
    return l2_capture_now(c, reason, z8p_read_cv());
}

/* Verification-only entry point: apply the 25 ms adaptive step at an explicit
 * millisecond clock, then capture the snapshot without a second (real-time)
 * adapt poll.  Host ASan and the QEMU Part B bare-metal harness use this to
 * drive the deterministic 96 <-> 72 <-> 56 state machine; the production
 * worker never calls it and always uses z8p_l2_capture() above. */
int z8p_l2_capture_at(z8p_control_t *c, uint32_t reason, uint32_t now_ms)
{
    if (c == 0) return 0;
    if (c->l2.ready == 0u && !z8p_l2_init(c)) return 0;
    l2_resolve(&c->l2);
    (void)l2_static_capture(c);
    (void)z8p_l2_adapt_poll_at(c, now_ms);
    return l2_capture_now(c, reason, z8p_read_cv());
}

/* 04.53.01 P0 dedicated test entry: drive the real static capture. */
void z8p_l2_static_capture_test(z8p_control_t *c)
{
    if (c == 0) return;
    l2_static_capture(c);
}
#endif /* full vs minimal L2 telemetry */

static int l2_ptrs_ready(const z8p_l2_state_t *st);

/* ------------------------------------------------------------------ */
/* Static table / bias, then the one-shot table[09] tune               */
/* ------------------------------------------------------------------ */
static void l2_static_capture(z8p_control_t *c)
{
    z8p_l2_state_t *st = &c->l2;

    /* 04.53.01 P0: no Nikon-DDR touch while the camera is in standby. */
    if (!z8p_lv_on(c)) return;

    /* 04.53.01 P0 NULL-SAFETY: release mode deliberately allocates ZERO bytes
     * for the card image, so buf_ptr == 0.  NEVER form base + offset in that
     * case (a NULL + 0x90 write is an instant CPU1 Data Abort on silicon).
     * The table/bias are fixed DDR addresses; verify the exact table range
     * read-only and mark the state resolved without writing anything. */
    if (st->buf_ptr == 0ull) {
        (void)l2_range_ok(Z8P_L2_TABLE, Z8P_L2_TABLE_BYTES);
        st->table_done = 1u;
        st->table_valid = 1u;
        st->bias_done = 1u;
        return;
    }

#if Z8P_CARD_LOGS_ENABLED || defined(Z8_PROBE_HOST_TEST) || \
    defined(Z8_PROBE_PARTB_TEST)
    /* 04.64.00 first-cave reclaim: release mode never allocates the L2
     * card image (buf_ptr == 0, the early return above), so the copy
     * branch is dead in the firmware and stays only in the harness. */
    {
        uint8_t *base = (uint8_t *)(uintptr_t)st->buf_ptr;

        /* Copy the untouched original 32 entries BEFORE the patch.  The table
         * is a fixed, always-mapped C3.11 DDR address; l2_range_ok() makes the
         * copy safe on any other revision (it simply stays invalid and is
         * retried). */
        if (st->table_done == 0u) {
            if (l2_copy_from(st, base + Z8P_L2_H_TABLE, Z8P_L2_TABLE,
                             Z8P_L2_TABLE_BYTES)) {
                st->table_done = 1u;
                st->table_valid = 1u;
            }
        }
        if (st->bias_done == 0u) {
            if (l2_copy_from(st, base + Z8P_L2_H_BIAS, Z8P_L2_BIAS,
                             Z8P_L2_BIAS_BYTES)) {
                st->bias_done = 1u;
            }
        }
    }
#endif
}

/* ------------------------------------------------------------------ */
/* Coarse-to-fine adaptive PDAF window (R2-Adapt)                      */
/* ------------------------------------------------------------------ */
static uint32_t l2_now_ms(const z8p_control_t *c)
{
    uint64_t f = c->cntfrq ? c->cntfrq : 62500000ull;
    uint64_t cv = z8p_read_cv();
    if (f == 0ull) f = 62500000ull;
    return (uint32_t)((cv * 1000ull) / f);
}

uint32_t z8p_l2_gear_x(uint32_t gear)
{
    if (gear == 0u) return Z8P_L2_GEAR0_X;
    if (gear == 2u) return Z8P_L2_GEAR2_X;
    return Z8P_L2_GEAR1_X;
}

uint32_t z8p_l2_gear_y(uint32_t gear)
{
    if (gear == 0u) return Z8P_L2_GEAR0_Y;
    if (gear == 2u) return Z8P_L2_GEAR2_Y;
    return Z8P_L2_GEAR1_Y;
}

uint32_t z8p_l2_gear_thr(uint32_t gear)
{
    return (z8p_l2_gear_x(gear) * z8p_l2_gear_y(gear)) / 2u;
}

/* ------------------------------------------------------------------ */
/* Phase R5: adaptive AF-box colour indicator                          */
/* ------------------------------------------------------------------ */
/* The LIVE table[09].x word is the authoritative gear evidence: it is the
 * exact word the adaptive controller wrote and the word the PDAF window
 * actually consumes.  A stale adapt_cur_gear must never colour the box. */
uint32_t z8p_r5_color_for_table_x(uint32_t table_x)
{
    if (table_x == Z8P_L2_GEAR2_X) return Z8P_R5_AF_COLOR_CYAN;
    if (table_x == Z8P_L2_GEAR0_X) return Z8P_R5_AF_COLOR_PINK;
    return Z8P_R5_AF_COLOR_STOCK;   /* Gear 1 = 72 and any unknown word */
}

/* Lock-free publication used by the CPU1 worker and by the single R6 GUI
 * theme trampoline.  `theme_last_active_ms` is 0 until D[2]+0x44 is first seen
 * active, then stores `now_ms + 1`; this makes the very first boot polls
 * 100% stock without needing a second "seen" word (the control block ends
 * exactly at the 0x2000 task boundary).  500 ms of inactivity publishes 0
 * again, covering both half-press AF-C and full-press burst shooting.
 *
 * Gate (all three must hold for a non-stock colour):
 *   table_idx == 9, table[09] patched and valid, AF active now or < 500 ms.
 * Mapping is by the live table[09].x: 56 -> cyan, 96 -> pink, 72 -> stock. */
void z8p_r5_theme_step_at(struct z8p_control *cc, uint32_t table_idx,
                          uint32_t d2_active, uint32_t now_ms)
{
    z8p_control_t *c = cc;

    if (c == 0) return;
    (void)now_ms;
    /* Phase R15 cave reclaim: the retired R5/R6 af_color_rgba 500 ms
     * hysteresis (theme_last_active_ms + z8p_r5_color_for_table_x) is dead
     * debug telemetry.  Only the 0-ms RAW AF-live flag that Hook #7 needs is
     * still published; af_color_rgba stays 100% stock (0). */
    c->r5_theme.af_live = (d2_active != 0u &&
                           table_idx == Z8P_L2_TABLE09_INDEX &&
                           c->l2.table09_patched != 0u) ? 1u : 0u;
    c->r5_theme.af_color_rgba = Z8P_R5_AF_COLOR_STOCK;
}

static uint32_t l2_abs32(int32_t v)
{
    if (v < 0) return (uint32_t)(-(int64_t)v);
    return (uint32_t)v;
}

/* R11 STRICT 7-WORD GUARD on every table[09] write:
 *   thr(+0x18), x1(+0x1C), y1(+0x20), W(+0x24), H(+0x28), x2(+0x2C),
 *   y2(+0x30).
 * The inert extents W == 2756 and H == 1836 are validated but NEVER written.
 * The live row must be one of the three self-consistent stock/adaptive tuples:
 *   (96,104,4992)  (72,104,3744)  (56,104,2912).
 * Any mismatch performs ZERO stores and records adapt_guard_fail++. */
static int l2_table09_guarded_write(z8p_l2_state_t *st, uint32_t gear)
{
    const uint64_t t9 = Z8P_L2_TABLE09;
    uint32_t w18, w1c, w20, w24, w28, w2c, w30;
    uint32_t x, y, thr, ok;

    if (gear > 2u) gear = 1u;
    if (!l2_range_ok(t9, 0x38u)) {
        st->adapt_guard_fail++;
        return 0;
    }
    w18 = l2_rd32(st, t9 + 0x18u);
    w1c = l2_rd32(st, t9 + 0x1Cu);
    w20 = l2_rd32(st, t9 + 0x20u);
    w24 = l2_rd32(st, t9 + 0x24u);
    w28 = l2_rd32(st, t9 + 0x28u);
    w2c = l2_rd32(st, t9 + 0x2Cu);
    w30 = l2_rd32(st, t9 + 0x30u);

    ok = ((w1c == Z8P_L2_GEAR0_X && w20 == Z8P_L2_GEAR0_Y &&
           w18 == Z8P_L2_GEAR0_THR) ||
          (w1c == Z8P_L2_GEAR1_X && w20 == Z8P_L2_GEAR1_Y &&
           w18 == Z8P_L2_GEAR1_THR) ||
          (w1c == Z8P_L2_GEAR2_X && w20 == Z8P_L2_GEAR2_Y &&
           w18 == Z8P_L2_GEAR2_THR)) ? 1u : 0u;
    if (ok == 0u || w24 != Z8P_L2_GEAR_W || w28 != Z8P_L2_GEAR_H ||
        w1c != w2c || w20 != w30) {
        st->adapt_guard_fail++;
        return 0;
    }

    x = z8p_l2_gear_x(gear);
    y = z8p_l2_gear_y(gear);
    thr = z8p_l2_gear_thr(gear);
    if (w1c == x && w20 == y && w18 == thr) {
        st->adapt.table_x = x;
        st->adapt.table_y = y;
        st->table09_patched = 1u;
        st->table09_done = 1u;
        st->table_valid = 1u;
        st->static_flags |= Z8P_L2_SF_TABLE09_PATCHED;
        return 1;
    }

    /* Exactly five coupled fields: +0x18 thr, +0x1C x1, +0x20 y1,
     * +0x2C x2, +0x30 y2.  +0x24/+0x28 (2756/1836) are never touched.
     * dmb ish publishes the coherent update to the other A53 cores. */
    l2_wr32(st, t9 + 0x18u, thr);
    l2_wr32(st, t9 + 0x1Cu, x);
    l2_wr32(st, t9 + 0x20u, y);
    l2_wr32(st, t9 + 0x2Cu, x);
    l2_wr32(st, t9 + 0x30u, y);
    l2_dmb();
    st->adapt_writes += 5u;
    st->table09_writes += 5u;

    if (l2_rd32(st, t9 + 0x18u) == thr &&
        l2_rd32(st, t9 + 0x1Cu) == x &&
        l2_rd32(st, t9 + 0x20u) == y &&
        l2_rd32(st, t9 + 0x2Cu) == x &&
        l2_rd32(st, t9 + 0x30u) == y) {
        st->adapt.table_x = x;
        st->adapt.table_y = y;
        st->table09_patched = 1u;
        st->table09_done = 1u;
        st->table_valid = 1u;
        st->static_flags |= Z8P_L2_SF_TABLE09_PATCHED;
        return 1;
    }
    st->adapt_rb_fail++;
    st->last_error = 0x5439u;          /* 'T9' readback mismatch */
    return 0;
}

int z8p_l2_table09_apply(z8p_control_t *c)
{
    z8p_l2_state_t *st;

    if (c == 0) return 0;
    st = &c->l2;
    if (st->adapt_init == 0u) {
        st->adapt_init = 1u;
        st->adapt_cur_gear = 1u;
        st->adapt.table_x = Z8P_L2_GEAR1_X;
        st->adapt.table_y = Z8P_L2_GEAR1_Y;
        st->adapt_max_gear = 1u;
        st->adapt_last_ms = l2_now_ms(c);
        st->adapt_last_poll_ms = st->adapt_last_ms;
        st->ff_src = Z8P_L2_FF_SRC_EYE;
    }
    return l2_table09_guarded_write(st, st->adapt_cur_gear);
}

/* Single publication point for both quality sources.  `cap` is the highest
 * gear this source may request: 2 for the Bird eye crop, 1 for the full-frame
 * LiveView grid.  The source word is stored before the 64-bit timestamped
 * record, so a reader that accepts the record sees the matching cap/source. */
static void l2_ff_store(z8p_l2_state_t *st, uint32_t mean_y, uint32_t grad_x,
                        uint32_t cv, uint32_t now_ms, uint32_t src,
                        uint32_t cap)
{
    uint64_t pub;

    if (mean_y > 255u) mean_y = 255u;
    if (grad_x > 255u) grad_x = 255u;
    if (cv > 65535u) cv = 65535u;
    pub = (uint64_t)mean_y |
          ((uint64_t)grad_x << 8) |
          ((uint64_t)cv << 16) |
          ((uint64_t)now_ms << 32);
    l2_dmb();
    __atomic_store_n(&st->ff_gear, cap, __ATOMIC_RELAXED);
    __atomic_store_n(&st->ff_src, src, __ATOMIC_RELAXED);
    __atomic_store_n(&st->ff_pub, pub, __ATOMIC_RELEASE);
    l2_dmb();
    st->ff_updates++;
}

void z8p_l2_ff_publish(z8p_control_t *c, uint32_t mean_y,
                       uint32_t grad_x, uint32_t cv, uint32_t now_ms)
{
    if (c == 0) return;
    /* CPU1 eye crop: Bird mode, so Gear 2 is allowed.  The R7 hysteresis
     * itself lives in z8p_l2_adapt_poll_at(). */
    l2_ff_store(&c->l2, mean_y, grad_x, cv, now_ms,
                Z8P_L2_FF_SRC_EYE, 2u);
}

void z8p_l2_ff_publish_liveview(z8p_control_t *c, uint32_t mean_y,
                                uint32_t grad_x, uint32_t cv,
                                uint32_t now_ms)
{
    z8p_l2_state_t *st;
    uint64_t pub;
    uint32_t ms, src, age;

    if (c == 0) return;
    st = &c->l2;
    if (st->ff_updates == 0u) {
        /* No eye-crop sample exists yet: a full-frame sample is legal. */
        l2_ff_store(st, mean_y, grad_x, cv, now_ms,
                    Z8P_L2_FF_SRC_FULL, 1u);
        return;
    }
    pub = __atomic_load_n(&st->ff_pub, __ATOMIC_ACQUIRE);
    src = __atomic_load_n(&st->ff_src, __ATOMIC_RELAXED);
    ms = (uint32_t)(pub >> 32);
    age = now_ms - ms;
    if (src == Z8P_L2_FF_SRC_EYE && age < Z8P_L2_FF_EYE_GATE_MS) {
        return;   /* a fresh Bird eye sample has priority */
    }
    l2_ff_store(st, mean_y, grad_x, cv, now_ms,
                Z8P_L2_FF_SRC_FULL, 1u);
}

int z8p_l2_ff_read(struct z8p_control *c, uint32_t now_ms,
                   uint32_t *mean_y, uint32_t *grad_x, uint32_t *cv,
                   uint32_t *age_ms)
{
    z8p_l2_state_t *st;
    uint64_t pub;
    uint32_t ms, age;

    if (c == 0) return 0;
    st = &c->l2;
    if (st->ff_updates == 0u) return 0;
    pub = __atomic_load_n(&st->ff_pub, __ATOMIC_ACQUIRE);
    ms = (uint32_t)(pub >> 32);
    age = now_ms - ms;
    if (age > Z8P_L2_FF_FRESH_MS) return 0;
    if (mean_y != 0) *mean_y = (uint32_t)(pub & 0xFFu);
    if (grad_x != 0) *grad_x = (uint32_t)((pub >> 8) & 0xFFu);
    if (cv != 0) *cv = (uint32_t)((pub >> 16) & 0xFFFFu);
    if (age_ms != 0) *age_ms = age;
    return 1;
}

uint32_t z8p_l2_ff_source(const struct z8p_control *c)
{
    if (c == 0) return Z8P_L2_FF_SRC_FULL;
    return c->l2.ff_src;
}

/* sign_flips(err[0..3]) and max_abs_step(err[0..3]) over the chronological
 * ring contents.  A zero sample has no sign and breaks a flip pair. */
static void l2_osc_metrics(const z8p_l2_state_t *st, uint32_t *flips_out,
                           uint32_t *step_out)
{
    uint32_t i, k, flips = 0u, step = 0u, n = st->adapt_samples, start;
    int32_t prev = 0;

    *flips_out = 0u;
    *step_out = 0u;
    if (n < 2u) return;
    if (n > 4u) n = 4u;
    start = (st->adapt_ring_pos + 4u - n) & 3u;
    for (i = 0u; i < n; i++) {
        k = (start + i) & 3u;                 /* oldest -> newest */
        if (i > 0u) {
            int32_t d = st->adapt_err[k] - prev;
            uint32_t ad = (uint32_t)(d < 0 ? -(int64_t)d : (int64_t)d);
            if (ad > step) step = ad;
        }
        if (i > 0u && prev != 0 && st->adapt_err[k] != 0 &&
            ((prev < 0) != (st->adapt_err[k] < 0))) {
            flips++;
        }
        prev = st->adapt_err[k];
    }
    *flips_out = flips;
    *step_out = step;
}

/* Absolute-time dwell timers.  A stored value is start+1 so 0 means "idle";
 * unsigned subtraction is wrap-safe. */
static int l2_timer_on(uint32_t t, uint32_t now_ms, uint32_t dwell_ms)
{
    return t != 0u && (uint32_t)(now_ms - (t - 1u)) >= dwell_ms;
}

static void l2_timer_set(uint32_t *t, uint32_t now_ms)
{
    if (*t == 0u) *t = now_ms + 1u;
}

static int l2_apply_gear(z8p_control_t *c, uint32_t target, uint32_t now_ms,
                         uint32_t force)
{
    z8p_l2_state_t *st = &c->l2;
    uint32_t old = st->adapt_cur_gear;

    if (target > 2u) target = 1u;
    if (target == old && st->table09_patched != 0u) return 1;
    if (force == 0u && st->adapt_cooldown[0] != 0u &&
        (uint32_t)(now_ms - st->adapt_cooldown[0]) < Z8P_L2_GEAR_MIN_MS) {
        return 0;
    }
    if ((int32_t)(now_ms - st->adapt_guard_block_until) < 0) return 0;
    if (l2_table09_guarded_write(st, target) != 0) {
        st->adapt_cur_gear = target;
        st->adapt.table_x = z8p_l2_gear_x(target);
        st->adapt.table_y = z8p_l2_gear_y(target);
        st->adapt_cooldown[0] = now_ms;
        st->adapt_cooldown[1] = 0u;
        st->adapt_cooldown[2] = 0u;
        st->adapt_stable_ms = 0u;
        st->pending_reason |= Z8P_L2_R_GEAR;
        return 1;
    }
    /* The guard failed exactly once for this transition: block further
     * writes for 1 s so a corrupted table cannot spin the poll. */
    st->adapt_guard_block_until = now_ms + 1000u;
    return 0;
}

/* Phase R15: publish the live Gear-X mirror and the A[0xD0] deadband base
 * (<<4) for Hook #8's occlusion coasting.  CPU1-only writer; the CPU0 hook
 * performs one bounded seqlock read and never writes this state. */
static void l2_publish_r15_vis(z8p_control_t *c)
{
    z8p_l2_state_t *st = &c->l2;
    uint32_t tx = st->adapt.table_x;
    uint32_t db = 0u;

    if (l2_range_ok(Z8P_L2_TABLE09 + 0x1Cu, 4u)) {
        tx = l2_rd32(st, Z8P_L2_TABLE09 + 0x1Cu);
    }
    if (z8p_l2_ptr_ok(st->r_a_frame) && l2_range_ok(st->r_a_frame, 0xD2u)) {
        db = (uint32_t)l2_rd16(st, st->r_a_frame + 0xD0u) << 4;
    }
    z8p_r19_vis_gear_db(c, tx, db);
}

/* Phase R20 Feature 2: the Gear 2 (56x104) ceiling is explicitly class
 * gated.  A fresh EYE feed-forward sample may tighten to Gear 2 only for
 * People / Animal / Bird (0 = legacy/untagged Bird eye path, 1..3 = Nikon
 * People/Animal/Bird).  Non-eye sources and Vehicle/Airplane (class >= 4)
 * are strictly capped at Gear 1 (72x104), so a fast car/aircraft can never
 * be handed an over-narrow window. */
uint32_t z8p_l2_r20_max_gear(const z8p_control_t *c, uint32_t ff_src,
                             uint32_t fresh)
{
    uint32_t cls;

    if (fresh == 0u || ff_src != Z8P_L2_FF_SRC_EYE) return 1u;
    cls = z8p_r20_vis_class(c);
    return (cls <= 3u) ? 2u : 1u;
}

int z8p_l2_adapt_poll_at(z8p_control_t *c, uint32_t now_ms)
{
    z8p_l2_state_t *st;
    uint32_t mean_y = 0u, grad_x = 0u, cv = 0u, age = 0u;
    uint32_t fresh, max_gear, err_mag, flips, step, osc;
    uint32_t old_gear, bird;
    int32_t err = 0;
    int d2;

    if (c == 0) return 0;
    st = &c->l2;
    /* 04.53.01 P0: standby silence gate BEFORE any Nikon-DDR read or any
     * table[09] store. */
    if (!z8p_lv_on(c)) return 0;

    /* The adaptive window needs the live L2 image/table.  Before attach (or
     * after z8p_l2_reset on warm boot) there is nothing to read or write; the
     * production worker calls this only after z8p_l2_poll(). */
    if (st->ready == 0u) return 0;

    if (st->adapt_init == 0u) {
        st->adapt_init = 1u;
        st->adapt_cur_gear = 1u;           /* proven 04.52.s2b baseline */
        st->adapt.table_x = Z8P_L2_GEAR1_X;
        st->adapt.table_y = Z8P_L2_GEAR1_Y;
        st->adapt_max_gear = 1u;
        st->adapt_last_ms = now_ms;
        st->adapt_last_poll_ms = now_ms;
        st->ff_gear = 1u;
        st->ff_src = Z8P_L2_FF_SRC_FULL;
        st->theme_last_active_ms = 0u;
        st->adapt_cooldown[0] = 0u;
        st->adapt_cooldown[1] = 0u;
        st->adapt_cooldown[2] = 0u;
        st->adapt_stable_ms = 0u;
        st->static_flags |= Z8P_L2_SF_ADAPTIVE_GEARS;
        c->r5_theme.af_color_rgba = Z8P_R5_AF_COLOR_STOCK;
        c->r5_theme.af_live = 0u;
        (void)l2_apply_gear(c, 1u, now_ms, 1u);
        l2_publish_r15_vis(c);
        return 1;
    }

    /* A counter reset must never freeze the 25 ms gate forever. */
    if (now_ms < st->adapt_last_poll_ms) {
        st->adapt_last_poll_ms = now_ms;
    }
    if ((int32_t)(now_ms - st->adapt_last_poll_ms) <
        (int32_t)Z8P_L2_ADAPT_POLL_MS) {
        return 0;
    }
    st->adapt_last_ms = now_ms;
    st->adapt_last_poll_ms = now_ms;
    /* R15: refresh the visual Gear/deadband seqlock on every 25 ms step. */
    l2_publish_r15_vis(c);

    /* Feed-forward quality.  A fresh eye crop is Bird mode and may reach
     * Gear 2; a full-frame LiveView sample is capped at Gear 1.  Stale
     * quality (age > 1000 ms) holds the current gear exactly as specified. */
    fresh = (uint32_t)z8p_l2_ff_read(c, now_ms, &mean_y, &grad_x, &cv, &age);
    bird = (fresh != 0u && st->ff_src == Z8P_L2_FF_SRC_EYE) ? 1u : 0u;
    (void)bird;
    max_gear = z8p_l2_r20_max_gear(c, st->ff_src, fresh);
    st->adapt_max_gear = max_gear;

    /* 04.76: explicit real-Z8 People Subject-Detection mode (mode_2c94
     * == 2) and Bird mode (mode_2c94 == 5) both keep table[09] at stock
     * full-width Gear 0 (96x104 / 4992); adaptive Gear 1/2 stays unchanged
     * in all other modes (0, 3, 4, Part C QEMU, etc.).  Keep
     * adapt_max_gear = max_gear (R20 capability telemetry). */
    if (c->np2k_dual.mode_2c94 == 2u || c->np2k_dual.mode_2c94 == 5u) {
        uint32_t prev_g = st->adapt_cur_gear;
        st->adapt_stable_ms = 0u;
        st->adapt_cooldown[1] = 0u;
        st->adapt_cooldown[2] = 0u;
        if (prev_g != 0u || st->table09_patched == 0u) {
            (void)l2_apply_gear(c, 0u, now_ms, 1u);
            l2_publish_r15_vis(c);
        }
        return (st->adapt_cur_gear != prev_g) ? 1 : 0;
    }

    /* CONTAF + 0x18 signed focus error, 4-sample ring. */
    if (l2_range_ok(Z8P_L2_CONTAF + 0x18u, 4u)) {
        err = (int32_t)l2_rd32(st, Z8P_L2_CONTAF + 0x18u);
    }
    st->adapt_err[st->adapt_ring_pos] = err;
    st->adapt_ring_pos = (st->adapt_ring_pos + 1u) & 3u;
    if (st->adapt_samples < 4u) st->adapt_samples++;

    d2 = (l2_range_ok(Z8P_L2_D2 + 0x44u, 1u) &&
          l2_rd8(st, Z8P_L2_D2 + 0x44u) != 0u) ? 1 : 0;
    /* R5: publish the adaptive gear colour before the AF-idle early return,
     * so the 500 ms hysteresis still expires on an idle worker loop. */
    z8p_r5_theme_step_at(c, st->r_table_idx, (uint32_t)d2, now_ms);
    st->adapt_osc = 0u;
    if (d2 == 0 || fresh == 0u) {
        st->adapt_stable_ms = 0u;
        st->adapt_cooldown[1] = 0u;
        st->adapt_cooldown[2] = 0u;
        return 0;
    }

    err_mag = l2_abs32(err);
    l2_osc_metrics(st, &flips, &step);
    osc = (flips >= 2u || step > Z8P_L2_ADAPT_STEP_MAX) ? 1u : 0u;
    st->adapt_osc = osc;

    old_gear = st->adapt_cur_gear;

    if (err_mag > (uint32_t)Z8P_L2_ADAPT_ERR_WIDEN && old_gear != 0u) {
        /* Instant defocus widen: bypasses the 600 ms spacing by design. */
        if (l2_apply_gear(c, 0u, now_ms, 1u) != 0) {
            st->adapt_defocus_widens++;
        }
    } else if (old_gear == 2u) {
        /* Hold Gear 2 while the scene is still bright/textured; drop only
         * after the hold threshold has failed for a full 300 ms. */
        if (bird != 0u && mean_y >= Z8P_L2_G2_HOLD_MEAN &&
            grad_x >= Z8P_L2_G2_HOLD_GRAD) {
            st->adapt_cooldown[1] = 0u;
        } else {
            l2_timer_set(&st->adapt_cooldown[1], now_ms);
            if (l2_timer_on(st->adapt_cooldown[1], now_ms,
                            Z8P_L2_G2_HOLD_MS)) {
                if (l2_apply_gear(c, 1u, now_ms, 0u) != 0) {
                    st->adapt_ff_widens++;
                }
            }
        }
    } else if (old_gear == 1u) {
        if (mean_y < Z8P_L2_G0_ENTER_MEAN || grad_x < Z8P_L2_G0_ENTER_GRAD) {
            /* Dark/plain wall: enter Gear 0 only after 300 ms. */
            st->adapt_cooldown[2] = 0u;
            l2_timer_set(&st->adapt_stable_ms, now_ms);
            if (l2_timer_on(st->adapt_stable_ms, now_ms,
                            Z8P_L2_G0_ENTER_MS)) {
                if (l2_apply_gear(c, 0u, now_ms, 0u) != 0) {
                    st->adapt_ff_widens++;
                }
            }
        } else if (bird != 0u && mean_y >= Z8P_L2_G2_ENTER_MEAN &&
                   grad_x >= Z8P_L2_G2_ENTER_GRAD) {
            /* Bright, textured Bird scene: enter Gear 2 after 150 ms. */
            st->adapt_cooldown[2] = 0u;
            l2_timer_set(&st->adapt_stable_ms, now_ms);
            if (l2_timer_on(st->adapt_stable_ms, now_ms,
                            Z8P_L2_G2_ENTER_MS)) {
                if (l2_apply_gear(c, 2u, now_ms, 0u) != 0) {
                    st->adapt_tightens++;
                }
            }
        } else {
            st->adapt_stable_ms = 0u;
            st->adapt_cooldown[2] = 0u;
        }
    } else { /* Gear 0 */
        if (mean_y >= Z8P_L2_G0_LEAVE_MEAN && grad_x >= Z8P_L2_G0_LEAVE_GRAD) {
            /* Leave Gear 0 only to Gear 1, never directly to Gear 2. */
            l2_timer_set(&st->adapt_cooldown[2], now_ms);
            if (l2_timer_on(st->adapt_cooldown[2], now_ms,
                            Z8P_L2_G0_LEAVE_MS)) {
                if (l2_apply_gear(c, 1u, now_ms, 0u) != 0) {
                    st->adapt_tightens++;
                }
            }
        } else {
            st->adapt_cooldown[2] = 0u;
        }
    }

    /* Publish the colour after any gear transition. */
    z8p_r5_theme_step_at(c, st->r_table_idx, (uint32_t)d2, now_ms);
    return (st->adapt_cur_gear != old_gear ||
            st->adapt_cur_gear != st->adapt_max_gear) ? 1 : 0;
}

int z8p_l2_adapt_poll(z8p_control_t *c)
{
    if (c == 0) return 0;
    return z8p_l2_adapt_poll_at(c, l2_now_ms(c));
}

/* ------------------------------------------------------------------ */
/* File image                                                          */
/* ------------------------------------------------------------------ */
uint32_t z8p_l2_build(z8p_control_t *c)
{
    z8p_l2_state_t *st;
    uint8_t *p;
    uint32_t count, len, crc, i;

    if (c == 0) return 0u;
    st = &c->l2;
    if (st->ready == 0u || st->buf_ptr == 0ull) return 0u;
    p = (uint8_t *)(uintptr_t)st->buf_ptr;
    count = st->count;
    if (count > Z8P_L2_MAX_SNAPS) count = Z8P_L2_MAX_SNAPS;

    l2_zero(p, Z8P_L2_H_TABLE);            /* header only, keep table/bias */
    l2_memcpy(p + Z8P_L2_H_MAGIC, Z8P_L2_MAGIC, 8u);
    l2_put32(p + Z8P_L2_H_VERSION, Z8P_L2_VERSION);
    l2_put32(p + Z8P_L2_H_HEADER, Z8P_L2_HEADER);
    l2_put32(p + Z8P_L2_H_SNAP_BYTES, Z8P_L2_SNAP_BYTES);
    l2_put32(p + Z8P_L2_H_MAX_SNAPS, Z8P_L2_MAX_SNAPS);
    l2_put32(p + Z8P_L2_H_COUNT, count);
    l2_put32(p + Z8P_L2_H_WRITES, st->writes + 1u);
    l2_put64(p + Z8P_L2_H_BOOT_CNTVCT, st->boot_cv);
    l2_put32(p + Z8P_L2_H_SMP_DIAG, z8p_af_smp_diag(c));
    l2_put32(p + Z8P_L2_H_PTR_FLAGS, st->r_ptr_flags);
    l2_put64(p + Z8P_L2_H_BASE_PTR, st->r_base);
    l2_put64(p + Z8P_L2_H_CTX_FRAME, st->r_ctx_frame);
    l2_put64(p + Z8P_L2_H_CTX_REC, st->r_ctx_rec);
    l2_put64(p + Z8P_L2_H_A_FRAME, st->r_a_frame);
    l2_put64(p + Z8P_L2_H_B_FRAME, st->r_b_frame);
    l2_put64(p + Z8P_L2_H_A_REC, st->r_a_rec);
    l2_put64(p + Z8P_L2_H_B_REC, st->r_b_rec);
    l2_put32(p + Z8P_L2_H_TABLE_IDX, st->r_table_idx);
    l2_put32(p + Z8P_L2_H_TABLE_VALID, st->table_done);
    l2_put32(p + Z8P_L2_H_BIAS_VALID, st->bias_done);
    l2_put32(p + Z8P_L2_H_STATIC_FLAGS, st->static_flags);
    if (st->table_done == 0u) {
        l2_zero(p + Z8P_L2_H_TABLE, Z8P_L2_TABLE_BYTES);
    }
    if (st->bias_done == 0u) {
        l2_zero(p + Z8P_L2_H_BIAS, Z8P_L2_BIAS_BYTES);
    }

    /* R2-Adapt extension (0x798..0x7DC), after the untouched table/bias.
     * R8: the defocus block at 0x7DC..0x820 is refreshed below; its LiveView
     * counters at 0x810..0x81C are written by CPU0 and are never zeroed. */
    l2_zero(p + Z8P_L2_H_ADAPT, Z8P_L2_H_R8 - Z8P_L2_H_ADAPT);
    {
        uint64_t pub = __atomic_load_n(&st->ff_pub, __ATOMIC_ACQUIRE);
        uint32_t now_ms = l2_now_ms(c);
        uint32_t age = st->ff_updates
                           ? (uint32_t)(now_ms - (uint32_t)(pub >> 32))
                           : 0xFFFFFFFFu;
        uint32_t tx = 0u, tt = 0u;
        if (l2_range_ok(Z8P_L2_TABLE09, 0x38u)) {
            tx = l2_rd32(st, Z8P_L2_TABLE09 + 0x1Cu);
            tt = l2_rd32(st, Z8P_L2_TABLE09 + 0x18u);
        }
        l2_put32(p + Z8P_L2_H_AD_CUR, st->adapt_cur_gear);
        l2_put32(p + Z8P_L2_H_AD_MAX, st->adapt_max_gear);
        l2_put32(p + Z8P_L2_H_AD_TIGHTENS, st->adapt_tightens);
        l2_put32(p + Z8P_L2_H_AD_REBOUNDS, st->adapt_rebounds);
        l2_put32(p + Z8P_L2_H_AD_DEFOCUS, st->adapt_defocus_widens);
        l2_put32(p + Z8P_L2_H_AD_FF_WIDENS, st->adapt_ff_widens);
        l2_put32(p + Z8P_L2_H_AD_GUARD_FAIL, st->adapt_guard_fail);
        l2_put32(p + Z8P_L2_H_AD_WRITES, st->adapt_writes);
        l2_put32(p + Z8P_L2_H_AD_MEAN_Y, (uint32_t)(pub & 0xFFu));
        l2_put32(p + Z8P_L2_H_AD_GRAD_X, (uint32_t)((pub >> 8) & 0xFFu));
        l2_put32(p + Z8P_L2_H_AD_CV, (uint32_t)((pub >> 16) & 0xFFFFu));
        l2_put32(p + Z8P_L2_H_AD_FF_AGE_MS, age);
        l2_put32(p + Z8P_L2_H_AD_OSC, st->adapt_osc);
        l2_put32(p + Z8P_L2_H_AD_VERSION, Z8P_L2_VERSION);
        l2_put32(p + Z8P_L2_H_AD_TABLE_X, tx);
        l2_put32(p + Z8P_L2_H_AD_TABLE_THR, tt);
        l2_put32(p + Z8P_L2_H_AD_RB_FAIL, st->adapt_rb_fail);
    }

    /* R8 defocus telemetry.  Only 0x7DC..0x810 is rewritten; the LiveView
     * counters at 0x810..0x81C belong to the CPU0 sampler and survive. */
    /* The five s32 words at 0xA029EA0C0 are read here, under the exact
     * l2_range_ok() predicate, and published in the header.  Nothing is
     * written back to Nikon memory. */
    l2_zero(p + Z8P_L2_H_R8, Z8P_L2_H_LV_FRAMES - Z8P_L2_H_R8);
    l2_put32(p + Z8P_L2_H_R8_MAGIC, Z8P_L2_H_R8_MAGIC_VAL);
    {
        uint32_t dv = 0u;
        if (l2_range_ok(Z8P_L2_DEFOCUS_VA, Z8P_L2_H_R8_WORDS * 4u)) {
            for (i = 0u; i < Z8P_L2_H_R8_WORDS; i++) {
                l2_put32(p + Z8P_L2_H_R8_DEFOCUS + 4u * i,
                         l2_rd32(st, Z8P_L2_DEFOCUS_VA + 4u * i));
            }
            dv = 1u;
        }
        l2_put32(p + Z8P_L2_H_R8_VALID, dv);
        l2_put32(p + Z8P_L2_H_R8_READS, dv);
    }

    len = Z8P_L2_HEADER + count * Z8P_L2_SNAP_BYTES + 4u;
    crc = z8p_crc32(p, len - 4u);
    l2_put32(p + len - 4u, crc);
    return len;
}

static void l2_heartbeat(z8p_control_t *c)
{
    c->slim_heartbeat++;
    c->slim_hb_cv = z8p_read_cv();
    l2_dmb();
}

int z8p_l2_write(z8p_control_t *c)
{
    z8p_l2_state_t *st;
    uint32_t len;
    int ok;

    if (c == 0) return 0;
    st = &c->l2;
    if (st->ready == 0u || st->count == 0u) return 0;
#if !Z8P_CARD_LOGS_ENABLED
    /* Release: Z8BRL2.BIN is compiled out.  The Gear engine, the adaptive
     * polls and every l2 counter keep running; only this serializer/card
     * write is skipped (no scratch fill, no FAT32 call, no retry). */
    return 0;
#endif
    len = z8p_l2_build(c);
    if (len == 0u) return 0;
    l2_heartbeat(c);
    ok = z8p_card_write(Z8P_L2_PATH_A,
                        (const uint8_t *)(uintptr_t)st->buf_ptr, len);
    if (ok == 0) {
        ok = z8p_card_write(Z8P_L2_PATH_B,
                            (const uint8_t *)(uintptr_t)st->buf_ptr, len);
    }
    l2_heartbeat(c);
    if (ok != 0) {
        st->writes++;
        st->last_written_count = st->count;
        st->last_write_ok = 1u;
    } else {
        st->last_error = 0x4C32u;          /* 'L2' write failure */
        st->last_write_ok = 0u;
    }
    return ok;
}

/* ------------------------------------------------------------------ */
/* Lifecycle                                                           */
/* ------------------------------------------------------------------ */
int z8p_l2_attach(z8p_control_t *c, void *buf, uint32_t bytes,
                  uint64_t mock_base)
{
    if (c == 0 || buf == 0) return 0;
    if (bytes < Z8P_L2_FILE_BYTES) return 0;
    if (((uintptr_t)buf & 7ull) != 0ull) return 0;
#ifdef Z8P_L2_MOCK_DDR
    if ((mock_base & 7ull) != 0ull) return 0;
#endif
    l2_zero(buf, bytes);
    l2_zero(&c->l2, (uint32_t)sizeof(c->l2));
    c->l2.buf_raw = (uint64_t)(uintptr_t)buf;
    c->l2.buf_ptr = (uint64_t)(uintptr_t)buf;
    c->l2.buf_bytes = bytes;
    c->l2.mock_base = mock_base;
    c->l2.boot_cv = z8p_read_cv();
    c->l2.static_flags = Z8P_L2_SF_DEADBAND_12X |
                         Z8P_L2_SF_ADAPTIVE_GEARS;
    c->l2.ff_gear = 1u;
    c->l2.adapt_max_gear = 1u;
    c->l2.ready = 1u;
    return 1;
}

int z8p_l2_init(z8p_control_t *c)
{
    if (c == 0) return 0;
    if (c->l2.ready != 0u) return 1;
#ifdef Z8_PROBE_HOST_TEST
    return 0;
#else
#if !Z8P_CARD_LOGS_ENABLED
    /* 04.53.01 P0: the L2 image is only consumed by the compiled-out card
     * serializer.  Keep every live L2 field and the Gear engine, but spend
     * ZERO Pool-0 heap bytes.  l2_static_capture() is 100% NULL-safe. */
    c->l2.buf_raw = 0ull;
    c->l2.buf_ptr = 0ull;
    c->l2.buf_bytes = 0u;
    c->l2.static_flags = Z8P_L2_SF_DEADBAND_12X |
                         Z8P_L2_SF_ADAPTIVE_GEARS;
    c->l2.ff_gear = 1u;
    c->l2.adapt_max_gear = 1u;
    c->l2.ready = 1u;
    l2_dmb();
    return 1;
#else
    void *raw;
    uintptr_t p;

    raw = z8p_l2_heap_alloc(Z8P_L2_FILE_BYTES + 64u);
    if (raw == 0) {
        c->l2.alloc_fail++;
        return 0;
    }
    p = ((uintptr_t)raw + 63u) & ~(uintptr_t)63u;
    if (!z8p_l2_attach(c, (void *)p, Z8P_L2_FILE_BYTES, 0ull)) {
        c->l2.alloc_fail++;
        /* Never leak the 22 KiB image on an attach failure. */
        ((void (*)(void *))(uintptr_t)0x40D2C448ull)(raw);
        return 0;
    }
    return 1;
#endif
#endif
}

void z8p_l2_reset(z8p_control_t *c)
{
    if (c == 0) return;
    l2_zero(&c->l2, (uint32_t)sizeof(c->l2));
    /* R5: a warm boot must immediately restore the 100% stock colour path;
     * the cumulative theme telemetry is intentionally kept. */
    c->r5_theme.af_color_rgba = Z8P_R5_AF_COLOR_STOCK;
    c->r5_theme.af_live = 0u;
}

static uint64_t l2_ms_ticks(const z8p_control_t *c, uint32_t ms)
{
    uint64_t f = c->cntfrq ? c->cntfrq : 62500000ull;
    return (f / 1000ull) * (uint64_t)ms;
}

static int l2_ptrs_ready(const z8p_l2_state_t *st)
{
    const uint32_t need = Z8P_L2_PF_A_VALID | Z8P_L2_PF_B_VALID |
                          Z8P_L2_PF_CTX_VALID;
    if ((st->r_ptr_flags & need) != need) return 0;
    return z8p_l2_ptr_ok(st->r_ctx_rec);
}

/* High-priority transitions: real state changes only.  BOX / REC_SEQ /
 * A+0x40 / sub78 pixel jitter are deliberately absent. */
static uint32_t l2_high_reason(const z8p_l2_state_t *st, const l2_sig_t *sig)
{
    uint32_t reason = 0u;

    if (sig->d2_active != st->prev_d2_active) reason |= Z8P_L2_R_D2_ACTIVE;
    if (sig->d0_mode != st->prev_d0_mode) reason |= Z8P_L2_R_AF_AREA;
    if (sig->d0 != st->prev_ad0 || sig->c4 != st->prev_c4 ||
        sig->c6 != st->prev_c6) {
        reason |= Z8P_L2_R_DEADBAND;
    }
    if (sig->a3 != st->prev_a3) reason |= Z8P_L2_R_A3;
    if (sig->table_idx != st->prev_table_idx) reason |= Z8P_L2_R_TABLE;
    /* R7: l2_apply_gear() sets st->pending_reason |= Z8P_L2_R_GEAR on the
     * exact poll that changed adapt_cur_gear; it stays pending until the
     * 250 ms GEAR capture consumes it. */
    return reason;
}

#if defined(Z8_PROBE_HOST_TEST) || defined(Z8P_L2_FULL_TELEMETRY)
int z8p_l2_capture_test(z8p_control_t *c, uint32_t reason, uint32_t now_ms)
{
    if (c == 0) return 0;
    if (c->l2.ready == 0u && !z8p_l2_init(c)) return 0;
    l2_resolve(&c->l2);
    (void)l2_static_capture(c);
    (void)z8p_l2_adapt_poll_at(c, now_ms);
    return l2_capture_now(c, reason, z8p_read_cv());
}
#endif

#if defined(Z8_PROBE_HOST_TEST) || defined(Z8P_L2_FULL_TELEMETRY)
int z8p_l2_poll(z8p_control_t *c)
{
    z8p_l2_state_t *st;
    l2_sig_t sig;
    uint64_t cv, gap;
    uint32_t reason = 0u;
    int did = 0;

    if (c == 0) return 0;
    if (!z8p_lv_on(c)) return 0;
    if (c->l2.ready == 0u && !z8p_l2_init(c)) return 0;
    st = &c->l2;
    cv = z8p_read_cv();
    if (st->boot_cv == 0ull) st->boot_cv = cv;
    gap = l2_ms_ticks(c, Z8P_L2_POLL_MS);
    if (st->last_poll_cv != 0ull && cv >= st->last_poll_cv &&
        cv - st->last_poll_cv < gap) {
        return 0;
    }
    if (st->last_poll_cv != 0ull && cv < st->last_poll_cv) {
        /* Local counter reset: restart timing, never the previous session's
         * evidence; a real warm boot is handled by z8p_l2_reset(). */
        st->last_poll_cv = cv;
        st->last_snap_cv = 0ull;
        st->pending_reason = 0u;
    }
    st->last_poll_cv = cv;

    l2_resolve(st);
    l2_sig_read(st, &sig);
    l2_static_capture(c);
    /* R2-Adapt: initial Gear 1 + 25 ms-gated coarse-to-fine feedback.  A
     * 250 ms caller still gets the initial guarded write; the CPU1 worker
     * also calls z8p_l2_adapt_poll() every loop for the ~25 ms cadence. */
    (void)z8p_l2_adapt_poll(c);
    /* R5: refresh the fixed-VA colour from this 250 ms signature even when
     * the 25 ms adapt poll was skipped; the 500 ms hysteresis is preserved. */
    {
        uint64_t f = c->cntfrq ? c->cntfrq : 62500000ull;
        uint32_t now_ms = (uint32_t)((cv * 1000ull) / f);
        z8p_r5_theme_step_at(c, sig.table_idx, sig.d2_active, now_ms);
    }

    if (st->count == 0u) {
        if (l2_ptrs_ready(st) != 0) {
            did = l2_capture_now(c, Z8P_L2_R_BOOT, cv);
        } else if (cv >= st->boot_cv &&
                   cv - st->boot_cv >= l2_ms_ticks(c, 5000u)) {
            /* Real-silicon fallback: if a Nikon pointer is lazy or differs
             * from the mapped revision, still emit one safe diagnostic BOOT
             * snapshot after 5 s.  l2_copy_from() zero-fills every unresolved
             * A/B/record slice, and all fixed reads are inside the validated
             * DDR window, so this path can never fault. */
            did = l2_capture_now(c, Z8P_L2_R_BOOT, cv);
        }
    } else if (st->count < Z8P_L2_MAX_SNAPS) {
        st->pending_reason |= l2_high_reason(st, &sig);

        if (st->pending_reason != 0u) {
            /* R3: a gear transition is mandatory and must never wait for the
             * generic one-second gap (rapid 72->56->72->96 shifts). */
            uint32_t spacing_ms = ((st->pending_reason & Z8P_L2_R_GEAR) != 0u)
                                      ? Z8P_L2_GEAR_GAP_MS
                                      : Z8P_L2_SNAP_GAP_MS;
            uint64_t spacing = l2_ms_ticks(c, spacing_ms);
            if (st->last_snap_cv == 0ull || cv < st->last_snap_cv ||
                cv - st->last_snap_cv >= spacing) {
                int do_cap = 0;
                reason = st->pending_reason;
                /* A D[2] edge alone keeps its 4 s limit; A3 alone is now
                 * limited to 6 s (Run #14: jitter filled all 16 slots in the
                 * first 50 s).  Any real transition riding along still
                 * captures immediately. */
                if ((reason & ~(Z8P_L2_R_D2_ACTIVE | Z8P_L2_R_A3)) != 0u) {
                    do_cap = 1;
                } else {
                    if ((reason & Z8P_L2_R_D2_ACTIVE) != 0u &&
                        (st->last_d2_cap_cv == 0ull ||
                         cv < st->last_d2_cap_cv ||
                         cv - st->last_d2_cap_cv >=
                             l2_ms_ticks(c, Z8P_L2_D2_GAP_MS))) {
                        do_cap = 1;
                    }
                    if ((reason & Z8P_L2_R_A3) != 0u &&
                        (st->last_a3_cap_cv == 0ull ||
                         cv < st->last_a3_cap_cv ||
                         cv - st->last_a3_cap_cv >=
                             l2_ms_ticks(c, Z8P_L2_A3_GAP_MS))) {
                        do_cap = 1;
                    }
                }
                if (do_cap != 0) {
                    did = l2_capture_now(c, reason, cv);
                    if (did != 0 && (reason & Z8P_L2_R_D2_ACTIVE) != 0u) {
                        st->last_d2_cap_cv = cv;
                    }
                    if (did != 0 && (reason & Z8P_L2_R_A3) != 0u) {
                        st->last_a3_cap_cv = cv;
                    }
                }
            }
        } else if (sig.d2_active != 0u &&
                   st->periodic_count < Z8P_L2_PERIODIC_MAX &&
                   (st->last_snap_cv == 0ull || cv < st->last_snap_cv ||
                    cv - st->last_snap_cv >=
                        l2_ms_ticks(c, Z8P_L2_PERIODIC_MS))) {
            /* Low-priority bird-AF tracking: at most six snapshots, >= 6 s
             * apart.  Ten slots remain for every real state transition. */
            did = l2_capture_now(c, Z8P_L2_R_PERIODIC, cv);
            if (did != 0) st->periodic_count++;
        }
    }

    if (st->writes < Z8P_L2_MAX_WRITES && st->count > 0u &&
        st->count > st->last_written_count) {
        static const uint32_t milestones[Z8P_L2_MAX_WRITES] =
            {2u, 5u, 9u, 13u, 16u};
        int milestone, idle, due, can = 1;

        milestone = (st->writes < Z8P_L2_MAX_WRITES &&
                     st->count >= milestones[st->writes]);
        idle = (st->last_snap_cv != 0ull && cv >= st->last_snap_cv &&
                cv - st->last_snap_cv >=
                    l2_ms_ticks(c, Z8P_L2_IDLE_WRITE_MS));
        due = (milestone || idle);
        if (due != 0 && st->last_write_try_cv != 0ull &&
            cv >= st->last_write_try_cv &&
            cv - st->last_write_try_cv <
                l2_ms_ticks(c, Z8P_L2_WRITE_GAP_MS)) {
            /* Successful milestones may fire back-to-back when counts jump;
             * idle flushes and failed retries obey the 4 s cooldown. */
            if (idle != 0 || st->last_write_ok == 0u) can = 0;
        }
        if (due != 0 && can != 0) {
            st->last_write_try_cv = cv;
            if (z8p_l2_write(c) != 0) did = 1;
        }
    }
    return did;
}
#else /* minimal firmware telemetry */
/* Phase R19 cave reclamation: the firmware retires the L2AF *snapshot*
 * serializer (l2_capture_now) and its scheduling loop.  Everything that
 * affects the camera remains live: the table/bias static capture, the
 * 25 ms adaptive gear engine, the guarded table[09] write and the live
 * vis/af_live seqlocks.  One 3,324-byte container is still written with the
 * exact proven header/adapt fields and zero-filled snapshot slots, so
 * Z8BR_L2AF.BIN keeps its size, magic, CRC32 and parse contract. */
int z8p_l2_poll(z8p_control_t *c)
{
    z8p_l2_state_t *st;
    uint64_t cv;

    if (c == 0) return 0;
    if (!z8p_lv_on(c)) return 0;
    if (c->l2.ready == 0u && !z8p_l2_init(c)) return 0;
    st = &c->l2;
    cv = z8p_read_cv();
    if (st->boot_cv == 0ull) st->boot_cv = cv;
    l2_resolve(st);
    l2_static_capture(c);
    (void)z8p_l2_adapt_poll(c);
    if (st->count == 0u) {
        /* Zero-filled snapshots, exact MAX snapshot count/length.  The
         * counters stay identical in release; only the compiled-out writer
         * call is skipped. */
        st->count = Z8P_L2_MAX_SNAPS;
        st->last_snap_cv = cv;
#if Z8P_CARD_LOGS_ENABLED || defined(Z8_PROBE_HOST_TEST) || \
    defined(Z8_PROBE_PARTB_TEST)
        (void)z8p_l2_write(c);
#endif
    }
    (void)cv;
    return 0;
}
#endif /* full vs minimal L2 telemetry */
