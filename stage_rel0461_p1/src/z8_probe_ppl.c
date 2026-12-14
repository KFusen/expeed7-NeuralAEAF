/* 04.61.00 Feature #5: 4 KiB portrait / 20 fps burst verification probe.
 *
 * This translation unit is pure integer GPR code (the release build compiles
 * every probe source with -mgeneral-regs-only) and owns NO writable .bss:
 * every live byte sits in the already-mapped 32 KiB Z8P_DMA alias.
 *
 * Layout inside Z8P_DMA:
 *   0x0000..0x1000  transient 4 KiB file image handed to the FAT32 writer
 *   0x7000..0x8000  persistent live counters + 24-slot trace ring
 *
 * The write policy below is CPU1-only and can never interfere with a People
 * burst: a People frame within the last 500 ms blocks every write; the first
 * proof write needs >= 8 s of uptime and >= 500 ms of quiet; after that a
 * write needs an 800 ms quiet settle, at least 4 s since the previous write,
 * and the write count is capped at 8.  While a People burst is running the
 * counters and trace ring still update in RAM; only the SD write waits.
 */
#include "z8_probe.h"
#include "z8_probe_ppl.h"

#if Z8P_PPL_PROBE_ENABLED

static uint8_t *ppl_ws_raw(void)
{
    uint8_t *p = z8p_get_dma();
    if (p == 0) return 0;
    return p + Z8P_PPL_WS_OFF;
}

uint8_t *z8p_ppl_ws(void)
{
    return ppl_ws_raw();
}

static uint32_t ppl_ld32(uint32_t off)
{
    uint8_t *p = ppl_ws_raw();
    if (p == 0) return 0u;
    return *(const volatile uint32_t *)(const void *)(p + off);
}

static void ppl_zero(uint8_t *d, uint32_t n)
{
    while (n-- != 0u) *d++ = 0u;
}

static int ppl_have_magic(void)
{
    uint8_t *p = ppl_ws_raw();
    static const char m[8] = {'Z', '8', 'P', 'P', 'L', '0', '0', '1'};
    uint32_t i;
    if (p == 0) return 0;
    for (i = 0u; i < 8u; i++) {
        if (p[Z8P_PPL_H_MAGIC + i] != (uint8_t)m[i]) return 0;
    }
    return 1;
}

/* Zero + tag the workspace exactly once.  Safe to call from CPU1 at worker
 * start and again from the poll path; CPU0 hook counters that race the very
 * first init are simply discarded (no torn state can escape). */
void z8p_ppl_init(void)
{
    uint8_t *p = ppl_ws_raw();

    if (p == 0) return;
    if (ppl_have_magic()) return;
    ppl_zero(p, Z8P_PPL_WS_BYTES);
    /* "Z8PPL001" and "04.61.00" as two little-endian 64-bit words. */
    *(volatile uint64_t *)(void *)(p + Z8P_PPL_H_MAGIC) =
        0x3130304C5050385Aull;
    *(volatile uint64_t *)(void *)(p + Z8P_PPL_H_FW_TAG) =
        0x30302E31362E3430ull;
    *(volatile uint32_t *)(void *)(p + Z8P_PPL_H_VERSION) = Z8P_PPL_VERSION;
    *(volatile uint32_t *)(void *)(p + Z8P_PPL_H_HDR_BYTES) = 0x100u;
}

static uint32_t ppl_now_ms(struct z8p_control *c)
{
    z8p_control_t *cc = c;
    uint64_t f, cv;

    if (cc == 0) cc = z8p_get_control();
    f = (cc != 0 && cc->cntfrq != 0u) ? cc->cntfrq : 62500000ull;
    cv = z8p_read_cv();
    return (uint32_t)((cv * 1000ull) / f);
}

void z8p_ppl_count(uint32_t idx)
{
    uint8_t *p;
    if (idx >= Z8P_PPLC_MAX) return;
    p = ppl_ws_raw();
    if (p == 0) return;
    if (!ppl_have_magic()) return;
    *(volatile uint32_t *)(void *)(p + Z8P_PPL_H_C_P3 + 4u * idx) += 1u;
}

void z8p_ppl_infer(uint32_t us, uint32_t ok)
{
    uint8_t *p = ppl_ws_raw();
    uint32_t v;
    if (p == 0 || !ppl_have_magic()) return;
    *(volatile uint32_t *)(void *)(p + Z8P_PPL_H_C_RUNS) += 1u;
    if (ok != 0u) {
        *(volatile uint32_t *)(void *)(p + Z8P_PPL_H_C_OK) += 1u;
    }
    v = *(volatile uint32_t *)(const void *)(p + Z8P_PPL_H_C_IMIN);
    if (v == 0u || us < v) {
        *(volatile uint32_t *)(void *)(p + Z8P_PPL_H_C_IMIN) = us;
    }
    v = *(volatile uint32_t *)(const void *)(p + Z8P_PPL_H_C_IMAX);
    if (us > v) {
        *(volatile uint32_t *)(void *)(p + Z8P_PPL_H_C_IMAX) = us;
    }
    *(volatile uint32_t *)(void *)(p + Z8P_PPL_H_C_ISUM) += us;
}

void z8p_ppl_people(const uint8_t *result, uint32_t mode)
{
    uint8_t *p = ppl_ws_raw();
    uint32_t cls;
    if (p == 0 || result == 0 || !ppl_have_magic()) return;
    cls = *(const volatile uint32_t *)(const void *)(result + 0x24u);
    if (cls <= 5u) {
        *(volatile uint32_t *)(void *)(p + Z8P_PPL_H_CLS + 4u * cls) += 1u;
    }
    *(volatile uint32_t *)(void *)(p + Z8P_PPL_H_PEOPLE) += 1u;
    if (mode == 0u) {
        *(volatile uint32_t *)(void *)(p + Z8P_PPL_H_MODE0) += 1u;
    } else if (mode == 1u && cls == 1u) {
        /* 04.61.00 BUG #2 evidence: real Z8 People frames are ~85-90%
         * mode==1/class==1.  Reuses the retired reserved u32 at 0x01C, so
         * the 4,096 B file layout and every 04.59 parser stay valid. */
        *(volatile uint32_t *)(void *)(p + Z8P_PPL_H_MODE1PPL) += 1u;
    }
    *(volatile uint32_t *)(void *)(p + Z8P_PPL_H_LAST_PEOPLE) =
        ppl_now_ms(z8p_get_control());
}

void z8p_ppl_trace(uint32_t bucket, const uint8_t *snap, uint32_t action,
                   uint32_t anchor_slot, uint32_t rec_score, uint32_t w8_hdr,
                   uint32_t grad_y0, uint32_t grad_y1, uint32_t age_ms,
                   int32_t dx, int32_t dy, uint32_t eye_x, uint32_t eye_y)
{
    uint8_t *p = ppl_ws_raw();
    uint8_t *s;
    uint32_t head, idx, seq;
    static const uint8_t box_slot[4] = {0u, 1u, 3u, 4u};
    uint32_t i, j;

    if (p == 0 || snap == 0 || bucket >= Z8P_PPL_BUCKETS) return;
    if (!ppl_have_magic()) return;
    head = *(volatile uint32_t *)(const void *)(p + Z8P_PPL_H_BUCKET +
                                                4u * bucket);
    if (head >= Z8P_PPL_BUCKET_SLOTS) head = 0u;
    idx = bucket * Z8P_PPL_BUCKET_SLOTS + head;
    seq = *(volatile uint32_t *)(const void *)(p + Z8P_PPL_H_RING_SEQ);
    s = p + Z8P_PPL_TRACE_OFF + (uint64_t)idx * Z8P_PPL_SLOT_BYTES;

    *(volatile uint32_t *)(void *)(s + Z8P_PPLS_TICK) = ppl_now_ms(0);
    *(volatile uint32_t *)(void *)(s + Z8P_PPLS_SEQ) = seq;
    *(volatile uint32_t *)(void *)(s + Z8P_PPLS_CLS) =
        *(const volatile uint32_t *)(const void *)(snap + 0x24u);
    *(volatile uint32_t *)(void *)(s + Z8P_PPLS_RECSCORE) = rec_score;
    *(volatile uint32_t *)(void *)(s + Z8P_PPLS_W8HDR) = w8_hdr;
    *(volatile uint32_t *)(void *)(s + Z8P_PPLS_ANCHOR) = anchor_slot;
    *(volatile uint32_t *)(void *)(s + Z8P_PPLS_ACTION) = action;
    *(volatile uint32_t *)(void *)(s + Z8P_PPLS_GRADY0) = grad_y0;
    *(volatile uint32_t *)(void *)(s + Z8P_PPLS_GRADY1) = grad_y1;
    *(volatile uint32_t *)(void *)(s + Z8P_PPLS_AGE) = age_ms;
    *(volatile int32_t *)(void *)(s + Z8P_PPLS_DX) = dx;
    *(volatile int32_t *)(void *)(s + Z8P_PPLS_DY) = dy;
    *(volatile uint32_t *)(void *)(s + Z8P_PPLS_EYEX) = eye_x;
    *(volatile uint32_t *)(void *)(s + Z8P_PPLS_EYEY) = eye_y;
    /* 04.61.00: live rec.type / rec.valid evidence.  These two words were
     * hardcoded 0 and the schema still uses the same slot offsets, so the
     * 4,096 B file layout is unchanged.  `snap + 0x10` is rec. */
    *(volatile uint32_t *)(void *)(s + Z8P_PPLS_ACX) =
        *(const volatile uint32_t *)(const void *)(snap + 0x20u);
    *(volatile uint32_t *)(void *)(s + Z8P_PPLS_ACY) =
        *(const volatile uint32_t *)(const void *)(snap + 0x28u);
    *(volatile uint32_t *)(void *)(s + Z8P_PPLS_AW) = 0u;
    *(volatile uint32_t *)(void *)(s + Z8P_PPLS_AH) = 0u;
    for (i = 0u; i < 4u; i++) {
        for (j = 0u; j < 6u; j++) {
            const uint8_t *d = snap + 0x10u + 0x24u +
                               0x14u * box_slot[i] + 2u * j;
            *(volatile uint16_t *)(void *)(s + Z8P_PPLS_BOX +
                                          (i * 6u + j) * 2u) =
                *(const volatile uint16_t *)(const void *)d;
        }
    }
    *(volatile uint32_t *)(void *)(p + Z8P_PPL_H_RING_SEQ) = seq + 1u;
    head += 1u;
    if (head >= Z8P_PPL_BUCKET_SLOTS) head = 0u;
    *(volatile uint32_t *)(void *)(p + Z8P_PPL_H_BUCKET + 4u * bucket) = head;
    *(volatile uint32_t *)(void *)(p + Z8P_PPL_H_ACTIVE_MS) = ppl_now_ms(0);
}

void z8p_ppl_poll(struct z8p_control *c)
{
    uint8_t *p = ppl_ws_raw();
    uint32_t now_ms, idle, writes, people, runs;
    if (c == 0 || p == 0) return;
    if (!ppl_have_magic()) return;
    now_ms = ppl_now_ms(c);
    people = ppl_ld32(Z8P_PPL_H_PEOPLE);
    runs = ppl_ld32(Z8P_PPL_H_C_RUNS);
    if (people == 0u && runs == 0u) return;
    idle = now_ms - ppl_ld32(Z8P_PPL_H_LAST_PEOPLE);
    if (idle < Z8P_PPL_SETTLE_MS) return;      /* People burst is live */
    writes = ppl_ld32(Z8P_PPL_H_WRITES);
    if (writes >= Z8P_PPL_MAX_WRITES) return;
    if (writes > 0u) {
        if ((now_ms - ppl_ld32(Z8P_PPL_H_LAST_WRITE)) < Z8P_PPL_GAP_MS) {
            return;
        }
        if (idle < Z8P_PPL_IDLE_MS) return;    /* idle settle after burst */
    } else {
        if (now_ms < Z8P_PPL_EARLY_MS) return;
        if (idle < Z8P_PPL_PROOF_MS) return;   /* early proof after 8 s */
    }
    (void)z8p_ppl_write_file(c);
}

#endif /* Z8P_PPL_PROBE_ENABLED */
