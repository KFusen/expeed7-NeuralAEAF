/*
 * Stage 5B-2a read-only live 96x64 bird-head crop + NEON 2.52M Slim dump.
 *
 * This translation unit contains:
 *   - the exact static-RAM pointer-chain resolver (0xA03B694D8 job contexts);
 *   - the Stage-5B-1 box decoder ((cx,cy,w,h,score), centre-origin);
 *   - integer BT.601 NV12 -> RGB888;
 *   - the Z8BR_CROP v4 container builder;
 *   - the worker-side capture glue (cache invalidate + inference + card file).
 *
 * No function here writes a live AF/UI/image buffer.  The only stores are to
 * this module's own RW alias (through z8p_get_dma()) and the card file.
 */
#include "z8_probe_crop.h"
#include "z8ai_infer.h"

#include <stddef.h>

extern int z8ai_infer_guarded(const uint8_t *model, size_t model_len,
                              const uint8_t *rgb_u8, int32_t *out_int32_q12,
                              uint8_t *scratch, size_t scratch_len,
                              z8ai_trace_t *trace, uint32_t flags);
extern const unsigned char z8_probe_slim_blob[];

#ifdef Z8_PROBE_HOST_TEST
extern uint8_t z8p_test_ctx[Z8P_CTX_COUNT * Z8P_CTX_STRIDE];
extern int z8p_test_span_ok(uint64_t va, uint64_t len);
#define Z8P_CTX_PTR ((const uint8_t *)z8p_test_ctx)
#define Z8P_SPAN_OK z8p_test_span_ok
#else
#define Z8P_CTX_PTR ((const uint8_t *)(uintptr_t)Z8P_CTX_BASE)
static int z8p_fw_span_ok(uint64_t va, uint64_t len)
{
    uint64_t hi;
    if (len == 0ull) return 0;
    if ((va & 31ull) != 0ull) return 0;
    if (va >= 0xA00000000ull && va < 0xA40000000ull) {
        hi = 0xA40000000ull;
    } else if (va >= 0x840000000ull && va < 0x900000000ull) {
        hi = 0x900000000ull;
    } else {
        return 0;
    }
    if (len > hi - va) return 0;
    return 1;
}
#define Z8P_SPAN_OK z8p_fw_span_ok
#endif

_Static_assert(Z8P_CROP_TOTAL == 0x6F44u, "crop container size");
_Static_assert(Z8P_CROP_TOTAL <= 0x8000u, "crop fits 32 KiB DMA");
_Static_assert(Z8P_CROP_HEADER == 0x340u, "crop header size");
_Static_assert(Z8C_LOGITS + 82u * 4u <= Z8P_CROP_HEADER, "logits fit header");

/* ------------------------------------------------------------------ */
/* Little-endian helpers (freestanding; no libc)                       */
/* ------------------------------------------------------------------ */
static uint16_t c16(const void *p)
{
    const uint8_t *b = (const uint8_t *)p;
    return (uint16_t)((uint16_t)b[0] | ((uint16_t)b[1] << 8));
}

static uint32_t c32(const void *p)
{
    const uint8_t *b = (const uint8_t *)p;
    return (uint32_t)b[0] | ((uint32_t)b[1] << 8) |
           ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
}

static uint64_t c64(const void *p)
{
    return (uint64_t)c32(p) | ((uint64_t)c32((const uint8_t *)p + 4) << 32);
}

#if Z8P_ENABLE_CROP_DUMPS || defined(Z8_PROBE_HOST_TEST)
static void s16(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8);
}
#endif

#if Z8P_ENABLE_CROP_DUMPS || defined(Z8_PROBE_HOST_TEST)
static void s32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8);
    p[2] = (uint8_t)(v >> 16);
    p[3] = (uint8_t)(v >> 24);
}

static void s64(uint8_t *p, uint64_t v)
{
    s32(p, (uint32_t)v);
    s32(p + 4, (uint32_t)(v >> 32));
}
#endif

static void czero(void *d, uint32_t n)
{
    uint8_t *p = (uint8_t *)d;
    while (n-- != 0u) *p++ = 0u;
}

static void ccopy(void *d, const void *s, uint32_t n)
{
    uint8_t *a = (uint8_t *)d;
    const uint8_t *b = (const uint8_t *)s;
    while (n-- != 0u) *a++ = *b++;
}

static uint32_t clampu(uint32_t v, uint32_t lo, uint32_t hi)
{
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

#ifdef Z8_PROBE_HOST_TEST
/* Installed by the tear test only.  NULL is the normal host no-op. */
void (*z8p_test_wait_hook)(uint32_t us) = 0;
#endif

void z8p_wait_us(uint32_t us)
{
#ifdef Z8_PROBE_HOST_TEST
    if (z8p_test_wait_hook != 0) z8p_test_wait_hook(us);
#else
    uint64_t start, now, ticks, freq;
    if (us == 0u) return;
    __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(freq));
    if (freq == 0ull) return;
    ticks = (freq * (uint64_t)us + 999999ull) / 1000000ull;
    if (ticks == 0ull) ticks = 1ull;
    __asm__ volatile("mrs %0, cntvct_el0" : "=r"(start));
    do {
        __asm__ volatile("mrs %0, cntvct_el0" : "=r"(now));
    } while (now - start < ticks);
#endif
}

uint64_t z8p_crop_alias_decode(uint64_t v)
{
    if (v >= 0xC00000000ull && v < 0x1000000000ull) return v - 0x400000000ull;
    return v;
}

/* ------------------------------------------------------------------ */
/* Pointer-chain resolver                                             */
/* ------------------------------------------------------------------ */
#define CTX_Y_ARRAY  0x168u   /* ch1: 0x148 + 0x20 */
#define CTX_UV_ARRAY 0x1E8u   /* ch1: 0x1C8 + 0x20 */
#define JOB_Y_FIELD  0x48u
#define JOB_UV_FIELD 0x80u

static void chain_raw(z8p_chain_t *o, const uint8_t *ctx, uint32_t base,
                      uint32_t idx)
{
    uint32_t i;
    o->raw[0] = o->ctx_base;
    o->raw[1] = o->job_ptr;
    o->raw[2] = o->y_array;
    o->raw[3] = o->uv_array;
    for (i = 0u; i < 4u; i++) {
        o->raw[4u + i] = o->y_raw[i];
        o->raw[8u + i] = o->uv_raw[i];
    }
    o->raw[12] = (uint64_t)idx | ((uint64_t)o->ch << 8) |
                 ((uint64_t)o->row << 16);
    o->raw[13] = o->status;
    o->raw[14] = o->flags;
    o->raw[15] = 0ull;
    (void)ctx;
    (void)base;
}

int z8p_chain_resolve(const uint8_t *ctx, uint32_t ctx_len,
                      z8p_span_ok_fn span_ok, z8p_chain_t *out)
{
    uint32_t idx, row;
    int recorded = 0;

    if (out == 0) return -1;
    czero(out, (uint32_t)sizeof(*out));
    out->status = Z8P_CHAIN_ERR_NOT_FOUND;
    out->ch = 1u;
    out->src_w = Z8P_CROP_SRC_W;
    out->src_h = Z8P_CROP_SRC_H;
    out->src_stride = Z8P_CROP_SRC_STRIDE;
    if (ctx == 0 || span_ok == 0 || ctx_len < Z8P_CTX_STRIDE) return -1;

    out->ctx_base = (uint64_t)(uintptr_t)ctx;
    for (idx = 0u; idx < Z8P_CTX_COUNT; idx++) {
        uint32_t base = idx * Z8P_CTX_STRIDE;
        uint32_t job;
        uint64_t yf, uvf, exp_y, exp_uv;

        if (base + Z8P_CTX_STRIDE > ctx_len) break;
        job = base + 0x98u;
        yf = c64(ctx + job + JOB_Y_FIELD);
        uvf = c64(ctx + job + JOB_UV_FIELD);
        exp_y = out->ctx_base + (uint64_t)base + CTX_Y_ARRAY;
        exp_uv = out->ctx_base + (uint64_t)base + CTX_UV_ARRAY;

        if (!recorded) {
            /* Always preserve the raw words of the first job-shaped
             * candidate, even when the pointer test below rejects it. */
            out->idx = idx;
            out->job_ptr = out->ctx_base + (uint64_t)job;
            out->y_array = yf;
            out->uv_array = uvf;
            for (row = 0u; row < 4u; row++) {
                out->y_raw[row] = 0ull;
                out->uv_raw[row] = 0ull;
            }
            chain_raw(out, ctx, base, idx);
            recorded = 1;
        }
        if (yf != exp_y || uvf != exp_uv) continue;

        out->flags |= Z8P_CROP_FLAG_JOB_VALID;
        out->idx = idx;
        out->ch = 1u;
        out->job_ptr = out->ctx_base + (uint64_t)job;
        out->y_array = yf;
        out->uv_array = uvf;
        for (row = 0u; row < 4u; row++) {
            out->y_raw[row] = c64((const void *)(uintptr_t)(yf + (uint64_t)row * 8ull));
            out->uv_raw[row] = c64((const void *)(uintptr_t)(uvf + (uint64_t)row * 8ull));
        }
        /* Prefer the last row (3) and fall back through 2..0. */
        for (row = 4u; row-- > 0u;) {
            uint64_t y = z8p_crop_alias_decode(out->y_raw[row]);
            uint64_t uv = z8p_crop_alias_decode(out->uv_raw[row]);
            if (y != out->y_raw[row] || uv != out->uv_raw[row]) {
                out->flags |= Z8P_CROP_FLAG_ALIAS;
            }
            if (!span_ok(y, (uint64_t)out->src_stride * out->src_h)) {
                out->status = Z8P_CHAIN_ERR_Y;
                out->y_va = y;
                out->uv_va = uv;
                continue;
            }
            if (!span_ok(uv, (uint64_t)out->src_stride * (out->src_h / 2u))) {
                /* This row is the selected Y but its UV is invalid; keep the
                 * UV-specific diagnosis instead of letting a later zero row
                 * overwrite it with a generic Y error. */
                out->status = Z8P_CHAIN_ERR_UV;
                out->y_va = y;
                out->uv_va = uv;
                chain_raw(out, ctx, base, idx);
                return -1;
            }
            out->y_va = y;
            out->uv_va = uv;
            out->row = row;
            out->status = Z8P_CHAIN_OK;
            chain_raw(out, ctx, base, idx);
            return 0;
        }
        chain_raw(out, ctx, base, idx);
        return -1;
    }
    chain_raw(out, ctx, 0u, out->idx);
    return -1;
}

/* ------------------------------------------------------------------ */
/* Stage 6B-1 tear-free completed-row selector (pure DRAM)             */
/* ------------------------------------------------------------------ */
static void chain_hashes(const uint8_t *y, uint32_t stride, uint32_t x0,
                         uint32_t y0, uint32_t h[8])
{
    uint32_t i;
    for (i = 0u; i < 8u; i++) {
        const uint8_t *row = y + (uint64_t)(y0 + i * 8u) * stride + x0;
        h[i] = z8p_crc32(row, Z8P_CROP_W);
    }
}

int z8p_chain_select_stable(const uint8_t *ctx, uint32_t ctx_len,
                            z8p_span_ok_fn span_ok, uint32_t x0, uint32_t y0,
                            z8p_chain_t *out, uint32_t *tear_retries,
                            uint32_t *reject_tear)
{
    static const uint32_t order[4] = { 2u, 1u, 0u, 3u };
    z8p_chain_t base, cand;
    uint32_t h1[8], h2[8];
    uint32_t i, tested = 0u;
    int stable;

    if (out == 0 || span_ok == 0) return -1;
    out->status = Z8P_CHAIN_ERR_NOT_FOUND;
    czero(&base, (uint32_t)sizeof(base));
    (void)z8p_chain_resolve(ctx, ctx_len, span_ok, &base);
    if ((base.flags & Z8P_CROP_FLAG_JOB_VALID) == 0u) {
        ccopy(out, &base, (uint32_t)sizeof(base));
        return -1;
    }
    if (x0 + Z8P_CROP_W > base.src_w || y0 + Z8P_CROP_H > base.src_h) {
        ccopy(out, &base, (uint32_t)sizeof(base));
        out->status = Z8P_CHAIN_ERR_Y;
        return -1;
    }

    for (i = 0u; i < 4u; i++) {
        uint32_t row = order[i];
        uint64_t y = z8p_crop_alias_decode(base.y_raw[row]);
        uint64_t uv = z8p_crop_alias_decode(base.uv_raw[row]);
        const uint8_t *ybase;

        if (!span_ok(y, (uint64_t)base.src_stride * base.src_h)) continue;
        if (!span_ok(uv, (uint64_t)base.src_stride * (base.src_h / 2u))) {
            continue;
        }
        tested++;
        ccopy(&cand, &base, (uint32_t)sizeof(cand));
        cand.row = row;
        cand.y_va = y;
        cand.uv_va = uv;
        cand.status = Z8P_CHAIN_ERR_TEAR;
        if (y != base.y_raw[row] || uv != base.uv_raw[row]) {
            cand.flags |= Z8P_CROP_FLAG_ALIAS;
        }
        ybase = (const uint8_t *)(uintptr_t)y;
        z8p_clean_invalidate((const void *)(uintptr_t)
                             (y + (uint64_t)y0 * base.src_stride),
                             Z8P_CROP_H * base.src_stride);
        chain_hashes(ybase, base.src_stride, x0, y0, h1);
        /* Stage 6C-1: yield the single Cortex-A53 core for 1 ms instead of
         * spinning at 100% CPU on cntvct_el0.  A 1 ms gap is still enough for
         * one EVF DMA row burst. */
        z8p_sleep_ms(1u);
        /* A 1 ms gap is enough for one EVF DMA row burst, but the second
         * invalidate is still mandatory: the CPU may have cached a line
         * during the first hash. */
        z8p_clean_invalidate((const void *)(uintptr_t)
                             (y + (uint64_t)y0 * base.src_stride),
                             Z8P_CROP_H * base.src_stride);
        chain_hashes(ybase, base.src_stride, x0, y0, h2);

        stable = 1;
        for (uint32_t k = 0u; k < 8u; k++) {
            if (h1[k] != h2[k]) {
                stable = 0;
                break;
            }
        }
        if (stable != 0) {
            cand.status = Z8P_CHAIN_OK;
            cand.flags |= Z8P_CROP_FLAG_STABLE;
            ccopy(out, &cand, (uint32_t)sizeof(cand));
            return 0;
        }
        if (tear_retries != 0) (*tear_retries)++;
    }

    ccopy(out, &base, (uint32_t)sizeof(base));
    if (tested == 0u) {
        out->status = (base.status != Z8P_CHAIN_OK) ? base.status
                                                   : Z8P_CHAIN_ERR_Y;
        return -1;
    }
    out->status = Z8P_CHAIN_ERR_TEAR;
    if (reject_tear != 0) (*reject_tear)++;
    return -1;
}

int z8p_crop_chain_select(uint32_t x0, uint32_t y0, z8p_chain_t *out,
                          uint32_t *tear_retries, uint32_t *reject_tear)
{
    return z8p_chain_select_stable(Z8P_CTX_PTR,
                                   (uint32_t)(Z8P_CTX_COUNT * Z8P_CTX_STRIDE),
                                   Z8P_SPAN_OK, x0, y0, out, tear_retries,
                                   reject_tear);
}

int z8p_crop_full_chain(z8p_chain_t *out)
{
    if (out == 0) return -1;
    if (z8p_chain_resolve(Z8P_CTX_PTR,
                          (uint32_t)(Z8P_CTX_COUNT * Z8P_CTX_STRIDE),
                          Z8P_SPAN_OK, out) != 0) {
        return -1;
    }
    if (out->status != Z8P_CHAIN_OK) return -1;
    if (out->src_w < 12u || out->src_h < 16u ||
        out->src_stride < out->src_w) {
        return -1;
    }
#ifndef Z8_PROBE_HOST_TEST
    /* The host ASan fixtures live in the process heap; z8p_test_span_ok()
     * has already validated every row pointer against the registered span. */
    if (out->y_va < Z8P_L2_DDR_BASE || out->y_va >= Z8P_L2_DDR_END) return -1;
#endif
    return 0;
}

/* ------------------------------------------------------------------ */
/* Result box + crop geometry                                         */
/* ------------------------------------------------------------------ */
int z8p_crop_box(const uint8_t *result, uint32_t result_bytes,
                 uint32_t *kind, uint32_t *x, uint32_t *y, uint32_t *w,
                 uint32_t *h, uint32_t *score)
{
    const uint8_t *rec;
    uint32_t k = 2u;
    uint32_t bx = 0u, by = 0u, bw = 0u, bh = 0u, bs = 0u;

    if (result == 0 || result_bytes < Z8P_RESULT_BYTES) return 0;
    rec = result + 0x10u;   /* record 0 */
    /* +0x60 head box: (cx,cy,w,h,score) as five u16.  Stage 6B-1 uses the
     * producer's centre-origin semantics proven at 0x40DFF6B8; never add
     * w/2 or h/2 here. */
    bw = c16(rec + 0x60u + 4u);
    bh = c16(rec + 0x60u + 6u);
    if (bw != 0u && bh != 0u) {
        k = 0u;
        bx = c16(rec + 0x60u);
        by = c16(rec + 0x60u + 2u);
        bs = c16(rec + 0x60u + 8u);
    } else {
        bw = c16(rec + 0x24u + 4u);
        bh = c16(rec + 0x24u + 6u);
        if (bw != 0u && bh != 0u) {
            k = 1u;
            bx = c16(rec + 0x24u);
            by = c16(rec + 0x24u + 2u);
            bs = c16(rec + 0x24u + 8u);
        }
    }
    if (x) *x = bx;
    if (y) *y = by;
    if (w) *w = bw;
    if (h) *h = bh;
    if (score) *score = bs;
    if (kind) *kind = k;
    return (k != 2u) ? 1 : 0;
}

int z8p_crop_geom(uint32_t src_w, uint32_t src_h,
                  uint32_t bx, uint32_t by, uint32_t bw, uint32_t bh,
                  uint32_t *px, uint32_t *py, uint32_t *x0, uint32_t *y0)
{
    uint64_t cx, cy, vx, vy;
    uint32_t p, q;

    if (src_w < 2u * 48u || src_h < 2u * 32u) return 0;
    if (bw == 0u || bh == 0u) return 0;
    /* Stage 6B-1: P3 is centre-origin (cx,cy,w,h).  Never add w/2 or h/2. */
    cx = (uint64_t)bx;
    cy = (uint64_t)by;
    /* Round to nearest: +8280/2 and +5520/2. */
    vx = (cx * (uint64_t)src_w + 4140ull) / 8280ull;
    vy = (cy * (uint64_t)src_h + 2760ull) / 5520ull;
    p = clampu((uint32_t)vx, 48u, src_w - 48u);
    q = clampu((uint32_t)vy, 32u, src_h - 32u);
    if (px) *px = p;
    if (py) *py = q;
    if (x0) *x0 = (p - 48u) & ~1u;
    if (y0) *y0 = (q - 32u) & ~1u;
    return 1;
}

int z8p_crop_roi_geom(uint32_t bx, uint32_t by, uint32_t bw, uint32_t bh,
                      uint32_t *rx0, uint32_t *ry0, uint32_t *rw,
                      uint32_t *rh)
{
    uint32_t pcx, pcy, w, h, x, y;

    if (bw == 0u || bh == 0u) return 0;
    /* 8280x5520 -> 1024x680; bx*1024 <= 8.46M and w*120 <= 147k, so every
     * intermediate fits in 32 bits. */
    pcx = (bx * 1024u + 4140u) / 8280u;
    pcy = (by * 680u + 2760u) / 5520u;
    w = (((bw * 1024u + 4140u) / 8280u) * 120u + 50u) / 100u;
    h = (((bh * 680u + 2760u) / 5520u) * 120u + 50u) / 100u;
    if (w < 96u) w = 96u;
    if (h < 64u) h = 64u;
    /* exact 3:2 (96:64): grow the short side */
    if (w * 2u < h * 3u) {
        w = (h * 3u + 1u) / 2u;
    } else {
        h = (w * 2u + 2u) / 3u;
    }
    if (w > 1020u || h > 680u) {
        w = 1020u;
        h = 680u;
    }
    w &= ~1u;
    h &= ~1u;
    x = (pcx > w / 2u) ? pcx - w / 2u : 0u;
    y = (pcy > h / 2u) ? pcy - h / 2u : 0u;
    if (x + w > 1024u) x = 1024u - w;
    if (y + h > 680u) y = 680u - h;
    x &= ~1u;
    y &= ~1u;
    /* Every caller passes non-null pointers. */
    *rx0 = x;
    *ry0 = y;
    *rw = w;
    *rh = h;
    return 1;
}

void z8p_crop_roi_eye_to_full(uint32_t rx0, uint32_t ry0, uint32_t rw,
                              uint32_t rh, int32_t xq, int32_t yq,
                              uint32_t *ex, uint32_t *ey)
{
    /* rx0*256 + xq*rw <= 1024*256 (the Q8 domain is 0..256), so the 32-bit
     * product below stays below 2^32 (262144*8280 = 2.17e9). */
    uint32_t fx_q8 = rx0 * 256u + (uint32_t)xq * rw;
    uint32_t fy_q8 = ry0 * 256u + (uint32_t)yq * rh;

    /* Every caller passes non-null pointers. */
    *ex = (fx_q8 * 8280u + 131072u) / (1024u * 256u);
    *ey = (fy_q8 * 5520u + 87040u) / (680u * 256u);
}

/* R14: cache clean+invalidate of `rows` NV12 rows starting at row y.  The
 * stock 0x40D2B9C8 DC CIVAC helper accepts at most 0x88000 bytes per call,
 * so a tall ROI is chunked.  Shared by the AF worker (large-bird ROI) and
 * the People land5 path. */
void z8p_inv_rows(uint64_t base, uint32_t stride, uint32_t y, uint32_t rows)
{
    uint64_t va = base + (uint64_t)y * stride;
    uint64_t len = (uint64_t)rows * stride;

    while (len > 0x80000ull) {
        z8p_clean_invalidate((const void *)(uintptr_t)va, 0x80000u);
        va += 0x80000ull;
        len -= 0x80000ull;
    }
    if (len != 0ull) {
        z8p_clean_invalidate((const void *)(uintptr_t)va, (uint32_t)len);
    }
}

void z8p_crop_eye_q8(const int32_t *logits, int32_t *xq, int32_t *yq)
{
    uint32_t ix = 0u, iy = 0u, i;

    if (logits == 0) {
        if (xq) *xq = 0;
        if (yq) *yq = 0;
        return;
    }
    for (i = 1u; i < 48u; i++) {
        if (logits[2u + i] > logits[2u + ix]) ix = i;
    }
    for (i = 1u; i < 32u; i++) {
        if (logits[2u + 48u + i] > logits[2u + 48u + iy]) iy = i;
    }
    if (xq) *xq = (int32_t)(((2u * ix + 1u) * 256u) / (2u * 48u));
    if (yq) *yq = (int32_t)(((2u * iy + 1u) * 256u) / (2u * 32u));
}

#ifdef Z8_PROBE_HOST_TEST
/* Host-only alias kept for the legacy unit tests: the firmware uses the
 * general z8p_crop_roi_eye_to_full(rx0, ry0, 96, 64, ...) instead. */
void z8p_crop_eye_to_full(uint32_t x0, uint32_t y0, int32_t xq, int32_t yq,
                          uint32_t *ex, uint32_t *ey)
{
    uint64_t fx_q8, fy_q8;

    /* Exact integer back-projection from the 96x64 crop origin.  The Q8 eye
     * coordinate is 256 units per crop pixel, i.e. 96 units on the X axis
     * and 64 on the Y axis per 1024/680-scale pixel. */
    fx_q8 = (uint64_t)x0 * 256ull + (uint64_t)(uint32_t)xq * 96ull;
    fy_q8 = (uint64_t)y0 * 256ull + (uint64_t)(uint32_t)yq * 64ull;
    if (ex) *ex = (uint32_t)((fx_q8 * 8280ull + 131072ull) /
                             (1024ull * 256ull));
    if (ey) *ey = (uint32_t)((fy_q8 * 5520ull + 87040ull) /
                             (680ull * 256ull));
}
#endif /* Z8_PROBE_HOST_TEST */

/* ------------------------------------------------------------------ */
/* Integer BT.601 NV12 -> RGB888                                      */
/* ------------------------------------------------------------------ */
static uint8_t clamp8(int v)
{
    if (v < 0) return 0u;
    if (v > 255) return 255u;
    return (uint8_t)v;
}

void z8p_crop_nv12_to_rgb(const uint8_t *y, const uint8_t *uv,
                          uint8_t *rgb, uint32_t w, uint32_t h,
                          uint32_t y_stride, uint32_t uv_stride)
{
    uint32_t r, c;
    for (r = 0u; r < h; r++) {
        const uint8_t *yr = y + (uint64_t)r * y_stride;
        const uint8_t *ur = uv + (uint64_t)(r / 2u) * uv_stride;
        uint8_t *orow = rgb + (uint64_t)r * w * 3ull;
        for (c = 0u; c < w; c++) {
            int yy = (int)yr[c] - 16;
            int uu = (int)ur[(c & ~1u)] - 128;
            int vv = (int)ur[(c & ~1u) + 1u] - 128;
            int rr, gg, bb;
            if (yy < 0) yy = 0;
            rr = (298 * yy + 409 * vv + 128) >> 8;
            gg = (298 * yy - 100 * uu - 208 * vv + 128) >> 8;
            bb = (298 * yy + 516 * uu + 128) >> 8;
            orow[c * 3u] = clamp8(rr);
            orow[c * 3u + 1u] = clamp8(gg);
            orow[c * 3u + 2u] = clamp8(bb);
        }
    }
}

int z8p_crop_nv12_roi_rgb(const uint8_t *yp, const uint8_t *uv, uint32_t stride,
                          uint32_t src_w, uint32_t src_h,
                          uint32_t x, uint32_t y, uint32_t rw, uint32_t rh,
                          uint8_t *out_rgb, uint32_t ow, uint32_t oh)
{
    uint32_t dx, dy, cw, ch;

    if (yp == 0 || uv == 0 || out_rgb == 0) return -1;
    if (stride < src_w || src_w < 2u || src_h < 2u) return -1;
    if (ow == 0u || oh == 0u || rw < 2u || rh < 2u) return -1;
    if (x >= src_w || y >= src_h) return -1;
    if (x + rw > src_w) rw = src_w - x;
    if (y + rh > src_h) rh = src_h - y;
    if (rw < 2u || rh < 2u) return -1;
    cw = rw / 2u;
    ch = rh / 2u;
    if (cw == 0u) cw = 1u;
    if (ch == 0u) ch = 1u;

    for (dy = 0u; dy < oh; dy++) {
        uint64_t qy = ((uint64_t)(2u * dy + 1u) * rh * 1024ull) /
                      (2ull * oh) - 512ull;
        uint64_t qyc;
        uint32_t j0, j1, fy;
        uint8_t *orow = out_rgb + (uint64_t)dy * ow * 3ull;
        if (qy > (uint64_t)(rh - 1u) << 10) qy = (uint64_t)(rh - 1u) << 10;
        j0 = (uint32_t)(qy >> 10);
        fy = (uint32_t)(qy & 1023u);
        j1 = (j0 + 1u < rh) ? j0 + 1u : j0;
        qyc = ((uint64_t)(2u * dy + 1u) * ch * 1024ull) /
              (2ull * oh) - 512ull;
        if (qyc > (uint64_t)(ch - 1u) << 10) qyc = (uint64_t)(ch - 1u) << 10;
        for (dx = 0u; dx < ow; dx++) {
            uint64_t qx = ((uint64_t)(2u * dx + 1u) * rw * 1024ull) /
                          (2ull * ow) - 512ull;
            uint32_t i0, i1, fx;
            uint32_t v00, v01, v10, v11, top, bot, yv, uu, vv;
            const uint8_t *r0, *r1;
            int yy, ub, vb, rr, gg, bb;

            if (qx > (uint64_t)(rw - 1u) << 10) qx = (uint64_t)(rw - 1u) << 10;
            i0 = (uint32_t)(qx >> 10);
            fx = (uint32_t)(qx & 1023u);
            i1 = (i0 + 1u < rw) ? i0 + 1u : i0;
            r0 = yp + (uint64_t)(y + j0) * stride + x;
            r1 = yp + (uint64_t)(y + j1) * stride + x;
            v00 = r0[i0]; v10 = r0[i1]; v01 = r1[i0]; v11 = r1[i1];
            top = (v00 * (1024u - fx) + v10 * fx + 512u) >> 10;
            bot = (v01 * (1024u - fx) + v11 * fx + 512u) >> 10;
            yv = (top * (1024u - fy) + bot * fy + 512u) >> 10;

            {
                uint32_t jc0 = (uint32_t)(qyc >> 10);
                uint32_t jc1 = (jc0 + 1u < ch) ? jc0 + 1u : jc0;
                uint32_t fyc = (uint32_t)(qyc & 1023u);
                uint32_t qxc2 = ((uint64_t)(2u * dx + 1u) * cw * 1024ull) /
                                (2ull * ow) - 512ull;
                uint32_t ic0, ic1, fxc, c00, c01, c10, c11, ctop, cbot;
                if (qxc2 > (uint64_t)(cw - 1u) << 10) {
                    qxc2 = (uint32_t)((uint64_t)(cw - 1u) << 10);
                }
                ic0 = qxc2 >> 10;
                fxc = qxc2 & 1023u;
                ic1 = (ic0 + 1u < cw) ? ic0 + 1u : ic0;
                {
                    const uint8_t *u0 = uv + (uint64_t)(y / 2u + jc0) * stride +
                                        (x / 2u) * 2u;
                    const uint8_t *u1 = uv + (uint64_t)(y / 2u + jc1) * stride +
                                        (x / 2u) * 2u;
                    c00 = u0[ic0 * 2u]; c10 = u0[ic1 * 2u];
                    c01 = u1[ic0 * 2u]; c11 = u1[ic1 * 2u];
                    ctop = (c00 * (1024u - fxc) + c10 * fxc + 512u) >> 10;
                    cbot = (c01 * (1024u - fxc) + c11 * fxc + 512u) >> 10;
                    uu = (ctop * (1024u - fyc) + cbot * fyc + 512u) >> 10;
                    c00 = u0[ic0 * 2u + 1u]; c10 = u0[ic1 * 2u + 1u];
                    c01 = u1[ic0 * 2u + 1u]; c11 = u1[ic1 * 2u + 1u];
                    ctop = (c00 * (1024u - fxc) + c10 * fxc + 512u) >> 10;
                    cbot = (c01 * (1024u - fxc) + c11 * fxc + 512u) >> 10;
                    vv = (ctop * (1024u - fyc) + cbot * fyc + 512u) >> 10;
                }
            }
            yy = (int)yv - 16;
            ub = (int)uu - 128;
            vb = (int)vv - 128;
            if (yy < 0) yy = 0;
            rr = (298 * yy + 409 * vb + 128) >> 8;
            gg = (298 * yy - 100 * ub - 208 * vb + 128) >> 8;
            bb = (298 * yy + 516 * ub + 128) >> 8;
            orow[3u * dx] = clamp8(rr);
            orow[3u * dx + 1u] = clamp8(gg);
            orow[3u * dx + 2u] = clamp8(bb);
        }
    }
    return 0;
}

/* ------------------------------------------------------------------ */
/* Stage 6F-b4 VetoNet-64 box-scaled 2.0x ROI -> 64x64 RGB888          */
/* ------------------------------------------------------------------ */
/*
 * Geometry (exactly the s6f_common.py Box-Scaled 2.0x rule):
 *
 *   px = (cx * 1024 + 4140) / 8280        py = (cy * 680 + 2760) / 5520
 *   pw = (w  * 1024 + 4140) / 8280        ph = (h  * 680 + 2760) / 5520
 *   side = clamp(2 * max(pw, ph), 24, 680)          (always even)
 *   x0 = px - side/2, y0 = py - side/2              (clamped, even aligned)
 *
 * All inputs are the centre-origin full-res (8280x5520) P3/P0 box fields;
 * no w/2 or h/2 is added.  The square ROI is clamped into the 1024x680
 * preview and aligned down to an even origin so the NV12 chroma plane is
 * sampled exactly at x0/2 / y0/2.
 *
 * Sampling is pure-integer Q10 bilinear (pixel-centre convention):
 *   q = ((2*dx + 1) * side * 1024) / 128 - 512
 *   i0 = q >> 10, frac = q & 1023, i1 = min(i0 + 1, side - 1)
 * Chroma uses the same q with a half-resolution (side/2) plane, which is
 * exactly the s6f_common geometry (side/2 -> 32 samples, 2 luma px each).
 *
 * Conversion is the exact BT.601 studio-swing integer formula used by
 * z8p_crop_nv12_to_rgb.  Zero floating point, zero NEON, no inference.
 */
int z8p_veto_geom_64(uint16_t cx, uint16_t cy, uint16_t box_w, uint16_t box_h,
                     uint32_t *px, uint32_t *py, uint32_t *x0, uint32_t *y0,
                     uint32_t *side)
{
    uint32_t p_x, p_y, p_w, p_h, s;
    int32_t x, y, max_x, max_y;

    if (box_w == 0u || box_h == 0u) return 0;
    p_x = ((uint32_t)cx * 1024u + 4140u) / 8280u;
    p_y = ((uint32_t)cy * 680u + 2760u) / 5520u;
    p_w = ((uint32_t)box_w * 1024u + 4140u) / 8280u;
    p_h = ((uint32_t)box_h * 680u + 2760u) / 5520u;
    s = 2u * (p_w > p_h ? p_w : p_h);
    if (s < Z8P_VETO_MIN_SIDE) s = Z8P_VETO_MIN_SIDE;
    if (s > Z8P_VETO_MAX_SIDE) s = Z8P_VETO_MAX_SIDE;

    x = (int32_t)p_x - (int32_t)(s / 2u);
    y = (int32_t)p_y - (int32_t)(s / 2u);
    max_x = (int32_t)(1024u - s);
    max_y = (int32_t)(680u - s);
    if (x < 0) x = 0;
    else if (x > max_x) x = max_x;
    if (y < 0) y = 0;
    else if (y > max_y) y = max_y;
    x &= ~1;
    y &= ~1;

    if (px) *px = p_x;
    if (py) *py = p_y;
    if (x0) *x0 = (uint32_t)x;
    if (y0) *y0 = (uint32_t)y;
    if (side) *side = s;
    return 1;
}

/* Q10 source coordinate of destination sample d (0..63) in a `side` window. */
static int32_t veto_q10(uint32_t d, uint32_t side)
{
    return (int32_t)(((uint64_t)(2u * d + 1u) * (uint64_t)side * 1024ull) /
                     128ull) - 512;
}

static uint32_t veto_clampi(int32_t v, int32_t hi)
{
    if (v < 0) return 0u;
    if (v > hi) return (uint32_t)hi;
    return (uint32_t)v;
}

/* Bilinear sample of one 8-bit plane at Q10 (qx,qy) inside side x side. */
static uint32_t veto_bilin1(const uint8_t *p, uint32_t stride, uint32_t xstep,
                            uint32_t x0, uint32_t y0, uint32_t side,
                            uint32_t qx, uint32_t qy)
{
    uint32_t i0, j0, i1, j1, fx, fy, top, bot, v00, v01, v10, v11;
    const uint8_t *r0, *r1;

    i0 = qx >> 10;
    j0 = qy >> 10;
    fx = qx & 1023u;
    fy = qy & 1023u;
    i1 = (i0 + 1u < side) ? i0 + 1u : i0;
    j1 = (j0 + 1u < side) ? j0 + 1u : j0;
    r0 = p + (uint64_t)(y0 + j0) * stride + (uint64_t)x0 * xstep;
    r1 = p + (uint64_t)(y0 + j1) * stride + (uint64_t)x0 * xstep;
    v00 = r0[(uint64_t)i0 * xstep];
    v10 = r0[(uint64_t)i1 * xstep];
    v01 = r1[(uint64_t)i0 * xstep];
    v11 = r1[(uint64_t)i1 * xstep];
    top = (v00 * (1024u - fx) + v10 * fx + 512u) >> 10;
    bot = (v01 * (1024u - fx) + v11 * fx + 512u) >> 10;
    return (top * (1024u - fy) + bot * fy + 512u) >> 10;
}

/* Invalidate [va, va+len) through z8p_clean_invalidate in <= 0x80000 chunks.
 * The stock 0x40D2B9C8 helper documents a 0x88000 maximum span; a 680-row
 * preview ROI is 0xAA000 bytes, so it must be split. */
static void veto_invalidate(uint64_t va, uint64_t len)
{
    while (len > 0x80000ull) {
        z8p_clean_invalidate((const void *)(uintptr_t)va, 0x80000u);
        va += 0x80000ull;
        len -= 0x80000ull;
    }
    if (len != 0ull) {
        z8p_clean_invalidate((const void *)(uintptr_t)va, (uint32_t)len);
    }
}

int z8p_veto_crop_64(const uint8_t *y_plane, const uint8_t *uv_plane,
                     uint32_t src_w, uint32_t src_h, uint32_t stride,
                     uint16_t cx, uint16_t cy, uint16_t box_w, uint16_t box_h,
                     uint8_t *out_rgb64)
{
    uint32_t px, py, x0, y0, side, cside, y1;
    uint32_t uvrows, dy, dx;
    uint8_t urow[Z8P_VETO_OUT_W / 2u];
    uint8_t vrow[Z8P_VETO_OUT_W / 2u];
    int32_t qx_cache[Z8P_VETO_OUT_W];

    if (y_plane == 0 || uv_plane == 0 || out_rgb64 == 0) return -1;
    if (src_w < 1024u || src_h < 680u) return -1;
    if (stride < src_w) return -1;
    if (!z8p_veto_geom_64(cx, cy, box_w, box_h, &px, &py, &x0, &y0, &side)) {
        return -1;
    }
    (void)px;
    (void)py;
    if (x0 + side > src_w || y0 + side > src_h) return -1;
    cside = side / 2u;
    y1 = y0 + side;

    /* Exact row spans, invalidated before any read. */
    veto_invalidate((uint64_t)(uintptr_t)y_plane + (uint64_t)y0 * stride,
                    (uint64_t)(y1 - y0) * stride);
    uvrows = (y1 + 1u) / 2u - y0 / 2u;
    veto_invalidate((uint64_t)(uintptr_t)uv_plane + (uint64_t)(y0 / 2u) * stride,
                    (uint64_t)uvrows * stride);

    for (dx = 0u; dx < Z8P_VETO_OUT_W; dx++) {
        qx_cache[dx] = veto_q10(dx, side);
    }

    for (dy = 0u; dy < Z8P_VETO_OUT_H; dy++) {
        uint32_t qy = (uint32_t)veto_clampi(veto_q10(dy, side),
                                            (int32_t)((side - 1u) << 10));
        uint32_t qyc = (uint32_t)veto_clampi(veto_q10(dy / 2u, side),
                                             (int32_t)((cside - 1u) << 10));
        uint8_t *orow = out_rgb64 + (uint64_t)dy * Z8P_VETO_OUT_W * 3ull;

        for (dx = 0u; dx < Z8P_VETO_OUT_W / 2u; dx++) {
            uint32_t qxc = (uint32_t)veto_clampi(veto_q10(dx, side),
                                                 (int32_t)((cside - 1u) << 10));
            urow[dx] = (uint8_t)veto_bilin1(uv_plane, stride, 2u, x0 / 2u,
                                            y0 / 2u, cside, qxc, qyc);
            vrow[dx] = (uint8_t)veto_bilin1(uv_plane + 1u, stride, 2u, x0 / 2u,
                                            y0 / 2u, cside, qxc, qyc);
        }

        for (dx = 0u; dx < Z8P_VETO_OUT_W; dx++) {
            uint32_t qx = (uint32_t)veto_clampi(qx_cache[dx],
                                                (int32_t)((side - 1u) << 10));
            uint32_t yv = veto_bilin1(y_plane, stride, 1u, x0, y0, side,
                                      qx, qy);
            uint32_t uu = urow[dx / 2u];
            uint32_t vv = vrow[dx / 2u];
            int yy = (int)yv - 16;
            int ub = (int)uu - 128;
            int vb = (int)vv - 128;
            int rr, gg, bb;
            if (yy < 0) yy = 0;
            rr = (298 * yy + 409 * vb + 128) >> 8;
            gg = (298 * yy - 100 * ub - 208 * vb + 128) >> 8;
            bb = (298 * yy + 516 * ub + 128) >> 8;
            orow[dx * 3u] = clamp8(rr);
            orow[dx * 3u + 1u] = clamp8(gg);
            orow[dx * 3u + 2u] = clamp8(bb);
        }
    }
    return 0;
}

/* ------------------------------------------------------------------ */
/* Container builder                                                  */
/* ------------------------------------------------------------------ */
/* Stage L2-P1: the legacy 28.5 KiB Z8BR_CR*.BIN container writer is compiled
 * out of the firmware (Z8P_ENABLE_CROP_DUMPS == 0).  The live AF path only
 * needs the chain resolver/cropper/NEON helpers above; the host suite and the
 * bare-metal Part B harness still compile this block (Z8_PROBE_HOST_TEST). */
#if Z8P_ENABLE_CROP_DUMPS || defined(Z8_PROBE_HOST_TEST)
uint32_t z8p_crop_prepare(uint8_t *out, uint32_t cap, const z8p_chain_t *ch,
                          const uint8_t *result, uint32_t result_bytes,
                          const uint8_t *y_src, const uint8_t *uv_src,
                          z8p_crop_meta_t *m)
{
    uint32_t status = Z8P_CROP_OK, kind = 2u;
    uint32_t bx = 0u, by = 0u, bw = 0u, bh = 0u, bs = 0u;
    uint32_t px = 0u, py = 0u, x0 = 0u, y0 = 0u;
    uint32_t i;

    if (out == 0 || m == 0 || cap < Z8P_CROP_TOTAL) {
        if (m) m->status = Z8P_CROP_ERR_CAP;
        return 0u;
    }
    czero(out, Z8P_CROP_HEADER);
    ccopy(out + Z8C_MAGIC, Z8P_CROP_MAGIC, 8u);
    s32(out + Z8C_VERSION, Z8P_CROP_VERSION);
    s32(out + Z8C_HEADER, Z8P_CROP_HEADER);
    s32(out + Z8C_TOTAL, Z8P_CROP_TOTAL);
    s32(out + Z8C_CROP_NO, m->crop_no);
    s64(out + Z8C_CNTFRQ, m->cntfrq);
    s64(out + Z8C_CROP_CV, m->crop_cv);

    if (ch != 0) {
        s32(out + Z8C_CHAIN_IDX, ch->idx);
        s32(out + Z8C_CHAIN_CH, ch->ch);
        s32(out + Z8C_CHAIN_ROW, ch->row);
        s32(out + Z8C_CHAIN_FLAGS, ch->flags);
        s32(out + Z8C_CHAIN_STATUS, ch->status);
        s64(out + Z8C_CTX_BASE, ch->ctx_base);
        s64(out + Z8C_JOB_PTR, ch->job_ptr);
        s64(out + Z8C_Y_ARRAY, ch->y_array);
        s64(out + Z8C_UV_ARRAY, ch->uv_array);
        s64(out + Z8C_Y_VA, ch->y_va);
        s64(out + Z8C_UV_VA, ch->uv_va);
        for (i = 0u; i < 4u; i++) {
            s64(out + Z8C_Y_RAW + i * 8u, ch->y_raw[i]);
            s64(out + Z8C_UV_RAW + i * 8u, ch->uv_raw[i]);
        }
        for (i = 0u; i < 16u; i++) s64(out + Z8C_RAW_CHAIN + i * 8u, ch->raw[i]);
        s32(out + Z8C_SRC_W, ch->src_w);
        s32(out + Z8C_SRC_H, ch->src_h);
        s32(out + Z8C_SRC_STRIDE, ch->src_stride);
        s32(out + Z8C_SRC_FORMAT, Z8P_CROP_FMT_NV12);
        m->flags = ch->flags & (Z8P_CROP_FLAG_ALIAS | Z8P_CROP_FLAG_STABLE);
        if (ch->status != Z8P_CHAIN_OK) status = Z8P_CROP_ERR_CHAIN;
    } else {
        s32(out + Z8C_SRC_W, Z8P_CROP_SRC_W);
        s32(out + Z8C_SRC_H, Z8P_CROP_SRC_H);
        s32(out + Z8C_SRC_STRIDE, Z8P_CROP_SRC_STRIDE);
        s32(out + Z8C_SRC_FORMAT, Z8P_CROP_FMT_NV12);
        status = Z8P_CROP_ERR_CHAIN;
    }

    if (z8p_crop_box(result, result_bytes, &kind, &bx, &by, &bw, &bh, &bs)) {
        uint32_t src_w = (ch != 0) ? ch->src_w : Z8P_CROP_SRC_W;
        uint32_t src_h = (ch != 0) ? ch->src_h : Z8P_CROP_SRC_H;
        m->result_seq = c32(result + 0x04u);
        m->result_mode = c32(result + 0x00u);
        m->box_kind = kind;
        m->box_x = bx; m->box_y = by;
        m->box_w = bw; m->box_h = bh; m->box_score = bs;
        if (!z8p_crop_geom(src_w, src_h, bx, by, bw, bh, &px, &py, &x0, &y0)) {
            if (status == Z8P_CROP_OK) status = Z8P_CROP_ERR_CROP_BOUNDS;
        } else if (x0 + Z8P_CROP_W > src_w || y0 + Z8P_CROP_H > src_h) {
            if (status == Z8P_CROP_OK) status = Z8P_CROP_ERR_CROP_BOUNDS;
        }
    } else {
        if (status == Z8P_CROP_OK) status = Z8P_CROP_ERR_NO_BOX;
    }

    if (status != Z8P_CROP_OK || y_src == 0 || uv_src == 0) {
        if (status == Z8P_CROP_OK) status = Z8P_CROP_ERR_CROP_BOUNDS;
        m->flags |= Z8P_CROP_FLAG_ZERO_PIXELS;
        czero(out + Z8P_CROP_Y_OFF, Z8P_CROP_Y_BYTES + Z8P_CROP_UV_BYTES +
              Z8P_CROP_RGB_BYTES);
        px = py = x0 = y0 = 0u;
        m->status = status;
        s32(out + Z8C_STATUS, status);
        s32(out + Z8C_FLAGS, m->flags);
        s32(out + Z8C_CROP_W, Z8P_CROP_W);
        s32(out + Z8C_CROP_H, Z8P_CROP_H);
        s32(out + Z8C_Y_BYTES, Z8P_CROP_Y_BYTES);
        s32(out + Z8C_UV_BYTES, Z8P_CROP_UV_BYTES);
        s32(out + Z8C_RGB_BYTES, Z8P_CROP_RGB_BYTES);
        s32(out + Z8C_Y_CRC, z8p_crc32(out + Z8P_CROP_Y_OFF, Z8P_CROP_Y_BYTES));
        s32(out + Z8C_UV_CRC, z8p_crc32(out + Z8P_CROP_UV_OFF, Z8P_CROP_UV_BYTES));
        s32(out + Z8C_RGB_CRC, z8p_crc32(out + Z8P_CROP_RGB_OFF, Z8P_CROP_RGB_BYTES));
        return Z8P_CROP_TOTAL;
    }

    /* Copy the exact 96x64 Y and 48x32 UV rectangles (row stride preserved). */
    for (i = 0u; i < Z8P_CROP_H; i++) {
        ccopy(out + Z8P_CROP_Y_OFF + i * Z8P_CROP_W,
              y_src + (uint64_t)i * ch->src_stride, Z8P_CROP_W);
    }
    for (i = 0u; i < Z8P_CROP_H / 2u; i++) {
        ccopy(out + Z8P_CROP_UV_OFF + i * Z8P_CROP_W,
              uv_src + (uint64_t)i * ch->src_stride, Z8P_CROP_W);
    }
    z8p_crop_nv12_to_rgb(out + Z8P_CROP_Y_OFF, out + Z8P_CROP_UV_OFF,
                         out + Z8P_CROP_RGB_OFF, Z8P_CROP_W, Z8P_CROP_H,
                         Z8P_CROP_W, Z8P_CROP_W);

    m->status = Z8P_CROP_OK;
    m->px = px; m->py = py; m->x0 = x0; m->y0 = y0;
    s32(out + Z8C_STATUS, m->status);
    s32(out + Z8C_FLAGS, m->flags);
    s32(out + Z8C_BOX_KIND, m->box_kind);
    s16(out + Z8C_BOX_X, m->box_x);
    s16(out + Z8C_BOX_Y, m->box_y);
    s16(out + Z8C_BOX_W, m->box_w);
    s16(out + Z8C_BOX_H, m->box_h);
    s16(out + Z8C_BOX_SCORE, m->box_score);
    s16(out + Z8C_FULL_W, Z8P_CROP_FULL_W);
    s16(out + Z8C_FULL_H, Z8P_CROP_FULL_H);
    s32(out + Z8C_PX, px);
    s32(out + Z8C_PY, py);
    s32(out + Z8C_X0, x0);
    s32(out + Z8C_Y0, y0);
    s32(out + Z8C_CROP_W, Z8P_CROP_W);
    s32(out + Z8C_CROP_H, Z8P_CROP_H);
    s32(out + Z8C_Y_BYTES, Z8P_CROP_Y_BYTES);
    s32(out + Z8C_UV_BYTES, Z8P_CROP_UV_BYTES);
    s32(out + Z8C_RGB_BYTES, Z8P_CROP_RGB_BYTES);
    s32(out + Z8C_Y_CRC, z8p_crc32(out + Z8P_CROP_Y_OFF, Z8P_CROP_Y_BYTES));
    s32(out + Z8C_UV_CRC, z8p_crc32(out + Z8P_CROP_UV_OFF, Z8P_CROP_UV_BYTES));
    s32(out + Z8C_RGB_CRC, z8p_crc32(out + Z8P_CROP_RGB_OFF, Z8P_CROP_RGB_BYTES));
    return Z8P_CROP_TOTAL;
}

uint32_t z8p_crop_finalize(uint8_t *out, uint32_t cap, z8p_crop_meta_t *m)
{
    uint32_t i, total, crc;
    int32_t xq, yq;
    uint32_t ex = 0u, ey = 0u;

    if (out == 0 || m == 0 || cap < Z8P_CROP_TOTAL) {
        if (m) m->status = Z8P_CROP_ERR_CAP;
        return 0u;
    }
    z8p_crop_eye_q8(m->logits, &xq, &yq);
    /* The legacy 96x64 crop is the rw=96, rh=64 special case. */
    z8p_crop_roi_eye_to_full(m->x0, m->y0, Z8P_CROP_W, Z8P_CROP_H,
                             xq, yq, &ex, &ey);

    s32(out + Z8C_STATUS, m->status);
    s32(out + Z8C_FLAGS, m->flags);
    s64(out + Z8C_INFER_TICKS, m->infer_ticks);
    s32(out + Z8C_INFER_US, m->infer_us);
    s32(out + Z8C_INFER_RC, m->infer_rc);
    s32(out + Z8C_RESULT_SEQ, m->result_seq);
    s32(out + Z8C_RESULT_MODE, m->result_mode);
    s32(out + Z8C_BIRD_LOGIT, (uint32_t)m->logits[0]);
    s32(out + Z8C_VIS_LOGIT, (uint32_t)m->logits[1]);
    s32(out + Z8C_EYE_X_Q8, (uint32_t)xq);
    s32(out + Z8C_EYE_Y_Q8, (uint32_t)yq);
    s32(out + Z8C_EYE_X_FULL, ex);
    s32(out + Z8C_EYE_Y_FULL, ey);
    s32(out + Z8C_HEAD_CX_FULL, (m->px * Z8P_CROP_FULL_W + 512u) / 1024u);
    s32(out + Z8C_HEAD_CY_FULL, (m->py * Z8P_CROP_FULL_H + 340u) / 680u);
    s32(out + Z8C_BOX_X_FULL, m->box_x);
    s32(out + Z8C_BOX_Y_FULL, m->box_y);
    for (i = 0u; i < 82u; i++) s32(out + Z8C_LOGITS + i * 4u, (uint32_t)m->logits[i]);
    s32(out + Z8C_LOGITS_CRC, z8p_crc32(m->logits, 82u * 4u));
    czero(out + Z8C_RESERVED, Z8P_CROP_HEADER - Z8C_RESERVED);

    total = Z8P_CROP_TOTAL;
    s32(out + Z8C_TOTAL, total);
    crc = z8p_crc32(out, total - 4u);
    s32(out + Z8P_CROP_CRC_OFF, crc);
    return total;
}

/* ------------------------------------------------------------------ */
/* Firmware capture glue                                              */
/* ------------------------------------------------------------------ */
static int crop_write(uint32_t crop_no, const uint8_t *buf, uint32_t len)
{
#if !Z8P_CARD_LOGS_ENABLED
    /* Release: no Z8BR_CR*.BIN pixel dumps on the card. */
    (void)crop_no;
    (void)buf;
    (void)len;
    return 0;
#else
    char path[16];
    uint32_t i = 0u;

    path[i++] = 'A'; path[i++] = ':'; path[i++] = '\\';
    path[i++] = 'Z'; path[i++] = '8'; path[i++] = 'B'; path[i++] = 'R';
    path[i++] = '_'; path[i++] = 'C'; path[i++] = 'R';
    path[i++] = (char)('0' + crop_no);
    path[i++] = '.'; path[i++] = 'B'; path[i++] = 'I'; path[i++] = 'N';
    path[i] = '\0';
    if (z8p_card_write(path, buf, len)) return 1;
    path[0] = 'B';
    return z8p_card_write(path, buf, len);
#endif
}

int z8p_crop_capture(uint32_t crop_no)
{
    z8p_control_t *c = z8p_get_control();
    uint8_t *out = z8p_get_dma();
    uint8_t *scratch = z8p_get_scratch();
    z8p_chain_t chain;
    z8p_crop_meta_t meta;
    const uint8_t *box_snap;
    const uint8_t *ysrc = 0, *uvsrc = 0;
    uint32_t status = Z8P_CROP_OK, len;
    uint32_t kind = 2u, bx = 0u, by = 0u, bw = 0u, bh = 0u, bs = 0u;
    uint32_t px = 0u, py = 0u, x0 = 0u, y0 = 0u;
    int ok;

    if (c == 0 || out == 0 || scratch == 0) return 0;
    if (crop_no == 0u || crop_no > Z8P_CROP_MAX) return 0;
    c->crop_attempts++;

    /* Stage 5B-3a: take a private snapshot before touching the box or the
     * container.  cache/timer work and z8p_crop_prepare() can take long enough
     * for the hot result hook to latch a newer frame; parsing the live control
     * buffer in place could then tear a box/sequence pair across two frames.
     * The inference scratch later overwrites this snapshot only after prepare
     * has finished reading it. */
    ccopy(scratch, c->latest_box_result, Z8P_RESULT_BYTES);
    box_snap = scratch;

    czero(&meta, (uint32_t)sizeof(meta));
    meta.crop_no = crop_no;
    meta.cntfrq = c->cntfrq;
    meta.crop_cv = z8p_read_cv();

    czero(&chain, (uint32_t)sizeof(chain));
    if (!z8p_crop_box(box_snap, Z8P_RESULT_BYTES,
                      &kind, &bx, &by, &bw, &bh, &bs)) {
        status = Z8P_CROP_ERR_NO_BOX;
    } else if (!z8p_crop_geom(Z8P_CROP_SRC_W, Z8P_CROP_SRC_H,
                              bx, by, bw, bh, &px, &py, &x0, &y0)) {
        status = Z8P_CROP_ERR_CROP_BOUNDS;
    } else if (x0 + Z8P_CROP_W > Z8P_CROP_SRC_W ||
               y0 + Z8P_CROP_H > Z8P_CROP_SRC_H) {
        status = Z8P_CROP_ERR_CROP_BOUNDS;
    } else if (z8p_crop_chain_select(x0, y0, &chain,
                                     &c->af.tear_retries,
                                     &c->af.reject_tear) != 0) {
        status = (chain.status == Z8P_CHAIN_ERR_TEAR)
                     ? Z8P_CROP_ERR_TEAR : Z8P_CROP_ERR_CHAIN;
    } else {
        /* The selector's last invalidate+hash left the selected Y rows in a
         * coherent cache state.  Only UV still needs its one invalidate. */
        z8p_clean_invalidate((const void *)(uintptr_t)
                             (chain.uv_va + (uint64_t)(y0 / 2u) * chain.src_stride),
                             (Z8P_CROP_H / 2u) * chain.src_stride);
        ysrc = (const uint8_t *)(uintptr_t)
               (chain.y_va + (uint64_t)y0 * chain.src_stride + x0);
        uvsrc = (const uint8_t *)(uintptr_t)
                (chain.uv_va + (uint64_t)(y0 / 2u) * chain.src_stride + x0);
    }

    /* Stage 5B-3a: an empty/unlocked box is not a capture attempt at all.
     * Never write a card file and never burn one of the three crop slots. */
    if (status == Z8P_CROP_ERR_NO_BOX) {
        c->crop_status[crop_no - 1u] = status;
        c->crop_nobox_skips++;
        return 0;
    }
    /* A torn frame is a transient skip: no file, no crop slot, no inference. */
    if (status == Z8P_CROP_ERR_TEAR) {
        c->crop_status[crop_no - 1u] = status;
        c->crop_chain_status[crop_no - 1u] = chain.status;
        return 0;
    }

    meta.status = status;
    if (status == Z8P_CROP_OK) {
        meta.flags = chain.flags & (Z8P_CROP_FLAG_ALIAS | Z8P_CROP_FLAG_STABLE);
        meta.box_kind = kind; meta.box_x = bx; meta.box_y = by;
        meta.box_w = bw; meta.box_h = bh; meta.box_score = bs;
        meta.px = px; meta.py = py; meta.x0 = x0; meta.y0 = y0;
        meta.result_seq = c32(box_snap + 0x04u);
        meta.result_mode = c32(box_snap + 0x00u);
    }
    len = z8p_crop_prepare(out, 0x8000u, &chain, box_snap,
                           Z8P_RESULT_BYTES, ysrc, uvsrc, &meta);
    if (len == 0u) {
        c->crop_status[crop_no - 1u] = Z8P_CROP_ERR_CAP;
        c->crop_fail++;
        return 0;
    }

    if (meta.status == Z8P_CROP_OK) {
        uint32_t flags = ((c->sctlr_el1 & (1ull << 1)) != 0ull) ? 1u : 0u;
        uint64_t t0 = z8p_read_cv();
        int rc = z8ai_infer_guarded(z8_probe_slim_blob, Z8P_SLIM_BYTES,
                                    out + Z8P_CROP_RGB_OFF, meta.logits,
                                    scratch, Z8P_SCRATCH_BYTES, 0, flags);
        meta.infer_ticks = z8p_read_cv() - t0;
        meta.infer_rc = (uint32_t)rc;
        {
            uint64_t f = c->cntfrq ? c->cntfrq : 62500000ull;
            meta.infer_us = (uint32_t)((meta.infer_ticks * 1000000ull + f / 2u) / f);
        }
        if (rc != 0) {
            meta.status = Z8P_CROP_ERR_INFER;
            meta.flags |= Z8P_CROP_FLAG_ZERO_PIXELS;
        }
    }
    len = z8p_crop_finalize(out, 0x8000u, &meta);
    if (len == 0u) {
        c->crop_status[crop_no - 1u] = Z8P_CROP_ERR_CAP;
        c->crop_fail++;
        return 0;
    }

    if (meta.status == Z8P_CROP_OK) {
        /* Success burns a crop slot only after the card write actually
         * completes.  A failed write stays retryable. */
        ok = crop_write(crop_no, out, len);
        c->crop_status[crop_no - 1u] = ok ? Z8P_CROP_OK : Z8P_CROP_ERR_WRITE;
        c->crop_chain_status[crop_no - 1u] = chain.status;
        c->crop_idx[crop_no - 1u] = chain.idx;
        c->crop_ch[crop_no - 1u] = chain.ch;
        c->crop_row[crop_no - 1u] = chain.row;
        c->crop_seq[crop_no - 1u] = meta.result_seq;
        c->crop_y_va[crop_no - 1u] = chain.y_va;
        c->crop_uv_va[crop_no - 1u] = chain.uv_va;
        c->crop_ticks[crop_no - 1u] = meta.infer_ticks;
        c->crop_chain_crc[crop_no - 1u] = z8p_crc32(chain.raw, 16u * 8u);
        if (ok) {
            c->crops_done++;
            c->crop_ok++;
        } else {
            c->crop_fail++;
        }
        return ok;
    }

    /* Chain/geometry/inference diagnostics: at most ONE card file for the
     * whole run, and no crop slot is consumed, so a later real frame can still
     * produce CR1..CR3. */
    if (c->crop_diag_written == 0u) {
        c->crop_diag_written = 1u;
        (void)crop_write(crop_no, out, len);
    }
    c->crop_status[crop_no - 1u] = meta.status;
    c->crop_chain_status[crop_no - 1u] = chain.status;
    c->crop_idx[crop_no - 1u] = chain.idx;
    c->crop_ch[crop_no - 1u] = chain.ch;
    c->crop_row[crop_no - 1u] = chain.row;
    c->crop_seq[crop_no - 1u] = meta.result_seq;
    c->crop_y_va[crop_no - 1u] = chain.y_va;
    c->crop_uv_va[crop_no - 1u] = chain.uv_va;
    c->crop_ticks[crop_no - 1u] = meta.infer_ticks;
    c->crop_chain_crc[crop_no - 1u] = z8p_crc32(chain.raw, 16u * 8u);
    c->crop_fail++;
    return 0;
}

#endif /* Z8P_ENABLE_CROP_DUMPS || Z8_PROBE_HOST_TEST */

