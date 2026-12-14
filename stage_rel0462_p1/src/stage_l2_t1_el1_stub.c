/*
 * Stage L2-P1 Part B bare-metal EL1 harness.
 *
 * Runs the real mock-built probe at 0x40BA0000 on QEMU virt with the MMU on:
 *   1. real z8p_result_hook latches the known bird box;
 *   2. real z8p_af_slim_step executes the 2.52M Slim model on CPU1's entry;
 *   3. real z8p_af_veto_step executes VetoNet-64 twice on CPU2's entry;
 *   4. real z8p_l2_attach/poll/build/write capture a 3-snapshot
 *      Z8BR_L2AF.BIN from the mocked Layer-2 DDR window;
 *   5. real z8p_af_file_try proves AF6B Write #2 is gated on
 *      applied_frames >= 15 (or worker_runs >= 10) and a 5 s cooldown.
 *
 * The mock probe is compiled with -DZ8P_L2_MOCK_DDR and uses
 * mock_base = 0xA02900000 (identity mapping), so every L2 read goes through
 * the exact mock/bounds path exercised by the host ASan suite.
 */
#include <stddef.h>
#include <stdint.h>

#include "stage_l2p1_stub_dyn.h"

typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;
typedef int16_t s16;
typedef int32_t s32;

#define CONTROL_VA   0xA101D4000ull
#define DMA_VA       0xA101D8000ull
#define RESULT_VA    0xA101F8000ull
#define SCRATCH_VA   0xA101C0000ull
#define VETO_SCR_VA  0xA10200000ull
#define VETO_RGB_VA  0xA1020A000ull
#define L2_FILE_VA   0xA1020E000ull
#define L2_SAVE      0xA10214000ull
#define AF6B_SAVE    0xA1021A000ull
#define STATUS_SAVE  0xA1021D200ull
#define DONE_SAVE    0xA1021D600ull
#define PROGRESS_SAVE 0xA1021D608ull
#define OUT_VA       0xA1021E000ull

#define FRAME_A_Y    0xA10400000ull
#define FRAME_A_UV   0xA104AA000ull
#define FRAME_B_Y    0xA10600000ull
#define FRAME_B_UV   0xA106AA000ull

#define CTL_MAGIC            0u
#define CTL_VERSION          4u
#define CTL_CNTFRQ           136u
#define CTL_CURRENT_EL       144u
#define CTL_MIDR             1008u
#define CTL_SCTLR            1032u
#define CTL_LAST_BOX_CV      3128u
#define CTL_LATEST_BOX_CV    3136u
#define CTL_LATEST_BOX_VALID 3144u
#define CTL_LATEST_BOX_SEQ   3148u
#define CTL_LATEST_BOX_RESULT 3160u
#define CTL_AF               4968u
#define CTL_AF_FF            4968u
#define CTL_AF_STATS         5016u
#define CTL_AF_FILE_WRITES   5536u
#define CTL_AF_SLIM_CPU      5644u
#define CTL_AF_VETO_CPU      5645u
#define CTL_AF_VETO_ALIVE    5648u
#define CTL_LATEST_BOX_SEQLOCK 5664u
#define CTL_SLIM_SPAWNED     5668u
#define CTL_VETO_SCR_PTR     5768u
#define CTL_VETO_RGB_PTR     5776u
/* Stage L2-P1/L2-T1 state is appended at CTL_L2 in z8_probe.h.  The first
 * 164 bytes are unchanged from L2-P1; L2-T1 fields are appended after the
 * old struct (periodic_count=240, static_flags=244, table09_patched=252,
 * table09_writes=256). */
#define CTL_L2               5816u
#define L2S_COUNT            132u
#define L2S_WRITES           136u
#define L2S_PERIODIC         240u
#define L2S_STATIC_FLAGS     244u
#define L2S_T9_DONE          248u
#define L2S_T9_PATCHED       252u
#define L2S_T9_WRITES        256u
#define L2S_LAST_WRITE_OK    260u
#define T9_VA                0xA0291FF0Cull
#define L2_FILE_HEADER       0x798u
#define L2_FILE_SNAP         0x4A8u
#define L2_SNAP_TABLE_OFF    0x450u

#define AF_ST_FRAMES      0u
#define AF_ST_WORKER_RUNS 8u
#define AF_ST_WORKER_OK   12u
#define AF_ST_APPLIED     16u
#define AF_ST_REJECT_CONF 20u
#define AF_ST_REJECT_SHIFT 24u
#define AF_ST_REJECT_STALE 28u

#define RESULT_LEN 0x710u
#define AF6B_LEN  0x240u
#define Z8P_L2_FILE_BYTES (0x798u + 16u * 0x4A8u + 4u)
#define BOX_SEQ   0x777u
#define BOX_CX    4385u
#define BOX_CY    2605u
#define BOX_W     276u
#define BOX_H     258u

#define S_DONE                0u
#define S_SLIM_RC             1u
#define S_VETO_RC1            2u
#define S_VETO_RC2            3u
#define S_SMP_DIAG            4u
#define S_L2_COUNT            5u
#define S_L2_WRITES           6u
#define S_L2_LEN              7u
#define S_L2_CRC_OK           8u
#define S_L2_PTR_FLAGS        9u
#define S_L2_REASON0          10u
#define S_L2_REASON1          11u
#define S_L2_REASON2          12u
#define S_L2_D0MODE0          13u
#define S_L2_D2SCORE0         14u
#define S_L2_A_BOX0           15u
#define S_L2_A3_0             16u
#define S_L2_TABLE_X0         17u
#define S_L2_LENS0            18u
#define S_L2_WRITE_LEN        19u
#define S_AF6B_W1             20u
#define S_AF6B_W2_EARLY       21u
#define S_AF6B_W2             22u
#define S_AF6B_COUNT          23u
#define S_AF6B_APPLIED_W1     24u
#define S_AF6B_APPLIED_COOLDN 25u
#define S_AF6B_APPLIED_W2     26u
#define S_AF6B_APPLIED_COUNT  27u
#define S_AF6B_LEN            28u
#define S_AF6B_CRC_OK         29u
#define S_L2_PTR_NULL         30u
#define S_L2_PTR_OOB          31u
#define S_L2_PTR_UNALIGNED    32u
#define S_L2_PTR_VALID        33u
#define S_L2_TABLE_VALID      34u
#define S_L2_BIAS_VALID       35u
#define S_L2_SNAP1_REASON     36u
#define S_L2_SNAP2_REASON     37u
#define S_DIAG_ISACTIVE       38u
#define S_DIAG_LATEST_VALID   39u
#define S_DIAG_LATEST_SEQ     40u
#define S_DIAG_RUNS           41u
#define S_DIAG_REJ_SHIFT      42u
#define S_DIAG_REJ_TEAR       43u
#define S_DIAG_BOX_CLASS      44u
#define S_DIAG_BOX_W          45u
#define S_DIAG_ACT_CX         46u
#define S_DIAG_ACT_CY         47u
#define S_DIAG_ACT_W          48u
#define S_DIAG_ACT_H          49u
/* Stage L2-T1 additions. */
#define S_L2_T9_THR           50u
#define S_L2_T9_X1            51u
#define S_L2_T9_Y1            52u
#define S_L2_T9_W             53u
#define S_L2_T9_H             54u
#define S_L2_T9_X2            55u
#define S_L2_T9_Y2            56u
#define S_L2_STATIC_FLAGS     57u
#define S_L2_T9_WRITES        58u
#define S_L2_PERIODIC         59u
#define S_L2_WRITE_COUNT0     60u
#define S_L2_WRITE_COUNT1     61u
#define S_L2_WRITE_COUNT2     62u
#define S_L2_WRITE_COUNT3     63u
#define S_L2_WRITE_COUNT4     64u
#define S_L2_WRITE_LEN0       65u
#define S_L2_WRITE_LEN1       66u
#define S_L2_WRITE_LEN2       67u
#define S_L2_WRITE_LEN3       68u
#define S_L2_WRITE_LEN4       69u
#define S_L2_GUARD_REJECT_WR  70u
#define S_L2_GUARD_REJECT_FL  71u
#define S_L2_TRIG_COUNT       72u
#define S_L2_TRIG_REASONS     73u
#define S_L2_JITTER_COUNT     74u
#define S_L2_D2_PARK_COUNT    75u
#define S_L2_T9_SNAP_THR      76u
#define S_L2_T9_SNAP_X1       77u
#define S_L2_T9_HDR_THR       78u
#define S_L2_T9_HDR_X1        79u
#define S_DB_W20              80u
#define S_DB_NZCV             81u
#define S_DB_X13              82u
#define S_DB_SENTINEL         83u
#define S_DB_RC               84u
#define S_L2_SNAP_REASON0     85u
#define S_L2_SNAP_REASON1     86u
#define S_L2_SNAP_REASON2     87u
#define S_L2_SNAP_REASON3     88u
#define S_L2_GUARD_REJECT_THR 89u
#define S_L2_JITTER_REASON    90u
#define S_STATUS_WORDS        96u

static void zero_bytes(void *d, u32 n)
{
    u8 *p = (u8 *)d;
    while (n-- != 0u) *p++ = 0u;
}

static void copy_bytes(const void *s, void *d, u32 n)
{
    const u8 *a = (const u8 *)s;
    u8 *b = (u8 *)d;
    while (n-- != 0u) *b++ = *a++;
}

static u32 len_str(const char *s)
{
    u32 n = 0u;
    while (s[n] != 0) n++;
    return n;
}

static int str_has(const char *s, const char *needle)
{
    u32 i, j, n = len_str(s), m = len_str(needle);
    if (m == 0u || n < m) return 0;
    for (i = 0u; i + m <= n; i++) {
        for (j = 0u; j < m; j++) {
            if (s[i + j] != needle[j]) break;
        }
        if (j == m) return 1;
    }
    return 0;
}

static void put32m(u64 va, u32 v)
{
    *(volatile u32 *)(uintptr_t)va = v;
}

static void put64m(u64 va, u64 v)
{
    /* A/B are 4-byte aligned on real silicon; never issue an unaligned u64
     * store from the harness either. */
    put32m(va, (u32)v);
    put32m(va + 4u, (u32)(v >> 32));
}

static void put16m(u64 va, u16 v)
{
    *(volatile u16 *)(uintptr_t)va = v;
}

static void put8m(u64 va, u8 v)
{
    *(volatile u8 *)(uintptr_t)va = v;
}

static u32 get32m(u64 va)
{
    return *(volatile u32 *)(uintptr_t)va;
}

static u64 get64m(u64 va)
{
    return (u64)get32m(va) | ((u64)get32m(va + 4u) << 32);
}

static u16 get16m(u64 va)
{
    return *(volatile u16 *)(uintptr_t)va;
}

static u8 get8m(u64 va)
{
    return *(volatile u8 *)(uintptr_t)va;
}

static void dmb_ish(void)
{
    __asm__ volatile("dmb ish" ::: "memory");
}

static u64 rd_cntvct(void)
{
    u64 v;
    __asm__ volatile("mrs %0, cntvct_el0" : "=r"(v));
    return v;
}

static u64 rd_cntfrq(void)
{
    u64 v;
    __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(v));
    return v;
}

static u64 rd_sctlr(void)
{
    u64 v;
    __asm__ volatile("mrs %0, sctlr_el1" : "=r"(v));
    return v;
}

static u64 rd_midr(void)
{
    u64 v;
    __asm__ volatile("mrs %0, midr_el1" : "=r"(v));
    return v;
}

static u32 rd_currentel(void)
{
    u64 v;
    __asm__ volatile("mrs %0, CurrentEL" : "=r"(v));
    return (u32)((v >> 2) & 3u);
}

static void wait_ticks(u64 n)
{
    u64 t0 = rd_cntvct();
    while ((rd_cntvct() - t0) < n) {
        /* spin on the generic counter */
    }
}

/* ------------------------------------------------------------------ */
/* Stock API shims                                                     */
/* ------------------------------------------------------------------ */
static u32 g_is_l2;
static u32 g_is_af6b;
static u32 g_l2_write_len;
static u32 g_af6b_write_len;

__attribute__((noinline, used)) static int shim_create(const char *p, u32 attr)
{
    (void)attr;
    g_is_l2 = str_has(p, "L2AF") ? 1u : 0u;
    g_is_af6b = str_has(p, "AF6B") ? 1u : 0u;
    return 1;
}

__attribute__((noinline, used)) static int shim_write(int fd, const void *b,
                                                      u32 len, u32 *written)
{
    (void)fd;
    if (g_is_l2 != 0u) {
        u32 n = (len > (u32)Z8P_L2_FILE_BYTES) ? (u32)Z8P_L2_FILE_BYTES : len;
        copy_bytes(b, (void *)(uintptr_t)L2_SAVE, n);
        g_l2_write_len = len;
    }
    if (g_is_af6b != 0u) {
        u32 n = (len > AF6B_LEN) ? AF6B_LEN : len;
        copy_bytes(b, (void *)(uintptr_t)AF6B_SAVE, n);
        g_af6b_write_len = len;
    }
    if (written != 0) *written = len;
    return 0;
}

__attribute__((noinline, used)) static int shim_close(int fd)
{
    (void)fd;
    return 0;
}

__attribute__((noinline, used)) static int shim_remove(const char *p)
{
    (void)p;
    return 0;
}

__attribute__((noinline, used)) static void shim_clean(const void *b, u32 len)
{
    (void)b;
    (void)len;
}

__attribute__((noinline, used)) static void shim_sleep(u32 ms)
{
    (void)ms;
}

static void patch_branch(u32 site, const void *target)
{
    int64_t delta = (int64_t)(uintptr_t)target - (int64_t)site;
    u32 imm = ((u32)(delta >> 2)) & 0x03FFFFFFu;
    *(volatile u32 *)(uintptr_t)site = 0x14000000u | imm;
}

static void patch_apis(void)
{
    patch_branch(0x402DAD04u, (const void *)&shim_create);
    patch_branch(0x402DABB8u, (const void *)&shim_write);
    patch_branch(0x402DAAACu, (const void *)&shim_close);
    patch_branch(0x402DADA8u, (const void *)&shim_remove);
    patch_branch(0x40D2B8B8u, (const void *)&shim_clean);
    patch_branch(0x40D2B9C8u, (const void *)&shim_clean);
    patch_branch(0x40D2D654u, (const void *)&shim_sleep);
    __asm__ volatile("dsb sy\n\tic iallu\n\tdsb sy\n\tisb" ::: "memory");
}

/* ------------------------------------------------------------------ */
/* Fixtures                                                            */
/* ------------------------------------------------------------------ */
static void init_control(void)
{
    zero_bytes((void *)(uintptr_t)CONTROL_VA, 0x4000u);
    put32m(CONTROL_VA + CTL_MAGIC, 0x5A385035u);
    put32m(CONTROL_VA + CTL_VERSION, 3u);
    put64m(CONTROL_VA + CTL_CNTFRQ, rd_cntfrq());
    put64m(CONTROL_VA + CTL_SCTLR, rd_sctlr());
    put64m(CONTROL_VA + CTL_MIDR, rd_midr());
    put32m(CONTROL_VA + CTL_CURRENT_EL, rd_currentel());
}

static void init_result_score(u64 va, u32 mode, u32 cls0, u32 cx, u32 cy,
                              u32 w, u32 h, u32 score)
{
    u32 rec;
    zero_bytes((void *)(uintptr_t)va, RESULT_LEN);
    put32m(va + 0x00u, mode);
    put32m(va + 0x04u, BOX_SEQ);
    put32m(va + 0x08u, 0x00010101u);
    put32m(va + 0x0Cu, 0u);
    for (rec = 0u; rec < 4u; rec++) {
        u64 p = va + 0x10u + (u64)rec * 0x100u;
        put32m(p + 0x10u, (rec == 0u) ? 2u : 7u);
        put32m(p + 0x14u, (rec == 0u) ? cls0 : 1u);
        put32m(p + 0x18u, 1u);
        put32m(p + 0x1Cu, score);
        put16m(p + 0x60u, (u16)cx);
        put16m(p + 0x62u, (u16)cy);
        put16m(p + 0x64u, (u16)w);
        put16m(p + 0x66u, (u16)h);
        put16m(p + 0x68u, (u16)score);
        put16m(p + 0x6Au, 0u);
        put16m(p + 0xACu, 0x7FFFu);
    }
}

static void set_ctx_rows(u64 y, u64 uv)
{
    u32 i;
    for (i = 0u; i < 4u; i++) {
        put64m(0xA03B694D8ull + 0x168u + (u64)i * 8u, y);
        put64m(0xA03B694D8ull + 0x1E8u + (u64)i * 8u, uv);
    }
}

/* ------------------------------------------------------------------ */
/* Mock Layer-2 DDR                                                    */
/* ------------------------------------------------------------------ */
#define L2_BASE      0xA03800000ull
#define L2_A         (L2_BASE + 0x2A4u)
#define L2_B         (L2_BASE + 0x1404u)
#define L2_CTX       0xA037D9650ull
#define L2_REC       0xA037513B0ull
#define L2_STATE     0xA037F0000ull

static void make_l2_ddr(void)
{
    u32 i;

    /* Only the four mapped 2 MiB blocks are zeroed. */
    zero_bytes((void *)(uintptr_t)0xA02800000ull, 0x200000u);
    zero_bytes((void *)(uintptr_t)0xA03400000ull, 0x200000u);
    zero_bytes((void *)(uintptr_t)0xA03600000ull, 0x200000u);
    zero_bytes((void *)(uintptr_t)0xA03800000ull, 0x200000u);

    put64m(0xA03751398ull, L2_BASE);
    put64m(L2_CTX + 0xA8u, L2_A);
    put64m(L2_CTX + 0xB0u, L2_B);
    put64m(0xA034F7998ull, L2_CTX);

    /* D[0] */
    put32m(0xA03757080ull + 0x04u, 5u);
    put32m(0xA03757080ull + 0x18u, 0x1234u);
    put16m(0xA03757080ull + 0x26u, 1u);
    put16m(0xA03757080ull + 0x28u, 2u);
    put16m(0xA03757080ull + 0x2Au, 3u);
    put16m(0xA03757080ull + 0x2Cu, 4u);
    for (i = 0u; i < 5u; i++) {
        u64 r = 0xA03757080ull + 0x58u + (u64)i * 0x14u;
        put16m(r + 0u, (u16)(10u + i));
        put16m(r + 2u, (u16)(20u + i));
        put16m(r + 4u, (u16)(50u + i));
        put16m(r + 6u, (u16)(60u + i));
    }
    put16m(0xA03757080ull + 0x78u, 7u);
    put16m(0xA03757080ull + 0x7Au, 8u);
    put16m(0xA03757080ull + 0x80u, 70u);
    put16m(0xA03757080ull + 0x82u, 80u);
    put16m(0xA03757080ull + 0x8Cu, 9u);
    put16m(0xA03757080ull + 0x8Eu, 10u);
    put16m(0xA03757080ull + 0x94u, 90u);
    put16m(0xA03757080ull + 0x96u, 100u);

    /* D[2] */
    put32m(0xA03757280ull + 0x00u, 0x39Cu);
    put16m(0xA03757280ull + 0x0Cu, 100u);
    put16m(0xA03757280ull + 0x0Eu, 200u);
    put16m(0xA03757280ull + 0x10u, 50u);
    put16m(0xA03757280ull + 0x12u, 60u);
    put32m(0xA03757280ull + 0x14u, 0x3A9u);
    put8m(0xA03757280ull + 0x44u, 1u);
    put32m(0xA03757280ull + 0x4Cu, 0x15Bu);

    /* Block A */
    put16m(L2_A + 0x40u, 11u);
    put16m(L2_A + 0x42u, 12u);
    put16m(L2_A + 0x44u, 111u);
    put16m(L2_A + 0x46u, 112u);
    put16m(L2_A + 0x8Au, 21u);
    put16m(L2_A + 0x8Cu, 22u);
    put16m(L2_A + 0x8Eu, 121u);
    put16m(L2_A + 0x90u, 122u);
    put16m(L2_A + 0x92u, 7u);
    put16m(L2_A + 0x94u, 0xFFF8u);
    put16m(L2_A + 0xA6u, 3u);
    /* Exact Run #11 live AF-C deadband operands: 86 * 12 = 1032,
     * scaled by C6/C4 = 188/288 -> 673 (stock 86*16=1376 -> 898). */
    put16m(L2_A + 0xC4u, 288u);
    put16m(L2_A + 0xC6u, 188u);
    put16m(L2_A + 0xD0u, 86u);
    for (i = 0u; i < 0x16u; i++) {
        put16m(L2_A + 0x126u + (u64)i * 2u, (u16)(0x300u + i));
    }

    /* Block B */
    put32m(L2_B + 0x04u, 5u);
    put32m(L2_B + 0x08u, 0x12345678u);
    put64m(L2_B + 0x98u, 0xA0B0000000000098ull);
    put64m(L2_B + 0xA0u, 0xA0B00000000000A0ull);
    put64m(L2_B + 0xA8u, 0xA0B00000000000A8ull);

    /* AF record slot 0 (runtime table[09] selected, exact Run #11 word). */
    put16m(0xA037513ACull, 0u);
    put64m(L2_REC + 0x158u, 0xA0B0000000000158ull);
    put32m(L2_REC + 0x1F4u, 0x11111111u);
    put32m(L2_REC + 0x1FCu, 9u);
    put32m(L2_REC + 0x938u + 0x1FCu, 9u);
    put32m(L2_REC + 0x904u, 0x904u);
    put32m(L2_REC + 0x908u, 0x908u);
    put32m(L2_REC + 0x918u, 0x918u);

    /* CONTAF / a3 + direct lens/error sources.  +0x84 is the full Run #11
     * u32 0x01011401: a3 byte0=0x01, w20 byte1=0x14, mode bytes 0x01/0x01. */
    put64m(0xA037D3B10ull + 0x20u, L2_BASE);
    put64m(0xA037D3B10ull + 0x28u, L2_STATE);
    put64m(0xA037D3B10ull + 0x30u, L2_A);
    put32m(0xA037D3B10ull + 0x18u, 0xFFFFFECFu);   /* signed -305 focus error */
    put32m(0xA037D3B10ull + 0x6Cu, 1234u);         /* 120 Hz frame counter */
    put32m(0xA037D3B10ull + 0x70u, 0x70u);
    put32m(0xA037D3B10ull + 0x74u, 0x74u);
    put32m(0xA037D3B10ull + 0x78u, 0x78u);
    put32m(0xA037D3B10ull + 0x84u, 0x01011401u);
    put32m(L2_STATE + 0x14Cu, 0xCAFEu);
    put8m(L2_STATE + 0x3Au, 1u);
    put8m(L2_STATE + 0x3Bu, 2u);
    put16m(0xA037D963Cull, 0x1234u);
    put16m(0xA037D9640ull, 0x5678u);

    /* Runtime 0x38 table: first 32 + idx>=32 active entry. */
    for (i = 0u; i < 32u; i++) {
        u64 e = 0xA0291FD14ull + (u64)i * 0x38u;
        put32m(e + 0x00u, i + 1u);
        put32m(e + 0x04u, i + 2u);
        put32m(e + 0x18u, 0x40u + i);
        put32m(e + 0x20u, 0x80u + i);
        put32m(e + 0x2Cu, i + 3u);
        put32m(e + 0x30u, i + 4u);
    }
    /* Exact Run #11 table[09] signature (the strict 7-word guard). */
    {
        u64 e = 0xA0291FF0Cull;
        put32m(e + 0x18u, 4992u);
        put32m(e + 0x1Cu, 96u);
        put32m(e + 0x20u, 104u);
        put32m(e + 0x24u, 2756u);
        put32m(e + 0x28u, 1836u);
        put32m(e + 0x2Cu, 96u);
        put32m(e + 0x30u, 104u);
    }
    {
        u64 e = 0xA0291FD14ull + 40u * 0x38u;
        put32m(e + 0x00u, 0xA1u);
        put32m(e + 0x04u, 0xA2u);
        put32m(e + 0x2Cu, 0xA3u);
        put32m(e + 0x30u, 0xA4u);
    }
    for (i = 0u; i < 0x20u; i++) {
        put8m(0xA037D1DD0ull + i, (u8)(i == 0u ? 0x80u : i));
    }
    dmb_ish();
}

/* ------------------------------------------------------------------ */
/* Stage L2-T1 direct deadband execution                               */
/* ------------------------------------------------------------------ */
extern u32 run_deadband_trampoline_test(u64 fn, u32 w13_in, u32 nzcv_in,
                                        u32 *nzcv_out, u32 *w20_out,
                                        u32 *w13_out, u32 *sentinel_out);

static void patch_word(u64 va, u32 word)
{
    *(volatile u32 *)(uintptr_t)va = word;
}

static void flush_icache_all(void)
{
    __asm__ volatile("dsb sy\n\tic iallu\n\tdsb sy\n\tisb" ::: "memory");
}

static u32 t9_read(u32 off)
{
    return get32m(T9_VA + off);
}

static u32 l2s(u32 off)
{
    return get32m(CONTROL_VA + CTL_L2 + off);
}

/* ------------------------------------------------------------------ */
/* Main                                                                */
/* ------------------------------------------------------------------ */
__attribute__((used)) void c_main(void)
{
    u64 *st = (u64 *)(uintptr_t)STATUS_SAVE;
    u32 i;
    u32 slim_rc, veto_rc1, veto_rc2, diag;
    u32 l2_len, l2_count, l2_writes;
    u32 af6b_w1, af6b_w2e, af6b_w2, af6b_count;
    u32 applied_w1, applied_cdn, applied_w2, applied_count;

    zero_bytes(st, S_STATUS_WORDS * 8u);
    put64m(PROGRESS_SAVE, 1u);

    init_control();
    patch_apis();
    put64m(PROGRESS_SAVE, 2u);

    /* 1. Slim on CPU1 entry (real bird frame A). */
    set_ctx_rows(FRAME_A_Y, FRAME_A_UV);
    init_result_score(RESULT_VA, 2u, 1u, BOX_CX, BOX_CY, BOX_W, BOX_H, 923u);
    put64m(CONTROL_VA + CTL_LAST_BOX_CV, 0ull);
    put64m(CONTROL_VA + CTL_LATEST_BOX_CV, 0ull);
    ((void (*)(void *, void *))(uintptr_t)Z8P_RESULT_HOOK_VA)(
        (void *)(uintptr_t)RESULT_VA, 0);
    put32m(CONTROL_VA + CTL_LATEST_BOX_SEQLOCK, 0u);
    put32m(CONTROL_VA + CTL_AF_SLIM_CPU, 1u);
    put32m(CONTROL_VA + CTL_AF_VETO_CPU, 2u);
    put32m(CONTROL_VA + CTL_AF_VETO_ALIVE, 1u);
    put32m(CONTROL_VA + CTL_SLIM_SPAWNED, 1u);
    put64m(CONTROL_VA + CTL_VETO_SCR_PTR, VETO_SCR_VA);
    put64m(CONTROL_VA + CTL_VETO_RGB_PTR, VETO_RGB_VA);
    put32m(CONTROL_VA + CTL_AF + 664u, 2u);
    put32m(CONTROL_VA + CTL_AF + 668u, 1u);

    st[S_DIAG_LATEST_VALID] = get32m(CONTROL_VA + CTL_LATEST_BOX_VALID);
    st[S_DIAG_LATEST_SEQ] = get32m(CONTROL_VA + CTL_LATEST_BOX_SEQ);
    {
        u16 dcx = 0u, dcy = 0u, dw = 0u, dh = 0u;
        st[S_DIAG_ISACTIVE] =
            (u32)((int (*)(const u8 *, u16 *, u16 *, u16 *, u16 *, u32 *,
                           u32 *, u32 *, u32 *))(uintptr_t)Z8P_AF_IS_ACTIVE_VA)(
                (const u8 *)(uintptr_t)(CONTROL_VA + CTL_LATEST_BOX_RESULT),
                &dcx, &dcy, &dw, &dh, 0, 0, 0, 0);
        st[S_DIAG_ACT_CX] = dcx;
        st[S_DIAG_ACT_CY] = dcy;
        st[S_DIAG_ACT_W] = dw;
        st[S_DIAG_ACT_H] = dh;
    }
    st[S_DIAG_BOX_CLASS] = get32m(CONTROL_VA + CTL_LATEST_BOX_RESULT +
                                  0x10u + 0x14u);
    st[S_DIAG_BOX_W] = get16m(CONTROL_VA + CTL_LATEST_BOX_RESULT +
                              0x10u + 0x64u);

    slim_rc = (u32)((int (*)(void *))(uintptr_t)Z8P_AF_SLIM_STEP_VA)(
        (void *)(uintptr_t)CONTROL_VA);
    st[S_SLIM_RC] = slim_rc;
    st[S_DIAG_RUNS] = get32m(CONTROL_VA + CTL_AF_STATS + AF_ST_WORKER_RUNS);
    st[S_DIAG_REJ_SHIFT] = get32m(CONTROL_VA + CTL_AF_STATS + AF_ST_REJECT_SHIFT);
    st[S_DIAG_REJ_TEAR] = get32m(CONTROL_VA + CTL_AF_STATS + 36u);
    put64m(PROGRESS_SAVE, 3u);

    /* 2. VetoNet-64 on CPU2 entry (neutral frame B, two confirmations). */
    set_ctx_rows(FRAME_B_Y, FRAME_B_UV);
    put64m(CONTROL_VA + CTL_LAST_BOX_CV, 0ull);
    put64m(CONTROL_VA + CTL_LATEST_BOX_CV, 0ull);
    init_result_score(RESULT_VA, 2u, 1u, BOX_CX, BOX_CY, BOX_W, BOX_H, 923u);
    ((void (*)(void *, void *))(uintptr_t)Z8P_RESULT_HOOK_VA)(
        (void *)(uintptr_t)RESULT_VA, 0);
    put32m(CONTROL_VA + CTL_LATEST_BOX_SEQLOCK, 0u);
    put32m(CONTROL_VA + CTL_AF + 656u, 0u);
    put32m(CONTROL_VA + CTL_AF + 660u, 0u);
    put32m(CONTROL_VA + CTL_AF + 664u, 0u);
    put32m(CONTROL_VA + CTL_AF + 668u, 0u);
    put32m(CONTROL_VA + CTL_AF + 628u, 0u);
    veto_rc1 = (u32)((int (*)(void *))(uintptr_t)Z8P_AF_VETO_STEP_VA)(
        (void *)(uintptr_t)CONTROL_VA);
    veto_rc2 = (u32)((int (*)(void *))(uintptr_t)Z8P_AF_VETO_STEP_VA)(
        (void *)(uintptr_t)CONTROL_VA);
    st[S_VETO_RC1] = veto_rc1;
    st[S_VETO_RC2] = veto_rc2;
    diag = ((u32 (*)(const void *))(uintptr_t)Z8P_AF_SMP_DIAG_VA)(
        (const void *)(uintptr_t)CONTROL_VA);
    st[S_SMP_DIAG] = diag;
    put64m(PROGRESS_SAVE, 4u);

    /* 3. Stage L2-T1: execute the real linked deadband trampoline on ARM64
     * EL1.  The trampoline ends with "b 0x40DFBD70"; the harness temporarily
     * puts "ret" there so the branch returns after exactly three
     * instructions.  w13=86 -> w20=1032 and NZCV 0xA0000000 must survive. */
    {
        u32 original = get32m(0x40DFBD70u);
        u32 nzcv_out = 0u, w20_out = 0u, x13_out = 0u, sentinel = 0u, rc;
        patch_word(0x40DFBD70u, 0xD65F03C0u);      /* ret */
        flush_icache_all();
        rc = run_deadband_trampoline_test(Z8P_DEADBAND_TRAMPOLINE_VA, 86u,
                                          0xA0000000u, &nzcv_out, &w20_out,
                                          &x13_out, &sentinel);
        patch_word(0x40DFBD70u, original);
        flush_icache_all();
        st[S_DB_W20] = w20_out;
        st[S_DB_NZCV] = nzcv_out;
        st[S_DB_X13] = x13_out;
        st[S_DB_SENTINEL] = sentinel;
        st[S_DB_RC] = rc;
    }
    put64m(PROGRESS_SAVE, 5u);

    /* 4. table[09] guard rejection: one wrong word -> zero writes. */
    make_l2_ddr();
    put32m(T9_VA + 0x18u, 4991u);
    put64m(CONTROL_VA + CTL_CNTFRQ, 1000000ull);
    if (((int (*)(void *, void *, u32, u64))(uintptr_t)Z8P_L2_ATTACH_VA)(
            (void *)(uintptr_t)CONTROL_VA, (void *)(uintptr_t)L2_FILE_VA,
            (u32)Z8P_L2_FILE_BYTES, 0xA02900000ull) != 1) {
        st[S_L2_COUNT] = 0xFFFFFFFFu;
        goto l2_done;
    }
    (void)((int (*)(void *))(uintptr_t)Z8P_L2_POLL_VA)(
        (void *)(uintptr_t)CONTROL_VA);
    st[S_L2_GUARD_REJECT_WR] = l2s(L2S_T9_WRITES);
    st[S_L2_GUARD_REJECT_FL] = l2s(L2S_STATIC_FLAGS);
    st[S_L2_GUARD_REJECT_THR] = t9_read(0x18u);   /* must still be 4991 */

    /* 5. Exact table[09] signature: guarded 96->72 / 4992->3744 patch,
     * full-u32 a3 / table_idx / deadband triggers, and jitter exclusion. */
    make_l2_ddr();
    put32m(CONTROL_VA + CTL_AF_STATS + AF_ST_FRAMES, 1u);
    put32m(CONTROL_VA + CTL_AF_STATS + AF_ST_APPLIED, 3u);
    put64m(CONTROL_VA + CTL_CNTFRQ, 1000000ull);
    if (((int (*)(void *, void *, u32, u64))(uintptr_t)Z8P_L2_ATTACH_VA)(
            (void *)(uintptr_t)CONTROL_VA, (void *)(uintptr_t)L2_FILE_VA,
            (u32)Z8P_L2_FILE_BYTES, 0xA02900000ull) != 1) {
        st[S_L2_COUNT] = 0xFFFFFFFFu;
        goto l2_done;
    }
    st[S_L2_PTR_NULL] =
        (u32)((int (*)(u64))(uintptr_t)Z8P_L2_PTR_OK_VA)(0ull);
    st[S_L2_PTR_OOB] =
        (u32)((int (*)(u64))(uintptr_t)Z8P_L2_PTR_OK_VA)(0x9FFFFFFFFull);
    st[S_L2_PTR_UNALIGNED] =
        (u32)((int (*)(u64))(uintptr_t)Z8P_L2_PTR_OK_VA)(0xA03760001ull);
    st[S_L2_PTR_VALID] =
        (u32)((int (*)(u64))(uintptr_t)Z8P_L2_PTR_OK_VA)(L2_A);

    (void)((int (*)(void *))(uintptr_t)Z8P_L2_POLL_VA)(
        (void *)(uintptr_t)CONTROL_VA);
    st[S_L2_SNAP_REASON0] = get32m(L2_FILE_VA + L2_FILE_HEADER + 8u);
    st[S_L2_T9_THR] = t9_read(0x18u);
    st[S_L2_T9_X1] = t9_read(0x1Cu);
    st[S_L2_T9_Y1] = t9_read(0x20u);
    st[S_L2_T9_W] = t9_read(0x24u);
    st[S_L2_T9_H] = t9_read(0x28u);
    st[S_L2_T9_X2] = t9_read(0x2Cu);
    st[S_L2_T9_Y2] = t9_read(0x30u);
    st[S_L2_STATIC_FLAGS] = l2s(L2S_STATIC_FLAGS);
    st[S_L2_T9_WRITES] = l2s(L2S_T9_WRITES);
    st[S_L2_T9_SNAP_THR] = get32m(L2_FILE_VA + L2_FILE_HEADER +
                                  L2_SNAP_TABLE_OFF + 0x18u);
    st[S_L2_T9_SNAP_X1] = get32m(L2_FILE_VA + L2_FILE_HEADER +
                                 L2_SNAP_TABLE_OFF + 0x1Cu);
    st[S_L2_T9_HDR_THR] = get32m(L2_FILE_VA + 0x78u +
                                 9u * 0x38u + 0x18u);
    st[S_L2_T9_HDR_X1] = get32m(L2_FILE_VA + 0x78u +
                                9u * 0x38u + 0x1Cu);

    /* A3 full u32: only byte1 changes (0x14 -> 0x15). */
    wait_ticks(1100000ull);
    put32m(0xA037D3B10ull + 0x84u, 0x01011501u);
    (void)((int (*)(void *))(uintptr_t)Z8P_L2_POLL_VA)(
        (void *)(uintptr_t)CONTROL_VA);
    st[S_L2_SNAP_REASON1] = get32m(L2_FILE_VA + L2_FILE_HEADER + L2_FILE_SNAP + 8u);

    /* table_idx: new Z8P_L2_R_TABLE bit (0x0100). */
    wait_ticks(1100000ull);
    put32m(L2_REC + 0x1FCu, 10u);
    (void)((int (*)(void *))(uintptr_t)Z8P_L2_POLL_VA)(
        (void *)(uintptr_t)CONTROL_VA);
    st[S_L2_SNAP_REASON2] = get32m(L2_FILE_VA + L2_FILE_HEADER +
                              2u * L2_FILE_SNAP + 8u);

    /* Deadband C4 change. */
    wait_ticks(1100000ull);
    put16m(L2_A + 0xC4u, 289u);
    (void)((int (*)(void *))(uintptr_t)Z8P_L2_POLL_VA)(
        (void *)(uintptr_t)CONTROL_VA);
    st[S_L2_SNAP_REASON3] = get32m(L2_FILE_VA + L2_FILE_HEADER +
                              3u * L2_FILE_SNAP + 8u);
    st[S_L2_TRIG_REASONS] = st[S_L2_SNAP_REASON1] | st[S_L2_SNAP_REASON2] |
                            st[S_L2_SNAP_REASON3];
    st[S_L2_TRIG_COUNT] = l2s(L2S_COUNT);

    /* Jitter-only: A+0x40, sub78 and rec_slot (same table_idx) -> no slot. */
    wait_ticks(1100000ull);
    put16m(L2_A + 0x40u, 0x7777u);
    put16m(0xA03757080ull + 0x80u, 0x7777u);
    /* Slot 1 carries the same table_idx (10) as slot 0 after the previous
     * step, so switching slots is pure REC_SEQ churn, not a TABLE change. */
    put32m(L2_REC + 0x938u + 0x1FCu, 10u);
    put16m(0xA037513ACull, 1u);
    (void)((int (*)(void *))(uintptr_t)Z8P_L2_POLL_VA)(
        (void *)(uintptr_t)CONTROL_VA);
    st[S_L2_JITTER_COUNT] = l2s(L2S_COUNT);
    st[S_L2_JITTER_REASON] = (l2s(L2S_COUNT) > 4u) ?
        get32m(L2_FILE_VA + L2_FILE_HEADER + 4u * L2_FILE_SNAP + 8u) : 0u;

    /* D[2] falling edge then a rising edge inside 4 s (parked). */
    wait_ticks(1100000ull);
    put8m(0xA03757280ull + 0x44u, 0u);
    (void)((int (*)(void *))(uintptr_t)Z8P_L2_POLL_VA)(
        (void *)(uintptr_t)CONTROL_VA);
    st[S_L2_TRIG_COUNT] = l2s(L2S_COUNT);
    wait_ticks(1100000ull);
    put8m(0xA03757280ull + 0x44u, 1u);
    (void)((int (*)(void *))(uintptr_t)Z8P_L2_POLL_VA)(
        (void *)(uintptr_t)CONTROL_VA);
    st[S_L2_D2_PARK_COUNT] = l2s(L2S_COUNT);
    wait_ticks(3000000ull);
    (void)((int (*)(void *))(uintptr_t)Z8P_L2_POLL_VA)(
        (void *)(uintptr_t)CONTROL_VA);
    st[S_L2_TRIG_COUNT] = l2s(L2S_COUNT);

    /* 6. 60 s simulated bird-AF session: six periodic snapshots at
     * 6/12/18/24/30/36 s, then nine reserved high-priority transitions in
     * slots 7..15, writes at counts 2/5/9/13/16, and a 58 s transition that
     * must be dropped at the hard 16-slot cap.  c->cntfrq=1000000 makes one
     * simulated second 1,000,000 generic-counter ticks. */
    make_l2_ddr();
    put64m(CONTROL_VA + CTL_CNTFRQ, 1000000ull);
    if (((int (*)(void *, void *, u32, u64))(uintptr_t)Z8P_L2_ATTACH_VA)(
            (void *)(uintptr_t)CONTROL_VA, (void *)(uintptr_t)L2_FILE_VA,
            (u32)Z8P_L2_FILE_BYTES, 0xA02900000ull) != 1) {
        st[S_L2_COUNT] = 0xFFFFFFFFu;
        goto l2_done;
    }
    (void)((int (*)(void *))(uintptr_t)Z8P_L2_POLL_VA)(
        (void *)(uintptr_t)CONTROL_VA);
    {
        u32 sec, last_writes = 0u, wi = 0u;
        for (sec = 1u; sec <= 60u; sec++) {
            wait_ticks(1000000ull);
            if (sec >= 40u && sec <= 56u && ((sec - 40u) & 1u) == 0u) {
                switch (((sec - 40u) / 2u) % 5u) {
                case 0u: put32m(0xA037D3B10ull + 0x84u, 0x100u + sec); break;
                case 1u: put32m(L2_REC + 0x1FCu, 40u + sec); break;
                case 2u: put16m(L2_A + 0xC4u, (u16)(100u + sec)); break;
                case 3u: put32m(0xA03757080ull + 0x04u, 5u + sec); break;
                case 4u: put16m(L2_A + 0xD0u, (u16)(50u + sec)); break;
                default: break;
                }
            }
            if (sec == 58u) put32m(0xA037D3B10ull + 0x84u, 0x700u);
            (void)((int (*)(void *))(uintptr_t)Z8P_L2_POLL_VA)(
                (void *)(uintptr_t)CONTROL_VA);
            if (l2s(L2S_WRITES) != last_writes) {
                if (wi < 5u) {
                    st[S_L2_WRITE_COUNT0 + wi] = l2s(L2S_COUNT);
                    st[S_L2_WRITE_LEN0 + wi] = g_l2_write_len;
                    wi++;
                }
                last_writes = l2s(L2S_WRITES);
            }
        }
        st[S_L2_COUNT] = l2s(L2S_COUNT);
        st[S_L2_WRITES] = l2s(L2S_WRITES);
        st[S_L2_PERIODIC] = l2s(L2S_PERIODIC);
        st[S_L2_STATIC_FLAGS] = l2s(L2S_STATIC_FLAGS);
    }

    l2_count = l2s(L2S_COUNT);
    l2_writes = l2s(L2S_WRITES);
    l2_len = ((u32 (*)(void *))(uintptr_t)Z8P_L2_BUILD_VA)(
        (void *)(uintptr_t)CONTROL_VA);
    st[S_L2_LEN] = l2_len;
    st[S_L2_CRC_OK] = 0u;
    if (g_l2_write_len == l2_len && l2_len >= 4u) {
        st[S_L2_CRC_OK] = (get32m(L2_SAVE + l2_len - 4u) ==
            ((u32 (*)(const void *, u32))(uintptr_t)Z8P_CRC32_VA)(
                (const void *)(uintptr_t)L2_SAVE, l2_len - 4u)) ? 1u : 0u;
    }
    st[S_L2_PTR_FLAGS] = get32m(L2_FILE_VA + 0x2Cu);
    st[S_L2_D0MODE0] = get32m(L2_FILE_VA + L2_FILE_HEADER + 0x20u + 4u);
    st[S_L2_D2SCORE0] = get32m(L2_FILE_VA + L2_FILE_HEADER + 0xE0u + 0x14u);
    st[S_L2_A_BOX0] = get16m(L2_FILE_VA + L2_FILE_HEADER + 0x130u + 0x40u);
    st[S_L2_A3_0] = get8m(L2_FILE_VA + L2_FILE_HEADER + 0x3B0u + 0x84u);
    st[S_L2_TABLE_X0] = get32m(L2_FILE_VA + L2_FILE_HEADER +
                               L2_SNAP_TABLE_OFF);
    st[S_L2_LENS0] = get16m(L2_FILE_VA + L2_FILE_HEADER + 0x488u + 0x0Cu);
    st[S_L2_TABLE_VALID] = get32m(L2_FILE_VA + 0x6Cu);
    st[S_L2_BIAS_VALID] = get32m(L2_FILE_VA + 0x70u);
    st[S_L2_WRITE_LEN] = g_l2_write_len;
    if (g_l2_write_len == 0u) {
        /* No milestone write happened: force one through the real writer. */
        (void)((int (*)(void *))(uintptr_t)Z8P_L2_WRITE_VA)(
            (void *)(uintptr_t)CONTROL_VA);
        st[S_L2_WRITE_LEN] = g_l2_write_len;
    }

l2_done:
    put64m(PROGRESS_SAVE, 6u);

    /* 7. AF6B Write #2 gating. */
    put64m(CONTROL_VA + CTL_CNTFRQ, 1000000ull);
    put32m(CONTROL_VA + CTL_AF_FILE_WRITES, 0u);
    put64m(CONTROL_VA + CTL_AF + 560u, 0ull);      /* af_file_last_cv */
    put32m(CONTROL_VA + CTL_AF_STATS + AF_ST_FRAMES, 10u);
    put32m(CONTROL_VA + CTL_AF_STATS + AF_ST_APPLIED, 5u);
    put32m(CONTROL_VA + CTL_AF_STATS + AF_ST_WORKER_RUNS, 0u);
    af6b_w1 = (u32)((int (*)(void *))(uintptr_t)Z8P_AF_FILE_TRY_VA)(
        (void *)(uintptr_t)CONTROL_VA);
    st[S_AF6B_W1] = af6b_w1;
    af6b_count = get32m(CONTROL_VA + CTL_AF_FILE_WRITES);
    st[S_AF6B_COUNT] = af6b_count;

    wait_ticks(6000000ull);                 /* 6 s simulated at cntfrq=1000000 */
    put32m(CONTROL_VA + CTL_AF_STATS + AF_ST_APPLIED, 14u);
    put32m(CONTROL_VA + CTL_AF_STATS + AF_ST_WORKER_RUNS, 9u);
    af6b_w2e = (u32)((int (*)(void *))(uintptr_t)Z8P_AF_FILE_TRY_VA)(
        (void *)(uintptr_t)CONTROL_VA);
    st[S_AF6B_W2_EARLY] = af6b_w2e;
    put32m(CONTROL_VA + CTL_AF_STATS + AF_ST_WORKER_RUNS, 10u);
    af6b_w2 = (u32)((int (*)(void *))(uintptr_t)Z8P_AF_FILE_TRY_VA)(
        (void *)(uintptr_t)CONTROL_VA);
    st[S_AF6B_W2] = af6b_w2;
    st[S_AF6B_COUNT] = get32m(CONTROL_VA + CTL_AF_FILE_WRITES);

    /* applied_frames >= 15 path with the 5 s cooldown. */
    put32m(CONTROL_VA + CTL_AF_FILE_WRITES, 0u);
    put64m(CONTROL_VA + CTL_AF + 560u, 0ull);
    put32m(CONTROL_VA + CTL_AF_STATS + AF_ST_APPLIED, 5u);
    put32m(CONTROL_VA + CTL_AF_STATS + AF_ST_WORKER_RUNS, 0u);
    applied_w1 = (u32)((int (*)(void *))(uintptr_t)Z8P_AF_FILE_TRY_VA)(
        (void *)(uintptr_t)CONTROL_VA);
    st[S_AF6B_APPLIED_W1] = applied_w1;
    put32m(CONTROL_VA + CTL_AF_STATS + AF_ST_APPLIED, 15u);
    wait_ticks(4900000ull);                 /* 4.9 s simulated: still cooling */
    applied_cdn = (u32)((int (*)(void *))(uintptr_t)Z8P_AF_FILE_TRY_VA)(
        (void *)(uintptr_t)CONTROL_VA);
    st[S_AF6B_APPLIED_COOLDN] = applied_cdn;
    wait_ticks(200000ull);                  /* 5.1 s simulated: allowed */
    applied_w2 = (u32)((int (*)(void *))(uintptr_t)Z8P_AF_FILE_TRY_VA)(
        (void *)(uintptr_t)CONTROL_VA);
    st[S_AF6B_APPLIED_W2] = applied_w2;
    applied_count = get32m(CONTROL_VA + CTL_AF_FILE_WRITES);
    st[S_AF6B_APPLIED_COUNT] = applied_count;
    st[S_AF6B_LEN] = g_af6b_write_len;
    st[S_AF6B_CRC_OK] = (get32m(AF6B_SAVE + 0x220u) ==
        ((u32 (*)(const void *, u32))(uintptr_t)Z8P_CRC32_VA)(
            (const void *)(uintptr_t)AF6B_SAVE, 0x220u)) ? 1u : 0u;

    put64m(PROGRESS_SAVE, 7u);
    st[S_DONE] = 0x600D600D600D600Dull;
    put64m(DONE_SAVE, 0x600D600D600D600Dull);
}
