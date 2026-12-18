/*
 * Stage 5A-1 host ASan+UBSan test.
 *
 * Verifies:
 *   - embedded tile/Slim blob identity and z8ai blob CRC;
 *   - exact IEEE CRC32 parity for the 2.52M Slim model through BOTH the
 *     reference scalar engine and the NEON translation unit (on x86 the NEON
 *     file runs its exact scalar fallback);
 *   - max_abs_diff == 0 across 18 diverse 96x64x3 inputs;
 *   - the 5.70M bench record is present but disabled (bytes=0, runs=0);
 *   - v3 live bird-box capture: result-only frames latch latest_live_result but do
 *     NOT touch the ring, R.count > 0 frames do (both with and without a
 *     latched live result), and every ring slot carries a real non-empty box
 *     list; the v3 dump header carries last_result_ptr + last_state_ptr;
 *   - the Stage 5A-2 SCTLR_EL1.A guard forces the exact scalar path;
 *   - ring wraparound, counter-reset throttling, warm-boot registry death;
 *   - IPU raw pointers and bounded 256-byte previews;
 *   - Z8BR_BOOT.BIN / Z8BR_DUMP.BIN (v3) generation and PC parser round-trip,
 *     including MIDR_EL1 / ID_AA64ISAR0_EL1 DP decoding.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <setjmp.h>

#include "z8_probe.h"
#include "z8_probe_crop.h"
#include "z8_probe_b2p.h"
#include "z8_probe_r20.h"
#include "z8_probe_np2k.h"
#include "z8_probe_npd.h"
#include "z8_probe_rev.h"
#include "z8_probe_static_af.h"
#include "z8ai_infer.h"

extern const unsigned char z8_probe_slim_blob[];
extern const unsigned char z8_probe_tile[];
extern const unsigned char z8_probe_land5_blob[];

int z8ai_infer_neon(const uint8_t *model, size_t model_len,
                    const uint8_t *rgb_u8, int32_t *out_int32_q12,
                    uint8_t *scratch, size_t scratch_len, z8ai_trace_t *trace);
int z8ai_infer_guarded(const uint8_t *model, size_t model_len,
                       const uint8_t *rgb_u8, int32_t *out_int32_q12,
                       uint8_t *scratch, size_t scratch_len,
                       z8ai_trace_t *trace, uint32_t flags);

/* ------------------------------------------------------------------ */
/* Test state exported to z8_probe.c                                   */
/* ------------------------------------------------------------------ */
_Alignas(16) uint8_t z8p_test_scratch[Z8P_SCRATCH_BYTES];
_Alignas(16) uint8_t z8p_test_ring[Z8P_RING_SLOTS * Z8P_SLOT_BYTES];
_Alignas(16) uint8_t z8p_test_control[16384];
_Alignas(16) uint8_t z8p_test_dma[32768];
uint64_t z8p_test_cv;
int z8p_test_auto_tick;
/* 04.77 Hook #9 host-test plumbing (same ABI as test_z8_probe_rev.c). */
uint32_t z8p_test_rev_cur_ms;
uint64_t z8p_test_rev_mnt_ptr;
int32_t z8p_test_rev_hist[2];
static int32_t g_test_rev_pos;
int32_t z8p_test_rev_pos(void) { return g_test_rev_pos; }
_Alignas(16) uint8_t z8p_test_result_mem[Z8P_D_BYTES];
_Alignas(16) uint8_t z8p_test_pre_d[8];
_Alignas(16) uint8_t z8p_test_r[Z8P_R_BYTES];
_Alignas(16) uint8_t z8p_test_ipu_ctrl[0x300];
_Alignas(16) uint8_t z8p_test_ipu_preview[2][256];
uint64_t z8p_test_ipu_preview_va[2];
_Alignas(16) uint8_t z8p_test_registry[Z8P_TASK_REGISTRY_STRIDE * (Z8P_TASK_ID_MAX + 1u)];
uint64_t z8p_test_midr;
uint64_t z8p_test_isar0;
uint64_t z8p_test_pfr0;
uint64_t z8p_test_sctlr;
_Alignas(16) uint8_t z8p_test_ctx[Z8P_CTX_COUNT * Z8P_CTX_STRIDE];
uint32_t z8p_test_civac_calls;
uint32_t z8p_test_civac_bytes;
/* 04.53.01 P0: mock Nikon kernel TCB table for z8p_task_registered(). */
uint64_t *z8p_test_tcb_array;
uint32_t z8p_test_max_tsk;

/* 04.64.00 NP2K pure-DDR probe: fake Nikon windows.  The firmware validates
 * the real 40-bit VAs first; this resolver only backs the few addresses that
 * pass that validation, so an MMIO/invalid pointer can never be dereferenced
 * by the host test either. */
_Alignas(16) static uint8_t g_np2k_ctx[0x7E8];
_Alignas(16) static uint8_t g_np2k_stream[6u * 0x1A0u];
_Alignas(16) static uint8_t g_np2k_dsps_a[0x100];
_Alignas(16) static uint8_t g_np2k_dsps_b[0x100];
_Alignas(16) static uint8_t g_np2k_arena[0x4000];
/* 04.77: full 0x79000-byte raw CDNN tensor block for the SP74 one-shot probe
 * (Buffer 1 + Buffer 2).  Kept separate so g_np2k_arena stays 16 KiB and the
 * small-arena 04.74 fallback path remains covered. */
_Alignas(16) static uint8_t g_np2k_block[0x79000];
_Alignas(16) static uint8_t g_np2k_frame[0x1D60];
_Alignas(16) static uint8_t g_np2k_ctx2[0x2B00];
/* 04.68 aperture proofs: one 32 KiB mock chain per real-Z8 RAM window. */
_Alignas(16) static uint8_t g_np2k_low[0x8000];
_Alignas(16) static uint8_t g_np2k_high[0x8000];
_Alignas(16) static uint8_t g_np2k_pri[0x8000];
/* 04.74 SP74/PD74 read-only diagnostic sources. */
#define NP2K_PD_VA_T     0xA037D0000ull
#define NP2K_GRID_VA_T   0xA038E45B0ull
#define NP2K_PSELF_VA_T  0xA038FBDF8ull
/* 04.78 H20D D[0]..D[3] guarded-read host mock (D[0]=0xA03757080, stride 0x100). */
#define NP2K_D_VA_T      0xA03757080ull
_Alignas(16) static uint8_t g_np2k_d[0x400];
_Alignas(16) static uint8_t g_np2k_pd[0x3400];
_Alignas(16) static uint8_t g_np2k_grid[0x2400];
_Alignas(16) static uint8_t g_np2k_pself[8];
static uint64_t g_np2k_map_calls;
static uint64_t g_np2k_bad_va;

#define NP2K_CTX_VA_T   0xA03BD1DE8ull
#define NP2K_STRM_VA_T  0xA03BD4340ull
#define NP2K_DSPSA_VA_T 0xA02E7FA00ull
#define NP2K_DSPSB_VA_T 0xA02C925A0ull
#define NP2K_ARENA_VA_T 0xA01000000ull
#define NP2K_BLOCK_VA_T 0xA02000000ull
#define NP2K_FRAME_VA_T 0xA03BD25D0ull
#define NP2K_CTX2_VA_T  0xA029463B8ull
#define NP2K_LOW_VA_T   0x50000000ull   /* low cached RAM  0x40000000..0x80000000 */
#define NP2K_HIGH_VA_T  0xE10000000ull  /* high cached DDR 0xC40000000..0xF00000000 */
#define NP2K_PRI_VA_T   0x900000000ull  /* primary DDR     0x840000000..0xB00000000 */

const uint8_t *z8p_test_np2k_map(uint64_t va)
{
    g_np2k_map_calls++;
    if (va >= NP2K_CTX_VA_T && va < NP2K_CTX_VA_T + sizeof(g_np2k_ctx)) {
        return g_np2k_ctx + (va - NP2K_CTX_VA_T);
    }
    if (va >= NP2K_STRM_VA_T && va < NP2K_STRM_VA_T + sizeof(g_np2k_stream)) {
        return g_np2k_stream + (va - NP2K_STRM_VA_T);
    }
    if (va >= NP2K_DSPSA_VA_T &&
        va < NP2K_DSPSA_VA_T + sizeof(g_np2k_dsps_a)) {
        return g_np2k_dsps_a + (va - NP2K_DSPSA_VA_T);
    }
    if (va >= NP2K_DSPSB_VA_T &&
        va < NP2K_DSPSB_VA_T + sizeof(g_np2k_dsps_b)) {
        return g_np2k_dsps_b + (va - NP2K_DSPSB_VA_T);
    }
    if (va >= NP2K_ARENA_VA_T &&
        va < NP2K_ARENA_VA_T + sizeof(g_np2k_arena)) {
        return g_np2k_arena + (va - NP2K_ARENA_VA_T);
    }
    if (va >= NP2K_BLOCK_VA_T &&
        va < NP2K_BLOCK_VA_T + sizeof(g_np2k_block)) {
        return g_np2k_block + (va - NP2K_BLOCK_VA_T);
    }
    if (va >= NP2K_FRAME_VA_T &&
        va < NP2K_FRAME_VA_T + sizeof(g_np2k_frame)) {
        return g_np2k_frame + (va - NP2K_FRAME_VA_T);
    }
    if (va >= NP2K_CTX2_VA_T &&
        va < NP2K_CTX2_VA_T + sizeof(g_np2k_ctx2)) {
        return g_np2k_ctx2 + (va - NP2K_CTX2_VA_T);
    }
    if (va >= NP2K_LOW_VA_T &&
        va < NP2K_LOW_VA_T + sizeof(g_np2k_low)) {
        return g_np2k_low + (va - NP2K_LOW_VA_T);
    }
    if (va >= NP2K_HIGH_VA_T &&
        va < NP2K_HIGH_VA_T + sizeof(g_np2k_high)) {
        return g_np2k_high + (va - NP2K_HIGH_VA_T);
    }
    if (va >= NP2K_PRI_VA_T &&
        va < NP2K_PRI_VA_T + sizeof(g_np2k_pri)) {
        return g_np2k_pri + (va - NP2K_PRI_VA_T);
    }
    if (va >= NP2K_D_VA_T &&
        va < NP2K_D_VA_T + sizeof(g_np2k_d)) {
        return g_np2k_d + (va - NP2K_D_VA_T);
    }
    if (va >= NP2K_PD_VA_T &&
        va < NP2K_PD_VA_T + sizeof(g_np2k_pd)) {
        return g_np2k_pd + (va - NP2K_PD_VA_T);
    }
    if (va >= NP2K_GRID_VA_T &&
        va < NP2K_GRID_VA_T + sizeof(g_np2k_grid)) {
        return g_np2k_grid + (va - NP2K_GRID_VA_T);
    }
    if (va >= NP2K_PSELF_VA_T &&
        va < NP2K_PSELF_VA_T + sizeof(g_np2k_pself)) {
        return g_np2k_pself + (va - NP2K_PSELF_VA_T);
    }
    g_np2k_bad_va = va;
    return NULL;
}

static uint8_t g_tcb_pool[4][0x80] __attribute__((aligned(8)));
static uint64_t *g_tcb_slots[4];
static void mock_tcb_set(uint32_t tid, uint64_t entry, int alive)
{
    uint8_t *t;
    if (tid == 0u || tid > 4u) return;
    t = g_tcb_pool[tid - 1u];
    memset(t, 0, 0x80u);
    *(uint64_t *)(void *)(t + 0x10u) = (uint64_t)(uintptr_t)(t + 0x40u);
    *(uint32_t *)(void *)(t + 0x40u) = alive ? 0u : 0xFFFFFFFFu;
    *(uint64_t *)(void *)(t + 0x50u) = entry;
    *(uint8_t *)(void *)(t + 0x18u) = alive ? 1u : 0u;
    g_tcb_slots[tid - 1u] = (uint64_t *)(void *)t;
    z8p_test_tcb_array = (uint64_t *)(void *)g_tcb_slots;
    z8p_test_max_tsk = 4u;
}
extern void (*z8p_test_wait_hook)(uint32_t us);
static uint64_t g_span_lo, g_span_hi;

int z8p_test_span_ok(uint64_t va, uint64_t len)
{
    if (len == 0u || (va & 31ull) != 0ull) return 0;
    if (va < g_span_lo || va > g_span_hi) return 0;
    if (len > g_span_hi - va) return 0;
    return 1;
}

static void span_cover(const void *p, size_t n)
{
    uint64_t lo = (uint64_t)(uintptr_t)p;
    uint64_t hi = lo + n;
    if (g_span_lo == 0u || lo < g_span_lo) g_span_lo = lo;
    if (hi > g_span_hi) g_span_hi = hi;
}

static const char *g_outdir;
static const char *g_b2p_parser = "stage_r5/parse_b2p.py";
static int g_failures;
static int g_checks;

#define CHECK(cond, ...) do {                                            \
    g_checks++;                                                          \
    if (!(cond)) {                                                       \
        g_failures++;                                                    \
        fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);             \
        fprintf(stderr, __VA_ARGS__);                                    \
        fputc('\n', stderr);                                             \
    }                                                                    \
} while (0)

/* ------------------------------------------------------------------ */
/* Host replacements for the stock file/task API                       */
/* ------------------------------------------------------------------ */
static FILE *g_files[8];
static char g_path_buffer[1024];
/* Release no-card-log proof: every stock FAT32 API entry is counted. */
static uint32_t g_card_fs_calls;
static int g_task_id;
static jmp_buf g_sleep_jmp;
static int g_sleep_countdown;
static uint64_t g_sleep_advance;
static uint8_t *g_sleep_refresh_result;

static const char *map_path(const char *path)
{
    const char *name = path;
    if (path != NULL && (path[0] == 'A' || path[0] == 'B') &&
        path[1] == ':' && (path[2] == '\\' || path[2] == '/')) {
        name = path + 3;
    }
    snprintf(g_path_buffer, sizeof(g_path_buffer), "%s/%s", g_outdir, name);
    return g_path_buffer;
}

int z8p_host_fw_create(const char *path, uint32_t attr)
{
    int fd;
    (void)attr;
    g_card_fs_calls++;
    for (fd = 0; fd < 8; fd++) {
        if (g_files[fd] == NULL) {
            g_files[fd] = fopen(map_path(path), "wb+");
            return (g_files[fd] != NULL) ? fd : -1;
        }
    }
    return -1;
}

int z8p_host_fw_write(int fd, const void *buf, uint32_t len, uint32_t *written)
{
    size_t n;
    g_card_fs_calls++;
    if (fd < 0 || fd >= 8 || g_files[fd] == NULL) return -1;
    n = fwrite(buf, 1, len, g_files[fd]);
    if (written != NULL) *written = (uint32_t)n;
    return (n == (size_t)len) ? 0 : 1;
}

int z8p_host_fw_close(int fd)
{
    int rc;
    g_card_fs_calls++;
    if (fd < 0 || fd >= 8 || g_files[fd] == NULL) return -1;
    rc = fclose(g_files[fd]);
    g_files[fd] = NULL;
    return (rc == 0) ? 0 : 1;
}

int z8p_host_fw_remove(const char *path)
{
    g_card_fs_calls++;
    return (remove(map_path(path)) == 0) ? 0 : -1;
}

void z8p_host_fw_clean(const void *buf, uint32_t len)
{
    (void)buf;
    (void)len;
}

void z8p_host_task_create(void *task, void (*fn)(void *), uint32_t *params)
{
    uint8_t *block = (uint8_t *)task;
    uint32_t id = (uint32_t)++g_task_id;
    (void)params;
    memset(block, 0, 64);
    *(uint32_t *)(block + 0) = id;
    *(void **)(block + 8) = (void *)fn;
    *(uint32_t *)(block + 0x30) = 1;
    memset(z8p_test_registry + (size_t)id * 16u, 0, 16u);
    *(uint32_t *)(z8p_test_registry + (size_t)id * 16u) = id;
    *(void **)(z8p_test_registry + (size_t)id * 16u + 8u) = task;
}

void z8p_host_task_start(void *task, void *arg)
{
    *(void **)((uint8_t *)task + 0x28) = arg;
}

void z8p_host_sleep(uint32_t ms)
{
    (void)ms;
    if (g_sleep_countdown <= 0) return;
    z8p_test_cv += g_sleep_advance;
    if (g_sleep_refresh_result != NULL) {
        z8p_result_hook(g_sleep_refresh_result, NULL);
    }
    if (--g_sleep_countdown == 0) longjmp(g_sleep_jmp, 1);
}

/* Run the real infinite worker for a bounded number of Z8P_SLEEP() calls.
 * The host sleep shim advances synthetic CV time and can re-run the real
 * result hook before each wake, exactly like the camera hot path. */
static void run_worker_bounded(int sleeps, uint64_t advance,
                               uint8_t *refresh_result)
{
    g_sleep_countdown = sleeps;
    g_sleep_advance = advance;
    g_sleep_refresh_result = refresh_result;
    if (setjmp(g_sleep_jmp) == 0) {
        z8p_worker(NULL);
        CHECK(0, "z8p_worker returned unexpectedly");
    }
    g_sleep_countdown = 0;
    g_sleep_advance = 0;
    g_sleep_refresh_result = NULL;
}

/* ------------------------------------------------------------------ */
/* Helpers                                                             */
/* ------------------------------------------------------------------ */
static uint8_t *read_file(const char *path, size_t expected, size_t *actual)
{
    FILE *f = fopen(path, "rb");
    uint8_t *data;
    long size;
    if (f == NULL) {
        fprintf(stderr, "cannot open %s\n", path);
        exit(2);
    }
    fseek(f, 0, SEEK_END);
    size = ftell(f);
    rewind(f);
    if (size < 0) { fprintf(stderr, "tell %s\n", path); exit(2); }
    data = (uint8_t *)malloc((size_t)size + 1u);
    if (data == NULL) { fprintf(stderr, "malloc %s\n", path); exit(2); }
    if (fread(data, 1, (size_t)size, f) != (size_t)size) {
        fprintf(stderr, "read %s\n", path);
        exit(2);
    }
    fclose(f);
    if (actual != NULL) *actual = (size_t)size;
    if (expected != 0u && (size_t)size != expected) {
        fprintf(stderr, "size %s=%ld expected=%zu\n", path, size, expected);
        exit(2);
    }
    return data;
}

static int count_substring(const char *text, const char *needle)
{
    int count = 0;
    size_t n = strlen(needle);
    const char *p = text;
    while ((p = strstr(p, needle)) != NULL) {
        count++;
        p += n;
    }
    return count;
}

static void fill_pattern(uint8_t *p, size_t n, uint8_t seed)
{
    size_t i;
    for (i = 0; i < n; i++) p[i] = (uint8_t)(seed + (uint8_t)(i * 37u));
}

static void reset_probe_state(void)
{
    memset(z8p_test_control, 0, sizeof(z8p_test_control));
    memset(z8p_test_ring, 0, sizeof(z8p_test_ring));
    memset(z8p_test_registry, 0, sizeof(z8p_test_registry));
    memset(z8p_test_dma, 0, sizeof(z8p_test_dma));
    memset(z8p_test_scratch, 0, sizeof(z8p_test_scratch));
    g_task_id = 0;
    z8p_test_auto_tick = 0;
    z8p_test_cv = 1000000000ull;
    z8p_test_midr = 0x410FD0B0ull;          /* ARM, part 0xD0B, Cortex-A76 */
    z8p_test_isar0 = 1ull << 44;            /* DP = 1 -> FEAT_DotProd      */
    z8p_test_pfr0 = 0x1000000000000001ull;  /* EL0 FP/AdvSIMD + SVE        */
    z8p_test_sctlr = 0x30D00800ull;         /* A bit clear                 */
    /* 04.53.01 P0: the deterministic suites model a live LiveView stream;
     * the standby tests clear lv_on explicitly. */
    ((z8p_control_t *)z8p_test_control)->r16.lv_on = 1u;
    ((z8p_control_t *)z8p_test_control)->r16.lv_active_cv = z8p_test_cv;
}

static void make_result(uint8_t *result, int with_payload)
{
    uint32_t slot;
    memset(result, 0, Z8P_RESULT_BYTES);
    if (!with_payload) return;
    for (slot = 1; slot <= 6; slot++) {
        uint32_t base = 0x110u + 0x100u * (slot - 1u);
        result[base + 0] = (uint8_t)slot;
        result[base + 8] = (slot == 1u) ? 1u : 0u;
        result[base + 0x14] = (slot == 1u) ? 6u : 0u;
        result[base + 0x18] = (uint8_t)(0xA0u + slot);
    }
}

static void make_observation_buffers(void)
{
    uint32_t i;
    for (i = 0; i < Z8P_D_BYTES; i++) {
        z8p_test_result_mem[i] = (uint8_t)(i * 13u + 7u);
    }
    for (i = 0; i < 8u; i++) z8p_test_pre_d[i] = (uint8_t)(0x40u + i);
    memset(z8p_test_r, 0, sizeof(z8p_test_r));
    *(uint32_t *)(z8p_test_r + 0x04u) = 2u;     /* style/type */
    *(uint32_t *)(z8p_test_r + 0x0Cu) = 3u;
    *(uint32_t *)(z8p_test_r + 0x324u) = 2u;    /* list A count */
    /* list A: two 12-byte boxes at R+0x24 */
    *(uint16_t *)(z8p_test_r + 0x24u + 0u) = 10;
    *(uint16_t *)(z8p_test_r + 0x24u + 2u) = 20;
    *(uint16_t *)(z8p_test_r + 0x24u + 4u) = 30;
    *(uint16_t *)(z8p_test_r + 0x24u + 6u) = 40;
    *(uint32_t *)(z8p_test_r + 0x24u + 8u) = 0x11223344u;
    *(uint16_t *)(z8p_test_r + 0x30u + 0u) = 50;
    *(uint16_t *)(z8p_test_r + 0x30u + 2u) = 60;
    *(uint16_t *)(z8p_test_r + 0x30u + 4u) = 70;
    *(uint16_t *)(z8p_test_r + 0x30u + 6u) = 80;
    *(uint32_t *)(z8p_test_r + 0x30u + 8u) = 0x55667788u;
    /* list B: slot 0 active, item 0x340 */
    z8p_test_r[0x3A4u] = 1u;
    *(uint16_t *)(z8p_test_r + 0x340u) = 100;
    *(uint16_t *)(z8p_test_r + 0x342u) = 110;
    *(uint32_t *)(z8p_test_r + 0x344u) = 0x99AABBCCu;
}

static void setup_ipu(void)
{
    memset(z8p_test_ipu_ctrl, 0, sizeof(z8p_test_ipu_ctrl));
    memset(z8p_test_ipu_preview, 0, sizeof(z8p_test_ipu_preview));
    *(uint64_t *)(z8p_test_ipu_ctrl + 0x00u) = 0xA00200000ull;
    *(uint64_t *)(z8p_test_ipu_ctrl + 0x80u) = 0xA00009E00ull;
    *(uint64_t *)(z8p_test_ipu_ctrl + 0x88u) = 0x0Dull;
    *(uint64_t *)(z8p_test_ipu_ctrl + 0x1A8u) = 0x46ull;
    z8p_test_ipu_preview_va[0] = 0xA00200000ull;
    z8p_test_ipu_preview_va[1] = 0xA00009E00ull;
    fill_pattern(z8p_test_ipu_preview[0], 256u, 0x11u);
    fill_pattern(z8p_test_ipu_preview[1], 256u, 0x77u);
}

/* ------------------------------------------------------------------ */
/* Tests                                                               */
/* ------------------------------------------------------------------ */
static void test_blobs_and_parity(void)
{
    uint8_t *tile_ref = read_file("../z8_fw_module/vectors/samples.bin", 0, NULL);
    uint8_t *slim_ref = read_file("../artifacts/bird_refine_headzoom_slim.z8ai",
                                  Z8P_SLIM_BYTES, NULL);
    static uint8_t scratch[Z8P_SCRATCH_BYTES];
    z8ai_info_t info;
    int32_t out_ref[82];
    int32_t out_neon[82];
    uint32_t crc_ref, crc_neon;
    int rc;

    CHECK(memcmp(z8_probe_tile, tile_ref, Z8P_TILE_BYTES) == 0,
          "embedded tile differs from samples.bin[0]");
    CHECK(memcmp(z8_probe_slim_blob, slim_ref, Z8P_SLIM_BYTES) == 0,
          "embedded Slim blob differs from artifact");
    CHECK(z8ai_validate(z8_probe_slim_blob, Z8P_SLIM_BYTES, &info) == Z8AI_OK,
          "Slim blob header/payload CRC invalid");
    CHECK(info.out_dim == 82u && info.in_w == 96u && info.in_h == 64u &&
          info.scratch_bytes <= Z8P_SCRATCH_BYTES,
          "Slim geometry mismatch: out=%u %ux%u scratch=%u", info.out_dim,
          info.in_w, info.in_h, info.scratch_bytes);

    memset(scratch, 0, sizeof(scratch));
    memset(out_ref, 0, sizeof(out_ref));
    rc = z8ai_infer(z8_probe_slim_blob, Z8P_SLIM_BYTES, z8_probe_tile, out_ref,
                    scratch, sizeof(scratch), NULL);
    crc_ref = z8p_crc32(out_ref, (uint32_t)sizeof(out_ref));
    CHECK(rc == 0, "Slim reference inference rc=%d", rc);
    CHECK(crc_ref == Z8P_EXPECTED_SLIM_CRC, "Slim CRC 0x%08X expected 0x%08X",
          crc_ref, Z8P_EXPECTED_SLIM_CRC);

    memset(scratch, 0, sizeof(scratch));
    memset(out_neon, 0, sizeof(out_neon));
    rc = z8ai_infer_neon(z8_probe_slim_blob, Z8P_SLIM_BYTES, z8_probe_tile,
                         out_neon, scratch, sizeof(scratch), NULL);
    crc_neon = z8p_crc32(out_neon, (uint32_t)sizeof(out_neon));
    CHECK(rc == 0, "NEON-twin inference rc=%d", rc);
    CHECK(crc_neon == Z8P_EXPECTED_SLIM_CRC,
          "NEON-twin CRC 0x%08X expected 0x%08X", crc_neon,
          Z8P_EXPECTED_SLIM_CRC);
    CHECK(memcmp(out_ref, out_neon, sizeof(out_ref)) == 0,
          "NEON-twin outputs differ from the reference on the probe tile");

    printf("parity slim=0x%08X expected=0x%08X logit=%d (ref==neon)\n",
           crc_ref, Z8P_EXPECTED_SLIM_CRC, out_ref[0]);
    free(tile_ref);
    free(slim_ref);
}

/* 18 deterministic inputs: full-range, saturation, alternating, gradients,
 * impulses and several PRNG streams.  Every byte-exactness failure counts. */
static void test_tile_sweep(void)
{
    static uint8_t tiles[18][Z8P_TILE_BYTES];
    static uint8_t scratch[Z8P_SCRATCH_BYTES];
    int32_t out_ref[82];
    int32_t out_neon[82];
    int32_t worst = 0;
    int t, i, y, x, c;
    uint32_t rng;

    memcpy(tiles[0], z8_probe_tile, Z8P_TILE_BYTES);
    memset(tiles[1], 0, Z8P_TILE_BYTES);
    memset(tiles[2], 255, Z8P_TILE_BYTES);
    memset(tiles[3], 128, Z8P_TILE_BYTES);
    for (i = 0; i < (int)Z8P_TILE_BYTES; i++) {
        tiles[4][i] = (uint8_t)((i & 1) ? 255 : 0);
        tiles[5][i] = (uint8_t)((i & 1) ? 0 : 255);
    }
    for (y = 0; y < 64; y++) {
        for (x = 0; x < 96; x++) {
            for (c = 0; c < 3; c++) {
                int o = (y * 96 + x) * 3 + c;
                tiles[6][o] = (uint8_t)((((x >> 4) + (y >> 4)) & 1) ? 240 : 15);
                tiles[7][o] = (uint8_t)((x * 255) / 95);
                tiles[8][o] = (uint8_t)((y * 255) / 63);
                tiles[14][o] = (uint8_t)((c == 0) ? ((x * 255) / 95)
                                             : (c == 1) ? ((y * 255) / 63)
                                                        : (255 - ((x * 255) / 95)));
            }
        }
    }
    rng = 1u;
    for (i = 0; i < (int)Z8P_TILE_BYTES; i++) { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; tiles[9][i] = (uint8_t)(rng >> 24); }
    rng = 2u;
    for (i = 0; i < (int)Z8P_TILE_BYTES; i++) { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; tiles[10][i] = (uint8_t)(rng >> 16); }
    rng = 0xDEADBEEFu;
    for (i = 0; i < (int)Z8P_TILE_BYTES; i++) { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; tiles[11][i] = (uint8_t)(rng >> 8); }
    rng = 0x1234u;
    for (i = 0; i < (int)Z8P_TILE_BYTES; i++) { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; tiles[12][i] = (uint8_t)(rng & 1u); }
    rng = 0x5678u;
    for (i = 0; i < (int)Z8P_TILE_BYTES; i++) { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; tiles[13][i] = (uint8_t)(254u + (rng & 1u)); }
    rng = 0x9ABCu;
    for (i = 0; i < (int)Z8P_TILE_BYTES; i++) { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; tiles[17][i] = (uint8_t)(rng & 0x0Fu); }
    memset(tiles[15], 0, Z8P_TILE_BYTES);
    tiles[15][0] = tiles[15][1] = tiles[15][2] = 255;
    memset(tiles[16], 0, Z8P_TILE_BYTES);
    for (y = 0; y < 64; y++) {
        for (x = 0; x < 96; x++) {
            int o = (y * 96 + x) * 3;
            int border = (x == 0 || y == 0 || x == 95 || y == 63);
            int centre = (x == 48 || x == 47) && (y == 32 || y == 31);
            if (border || centre) {
                tiles[16][o + 0] = 255;
                tiles[16][o + 1] = 255;
                tiles[16][o + 2] = 255;
            }
        }
    }

    for (t = 0; t < 18; t++) {
        int32_t diff = 0;
        memset(scratch, 0, sizeof(scratch));
        memset(out_ref, 0, sizeof(out_ref));
        memset(out_neon, 0, sizeof(out_neon));
        CHECK(z8ai_infer(z8_probe_slim_blob, Z8P_SLIM_BYTES, tiles[t], out_ref,
                         scratch, sizeof(scratch), NULL) == 0,
              "reference inference failed on tile %d", t);
        memset(scratch, 0, sizeof(scratch));
        CHECK(z8ai_infer_neon(z8_probe_slim_blob, Z8P_SLIM_BYTES, tiles[t],
                              out_neon, scratch, sizeof(scratch), NULL) == 0,
              "NEON-twin inference failed on tile %d", t);
        for (i = 0; i < 82; i++) {
            int32_t d = out_ref[i] - out_neon[i];
            if (d < 0) d = -d;
            if (d > diff) diff = d;
        }
        if (diff > worst) worst = diff;
        CHECK(diff == 0, "tile %d max_abs_diff=%d", t, (int)diff);
    }
    CHECK(worst == 0, "tile sweep max_abs_diff=%d", (int)worst);
    printf("tile sweep PASS tiles=18 max_abs_diff=%d\n", (int)worst);
}

/* Stage 5A-2: flags bit 0 must select the exact scalar path without changing
 * a single output bit.  On x86 the NEON translation unit's --simd branches are
 * already compiled out, but this still proves the guarded entry point and the
 * flag plumbing used by run_slim() on AArch64. */
static void test_alignment_guard(void)
{
    static uint8_t scratch[Z8P_SCRATCH_BYTES];
    int32_t out_ref[82], out_guard[82];
    uint32_t crc_ref, crc_guard;
    int rc;

    memset(scratch, 0, sizeof(scratch));
    memset(out_ref, 0, sizeof(out_ref));
    rc = z8ai_infer(z8_probe_slim_blob, Z8P_SLIM_BYTES, z8_probe_tile, out_ref,
                    scratch, sizeof(scratch), NULL);
    CHECK(rc == 0, "guard reference rc=%d", rc);
    memset(scratch, 0, sizeof(scratch));
    memset(out_guard, 0, sizeof(out_guard));
    rc = z8ai_infer_guarded(z8_probe_slim_blob, Z8P_SLIM_BYTES, z8_probe_tile,
                            out_guard, scratch, sizeof(scratch), NULL, 1u);
    CHECK(rc == 0, "guarded scalar rc=%d", rc);
    crc_ref = z8p_crc32(out_ref, (uint32_t)sizeof(out_ref));
    crc_guard = z8p_crc32(out_guard, (uint32_t)sizeof(out_guard));
    CHECK(crc_ref == Z8P_EXPECTED_SLIM_CRC, "guard reference CRC 0x%08X", crc_ref);
    CHECK(crc_guard == Z8P_EXPECTED_SLIM_CRC, "guarded CRC 0x%08X", crc_guard);
    CHECK(memcmp(out_ref, out_guard, sizeof(out_ref)) == 0,
          "SCTLR_EL1.A scalar guard changed the output");
    printf("alignment guard PASS flags=1 crc=0x%08X\n", crc_guard);
}

/* v3 live bird-box capture: result-only frames must not enter the ring. */
static void test_live_capture(void)
{
    static uint8_t result[Z8P_RESULT_BYTES];
    uint8_t context[0x60];
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    z8p_snapshot_t *s;
    uint64_t seq;
    uint32_t i;

    reset_probe_state();
    make_observation_buffers();
    make_result(result, 1);
    memset(context, 0, sizeof(context));
    *(uint32_t *)(context + 0x58) = 7u;
    /* Pre-spawn the worker: reaching publish #5 would otherwise re-run the
     * warm-boot state reset and clear the live buffer mid-test. */
    CHECK(z8p_spawn_once() == 1, "pre-spawn failed");
    CHECK(((z8p_control_t *)z8p_test_control)->worker_alive == 1u,
          "pre-spawn did not mark the worker alive");

    /* Phase 1: no UI boxes, but the result frame carries data.  The live
     * buffer must latch and the ring must stay empty. */
    *(uint32_t *)(z8p_test_r + 0x324u) = 0u;
    for (i = 0; i < 5u; i++) {
        z8p_test_cv += 200000000ull; /* 200 ms */
        z8p_result_hook(result, (void *)0x1234);
        z8p_publish_hook(context);
    }
    CHECK(c->result_calls == 5u, "result_calls=%u", c->result_calls);
    CHECK(c->publish_calls == 5u, "publish_calls=%llu",
          (unsigned long long)c->publish_calls);
    CHECK(c->bird_slot_hits == 5ull, "bird_slot_hits=%llu",
          (unsigned long long)c->bird_slot_hits);
    CHECK(c->ui_det_hits == 0ull, "ui_det_hits=%llu",
          (unsigned long long)c->ui_det_hits);
    CHECK(c->result_live_hits == 5ull, "result_live_hits=%llu",
          (unsigned long long)c->result_live_hits);
    CHECK(c->live_result_valid == 1u, "live_result_valid");
    CHECK(c->live_result_rcount == 0u, "live_result_rcount");
    CHECK(c->live_result_nonzero == 1u, "live_result_nonzero");
    CHECK(memcmp(c->latest_live_result, result, Z8P_RESULT_BYTES) == 0,
          "latest_live_result payload mismatch");
    CHECK(c->latest_box_valid == 0u,
          "no-box nz>0 frame latched latest_box_valid");
    CHECK(c->latest_box_seq == 0u, "no-box nz>0 frame latched box seq=%u",
          c->latest_box_seq);
    CHECK(c->ring_count == 0u, "empty R.count still wrote ring slots (%u)",
          c->ring_count);
    CHECK(c->ring_skipped_empty == 5u, "ring_skipped_empty=%u",
          c->ring_skipped_empty);
    CHECK(c->last_result_ptr == (uint64_t)(uintptr_t)result,
          "last_result_ptr");
    CHECK(c->last_state_ptr == 0x1234ull, "last_state_ptr");
    seq = c->ring_seq;

    /* Phase 2: the camera now reports two boxes; the next publish must push a
     * slot that carries the latched live result, D, pre_D and R. */
    *(uint32_t *)(z8p_test_r + 0x324u) = 2u;
    z8p_test_cv += 400000000ull;
    z8p_result_hook(result, NULL);
    z8p_publish_hook(context);
    CHECK(c->ring_count == 1u, "ring_count=%u", c->ring_count);
    CHECK(c->ring_seq == seq + 1ull, "ring_seq=%llu",
          (unsigned long long)c->ring_seq);
    CHECK(c->ui_det_hits == 1ull, "ui_det_hits=%llu",
          (unsigned long long)c->ui_det_hits);
    CHECK(c->live_result_rcount == 2u, "live_result_rcount=%u",
          c->live_result_rcount);
    s = (z8p_snapshot_t *)(z8p_test_ring +
                           (uint64_t)c->ring_head * Z8P_SLOT_BYTES);
    CHECK(s->mode == 7u, "publish mode=%u expected 7", s->mode);
    CHECK(memcmp(s->result, result, Z8P_RESULT_BYTES) == 0,
          "ring slot did not inherit the live result");
    CHECK(s->d[0] == z8p_test_result_mem[0], "ring D capture");
    CHECK(s->pre_d[0] == z8p_test_pre_d[0], "ring pre_D capture");
    CHECK(s->r[0x324] == 2u, "ring R count=%u", s->r[0x324]);

    /* Phase 3 (Stage 5A-2): R.count > 0 but no live result has been latched.
     * The publish hook must still capture D/pre_D/R/mode, with a defined
     * all-zero result image, instead of dropping the frame. */
    *(uint32_t *)(z8p_test_r + 0x324u) = 3u;
    c->live_result_valid = 0u;
    c->last_ring_cv = 0ull;
    z8p_test_cv += 400000000ull;
    z8p_publish_hook(context);
    CHECK(c->ring_count == 2u, "zero-result ring_count=%u", c->ring_count);
    CHECK(c->ring_head == 1u, "zero-result ring_head=%u", c->ring_head);
    CHECK(c->ring_zero_result == 1u, "ring_zero_result=%u",
          c->ring_zero_result);
    CHECK(c->ui_det_hits == 2ull, "zero-result ui_det_hits=%llu",
          (unsigned long long)c->ui_det_hits);
    s = (z8p_snapshot_t *)(z8p_test_ring +
                           (uint64_t)c->ring_head * Z8P_SLOT_BYTES);
    CHECK(s->seq == 2u, "zero-result seq=%u", s->seq);
    CHECK(s->mode == 7u, "zero-result mode=%u", s->mode);
    CHECK(s->d[0] == z8p_test_result_mem[0], "zero-result D capture");
    CHECK(s->pre_d[0] == z8p_test_pre_d[0], "zero-result pre_D capture");
    CHECK(s->r[0x324] == 3u, "zero-result R count=%u", s->r[0x324]);
    {
        uint32_t z;
        for (z = 0u; z < Z8P_RESULT_BYTES; z++) {
            if (s->result[z] != 0u) break;
        }
        CHECK(z == Z8P_RESULT_BYTES, "zero-result payload has nonzero byte %u", z);
    }

    /* Throttles: same cv must not add a slot, counter reset must. */
    seq = c->ring_seq;
    z8p_publish_hook(context);
    CHECK(c->ring_seq == seq, "ring throttle failed");
    z8p_result_hook(result, NULL);   /* catches up to the phase-3 counter */
    z8p_result_hook(result, NULL);   /* same cv must be throttled */
    CHECK(c->result_live_hits == 7ull, "live throttle failed (%llu)",
          (unsigned long long)c->result_live_hits);
    z8p_test_cv = 500ull; /* counter reset: accepted */
    z8p_result_hook(result, NULL);
    CHECK(c->result_live_hits == 8ull, "counter-reset live latch rejected (%llu)",
          (unsigned long long)c->result_live_hits);
    z8p_publish_hook(context);
    CHECK(c->ring_seq == seq + 1ull, "counter-reset ring write rejected");

    /* Wraparound: fill the 6 slots and confirm head/seq. */
    for (i = 0; i < 8u; i++) {
        z8p_test_cv += 400000000ull;
        z8p_result_hook(result, NULL);
        z8p_publish_hook(context);
    }
    CHECK(c->ring_count == Z8P_RING_SLOTS, "ring_count=%u", c->ring_count);
    CHECK(c->ring_skipped_empty == 5u, "ring_skipped_empty drifted (%u)",
          c->ring_skipped_empty);
    printf("live capture PASS ring=%u seq=%llu live_hits=%llu skipped_empty=%u "
           "zero_result=%u\n",
           c->ring_count, (unsigned long long)c->ring_seq,
           (unsigned long long)c->result_live_hits, c->ring_skipped_empty,
           c->ring_zero_result);
}

static void test_warm_boot(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    uint64_t old_id;

    reset_probe_state();
    z8p_test_cv = 5000000000ull;
    CHECK(z8p_spawn_once() == 1, "initial spawn failed");
    CHECK(c->worker_id == 1ull, "initial worker id=%llu",
          (unsigned long long)c->worker_id);
    CHECK(c->worker_task == (uint64_t)(uintptr_t)(z8p_test_control + 0x2000),
          "worker task block address");
    CHECK(c->worker_alive == 1u, "worker_alive");
    CHECK(z8p_task_alive() == 1, "registry does not see live worker");
    CHECK(c->midr_el1 == 0x410FD0B0ull, "midr_el1 latched");
    CHECK(c->id_aa64isar0_el1 == (1ull << 44), "isar0 latched");
    CHECK(c->sctlr_el1 == 0x30D00800ull, "sctlr_el1 latched");

    c->dumps = 3u;
    c->boot_ok = 1u;
    c->last_result_cv = 111ull;
    c->last_publish_cv = 222ull;
    c->last_dump_cv = 333ull;
    c->last_live_cv = 444ull;
    c->ring_count = 4u;
    z8p_test_cv += 2000000000ull;
    CHECK(z8p_spawn_once() == 1, "alive re-spawn path");
    CHECK(c->dumps == 3u && c->boot_ok == 1u,
          "live worker state must not be reset");

    old_id = c->worker_id;
    /* Warm boot: the task registry no longer owns the old worker. */
    memset(z8p_test_registry + (size_t)old_id * 16u, 0, 16u);
    CHECK(z8p_task_alive() == 0, "registry clear did not kill worker view");
    z8p_test_cv += 2000000000ull;
    CHECK(z8p_spawn_once() == 1, "warm-boot re-spawn failed");
    CHECK(c->worker_id != old_id, "worker id did not change");
    CHECK(c->dumps == 0u, "warm boot did not reset dumps");
    CHECK(c->boot_ok == 0u, "warm boot did not reset boot_ok");
    CHECK(c->last_result_cv == 0ull && c->last_publish_cv == 0ull &&
          c->last_dump_cv == 0ull, "warm boot did not reset capture throttles");
    CHECK(c->last_live_cv == 0ull && c->last_ring_cv == 0ull,
          "warm boot did not reset live/ring throttles");
    CHECK(c->ring_count == 0u && c->ring_seq == 0ull,
          "warm boot did not reset the ring");
    CHECK(c->last_spawn_cv == z8p_test_cv, "spawn rate anchor not refreshed");
    CHECK(z8p_task_alive() == 1, "new worker not registered");
    printf("warm-boot registry reset PASS old_id=%llu new_id=%llu\n",
           (unsigned long long)old_id, (unsigned long long)c->worker_id);
}

/* Stage 6G-b6: the exact real-Z8 Run #9 bug.  A CPU1 heartbeat or CPU0 box
 * latch written a few ticks AFTER the reader sampled cntvct_el0 must be
 * treated as brand-new, never as a warm-boot counter reset. */
static void test_cross_core_age_and_warm_boot_guard(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    uint64_t now, ms;

    reset_probe_state();
    /* Initialise the control magic/version through the real hook path; every
     * later spawn_once() then preserves the fields we set below. */
    z8p_result_hook(NULL, NULL);
    c->cntfrq = 1000000000ull;      /* 1 tick = 1 ns */
    now = z8p_test_cv;
    ms = c->cntfrq / 1000ull;

    /* Unified age helper: genuine stale, brand-new, forward-skew, counter reset. */
    CHECK(z8p_age_ok(now, 0ull, 300ull * ms, 500ull * ms) == 0,
          "age_ok accepted ts=0");
    CHECK(z8p_age_ok(now, now, 300ull * ms, 500ull * ms) == 1,
          "age_ok rejected now==ts");
    CHECK(z8p_age_ok(now, now - 300ull * ms, 300ull * ms, 500ull * ms) == 1,
          "age_ok rejected exactly max_age");
    CHECK(z8p_age_ok(now, now - 301ull * ms, 300ull * ms, 500ull * ms) == 0,
          "age_ok accepted max_age+1");
    CHECK(z8p_age_ok(now, now + 5ull * ms, 300ull * ms, 500ull * ms) == 1,
          "age_ok rejected +5 ms skew");
    CHECK(z8p_age_ok(now, now + 400ull * ms, 300ull * ms, 500ull * ms) == 1,
          "age_ok rejected +400 ms skew");
    CHECK(z8p_age_ok(now, now + 500ull * ms, 300ull * ms, 500ull * ms) == 1,
          "age_ok rejected exactly +500 ms skew");
    CHECK(z8p_age_ok(now, now + 501ull * ms, 300ull * ms, 500ull * ms) == 0,
          "age_ok accepted +501 ms skew");
    CHECK(z8p_age_ok(now, now + 2000ull * ms, 300ull * ms, 500ull * ms) == 0,
          "age_ok accepted a warm-boot +2000 ms reset");

    /* z8p_slim_alive: the same forward-skew/no-false-warm-boot contract. */
    c->slim_smp_spawned = 1u;
    c->slim_alive = 1u;
    c->slim_hb_cv = now + 5ull * ms;
    CHECK(z8p_slim_alive(c) == 1, "slim_alive false at +5 ms skew");
    c->slim_hb_cv = now + 400ull * ms;
    CHECK(z8p_slim_alive(c) == 1, "slim_alive false at +400 ms skew");
    c->slim_hb_cv = now + 2000ull * ms;
    CHECK(z8p_slim_alive(c) == 0, "slim_alive true at +2000 ms reset");
    c->slim_hb_cv = now - 16000ull * ms;
    CHECK(z8p_slim_alive(c) == 0, "slim_alive true after 16 s silence");

    /* A forward-skewed CPU1 heartbeat must not wipe af / slim_smp_spawned. */
    c->slim_hb_cv = now + 400ull * ms;
    c->slim_spawn_cv = now - 1000ull * ms;
    c->af.applied_frames = 11u;
    c->af.frames_seen = 77u;
    c->af.ff.valid = 1u;
    c->af.veto.valid = 1u;
    c->latest_box_valid = 1u;
    c->latest_box_cv = now + 400ull * ms;
    c->last_spawn_cv = now - 2000ull * ms;
    CHECK(z8p_spawn_once() == 1, "skewed spawn_once did not report alive");
    CHECK(c->worker_alive == 1u, "skewed spawn_once cleared worker_alive");
    CHECK(c->af.applied_frames == 11u && c->af.frames_seen == 77u,
          "FALSE WIPE: applied=%u seen=%u", c->af.applied_frames,
          c->af.frames_seen);
    CHECK(c->af.ff.valid == 1u && c->af.veto.valid == 1u,
          "FALSE WIPE: ff=%u veto=%u", c->af.ff.valid, c->af.veto.valid);
    CHECK(c->latest_box_valid == 1u, "FALSE WIPE: latest_box_valid");
    CHECK(c->slim_smp_spawned == 1u && c->slim_alive == 1u,
          "FALSE WIPE: slim handles %u/%u", c->slim_smp_spawned,
          c->slim_alive);

    /* The 1-second spawn throttle is evaluated BEFORE any wipe: a dead
     * future-stamped heartbeat inside the throttle window must leave the
     * live evidence completely untouched. */
    c->slim_alive = 0u;
    c->slim_spawn_cv = 0ull;
    c->slim_hb_cv = now + 2000ull * ms;   /* dead: >500 ms ahead */
    c->last_spawn_cv = now - 500ull * ms;
    CHECK(z8p_spawn_once() == 0, "throttled spawn unexpectedly proceeded");
    CHECK(c->af.applied_frames == 11u && c->af.frames_seen == 77u,
          "wipe happened before throttle: applied=%u seen=%u",
          c->af.applied_frames, c->af.frames_seen);
    CHECK(c->slim_smp_spawned == 1u,
          "throttled spawn dropped slim_smp_spawned");

    /* Genuine warm-boot recovery still works after the throttle expires. */
    z8p_test_cv = now + 1100ull * ms;
    CHECK(z8p_spawn_once() == 1, "genuine warm-boot recovery failed");
    CHECK(c->af.applied_frames == 0u && c->af.frames_seen == 0u,
          "warm boot did not restart af");
    CHECK(c->slim_smp_spawned == 0u && c->slim_alive == 0u,
          "warm boot did not drop the stale SMP handles");
    CHECK(c->worker_id != 0ull, "warm boot did not recreate a worker");
    CHECK(c->last_spawn_cv == z8p_test_cv, "warm-boot spawn anchor");
    printf("cross-core age/warm-boot guard PASS skew=+5/+400 ms reset=+2000 ms "
           "false_wipes=0\n");
}

static void test_ipu(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    CHECK(z8p_af_ptr_ok(0xA00000000ull) == 1, "low bound rejected");
    CHECK(z8p_af_ptr_ok(0xA3FFFFFFFull) == 1, "high bound rejected");
    CHECK(z8p_af_ptr_ok(0x9FFFFFFFull) == 0, "below range accepted");
    CHECK(z8p_af_ptr_ok(0xA40000000ull) == 0, "exclusive high bound accepted");

    reset_probe_state();
    make_observation_buffers();
    setup_ipu();
    c->ipu_120_ptr = 0;
    c->ipu_1a0_ptr = 0;
    c->ipu_preview_valid[0] = 0;
    c->ipu_preview_valid[1] = 0;
    z8p_worker_once();
    CHECK(c->ipu_120_ptr == 0xA00200000ull, "ipu_120_ptr=0x%llx",
          (unsigned long long)c->ipu_120_ptr);
    CHECK(c->ipu_1a0_ptr == 0xA00009E00ull, "ipu_1a0_ptr=0x%llx",
          (unsigned long long)c->ipu_1a0_ptr);
    CHECK(c->ipu_1a8 == 0x0Dull && c->ipu_2c8 == 0x46ull,
          "ipu 1a8/2c8=0x%llx/0x%llx", (unsigned long long)c->ipu_1a8,
          (unsigned long long)c->ipu_2c8);
    CHECK(c->ipu_preview_valid[0] == 1u && c->ipu_preview_valid[1] == 1u,
          "preview valid flags");
    CHECK(memcmp(c->ipu_120, z8p_test_ipu_preview[0], 256) == 0,
          "ipu_120 preview mismatch");
    CHECK(memcmp(c->ipu_1a0, z8p_test_ipu_preview[1], 256) == 0,
          "ipu_1a0 preview mismatch");
    printf("IPU pointers/previews PASS\n");
}

static void test_files_and_parser(const char *parser, const char *python,
                                  const char *outdir)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    static uint8_t result[Z8P_RESULT_BYTES];
    uint8_t context[0x60];
    char boot[1024], dump[1024], json[1024], markdown[1024], cmd[8192];
    FILE *f;
    long boot_size, dump_size;
    char *json_text;
    int rc, n;
    uint32_t i;

    reset_probe_state();
    make_observation_buffers();
    setup_ipu();
    make_result(result, 1);
    memset(context, 0, sizeof(context));
    *(uint32_t *)(context + 0x58) = 7u;

    /* Two live detection frames so the ring holds two real box lists. */
    for (i = 0; i < 2u; i++) {
        z8p_test_cv += 400000000ull;
        z8p_result_hook(result, (void *)(uintptr_t)(0x5678u + i));
        z8p_publish_hook(context);
    }
    CHECK(c->ring_count == 2u, "ring_count=%u", c->ring_count);
    CHECK(c->ui_det_hits == 2ull, "ui_det_hits=%llu",
          (unsigned long long)c->ui_det_hits);

    snprintf(boot, sizeof(boot), "%s/Z8BR_BOOT.BIN", outdir);
    snprintf(dump, sizeof(dump), "%s/Z8BR_DUMP.BIN", outdir);
    snprintf(json, sizeof(json), "%s/parse.json", outdir);
    snprintf(markdown, sizeof(markdown), "%s/parse.md", outdir);

    z8p_test_auto_tick = 1;
    z8p_test_cv = 8000000000ull;
    z8p_worker_once();

    CHECK(c->boot_ok == 1u, "BOOT file not written");
    /* Phase R19: the two boot benchmark records are still part of the exact
     * 0x378-byte schema but are written as explicit all-zero blocks (their
     * control-page storage is now z8p_control_t.r19).  The parser's
     * "disabled": true count below verifies both records byte-for-byte. */

    f = fopen(boot, "rb");
    CHECK(f != NULL, "missing %s", boot);
    if (f != NULL) { fseek(f, 0, SEEK_END); boot_size = ftell(f); fclose(f); }
    else boot_size = -1;
    f = fopen(dump, "rb");
    CHECK(f != NULL, "missing %s", dump);
    if (f != NULL) { fseek(f, 0, SEEK_END); dump_size = ftell(f); fclose(f); }
    else dump_size = -1;
    CHECK(boot_size == (long)(Z8P_BOOT_TOTAL + 4u), "boot size %ld", boot_size);
    CHECK(boot_size < 1024, "boot container %ld bytes is not < 1 KiB", boot_size);
    CHECK(dump_size == (long)(Z8P_DUMP_SLOT_OFF +
                              (long)c->ring_count * (long)Z8P_SLOT_BYTES + 4),
          "dump size %ld (ring_count %u)", dump_size, c->ring_count);

    snprintf(cmd, sizeof(cmd),
             "%s %s --boot \"%s\" --dump \"%s\" --json \"%s\" --markdown \"%s\"",
             python, parser, boot, dump, json, markdown);
    rc = system(cmd);
    CHECK(rc == 0, "parser failed rc=%d: %s", rc, cmd);

    f = fopen(json, "rb");
    CHECK(f != NULL, "missing parser JSON");
    if (f == NULL) return;
    fseek(f, 0, SEEK_END);
    {
        long n2 = ftell(f);
        rewind(f);
        json_text = (char *)malloc((size_t)n2 + 1u);
        if (fread(json_text, 1, (size_t)n2, f) != (size_t)n2) {
            fprintf(stderr, "read parse.json\n");
            exit(2);
        }
        json_text[n2] = 0;
    }
    fclose(f);
    n = count_substring(json_text, "\"crc_ok\": true");
    CHECK(n == 2, "parser crc_ok count=%d", n);
    n = count_substring(json_text, "\"parity\": true");
    CHECK(n == 0, "parser active parity count=%d expected 0 (both disabled)", n);
    n = count_substring(json_text, "\"disabled\": true");
    CHECK(n == 2, "parser disabled record count=%d expected 2", n);
    CHECK(strstr(json_text, "Z8BRBOOT") != NULL, "boot magic missing in JSON");
    CHECK(strstr(json_text, "Z8BRDUMP") != NULL, "dump magic missing in JSON");
    n = count_substring(json_text, "\"slot\": ");
    CHECK(n >= 6, "decoded result slots=%d", n);
    CHECK(strstr(json_text, "0xA00200000") != NULL, "IPU preview pointer missing");
    CHECK(strstr(json_text, "\"list_a_count\": 2") != NULL,
          "R list A count missing");
    CHECK(strstr(json_text, "0x2E211407") != NULL, "D record 0 u32[0] missing");
    CHECK(strstr(json_text, "0x43424140") != NULL, "pre_D u32[0] missing");
    CHECK(strstr(json_text, "0x0014000A") != NULL, "R list A u32[0] missing");
    CHECK(strstr(json_text, "0x99AABBCC") != NULL, "R list B u32[2] missing");
    CHECK(strstr(json_text, "\"result_slots\"") != NULL, "result slots missing");
    CHECK(strstr(json_text, "\"result_nonzero\"") != NULL,
          "result nonzero map missing");
    CHECK(strstr(json_text, "\"all_slots_have_real_boxes\": true") != NULL,
          "live box verdict missing");
    CHECK(strstr(json_text, "\"container_version\": 3") != NULL,
          "container version missing");
    CHECK(strstr(json_text, "\"header_bytes\": 136") != NULL,
          "v3 dump header 0x88 missing");
    CHECK(strstr(json_text, "\"last_state_ptr\": \"0x5679\"") != NULL,
          "last_state_ptr missing from dump header");
    CHECK(strstr(json_text, "\"last_result_ptr_is_0x40DFF680\": false") != NULL,
          "last_result_ptr is unexpectedly the AF buffer");
    CHECK(strstr(json_text, "\"part_name\": \"Cortex-A76\"") != NULL,
          "MIDR part decode missing");
    CHECK(strstr(json_text, "\"sdot_supported\": true") != NULL,
          "DP decode missing");
    CHECK(strstr(json_text, "\"dp\": 1") != NULL, "DP field missing");
    CHECK(strstr(json_text, "\"unaligned_access_ok\": true") != NULL,
          "SCTLR.A decode missing");
    CHECK(strstr(json_text, "\"warmup_ok\": 0") != NULL,
          "warm-up flag missing");
    n = count_substring(json_text, "\"ms_median\": 0.0");
    CHECK(n == 2, "disabled bench emitted non-zero timing (n=%d)", n);
    free(json_text);

    /* DP = 0 must flip sdot_supported to false. */
    c->id_aa64isar0_el1 = 0ull;
    c->magic = 0x5A385035u;
    z8p_worker_once();
    snprintf(json, sizeof(json), "%s/parse_dp0.json", outdir);
    snprintf(markdown, sizeof(markdown), "%s/parse_dp0.md", outdir);
    snprintf(cmd, sizeof(cmd),
             "%s %s --boot \"%s\" --dump \"%s\" --json \"%s\" --markdown \"%s\"",
             python, parser, boot, dump, json, markdown);
    rc = system(cmd);
    CHECK(rc == 0, "parser (DP=0) failed rc=%d", rc);
    f = fopen(json, "rb");
    CHECK(f != NULL, "missing DP=0 parser JSON");
    if (f != NULL) {
        long n2;
        fseek(f, 0, SEEK_END);
        n2 = ftell(f);
        rewind(f);
        json_text = (char *)malloc((size_t)n2 + 1u);
        if (fread(json_text, 1, (size_t)n2, f) != (size_t)n2) {
            fprintf(stderr, "read parse_dp0.json\n");
            exit(2);
        }
        json_text[n2] = 0;
        fclose(f);
        CHECK(strstr(json_text, "\"sdot_supported\": false") != NULL,
              "DP=0 did not clear sdot_supported");
        free(json_text);
    }

    snprintf(markdown, sizeof(markdown), "%s/parse.md", outdir);
    f = fopen(markdown, "rb");
    CHECK(f != NULL, "missing parser Markdown");
    if (f != NULL) {
        long n2;
        fseek(f, 0, SEEK_END);
        n2 = ftell(f);
        CHECK(n2 > 200, "Markdown too short (%ld)", n2);
        fclose(f);
    }
    printf("BOOT/DUMP + parser round-trip PASS boot=%ld dump=%ld\n",
           boot_size, dump_size);
}

/* v2 decoder backward compatibility on the real camera capture. */
static void test_parser_v2(const char *parser, const char *python,
                           const char *outdir)
{
    char json[1024], markdown[1024], cmd[8192];
    FILE *f;
    char *json_text;
    int rc;

    snprintf(json, sizeof(json), "%s/v2_parse.json", outdir);
    snprintf(markdown, sizeof(markdown), "%s/v2_parse.md", outdir);
    snprintf(cmd, sizeof(cmd),
             "%s %s --boot \"real_z8_capture_01/Z8BR_BOOT.BIN\" "
             "--dump \"real_z8_capture_01/Z8BR_DUMP.BIN\" "
             "--json \"%s\" --markdown \"%s\"",
             python, parser, json, markdown);
    rc = system(cmd);
    CHECK(rc == 0, "v2 parser failed rc=%d: %s", rc, cmd);
    f = fopen(json, "rb");
    CHECK(f != NULL, "missing v2 parser JSON");
    if (f == NULL) return;
    fseek(f, 0, SEEK_END);
    {
        long n2 = ftell(f);
        rewind(f);
        json_text = (char *)malloc((size_t)n2 + 1u);
        if (fread(json_text, 1, (size_t)n2, f) != (size_t)n2) {
            fprintf(stderr, "read v2_parse.json\n");
            exit(2);
        }
        json_text[n2] = 0;
    }
    fclose(f);
    CHECK(strstr(json_text, "\"version\": 2") != NULL, "v2 version missing");
    CHECK(strstr(json_text, "0x084F2EA9") != NULL, "v2 Slim CRC missing");
    CHECK(strstr(json_text, "\"ui_det_hits\": 118") != NULL,
          "v2 ui_det_hits missing");
    CHECK(strstr(json_text, "\"bird_slot_hits\": 0") != NULL,
          "v2 bird_slot_hits missing");
    CHECK(strstr(json_text, "\"cpu\": null") != NULL,
          "v2 cpu block should be null");
    CHECK(strstr(json_text, "\"tick_slots\": 5") != NULL,
          "v2 must decode 5 tick slots");
    CHECK(strstr(json_text, "\"ms_min\": 32.36") != NULL,
          "v2 min ms/crop changed");
    free(json_text);
    printf("parser v2 backward compatibility PASS\n");
}

/* ------------------------------------------------------------------ */
/* Stage 5B-2a crop tests                                              */
/* ------------------------------------------------------------------ */
static void put16le(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8);
}

static void put32le(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8);
    p[2] = (uint8_t)(v >> 16); p[3] = (uint8_t)(v >> 24);
}

static void make_crop_result(uint8_t *result)
{
    uint8_t *rec;
    memset(result, 0, Z8P_RESULT_BYTES);
    put32le(result + 0x00u, 2u);       /* mode */
    put32le(result + 0x04u, 46u);      /* seq */
    rec = result + 0x10u;
    put16le(rec + 0x60u + 0u, 4655u);  /* head x (top-left) */
    put16le(rec + 0x60u + 2u, 2455u);  /* head y */
    put16le(rec + 0x60u + 4u, 258u);   /* head w */
    put16le(rec + 0x60u + 6u, 210u);   /* head h */
    put16le(rec + 0x60u + 8u, 801u);   /* score */
    put16le(rec + 0x24u + 0u, 4697u);  /* body fallback */
    put16le(rec + 0x24u + 2u, 2509u);
    put16le(rec + 0x24u + 4u, 558u);
    put16le(rec + 0x24u + 6u, 450u);
    put16le(rec + 0x24u + 8u, 972u);
}

/* The exact head box from real physical Z8 Run #3 (capture 03). */
static void make_real_crop_result(uint8_t *result)
{
    uint8_t *rec;
    memset(result, 0, Z8P_RESULT_BYTES);
    put32le(result + 0x00u, 1u);
    put32le(result + 0x04u, 848u);
    rec = result + 0x10u;
    put16le(rec + 0x60u + 0u, 4385u);
    put16le(rec + 0x60u + 2u, 2776u);
    put16le(rec + 0x60u + 4u, 234u);
    put16le(rec + 0x60u + 6u, 210u);
    put16le(rec + 0x60u + 8u, 848u);
}

/* nz > 0 frame with all-zero rec0 head/body boxes.  This is exactly the frame
 * class that used to overwrite latest_live_result and burn crop slots. */
static void make_nobox_nz_result(uint8_t *result)
{
    memset(result, 0, Z8P_RESULT_BYTES);
    result[0x118] = 1u;                /* slot 1 active at result[0x100..] */
    put32le(result + 0x124u, 6u);      /* class 6: nonzero + bird-ish */
    put32le(result + 0x00u, 3u);       /* mode */
    put32le(result + 0x04u, 999u);     /* seq */
}

static int host_file_exists(const char *name)
{
    char path[2048];
    FILE *f;
    snprintf(path, sizeof(path), "%s/%s", g_outdir, name);
    f = fopen(path, "rb");
    if (f == NULL) return 0;
    fclose(f);
    return 1;
}

static long host_file_size(const char *name)
{
    char path[2048];
    FILE *f;
    long n = -1;
    snprintf(path, sizeof(path), "%s/%s", g_outdir, name);
    f = fopen(path, "rb");
    if (f == NULL) return -1;
    if (fseek(f, 0, SEEK_END) == 0) n = ftell(f);
    fclose(f);
    return n;
}

/* Stage 5B-3a core regression: a valid box is latched independently, and a
 * later nz > 0 frame with all-zero boxes must not overwrite it. */
static void test_box_latch_nooverwrite(void)
{
    static uint8_t box_result[Z8P_RESULT_BYTES];
    static uint8_t nobox_result[Z8P_RESULT_BYTES];
    static uint8_t snapshot[Z8P_RESULT_BYTES];
    z8p_control_t *c;

    reset_probe_state();
    make_observation_buffers();
    make_real_crop_result(box_result);
    /* R19 Fix #1: Hook #1 only publishes a genuinely ACTIVE mode==2 Bird
     * frame, so this latch fixture must be a complete mode-2/class-1/type-2
     * result with a live P3 box (the old fixture was mode 1). */
    put32le(box_result + 0x00u, 2u);
    put32le(box_result + 0x08u, 0x00010101u);
    put32le(box_result + 0x10u + 0x10u, 2u);   /* rec0.type  == 2 */
    put32le(box_result + 0x10u + 0x14u, 1u);   /* rec0.class == 1 */
    put32le(box_result + 0x10u + 0x18u, 1u);   /* rec0.valid != 0 */
    make_nobox_nz_result(nobox_result);
    c = (z8p_control_t *)z8p_test_control;

    /* The empty nz > 0 frame comes first: it must not create a box at all. */
    z8p_result_hook(nobox_result, NULL);
    CHECK(c->latest_box_valid == 0u, "nobox created latest_box_valid");
    CHECK(c->latest_box_seq == 0u, "nobox created box seq");

    z8p_result_hook(box_result, NULL);
    CHECK(c->latest_box_valid == 1u && c->latest_box_seq == 1u,
          "valid box latch valid/seq=%u/%u", c->latest_box_valid,
          c->latest_box_seq);
    CHECK(c->latest_box_cv == z8p_test_cv, "valid box cv=%llu expected=%llu",
          (unsigned long long)c->latest_box_cv,
          (unsigned long long)z8p_test_cv);
    memcpy(snapshot, c->latest_box_result, Z8P_RESULT_BYTES);

    /* 1 s later the camera reports nz > 0 again but both rec0 boxes are zero.
     * This is the exact real-camera NO_BOX slot-burn trigger. */
    z8p_test_cv += 1000000000ull;
    z8p_result_hook(nobox_result, NULL);
    CHECK(c->latest_box_valid == 1u, "nobox cleared latest_box_valid");
    CHECK(c->latest_box_seq == 1u, "nobox advanced box seq=%u",
          c->latest_box_seq);
    CHECK(c->latest_box_cv == z8p_test_cv - 1000000000ull,
          "nobox moved latest_box_cv");
    CHECK(memcmp(c->latest_box_result, snapshot, Z8P_RESULT_BYTES) == 0,
          "nobox overwrote latest_box_result");
    printf("box latch no-overwrite PASS seq=%u cv=%llu\n",
           c->latest_box_seq, (unsigned long long)c->latest_box_cv);
}

static void make_crop_chain(uint8_t *yb, uint8_t *uvb)
{
    uintptr_t cb = (uintptr_t)z8p_test_ctx;
    uint32_t r;
    memset(z8p_test_ctx, 0, sizeof(z8p_test_ctx));
    *(uint64_t *)(z8p_test_ctx + 0x98u + 0x48u) = cb + 0x168u;
    *(uint64_t *)(z8p_test_ctx + 0x98u + 0x80u) = cb + 0x1E8u;
    for (r = 0u; r < 3u; r++) {
        *(uint64_t *)(z8p_test_ctx + 0x168u + 8u * r) = 0ull;
        *(uint64_t *)(z8p_test_ctx + 0x1E8u + 8u * r) = 0ull;
    }
    *(uint64_t *)(z8p_test_ctx + 0x168u + 24u) = (uint64_t)(uintptr_t)yb;
    *(uint64_t *)(z8p_test_ctx + 0x1E8u + 24u) = (uint64_t)(uintptr_t)uvb;
}

static void setup_crop_control(const uint8_t *box_result, uint64_t box_cv)
{
    z8p_control_t *c = z8p_get_control();
    memset(c, 0, sizeof(*c));
    c->magic = 0x5A385035u;
    c->version = Z8P_VERSION;
    c->cntfrq = 1000000000ull;
    c->sctlr_el1 = 0x30D00800ull;       /* A bit clear: NEON path */
    c->current_el = 1u;
    if (box_result != NULL) {
        memcpy(c->latest_box_result, box_result, Z8P_RESULT_BYTES);
        c->latest_box_cv = box_cv;
        c->latest_box_valid = 1u;
        c->latest_box_seq = 1u;
    }
}

static void crop_ref_rgb(const uint8_t *y, const uint8_t *uv, uint32_t w,
                         uint32_t h, uint32_t ys, uint32_t uvs,
                         uint8_t *rgb)
{
    uint32_t r, c;
    for (r = 0u; r < h; r++) {
        for (c = 0u; c < w; c++) {
            int yy = (int)y[(uint64_t)r * ys + c] - 16;
            int uu = (int)uv[(uint64_t)(r / 2u) * uvs + (c & ~1u)] - 128;
            int vv = (int)uv[(uint64_t)(r / 2u) * uvs + (c & ~1u) + 1u] - 128;
            int rr, gg, bb;
            if (yy < 0) yy = 0;
            rr = (298 * yy + 409 * vv + 128) >> 8;
            gg = (298 * yy - 100 * uu - 208 * vv + 128) >> 8;
            bb = (298 * yy + 516 * uu + 128) >> 8;
            if (rr < 0) rr = 0;
            if (rr > 255) rr = 255;
            if (gg < 0) gg = 0;
            if (gg > 255) gg = 255;
            if (bb < 0) bb = 0;
            if (bb > 255) bb = 255;
            rgb[((uint64_t)r * w + c) * 3u] = (uint8_t)rr;
            rgb[((uint64_t)r * w + c) * 3u + 1u] = (uint8_t)gg;
            rgb[((uint64_t)r * w + c) * 3u + 2u] = (uint8_t)bb;
        }
    }
}

static void test_crop(const char *parser, const char *python,
                      const char *outdir)
{
    const uint32_t ylen = 1024u * 680u;
    const uint32_t uvlen = 1024u * 340u;
    uint8_t *yb = (uint8_t *)malloc(ylen);
    uint8_t *uvb = (uint8_t *)malloc(uvlen);
    uint8_t *ref = (uint8_t *)malloc(Z8P_CROP_RGB_BYTES);
    uint8_t result[Z8P_RESULT_BYTES];
    z8p_chain_t chain;
    z8p_crop_meta_t meta;
    uint32_t r, c, len, len2, kind, bx, by, bw, bh, bs, px, py, x0, y0;
    int32_t ref_logits[82], got_logits[82];
    uint32_t mi, maxdiff;
    int irc;
    static uint8_t ref_scratch[Z8P_SCRATCH_BYTES];
    char path[2048], jpath[2048], cpath[2048], cmd[4096];
    FILE *f;
    uint8_t *json;
    size_t json_len;

    CHECK(yb != NULL && uvb != NULL && ref != NULL, "crop malloc");
    if (!yb || !uvb || !ref) return;
    g_span_lo = 0u; g_span_hi = 0u;
    span_cover(yb, ylen);
    span_cover(uvb, uvlen);

    for (r = 0u; r < 680u; r++) {
        for (c = 0u; c < 1024u; c++) {
            yb[(uint64_t)r * 1024u + c] = (uint8_t)(c * 5u + r * 3u + 17u);
        }
    }
    for (r = 0u; r < 340u; r++) {
        for (c = 0u; c < 1024u; c += 2u) {
            uvb[(uint64_t)r * 1024u + c] = (uint8_t)(c * 7u + r * 11u + 3u);
            uvb[(uint64_t)r * 1024u + c + 1u] = (uint8_t)(c * 3u + r * 13u + 9u);
        }
    }
    make_crop_chain(yb, uvb);
    make_crop_result(result);

    /* Resolver: idx0, ch1, row3, host Y/UV. */
    CHECK(z8p_chain_resolve(z8p_test_ctx, sizeof(z8p_test_ctx),
                            z8p_test_span_ok, &chain) == 0,
          "crop chain resolve failed status=%u", chain.status);
    CHECK(chain.status == Z8P_CHAIN_OK, "chain status=%u", chain.status);
    CHECK(chain.idx == 0u && chain.ch == 1u && chain.row == 3u,
          "chain idx/ch/row=%u/%u/%u", chain.idx, chain.ch, chain.row);
    CHECK(chain.y_va == (uint64_t)(uintptr_t)yb,
          "chain y=%llx", (unsigned long long)chain.y_va);
    CHECK(chain.uv_va == (uint64_t)(uintptr_t)uvb,
          "chain uv=%llx", (unsigned long long)chain.uv_va);
    CHECK((chain.flags & Z8P_CROP_FLAG_JOB_VALID) != 0u, "job flag missing");
    CHECK((chain.flags & Z8P_CROP_FLAG_ALIAS) == 0u, "unexpected alias flag");
    CHECK(chain.raw[0] == (uint64_t)(uintptr_t)z8p_test_ctx, "raw ctx word");
    CHECK(chain.raw[4 + 3] == (uint64_t)(uintptr_t)yb, "raw y row3");

    /* Alias decode. */
    CHECK(z8p_crop_alias_decode(0xE1F5F9800ull) == 0xA1F5F9800ull,
          "alias E decode");
    CHECK(z8p_crop_alias_decode(0xCDBDFF600ull) == 0x8DBDFF600ull,
          "alias C decode");
    CHECK(z8p_crop_alias_decode(0xA1F5F9800ull) == 0xA1F5F9800ull,
          "physical retained");

    /* Reject: broken job pointer. */
    make_crop_chain(yb, uvb);
    *(uint64_t *)(z8p_test_ctx + 0x98u + 0x48u) = 0ull;
    CHECK(z8p_chain_resolve(z8p_test_ctx, sizeof(z8p_test_ctx),
                            z8p_test_span_ok, &chain) != 0,
          "broken job accepted");
    CHECK(chain.status == Z8P_CHAIN_ERR_NOT_FOUND, "broken job status=%u",
          chain.status);
    /* Reject: Y out of range. */
    make_crop_chain(yb, uvb);
    *(uint64_t *)(z8p_test_ctx + 0x168u + 24u) = 0x12345678ull;
    (void)z8p_chain_resolve(z8p_test_ctx, sizeof(z8p_test_ctx),
                            z8p_test_span_ok, &chain);
    CHECK(chain.status == Z8P_CHAIN_ERR_Y, "Y reject status=%u", chain.status);
    /* Reject: UV out of range. */
    make_crop_chain(yb, uvb);
    *(uint64_t *)(z8p_test_ctx + 0x1E8u + 24u) = 0x12345678ull;
    (void)z8p_chain_resolve(z8p_test_ctx, sizeof(z8p_test_ctx),
                            z8p_test_span_ok, &chain);
    CHECK(chain.status == Z8P_CHAIN_ERR_UV, "UV reject status=%u", chain.status);
    make_crop_chain(yb, uvb);
    CHECK(z8p_chain_resolve(z8p_test_ctx, sizeof(z8p_test_ctx),
                            z8p_test_span_ok, &chain) == 0,
          "chain restore failed status=%u", chain.status);

    /* Box + geometry: Stage 5B-1 seq46 head (4655,2455,258x210). */
    CHECK(z8p_crop_box(result, sizeof(result), &kind, &bx, &by, &bw, &bh,
                       &bs) == 1, "box decode");
    CHECK(kind == 0u && bx == 4655u && by == 2455u && bw == 258u &&
          bh == 210u && bs == 801u, "box values");
    CHECK(z8p_crop_geom(1024u, 680u, bx, by, bw, bh, &px, &py, &x0, &y0) == 1,
          "geom");
    CHECK(px == 576u && py == 302u && x0 == 528u && y0 == 270u,
          "geom px/py/x0/y0=%u/%u/%u/%u", px, py, x0, y0);

    /* Prepare: exact Y/UV copy + integer RGB. */
    memset(&meta, 0, sizeof(meta));
    meta.crop_no = 1u;
    meta.cntfrq = 62500000ull;
    meta.crop_cv = 12345ull;
    len = z8p_crop_prepare(z8p_test_dma, sizeof(z8p_test_dma), &chain,
                           result, sizeof(result),
                           yb + (uint64_t)y0 * 1024u + x0,
                           uvb + (uint64_t)(y0 / 2u) * 1024u + x0, &meta);
    CHECK(len == Z8P_CROP_TOTAL, "prepare len=%u", len);
    CHECK(meta.status == Z8P_CROP_OK, "prepare status=%u", meta.status);
    CHECK(meta.x0 == 528u && meta.y0 == 270u, "prepare x0/y0");
    CHECK(memcmp(z8p_test_dma, "Z8BRCROP", 8u) == 0, "crop magic");
    CHECK(memcmp(z8p_test_dma + Z8P_CROP_Y_OFF,
                 yb + (uint64_t)y0 * 1024u + x0, 96u) == 0, "Y row0");
    CHECK(memcmp(z8p_test_dma + Z8P_CROP_Y_OFF + 96u,
                 yb + (uint64_t)(y0 + 1u) * 1024u + x0, 96u) == 0, "Y row1");
    CHECK(memcmp(z8p_test_dma + Z8P_CROP_UV_OFF,
                 uvb + (uint64_t)(y0 / 2u) * 1024u + x0, 96u) == 0, "UV row0");
    crop_ref_rgb(z8p_test_dma + Z8P_CROP_Y_OFF, z8p_test_dma + Z8P_CROP_UV_OFF,
                 96u, 64u, 96u, 96u, ref);
    CHECK(memcmp(z8p_test_dma + Z8P_CROP_RGB_OFF, ref,
                 Z8P_CROP_RGB_BYTES) == 0, "RGB BT.601 mismatch");

    /* Finalize with synthetic logits: bird=1234, vis=-56, eye bins 10/5. */
    memset(meta.logits, 0, sizeof(meta.logits));
    meta.logits[0] = 1234;
    meta.logits[1] = -56;
    meta.logits[2 + 10] = 900;
    meta.logits[2 + 48 + 5] = 800;
    meta.infer_ticks = 6250000ull;      /* 100 ms at 62.5 MHz */
    meta.infer_us = 100000u;
    meta.infer_rc = 0u;
    len2 = z8p_crop_finalize(z8p_test_dma, sizeof(z8p_test_dma), &meta);
    CHECK(len2 == Z8P_CROP_TOTAL, "finalize len=%u", len2);
    CHECK(*(int32_t *)(z8p_test_dma + Z8C_BIRD_LOGIT) == 1234, "bird logit");
    CHECK(*(int32_t *)(z8p_test_dma + Z8C_VIS_LOGIT) == -56, "vis logit");
    CHECK(*(int32_t *)(z8p_test_dma + Z8C_EYE_X_Q8) == 56, "eye x q8=%d",
          *(int32_t *)(z8p_test_dma + Z8C_EYE_X_Q8));
    CHECK(*(int32_t *)(z8p_test_dma + Z8C_EYE_Y_Q8) == 44, "eye y q8=%d",
          *(int32_t *)(z8p_test_dma + Z8C_EYE_Y_Q8));
    CHECK(*(uint32_t *)(z8p_test_dma + Z8P_CROP_CRC_OFF) ==
          z8p_crc32(z8p_test_dma, Z8P_CROP_TOTAL - 4u), "crop CRC");

    snprintf(path, sizeof(path), "%s/Z8BR_CR_TEST.BIN", outdir);
    f = fopen(path, "wb");
    CHECK(f != NULL, "cannot create %s", path);
    if (f) {
        CHECK(fwrite(z8p_test_dma, 1, len2, f) == len2, "crop test write");
        fclose(f);
    }

    /* Parser round-trip for the synthetic container. */
    snprintf(cpath, sizeof(cpath), "%s/crop_synth", outdir);
    snprintf(jpath, sizeof(jpath), "%s/crop_synth.json", outdir);
    snprintf(cmd, sizeof(cmd), "\"%s\" \"%s\" \"%s\" --out \"%s\" --json \"%s\"",
             python, parser, path, cpath, jpath);
    CHECK(system(cmd) == 0, "crop parser failed: %s", cmd);
    json = read_file(jpath, 0, &json_len);
    json[json_len] = 0;
    CHECK(strstr((char *)json, "\"crc_ok\": true") != NULL, "parser CRC");
    CHECK(strstr((char *)json, "\"crop_status_name\": \"OK\"") != NULL,
          "parser status");
    CHECK(strstr((char *)json, "\"bird_logit\": 1234") != NULL, "parser bird");
    CHECK(strstr((char *)json, "\"vis_logit\": -56") != NULL, "parser vis");
    CHECK(strstr((char *)json, "\"eye_x_q8\": 56") != NULL, "parser eye x");
    CHECK(strstr((char *)json, "\"eye_y_q8\": 44") != NULL, "parser eye y");
    CHECK(strstr((char *)json, "\"verdict\": \"PASS\"") != NULL,
          "parser verdict");
    free(json);

    snprintf(path, sizeof(path), "%s/crop_y.png", cpath);
    f = fopen(path, "rb");
    CHECK(f != NULL, "missing %s", path);
    if (f) {
        uint8_t sig[8];
        CHECK(fread(sig, 1, 8, f) == 8u &&
              memcmp(sig, "\x89PNG\r\n\x1a\n", 8u) == 0, "crop_y.png sig");
        fclose(f);
    }
    snprintf(path, sizeof(path), "%s/crop_rgb.png", cpath);
    f = fopen(path, "rb");
    CHECK(f != NULL, "missing %s", path);
    if (f) fclose(f);
    snprintf(path, sizeof(path), "%s/crop_overlay.png", cpath);
    f = fopen(path, "rb");
    CHECK(f != NULL, "missing %s", path);
    if (f) fclose(f);

    /* Full glue: control + ctx + cache + inference + A:/B: file. */
    reset_probe_state();
    z8p_test_auto_tick = 1;   /* synthetic cntvct advance for a non-zero time */
    setup_crop_control(result, z8p_test_cv);
    {
        z8p_control_t *c = z8p_get_control();
        c->cntfrq = 62500000ull;
        c->live_result_valid = 1u;
        c->ui_det_hits = 1ull;
    }
    make_crop_chain(yb, uvb);
    z8p_test_civac_calls = 0u;
    z8p_test_civac_bytes = 0u;
    CHECK(z8p_crop_capture(1) == 1, "crop capture 1 failed");
    {
        z8p_control_t *c = z8p_get_control();
        CHECK(c->crops_done == 1u && c->crop_ok == 1u && c->crop_fail == 0u,
              "crop counters %u/%u/%u", c->crops_done, c->crop_ok, c->crop_fail);
        CHECK(c->crop_status[0] == Z8P_CROP_OK, "crop status=%u",
              c->crop_status[0]);
        CHECK(c->crop_chain_status[0] == Z8P_CHAIN_OK, "chain status=%u",
              c->crop_chain_status[0]);
        CHECK(c->crop_row[0] == 3u && c->crop_ch[0] == 1u, "crop row/ch");
        CHECK(c->crop_ticks[0] != 0ull, "crop ticks zero");
    }
    CHECK(z8p_test_civac_calls == 3u, "civac calls=%u", z8p_test_civac_calls);
    CHECK(z8p_test_civac_bytes == 2u * 64u * 1024u + 32u * 1024u,
          "civac bytes=%u", z8p_test_civac_bytes);

    snprintf(path, sizeof(path), "%s/Z8BR_CR1.BIN", outdir);
    f = fopen(path, "rb");
    CHECK(f != NULL, "missing %s", path);
    if (f) {
        long sz;
        fseek(f, 0, SEEK_END);
        sz = ftell(f);
        CHECK(sz == (long)Z8P_CROP_TOTAL, "CR1 size=%ld", sz);
        fclose(f);
    }
    snprintf(cpath, sizeof(cpath), "%s/crop_live", outdir);
    snprintf(jpath, sizeof(jpath), "%s/crop_live.json", outdir);
    snprintf(cmd, sizeof(cmd), "\"%s\" \"%s\" \"%s\" --out \"%s\" --json \"%s\"",
             python, parser, path, cpath, jpath);
    CHECK(system(cmd) == 0, "live crop parser failed: %s", cmd);
    json = read_file(jpath, 0, &json_len);
    json[json_len] = 0;
    CHECK(strstr((char *)json, "\"crc_ok\": true") != NULL, "live parser CRC");
    CHECK(strstr((char *)json, "\"logits_crc_ok\": true") != NULL,
          "live logits CRC");
    CHECK(strstr((char *)json, "\"crop_status_name\": \"OK\"") != NULL,
          "live crop status");
    CHECK(strstr((char *)json, "\"verdict\": \"PASS\"") != NULL,
          "live verdict");
    CHECK(strstr((char *)json, "\"eye_full\"") != NULL, "live eye projection");
    free(json);

    /* The file was produced by z8ai_infer_guarded (NEON TU).  Re-run the
     * reference scalar engine on the exact same 96x64 RGB plane and require
     * all 82 int32 outputs to be bit-exact. */
    memcpy(got_logits, z8p_test_dma + Z8C_LOGITS, sizeof(got_logits));
    irc = z8ai_infer(z8_probe_slim_blob, Z8P_SLIM_BYTES,
                     z8p_test_dma + Z8P_CROP_RGB_OFF, ref_logits,
                     ref_scratch, sizeof(ref_scratch), NULL);
    maxdiff = 0u;
    if (irc == 0) {
        for (mi = 0u; mi < 82u; mi++) {
            int32_t d = got_logits[mi] - ref_logits[mi];
            uint32_t u = (uint32_t)(d < 0 ? -d : d);
            if (u > maxdiff) maxdiff = u;
        }
    }
    CHECK(irc == 0, "crop reference inference rc=%d", irc);
    CHECK(maxdiff == 0u, "crop NEON logits max_abs_diff=%u", maxdiff);
    printf("crop live NEON 2.52M logits max_abs_diff=%u\n", maxdiff);

    snprintf(path, sizeof(path), "%s/crop_overlay.png", cpath);
    f = fopen(path, "rb");
    CHECK(f != NULL, "missing %s", path);
    if (f) fclose(f);

    /* Stage 5B-3a: NO_BOX capture never writes a card file and never burns a
     * crop slot. */
    {
        z8p_control_t *c = z8p_get_control();
        memset(c->latest_box_result, 0, Z8P_RESULT_BYTES);
        c->latest_box_valid = 1u;
        c->latest_box_cv = z8p_read_cv();
        CHECK(z8p_crop_capture(2) == 0, "NO_BOX capture must return 0");
        CHECK(c->crops_done == 1u, "NO_BOX burned crops_done=%u",
              c->crops_done);
        CHECK(c->crop_ok == 1u && c->crop_fail == 0u,
              "NO_BOX counters %u/%u", c->crop_ok, c->crop_fail);
        CHECK(c->crop_nobox_skips == 1u, "NO_BOX skips=%u",
              c->crop_nobox_skips);
        CHECK(!host_file_exists("Z8BR_CR2.BIN"),
              "NO_BOX must not write Z8BR_CR2.BIN");
        printf("NO_BOX skip PASS crops_done=%u skips=%u\n",
               c->crops_done, c->crop_nobox_skips);
    }

    /* Stage 6C-1/6D-a3: crop and dump dumps are compiled out of the live
     * worker.  A fresh real-format box must NOT produce any Z8BR_CR*.BIN or
     * Z8BR_DUMP.BIN and must not burn a crop slot; the AF worker may still
     * run and reject confidence. */
    CHECK(Z8P_ENABLE_CROP_DUMPS == 0u, "crop dumps unexpectedly enabled");
    CHECK(Z8P_ENABLE_DUMP_WRITES == 0u, "dump writes unexpectedly enabled");
    /* Stage 6G-b6: real Z8 Run #9 measured CPU1 Slim at 9.1..12.7 ms, so the
     * burst threshold is 18 ms at 1/25 ms (idle 100 ms); the proven unpinned
     * fallback keeps 55/110/200. */
    CHECK(Z8P_ACTIVE_SLEEP_MS == 1u && Z8P_ACTIVE_SLOW_SLEEP_MS == 25u &&
          Z8P_ACTIVE_SLOW_INFER_US == 18000u && Z8P_IDLE_SLEEP_MS == 100u,
          "Stage 6G-b6 pinned Slim cadence changed");
    CHECK(Z8P_LEGACY_ACTIVE_SLEEP_MS == 55u &&
          Z8P_LEGACY_ACTIVE_SLOW_SLEEP_MS == 110u &&
          Z8P_LEGACY_ACTIVE_SLOW_INFER_US == 12000u &&
          Z8P_LEGACY_IDLE_SLEEP_MS == 200u,
          "legacy 6F-b4 cadence changed");
    CHECK(Z8P_BOX_THROTTLE_MS == 8u, "box throttle is not 8 ms");
    CHECK(Z8P_SMP_SLIM_PROCESSOR == 2u && Z8P_SMP_SLIM_AFFINITY == 2u &&
          Z8P_SMP_SLIM_PRIORITY == 30u, "CPU1 Slim pin changed");
    CHECK(Z8P_SMP_VETO_PROCESSOR == 3u && Z8P_SMP_VETO_AFFINITY == 4u &&
          Z8P_SMP_VETO_PRIORITY == 31u, "CPU2 Veto pin changed");
    CHECK(sizeof(z8p_control_t) <= 8192u, "control page > 8192 B");
    CHECK(sizeof(z8p_rtos_task_t) == 56u, "cre_tsk descriptor != 56 B");
    CHECK(Z8P_AF_FILE_MIN_FRAMES == 5u &&
          Z8P_AF_FILE_SEEN_FALLBACK == 60u &&
          Z8P_AF_FILE_GAP_MS == 10000u,
          "AF6B cadence is not 5 frames / 60 seen / 10 s");
    reset_probe_state();
    setup_ipu();
    make_crop_chain(yb, uvb);
    make_real_crop_result(result);
    z8p_test_cv = 10000000000ull;
    setup_crop_control(result, z8p_test_cv);
    snprintf(path, sizeof(path), "%s/Z8BR_CR1.BIN", outdir);
    remove(path);
    snprintf(path, sizeof(path), "%s/Z8BR_CR2.BIN", outdir);
    remove(path);
    snprintf(path, sizeof(path), "%s/Z8BR_CR3.BIN", outdir);
    remove(path);
    snprintf(path, sizeof(path), "%s/Z8BR_DUMP.BIN", outdir);
    remove(path);
    run_worker_bounded(5, 2000000000ull, result);
    {
        z8p_control_t *c = z8p_get_control();
        CHECK(c->crops_done == 0u && c->crop_attempts == 0u,
              "worker with dumps disabled burned crops_done/attempts=%u/%u",
              c->crops_done, c->crop_attempts);
        CHECK(c->crop_ok == 0u && c->crop_fail == 0u,
              "worker with dumps disabled changed crop_ok/fail=%u/%u",
              c->crop_ok, c->crop_fail);
        CHECK(!host_file_exists("Z8BR_CR1.BIN") &&
              !host_file_exists("Z8BR_CR2.BIN") &&
              !host_file_exists("Z8BR_CR3.BIN"),
              "worker wrote a crop container with dumps disabled");
        CHECK(!host_file_exists("Z8BR_DUMP.BIN"),
              "worker wrote Z8BR_DUMP.BIN with dump writes disabled");
        printf("worker crop/dump writes disabled PASS crops_done=%u "
               "attempts=%u dumps=%u\n", c->crops_done, c->crop_attempts,
               c->dumps);
    }

    /* The real Run #3 #3 head box is still capturable through the intact
     * z8p_crop_capture() entry point used by Part B (not by the worker). */
    reset_probe_state();
    setup_ipu();
    make_crop_chain(yb, uvb);
    make_real_crop_result(result);
    z8p_test_cv = 10000000000ull;
    setup_crop_control(result, z8p_test_cv);
    CHECK(z8p_crop_capture(1) == 1, "direct real-box CR1 capture failed");

    /* Parse the real-run-#3 box crop and require exact logits parity again. */
    {
        snprintf(path, sizeof(path), "%s/Z8BR_CR1.BIN", outdir);
        uint8_t *cr = read_file(path, Z8P_CROP_TOTAL, NULL);
        CHECK(*(const uint16_t *)(cr + Z8C_BOX_X) == 4385u &&
              *(const uint16_t *)(cr + Z8C_BOX_Y) == 2776u &&
              *(const uint16_t *)(cr + Z8C_BOX_W) == 234u &&
              *(const uint16_t *)(cr + Z8C_BOX_H) == 210u &&
              *(const uint16_t *)(cr + Z8C_BOX_SCORE) == 848u,
              "real box header mismatch");
        CHECK(*(const uint32_t *)(cr + Z8C_STATUS) == 0u &&
              *(const uint32_t *)(cr + Z8C_CHAIN_STATUS) == 0u,
              "real crop status/chain mismatch");
        CHECK(*(const uint32_t *)(cr + Z8C_CHAIN_IDX) == 0u &&
              *(const uint32_t *)(cr + Z8C_CHAIN_CH) == 1u &&
              *(const uint32_t *)(cr + Z8C_CHAIN_ROW) == 3u,
              "real crop selected chain mismatch");
        memcpy(got_logits, cr + Z8C_LOGITS, sizeof(got_logits));
        irc = z8ai_infer(z8_probe_slim_blob, Z8P_SLIM_BYTES,
                         cr + Z8P_CROP_RGB_OFF, ref_logits,
                         ref_scratch, sizeof(ref_scratch), NULL);
        maxdiff = 0u;
        if (irc == 0) {
            for (mi = 0u; mi < 82u; mi++) {
                int32_t d = got_logits[mi] - ref_logits[mi];
                uint32_t u = (uint32_t)(d < 0 ? -d : d);
                if (u > maxdiff) maxdiff = u;
            }
        }
        CHECK(irc == 0 && maxdiff == 0u,
              "real crop logits rc=%d max_abs_diff=%u", irc, maxdiff);
        printf("real box direct crop PASS crops_done=1 max_abs_diff=%u\n",
               maxdiff);

        snprintf(cpath, sizeof(cpath), "%s/crop_real", outdir);
        snprintf(jpath, sizeof(jpath), "%s/crop_real.json", outdir);
        snprintf(cmd, sizeof(cmd),
                 "\"%s\" \"%s\" \"%s\" --out \"%s\" --json \"%s\"",
                 python, parser, path, cpath, jpath);
        CHECK(system(cmd) == 0, "real crop parser failed: %s", cmd);
        json = read_file(jpath, 0, &json_len);
        json[json_len] = 0;
        CHECK(strstr((char *)json, "\"crop_status_name\": \"OK\"") != NULL,
              "real crop status");
        CHECK(strstr((char *)json, "\"verdict\": \"PASS\"") != NULL,
              "real crop verdict");
        CHECK(strstr((char *)json, "\"x\": 4385") != NULL &&
              strstr((char *)json, "\"y\": 2776") != NULL &&
              strstr((char *)json, "\"w\": 234") != NULL &&
              strstr((char *)json, "\"h\": 210") != NULL &&
              strstr((char *)json, "\"score\": 848") != NULL,
              "real crop parsed box mismatch");
        free(json);
        free(cr);
    }

    /* Diagnostic path: one chain-failure container, no crop slot burned.
     * Use slot 3 so the successful CR1 stays available for the static audit. */
    snprintf(path, sizeof(path), "%s/Z8BR_CR3.BIN", outdir);
    remove(path);
    snprintf(path, sizeof(path), "%s/Z8BR_CR2.BIN", outdir);
    remove(path);
    reset_probe_state();
    setup_crop_control(result, z8p_test_cv);
    memset(z8p_test_ctx, 0, sizeof(z8p_test_ctx));
    CHECK(z8p_crop_capture(3) == 0, "diagnostic capture must return 0");
    {
        z8p_control_t *c = z8p_get_control();
        CHECK(c->crops_done == 0u, "diagnostic burned crops_done=%u",
              c->crops_done);
        CHECK(c->crop_status[2] == Z8P_CROP_ERR_CHAIN, "diag status=%u",
              c->crop_status[2]);
        CHECK(c->crop_fail == 1u, "diag crop_fail=%u", c->crop_fail);
        CHECK(c->crop_diag_written == 1u, "diag_written=%u",
              c->crop_diag_written);
    }
    snprintf(path, sizeof(path), "%s/Z8BR_CR3.BIN", outdir);
    f = fopen(path, "rb");
    CHECK(f != NULL, "missing diagnostic %s", path);
    if (f) {
        long sz;
        fseek(f, 0, SEEK_END);
        sz = ftell(f);
        CHECK(sz == (long)Z8P_CROP_TOTAL, "CR3 diag size=%ld", sz);
        fclose(f);
    }
    snprintf(cpath, sizeof(cpath), "%s/crop_diag", outdir);
    snprintf(jpath, sizeof(jpath), "%s/crop_diag.json", outdir);
    snprintf(cmd, sizeof(cmd), "\"%s\" \"%s\" \"%s\" --out \"%s\" --json \"%s\"",
             python, parser, path, cpath, jpath);
    CHECK(system(cmd) == 0, "diagnostic parser failed: %s", cmd);
    json = read_file(jpath, 0, &json_len);
    json[json_len] = 0;
    CHECK(strstr((char *)json, "\"crc_ok\": true") != NULL, "diag CRC");
    CHECK(strstr((char *)json, "\"crop_status_name\": \"CHAIN\"") != NULL,
          "diag status name");
    CHECK(strstr((char *)json, "\"verdict\": \"DIAGNOSTIC\"") != NULL,
          "diag verdict");
    free(json);

    /* Second diagnostic must not write another card file or burn a slot. */
    CHECK(z8p_crop_capture(2) == 0, "second diagnostic must return 0");
    {
        z8p_control_t *c = z8p_get_control();
        CHECK(c->crops_done == 0u, "second diag burned crops_done=%u",
              c->crops_done);
        CHECK(c->crop_fail == 2u, "second diag crop_fail=%u", c->crop_fail);
        CHECK(c->crop_diag_written == 1u, "second diag flag=%u",
              c->crop_diag_written);
    }
    CHECK(!host_file_exists("Z8BR_CR2.BIN"),
          "second diagnostic must not write Z8BR_CR2.BIN");

    CHECK(z8p_crop_capture(4) == 0, "crop 4 should be rejected");
    CHECK(z8p_crop_capture(0) == 0, "crop 0 should be rejected");

    free(yb);
    free(uvb);
    free(ref);
    printf("crop v4 host PASS\n");
}


/* ------------------------------------------------------------------ */
/* Phase R2-Adapt: read-only People + live Bird multi-record probe      */
/* ------------------------------------------------------------------ */
/* The R4 coast test also proves ctx+0x4686..0x4688 is untouched, so the mock
 * DDR window must cover the full live post-processor context (0x4E90). */
#define B2_DDR_BYTES 0x800000u
static uint8_t g_b2_ddr[B2_DDR_BYTES] __attribute__((aligned(4096)));
static uint8_t g_b2_cap[Z8P_B2P_FILE_BYTES + 64] __attribute__((aligned(64)));
static uint8_t g_b2_file[Z8P_B2P_FILE_BYTES + 64] __attribute__((aligned(64)));

static uint8_t *b2_ddr(uint32_t off)
{
    return g_b2_ddr + off;
}

static void b2_setup(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    uint64_t mock = (uint64_t)(uintptr_t)g_b2_ddr;

    memset(c, 0, sizeof(*c));
    memset(g_b2_ddr, 0, sizeof(g_b2_ddr));
    z8p_test_cv = 1000000000ull;
    z8p_test_auto_tick = 0;
    c->magic = 0x5A385035u;
    c->version = Z8P_VERSION;
    c->cntfrq = 1000000000ull;
    c->current_el = 1;
    c->sctlr_el1 = 0xC5183Dull;
    c->midr_el1 = 0x410FD0B0ull;
    CHECK(z8p_b2_attach(c, g_b2_cap, g_b2_file, Z8P_B2P_CAP_BYTES,
                        mock, B2_DDR_BYTES) == 1, "b2 attach failed");
    /* R3 live-context aliases: the attach deliberately leaves the silicon
     * D[2]/AF-context VAs at 0 when a mock window is present. */
    c->b2p.d2_va = mock + 0x0500u;
    c->b2p.d0_va = mock + 0x0480u;
    c->b2p.af_ctx_va = mock + 0x0600u;
    put32le(b2_ddr(0x0500u + 0x44u), 1u);   /* D[2] AF active */
    put32le(b2_ddr(0x0480u + 0x04u), 6u);   /* D[0] Bird AF-area mode */
    /* Keep the runtime class table clear of the Bird context window. */
    c->b2p.class_table_va = (uint64_t)(uintptr_t)b2_ddr(0x0400u);
}

static void b2_make_people(uint8_t *r, uint32_t mode, uint32_t seq,
                           uint32_t mask, uint32_t valid, uint32_t count)
{
    uint8_t *rec;
    uint32_t i;

    memset(r, 0, 0x110u);
    put32le(r + 0x00u, mode);
    put32le(r + 0x04u, seq);
    r[0x08] = 1u;
    rec = r + 0x10u;
    put32le(rec + 0x00u, seq);
    put32le(rec + 0x04u, count);
    put32le(rec + 0x08u, 0x00010101u);
    put32le(rec + 0x10u, 2u);            /* type                               */
    put32le(rec + 0x14u, 1u);            /* class                              */
    put32le(rec + 0x18u, valid);
    put32le(rec + 0x1Cu, 777u);
    for (i = 0u; i < 6u; i++) {
        uint8_t *d = rec + 0x20u + 0x14u * i;
        if ((mask & (1u << i)) == 0u) continue;
        put16le(d + 0x00u, i + 1u);          /* descriptor id */
        put16le(d + 0x04u, (uint16_t)(100u + 10u * i));  /* cx */
        put16le(d + 0x06u, (uint16_t)(120u + 10u * i));  /* cy */
        put16le(d + 0x08u, (uint16_t)(20u + i));         /* w  */
        put16le(d + 0x0Au, (uint16_t)(10u + i));         /* h  */
        put16le(d + 0x0Cu, (uint16_t)(900u - i));        /* score */
        put16le(d + 0x0Eu, 0u);                          /* flag */
        put16le(d + 0x10u, 0u);                          /* aux */
    }
}

/* The exact Run #13 idle background placeholder:
 * class 6, valid 0, type 7 and a 684x684 P5 placeholder. */
static void b2_make_idle(uint8_t *r, uint32_t seq)
{
    uint8_t *rec;
    uint8_t *p5;

    memset(r, 0, 0x110u);
    put32le(r + 0x00u, 0u);
    put32le(r + 0x04u, seq);
    rec = r + 0x10u;
    put32le(rec + 0x04u, 1u);
    put32le(rec + 0x10u, 7u);            /* type  = 7 */
    put32le(rec + 0x14u, 6u);            /* class = 6 */
    put32le(rec + 0x18u, 0u);            /* valid = 0 */
    put32le(rec + 0x1Cu, 50u);
    p5 = rec + 0x20u + 5u * 0x14u;
    put16le(p5 + 0x00u, 0x36u);
    put16le(p5 + 0x04u, 342u);
    put16le(p5 + 0x06u, 342u);
    put16le(p5 + 0x08u, 684u);
    put16le(p5 + 0x0Au, 684u);
    put16le(p5 + 0x0Cu, 50u);
    put16le(p5 + 0x0Eu, 0u);
}

static uint32_t b2_people_mask(uint32_t slot)
{
    uint32_t off = Z8P_B2P_PEOPLE_OFF + slot * Z8P_B2P_PEOPLE_REC +
                   Z8P_B2P_P_PART_MASK;
    return (uint32_t)g_b2_cap[off] | ((uint32_t)g_b2_cap[off + 1u] << 8) |
           ((uint32_t)g_b2_cap[off + 2u] << 16) |
           ((uint32_t)g_b2_cap[off + 3u] << 24);
}

static uint32_t b2_popc(uint32_t v)
{
    uint32_t n = 0u;
    while (v != 0u) { n += (v & 1u); v >>= 1; }
    return n;
}

/* One Nikon Bird post-processor record at ctx + 0x1B38 + idx*0x100.
 * Six 0x14 descriptors at +0x20; P3 is the primary Bird box. */
static void b2_bird_record(uint8_t *ctx, uint32_t idx, uint32_t type,
                           uint32_t cls, uint32_t valid, uint32_t seq,
                           uint32_t p3_cx)
{
    uint8_t *rec = ctx + Z8P_B2P_BIRD_REC0_OFF + idx * Z8P_B2P_BIRD_REC_BYTES;
    uint8_t *d = rec + 0x20u + 3u * 0x14u;

    put32le(rec + 0x00u, seq);
    put32le(rec + 0x04u, 1u);
    put32le(rec + 0x08u, 0x00000001u);
    put32le(rec + 0x0Cu, 0u);
    put32le(rec + 0x10u, type);
    put32le(rec + 0x14u, cls);
    put32le(rec + 0x18u, valid);
    put32le(rec + 0x1Cu, 800u + idx);
    put16le(d + 0x00u, 4u);
    put16le(d + 0x04u, (uint16_t)p3_cx);
    put16le(d + 0x06u, (uint16_t)(200u + idx));
    put16le(d + 0x08u, 80u);
    put16le(d + 0x0Au, 60u);
    put16le(d + 0x0Cu, 800u);
    put16le(d + 0x0Eu, 0u);
}

static uint32_t b2_cand_u32(uint32_t rec, uint32_t off)
{
    uint32_t base = Z8P_B2P_CAND_OFF + rec * Z8P_B2P_CAND_REC + off;
    return (uint32_t)g_b2_cap[base] | ((uint32_t)g_b2_cap[base + 1u] << 8) |
           ((uint32_t)g_b2_cap[base + 2u] << 16) |
           ((uint32_t)g_b2_cap[base + 3u] << 24);
}

static uint64_t b2_cand_u64(uint32_t rec, uint32_t off)
{
    return (uint64_t)b2_cand_u32(rec, off) |
           ((uint64_t)b2_cand_u32(rec, off + 4u) << 32);
}

static void test_b2p_part_mask_and_idle(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    uint8_t *r = b2_ddr(0x0000u);
    uint8_t *af = b2_ddr(0x0200u);
    uint8_t *d;
    uint32_t i;

    b2_setup();
    memset(r, 0, 0x110u);
    for (i = 0u; i < 6u; i++) {
        d = r + 0x10u + 0x20u + 0x14u * i;
        put16le(d + 0x08u, 20u);
        put16le(d + 0x0Au, 10u);
        put16le(d + 0x0Eu, 0u);
    }
    /* P0 w=0, P3 h=0, P4 flag=1, P1 flag=1, P5 placeholder flag=1. */
    put16le(r + 0x10u + 0x20u + 0u * 0x14u + 0x08u, 0u);
    put16le(r + 0x10u + 0x20u + 3u * 0x14u + 0x0Au, 0u);
    put16le(r + 0x10u + 0x20u + 4u * 0x14u + 0x0Eu, 1u);
    put16le(r + 0x10u + 0x20u + 1u * 0x14u + 0x0Eu, 1u);
    put16le(r + 0x10u + 0x20u + 5u * 0x14u + 0x08u, 684u);
    put16le(r + 0x10u + 0x20u + 5u * 0x14u + 0x0Au, 684u);
    put16le(r + 0x10u + 0x20u + 5u * 0x14u + 0x0Eu, 1u);
    CHECK(z8p_b2_test_part_mask(r) == 0x04u,
          "b2 mask flag/w/h rule=0x%X", z8p_b2_test_part_mask(r));

    /* Clearing empty-slot flag=1 values must activate exactly those boxes. */
    put16le(r + 0x10u + 0x20u + 1u * 0x14u + 0x0Eu, 0u);
    put16le(r + 0x10u + 0x20u + 4u * 0x14u + 0x0Eu, 0u);
    CHECK(z8p_b2_test_part_mask(r) == 0x16u,
          "b2 mask after flag clear=0x%X", z8p_b2_test_part_mask(r));

    /* Real idle background placeholder: skipped before any slot policy. */
    b2_make_idle(r, 1u);
    put32le(af, 0x11223344u);
    z8p_b2_people_tap(r, af);
    CHECK(c->b2p.idle_bg_skipped == 1ull,
          "b2 idle_bg_skipped=%llu",
          (unsigned long long)c->b2p.idle_bg_skipped);
    CHECK(c->b2p.people_count == 0u, "b2 idle consumed a People slot");
    CHECK(c->b2p.people_used == 0u, "b2 idle set people_used=0x%X",
          c->b2p.people_used);
    CHECK(c->b2p.people_calls == 1ull && c->b2p.mode_counts[0] == 1u,
          "b2 idle call accounting calls=%llu mode0=%u",
          (unsigned long long)c->b2p.people_calls, c->b2p.mode_counts[0]);

    /* Same class/type but valid != 0 is a real frame, not an idle placeholder. */
    b2_make_people(r, 0u, 2u, 0x08u, 1u, 1u);
    put32le(r + 0x10u + 0x14u, 6u);
    put32le(r + 0x10u + 0x10u, 7u);
    z8p_b2_people_tap(r, af);
    CHECK(c->b2p.people_count == 1u,
          "b2 class6/valid1 frame was skipped (count=%u)",
          c->b2p.people_count);
    CHECK(c->b2p.idle_bg_skipped == 1ull, "b2 idle counter over-incremented");
    printf("B2 part-mask/idle-skip PASS mask=0x04/0x16 idle=1 used=0x%04X\n",
           c->b2p.people_used);
}

static void test_b2p_people(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    uint8_t *r = b2_ddr(0x0000u);
    uint8_t *af = b2_ddr(0x0200u);
    uint8_t before[0x110];
    uint8_t af_before[0x20];
    uint32_t i;

    test_b2p_part_mask_and_idle();
    b2_setup();
    put32le(af, 0x12345678u);
    memset(af + 4, 0x5A, 0x1Cu);

    /* 1. First baseline frame (mode 0 People, face P3 only). */
    b2_make_people(r, 0u, 1u, 0x08u, 1u, 1u);
    memcpy(before, r, sizeof(before));
    memcpy(af_before, af, sizeof(af_before));
    z8p_b2_people_tap(r, af);
    CHECK(c->b2p.people_calls == 1ull, "b2 people_calls=%llu",
          (unsigned long long)c->b2p.people_calls);
    CHECK(c->b2p.mode_counts[0] == 1u, "b2 mode0 count=%u",
          c->b2p.mode_counts[0]);
    CHECK(c->b2p.people_count == 1u, "b2 people_count=%u",
          c->b2p.people_count);
    CHECK(b2_people_mask(0u) == 0x08u, "b2 slot0 mask=0x%X",
          b2_people_mask(0u));
    CHECK(c->b2p.people_used == 0x0001u, "b2 used=0x%X", c->b2p.people_used);
    CHECK(memcmp(before, r, sizeof(before)) == 0, "people tap wrote result");
    CHECK(memcmp(af_before, af, sizeof(af_before)) == 0,
          "people tap wrote af_state");
    CHECK(c->b2p.lock == 0u, "b2 lock leaked after people tap");

    /* 2. 100 ms later: baseline 200 ms rate limit rejects it. */
    z8p_test_cv += 100000000ull;
    b2_make_people(r, 0u, 2u, 0x08u, 1u, 1u);
    z8p_b2_people_tap(r, af);
    CHECK(c->b2p.people_count == 1u, "b2 baseline 200 ms gap not enforced");

    /* 3. 300 ms after slot0: second baseline slot. */
    z8p_test_cv += 200000000ull;
    b2_make_people(r, 0u, 3u, 0x08u, 1u, 1u);
    z8p_b2_people_tap(r, af);
    CHECK(c->b2p.people_count == 2u, "b2 second baseline missing");
    CHECK(c->b2p.people_used == 0x0003u, "b2 used=0x%X", c->b2p.people_used);

    /* 4. Frame 3 fills slot 2 (informative, pc == 1). */
    z8p_test_cv += 320000000ull;
    b2_make_people(r, 0u, 4u, 0x08u, 1u, 1u);
    z8p_b2_people_tap(r, af);
    CHECK(c->b2p.people_count == 3u, "b2 slot2 not filled");

    /* 5. Fill slots 3..7 with face-only frames (pc == 1). */
    for (i = 3u; i < 8u; i++) {
        z8p_test_cv += 320000000ull;
        b2_make_people(r, 0u, 10u + i, 0x08u, 1u, 1u);
        z8p_b2_people_tap(r, af);
    }
    CHECK(c->b2p.people_count == 8u, "b2 info slots not full: %u",
          c->b2p.people_count);
    for (i = 2u; i < 8u; i++) {
        CHECK(b2_people_mask(i) == 0x08u, "b2 slot%u mask=0x%X", i,
              b2_people_mask(i));
    }

    /* 6. Another face-only frame must NOT consume slots 8..15. */
    z8p_test_cv += 320000000ull;
    b2_make_people(r, 0u, 30u, 0x08u, 1u, 1u);
    z8p_b2_people_tap(r, af);
    CHECK(c->b2p.people_count == 8u,
          "face-only frame crowded a reserved slot: %u", c->b2p.people_count);

    /* 7. Face + eye (pc == 2) enters reserved slot 8. */
    z8p_test_cv += 320000000ull;
    b2_make_people(r, 0u, 31u, 0x18u, 1u, 3u);
    z8p_b2_people_tap(r, af);
    CHECK(c->b2p.people_count == 9u, "b2 multi-part slot8 missing");
    CHECK(b2_people_mask(8u) == 0x18u, "b2 slot8 mask=0x%X",
          b2_people_mask(8u));

    /* 8. Fill 9..15 with face+eye frames. */
    for (i = 9u; i < 16u; i++) {
        z8p_test_cv += 320000000ull;
        b2_make_people(r, 0u, 40u + i, 0x18u, 1u, 3u);
        z8p_b2_people_tap(r, af);
    }
    CHECK(c->b2p.people_count == 16u, "b2 all slots not full: %u",
          c->b2p.people_count);
    CHECK(c->b2p.people_used == 0xFFFFu, "b2 used=0x%X",
          c->b2p.people_used);
    for (i = 8u; i < 16u; i++) {
        CHECK(b2_popc(b2_people_mask(i)) >= 2u,
              "b2 reserved slot%u has pc=%u", i,
              b2_popc(b2_people_mask(i)));
    }

    /* 9. A later face-only frame still cannot evict the reserved slots. */
    z8p_test_cv += 320000000ull;
    b2_make_people(r, 0u, 60u, 0x08u, 1u, 1u);
    z8p_b2_people_tap(r, af);
    CHECK(c->b2p.people_count == 16u, "b2 count changed on face-only frame");
    for (i = 8u; i < 16u; i++) {
        CHECK(b2_popc(b2_people_mask(i)) >= 2u,
              "b2 face-only evicted slot%u", i);
    }

    /* 10. A face + both eyes (pc == 3) upgrades the lowest reserved slot. */
    z8p_test_cv += 320000000ull;
    b2_make_people(r, 0u, 61u, 0x38u, 1u, 4u);
    z8p_b2_people_tap(r, af);
    {
        uint32_t n3 = 0u;
        for (i = 8u; i < 16u; i++) {
            if (b2_people_mask(i) == 0x38u) n3++;
        }
        CHECK(n3 == 1u, "b2 high-popcount upgrade missing (n=%u)", n3);
    }
    CHECK(c->b2p.people_count == 16u, "b2 upgrade changed count");
    CHECK(c->b2p.people_multi == 9u, "b2 people_multi=%u",
          c->b2p.people_multi);
    CHECK(c->b2p.people_valid == 17u, "b2 people_valid=%u",
          c->b2p.people_valid);

    /* 11. Empty part set at count 16 is not captured. */
    z8p_test_cv += 320000000ull;
    b2_make_people(r, 1u, 62u, 0x00u, 0u, 0u);
    z8p_b2_people_tap(r, af);
    CHECK(c->b2p.people_count == 16u, "b2 empty frame changed count");
    CHECK(c->b2p.mode_counts[1] == 1u, "b2 animal mode count=%u",
          c->b2p.mode_counts[1]);

    /* 12. Bird mode=2 is never a People record, even with active boxes. */
    z8p_test_cv += 320000000ull;
    b2_make_people(r, 2u, 63u, 0x38u, 1u, 4u);
    z8p_b2_people_tap(r, af);
    CHECK(c->b2p.people_count == 16u, "b2 Bird frame consumed a People slot");
    CHECK(c->b2p.mode_counts[2] == 1u, "b2 Bird mode count=%u",
          c->b2p.mode_counts[2]);

    /* 13. Idle placeholder is counted and skipped, never captured. */
    z8p_test_cv += 320000000ull;
    b2_make_idle(r, 64u);
    z8p_b2_people_tap(r, af);
    CHECK(c->b2p.idle_bg_skipped == 1ull, "b2 idle skip=%llu",
          (unsigned long long)c->b2p.idle_bg_skipped);
    CHECK(c->b2p.people_count == 16u, "b2 idle changed count");

    /* 14. Pointer rejection: misaligned, outside window, NULL. */
    z8p_test_cv += 320000000ull;
    z8p_b2_people_tap(b2_ddr(0x101u), af);
    z8p_b2_people_tap((const uint8_t *)(uintptr_t)0x1234u, af);
    z8p_b2_people_tap(NULL, af);
    CHECK(c->b2p.people_calls == 25ull,
          "b2 people_calls after rejects=%llu",
          (unsigned long long)c->b2p.people_calls);
    CHECK(c->b2p.mode_counts[7] == 2u, "b2 invalid-mode count=%u",
          c->b2p.mode_counts[7]);

    /* 15. Re-entrancy: a busy lock drops the sample, never blocks. */
    z8p_test_cv += 320000000ull;
    c->b2p.lock = 1u;
    b2_make_people(r, 0u, 70u, 0x38u, 1u, 4u);
    z8p_b2_people_tap(r, af);
    CHECK(c->b2p.people_count == 16u, "b2 captured while lock busy");
    CHECK(c->b2p.lock == 1u, "b2 tap released a foreign lock");
    CHECK(z8p_b2_try_lock(c) == 0, "try_lock acquired a busy lock");
    z8p_b2_unlock(c);
    CHECK(c->b2p.lock == 0u, "unlock failed");
    CHECK(z8p_b2_try_lock(c) == 1 && c->b2p.lock == 1u,
          "try_lock free path failed");
    z8p_b2_unlock(c);

    /* 16. Metadata: slot0 carries mode/seq/mask and an exact rec0 copy. */
    {
        uint32_t base = Z8P_B2P_PEOPLE_OFF;
        uint32_t mode = (uint32_t)g_b2_cap[base + 4u] |
                        ((uint32_t)g_b2_cap[base + 5u] << 8) |
                        ((uint32_t)g_b2_cap[base + 6u] << 16) |
                        ((uint32_t)g_b2_cap[base + 7u] << 24);
        CHECK(mode == 0u, "b2 slot0 mode=%u", mode);
        CHECK(c->b2p.people_seq >= 16u, "b2 people_seq=%u",
              c->b2p.people_seq);
        CHECK(Z8P_B2P_CAND_HOOK_VA == 0x410F2F38ull,
              "b2 cand hook VA constant=0x%llX",
              (unsigned long long)Z8P_B2P_CAND_HOOK_VA);
    }

    /* 17. The runtime class table is read from poll as soon as L2 is live. */
    for (i = 0u; i < Z8P_B2P_CLASS_WORDS; i++) {
        put32le(b2_ddr(0x0400u) + 4u * i, 0xA0000000u + i);
    }
    c->l2.table_done = 1u;
    z8p_test_cv += 300000000ull;
    (void)z8p_b2_poll(c);
    CHECK(c->b2p.class_table_valid == 1u, "b2 class table not read");
    CHECK(c->b2p.class_table_reads == 1u, "b2 class reads=%u",
          c->b2p.class_table_reads);
    CHECK(c->b2p.class_table[0] == 0xA0000000u &&
          c->b2p.class_table[14] == 0xA000000Eu, "b2 class table values");

    printf("B2 people tap PASS calls=%llu count=%u nonzero_hits=%llu "
           "idle=%llu multi=%u valid=%u used=0x%04X\n",
           (unsigned long long)c->b2p.people_calls, c->b2p.people_count,
           (unsigned long long)c->b2p.people_nonzero_hits,
           (unsigned long long)c->b2p.idle_bg_skipped,
           c->b2p.people_multi, c->b2p.people_valid, c->b2p.people_used);
}

static void test_b2p_cand(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    uint8_t *ctx = b2_ddr(0x0800u);
    uint8_t before[Z8P_B2P_BIRD_BYTES];
    uint32_t i;

    /* Keep the People captures from test_b2p_people: the serialization test
     * requires both record classes in one container. */
    put32le(ctx + Z8P_B2P_BIRD_SEQ_OFF, 0x00000099u);

    /* Baseline single Bird: rec0 only, one active P3 box, alias count 0. */
    memset(ctx + Z8P_B2P_BIRD_REC0_OFF, 0, Z8P_B2P_BIRD_BYTES);
    b2_bird_record(ctx, 0u, 2u, 1u, 1u, 1u, 500u);
    memcpy(before, ctx + Z8P_B2P_BIRD_REC0_OFF, sizeof(before));
    z8p_b2_cand_tap(ctx, 0u, 2u, NULL, NULL);
    CHECK(c->b2p.cand_calls == 1ull, "b2 cand_calls=%llu",
          (unsigned long long)c->b2p.cand_calls);
    CHECK(c->b2p.cand_count == 1u, "b2 cand_count=%u", c->b2p.cand_count);
    CHECK(b2_cand_u32(0u, Z8P_B2P_C_ACTIVE) == 1u,
          "b2 active=%u", b2_cand_u32(0u, Z8P_B2P_C_ACTIVE));
    CHECK(b2_cand_u32(0u, Z8P_B2P_C_DISTINCT) == 1u,
          "b2 distinct=%u", b2_cand_u32(0u, Z8P_B2P_C_DISTINCT));
    CHECK(b2_cand_u32(0u, Z8P_B2P_C_RECORDS) == 1u,
          "b2 records=%u", b2_cand_u32(0u, Z8P_B2P_C_RECORDS));
    CHECK(b2_cand_u32(0u, Z8P_B2P_C_PRIMARY) == 0u,
          "b2 primary=%u", b2_cand_u32(0u, Z8P_B2P_C_PRIMARY));
    CHECK(b2_cand_u32(0u, Z8P_B2P_C_MODE) == 2u, "b2 mode mismatch");
    CHECK(b2_cand_u32(0u, Z8P_B2P_C_COUNT) == 0u, "b2 alias count mismatch");
    CHECK(b2_cand_u32(0u, Z8P_B2P_C_SEQ) == 0x99u, "b2 ctx seq mismatch");
    CHECK(b2_cand_u64(0u, Z8P_B2P_C_CTX_VA) == (uint64_t)(uintptr_t)ctx,
          "b2 ctx VA mismatch");
    CHECK(b2_cand_u64(0u, Z8P_B2P_C_CONTAINER_VA) ==
          (uint64_t)(uintptr_t)(ctx + Z8P_B2P_BIRD_REC0_OFF),
          "b2 raw VA mismatch");
    CHECK(memcmp(before, ctx + Z8P_B2P_BIRD_REC0_OFF, sizeof(before)) == 0,
          "cand tap wrote the Nikon ctx");
    CHECK(c->b2p.lock == 0u, "b2 cand lock leaked");
    CHECK(Z8P_B2P_CAND_HOOK_VA == 0x410F2F38ull,
          "b2 cand hook VA constant missing");

    /* 200 ms later: the 400 ms candidate gap rejects it. */
    z8p_test_cv += 200000000ull;
    z8p_b2_cand_tap(ctx, 0u, 2u, NULL, NULL);
    CHECK(c->b2p.cand_count == 1u, "b2 cand 400 ms gap not enforced");

    /* Baseline slot 1 after 400 ms. */
    z8p_test_cv += 400000000ull;
    z8p_b2_cand_tap(ctx, 0u, 2u, NULL, NULL);
    CHECK(c->b2p.cand_count == 2u, "b2 cand baseline slot1 missing");

    /* A single-bird frame can never take a multi-reserved slot. */
    z8p_test_cv += 400000000ull;
    z8p_b2_cand_tap(ctx, 0u, 2u, NULL, NULL);
    CHECK(c->b2p.cand_count == 2u,
          "single-bird frame crowded a reserved cand slot");

    /* Three distinct Bird boxes (rec0 + two aliases) enter slot 2; an
     * oversized alias count is clamped to the 8-record window. */
    memset(ctx + Z8P_B2P_BIRD_REC0_OFF, 0, Z8P_B2P_BIRD_BYTES);
    b2_bird_record(ctx, 0u, 2u, 1u, 1u, 2u, 500u);
    b2_bird_record(ctx, 1u, 2u, 1u, 1u, 3u, 640u);
    b2_bird_record(ctx, 2u, 7u, 1u, 1u, 4u, 760u);
    z8p_test_cv += 400000000ull;
    z8p_b2_cand_tap(ctx, 99u, 2u, NULL, NULL);
    CHECK(c->b2p.cand_count == 3u, "b2 multi slot2 missing");
    CHECK(b2_cand_u32(2u, Z8P_B2P_C_COUNT) == 7u,
          "b2 alias count not clamped: %u", b2_cand_u32(2u, Z8P_B2P_C_COUNT));
    CHECK(b2_cand_u32(2u, Z8P_B2P_C_RECORDS) == 8u,
          "b2 records=%u", b2_cand_u32(2u, Z8P_B2P_C_RECORDS));
    CHECK(b2_cand_u32(2u, Z8P_B2P_C_ACTIVE) == 3u,
          "b2 active=%u", b2_cand_u32(2u, Z8P_B2P_C_ACTIVE));
    CHECK(b2_cand_u32(2u, Z8P_B2P_C_DISTINCT) == 3u,
          "b2 distinct=%u", b2_cand_u32(2u, Z8P_B2P_C_DISTINCT));
    CHECK(b2_cand_u32(2u, Z8P_B2P_C_PRIMARY) == 0u,
          "b2 primary=%u", b2_cand_u32(2u, Z8P_B2P_C_PRIMARY));

    /* Fill slots 3..7 with three-distinct frames. */
    for (i = 3u; i < 8u; i++) {
        z8p_test_cv += 400000000ull;
        z8p_b2_cand_tap(ctx, 2u, 2u, NULL, NULL);
        CHECK(c->b2p.cand_count == i + 1u, "b2 multi slot%u missing", i);
        CHECK(b2_cand_u32(i, Z8P_B2P_C_DISTINCT) == 3u,
              "b2 slot%u distinct=%u", i,
              b2_cand_u32(i, Z8P_B2P_C_DISTINCT));
    }
    CHECK(c->b2p.cand_count == 8u, "b2 cand full=%u", c->b2p.cand_count);

    /* A 9th multi frame is dropped: the array is a hard 8 slots. */
    z8p_test_cv += 400000000ull;
    z8p_b2_cand_tap(ctx, 2u, 2u, NULL, NULL);
    CHECK(c->b2p.cand_count == 8u, "b2 cand overflow");

    /* mode != 2 never reaches the tap (no counter, no capture). */
    {
        uint32_t calls = (uint32_t)c->b2p.cand_calls;
        z8p_b2_cand_tap(ctx, 2u, 0u, NULL, NULL);
        z8p_b2_cand_tap(ctx, 2u, 1u, NULL, NULL);
        CHECK(c->b2p.cand_calls == calls, "b2 non-Bird cand tap counted");
        CHECK(c->b2p.cand_count == 8u, "b2 non-Bird cand tap captured");
    }

    /* No active/non-Bird records never produce a candidate. */
    {
        uint8_t *save = (uint8_t *)malloc(Z8P_B2P_BIRD_BYTES);
        CHECK(save != NULL, "b2 save alloc");
        if (save != NULL) {
            memcpy(save, ctx + Z8P_B2P_BIRD_REC0_OFF, Z8P_B2P_BIRD_BYTES);
            memset(ctx + Z8P_B2P_BIRD_REC0_OFF, 0, Z8P_B2P_BIRD_BYTES);
            b2_bird_record(ctx, 0u, 2u, 6u, 0u, 5u, 900u);
            z8p_b2_cand_tap(ctx, 0u, 2u, NULL, NULL);
            CHECK(c->b2p.cand_count == 8u, "b2 non-candidate captured");
            CHECK(c->b2p.cand_active_last == 1u,
                  "b2 active_last=%u", c->b2p.cand_active_last);
            CHECK(c->b2p.cand_distinct_last == 0u,
                  "b2 distinct_last=%u", c->b2p.cand_distinct_last);
            memcpy(ctx + Z8P_B2P_BIRD_REC0_OFF, save, Z8P_B2P_BIRD_BYTES);
            free(save);
        }
    }

    /* Pointer rejection + try_lock. */
    z8p_test_cv += 400000000ull;
    z8p_b2_cand_tap(ctx + 1, 2u, 2u, NULL, NULL);
    z8p_b2_cand_tap((const uint8_t *)(uintptr_t)0x10u, 2u, 2u, NULL, NULL);
    z8p_b2_cand_tap(NULL, 2u, 2u, NULL, NULL);
    CHECK(c->b2p.cand_calls == 15ull,
          "b2 cand_calls=%llu", (unsigned long long)c->b2p.cand_calls);
    c->b2p.lock = 1u;
    z8p_b2_cand_tap(ctx, 2u, 2u, NULL, NULL);
    CHECK(c->b2p.cand_count == 8u, "b2 cand captured while locked");
    c->b2p.lock = 0u;
    printf("B2 cand tap PASS calls=%llu count=%u hook=0x%llX\n",
           (unsigned long long)c->b2p.cand_calls, c->b2p.cand_count,
           (unsigned long long)Z8P_B2P_CAND_HOOK_VA);
}

static void test_b2p_serialize(const char *parser, const char *python,
                               const char *outdir)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    char path[2048], json[2048], cmd[8192];
    FILE *f;
    long n;
    char *text;
    int rc;

    CHECK(c->b2p.people_count == 16u && c->b2p.cand_count == 8u,
          "b2 serialize precondition people=%u cand=%u",
          c->b2p.people_count, c->b2p.cand_count);
    CHECK(z8p_b2_write(c) == 1, "b2 write failed");
    snprintf(path, sizeof(path), "%s/Z8BR_B2P.BIN", outdir);
    f = fopen(path, "rb");
    CHECK(f != NULL, "missing %s", path);
    if (f == NULL) return;
    fseek(f, 0, SEEK_END);
    n = ftell(f);
    fclose(f);
    CHECK(n == (long)Z8P_B2P_FILE_BYTES, "b2 file %ld B (want %u)", n,
          Z8P_B2P_FILE_BYTES);

    snprintf(json, sizeof(json), "%s/b2_parse.json", outdir);
    snprintf(cmd, sizeof(cmd), "%s %s \"%s\" --json \"%s\"",
             python, parser, path, json);
    rc = system(cmd);
    CHECK(rc == 0, "parse_b2p failed rc=%d: %s", rc, cmd);

    f = fopen(json, "rb");
    CHECK(f != NULL, "missing b2 JSON");
    if (f == NULL) return;
    fseek(f, 0, SEEK_END);
    n = ftell(f);
    rewind(f);
    text = (char *)malloc((size_t)n + 1u);
    if (text == NULL) return;
    if (fread(text, 1, (size_t)n, f) != (size_t)n) {
        fprintf(stderr, "read b2 json\n");
        exit(2);
    }
    text[n] = 0;
    fclose(f);
    CHECK(strstr(text, "\"magic\": \"Z8BRB2P6\"") != NULL, "b2 magic");
    CHECK(strstr(text, "\"crc32_ok\": true") != NULL, "b2 crc_ok");
    CHECK(strstr(text, "\"people_snaps_count\": 16") != NULL,
          "b2 people count json");
    CHECK(strstr(text, "\"cand_snaps_count\": 8") != NULL,
          "b2 cand count json");
    CHECK(strstr(text, "\"class_table_valid\": 1") != NULL,
          "b2 class table valid json");
    CHECK(strstr(text, "2684354560") != NULL, "b2 class table value missing");
    CHECK(strstr(text, "\"idle_bg_skipped\": 1") != NULL,
          "b2 idle skip json");
    CHECK(strstr(text, "\"cand_hook_va\": 1091514168") != NULL,
          "b2 hook VA json");
    CHECK(strstr(text, "\"people_used\": 65535") != NULL,
          "b2 people_used json");
    CHECK(strstr(text, "\"people_multi\": 9") != NULL,
          "b2 people_multi json");
    CHECK(strstr(text, "\"active_count\": 3") != NULL,
          "b2 active count missing");
    CHECK(strstr(text, "\"distinct_count\": 3") != NULL,
          "b2 distinct count missing");
    CHECK(strstr(text, "\"alias_count\": 7") != NULL,
          "b2 clamped alias count missing");
    CHECK(strstr(text, "\"r3\"") != NULL, "b2 R3 section missing");
    CHECK(strstr(text, "\"magic\": \"Z8R5REID\"") != NULL,
          "b2 R3 magic missing");
    CHECK(strstr(text, "\"land5_runs\": 0") != NULL,
          "b2 R3 land5 runs missing");
    CHECK(strstr(text, "\"hist_count\"") != NULL,
          "b2 R3 histogram telemetry missing");
    CHECK(strstr(text, "\"p3_ptr_before\"") != NULL,
          "b2 R3 consumer P3 telemetry missing");
    free(text);

    /* CRC corruption must be rejected by the standalone parser. */
    {
        uint8_t *buf = (uint8_t *)malloc(Z8P_B2P_FILE_BYTES);
        long got;
        char bad[2048];
        FILE *src = fopen(path, "rb");
        CHECK(src != NULL && buf != NULL, "b2 corrupt setup");
        if (src != NULL && buf != NULL) {
            got = (long)fread(buf, 1, Z8P_B2P_FILE_BYTES, src);
            fclose(src);
            CHECK(got == (long)Z8P_B2P_FILE_BYTES, "b2 reread");
            buf[Z8P_B2P_PEOPLE_OFF + 0x100] ^= 0xA5u;
            snprintf(bad, sizeof(bad), "%s/Z8BR_B2P_bad.BIN", outdir);
            f = fopen(bad, "wb");
            if (f != NULL) {
                fwrite(buf, 1, Z8P_B2P_FILE_BYTES, f);
                fclose(f);
            }
            snprintf(cmd, sizeof(cmd), "%s %s \"%s\" > /dev/null 2>&1",
                     python, parser, bad);
            rc = system(cmd);
            CHECK(rc != 0, "parser accepted a corrupt CRC (rc=%d)", rc);
        }
        free(buf);
    }
    printf("B2 serialization + parse_b2p round-trip PASS bytes=%u\n",
           Z8P_B2P_FILE_BYTES);
}



/* ------------------------------------------------------------------ */
/* Phase R3: Sticky Multi-Bird ReID, 24-bin histogram, land5 shadow     */
/* ------------------------------------------------------------------ */
static uint8_t *b2_r3_ctx(void)
{
    return b2_ddr(0x0800u);
}

static uint32_t b2_r3_get32(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static uint16_t b2_r3_get16(const uint8_t *p)
{
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static void b2_r3_clear_ctx(uint32_t header_seq)
{
    uint8_t *ctx = b2_r3_ctx();
    memset(ctx + Z8P_B2P_BIRD_MODE_OFF, 0,
           0x10u + 7u * Z8P_B2P_BIRD_REC_BYTES);
    put32le(ctx + Z8P_B2P_BIRD_SEQ_OFF, header_seq);
}

/* One Bird record with an optional strong P3 eye/head box. */
static void b2_r3_bird(uint8_t *ctx, uint32_t idx, uint32_t header_seq,
                       uint32_t type, uint32_t cls, uint32_t valid,
                       uint32_t score, uint32_t eye, uint32_t cx,
                       uint32_t cy, uint32_t w, uint32_t h, uint32_t pscore)
{
    uint8_t *rec = ctx + Z8P_B2P_BIRD_REC0_OFF +
                   (uint64_t)idx * Z8P_B2P_BIRD_REC_BYTES;
    uint8_t *d = rec + 0x20u + 3u * 0x14u;

    put32le(rec + 0x00u, header_seq);
    put32le(rec + 0x04u, 1u);
    put32le(rec + 0x08u, 1u);
    put32le(rec + 0x0Cu, 0u);
    put32le(rec + 0x10u, type);
    put32le(rec + 0x14u, cls);
    put32le(rec + 0x18u, valid);
    put32le(rec + 0x1Cu, score);
    put32le(rec + 0xF0u, 0xA0000000u + idx);   /* untouched-region marker */
    memset(d, 0, 0x14u);
    if (eye != 0u) {
        put16le(d + 0x00u, 4u);
        put16le(d + 0x04u, (uint16_t)cx);
        put16le(d + 0x06u, (uint16_t)cy);
        put16le(d + 0x08u, (uint16_t)w);
        put16le(d + 0x0Au, (uint16_t)h);
        put16le(d + 0x0Cu, (uint16_t)pscore);
        put16le(d + 0x0Eu, 0u);
    } else {
        put16le(d + 0x0Eu, 1u);        /* inactive placeholder */
    }
}

/* People/Animal result with one real 0x60 face box at P3. */
static void b2_r3_people_face(uint8_t *r, uint32_t mode, uint32_t seq,
                              uint32_t cx, uint32_t cy, uint32_t w,
                              uint32_t h, uint32_t score)
{
    uint8_t *d;
    b2_make_people(r, mode, seq, 0x08u, 1u, 1u);
    d = r + 0x10u + 0x20u + 0u * 0x14u;
    put16le(d + 0x00u, 1u);
    put16le(d + 0x04u, (uint16_t)cx);
    put16le(d + 0x06u, (uint16_t)cy);
    put16le(d + 0x08u, (uint16_t)w);
    put16le(d + 0x0Au, (uint16_t)h);
    put16le(d + 0x0Cu, (uint16_t)score);
    put16le(d + 0x0Eu, 0u);
}

static void b2_r3_set_afctx(uint64_t consumer_va)
{
    put32le(b2_ddr(0x0600u + 0x88u), (uint32_t)(consumer_va & 0xFFFFFFFFu));
    put32le(b2_ddr(0x0600u + 0x8Cu), (uint32_t)(consumer_va >> 32));
}

static void b2_r3_seed_consumer(uint64_t va, uint32_t cx, uint32_t cy,
                                uint32_t w, uint32_t h, uint32_t score)
{
    uint32_t i;
    uint64_t off = va - (uint64_t)(uintptr_t)b2_ddr(0u);
    const uint32_t vals[6] = {cx, cy, w, h, score, 0u};
    for (i = 0u; i < 6u; i++) {
        g_b2_ddr[off + 0x7Cu + 2u * i] = (uint8_t)(vals[i] & 0xFFu);
        g_b2_ddr[off + 0x7Cu + 2u * i + 1u] =
            (uint8_t)((vals[i] >> 8) & 0xFFu);
    }
}

/* Fill an RGB 48x48 tile with a deterministic skin-like gradient. */
static void b2_r3_fill_rgb(uint8_t *rgb)
{
    uint32_t y, x;
    for (y = 0u; y < 48u; y++) {
        for (x = 0u; x < 48u; x++) {
            uint32_t o = (y * 48u + x) * 3u;
            rgb[o + 0u] = (uint8_t)(150u + (x * 2u + y) % 60u);
            rgb[o + 1u] = (uint8_t)(110u + (x + y * 2u) % 50u);
            rgb[o + 2u] = (uint8_t)(90u + (x * 3u + y) % 40u);
        }
    }
}

static void test_b2p_r3_hist24(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    uint16_t orange[24], green[24];
    uint8_t sy[64u * 64u], suv[64u * 32u];
    uint8_t *yb, *uvb;
    uint32_t i, sum, l1, n;
    const uint32_t ylen = 1024u * 680u;
    const uint32_t uvlen = 1024u * 340u;

    /* Flat 64x64 NV12: orange (high Cr) vs green (low Cr). */
    memset(sy, 140, sizeof(sy));
    memset(suv, 96, sizeof(suv));
    for (i = 0u; i < sizeof(suv); i += 2u) suv[i + 1u] = 180u;
    n = z8p_b2_hist24_nv12(sy, suv, 64u, 64u, 64u, 32u, 32u, 48u, 48u,
                           orange);
    CHECK(n != 0u, "hist24 orange returned 0");
    sum = 0u;
    for (i = 0u; i < 24u; i++) sum += orange[i];
    CHECK(sum == 256u, "hist24 orange sum=%u", sum);
    CHECK(orange[4] == 128u, "hist24 orange Y bin=%u", orange[4]);
    CHECK(orange[14] == 128u, "hist24 orange CbCr bin=%u", orange[14]);

    memset(sy, 110, sizeof(sy));
    memset(suv, 80, sizeof(suv));
    for (i = 0u; i < sizeof(suv); i += 2u) suv[i + 1u] = 70u;
    n = z8p_b2_hist24_nv12(sy, suv, 64u, 64u, 64u, 32u, 32u, 48u, 48u,
                           green);
    CHECK(n != 0u, "hist24 green returned 0");
    sum = 0u;
    for (i = 0u; i < 24u; i++) sum += green[i];
    CHECK(sum == 256u, "hist24 green sum=%u", sum);
    CHECK(green[3] == 128u, "hist24 green Y bin=%u", green[3]);
    CHECK(green[13] == 128u, "hist24 green CbCr bin=%u", green[13]);
    l1 = 0u;
    for (i = 0u; i < 24u; i++) {
        l1 += (orange[i] > green[i]) ? (orange[i] - green[i])
                                     : (green[i] - orange[i]);
    }
    CHECK(l1 >= 480u, "hist24 orange/green L1=%u", l1);
    CHECK(z8p_b2_hist24_nv12(NULL, suv, 64u, 64u, 64u, 32u, 32u, 48u, 48u,
                             green) == 0u, "hist24 accepted NULL");
    CHECK(z8p_b2_hist24_nv12(sy, suv, 32u, 64u, 64u, 32u, 32u, 48u, 48u,
                             green) == 0u, "hist24 accepted short stride");

    /* CPU1 worker path over the live 1024x680 preview chain. */
    yb = (uint8_t *)aligned_alloc(64u, ylen);
    uvb = (uint8_t *)aligned_alloc(64u, uvlen);
    CHECK(yb != NULL && uvb != NULL, "hist chain alloc");
    if (yb != NULL && uvb != NULL) {
        memset(yb, 140, ylen);
        memset(uvb, 96, uvlen);
        for (i = 0u; i < uvlen; i += 2u) uvb[i + 1u] = 180u;
        b2_setup();
        g_span_lo = 0u; g_span_hi = 0u;
        span_cover(yb, ylen);
        span_cover(uvb, uvlen);
        make_crop_chain(yb, uvb);
        c->b2p.hist_req.box[0][0] = 1378u;   /* full-frame target */
        c->b2p.hist_req.box[0][1] = 918u;
        c->b2p.hist_req.box[0][2] = 2756u;
        c->b2p.hist_req.box[0][3] = 1836u;
        c->b2p.hist_req.count = 1u;
        c->b2p.hist_req.cv = z8p_test_cv;
        c->b2p.hist_req.seq = 2u;
        c->b2p.hist_req.ready = 1u;
        CHECK(z8p_b2_hist_task(c) == 1, "hist task returned 0");
        CHECK(c->b2p.hist_out.valid == 1u &&
              c->b2p.hist_out.count == 1u, "hist out valid=%u count=%u",
              c->b2p.hist_out.valid, c->b2p.hist_out.count);
        CHECK((c->b2p.hist_out.seq & 1u) == 0u, "hist out seq=%u",
              c->b2p.hist_out.seq);
        sum = 0u;
        for (i = 0u; i < 24u; i++) sum += c->b2p.hist_out.bins[0][i];
        CHECK(sum == 256u, "hist task bin sum=%u", sum);
        CHECK(c->b2p.hist_req.ready == 0u, "hist request not consumed");
    }
    free(yb);
    free(uvb);
    printf("R3 24-bin YUV histogram PASS orange/green L1=%u sum=256\n", l1);
}

static void test_b2p_r3_reid_lock_prediction(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    const uint32_t seq = 0x1234u;
    uint8_t *ctx;
    int32_t first_cx, first_vx;

    b2_setup();
    ctx = b2_r3_ctx();
    b2_r3_clear_ctx(seq);
    b2_r3_bird(ctx, 0u, seq, 2u, 1u, 1u, 900u, 1u, 1000u, 900u,
               300u, 200u, 900u);
    z8p_b2_cand_tap(ctx, 0u, 2u, NULL, NULL);
    CHECK(c->b2p.reid.locked == 1u, "reid did not lock");
    CHECK(c->b2p.reid.locks == 1ull, "reid locks=%llu",
          (unsigned long long)c->b2p.reid.locks);
    CHECK(c->b2p.reid.body_w == 300u && c->b2p.reid.body_h == 200u,
          "reid body=%ux%u", c->b2p.reid.body_w, c->b2p.reid.body_h);
    CHECK(c->b2p.reid.cx == 1000 && c->b2p.reid.cy == 900,
          "reid centre=(%d,%d)", c->b2p.reid.cx, c->b2p.reid.cy);
    CHECK(c->b2p.hist_req.ready == 1u && c->b2p.hist_req.count >= 1u,
          "reid did not publish a histogram request");
    CHECK(c->b2p.cand_count == 1u, "reid baseline cand missing");

    first_cx = c->b2p.reid.cx;
    z8p_test_cv += 100000000ull;
    b2_r3_bird(ctx, 0u, seq, 2u, 1u, 1u, 900u, 1u, 1100u, 900u,
               300u, 200u, 900u);
    z8p_b2_cand_tap(ctx, 0u, 2u, NULL, NULL);
    first_vx = c->b2p.reid.vx;
    CHECK(c->b2p.reid.locked == 1u && c->b2p.reid.last_k == 0u,
          "reid lost the rec0 track");
    CHECK(first_vx > 0, "reid vx=%d after +100 px", first_vx);
    CHECK(c->b2p.reid.cx > first_cx && c->b2p.reid.cx < 1100,
          "reid alpha-beta cx=%d (first=%d)", c->b2p.reid.cx, first_cx);
    CHECK(c->b2p.reid.px >= 1000, "reid prediction px=%d", c->b2p.reid.px);

    z8p_test_cv += 100000000ull;
    b2_r3_bird(ctx, 0u, seq, 2u, 1u, 1u, 900u, 1u, 1200u, 900u,
               300u, 200u, 900u);
    z8p_b2_cand_tap(ctx, 0u, 2u, NULL, NULL);
    CHECK(c->b2p.reid.vx > first_vx, "reid vx did not accelerate (%d -> %d)",
          first_vx, c->b2p.reid.vx);

    /* 180 ms coast: a corrupt rec0 keeps the lock (and is actively repaired
     * by FIX #2), then the stale-source timeout releases it. */
    z8p_test_cv += 100000000ull;
    put32le(ctx + Z8P_B2P_BIRD_REC0_OFF + 0x00u, seq ^ 0xFFFFu);
    z8p_b2_cand_tap(ctx, 0u, 2u, NULL, NULL);
    CHECK(c->b2p.reid.locked == 1u && c->b2p.reid.releases == 0ull,
          "reid released inside the 180 ms coast");
    CHECK(c->b2p.reid.saved_valid == 1u,
          "reid lost the saved prototype inside the coast");
    /* Keep rec0 stale across the timeout: the source is now >180 ms old. */
    put32le(ctx + Z8P_B2P_BIRD_REC0_OFF + 0x00u, seq ^ 0xFFFFu);
    z8p_test_cv += 500000000ull;
    z8p_b2_cand_tap(ctx, 0u, 2u, NULL, NULL);
    CHECK(c->b2p.reid.locked == 0u, "reid still locked after coast");
    CHECK(c->b2p.reid.releases >= 1ull, "reid releases=%llu",
          (unsigned long long)c->b2p.reid.releases);
    CHECK(c->b2p.reid.hist_ready == 0u, "reid hist survived release");
    CHECK(c->b2p.reid.saved_valid == 0u && c->b2p.reid.proto_valid == 0u,
          "reid kept coast/proto state after release");
    printf("R3 Sticky ReID lock/alpha-beta/coast PASS locks=1 vx=%d "
           "coast_holds=%llu\n", first_vx,
           (unsigned long long)c->b2p.reid.coast_holds);
}

static void test_b2p_r3_swap_alias_repair(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    const uint32_t seq = 0x2222u;
    uint8_t *ctx;
    uint8_t rec456[3u * Z8P_B2P_BIRD_REC_BYTES];
    uint8_t i;
    const uint8_t *rec0;
    const uint8_t *rec1;

    b2_setup();
    ctx = b2_r3_ctx();
    b2_r3_clear_ctx(seq);
    b2_r3_bird(ctx, 0u, seq, 2u, 1u, 1u, 900u, 1u, 1000u, 900u,
               300u, 200u, 900u);
    z8p_b2_cand_tap(ctx, 0u, 2u, NULL, NULL);
    CHECK(c->b2p.reid.locked == 1u, "swap test did not lock");

    /* rec0 jumps outside the 0.90*body gate; rec1 is at the prediction. */
    z8p_test_cv += 100000000ull;
    b2_r3_bird(ctx, 0u, seq, 2u, 1u, 1u, 900u, 1u, 1400u, 900u,
               300u, 200u, 900u);
    b2_r3_bird(ctx, 1u, seq, 7u, 1u, 1u, 950u, 1u, 1010u, 900u,
               300u, 200u, 950u);
    b2_r3_bird(ctx, 2u, seq, 7u, 1u, 1u, 700u, 1u, 1800u, 500u,
               300u, 200u, 700u);
    b2_r3_bird(ctx, 3u, seq, 7u, 1u, 1u, 700u, 1u, 1900u, 500u,
               300u, 200u, 700u);
    for (i = 4u; i < 7u; i++) {
        b2_r3_bird(ctx, i, seq, 7u, 1u, 1u, 600u, 0u, 0u, 0u,
                   0u, 0u, 0u);
    }
    memcpy(rec456, ctx + Z8P_B2P_BIRD_REC0_OFF + 4u * Z8P_B2P_BIRD_REC_BYTES,
           sizeof(rec456));
    z8p_b2_cand_tap(ctx, 3u, 2u, NULL, NULL);
    CHECK(c->b2p.reid.swaps == 1ull, "reid swaps=%llu",
          (unsigned long long)c->b2p.reid.swaps);
    CHECK(c->b2p.reid.last_k == 1u, "reid last_k=%u", c->b2p.reid.last_k);

    rec0 = ctx + Z8P_B2P_BIRD_REC0_OFF;
    rec1 = rec0 + Z8P_B2P_BIRD_REC_BYTES;
    CHECK(b2_r3_get32(rec0 + 0x10u) == 2u && b2_r3_get32(rec0 + 0x14u) == 1u &&
          b2_r3_get32(rec0 + 0x18u) == 1u &&
          b2_r3_get32(rec0 + 0x00u) == seq,
          "swap rec0 header type/cls/valid/seq=%u/%u/%u/%u",
          b2_r3_get32(rec0 + 0x10u), b2_r3_get32(rec0 + 0x14u),
          b2_r3_get32(rec0 + 0x18u), b2_r3_get32(rec0 + 0x00u));
    CHECK(b2_r3_get32(rec0 + 0x1Cu) == 950u, "swap rec0 score=%u",
          b2_r3_get32(rec0 + 0x1Cu));
    CHECK(b2_r3_get16(rec0 + 0x24u + 3u * 0x14u + 0u) == 1010u &&
          b2_r3_get16(rec0 + 0x24u + 3u * 0x14u + 2u) == 900u &&
          b2_r3_get16(rec0 + 0x24u + 3u * 0x14u + 4u) == 300u &&
          b2_r3_get16(rec0 + 0x24u + 3u * 0x14u + 6u) == 200u,
          "swap rec0 P3 box=%u,%u,%u,%u (want 1010,900,300,200)",
          b2_r3_get16(rec0 + 0x5Cu + 0x04u),
          b2_r3_get16(rec0 + 0x5Cu + 0x06u),
          b2_r3_get16(rec0 + 0x5Cu + 0x08u),
          b2_r3_get16(rec0 + 0x5Cu + 0x0Au));
    for (i = 0u; i < 3u; i++) {
        const uint8_t *alias = rec0 + (uint64_t)(i + 1u) * 0x100u;
        CHECK(b2_r3_get32(alias + 0x10u) == 7u,
              "alias rec%u type=%u", i + 1u, b2_r3_get32(alias + 0x10u));
        CHECK(b2_r3_get16(alias + 0x5Cu + 0x04u) ==
                  b2_r3_get16(rec0 + 0x5Cu + 0x04u) &&
              b2_r3_get16(alias + 0x5Cu + 0x08u) ==
                  b2_r3_get16(rec0 + 0x5Cu + 0x08u),
              "alias rec%u P3 not repaired", i + 1u);
    }
    CHECK(memcmp(rec456,
                 ctx + Z8P_B2P_BIRD_REC0_OFF +
                     4u * Z8P_B2P_BIRD_REC_BYTES,
                 sizeof(rec456)) == 0,
          "swap touched the untouched rec[4..6]");
    printf("R3 whole-0x100 swap PASS rec0<->rec1, rec1..3 repaired\n");
}

static void test_b2p_r3_eye_promote(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    const uint32_t seq = 0x3333u;
    uint8_t *ctx;
    const uint8_t *rec0;

    b2_setup();
    ctx = b2_r3_ctx();
    b2_r3_clear_ctx(seq);
    /* rec0 has a real P0 body but no P3; rec1 carries the strong eye. */
    b2_r3_bird(ctx, 0u, seq, 2u, 1u, 1u, 900u, 0u, 0u, 0u, 0u, 0u, 0u);
    {
        uint8_t *d = (uint8_t *)ctx + Z8P_B2P_BIRD_REC0_OFF +
                     0x20u;      /* P0 descriptor */
        put16le(d + 0x00u, 1u);
        put16le(d + 0x04u, 800u);
        put16le(d + 0x06u, 900u);
        put16le(d + 0x08u, 150u);
        put16le(d + 0x0Au, 100u);
        put16le(d + 0x0Cu, 900u);
        put16le(d + 0x0Eu, 0u);
    }
    b2_r3_bird(ctx, 1u, seq, 7u, 1u, 1u, 850u, 1u, 810u, 900u,
               150u, 100u, 900u);
    z8p_b2_cand_tap(ctx, 0u, 2u, NULL, NULL);
    CHECK(c->b2p.reid.eye_promotes == 1ull, "eye_promotes=%llu",
          (unsigned long long)c->b2p.reid.eye_promotes);
    CHECK(c->b2p.reid.locked == 1u && c->b2p.reid.locks == 1ull,
          "eye promote did not lock");
    CHECK(c->b2p.reid.swaps == 0ull, "eye promote counted as a swap");
    rec0 = ctx + Z8P_B2P_BIRD_REC0_OFF;
    CHECK(b2_r3_get16(rec0 + 0x5Cu + 0x04u) == 810u &&
          b2_r3_get16(rec0 + 0x5Cu + 0x0Cu) == 900u,
          "eye promote rec0 P3=%u score=%u",
          b2_r3_get16(rec0 + 0x5Cu + 0x04u),
          b2_r3_get16(rec0 + 0x5Cu + 0x0Cu));
    printf("R3 eye-priority promotion PASS rec0 P3=810 score=900\n");
}

static void test_b2p_r3_lock_contention(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    const uint32_t seq = 0x4444u;
    uint8_t *ctx;
    uint8_t before[7u * Z8P_B2P_BIRD_REC_BYTES];
    uint64_t locks_before;

    b2_setup();
    ctx = b2_r3_ctx();
    b2_r3_clear_ctx(seq);
    b2_r3_bird(ctx, 0u, seq, 2u, 1u, 1u, 900u, 1u, 1000u, 900u,
               300u, 200u, 900u);
    memcpy(before, ctx + Z8P_B2P_BIRD_REC0_OFF, sizeof(before));
    locks_before = c->b2p.reid.locks;
    c->b2p.lock = 1u;
    z8p_b2_cand_tap(ctx, 0u, 2u, NULL, NULL);
    CHECK(c->b2p.cand_count == 0u, "cand captured under contention");
    CHECK(c->b2p.cand_calls == 1ull, "cand call not counted");
    CHECK(c->b2p.reid.locks == locks_before + 1ull,
          "reid tracker did not run independently of the capture lock");
    CHECK(c->b2p.lock == 1u, "contention lock was stolen");
    CHECK(memcmp(before, ctx + Z8P_B2P_BIRD_REC0_OFF, sizeof(before)) == 0,
          "contended tap wrote the Nikon window");
    CHECK(z8p_b2_build(c) == 0u, "b2 build ignored the busy lock");
    c->b2p.lock = 0u;
    z8p_b2_cand_tap(ctx, 0u, 2u, NULL, NULL);
    CHECK(c->b2p.cand_count == 1u && c->b2p.lock == 0u,
          "cand capture after unlock failed");
    printf("R3 b2_try_lock contention PASS\n");
}

/* ------------------------------------------------------------------ */
/* Phase R4: the four Real Z8 Run #15 root-cause fixes                  */
/* ------------------------------------------------------------------ */
static int b2_r3_read_json(const char *path, char **text);

static void b2_r4_set_active(uint32_t on)
{
    put32le(b2_ddr(0x0500u + 0x44u), on);
}

/* Publish a complete, stable CPU1 histogram set the same way the real
 * z8p_b2_hist_task does (even seq, payload, valid). */
static void b2_r4_publish_hist(uint32_t count, const uint16_t boxes[][4],
                               const uint16_t bins[][24])
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    uint32_t i, j;

    c->b2p.hist_out.seq += 1u;             /* odd while publishing */
    for (i = 0u; i < count && i < 4u; i++) {
        for (j = 0u; j < 4u; j++) c->b2p.hist_out.box[i][j] = boxes[i][j];
        for (j = 0u; j < 24u; j++) c->b2p.hist_out.bins[i][j] = bins[i][j];
    }
    c->b2p.hist_out.count = count;
    c->b2p.hist_out.valid = 1u;
    c->b2p.hist_out.cv = z8p_test_cv;
    c->b2p.hist_out.seq += 1u;             /* even: stable again */
}

static void b2_r4_part(uint8_t *ctx, uint32_t rec_idx, uint32_t part,
                       uint32_t cx, uint32_t cy, uint32_t w, uint32_t h,
                       uint32_t score)
{
    uint8_t *rec = ctx + Z8P_B2P_BIRD_REC0_OFF +
                   (uint64_t)rec_idx * Z8P_B2P_BIRD_REC_BYTES;
    uint8_t *d = rec + 0x20u + 0x14u * part;

    put16le(d + 0x00u, (uint16_t)(part + 1u));
    put16le(d + 0x04u, (uint16_t)cx);
    put16le(d + 0x06u, (uint16_t)cy);
    put16le(d + 0x08u, (uint16_t)w);
    put16le(d + 0x0Au, (uint16_t)h);
    put16le(d + 0x0Cu, (uint16_t)score);
    put16le(d + 0x0Eu, 0u);
}

static uint32_t b2_r4_clampi(int32_t v, int32_t lo, int32_t hi)
{
    if (v < lo) return (uint32_t)lo;
    if (v > hi) return (uint32_t)hi;
    return (uint32_t)v;
}

static void test_b2p_r4_af_drop_hysteresis(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    const uint32_t seq = 0x5151u;
    uint8_t *ctx;
    uint32_t i;

    b2_setup();
    ctx = b2_r3_ctx();
    b2_r3_clear_ctx(seq);
    b2_r3_bird(ctx, 0u, seq, 2u, 1u, 1u, 900u, 1u, 1000u, 900u,
               300u, 200u, 900u);
    z8p_b2_cand_tap(ctx, 0u, 2u, NULL, NULL);
    CHECK(c->b2p.reid.locked == 1u && c->b2p.reid.locks == 1ull,
          "R4 D[2] test did not lock");
    CHECK(c->b2p.reid.last_af_active_ms == c->b2p.reid.seen_ms,
          "R4 last_af_active_ms=%u seen_ms=%u",
          c->b2p.reid.last_af_active_ms, c->b2p.reid.seen_ms);

    /* One 33 ms inactive D[2] frame must NOT release the sticky lock. */
    b2_r4_set_active(0u);
    z8p_test_cv += 33000000ull;
    z8p_b2_cand_tap(ctx, 0u, 2u, NULL, NULL);
    CHECK(c->b2p.reid.locked == 1u && c->b2p.reid.releases == 0ull,
          "R4 released on a 1-frame D[2] flicker (releases=%llu)",
          (unsigned long long)c->b2p.reid.releases);

    /* 15 frames = 495 ms < 500 ms: still locked. */
    for (i = 1u; i < 15u; i++) {
        z8p_test_cv += 33000000ull;
        z8p_b2_cand_tap(ctx, 0u, 2u, NULL, NULL);
    }
    CHECK(c->b2p.reid.locked == 1u && c->b2p.reid.releases == 0ull,
          "R4 495 ms D[2] drop released the lock");
    CHECK(c->b2p.reid.locks == 1ull, "R4 495 ms drop relocked (locks=%llu)",
          (unsigned long long)c->b2p.reid.locks);

    /* 528 ms: the 500 ms limit is crossed -> exactly one release. */
    z8p_test_cv += 33000000ull;
    z8p_b2_cand_tap(ctx, 0u, 2u, NULL, NULL);
    CHECK(c->b2p.reid.locked == 0u && c->b2p.reid.releases == 1ull,
          "R4 528 ms drop did not release (locked=%u releases=%llu)",
          c->b2p.reid.locked,
          (unsigned long long)c->b2p.reid.releases);

    /* D[2] returns: the tracker locks the still-valid rec0 again. */
    b2_r4_set_active(1u);
    z8p_b2_cand_tap(ctx, 0u, 2u, NULL, NULL);
    CHECK(c->b2p.reid.locked == 1u && c->b2p.reid.locks == 2ull,
          "R4 relock after a real drop failed (locks=%llu)",
          (unsigned long long)c->b2p.reid.locks);
    printf("R4 500 ms D[2] flicker immunity PASS 1..15 frames held, "
           "16th released, relock ok\n");
}

static void test_b2p_r4_active_coast(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    const uint32_t seq = 0x5252u;
    uint8_t *ctx;
    uint8_t rec456[3u * Z8P_B2P_BIRD_REC_BYTES];
    uint8_t marker[3] = {0x11u, 0x22u, 0x33u};
    const uint8_t *rec0;
    int32_t dx, pred, pred2;
    int32_t pre_cx, pre_vx;
    uint32_t i;

    b2_setup();
    ctx = b2_r3_ctx();
    b2_r3_clear_ctx(seq);
    ctx[0x4686] = marker[0];
    ctx[0x4687] = marker[1];
    ctx[0x4688] = marker[2];
    b2_r3_bird(ctx, 0u, seq, 2u, 1u, 1u, 900u, 1u, 1000u, 900u,
               300u, 200u, 900u);
    b2_r4_part(ctx, 0u, 0u, 2790u, 900u, 60u, 40u, 800u);   /* clamps */
    b2_r4_part(ctx, 0u, 1u, 10u, 900u, 60u, 40u, 800u);
    b2_r4_part(ctx, 0u, 2u, 500u, 500u, 60u, 40u, 700u);    /* never shifts */
    b2_r4_part(ctx, 0u, 4u, 700u, 900u, 60u, 40u, 700u);
    z8p_b2_cand_tap(ctx, 0u, 2u, NULL, NULL);
    CHECK(c->b2p.reid.locked == 1u, "R4 coast test did not lock");

    /* One matched frame at +100 ms builds a positive velocity and refreshes
     * the saved prototype (saved_cx = 1080). */
    z8p_test_cv += 100000000ull;
    b2_r3_bird(ctx, 0u, seq, 2u, 1u, 1u, 900u, 1u, 1080u, 900u,
               300u, 200u, 900u);
    z8p_b2_cand_tap(ctx, 0u, 2u, NULL, NULL);
    CHECK(c->b2p.reid.locked == 1u && c->b2p.reid.saved_valid == 1u,
          "R4 saved prototype missing (saved_valid=%u)",
          c->b2p.reid.saved_valid);
    CHECK(c->b2p.reid.saved_cx == 1080, "R4 saved_cx=%d",
          c->b2p.reid.saved_cx);
    pre_cx = c->b2p.reid.cx;
    pre_vx = c->b2p.reid.vx;
    CHECK(pre_vx > 0, "R4 pre-coast velocity=%d", pre_vx);

    /* rec0 jumps far outside the 0.90*body gate and every alias is inactive:
     * best_k == 0xFFFFFFFF inside the 180 ms window. */
    z8p_test_cv += 50000000ull;
    b2_r3_bird(ctx, 0u, seq, 2u, 1u, 1u, 900u, 1u, 2400u, 200u,
               300u, 200u, 900u);
    for (i = 1u; i <= 3u; i++) {
        b2_r3_bird(ctx, i, seq, 7u, 1u, 1u, 600u, 0u, 0u, 0u,
                   0u, 0u, 0u);
    }
    for (i = 4u; i < 7u; i++) {
        b2_r3_bird(ctx, i, seq, 7u, 6u, 0u, 50u, 0u, 0u, 0u,
                   0u, 0u, 0u);
    }
    memcpy(rec456, ctx + Z8P_B2P_BIRD_REC0_OFF +
           4u * Z8P_B2P_BIRD_REC_BYTES, sizeof(rec456));
    pred = (int32_t)b2_r4_clampi(pre_cx + (pre_vx * 50) / 1000,
                                 0, (int32_t)Z8P_R3_SRC_W - 1);
    dx = pred - pre_cx;
    z8p_b2_cand_tap(ctx, 0u, 2u, NULL, NULL);

    CHECK(c->b2p.reid.locked == 1u && c->b2p.reid.releases == 0ull,
          "R4 coast released the lock inside 180 ms");
    CHECK(c->b2p.reid.coast_holds == 1ull,
          "R4 coast_holds=%llu",
          (unsigned long long)c->b2p.reid.coast_holds);
    CHECK(c->b2p.reid.px == pred && c->b2p.reid.py == 900 &&
          c->b2p.reid.cx == pre_cx && c->b2p.reid.cy == 900,
          "R4 coast px/py=(%d,%d) cx/cy=(%d,%d) want (%d,900)/(%d,900)",
          c->b2p.reid.px, c->b2p.reid.py, c->b2p.reid.cx,
          c->b2p.reid.cy, pred, pre_cx);

    rec0 = ctx + Z8P_B2P_BIRD_REC0_OFF;
    CHECK(b2_r3_get32(rec0 + 0x10u) == 2u &&
          b2_r3_get32(rec0 + 0x14u) == 1u &&
          b2_r3_get32(rec0 + 0x18u) == 1u &&
          b2_r3_get32(rec0 + 0x00u) == seq,
          "R4 coasted rec0 hdr type/cls/valid/seq=%u/%u/%u/%u",
          b2_r3_get32(rec0 + 0x10u), b2_r3_get32(rec0 + 0x14u),
          b2_r3_get32(rec0 + 0x18u), b2_r3_get32(rec0 + 0x00u));
    CHECK(b2_r3_get16(rec0 + 0x5Cu + 0x04u) ==
              (uint16_t)b2_r4_clampi(1080 + dx, 0, 2755),
          "R4 coasted P3 cx=%u want %d",
          b2_r3_get16(rec0 + 0x5Cu + 0x04u),
          (int)b2_r4_clampi(1080 + dx, 0, 2755));
    CHECK(b2_r3_get16(rec0 + 0x24u + 0u) == 2755u,
          "R4 coasted P0 cx not clamped: %u",
          b2_r3_get16(rec0 + 0x24u + 0u));
    CHECK(b2_r3_get16(rec0 + 0x24u + 0x14u) ==
              (uint16_t)b2_r4_clampi(10 + dx, 0, 2755),
          "R4 coasted P1 cx=%u (dx=%d)",
          b2_r3_get16(rec0 + 0x24u + 0x14u), dx);
    CHECK(b2_r3_get16(rec0 + 0x5Cu + 0x04u + 0x14u * 1u) ==
              (uint16_t)b2_r4_clampi(700 + dx, 0, 2755),
          "R4 coasted P4 cx=%u",
          b2_r3_get16(rec0 + 0x5Cu + 0x14u * 1u + 0x04u));
    CHECK(b2_r3_get16(rec0 + 0x24u + 0x14u * 2u) == 500u,
          "R4 coast shifted P2: %u", b2_r3_get16(rec0 + 0x24u + 0x14u * 2u));
    for (i = 1u; i <= 3u; i++) {
        const uint8_t *alias = rec0 + (uint64_t)i * Z8P_B2P_BIRD_REC_BYTES;
        CHECK(b2_r3_get32(alias + 0x10u) == 7u, "R4 alias%u type=%u", i,
              b2_r3_get32(alias + 0x10u));
        CHECK(b2_r3_get16(alias + 0x5Cu + 0x04u) ==
                  (uint16_t)b2_r4_clampi(1080 + dx, 0, 2755),
              "R4 alias%u P3 cx=%u", i,
              b2_r3_get16(alias + 0x5Cu + 0x04u));
    }
    CHECK(memcmp(rec456, ctx + Z8P_B2P_BIRD_REC0_OFF +
                 4u * Z8P_B2P_BIRD_REC_BYTES, sizeof(rec456)) == 0,
          "R4 coast wrote rec[4..6]");
    CHECK(ctx[0x4686] == marker[0] && ctx[0x4687] == marker[1] &&
          ctx[0x4688] == marker[2], "R4 coast wrote ctx+0x4686..0x4688");
    CHECK(b2_r3_get32(ctx + Z8P_B2P_BIRD_MODE_OFF) == 0u &&
          b2_r3_get32(ctx + Z8P_B2P_BIRD_SEQ_OFF) == seq,
          "R4 coast wrote the ctx header mode/seq=%u/%u",
          b2_r3_get32(ctx + Z8P_B2P_BIRD_MODE_OFF),
          b2_r3_get32(ctx + Z8P_B2P_BIRD_SEQ_OFF));

    /* Rev7: a second coast frame (dt=100 ms from seen_ms) is exact linear
     * extrapolation: px = pre_cx + pre_vx*100/1000.  It must NOT compound
     * the previous coast position (zero quadratic overshoot) and cx stays
     * pinned to the matched centre. */
    z8p_test_cv += 50000000ull;
    b2_r3_bird(ctx, 0u, seq, 2u, 1u, 1u, 900u, 1u, 2400u, 200u,
               300u, 200u, 900u);
    for (i = 1u; i <= 3u; i++) {
        b2_r3_bird(ctx, i, seq, 7u, 1u, 1u, 600u, 0u, 0u, 0u,
                   0u, 0u, 0u);
    }
    pred2 = (int32_t)b2_r4_clampi(pre_cx + (pre_vx * 100) / 1000,
                                  0, (int32_t)Z8P_R3_SRC_W - 1);
    z8p_b2_cand_tap(ctx, 0u, 2u, NULL, NULL);
    CHECK(c->b2p.reid.locked == 1u && c->b2p.reid.releases == 0ull &&
          c->b2p.reid.coast_holds == 2ull,
          "R4 second coast locked=%u releases=%llu holds=%llu",
          c->b2p.reid.locked, (unsigned long long)c->b2p.reid.releases,
          (unsigned long long)c->b2p.reid.coast_holds);
    CHECK(c->b2p.reid.px == pred2 && c->b2p.reid.py == 900 &&
          c->b2p.reid.cx == pre_cx && c->b2p.reid.cy == 900,
          "R4 second coast px/py=(%d,%d) cx/cy=(%d,%d) "
          "want (%d,900)/(%d,900)",
          c->b2p.reid.px, c->b2p.reid.py, c->b2p.reid.cx,
          c->b2p.reid.cy, pred2, pre_cx);
    rec0 = ctx + Z8P_B2P_BIRD_REC0_OFF;
    CHECK(b2_r3_get16(rec0 + 0x5Cu + 0x04u) ==
              (uint16_t)b2_r4_clampi(1080 + (pred2 - pre_cx), 0, 2755),
          "R4 second coasted P3 cx=%u want %d",
          b2_r3_get16(rec0 + 0x5Cu + 0x04u),
          (int)b2_r4_clampi(1080 + (pred2 - pre_cx), 0, 2755));

    /* Persistently unmatched past 180 ms: the only release path. */
    z8p_test_cv += 500000000ull;
    put16le((uint8_t *)rec0 + 0x5Cu + 0x04u, 2400u);
    z8p_b2_cand_tap(ctx, 0u, 2u, NULL, NULL);
    CHECK(c->b2p.reid.locked == 0u && c->b2p.reid.releases == 1ull,
          "R4 coast did not release after 180 ms (locked=%u releases=%llu)",
          c->b2p.reid.locked,
          (unsigned long long)c->b2p.reid.releases);
    CHECK(c->b2p.reid.coast_holds == 2ull,
          "R4 coast_holds after release=%llu",
          (unsigned long long)c->b2p.reid.coast_holds);
    printf("R4 active coast overwrite PASS coast_holds=2 dx=%d pred=%d/%d "
           "rec[4..6] untouched\n", dx, pred, pred2);
}

static void test_b2p_r4_proto_hist(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    const uint32_t seq = 0x5353u;
    uint8_t *ctx;
    uint16_t orange[24], green[24], bins[4][24], boxes[4][4];

    memset(orange, 0, sizeof(orange));
    memset(green, 0, sizeof(green));
    memset(bins, 0, sizeof(bins));
    memset(boxes, 0, sizeof(boxes));
    orange[4] = 128u;
    orange[14] = 128u;
    green[3] = 128u;
    green[13] = 128u;

    b2_setup();
    ctx = b2_r3_ctx();
    b2_r3_clear_ctx(seq);
    b2_r3_bird(ctx, 0u, seq, 2u, 1u, 1u, 900u, 1u, 1000u, 900u,
               300u, 200u, 900u);
    z8p_b2_cand_tap(ctx, 0u, 2u, NULL, NULL);
    CHECK(c->b2p.reid.locked == 1u, "R4 proto test did not lock");
    CHECK(c->b2p.reid.proto_valid == 0u, "R4 proto valid before histogram");

    /* CPU1 delivers the locked bird's own histogram at the lock box. */
    boxes[0][0] = 1000u; boxes[0][1] = 900u;
    boxes[0][2] = 300u;  boxes[0][3] = 200u;
    memcpy(bins[0], orange, sizeof(orange));
    b2_r4_publish_hist(1u, boxes, bins);
    z8p_test_cv += 30000000ull;
    z8p_b2_cand_tap(ctx, 0u, 2u, NULL, NULL);
    CHECK(c->b2p.reid.proto_valid == 1u, "R4 proto not bootstrapped");
    CHECK(memcmp(c->b2p.reid.proto_hist, orange, sizeof(orange)) == 0,
          "R4 proto_hist is not the locked orange bird");
    CHECK(c->b2p.reid.hist_ready == 1u, "R4 hist_ready=%u",
          c->b2p.reid.hist_ready);

    /* rec0 jumps to the green bird; the locked orange bird is rec1.  Row 0
     * of the histogram belongs to the green bird, row 1 to the orange one:
     * comparing against bins[0] (the R3 bug) would pick the wrong bird. */
    z8p_test_cv += 100000000ull;
    b2_r3_bird(ctx, 0u, seq, 2u, 1u, 1u, 950u, 1u, 1200u, 900u,
               300u, 200u, 950u);
    b2_r3_bird(ctx, 1u, seq, 7u, 1u, 1u, 900u, 1u, 1080u, 900u,
               300u, 200u, 900u);
    b2_r3_bird(ctx, 2u, seq, 7u, 1u, 1u, 600u, 0u, 0u, 0u,
               0u, 0u, 0u);
    b2_r3_bird(ctx, 3u, seq, 7u, 1u, 1u, 600u, 0u, 0u, 0u,
               0u, 0u, 0u);
    boxes[0][0] = 1200u;
    boxes[1][0] = 1080u; boxes[1][1] = 900u;
    boxes[1][2] = 300u;  boxes[1][3] = 200u;
    memcpy(bins[0], green, sizeof(green));
    memcpy(bins[1], orange, sizeof(orange));
    b2_r4_publish_hist(2u, boxes, bins);
    z8p_b2_cand_tap(ctx, 1u, 2u, NULL, NULL);
    CHECK(c->b2p.reid.locked == 1u && c->b2p.reid.swaps == 1ull,
          "R4 proto match swaps=%llu", (unsigned long long)c->b2p.reid.swaps);
    CHECK(c->b2p.reid.last_k == 1u, "R4 proto last_k=%u (want 1)",
          c->b2p.reid.last_k);
    CHECK(b2_r3_get32(ctx + Z8P_B2P_BIRD_REC0_OFF + 0x1Cu) == 900u,
          "R4 proto picked the wrong bird (rec0 score=%u)",
          b2_r3_get32(ctx + Z8P_B2P_BIRD_REC0_OFF + 0x1Cu));
    CHECK(b2_r3_get16(ctx + Z8P_B2P_BIRD_REC0_OFF + 0x5Cu + 0x04u) == 1080u,
          "R4 proto rec0 P3 cx=%u (want the orange 1080)",
          b2_r3_get16(ctx + Z8P_B2P_BIRD_REC0_OFF + 0x5Cu + 0x04u));
    CHECK(c->b2p.reid.proto_valid == 1u &&
          c->b2p.reid.proto_hist[4] == 128u &&
          c->b2p.reid.proto_hist[3] == 0u,
          "R4 proto EMA drifted to green (bin3=%u bin4=%u)",
          c->b2p.reid.proto_hist[3], c->b2p.reid.proto_hist[4]);
    printf("R4 proto_hist orange-vs-green PASS proto_valid=1 app gate kept "
           "the orange bird while rec0 jumped to green\n");
}

static void test_b2p_r4_hist_task_edge(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    const uint32_t ylen = 1024u * 680u;
    const uint32_t uvlen = 1024u * 340u;
    uint8_t *yb = (uint8_t *)aligned_alloc(64u, ylen);
    uint8_t *uvb = (uint8_t *)aligned_alloc(64u, uvlen);
    uint32_t i;

    CHECK(yb != NULL && uvb != NULL, "R4 hist edge alloc");
    if (yb == NULL || uvb == NULL) { free(yb); free(uvb); return; }
    for (i = 0u; i < ylen; i++) {
        yb[i] = (uint8_t)((i * 7u + (i >> 5)) & 0xFFu);
    }
    for (i = 0u; i < uvlen; i += 2u) {
        uvb[i] = (uint8_t)(90u + (i >> 4) % 50u);
        uvb[i + 1u] = (uint8_t)(120u + (i >> 3) % 60u);
    }
    b2_setup();
    g_span_lo = 0u; g_span_hi = 0u;
    span_cover(yb, ylen);
    span_cover(uvb, uvlen);
    make_crop_chain(yb, uvb);

    /* Far bottom-right box: the mapped crop origin is (985, 633) and MUST be
     * clamped to (928, 616) or z8p_crop_chain_select rejects the edge box. */
    c->b2p.hist_req.box[0][0] = 2700u;
    c->b2p.hist_req.box[0][1] = 1750u;
    c->b2p.hist_req.box[0][2] = 100u;
    c->b2p.hist_req.box[0][3] = 80u;
    c->b2p.hist_req.count = 1u;
    c->b2p.hist_req.cv = z8p_test_cv;
    c->b2p.hist_req.seq = 2u;
    c->b2p.hist_req.ready = 1u;
    CHECK(z8p_b2_hist_task(c) == 1, "R4 edge hist task returned 0");
    CHECK(c->b2p.hist_out.valid == 1u && c->b2p.hist_out.count == 1u,
          "R4 edge hist valid=%u count=%u", c->b2p.hist_out.valid,
          c->b2p.hist_out.count);
    CHECK(c->b2p.hist_runs == 1ull && c->b2p.hist_ok == 1ull &&
          c->b2p.hist_chain_fail == 0ull,
          "R4 edge counters runs=%llu ok=%llu fail=%llu",
          (unsigned long long)c->b2p.hist_runs,
          (unsigned long long)c->b2p.hist_ok,
          (unsigned long long)c->b2p.hist_chain_fail);
    CHECK(c->b2p.hist_req.ready == 0u, "R4 edge request not consumed");

    /* The unconditional per-iteration call is an O(1) no-op without a
     * request: no counter moves, nothing is touched. */
    CHECK(z8p_b2_hist_task(c) == 0, "R4 idle hist task returned 1");
    CHECK(c->b2p.hist_runs == 1ull && c->b2p.hist_ok == 1ull &&
          c->b2p.hist_chain_fail == 0ull, "R4 idle hist task moved counters");

    /* A genuinely unusable chain is counted, never silent. */
    memset(z8p_test_ctx, 0, sizeof(z8p_test_ctx));
    c->b2p.hist_req.box[0][0] = 1378u;
    c->b2p.hist_req.box[0][1] = 918u;
    c->b2p.hist_req.box[0][2] = 2756u;
    c->b2p.hist_req.box[0][3] = 1836u;
    c->b2p.hist_req.cv = z8p_test_cv;
    c->b2p.hist_req.seq += 2u;
    c->b2p.hist_req.ready = 1u;
    CHECK(z8p_b2_hist_task(c) == 1, "R4 fail hist task returned 0");
    CHECK(c->b2p.hist_chain_fail == 1ull && c->b2p.hist_ok == 1ull &&
          c->b2p.hist_runs == 2ull,
          "R4 chain-fail counters fail=%llu ok=%llu runs=%llu",
          (unsigned long long)c->b2p.hist_chain_fail,
          (unsigned long long)c->b2p.hist_ok,
          (unsigned long long)c->b2p.hist_runs);
    CHECK(c->b2p.hist_out.valid == 0u, "R4 chain-fail published bins");
    free(yb);
    free(uvb);
    printf("R4 hist_task edge clamp PASS x0<=928 y0<=616 runs=2 ok=1 "
           "chain_fail=1\n");
}

static void test_b2p_r4_cand26(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    const uint32_t seq = 0x5454u;
    const uint32_t c26_off = 0x2000u;
    uint8_t *ctx;
    uint8_t *c26;
    uint8_t before[0x850];
    char json[4096], cmd[8192];
    char path[2048];
    char *text = NULL;
    uint32_t i, base_off;
    uint32_t status_off, snap_off;

    b2_setup();
    ctx = b2_r3_ctx();
    c26 = b2_ddr(c26_off);
    b2_r3_clear_ctx(seq);
    b2_r3_bird(ctx, 0u, seq, 2u, 1u, 1u, 900u, 1u, 1000u, 900u,
               300u, 200u, 900u);
    /* 26 slots, Grade-A rule: BOTH status (slot_hdr + 0x34) and
     * state (slot_hdr + 0x14) must be 2.  Slots 0/5/24 are active,
     * slot 6 has status only and must be rejected. */
    put32le(c26 + 0x20u + 0u * 0x50u + 0x34u, 2u);
    put32le(c26 + 0x20u + 0u * 0x50u + 0x14u, 2u);
    put32le(c26 + 0x20u + 5u * 0x50u + 0x34u, 2u);
    put32le(c26 + 0x20u + 5u * 0x50u + 0x14u, 2u);
    put32le(c26 + 0x20u + 24u * 0x50u + 0x34u, 2u);
    put32le(c26 + 0x20u + 24u * 0x50u + 0x14u, 2u);
    put32le(c26 + 0x20u + 6u * 0x50u + 0x34u, 2u);
    put32le(c26 + 0x20u + 0u * 0x50u + 0x00u, 0xA1A1A1A1u);
    put32le(c26 + 0x20u + 24u * 0x50u + 0x00u, 0xB2B2B2B2u);
    memcpy(before, c26, 0x850u);
    z8p_b2_cand_tap(ctx, 0u, 2u, c26, NULL);
    CHECK(c->b2p.cand26_calls == 1u, "R4 cand26 calls=%u",
          c->b2p.cand26_calls);
    CHECK(c->b2p.cand26_va == (uint64_t)(uintptr_t)c26,
          "R4 cand26 VA=0x%llX",
          (unsigned long long)c->b2p.cand26_va);
    CHECK(c->b2p.cand26_active == 3u, "R4 cand26 active=%u (want 3)",
          c->b2p.cand26_active);
    CHECK(c->b2p.cand26_slots == 3u, "R4 cand26 slots=%u (want 3)",
          c->b2p.cand26_slots);
    CHECK(memcmp(before, c26, 0x850u) == 0,
          "R4 cand26 inspection wrote the upstream array");

    base_off = Z8P_B2P_REID_OFF + Z8P_R4_CAND26_IDX;
    status_off = Z8P_R4_CAND26_STATUS;
    snap_off = Z8P_R4_CAND26_SNAPS;
    CHECK(g_b2_cap[base_off + 0u] == 0u && g_b2_cap[base_off + 1u] == 5u &&
          g_b2_cap[base_off + 2u] == 24u,
          "R4 cand26 idx=%u,%u,%u", g_b2_cap[base_off + 0u],
          g_b2_cap[base_off + 1u], g_b2_cap[base_off + 2u]);
    {
        const uint8_t *st = g_b2_cap + Z8P_B2P_REID_OFF + status_off;
        /* R8 records every slot that satisfies BOTH the status and state
         * rule, so all three captured slots carry status == 2. */
        CHECK(b2_r3_get32(st + 0u) == 2u &&
              b2_r3_get32(st + 4u) == 2u &&
              b2_r3_get32(st + 8u) == 2u,
              "R4 cand26 status=%u,%u,%u", b2_r3_get32(st + 0u),
              b2_r3_get32(st + 4u), b2_r3_get32(st + 8u));
    }
    for (i = 0u; i < 3u; i++) {
        const uint8_t *snap = g_b2_cap + Z8P_B2P_REID_OFF + snap_off +
                              i * Z8P_R4_CAND26_SNAP_BYTES;
        const uint8_t *slot = c26 + 0x20u +
                              (uint64_t)g_b2_cap[base_off + i] * 0x50u;
        CHECK(memcmp(snap, slot, Z8P_R4_CAND26_SNAP_BYTES) == 0,
              "R4 cand26 snapshot %u differs from slot %u", i,
              g_b2_cap[base_off + i]);
    }
    /* Slots 25 and 26 must not be captured. */
    CHECK(g_b2_cap[base_off + 3u] == 0u, "R4 cand26 extra snapshot");

    /* Invalid / NULL cand26 pointers never touch the telemetry. */
    z8p_b2_cand_tap(ctx, 0u, 2u, NULL, NULL);
    z8p_b2_cand_tap(ctx, 0u, 2u, b2_ddr(0x2001u), NULL);
    z8p_b2_cand_tap(ctx, 0u, 2u, b2_ddr(B2_DDR_BYTES - 0x10u), NULL);
    CHECK(c->b2p.cand26_calls == 1u && c->b2p.cand26_slots == 3u,
          "R4 cand26 rejected-pointer accounting calls=%u slots=%u",
          c->b2p.cand26_calls, c->b2p.cand26_slots);

    /* Parser round-trip of the new cand26 block. */
    CHECK(z8p_b2_write(c) == 1, "R4 cand26 b2 write failed");
    snprintf(path, sizeof(path), "%s/Z8BR_B2P.BIN", g_outdir);
    snprintf(json, sizeof(json), "%s/b2_parse_r4.json", g_outdir);
    snprintf(cmd, sizeof(cmd), "%s %s \"%s\" --json \"%s\" >/dev/null",
             "python3", g_b2p_parser, path, json);
    CHECK(system(cmd) == 0, "R4 parse_b2p failed: %s", cmd);
    if (b2_r3_read_json(json, &text)) {
        CHECK(strstr(text, "\"cand26\"") != NULL, "R4 JSON cand26 missing");
        CHECK(strstr(text, "\"slots\": 3") != NULL,
              "R4 JSON cand26 slots missing");
        CHECK(strstr(text, "\"active\": 3") != NULL,
              "R4 JSON cand26 active missing");
        CHECK(strstr(text, "\"status\": 2") != NULL,
              "R4 JSON cand26 status missing");
        CHECK(strstr(text, "\"coast_holds\"") != NULL,
              "R4 JSON coast_holds missing");
        CHECK(strstr(text, "\"hist_runs\"") != NULL &&
              strstr(text, "\"hist_chain_fail\"") != NULL,
              "R4 JSON hist counters missing");
        CHECK(strstr(text, "\"proto_valid\"") != NULL,
              "R4 JSON proto_valid missing");
        free(text);
    } else {
        CHECK(0, "R4 parser JSON missing");
    }
    printf("R4 26-slot cand26 read-only dump PASS active=3 slots=3 "
           "source untouched\n");
}

/* ------------------------------------------------------------------ */
/* Phase R5: cand26 raw-VA / seen / skip counters + theme export        */
/* ------------------------------------------------------------------ */
static void test_b2p_r5_cand26_telemetry(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    const uint32_t seq = 0x7A5Au;
    const uint32_t c26_off = 0x2000u;
    uint8_t *ctx;
    uint8_t *c26;
    uint64_t saved_cap;
    const uint8_t *r5;
    char json[4096], cmd[8192];
    char path[2048];
    char *text = NULL;

    b2_setup();
    ctx = b2_r3_ctx();
    c26 = b2_ddr(c26_off);
    b2_r3_clear_ctx(seq);
    b2_r3_bird(ctx, 0u, seq, 2u, 1u, 1u, 900u, 1u, 1000u, 900u,
               300u, 200u, 900u);
    put32le(c26 + 0x20u + 0u * 0x50u + 0x34u, 2u);
    put32le(c26 + 0x20u + 0u * 0x50u + 0x14u, 2u);
    put32le(c26 + 0x20u + 5u * 0x50u + 0x34u, 2u);
    put32le(c26 + 0x20u + 5u * 0x50u + 0x14u, 2u);
    put32le(c26 + 0x20u + 24u * 0x50u + 0x34u, 2u);
    put32le(c26 + 0x20u + 24u * 0x50u + 0x14u, 2u);
    /* R6: distinctive tail marker inside slot 0 so the parser's full 0x50-byte
     * raw_hex dump is proven untruncated (R5 printed only the first 32 chars). */
    {
        static const uint8_t r6_marker[8] = {
            0x52u, 0x36u, 0x54u, 0x48u, 0xDEu, 0xADu, 0xBEu, 0xEFu
        };
        memcpy(c26 + 0x20u + 0x48u, r6_marker, sizeof(r6_marker));
    }

    /* The first call always copies (cand26_calls == 0 bypasses the limit). */
    z8p_b2_cand_tap(ctx, 0u, 2u, c26, NULL);
    CHECK(c->b2p.cand26_seen == 1u && c->b2p.cand26_calls == 1u,
          "R5 cand26 first seen=%u calls=%u", c->b2p.cand26_seen,
          c->b2p.cand26_calls);
    CHECK(c->b2p.cand26_va == (uint64_t)(uintptr_t)c26,
          "R5 cand26 raw VA=0x%llX",
          (unsigned long long)c->b2p.cand26_va);
    CHECK(c->b2p.cand26_null == 0u && c->b2p.cand26_bad_ptr == 0u &&
          c->b2p.cand26_lock_busy == 0u && c->b2p.cand26_no_cap == 0u,
          "R5 cand26 skip counters dirty on success");

    /* 100 ms later the 200 ms copy limit skips the snapshot, but every call
     * is still counted (the Run #16 blind spot). */
    z8p_test_cv += 100000000ull;
    z8p_b2_cand_tap(ctx, 0u, 2u, c26, NULL);
    CHECK(c->b2p.cand26_seen == 2u && c->b2p.cand26_calls == 1u,
          "R5 cand26 rate limit seen=%u calls=%u", c->b2p.cand26_seen,
          c->b2p.cand26_calls);
    CHECK(c->b2p.cand26_lock_busy == 0u,
          "R5 rate limit counted as lock busy");

    /* 250 ms later the second snapshot copies. */
    z8p_test_cv += 250000000ull;
    z8p_b2_cand_tap(ctx, 0u, 2u, c26, NULL);
    CHECK(c->b2p.cand26_seen == 3u && c->b2p.cand26_calls == 2u,
          "R5 cand26 second copy seen=%u calls=%u", c->b2p.cand26_seen,
          c->b2p.cand26_calls);

    /* NULL is counted before the early return and saved as raw VA 0. */
    z8p_b2_cand_tap(ctx, 0u, 2u, NULL, NULL);
    CHECK(c->b2p.cand26_seen == 4u && c->b2p.cand26_null == 1u &&
          c->b2p.cand26_va == 0ull,
          "R5 cand26 NULL seen=%u null=%u va=0x%llX",
          c->b2p.cand26_seen, c->b2p.cand26_null,
          (unsigned long long)c->b2p.cand26_va);

    /* Bad (unaligned) pointer: raw VA is still recorded exactly. */
    z8p_b2_cand_tap(ctx, 0u, 2u, b2_ddr(c26_off + 1u), NULL);
    CHECK(c->b2p.cand26_seen == 5u && c->b2p.cand26_bad_ptr == 1u,
          "R5 cand26 bad seen=%u bad=%u", c->b2p.cand26_seen,
          c->b2p.cand26_bad_ptr);
    CHECK(c->b2p.cand26_va == (uint64_t)(uintptr_t)b2_ddr(c26_off + 1u),
          "R5 cand26 bad raw VA=0x%llX",
          (unsigned long long)c->b2p.cand26_va);

    /* Missing capture buffer: explicit no_cap guard before try_lock/dst. */
    saved_cap = c->b2p.cap_ptr;
    c->b2p.cap_ptr = 0ull;
    z8p_b2_cand_tap(ctx, 0u, 2u, c26, NULL);
    CHECK(c->b2p.cand26_seen == 6u && c->b2p.cand26_no_cap == 1u,
          "R5 cand26 no_cap seen=%u no_cap=%u", c->b2p.cand26_seen,
          c->b2p.cand26_no_cap);
    c->b2p.cap_ptr = saved_cap;

    /* Contended lock: counted as lock_busy, never as a snapshot. */
    CHECK(z8p_b2_try_lock(c) == 1, "R5 cand26 test lock");
    z8p_test_cv += 250000000ull;
    z8p_b2_cand_tap(ctx, 0u, 2u, c26, NULL);
    CHECK(c->b2p.cand26_seen == 7u && c->b2p.cand26_lock_busy == 1u &&
          c->b2p.cand26_calls == 2u,
          "R5 cand26 lock seen=%u busy=%u calls=%u", c->b2p.cand26_seen,
          c->b2p.cand26_lock_busy, c->b2p.cand26_calls);
    z8p_b2_unlock(c);

    /* Free lock + elapsed limit: the successful 26-slot dump resumes. */
    z8p_test_cv += 250000000ull;
    z8p_b2_cand_tap(ctx, 0u, 2u, c26, NULL);
    CHECK(c->b2p.cand26_seen == 8u && c->b2p.cand26_calls == 3u &&
          c->b2p.cand26_slots == 3u && c->b2p.cand26_active == 3u,
          "R5 cand26 dump seen=%u calls=%u slots=%u active=%u",
          c->b2p.cand26_seen, c->b2p.cand26_calls,
          c->b2p.cand26_slots, c->b2p.cand26_active);

    /* R8: the GUI theme hook is gone, so the R5 block keeps exactly one live
     * field (af_color_rgba) and the retired counter/LR slots are hard zero. */
    c->r5_theme.af_color_rgba = Z8P_R5_AF_COLOR_CYAN;
    CHECK(z8p_b2_write(c) == 1, "R8 cand26 b2 write failed");

    r5 = g_b2_file + Z8P_B2P_REID_OFF;
    CHECK(memcmp(r5 + Z8P_R5_MAGIC, "Z8R5THM\0", 8u) == 0,
          "R6 theme file magic");
    CHECK(b2_r3_get32(r5 + Z8P_R5_AF_COLOR) == Z8P_R5_AF_COLOR_CYAN,
          "R6 theme file af_color=0x%08X",
          b2_r3_get32(r5 + Z8P_R5_AF_COLOR));
    CHECK(b2_r3_get32(r5 + Z8P_R5_THEME_CALLS) == 0u &&
          b2_r3_get32(r5 + Z8P_R5_THEME_TOTAL_CALLS) == 0u,
          "R8 retired theme calls are not zero");
    CHECK(b2_r3_get32(r5 + Z8P_R5_THEME_HITS + 0u) == 0u &&
          b2_r3_get32(r5 + Z8P_R5_THEME_HITS + 4u) == 0u &&
          b2_r3_get32(r5 + Z8P_R5_THEME_HITS + 8u) == 0u,
          "R8 retired theme hits are not zero");
    CHECK(b2_r3_get32(r5 + Z8P_R5_THEME_LR + 0u) == 0u &&
          b2_r3_get32(r5 + Z8P_R5_THEME_LR + 4u) == 0u &&
          b2_r3_get32(r5 + Z8P_R5_THEME_LR + 8u) == 0u &&
          b2_r3_get32(r5 + Z8P_R5_THEME_LR + 12u) == 0u,
          "R8 retired theme LR is not zero");
    CHECK(b2_r3_get32(r5 + Z8P_R5_CAND26_RAW_VA + 0u) ==
          (uint32_t)(uintptr_t)c26 &&
          b2_r3_get32(r5 + Z8P_R5_CAND26_RAW_VA + 4u) ==
          (uint32_t)((uint64_t)(uintptr_t)c26 >> 32),
          "R5 cand26 file raw VA");
    CHECK(b2_r3_get32(r5 + Z8P_R5_CAND26_SEEN) == 8u &&
          b2_r3_get32(r5 + Z8P_R5_CAND26_NULL) == 1u &&
          b2_r3_get32(r5 + Z8P_R5_CAND26_BAD_PTR) == 1u &&
          b2_r3_get32(r5 + Z8P_R5_CAND26_LOCK_BUSY) == 1u &&
          b2_r3_get32(r5 + Z8P_R5_CAND26_NO_CAP) == 1u,
          "R6 cand26 file skip counters");

    snprintf(path, sizeof(path), "%s/Z8BR_B2P.BIN", g_outdir);
    snprintf(json, sizeof(json), "%s/b2_parse_r6.json", g_outdir);
    snprintf(cmd, sizeof(cmd), "%s %s \"%s\" --json \"%s\" >/dev/null",
             "python3", g_b2p_parser, path, json);
    CHECK(system(cmd) == 0, "R6 parse_b2p failed: %s", cmd);
    if (b2_r3_read_json(json, &text)) {
        CHECK(strstr(text, "\"seen\": 8") != NULL,
              "R6 JSON cand26 seen missing");
        CHECK(strstr(text, "\"bad_ptr\": 1") != NULL,
              "R6 JSON cand26 bad_ptr missing");
        CHECK(strstr(text, "\"lock_busy\": 1") != NULL,
              "R6 JSON cand26 lock_busy missing");
        CHECK(strstr(text, "\"no_cap\": 1") != NULL,
              "R6 JSON cand26 no_cap missing");
        CHECK(strstr(text, "\"raw_va\"") != NULL &&
              strstr(text, "\"snapshots\"") != NULL,
              "R6 JSON cand26 raw VA/snapshots missing");
        CHECK(strstr(text, "52365448deadbeef") != NULL,
              "R6 JSON cand26 snapshot raw_hex truncated");
        CHECK(strstr(text, "\"af_color_rgba\": 16777215") != NULL,
              "R6 JSON theme colour missing");
        CHECK(strstr(text, "\"theme_total_calls\": 0") != NULL,
              "R8 JSON retired theme total missing");
        CHECK(strstr(text, "\"theme_calls_active\": 0") != NULL,
              "R8 JSON retired theme calls missing");
        free(text);
    } else {
        CHECK(0, "R6 parser JSON missing");
    }
    printf("R8 cand26 raw/seen/skips PASS seen=8 copies=3 null=1 bad=1 "
           "lock=1 nocap=1; retired theme block hard-zero PASS\n");
}

/* ------------------------------------------------------------------ */
/* Phase R8 Grade-A: cand26 slot headers -> 0x2E0 pool -> safe rescue    */
/* ------------------------------------------------------------------ */
/* Build one pool Bird object with the exact stock mode selectors:
 *   obj+0x2A0 = m_pos -> 0: +0x234, 1: +0xD0, 2: +0x260
 *   obj+0x298 = m_sz  -> 1: +0xD4, 2: +0x264
 *   obj+0x2B4 = 2 (Bird class per the Grade-A predicate), +0x2AC = sel. */
static void b2_r8_obj(uint8_t *obj, uint32_t pos, uint32_t sz,
                      uint32_t cx, uint32_t cy, uint32_t w, uint32_t h,
                      uint32_t score, uint32_t sel)
{
    memset(obj, 0, Z8P_R8_POOL_OBJ_BYTES);
    put32le(obj + Z8P_R8_OBJ_CLASS_OFF, 2u);
    put32le(obj + Z8P_R8_OBJ_POS_MODE_OFF, pos);
    put32le(obj + Z8P_R8_OBJ_SIZE_MODE_OFF, sz);
    put32le(obj + Z8P_R8_OBJ_SEL_SCORE, sel);
    if (pos == 0u) {
        put16le(obj + Z8P_R8_OBJ_POS0_CX, (uint16_t)cx);
        put16le(obj + Z8P_R8_OBJ_POS0_CY, (uint16_t)cy);
    } else if (pos == 1u) {
        put16le(obj + Z8P_R8_OBJ_POS1_CX, (uint16_t)cx);
        put16le(obj + Z8P_R8_OBJ_POS1_CY, (uint16_t)cy);
    } else if (pos == 2u) {
        put16le(obj + Z8P_R8_OBJ_POS2_CX, (uint16_t)cx);
        put16le(obj + Z8P_R8_OBJ_POS2_CY, (uint16_t)cy);
    }
    if (sz == 1u) {
        put16le(obj + Z8P_R8_OBJ_SIZE1_W, (uint16_t)w);
        put16le(obj + Z8P_R8_OBJ_SIZE1_H, (uint16_t)h);
        put16le(obj + Z8P_R8_OBJ_SIZE1_SCORE, (uint16_t)score);
    } else if (sz == 2u) {
        put16le(obj + Z8P_R8_OBJ_SIZE2_W, (uint16_t)w);
        put16le(obj + Z8P_R8_OBJ_SIZE2_H, (uint16_t)h);
        put16le(obj + Z8P_R8_OBJ_SIZE2_SCORE, (uint16_t)score);
    }
}

static void b2_r8_slot(uint8_t *c26, uint32_t idx, int p0, int p1,
                       int p3, int p4)
{
    uint8_t *h = c26 + Z8P_B2P_SLOT_ARRAY_OFF +
                 (uint64_t)idx * Z8P_B2P_SLOT_STRIDE;

    h[Z8P_R8_SLOT_P0_IDX_OFF] = (uint8_t)(int8_t)p0;
    h[Z8P_R8_SLOT_P1_IDX_OFF] = (uint8_t)(int8_t)p1;
    h[Z8P_R8_SLOT_P3_IDX_OFF] = (uint8_t)(int8_t)p3;
    h[Z8P_R8_SLOT_P4_IDX_OFF] = (uint8_t)(int8_t)p4;
    put32le(h + Z8P_R8_SLOT_STATE_OFF, 2u);
    put32le(h + Z8P_R8_SLOT_STATUS_OFF, 2u);
}

/* Pool address of one part object for index `idx`. */
static uint8_t *b2_r8_part(uint8_t *pool, uint32_t base, uint32_t idx)
{
    return pool + base + (uint64_t)idx * Z8P_R8_POOL_OBJ_STRIDE;
}

static void test_b2p_r8_rescue(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    const uint32_t seq = 0x8A8Au;
    const uint32_t denom_w = 5512u;   /* exactly 2x the 2756 result width  */
    const uint32_t denom_h = 3672u;   /* exactly 2x the 1836 result height */
    uint8_t *ctx;
    uint8_t *c26;
    uint8_t *pool;
    uint8_t *scale;
    uint8_t *rec0;
    uint8_t *d;
    const uint8_t *r8;
    char json[4096], cmd[8192];
    char path[2048];
    char *text = NULL;

    b2_setup();
    ctx = b2_r3_ctx();
    c26 = b2_ddr(0x6000u);
    scale = b2_ddr(0x7000u);
    pool = b2_ddr(0x10000u);
    rec0 = ctx + Z8P_B2P_BIRD_REC0_OFF;
    put16le(scale + Z8P_R8_SCALE_W_OFF, (uint16_t)denom_w);
    put16le(scale + Z8P_R8_SCALE_H_OFF, (uint16_t)denom_h);
    c->b2p.scale_va = (uint64_t)(uintptr_t)scale;

    b2_r3_clear_ctx(seq);
    b2_r3_bird(ctx, 0u, seq, 2u, 1u, 1u, 900u, 1u,
               400u, 300u, 100u, 80u, 900u);
    /* Nikon fields the rescue must preserve: track_id and class_id. */
    put32le(rec0 + 0xB4u, 0x54524B31u);
    put32le(rec0 + 0xD0u, 0x434C5331u);
    z8p_b2_cand_tap(ctx, 0u, 2u, NULL, NULL);
    CHECK(c->b2p.reid.locked == 1u, "R8 rescue: first lock failed");

    /* Slot 3: P0 body (m_pos 0, m_sz 2), P1 head (m_pos 2, m_sz 1),
     * P3 eye/AF (m_pos 1, m_sz 1), P4 (m_pos 1, m_sz 2).
     * Every raw box is 2x its intended post-proc box. */
    b2_r8_obj(b2_r8_part(pool, Z8P_R8_POOL_P0_BASE, 1u), 0u, 2u,
              800u, 600u, 200u, 160u, 902u, 900u);
    b2_r8_obj(b2_r8_part(pool, Z8P_R8_POOL_P1_BASE, 1u), 2u, 1u,
              804u, 584u, 104u, 80u, 700u, 700u);
    b2_r8_obj(b2_r8_part(pool, Z8P_R8_POOL_P3_BASE, 1u), 1u, 1u,
              840u, 620u, 200u, 160u, 910u, 12345u);
    b2_r8_obj(b2_r8_part(pool, Z8P_R8_POOL_P4_BASE, 1u), 1u, 2u,
              830u, 610u, 80u, 60u, 650u, 650u);
    b2_r8_slot(c26, 3u, 1, 1, 1, 1);

    /* A second active slot proves the multi-object counters.  Its P3 box is
     * slightly farther from the prediction and carries a lower sel score,
     * so slot 3 stays the telemetry/rescue choice. */
    b2_r8_obj(b2_r8_part(pool, Z8P_R8_POOL_P3_BASE, 2u), 1u, 1u,
              900u, 700u, 200u, 160u, 880u, 999u);
    b2_r8_slot(c26, 7u, -1, -1, 2, -1);

    /* Normal frame: the runtime calibration agreement must latch. */
    z8p_test_cv += 100000000ull;
    z8p_b2_cand_tap(ctx, 0u, 2u, c26, pool);
    CHECK(c->b2p.pool_cal_ok == 1u,
          "R8 calibration did not latch (denoms=%u/%u)",
          c->b2p.pool_denom_w, c->b2p.pool_denom_h);
    CHECK(c->b2p.pool_denom_w == denom_w &&
          c->b2p.pool_denom_h == denom_h,
          "R8 calibration denoms=%u/%u", c->b2p.pool_denom_w,
          c->b2p.pool_denom_h);
    CHECK(c->b2p.pool_va == (uint64_t)(uintptr_t)pool,
          "R8 pool VA=0x%llX", (unsigned long long)c->b2p.pool_va);
    CHECK(c->b2p.cand26_obj_ok != 0u && c->b2p.cand26_obj_multi != 0u &&
          c->b2p.cand26_obj_bad == 0u,
          "R8 obj counters ok=%u multi=%u bad=%u",
          c->b2p.cand26_obj_ok, c->b2p.cand26_obj_multi,
          c->b2p.cand26_obj_bad);
    CHECK(c->b2p.cand26_p3[0] == 420u && c->b2p.cand26_p3[1] == 310u &&
          c->b2p.cand26_p3[2] == 100u && c->b2p.cand26_p3[3] == 80u &&
          c->b2p.cand26_p3[4] == 910u,
          "R8 mapped P3 telemetry=%u,%u,%u,%u,%u",
          c->b2p.cand26_p3[0], c->b2p.cand26_p3[1],
          c->b2p.cand26_p3[2], c->b2p.cand26_p3[3],
          c->b2p.cand26_p3[4]);
    CHECK(c->b2p.cand26_p0[0] == 400u && c->b2p.cand26_p0[1] == 300u &&
          c->b2p.cand26_p0[2] == 100u && c->b2p.cand26_p0[3] == 80u &&
          c->b2p.cand26_p0[4] == 902u,
          "R8 mapped P0 telemetry=%u,%u,%u,%u,%u",
          c->b2p.cand26_p0[0], c->b2p.cand26_p0[1],
          c->b2p.cand26_p0[2], c->b2p.cand26_p0[3],
          c->b2p.cand26_p0[4]);

    /* Nikon jumps rec0 away from the locked 400/300 bird. */
    put16le(rec0 + 0x20u + 3u * 0x14u + 0x04u, 2000u);
    z8p_test_cv += 100000000ull;
    z8p_b2_cand_tap(ctx, 0u, 2u, c26, pool);
    CHECK(c->b2p.cand26_rescues == 1u, "R8 rescue count=%u",
          c->b2p.cand26_rescues);
    CHECK(b2_r3_get32(rec0 + 0x00u) == seq &&
          b2_r3_get32(rec0 + 0x10u) == 2u &&
          b2_r3_get32(rec0 + 0x14u) == 1u &&
          b2_r3_get32(rec0 + 0x18u) == 1u &&
          b2_r3_get32(rec0 + 0x1Cu) == 910u,
          "R8 rescued header seq=%u type=%u class=%u valid=%u score=%u",
          b2_r3_get32(rec0 + 0x00u), b2_r3_get32(rec0 + 0x10u),
          b2_r3_get32(rec0 + 0x14u), b2_r3_get32(rec0 + 0x18u),
          b2_r3_get32(rec0 + 0x1Cu));
    d = rec0 + 0x20u;
    CHECK(b2_r3_get16(d + 0u * 0x14u + 0x04u) == 400u &&
          b2_r3_get16(d + 0u * 0x14u + 0x06u) == 300u &&
          b2_r3_get16(d + 0u * 0x14u + 0x08u) == 100u &&
          b2_r3_get16(d + 0u * 0x14u + 0x0Au) == 80u &&
          b2_r3_get16(d + 0u * 0x14u + 0x0Cu) == 902u &&
          b2_r3_get16(d + 0u * 0x14u + 0x0Eu) == 0u,
          "R8 rescued P0 body box/flag wrong");
    CHECK(b2_r3_get16(d + 1u * 0x14u + 0x04u) == 402u &&
          b2_r3_get16(d + 1u * 0x14u + 0x06u) == 292u &&
          b2_r3_get16(d + 1u * 0x14u + 0x08u) == 52u &&
          b2_r3_get16(d + 1u * 0x14u + 0x0Au) == 40u &&
          b2_r3_get16(d + 1u * 0x14u + 0x0Eu) == 0u,
          "R8 rescued P1 head box/flag wrong");
    CHECK(b2_r3_get16(d + 3u * 0x14u + 0x04u) == 420u &&
          b2_r3_get16(d + 3u * 0x14u + 0x06u) == 310u &&
          b2_r3_get16(d + 3u * 0x14u + 0x08u) == 100u &&
          b2_r3_get16(d + 3u * 0x14u + 0x0Au) == 80u &&
          b2_r3_get16(d + 3u * 0x14u + 0x0Cu) == 910u &&
          b2_r3_get16(d + 3u * 0x14u + 0x0Eu) == 0u,
          "R8 rescued P3 eye box/flag wrong");
    CHECK(b2_r3_get16(d + 4u * 0x14u + 0x04u) == 415u &&
          b2_r3_get16(d + 4u * 0x14u + 0x06u) == 305u &&
          b2_r3_get16(d + 4u * 0x14u + 0x08u) == 40u &&
          b2_r3_get16(d + 4u * 0x14u + 0x0Au) == 30u &&
          b2_r3_get16(d + 4u * 0x14u + 0x0Eu) == 0u,
          "R8 rescued P4 box/flag wrong");
    CHECK(b2_r3_get32(rec0 + 0xB4u) == 0x54524B31u &&
          b2_r3_get32(rec0 + 0xD0u) == 0x434C5331u,
          "R8 rescue did not preserve track_id/class_id");
    CHECK(b2_r3_get32(rec0 + 0x100u + 0x10u) == 7u &&
          b2_r3_get32(rec0 + 0x100u + 0xB4u) == 0x54524B31u &&
          b2_r3_get32(rec0 + 0x200u + 0x10u) == 7u &&
          b2_r3_get32(rec0 + 0x300u + 0x10u) == 7u,
          "R8 rescued aliases are not type-7 copies");

    /* Absent P4 in the same slot must be deactivated, not left as a ghost. */
    b2_r8_slot(c26, 3u, 1, 1, 1, -1);
    put16le(rec0 + 0x20u + 3u * 0x14u + 0x04u, 3000u);
    z8p_test_cv += 100000000ull;
    z8p_b2_cand_tap(ctx, 0u, 2u, c26, pool);
    CHECK(c->b2p.cand26_rescues == 2u, "R8 second rescue count=%u",
          c->b2p.cand26_rescues);
    CHECK(b2_r3_get16(d + 4u * 0x14u + 0x08u) == 0u &&
          b2_r3_get16(d + 4u * 0x14u + 0x0Au) == 0u &&
          b2_r3_get16(d + 4u * 0x14u + 0x0Eu) == 1u,
          "R8 absent P4 was not deactivated");

    /* File + parser round-trip of the new Grade-A block. */
    CHECK(z8p_b2_write(c) == 1, "R8 rescue b2 write failed");
    r8 = g_b2_file + Z8P_B2P_REID_OFF;
    CHECK(b2_r3_get32(r8 + Z8P_R8_MAGIC) == Z8P_R8_MAGIC_VAL,
          "R8 file magic");
    CHECK(b2_r3_get32(r8 + Z8P_R8_RESCUES) == 2u &&
          b2_r3_get32(r8 + Z8P_R8_POOL_CAL_OK) == 1u &&
          b2_r3_get32(r8 + Z8P_R8_OBJ_BAD) == 0u,
          "R8 file counters rescues=%u cal=%u bad=%u",
          b2_r3_get32(r8 + Z8P_R8_RESCUES),
          b2_r3_get32(r8 + Z8P_R8_POOL_CAL_OK),
          b2_r3_get32(r8 + Z8P_R8_OBJ_BAD));
    CHECK(b2_r3_get16(r8 + Z8P_R8_DENOM_W) == denom_w &&
          b2_r3_get16(r8 + Z8P_R8_DENOM_H) == denom_h,
          "R8 file denoms");
    CHECK(b2_r3_get32(r8 + Z8P_R8_POOL_VA) ==
          (uint32_t)((uint64_t)(uintptr_t)pool & 0xFFFFFFFFull) &&
          b2_r3_get32(r8 + Z8P_R8_POOL_VA + 4u) ==
          (uint32_t)((uint64_t)(uintptr_t)pool >> 32),
          "R8 file pool VA");
    CHECK(b2_r3_get16(r8 + Z8P_R8_P3 + 0u) == 420u &&
          b2_r3_get16(r8 + Z8P_R8_P0 + 0u) == 400u,
          "R8 file decoded P3/P0");
    snprintf(path, sizeof(path), "%s/Z8BR_B2P.BIN", g_outdir);
    snprintf(json, sizeof(json), "%s/b2_parse_r8.json", g_outdir);
    snprintf(cmd, sizeof(cmd), "%s %s \"%s\" --json \"%s\" >/dev/null",
             "python3", g_b2p_parser, path, json);
    CHECK(system(cmd) == 0, "R8 parse_b2p failed: %s", cmd);
    if (b2_r3_read_json(json, &text)) {
        CHECK(strstr(text, "\"cand26_rescues\": 2") != NULL,
              "R8 JSON rescues missing");
        CHECK(strstr(text, "\"cand26_obj_ok\"") != NULL &&
              strstr(text, "\"cand26_obj_multi\"") != NULL,
              "R8 JSON obj counters missing");
        CHECK(strstr(text, "\"cand26_p3\"") != NULL &&
              strstr(text, "\"cand26_p0\"") != NULL,
              "R8 JSON decoded P3/P0 missing");
        CHECK(strstr(text, "\"pool_cal_ok\": 1") != NULL &&
              strstr(text, "\"pool_denom_w\": 5512") != NULL,
              "R8 JSON calibration missing");
        CHECK(strstr(text, "\"mode_overrides\"") != NULL,
              "R8 JSON mode_overrides missing");
        free(text);
    } else {
        CHECK(0, "R8 parser JSON missing");
    }

    /* ---- FAIL-SAFE A: out-of-range calibration must never write rec0. */
    b2_setup();
    ctx = b2_r3_ctx();
    c26 = b2_ddr(0x6000u);
    scale = b2_ddr(0x7000u);
    pool = b2_ddr(0x10000u);
    rec0 = ctx + Z8P_B2P_BIRD_REC0_OFF;
    put16le(scale + Z8P_R8_SCALE_W_OFF, 32u);   /* below the 64 floor */
    put16le(scale + Z8P_R8_SCALE_H_OFF, 32u);
    c->b2p.scale_va = (uint64_t)(uintptr_t)scale;
    b2_r3_clear_ctx(seq);
    b2_r3_bird(ctx, 0u, seq, 2u, 1u, 1u, 900u, 1u,
               400u, 300u, 100u, 80u, 900u);
    z8p_b2_cand_tap(ctx, 0u, 2u, c26, pool);
    CHECK(c->b2p.reid.locked == 1u, "R8 uncal first lock failed");
    CHECK(c->b2p.pool_cal_ok == 0u, "R8 uncal latch=%u",
          c->b2p.pool_cal_ok);
    put16le(rec0 + 0x20u + 3u * 0x14u + 0x04u, 2000u);
    z8p_test_cv += 100000000ull;
    z8p_b2_cand_tap(ctx, 0u, 2u, c26, pool);
    CHECK(c->b2p.cand26_rescues == 0u,
          "R8 uncalibrated rescue wrote rec0 (count=%u)",
          c->b2p.cand26_rescues);
    CHECK(b2_r3_get16(rec0 + 0x20u + 3u * 0x14u + 0x04u) != 420u,
          "R8 uncalibrated rescue installed the pool box");

    /* ---- FAIL-SAFE B: a valid but MISMATCHED scale must not rescue. */
    b2_setup();
    ctx = b2_r3_ctx();
    c26 = b2_ddr(0x6000u);
    scale = b2_ddr(0x7000u);
    pool = b2_ddr(0x10000u);
    rec0 = ctx + Z8P_B2P_BIRD_REC0_OFF;
    put16le(scale + Z8P_R8_SCALE_W_OFF, 5512u);
    put16le(scale + Z8P_R8_SCALE_H_OFF, 3672u);
    c->b2p.scale_va = (uint64_t)(uintptr_t)scale;
    b2_r3_clear_ctx(seq);
    b2_r3_bird(ctx, 0u, seq, 2u, 1u, 1u, 900u, 1u,
               400u, 300u, 100u, 80u, 900u);
    /* The pool says 1000/1000 while rec0 says 400/300: agreement fails. */
    b2_r8_obj(b2_r8_part(pool, Z8P_R8_POOL_P3_BASE, 1u), 1u, 1u,
              2000u, 2000u, 120u, 100u, 910u, 12345u);
    b2_r8_slot(c26, 3u, -1, -1, 1, -1);
    z8p_test_cv += 100000000ull;
    z8p_b2_cand_tap(ctx, 0u, 2u, c26, pool);   /* locks */
    z8p_test_cv += 100000000ull;
    z8p_b2_cand_tap(ctx, 0u, 2u, c26, pool);   /* gate runs, disagrees */
    CHECK(c->b2p.pool_cal_ok == 0u,
          "R8 mismatched scale latched cal_ok=%u", c->b2p.pool_cal_ok);
    put16le(rec0 + 0x20u + 3u * 0x14u + 0x04u, 2000u);
    z8p_test_cv += 100000000ull;
    z8p_b2_cand_tap(ctx, 0u, 2u, c26, pool);
    CHECK(c->b2p.cand26_rescues == 0u,
          "R8 mismatched scale rescued count=%u", c->b2p.cand26_rescues);

    /* ---- FAIL-SAFE C: saved_valid == 0 blocks the write even when the
     * calibration latch is on. */
    b2_setup();
    ctx = b2_r3_ctx();
    c26 = b2_ddr(0x6000u);
    scale = b2_ddr(0x7000u);
    pool = b2_ddr(0x10000u);
    rec0 = ctx + Z8P_B2P_BIRD_REC0_OFF;
    put16le(scale + Z8P_R8_SCALE_W_OFF, 5512u);
    put16le(scale + Z8P_R8_SCALE_H_OFF, 3672u);
    c->b2p.scale_va = (uint64_t)(uintptr_t)scale;
    b2_r3_clear_ctx(seq);
    b2_r3_bird(ctx, 0u, seq, 2u, 1u, 1u, 900u, 1u,
               400u, 300u, 100u, 80u, 900u);
    b2_r8_obj(b2_r8_part(pool, Z8P_R8_POOL_P3_BASE, 1u), 0u, 1u,
              840u, 620u, 200u, 160u, 910u, 12345u);
    b2_r8_slot(c26, 3u, -1, -1, 1, -1);
    z8p_b2_cand_tap(ctx, 0u, 2u, c26, pool);
    z8p_test_cv += 100000000ull;
    z8p_b2_cand_tap(ctx, 0u, 2u, c26, pool);
    CHECK(c->b2p.pool_cal_ok == 1u && c->b2p.reid.saved_valid == 1u,
          "R8 saved_valid precondition");
    c->b2p.reid.saved_valid = 0u;
    put16le(rec0 + 0x20u + 3u * 0x14u + 0x04u, 2000u);
    z8p_test_cv += 100000000ull;
    z8p_b2_cand_tap(ctx, 0u, 2u, c26, pool);
    CHECK(c->b2p.cand26_rescues == 0u,
          "R8 saved_valid==0 rescue count=%u", c->b2p.cand26_rescues);

    /* ---- BAD POOL OBJECT: a non-negative index outside the pool span is
     * rejected by z8p_b2_ptr_ok and counted, never dereferenced. */
    b2_setup();
    ctx = b2_r3_ctx();
    c26 = b2_ddr(0x6000u);
    pool = b2_ddr(B2_DDR_BYTES - 0x1000u);
    b2_r3_clear_ctx(seq);
    b2_r3_bird(ctx, 0u, seq, 2u, 1u, 1u, 900u, 1u,
               400u, 300u, 100u, 80u, 900u);
    b2_r8_slot(c26, 3u, -1, -1, 0, -1);
    z8p_b2_cand_tap(ctx, 0u, 2u, c26, pool);
    CHECK(c->b2p.cand26_obj_bad != 0u,
          "R8 bad pool object not counted (bad=%u)",
          c->b2p.cand26_obj_bad);

    /* 0-ms user override: D[0]+0x04 != 6 releases immediately and writes
     * no record byte. */
    put32le(b2_ddr(0x0480u + 0x04u), 5u);
    put32le(rec0 + 0x80u, 0xA5A5A5A5u);
    z8p_test_cv += 100000000ull;
    z8p_b2_cand_tap(ctx, 0u, 2u, c26, pool);
    CHECK(c->b2p.reid.locked == 0u && c->b2p.mode_overrides == 1u,
          "R8 0-ms override locked=%u overrides=%u",
          c->b2p.reid.locked, c->b2p.mode_overrides);
    CHECK(b2_r3_get32(rec0 + 0x80u) == 0xA5A5A5A5u,
          "R8 0-ms override wrote rec0");
    put32le(b2_ddr(0x0480u + 0x04u), 6u);

    printf("R8 Grade-A cand26/pool rescue PASS calibrated 0x2E0 pool, "
           "m_pos/m_sz modes, flag=0, track/class preserved, "
           "uncal/mismatch/saved_valid fail-safe, 0-ms override, "
           "file+parser\n");
}

/* ------------------------------------------------------------------ */
/* Phase R9 (04.52.rA): the four real-silicon multi-bird root causes    */
/* ------------------------------------------------------------------ */
/* One pool object with an explicit obj+0x2B4 class word. */
static void b2_r9_obj_cls(uint8_t *obj, uint32_t cls, uint32_t pos,
                          uint32_t sz, uint32_t cx, uint32_t cy,
                          uint32_t w, uint32_t h, uint32_t score,
                          uint32_t sel)
{
    b2_r8_obj(obj, pos, sz, cx, cy, w, h, score, sel);
    put32le(obj + Z8P_R8_OBJ_CLASS_OFF, cls);
}

/* Write one Nikon record part descriptor: rec+0x20 + 0x14*slot. */
static void b2_r9_part(uint8_t *rec, uint32_t slot, uint32_t cx,
                       uint32_t cy, uint32_t w, uint32_t h,
                       uint32_t score, uint32_t flag)
{
    uint8_t *d = rec + 0x20u + (uint64_t)slot * 0x14u;

    put16le(d + 0x00u, (uint16_t)(slot + 1u));
    put16le(d + 0x04u, (uint16_t)cx);
    put16le(d + 0x06u, (uint16_t)cy);
    put16le(d + 0x08u, (uint16_t)w);
    put16le(d + 0x0Au, (uint16_t)h);
    put16le(d + 0x0Cu, (uint16_t)score);
    put16le(d + 0x0Eu, (uint16_t)flag);
}

static void b2_r9_scale(z8p_control_t *c, uint8_t *scale)
{
    put16le(scale + Z8P_R8_SCALE_W_OFF, 5512u);   /* exactly 2x 2756 */
    put16le(scale + Z8P_R8_SCALE_H_OFF, 3672u);   /* exactly 2x 1836 */
    c->b2p.scale_va = (uint64_t)(uintptr_t)scale;
}

static void test_b2p_r9_fixes(const char *parser, const char *python)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    const uint32_t seq = 0x9A9Au;
    uint8_t *ctx, *c26, *pool, *scale, *rec0;
    const uint8_t *r9;
    char path[2048], json[2048], cmd[8192], *text = NULL;
    FILE *f;
    long n;
    uint32_t base_rejects;

    /* ---- A. Fix #1: Bird is (cls & ~1u) == 2u; 1/4 are NOT Bird.
     * Slot order 0/1/2/3 = class 1 (Animal), 4 (reject), 2 (Bird),
     * 3 (Bird).  Every one has a live box, so the class predicate alone
     * decides acceptance. */
    b2_setup();
    ctx = b2_r3_ctx();
    c26 = b2_ddr(0x6000u);
    scale = b2_ddr(0x7000u);
    pool = b2_ddr(0x10000u);
    b2_r9_scale(c, scale);
    b2_r3_clear_ctx(seq);
    b2_r3_bird(ctx, 0u, seq, 2u, 1u, 1u, 900u, 1u,
               400u, 300u, 100u, 80u, 900u);
    rec0 = ctx + Z8P_B2P_BIRD_REC0_OFF;
    z8p_b2_cand_tap(ctx, 0u, 2u, NULL, NULL);
    CHECK(c->b2p.reid.locked == 1u, "R9 A first lock failed");
    CHECK(c->b2p.reid.locked_part == 3u, "R9 A locked_part=%u",
          c->b2p.reid.locked_part);

    b2_r9_obj_cls(b2_r8_part(pool, Z8P_R8_POOL_P3_BASE, 1u), 1u, 0u, 2u,
                  800u, 600u, 200u, 160u, 700u, 90u);
    b2_r9_obj_cls(b2_r8_part(pool, Z8P_R8_POOL_P3_BASE, 2u), 4u, 1u, 1u,
                  800u, 600u, 200u, 160u, 700u, 91u);
    b2_r9_obj_cls(b2_r8_part(pool, Z8P_R8_POOL_P3_BASE, 3u), 2u, 0u, 2u,
                  800u, 600u, 200u, 160u, 910u, 100u);
    b2_r9_obj_cls(b2_r8_part(pool, Z8P_R8_POOL_P3_BASE, 4u), 3u, 0u, 2u,
                  800u, 600u, 200u, 160u, 911u, 101u);
    b2_r8_slot(c26, 0u, -1, -1, 1, -1);
    b2_r8_slot(c26, 1u, -1, -1, 2, -1);
    b2_r8_slot(c26, 2u, -1, -1, 3, -1);
    b2_r8_slot(c26, 3u, -1, -1, 4, -1);
    z8p_test_cv += 100000000ull;
    z8p_b2_cand_tap(ctx, 0u, 2u, c26, pool);
    CHECK(c->b2p.cand26_obj_ok >= 2u,
          "R9 A class 2/3 not accepted (ok=%u)", c->b2p.cand26_obj_ok);
    CHECK(c->b2p.cand26_obj_bad >= 2u,
          "R9 A class 1/4 not rejected (bad=%u)", c->b2p.cand26_obj_bad);
    CHECK(c->b2p.cand26_bad_cls == 4u,
          "R9 A bad_cls=%u (want 4)", c->b2p.cand26_bad_cls);
    CHECK(c->b2p.cand26_bad_pos == 0u && c->b2p.cand26_bad_sz == 0u,
          "R9 A bad_pos=%u bad_sz=%u", c->b2p.cand26_bad_pos,
          c->b2p.cand26_bad_sz);
    CHECK(c->b2p.cand26_last_bad_raw == 0x01010004u,
          "R9 A last_bad_raw=0x%08X", c->b2p.cand26_last_bad_raw);
    CHECK(c->b2p.pool_cal_ok == 1u,
          "R9 A calibration with class 2/3 latched cal_ok=%u",
          c->b2p.pool_cal_ok);
    CHECK(c->b2p.reid.rejects == 0u && c->b2p.reid.locked == 1u,
          "R9 A rejects=%llu locked=%u",
          (unsigned long long)c->b2p.reid.rejects, c->b2p.reid.locked);

    /* ---- R19 container: 28,420 B, IEEE CRC32 and R19T round-trip. */
    c->r19.vote.calls = 13u;
    c->r19.vote.n2_calls = 11u;
    c->r19.vote.splits = 4u;
    c->r19.vote.overrides = 2u;
    c->r19.vote.max_n = 493u;
    c->r19.vote.last_n = 480u;
    c->r19.vote.last_t = -777;
    c->r19.vote.t_max = 1024;
    c->r19.vote.prev_pos = 1234;
    c->r19.vote.prev_valid = 1u;
    c->r19.vote.last_out = 1200;
    c->r19.vote.max_spread = 5000;
    c->r19.vote.last_spread = 400;
    c->r19.vote.n2_sum = 20345u;
    c->r19.vote.shadow_splits = 7u;
    c->r19.vote.shadow_overrides = 3u;
    c->r19.vote.shadow_last_out = 1100;
    {
        uint32_t hi;
        for (hi = 0u; hi < 8u; hi++) c->r19.vote.spread_hist[hi] = hi + 1u;
    }
    c->r19.coast.calls = 9u;
    c->r19.coast.holds = 3u;
    c->r19.coast.releases = 2u;
    c->r19.coast.run = 0u;
    c->r19.coast.min_err = -100;
    c->r19.coast.max_err = 200;
    c->r19.coast.last_raw = 150;
    c->r19.coast.last_out = 120;
    c->r19.coast.last_t = 1024;
    c->r19.vis.gear = 2u;
    c->r19.vis.db = 1376u;
    c->r19.vis.cx = 512u;
    c->r19.vis.cy = 340u;
    c->r19.bird_reject_mask = 0x2Au;
    c->r19.ai.animal_mode_calls = 6u;
    c->r19.ai.animal_class2_calls = 5u;
    c->r19.ai.animal_gate_pass = 4u;
    c->r19.ai.animal_worker_runs = 3u;
    c->r19.ai.animal_write_p4 = 2u;
    c->r19.ai.animal_write_p0 = 1u;
    c->r19.ai.neon_runs = 7u;
    c->r19.ai.neon_last_us = 3000u;
    c->r19.ai.crc_skips = 6u;
    c->r19.animal.p1_runs = 12u;
    c->r19.animal.write_p1 = 9u;
    c->r19.vote.vote_grid_ok = 5u;
    c->r19.vote.vote_grid_cells_last = 9u | (2u << 8) | (1u << 16);
    c->l2.adapt_tightens = 17u;
    c->l2.adapt_ff_widens = 0x1234u;
    c->l2.adapt_writes = 0x5678u;
    c->l2.adapt_cur_gear = 2u;
    c->l2.adapt_max_gear = 1u;
    c->l2.ff_pub = 0x000000000000152Aull;
    CHECK(z8p_b2_write(c) == 1, "R19 file write failed");
    CHECK(b2_r3_get32(g_b2_file + Z8P_B2P_H_FILE_BYTES) == 28420u,
          "R19 header file_bytes=%u",
          b2_r3_get32(g_b2_file + Z8P_B2P_H_FILE_BYTES));
    r9 = g_b2_file + Z8P_B2P_REID_OFF;
    CHECK(b2_r3_get32(r9 + Z8P_R3_BYTES) == 0xB80u,
          "R19 reid bytes=%u", b2_r3_get32(r9 + Z8P_R3_BYTES));
    CHECK(b2_r3_get32(r9 + Z8P_R19_T_MAGIC_OFF) == Z8P_R19_T_MAGIC_VAL &&
          b2_r3_get32(r9 + Z8P_R19_T_VERSION_OFF) == Z8P_R19_T_VERSION &&
          b2_r3_get32(r9 + Z8P_R19_T_SIZE_OFF) == Z8P_R19_T_BYTES &&
          b2_r3_get32(r9 + Z8P_R19_T_VOTE_CALLS_OFF) == 13u &&
          b2_r3_get32(r9 + Z8P_R19_T_VOTE_N2_CALLS_OFF) == 11u &&
          b2_r3_get32(r9 + Z8P_R19_T_VOTE_SPLITS_OFF) == 4u &&
          b2_r3_get32(r9 + Z8P_R19_T_VOTE_OVERRIDES_OFF) == 2u &&
          b2_r3_get32(r9 + Z8P_R19_T_VOTE_MAXN_OFF) == 493u &&
          b2_r3_get32(r9 + Z8P_R19_T_VOTE_LASTN_OFF) == 480u &&
          (int32_t)b2_r3_get32(r9 + Z8P_R19_T_VOTE_LAST_T_OFF) == -777 &&
          (int32_t)b2_r3_get32(r9 + Z8P_R19_T_VOTE_T_MAX_OFF) == 1024 &&
          (int32_t)b2_r3_get32(r9 + Z8P_R19_T_VOTE_PREV_POS_OFF) == 1234 &&
          b2_r3_get32(r9 + Z8P_R19_T_VOTE_PREV_VALID_OFF) == 1u &&
          (int32_t)b2_r3_get32(r9 + Z8P_R19_T_VOTE_LAST_OUT_OFF) == 1200 &&
          (int32_t)b2_r3_get32(r9 + Z8P_R19_T_VOTE_MAX_SPREAD_OFF) == 5000 &&
          (int32_t)b2_r3_get32(r9 + Z8P_R19_T_VOTE_LAST_SPREAD_OFF) == 400 &&
          b2_r3_get32(r9 + Z8P_R19_T_VOTE_N2_SUM_OFF) == 20345u &&
          b2_r3_get32(r9 + Z8P_R19_T_VOTE_SHADOW_SPLITS_OFF) == 7u &&
          b2_r3_get32(r9 + Z8P_R19_T_VOTE_SHADOW_OVERRIDES_OFF) == 3u &&
          (int32_t)b2_r3_get32(r9 + Z8P_R19_T_VOTE_SHADOW_LAST_OUT_OFF) ==
              1100 &&
          b2_r3_get32(r9 + Z8P_R19_T_VOTE_SPREAD_HIST_OFF + 28u) == 8u &&
          b2_r3_get32(r9 + Z8P_R19_T_COAST_CALLS_OFF) == 9u &&
          b2_r3_get32(r9 + Z8P_R19_T_COAST_HOLDS_OFF) == 3u &&
          b2_r3_get32(r9 + Z8P_R19_T_COAST_RELEASES_OFF) == 2u &&
          b2_r3_get32(r9 + Z8P_R19_T_COAST_RUN_OFF) == 0u &&
          (int32_t)b2_r3_get32(r9 + Z8P_R19_T_COAST_MIN_ERR_OFF) == -100 &&
          (int32_t)b2_r3_get32(r9 + Z8P_R19_T_COAST_MAX_ERR_OFF) == 200 &&
          (int32_t)b2_r3_get32(r9 + Z8P_R19_T_COAST_LAST_RAW_OFF) == 150 &&
          (int32_t)b2_r3_get32(r9 + Z8P_R19_T_COAST_LAST_OUT_OFF) == 120 &&
          (int32_t)b2_r3_get32(r9 + Z8P_R19_T_COAST_LAST_T_OFF) == 1024 &&
          b2_r3_get32(r9 + Z8P_R19_T_VIS_GEAR_OFF) == 2u &&
          b2_r3_get32(r9 + Z8P_R19_T_VIS_DB_OFF) == 1376u &&
          b2_r3_get32(r9 + Z8P_R19_T_VIS_CX_OFF) == 512u &&
          b2_r3_get32(r9 + Z8P_R19_T_VIS_CY_OFF) == 340u &&
          b2_r3_get32(r9 + Z8P_R19_T_BIRD_REJECT_MASK_OFF) == 0x2Au &&
          b2_r3_get32(r9 + Z8P_R19_T_ANIMAL_MODE_CALLS_OFF) == 6u &&
          b2_r3_get32(r9 + Z8P_R19_T_ANIMAL_CLASS2_CALLS_OFF) == 5u &&
          b2_r3_get32(r9 + Z8P_R19_T_ANIMAL_GATE_PASS_OFF) == 4u &&
          b2_r3_get32(r9 + Z8P_R19_T_ANIMAL_WORKER_RUNS_OFF) == 3u &&
          b2_r3_get32(r9 + Z8P_R19_T_ANIMAL_WRITE_P4_OFF) == 2u &&
          b2_r3_get32(r9 + Z8P_R19_T_ANIMAL_WRITE_P0_OFF) == 1u &&
          b2_r3_get32(r9 + Z8P_R19_T_NEON_RUNS_OFF) == 7u &&
          b2_r3_get32(r9 + Z8P_R19_T_NEON_LAST_US_OFF) == 3000u &&
          b2_r3_get32(r9 + Z8P_R19_T_CRC_SKIPS_OFF) == 6u &&
          b2_r3_get32(r9 + Z8P_R19_T_ANIMAL_P1_RUNS_OFF) == 12u &&
          b2_r3_get32(r9 + Z8P_R19_T_ANIMAL_WRITE_P1_OFF) == 9u &&
          b2_r3_get32(r9 + Z8P_R19_T_VOTE_GRID_OK_OFF) == 5u &&
          b2_r3_get32(r9 + Z8P_R19_T_VOTE_GRID_CELLS_OFF) ==
              (9u | (2u << 8) | (1u << 16)) &&
          b2_r3_get32(r9 + Z8P_R19_T_L2_TIGHTENS_OFF) == 17u &&
          b2_r3_get32(r9 + Z8P_R19_T_L2_WIDENS_WRITES_OFF) ==
              0x56781234u &&
          b2_r3_get32(r9 + Z8P_R19_T_L2_STATE_FF_OFF) == 0x152A0102u,
          "R19 R19T telemetry block mismatch");
    {
        uint32_t off;
        uint32_t tail_bad = 0u;

        for (off = Z8P_R19_T_END; off < 0xB80u; off += 4u) {
            if (b2_r3_get32(r9 + off) != 0u) tail_bad++;
        }
        CHECK(tail_bad == 0u, "R19 retired GR15/R16T tail not zero (%u words)",
              tail_bad);
    }
    CHECK(b2_r3_get32(r9 + Z8P_R9_CAND26_BAD_CLS) == 4u &&
          b2_r3_get32(r9 + Z8P_R9_CAND26_BAD_POS) == 0u &&
          b2_r3_get32(r9 + Z8P_R9_CAND26_BAD_SZ) == 0u &&
          b2_r3_get32(r9 + Z8P_R9_CAND26_LAST_BAD_RAW) == 0x01010004u,
          "R9 file tail cls=%u pos=%u sz=%u raw=0x%08X",
          b2_r3_get32(r9 + Z8P_R9_CAND26_BAD_CLS),
          b2_r3_get32(r9 + Z8P_R9_CAND26_BAD_POS),
          b2_r3_get32(r9 + Z8P_R9_CAND26_BAD_SZ),
          b2_r3_get32(r9 + Z8P_R9_CAND26_LAST_BAD_RAW));
    snprintf(path, sizeof(path), "%s/Z8BR_B2P.BIN", g_outdir);
    f = fopen(path, "rb");
    CHECK(f != NULL, "R16 missing %s", path);
    if (f != NULL) {
        fseek(f, 0, SEEK_END);
        n = ftell(f);
        fclose(f);
        CHECK(n == 28420L, "R16 container length %ld (want 28420)", n);
    }
    snprintf(json, sizeof(json), "%s/b2_parse_r16.json", g_outdir);
    snprintf(cmd, sizeof(cmd), "%s %s \"%s\" --json \"%s\" >/dev/null",
             python, parser, path, json);
    CHECK(system(cmd) == 0, "R16 parse_b2p failed: %s", cmd);
    if (b2_r3_read_json(json, &text)) {
        CHECK(strstr(text, "\"file_bytes\": 28420") != NULL,
              "R16 JSON file_bytes missing");
        CHECK(strstr(text, "\"bytes\": 2944") != NULL,
              "R16 JSON reid bytes missing");
        CHECK(strstr(text, "\"magic_hex\": \"0x54393152\"") != NULL &&
              strstr(text, "\"magic_ok\": true") != NULL,
              "R19 JSON R19T magic missing");
        CHECK(strstr(text, "\"vote_calls\": 13") != NULL &&
              strstr(text, "\"vote_n2_calls\": 11") != NULL &&
              strstr(text, "\"vote_splits\": 4") != NULL &&
              strstr(text, "\"vote_overrides\": 2") != NULL &&
              strstr(text, "\"vote_max_n\": 493") != NULL &&
              strstr(text, "\"vote_last_n\": 480") != NULL &&
              strstr(text, "\"vote_last_t\": -777") != NULL &&
              strstr(text, "\"vote_t_max\": 1024") != NULL &&
              strstr(text, "\"vote_prev_pos\": 1234") != NULL &&
              strstr(text, "\"vote_last_out\": 1200") != NULL &&
              strstr(text, "\"vote_max_spread\": 5000") != NULL &&
              strstr(text, "\"vote_last_spread\": 400") != NULL &&
              strstr(text, "\"vote_n2_sum\": 20345") != NULL &&
              strstr(text, "\"vote_shadow_splits\": 7") != NULL &&
              strstr(text, "\"vote_shadow_overrides\": 3") != NULL &&
              strstr(text, "\"vote_shadow_last_out\": 1100") != NULL,
              "R19 JSON vote/shadow block missing");
        CHECK(strstr(text, "\"coast_calls\": 9") != NULL &&
              strstr(text, "\"coast_holds\": 3") != NULL &&
              strstr(text, "\"coast_releases\": 2") != NULL &&
              strstr(text, "\"coast_min_err\": -100") != NULL &&
              strstr(text, "\"coast_max_err\": 200") != NULL &&
              strstr(text, "\"coast_last_raw\": 150") != NULL &&
              strstr(text, "\"coast_last_out\": 120") != NULL &&
              strstr(text, "\"coast_last_t\": 1024") != NULL,
              "R19 JSON coast block missing");
        CHECK(strstr(text, "\"vis_gear\": 2") != NULL &&
              strstr(text, "\"vis_db\": 1376") != NULL &&
              strstr(text, "\"vis_cx\": 512") != NULL &&
              strstr(text, "\"vis_cy\": 340") != NULL,
              "R19 JSON visual seqlock missing");
        CHECK(strstr(text, "\"bird_reject_mask\": 42") != NULL &&
              strstr(text, "\"animal_mode_calls\": 6") != NULL &&
              strstr(text, "\"animal_class2_calls\": 5") != NULL &&
              strstr(text, "\"animal_gate_pass\": 4") != NULL &&
              strstr(text, "\"animal_worker_runs\": 3") != NULL &&
              strstr(text, "\"animal_write_p4\": 2") != NULL &&
              strstr(text, "\"animal_write_p0\": 1") != NULL,
              "R19 JSON animal/reject block missing");
        CHECK(strstr(text, "\"neon_runs\": 7") != NULL &&
              strstr(text, "\"neon_last_us\": 3000") != NULL &&
              strstr(text, "\"crc_skips\": 6") != NULL &&
              strstr(text, "\"animal_p1_runs\": 12") != NULL &&
              strstr(text, "\"animal_write_p1\": 9") != NULL,
              "R19 JSON NEON/P1 counters missing");
        CHECK(strstr(text, "\"vote_grid_ok\": 5") != NULL &&
              strstr(text, "\"vote_grid_count\": 9") != NULL &&
              strstr(text, "\"vote_grid_row0\": 2") != NULL &&
              strstr(text, "\"vote_grid_col0\": 1") != NULL,
              "R19 JSON grid consensus missing");
        CHECK(strstr(text, "\"l2_tightens\": 17") != NULL &&
              strstr(text, "\"l2_ff_widens\": 4660") != NULL &&
              strstr(text, "\"l2_writes\": 22136") != NULL &&
              strstr(text, "\"l2_cur_gear\": 2") != NULL &&
              strstr(text, "\"l2_max_gear\": 1") != NULL &&
              strstr(text, "\"l2_pub_mean_y\": 42") != NULL &&
              strstr(text, "\"l2_pub_grad_x\": 21") != NULL,
              "R19 JSON adaptive Gear mirror missing");
        CHECK(strstr(text, "\"crc32_ok\": true") != NULL,
              "R19 JSON CRC32 not ok");
        CHECK(strstr(text, "\"r8_magic\": true") != NULL,
              "R9 JSON R8 magic check missing");
        free(text);
    } else {
        CHECK(0, "R19 parser JSON missing");
    }

    /* ---- B. Fix #1 part-matched calibration: rec0 has P3 (72x65) + P0
     * (240x180), the cand26 slot has ONLY P0.  R8 compared the slot P0
     * (240x180) against rec0's P3 (72x65) and never agreed. */
    b2_setup();
    ctx = b2_r3_ctx();
    c26 = b2_ddr(0x6000u);
    scale = b2_ddr(0x7000u);
    pool = b2_ddr(0x10000u);
    b2_r9_scale(c, scale);
    b2_r3_clear_ctx(seq);
    b2_r3_bird(ctx, 0u, seq, 2u, 1u, 1u, 900u, 1u,
               420u, 310u, 72u, 65u, 900u);
    rec0 = ctx + Z8P_B2P_BIRD_REC0_OFF;
    b2_r9_part(rec0, 0u, 400u, 300u, 240u, 180u, 880u, 0u);
    z8p_b2_cand_tap(ctx, 0u, 2u, NULL, NULL);
    CHECK(c->b2p.reid.locked == 1u && c->b2p.reid.locked_part == 3u &&
          c->b2p.reid.body_w == 72u && c->b2p.reid.body_h == 65u,
          "R9 B P3 lock part=%u body=%ux%u", c->b2p.reid.locked_part,
          c->b2p.reid.body_w, c->b2p.reid.body_h);
    b2_r8_obj(b2_r8_part(pool, Z8P_R8_POOL_P0_BASE, 1u), 0u, 2u,
              800u, 600u, 480u, 360u, 905u, 500u);
    b2_r8_slot(c26, 0u, 1, -1, -1, -1);
    z8p_test_cv += 100000000ull;
    z8p_b2_cand_tap(ctx, 0u, 2u, c26, pool);
    CHECK(c->b2p.pool_cal_ok == 1u,
          "R9 B part-matched P0 calibration did not latch (cal=%u)",
          c->b2p.pool_cal_ok);
    CHECK(c->b2p.cand26_obj_bad == 0u,
          "R9 B slot-only-P0 counted as a mismatch (bad=%u)",
          c->b2p.cand26_obj_bad);

    /* ---- C. Fix #2 spatial floor: P3 lock 71x64, 120 px hop must MATCH,
     * a 500 px neighbour must be rejected. */
    b2_setup();
    ctx = b2_r3_ctx();
    c26 = b2_ddr(0x6000u);
    scale = b2_ddr(0x7000u);
    pool = b2_ddr(0x10000u);
    b2_r9_scale(c, scale);
    b2_r3_clear_ctx(seq);
    b2_r3_bird(ctx, 0u, seq, 2u, 1u, 1u, 900u, 1u,
               1000u, 900u, 71u, 64u, 900u);
    rec0 = ctx + Z8P_B2P_BIRD_REC0_OFF;
    z8p_b2_cand_tap(ctx, 0u, 2u, NULL, NULL);
    CHECK(c->b2p.reid.locked == 1u && c->b2p.reid.body_w == 71u,
          "R9 C P3 lock failed");
    base_rejects = (uint32_t)c->b2p.reid.rejects;
    b2_r3_bird(ctx, 0u, seq, 2u, 1u, 1u, 900u, 1u,
               1120u, 900u, 71u, 64u, 900u);
    z8p_test_cv += 100000000ull;
    z8p_b2_cand_tap(ctx, 0u, 2u, c26, pool);
    CHECK(c->b2p.reid.locked == 1u && c->b2p.reid.rejects == base_rejects,
          "R9 C 120 px hop rejected (locked=%u rejects=%llu)",
          c->b2p.reid.locked, (unsigned long long)c->b2p.reid.rejects);
    CHECK(c->b2p.reid.cx > 1020 && c->b2p.reid.cx < 1120,
          "R9 C 120 px hop not matched (cx=%d)", c->b2p.reid.cx);
    b2_r3_bird(ctx, 0u, seq, 2u, 1u, 1u, 900u, 1u,
               1620u, 900u, 71u, 64u, 900u);
    z8p_test_cv += 100000000ull;
    z8p_b2_cand_tap(ctx, 0u, 2u, c26, pool);
    CHECK(c->b2p.reid.rejects > base_rejects,
          "R9 C 500 px neighbour not rejected (rejects=%llu)",
          (unsigned long long)c->b2p.reid.rejects);
    CHECK(c->b2p.reid.cx < 1300 && b2_r3_get16(rec0 + 0x20u + 3u * 0x14u +
                                               0x04u) == 1168u,
          "R9 C neighbour installed (cx=%d rec0=%u)", c->b2p.reid.cx,
          b2_r3_get16(rec0 + 0x20u + 3u * 0x14u + 0x04u));

    /* ---- D. Fix #2 P3 <-> P0 transition immunity (both directions). */
    b2_setup();
    ctx = b2_r3_ctx();
    c26 = b2_ddr(0x6000u);
    scale = b2_ddr(0x7000u);
    pool = b2_ddr(0x10000u);
    b2_r9_scale(c, scale);
    b2_r3_clear_ctx(seq);
    b2_r3_bird(ctx, 0u, seq, 2u, 1u, 1u, 900u, 1u,
               1000u, 900u, 71u, 64u, 900u);
    rec0 = ctx + Z8P_B2P_BIRD_REC0_OFF;
    z8p_b2_cand_tap(ctx, 0u, 2u, NULL, NULL);
    CHECK(c->b2p.reid.locked == 1u && c->b2p.reid.locked_part == 3u,
          "R9 D P3 lock failed");
    base_rejects = (uint32_t)c->b2p.reid.rejects;
    b2_r9_part(rec0, 3u, 0u, 0u, 0u, 0u, 0u, 1u);      /* P3 gone */
    b2_r9_part(rec0, 0u, 1000u, 900u, 230u, 180u, 880u, 0u);
    z8p_test_cv += 100000000ull;
    z8p_b2_cand_tap(ctx, 0u, 2u, c26, pool);
    CHECK(c->b2p.reid.rejects == base_rejects && c->b2p.reid.locked == 1u,
          "R9 D P3->P0 scale-rejected (rejects=%llu)",
          (unsigned long long)c->b2p.reid.rejects);
    CHECK(c->b2p.reid.locked_part == 0u && c->b2p.reid.body_w == 230u &&
          c->b2p.reid.body_h == 180u && c->b2p.reid.last_scale == 0u,
          "R9 D P3->P0 not adopted (part=%u body=%ux%u scale=%u)",
          c->b2p.reid.locked_part, c->b2p.reid.body_w,
          c->b2p.reid.body_h, c->b2p.reid.last_scale);
    b2_r9_part(rec0, 0u, 0u, 0u, 0u, 0u, 0u, 1u);      /* P0 gone */
    b2_r3_bird(ctx, 0u, seq, 2u, 1u, 1u, 900u, 1u,
               1000u, 900u, 71u, 64u, 900u);
    z8p_test_cv += 100000000ull;
    z8p_b2_cand_tap(ctx, 0u, 2u, c26, pool);
    CHECK(c->b2p.reid.rejects == base_rejects &&
          c->b2p.reid.locked_part == 3u && c->b2p.reid.body_w == 71u &&
          c->b2p.reid.body_h == 64u,
          "R9 D P0->P3 not adopted (part=%u body=%ux%u rejects=%llu)",
          c->b2p.reid.locked_part, c->b2p.reid.body_w,
          c->b2p.reid.body_h, (unsigned long long)c->b2p.reid.rejects);

    /* ---- E. Fix #3: rec[0] is class 4 (valid0 == 0) while rec[1] is the
     * locked class-1 Bird.  cand26 rescue fails, so rec[1] must be promoted
     * into rec[0] instead of coasting. */
    b2_setup();
    ctx = b2_r3_ctx();
    c26 = b2_ddr(0x6000u);
    scale = b2_ddr(0x7000u);
    pool = b2_ddr(0x10000u);
    b2_r9_scale(c, scale);
    b2_r3_clear_ctx(seq);
    b2_r3_bird(ctx, 0u, seq, 2u, 1u, 1u, 900u, 1u,
               400u, 300u, 100u, 80u, 900u);
    rec0 = ctx + Z8P_B2P_BIRD_REC0_OFF;
    z8p_b2_cand_tap(ctx, 0u, 2u, NULL, NULL);
    CHECK(c->b2p.reid.locked == 1u && c->b2p.reid.locked_part == 3u,
          "R9 E first lock failed");
    b2_r3_bird(ctx, 0u, seq, 2u, 4u, 1u, 900u, 1u,
               400u, 300u, 100u, 80u, 900u);   /* foreign non-bird rec0 */
    b2_r3_bird(ctx, 1u, seq, 2u, 1u, 1u, 900u, 1u,
               402u, 301u, 100u, 80u, 900u);   /* the locked Bird */
    base_rejects = (uint32_t)c->b2p.reid.rejects;
    z8p_test_cv += 100000000ull;
    z8p_b2_cand_tap(ctx, 1u, 2u, c26, pool);
    CHECK(c->b2p.cand26_rescues == 0u,
          "R9 E unexpected cand26 rescue (%u)", c->b2p.cand26_rescues);
    CHECK(c->b2p.reid.swaps == 1u && c->b2p.reid.last_k == 1u,
          "R9 E alias not promoted (swaps=%llu last_k=%u)",
          (unsigned long long)c->b2p.reid.swaps, c->b2p.reid.last_k);
    CHECK(b2_r3_get32(rec0 + 0x00u) == seq &&
          b2_r3_get32(rec0 + 0x10u) == 2u &&
          b2_r3_get32(rec0 + 0x14u) == 1u &&
          b2_r3_get32(rec0 + 0x18u) == 1u,
          "R9 E promoted rec0 seq=%u type=%u cls=%u valid=%u",
          b2_r3_get32(rec0 + 0x00u), b2_r3_get32(rec0 + 0x10u),
          b2_r3_get32(rec0 + 0x14u), b2_r3_get32(rec0 + 0x18u));
    CHECK(b2_r3_get16(rec0 + 0x20u + 3u * 0x14u + 0x04u) == 402u &&
          b2_r3_get16(rec0 + 0x20u + 3u * 0x14u + 0x06u) == 301u,
          "R9 E promoted P3 box wrong (%u,%u)",
          b2_r3_get16(rec0 + 0x20u + 3u * 0x14u + 0x04u),
          b2_r3_get16(rec0 + 0x20u + 3u * 0x14u + 0x06u));
    CHECK(b2_r3_get32(rec0 + 0x100u + 0x10u) == 7u,
          "R9 E promoted alias is not type 7");
    CHECK(c->b2p.reid.locked == 1u &&
          c->b2p.reid.rejects == base_rejects,
          "R9 E promotion counted as a reject (rejects=%llu)",
          (unsigned long long)c->b2p.reid.rejects);

    printf("R9 fixes PASS bird cls 2/3 (1/4 rejected, bad_cls=4), "
           "part-matched cal P0-only, 180 px dsp floor (120 px match / "
           "500 px reject), P3<->P0 immunity, rec[1] promote when "
           "valid0==0, 27,668 B file + CRC32 + parser\n");
}

/* ------------------------------------------------------------------ */
/* Rev7: P3<->P0 part flip zeroes fake velocity (normal + R8 rescue)    */
/* ------------------------------------------------------------------ */
static void test_b2p_rev7_partflip_velocity(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    const uint32_t seq = 0x7A7Au;
    uint8_t *ctx, *c26, *pool, *scale, *rec0;

    /* --- Normal match: P3 -> P0 after a moving P3 velocity --- */
    b2_setup();
    ctx = b2_r3_ctx();
    c26 = b2_ddr(0x6000u);
    scale = b2_ddr(0x7000u);
    pool = b2_ddr(0x10000u);
    b2_r9_scale(c, scale);
    b2_r3_clear_ctx(seq);
    b2_r3_bird(ctx, 0u, seq, 2u, 1u, 1u, 900u, 1u,
               400u, 300u, 80u, 60u, 900u);
    rec0 = ctx + Z8P_B2P_BIRD_REC0_OFF;
    z8p_b2_cand_tap(ctx, 0u, 2u, NULL, NULL);
    CHECK(c->b2p.reid.locked == 1u && c->b2p.reid.locked_part == 3u,
          "Rev7 flip normal: P3 lock failed");

    /* +100 ms, P3 moves right 40 px -> nonzero velocity. */
    z8p_test_cv += 100000000ull;
    b2_r3_bird(ctx, 0u, seq, 2u, 1u, 1u, 900u, 1u,
               440u, 300u, 80u, 60u, 900u);
    z8p_b2_cand_tap(ctx, 0u, 2u, NULL, NULL);
    CHECK(c->b2p.reid.vx > 0 && c->b2p.reid.locked_part == 3u,
          "Rev7 flip normal: velocity not built (vx=%d)", c->b2p.reid.vx);

    /* +100 ms: P3 disappears, P0 body becomes the target -> fake velocity
     * must be zeroed and cx/cy snaps to the P0 box. */
    b2_r9_part(rec0, 3u, 0u, 0u, 0u, 0u, 0u, 1u);      /* P3 gone */
    b2_r9_part(rec0, 0u, 400u, 300u, 240u, 180u, 880u, 0u);
    z8p_test_cv += 100000000ull;
    z8p_b2_cand_tap(ctx, 0u, 2u, NULL, NULL);
    CHECK(c->b2p.reid.locked == 1u && c->b2p.reid.locked_part == 0u &&
          c->b2p.reid.vx == 0 && c->b2p.reid.vy == 0 &&
          c->b2p.reid.cx == 400 && c->b2p.reid.cy == 300,
          "Rev7 flip normal: part=%u vx/vy=%d,%d cx/cy=%d,%d",
          c->b2p.reid.locked_part, c->b2p.reid.vx, c->b2p.reid.vy,
          c->b2p.reid.cx, c->b2p.reid.cy);

    /* --- R8 rescue path: P3 lock, slot offers a P0 body -> part flip --- */
    b2_setup();
    ctx = b2_r3_ctx();
    c26 = b2_ddr(0x6000u);
    scale = b2_ddr(0x7000u);
    pool = b2_ddr(0x10000u);
    rec0 = ctx + Z8P_B2P_BIRD_REC0_OFF;
    b2_r9_scale(c, scale);
    b2_r3_clear_ctx(seq);
    b2_r3_bird(ctx, 0u, seq, 2u, 1u, 1u, 900u, 1u,
               1200u, 1000u, 100u, 80u, 900u);
    b2_r9_part(rec0, 0u, 1200u, 1000u, 200u, 160u, 880u, 0u);
    z8p_b2_cand_tap(ctx, 0u, 2u, NULL, NULL);
    CHECK(c->b2p.reid.locked == 1u && c->b2p.reid.locked_part == 3u,
          "Rev7 flip rescue: P3 lock failed");

    /* Slot 0 carries ONLY P0, raw box = 2x the result-space 1240/1000 box. */
    b2_r8_obj(b2_r8_part(pool, Z8P_R8_POOL_P0_BASE, 1u), 0u, 2u,
              2480u, 2000u, 400u, 320u, 880u, 900u);
    b2_r8_slot(c26, 0u, 1, -1, -1, -1);

    /* Normal match +100 ms: P3/P0 move +40 px, calibration latches, vx>0. */
    z8p_test_cv += 100000000ull;
    b2_r3_bird(ctx, 0u, seq, 2u, 1u, 1u, 900u, 1u,
               1240u, 1000u, 100u, 80u, 900u);
    b2_r9_part(rec0, 0u, 1240u, 1000u, 200u, 160u, 880u, 0u);
    z8p_b2_cand_tap(ctx, 0u, 2u, c26, pool);
    CHECK(c->b2p.pool_cal_ok == 1u && c->b2p.reid.vx > 0 &&
          c->b2p.reid.locked_part == 3u,
          "Rev7 flip rescue: cal=%u vx=%d part=%u", c->b2p.pool_cal_ok,
          c->b2p.reid.vx, c->b2p.reid.locked_part);

    /* rec0 jumps far; rescue picks the slot P0 (different part) -> zero
     * fake velocity and snap to the rescued P0 body centre. */
    b2_r3_bird(ctx, 0u, seq, 2u, 1u, 1u, 900u, 1u,
               1600u, 1000u, 100u, 80u, 900u);
    b2_r9_part(rec0, 0u, 1600u, 1000u, 200u, 160u, 880u, 0u);
    z8p_test_cv += 100000000ull;
    z8p_b2_cand_tap(ctx, 0u, 2u, c26, pool);
    CHECK(c->b2p.cand26_rescues == 1u &&
          c->b2p.reid.locked_part == 0u &&
          c->b2p.reid.vx == 0 && c->b2p.reid.vy == 0 &&
          c->b2p.reid.cx == 1240 && c->b2p.reid.cy == 1000,
          "Rev7 flip rescue: rescues=%u part=%u vx/vy=%d,%d cx/cy=%d,%d",
          c->b2p.cand26_rescues, c->b2p.reid.locked_part,
          c->b2p.reid.vx, c->b2p.reid.vy,
          c->b2p.reid.cx, c->b2p.reid.cy);

    printf("Rev7 part flip PASS normal + R8 rescue zero fake velocity and "
           "snap to new part\n");
}

/* ------------------------------------------------------------------ */
/* Phase R6: cand26 high DDR aperture 0xE00000000..0xF00000000          */
/* ------------------------------------------------------------------ */
/* Run #17 recorded cand26 = 0xE1A991A00 on the real camera and the stock
 * 0x410F5C3C continuation dereferenced it 26 times without faulting, so the
 * 0xE aperture is mapped.  z8p_b2_ptr_ok() must accept it (and the interior
 * ctx = cand26 - 0x8be0) with exactly the same alignment / end-len rules as
 * the 0xA window, and must keep rejecting everything outside both windows. */
static void test_b2p_r6_ptr_windows(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;

    b2_setup();
    CHECK(z8p_b2_ptr_ok(c, 0xE1A991A00ull, 0x830u) == 1,
          "R6 Run #17 cand26 0xE1A991A00 rejected");
    CHECK(z8p_b2_ptr_ok(c, 0xE1A991A00ull, 4u) == 1,
          "R6 0xE1A991A00 len 4 rejected");
    /* ctx = cand26 - 0x8be0; the shipped cand tap checks ctx + 0x1b28. */
    CHECK(z8p_b2_ptr_ok(c, 0xE1A991A00ull - 0x8BE0ull + 0x1B28ull, 0x810u) == 1,
          "R6 cand26-0x8be0 ctx + 0x1b28 rejected");
    CHECK(z8p_b2_ptr_ok(c, 0xE00000000ull, 4u) == 1,
          "R6 0xE00000000 inclusive low bound rejected");
    CHECK(z8p_b2_ptr_ok(c, 0xEFFFFFFFCull, 4u) == 1,
          "R6 0xEFFFFFFFC last aligned word rejected");
    /* The exact stock guards are unchanged for both windows. */
    CHECK(z8p_b2_ptr_ok(c, 0xE1A991A02ull, 4u) == 0,
          "R6 unaligned 0xE pointer accepted");
    CHECK(z8p_b2_ptr_ok(c, 0xDFFFFFFFCull, 4u) == 0,
          "R6 pointer below the 0xE window accepted");
    CHECK(z8p_b2_ptr_ok(c, 0xF00000000ull, 4u) == 0,
          "R6 0xF00000000 exclusive high bound accepted");
    CHECK(z8p_b2_ptr_ok(c, 0xEFFFFFFFCull, 8u) == 0,
          "R6 ptr > end - len accepted in the 0xE window");
    CHECK(z8p_b2_ptr_ok(c, 0xEFFFFFFF8ull, 0x10u) == 0,
          "R6 len crossing the 0xE window end accepted");
    CHECK(z8p_b2_ptr_ok(c, 0xEFFFFFFF8ull, 8u) == 1,
          "R6 last full 8-byte block of the 0xE window rejected");
    CHECK(z8p_b2_ptr_ok(c, 0xA00000000ull, 4u) == 1 &&
          z8p_b2_ptr_ok(c, 0xA3FFFFFFCull, 4u) == 1 &&
          z8p_b2_ptr_ok(c, 0x9FFFFFFFCull, 4u) == 0 &&
          z8p_b2_ptr_ok(c, 0xB00000000ull, 4u) == 0,
          "R6 0xA window regression");
    printf("R6 ptr windows PASS 0xE1A991A00 + ctx-0x8be0 + 0xA regression\n");
}

static int b2_r3_read_json(const char *path, char **text)
{
    FILE *f = fopen(path, "rb");
    long n;
    char *p;
    if (f == NULL) return 0;
    fseek(f, 0, SEEK_END);
    n = ftell(f);
    rewind(f);
    if (n <= 0) { fclose(f); return 0; }
    p = (char *)malloc((size_t)n + 1u);
    if (p == NULL) { fclose(f); return 0; }
    if (fread(p, 1, (size_t)n, f) != (size_t)n) {
        free(p); fclose(f); return 0;
    }
    p[n] = 0;
    fclose(f);
    *text = p;
    return 1;
}

static void test_b2p_r3_land5(const char *artifacts,
                              const char *parser, const char *python,
                              const char *outdir)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    const uint32_t ylen = 1024u * 680u;
    const uint32_t uvlen = 1024u * 340u;
    uint8_t *yb = (uint8_t *)aligned_alloc(64u, ylen);
    uint8_t *uvb = (uint8_t *)aligned_alloc(64u, uvlen);
    uint8_t *result;
    uint8_t before[0x110];
    const uint8_t *rec = NULL;
    char path[4096], json[4096], cmd[16384];
    char part[4096];
    char *text = NULL;
    uint32_t i, r, cix;
    uint16_t face[4], expanded[4];
    uint32_t exp_x0 = 0u, exp_y0 = 0u, exp_rw = 0u, exp_rh = 0u;
    static const int32_t gold0[10] =
        {1591, 1644, 2590, 1507, 2057, 1973, 1668, 2442, 2617, 2319};
    static const int32_t gold1[10] =
        {1591, 1702, 2508, 1402, 1848, 2012, 1913, 2543, 2559, 2320};
    static const int32_t *gold[2] = {gold0, gold1};

    CHECK(yb != NULL && uvb != NULL, "land5 chain alloc");
    if (yb == NULL || uvb == NULL) { free(yb); free(uvb); return; }
    for (r = 0u; r < 680u; r++) {
        for (cix = 0u; cix < 1024u; cix++) {
            yb[(uint64_t)r * 1024u + cix] =
                (uint8_t)(60u + (cix * 3u + r * 2u) % 150u);
        }
    }
    for (r = 0u; r < 340u; r++) {
        for (cix = 0u; cix < 1024u; cix += 2u) {
            uvb[(uint64_t)r * 1024u + cix] =
                (uint8_t)(90u + (cix + r) % 50u);
            uvb[(uint64_t)r * 1024u + cix + 1u] =
                (uint8_t)(120u + (cix * 2u + r) % 60u);
        }
    }
    b2_setup();
    result = b2_ddr(0x0000u);
    g_span_lo = 0u; g_span_hi = 0u;
    span_cover(yb, ylen);
    span_cover(uvb, uvlen);
    make_crop_chain(yb, uvb);
    /* Consumer P3 cache telemetry: [af_ctx+0x88] -> 0x0700. */
    b2_r3_set_afctx((uint64_t)(uintptr_t)b2_ddr(0x0700u));
    b2_r3_seed_consumer((uint64_t)(uintptr_t)b2_ddr(0x0700u),
                        1378u, 918u, 300u, 300u, 900u);

    b2_r3_people_face(result, 0u, 77u, 4128u, 2752u, 897u, 897u, 900u);
    memcpy(before, result, sizeof(before));
    z8p_b2_people_tap(result, b2_ddr(0x0200u));
    CHECK(c->b2p.people_gen == 1u, "land5 People snapshot gen=%u",
          c->b2p.people_gen);
    CHECK(z8p_b2_people_task(c, 0u) == 1, "land5 task returned 0");
    CHECK(c->b2p.land5_runs == 1ull && c->b2p.land5_ok == 1ull,
          "land5 runs=%llu ok=%llu",
          (unsigned long long)c->b2p.land5_runs,
          (unsigned long long)c->b2p.land5_ok);
    CHECK(c->b2p.land5_rec_count == 1u && c->b2p.land5_mode0 == 1u,
          "land5 recs=%u mode0=%u", c->b2p.land5_rec_count,
          c->b2p.land5_mode0);
    CHECK(c->b2p.land5_last_seq == 77u, "land5 last_seq=%u",
          c->b2p.land5_last_seq);
    CHECK(memcmp(before, result, sizeof(before)) == 0,
          "land5 path wrote the Nikon People result");

    CHECK(z8p_b2_test_land5_rec(c, 0u, &rec) == 1 && rec != NULL,
          "land5 record missing");
    if (rec != NULL) {
        face[0] = (uint16_t)(rec[0x18] | (rec[0x19] << 8));
        face[1] = (uint16_t)(rec[0x1A] | (rec[0x1B] << 8));
        face[2] = (uint16_t)(rec[0x1C] | (rec[0x1D] << 8));
        face[3] = (uint16_t)(rec[0x1E] | (rec[0x1F] << 8));
        for (i = 0u; i < 4u; i++) {
            expanded[i] = (uint16_t)(rec[0x20 + 4u * i] |
                                     (rec[0x21 + 4u * i] << 8));
        }
        /* P0 upper-head crop: 55% width / 45% height, -25% y offset.
         * Full-sensor 4128,2752,897x897 -> preview 512,340,111x111, so the
         * peek crop is 482,287,61x50 (the old P3 1.24x box was 444,272,137). */
        exp_x0 = 482u; exp_y0 = 287u; exp_rw = 61u; exp_rh = 50u;
        CHECK(face[0] == 4128u && face[1] == 2752u &&
              face[2] == 897u && face[3] == 897u,
              "land5 face=%u,%u,%u,%u", face[0], face[1], face[2], face[3]);
        CHECK(expanded[0] == exp_x0 && expanded[1] == exp_y0 &&
              expanded[2] == exp_rw && expanded[3] == exp_rh,
              "land5 expanded=%u,%u,%u,%u (want %u,%u,%u,%u)",
              expanded[0], expanded[1], expanded[2], expanded[3],
              exp_x0, exp_y0, exp_rw, exp_rh);
        CHECK(b2_r3_get32(rec + 0x00u) == 77u &&
              b2_r3_get32(rec + 0x08u) == 1u,
              "land5 seq/cls=%u/%u", b2_r3_get32(rec + 0x00u),
              b2_r3_get32(rec + 0x08u));
    }

    /* Write the R3 container and round-trip the new parser fields. */
    CHECK(z8p_b2_write(c) == 1, "land5 b2 write failed");
    snprintf(path, sizeof(path), "%s/Z8BR_B2P.BIN", outdir);
    snprintf(json, sizeof(json), "%s/b2_parse_r3.json", outdir);
    snprintf(cmd, sizeof(cmd), "%s %s \"%s\" --json \"%s\" >/dev/null",
             python, parser, path, json);
    CHECK(system(cmd) == 0, "parse_b2p R3 failed: %s", cmd);
    if (b2_r3_read_json(json, &text)) {
        CHECK(strstr(text, "\"magic\": \"Z8R5REID\"") != NULL,
              "R3 JSON magic missing");
        CHECK(strstr(text, "\"land5_runs\": 1") != NULL,
              "R3 JSON land5_runs missing");
        CHECK(strstr(text, "\"land5_ok\": 1") != NULL,
              "R3 JSON land5_ok missing");
        CHECK(strstr(text, "\"land5_count\": 1") != NULL,
              "R3 JSON land5_count missing");
        CHECK(strstr(text, "\"locks\"") != NULL &&
              strstr(text, "\"swaps\"") != NULL &&
              strstr(text, "\"coast_recoveries\"") != NULL,
              "R3 JSON ReID counters missing");
        CHECK(strstr(text, "\"hist_valid\"") != NULL &&
              strstr(text, "\"p3_ptr_before\"") != NULL,
              "R3 JSON hist/P3 telemetry missing");
        free(text);
    } else {
        CHECK(0, "R3 parser JSON missing");
    }

    /* Real 48x48 inference on the frozen verify inputs, compared against
       both the reference scalar engine and the probe guarded entry point. */
    {
        static uint8_t scratch_ref[Z8P_SCRATCH_BYTES];
        uint8_t *model;
        size_t model_len = 0u;
        snprintf(path, sizeof(path), "%s/land5_real.z8ai", artifacts);
        model = read_file(path, Z8P_LAND5_BYTES, &model_len);
        CHECK(model_len == Z8P_LAND5_BYTES &&
              memcmp(model, z8_probe_land5_blob, Z8P_LAND5_BYTES) == 0,
              "embedded land5 blob differs from land5_real.z8ai");
        for (i = 0u; i < 2u; i++) {
            int32_t ref[10], got[10];
            uint8_t *rgb;
            int rc_ref, rc_got, bad = 0;
            snprintf(part, sizeof(part),
                     "%s/verify_inputs_land5_real/land5_real_%u.bin",
                     artifacts, i);
            rgb = read_file(part, 48u * 48u * 3u, NULL);
            rc_ref = z8ai_infer(model, Z8P_LAND5_BYTES, rgb, ref,
                                scratch_ref, sizeof(scratch_ref), NULL);
            rc_got = z8ai_infer_guarded(model, Z8P_LAND5_BYTES, rgb, got,
                                        scratch_ref, sizeof(scratch_ref),
                                        NULL, 0u);
            CHECK(rc_ref == 0 && rc_got == 0, "land5 infer[%u] rc=%d/%d",
                  i, rc_ref, rc_got);
            for (cix = 0u; cix < 10u; cix++) {
                if (ref[cix] != got[cix] || got[cix] != gold[i][cix]) {
                    bad++;
                }
            }
            CHECK(bad == 0, "land5 infer[%u] parity failures=%d", i, bad);
            free(rgb);
        }
        free(model);
    }
    free(yb);
    free(uvb);
    printf("R3 land5 48x48 shadow PASS runs=1 records=1 "
           "expanded=%u,%u,%u,%u\n", exp_x0, exp_y0, exp_rw, exp_rh);
}

/* Phase R10 Upgrade #4: Run #21's People/Animal P0 boxes are in the full
 * 8256x5504 sensor space.  The old 2756x1836 division mapped (5255,1930,
 * 858x666) past x0 > 928, so the tear selector always failed and land5_runs
 * stayed 0.  This drives the exact Run #21 tuple through the production task
 * and proves both the preview map and the 48x48 land5 inference execute. */
static void test_b2p_r10_land5_full_sensor(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    const uint32_t ylen = 1024u * 680u;
    const uint32_t uvlen = 1024u * 340u;
    uint8_t *yb = (uint8_t *)aligned_alloc(64u, ylen);
    uint8_t *uvb = (uint8_t *)aligned_alloc(64u, uvlen);
    uint8_t *result;
    const uint8_t *rec = NULL;
    uint16_t expanded[4] = {0u, 0u, 0u, 0u};
    uint32_t r, cix;

    CHECK(yb != NULL && uvb != NULL, "R10 land5 alloc");
    if (yb == NULL || uvb == NULL) { free(yb); free(uvb); return; }
    for (r = 0u; r < 680u; r++) {
        for (cix = 0u; cix < 1024u; cix++) {
            yb[(uint64_t)r * 1024u + cix] =
                (uint8_t)(40u + (cix * 5u + r * 3u) % 170u);
        }
    }
    for (r = 0u; r < 340u; r++) {
        for (cix = 0u; cix < 1024u; cix += 2u) {
            uvb[(uint64_t)r * 1024u + cix] =
                (uint8_t)(80u + (cix + r) % 70u);
            uvb[(uint64_t)r * 1024u + cix + 1u] =
                (uint8_t)(110u + (cix * 2u + r) % 80u);
        }
    }
    b2_setup();
    result = b2_ddr(0x0000u);
    g_span_lo = 0u; g_span_hi = 0u;
    span_cover(yb, ylen);
    span_cover(uvb, uvlen);
    make_crop_chain(yb, uvb);

    /* Exact Run #21 P0 body box: 8256x5504 full-sensor coordinates. */
    b2_r3_people_face(result, 0u, 0x2121u, 5255u, 1930u, 858u, 666u, 900u);
    z8p_b2_people_tap(result, b2_ddr(0x0200u));
    CHECK(z8p_b2_people_task(c, 0u) == 1,
          "R10 land5 task rejected the Run #21 box");
    CHECK(c->b2p.land5_runs == 1ull && c->b2p.land5_ok > 0ull,
          "R10 land5 runs=%llu ok=%llu",
          (unsigned long long)c->b2p.land5_runs,
          (unsigned long long)c->b2p.land5_ok);
    CHECK(c->b2p.land5_rec_count == 1u && c->b2p.land5_mode0 == 1u,
          "R10 land5 recs=%u mode0=%u", c->b2p.land5_rec_count,
          c->b2p.land5_mode0);
    CHECK(c->b2p.land5_last_seq == 0x2121u &&
          c->b2p.land5_last_gen == c->b2p.people_gen,
          "R10 land5 seq/gen=%u/%u", c->b2p.land5_last_seq,
          c->b2p.land5_last_gen);
    CHECK(z8p_b2_test_land5_rec(c, 0u, &rec) == 1 && rec != NULL,
          "R10 land5 record missing");
    if (rec != NULL) {
        expanded[0] = (uint16_t)(rec[0x20] | (rec[0x21] << 8));
        expanded[1] = (uint16_t)(rec[0x24] | (rec[0x25] << 8));
        expanded[2] = (uint16_t)(rec[0x28] | (rec[0x29] << 8));
        expanded[3] = (uint16_t)(rec[0x2C] | (rec[0x2D] << 8));
        CHECK(expanded[0] == 623u && expanded[1] == 200u &&
              expanded[2] == 58u && expanded[3] == 37u,
              "R10 land5 expanded=%u,%u,%u,%u (want 623,200,58,37)",
              expanded[0], expanded[1], expanded[2], expanded[3]);
        CHECK(expanded[0] + expanded[2] <= 1024u &&
              expanded[1] + expanded[3] <= 680u,
              "R10 land5 crop outside the 1024x680 preview");
    }
    free(yb);
    free(uvb);
    printf("R10 land5 full-sensor map PASS p0=5255,1930,858x666 -> "
           "crop=%u,%u,%u,%u runs=1 ok=%llu\n",
           expanded[0], expanded[1], expanded[2], expanded[3],
           (unsigned long long)c->b2p.land5_ok);
}

/* ------------------------------------------------------------------ */
/* 04.64.00 Layer-3 People-eye upgrades                                */
/* ------------------------------------------------------------------ */
static void l5_set_part(uint8_t *rec, uint32_t slot, uint32_t id,
                        uint32_t cx, uint32_t cy, uint32_t w, uint32_t h,
                        uint32_t score, uint32_t flag)
{
    uint8_t *d = rec + 0x20u + 0x14u * slot;

    put16le(d + 0x00u, (uint16_t)id);
    put16le(d + 0x04u, (uint16_t)cx);
    put16le(d + 0x06u, (uint16_t)cy);
    put16le(d + 0x08u, (uint16_t)w);
    put16le(d + 0x0Au, (uint16_t)h);
    put16le(d + 0x0Cu, (uint16_t)score);
    put16le(d + 0x0Eu, (uint16_t)flag);
}

static void l5_make_snap(uint8_t *r, uint32_t seq, uint32_t score)
{
    uint8_t *rec = r + 0x10u;

    memset(r, 0, 0x110u);
    put32le(r + 0x00u, 0u);                 /* mode 0 People */
    put32le(r + 0x04u, seq);
    put32le(rec + 0x00u, seq);
    put32le(rec + 0x04u, 1u);
    put32le(rec + 0x08u, 0x00010101u);
    put32le(rec + 0x10u, 2u);               /* type 2 */
    put32le(rec + 0x14u, 1u);               /* class 1 People */
    put32le(rec + 0x18u, 1u);               /* valid */
    put16le(rec + 0x1Cu, (uint16_t)score);
}

/* Horizontal human-eye band: bright brow/sclera separated from a dark iris
 * row, i.e. a genuine grad_y >> grad_x 5x5 patch. */
static void l5_rgb_human_eye(uint8_t *rgb)
{
    uint32_t x, y;

    for (y = 0u; y < 48u; y++) {
        for (x = 0u; x < 48u; x++) {
            uint32_t v = ((y / 2u) & 1u) ? 225u : 25u;
            uint8_t *p = rgb + ((uint64_t)y * 48u + x) * 3u;
            p[0] = (uint8_t)v; p[1] = (uint8_t)v; p[2] = (uint8_t)v;
        }
    }
}

/* Vertical tree-bark grooves: grad_x >> grad_y, must be rejected. */
static void l5_rgb_tree_bark(uint8_t *rgb)
{
    uint32_t x, y;

    for (y = 0u; y < 48u; y++) {
        for (x = 0u; x < 48u; x++) {
            uint32_t v = ((x / 2u) & 1u) ? 225u : 25u;
            uint8_t *p = rgb + ((uint64_t)y * 48u + x) * 3u;
            p[0] = (uint8_t)v; p[1] = (uint8_t)v; p[2] = (uint8_t)v;
        }
    }
}

/* Independent double-precision reference for the 04.64.00 BUG #1
 * 1024x680 preview -> 8256x5504 full-sensor projection (test-only). */
static uint32_t l5_ref_x(uint32_t x0, uint32_t rw, int32_t qx)
{
    double p = (double)x0 + ((double)qx * (double)rw) / 4096.0;

    return (uint32_t)(p * (8256.0 / 1024.0) + 0.5);
}

static uint32_t l5_ref_y(uint32_t y0, uint32_t rh, int32_t qy)
{
    double p = (double)y0 + ((double)qy * (double)rh) / 4096.0;

    return (uint32_t)(p * (5504.0 / 680.0) + 0.5);
}

static void test_rel0464_people_eye(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    uint8_t *res;
    uint8_t *rec;
    uint8_t rgb[48u * 48u * 3u];
    uint8_t p4before[12];
    int32_t pts[10];
    int32_t ok = 0;
    uint32_t gy, i, px = 0u, py = 0u;
    uint32_t ex, ey;

    b2_setup();
    res = b2_ddr(0x0000u);
    rec = res + 0x10u;

    /* --- Anti-tree-bark eye visibility gate ------------------------- */
    l5_rgb_human_eye(rgb);
    pts[0] = 2048; pts[1] = 1707;
    gy = z8p_b2_test_l5_eye_vis(rgb, pts[0], pts[1], &ok);
    CHECK(ok == 1 && gy >= 180u,
          "R0464 human-eye visibility rejected gy=%u ok=%d", gy, ok);
    l5_rgb_tree_bark(rgb);
    (void)z8p_b2_test_l5_eye_vis(rgb, pts[0], pts[1], &ok);
    CHECK(ok == 0, "R0464 vertical tree bark passed the eye gate");
    memset(rgb, 128, sizeof(rgb));
    (void)z8p_b2_test_l5_eye_vis(rgb, pts[0], pts[1], &ok);
    CHECK(ok == 0, "R0464 flat blur passed the eye gate");

    /* --- Native P4 active: no publish AND CPU0 never mutates P4 ----- */
    b2_setup();
    res = b2_ddr(0x0000u);
    rec = res + 0x10u;
    l5_make_snap(res, 0x5801u, 900u);
    l5_set_part(rec, 0u, 1u, 5000u, 2500u, 700u, 450u, 900u, 0u);
    l5_set_part(rec, 4u, 5u, 4070u, 2712u, 200u, 200u, 900u, 0u);
    l5_rgb_human_eye(rgb);
    pts[0] = 1707; pts[1] = 1536;
    pts[2] = 2389; pts[3] = 1536;
    for (i = 4u; i < 10u; i++) pts[i] = 0;
    CHECK(z8p_b2_test_land5_publish(c, res, rgb, pts, 480u, 310u,
                                    120u, 120u, z8p_test_cv) == 0,
          "R0464 native-P4 frame published a REFINE target");
    CHECK((c->af.r20.land5_flags & Z8P_R20_L5_FLAG_MASK) == 0u,
          "R0464 native-P4 frame left flags=%u", c->af.r20.land5_flags);
    memcpy(p4before, rec + 0x74u, sizeof(p4before));
    c->af.r20.land5_flags = Z8P_R20_L5_FLAG_SYNTH;
    c->af.r20.land5_cv = z8p_test_cv;
    CHECK(z8p_b2_land5_apply(c, res) == 0,
          "R0464 synthetic apply ran on a live native P4");
    CHECK((c->af.r20.land5_flags & Z8P_R20_L5_FLAG_MASK) == 0u,
          "R0464 live P4 did not clear the synth flag");
    CHECK(memcmp(p4before, rec + 0x74u, sizeof(p4before)) == 0,
          "R0464 CPU0 mutated the native P4 descriptor");
    CHECK(c->af.r20.land5_applied == 0ull,
          "R0464 land5_applied moved on a native P4");

    /* --- Native P3 active (fallback eye): publish yields immediately -- */
    b2_setup();
    res = b2_ddr(0x0000u);
    rec = res + 0x10u;
    l5_make_snap(res, 0x5802u, 900u);
    l5_set_part(rec, 3u, 4u, 4000u, 2000u, 400u, 400u, 900u, 0u);
    CHECK(z8p_b2_test_land5_publish(c, res, rgb, pts, 446u, 198u,
                                    100u, 100u, z8p_test_cv) == 0,
          "R0464 native-P3 frame published a synthetic P4");
    CHECK((c->af.r20.land5_flags & Z8P_R20_L5_FLAG_MASK) == 0u,
          "R0464 native-P3 frame left flags=%u", c->af.r20.land5_flags);

    /* --- P0 head-only, no P3/P4: real SYNTH_P4 publish + apply -------- */
    b2_setup();
    res = b2_ddr(0x0000u);
    rec = res + 0x10u;
    l5_make_snap(res, 0x5803u, 900u);
    l5_set_part(rec, 0u, 1u, 5000u, 2500u, 700u, 500u, 900u, 0u);
    l5_rgb_human_eye(rgb);
    CHECK(z8p_b2_test_land5_publish(c, res, rgb, pts, 600u, 290u,
                                    100u, 100u, z8p_test_cv) == 1,
          "R0464 P0 No-P4 synthesis not published");
    CHECK(c->af.r20.land5_p4cx == 5000u && c->af.r20.land5_p4w == 700u,
          "R0464 P0 anchor=%u,%u", c->af.r20.land5_p4cx,
          c->af.r20.land5_p4w);
    CHECK((c->af.r20.land5_flags & Z8P_R20_L5_FLAG_MASK) ==
          Z8P_R20_L5_FLAG_SYNTH,
          "R0464 P0 synth flags=%u", c->af.r20.land5_flags);
    CHECK(z8p_b2_land5_apply(c, res) == 1, "R0464 P0 synth apply rejected");
    CHECK((uint32_t)rec[0x78] == 700u / 6u,
          "R0464 P0 eye w=%u", rec[0x78]);

    /* --- Immediate b2_vis_any refresh on a fresh P0-only frame -------- */
    b2_setup();
    res = b2_ddr(0x0000u);
    rec = res + 0x10u;
    l5_make_snap(res, 0x5804u, 900u);
    l5_set_part(rec, 0u, 1u, 5000u, 2500u, 700u, 500u, 900u, 0u);
    CHECK(z8p_b2_test_land5_publish(c, res, rgb, pts, 600u, 290u,
                                    100u, 100u, z8p_test_cv) == 1,
          "R0464 refresh publish failed");
    ex = c->af.r20.land5_eye_x;
    ey = c->af.r20.land5_eye_y;
    z8p_b2_people_tap(res, b2_ddr(0x0200u));
    z8p_r20_map_preview(ex, ey, &px, &py);
    CHECK(c->r19.vis.cx == px && c->r19.vis.cy == py &&
          c->r19.vis.vis_class == 1u,
          "R0464 vis refresh=%u,%u cls=%u (want %u,%u)",
          c->r19.vis.cx, c->r19.vis.cy, c->r19.vis.vis_class, px, py);

    /* Bark must NEVER publish a synthetic P4 (zero false eye boxes). */
    b2_setup();
    res = b2_ddr(0x0000u);
    rec = res + 0x10u;
    l5_make_snap(res, 0x5805u, 900u);
    l5_set_part(rec, 0u, 1u, 5000u, 2500u, 700u, 500u, 900u, 0u);
    l5_rgb_tree_bark(rgb);
    CHECK(z8p_b2_test_land5_publish(c, res, rgb, pts, 600u, 290u,
                                    100u, 100u, z8p_test_cv) == 0,
          "R0464 tree bark published a fake P4");
    CHECK((c->af.r20.land5_flags & Z8P_R20_L5_FLAG_MASK) == 0u,
          "R0464 bark left a pending synth flag");

    /* --- mode 1 / class 2 (Animal) is strictly untouched ------------ */
    b2_setup();
    res = b2_ddr(0x0000u);
    rec = res + 0x10u;
    l5_make_snap(res, 0x5807u, 900u);
    put32le(res + 0x00u, 1u);               /* mode 1 */
    put32le(rec + 0x14u, 2u);               /* class 2 Animal */
    l5_set_part(rec, 3u, 4u, 4000u, 2000u, 400u, 400u, 900u, 0u);
    c->af.r20.land5_flags = Z8P_R20_L5_FLAG_SYNTH;
    c->af.r20.land5_cv = z8p_test_cv;
    CHECK(z8p_b2_land5_apply(c, res) == 0,
          "R0464 mode1 Animal applied a land5 writeback");
    CHECK(c->b2p.land5_mode1 == 0ull, "R0464 mode1 counter moved");

    printf("R0464 People-eye PASS anti-bark gate, native P4/P3 yield, "
           "0-byte native-P4 mutation, P0 SYNTH apply, immediate vis "
           "refresh, mode1 Animal untouched\n");
}


/* 04.64.00 REAL-INFERENCE end-to-end proof.
 *
 * This is not a synthetic-coordinate unit test: it runs the ACTUAL frozen
 * 5,936 B land5 blob through z8ai_infer_guarded() on two 48x48 RGB inputs,
 * then feeds the model's REAL pts[0..3] straight into the production
 * b2_l5_eye_vis() / z8p_r20_l5_eye() / b2_land5_publish() /
 * z8p_b2_land5_apply() path.
 *
 * Before 04.64.00 the model's normalized [0,1] Q12 coordinates (0..4096)
 * were divided by 48*4096, so every eye collapsed to the crop's top-left
 * corner (then to -lim,-lim) and every visibility index was `>> 12` == 0
 * (< 4), rejecting 100% of no-P4 frames. */
static void test_rel0464_real_land5_e2e(void)
{
    static uint8_t rgb[48u * 48u * 3u];
    static uint8_t scratch[Z8P_SCRATCH_BYTES];
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    uint8_t *res;
    uint8_t *rec;
    int32_t pts[10];
    uint32_t i, rc, ex, ey, gy, cx, cy, phw, phh;
    int ok = 0;

    /* ---- A. horizontal human-eye texture, REAL model inference -------- */
    l5_rgb_human_eye(rgb);
    rc = (uint32_t)z8ai_infer_guarded(z8_probe_land5_blob, Z8P_LAND5_BYTES,
                                      rgb, pts, scratch, sizeof(scratch),
                                      NULL, 0u);
    CHECK(rc == 0u, "R0464 E2E human land5 inference rc=%u", rc);
    for (i = 0u; i < 4u; i++) {
        CHECK(pts[i] >= 0 && pts[i] <= 4096,
              "R0464 E2E pts[%u]=%d outside normalized [0,4096]", i, pts[i]);
    }
    /* Frozen real-model output for this frozen input (the exact values the
     * real Z8 class emits: 1597/1571/2492/1594 family, far below 48*4096). */
    CHECK(pts[0] == 1536 && pts[1] == 1668 &&
          pts[2] == 2613 && pts[3] == 1681,
          "R0464 E2E human pts=%d,%d,%d,%d want 1536,1668,2613,1681",
          pts[0], pts[1], pts[2], pts[3]);
    CHECK(pts[0] < 48 * 4096 && pts[2] < 48 * 4096,
          "R0464 E2E pts are not normalized Q12");

    /* The normalized -> preview -> full-sensor map must land near the
     * CENTRE of the 400,300,100,100 crop, never at its top-left corner. */
    CHECK(z8p_r20_l5_eye(pts[0], pts[1], 400u, 300u, 100u, 100u,
                         &ex, &ey) == 1, "R0464 E2E left eye rejected");
    cx = ((400u + 50u) * 8256u) / 1024u;
    cy = ((300u + 50u) * 5504u + 340u) / 680u;
    CHECK(ex + 150u >= cx && ex <= cx + 150u &&
          ey + 150u >= cy && ey <= cy + 150u,
          "R0464 E2E left eye=%u,%u not near crop centre %u,%u", ex, ey,
          cx, cy);
    CHECK(ex >= 3300u && ey >= 2500u,
          "R0464 E2E left eye=%u,%u collapsed to the top-left corner",
          ex, ey);

    /* Visibility gate on the model's REAL eye coordinates: this is the
     * exact `1597 >> 12 == 0` bug that made synth_pub == 0 on every no-P4
     * frame of the real 04.61.00 Z8BRPPL.BIN. */
    gy = z8p_b2_test_l5_eye_vis(rgb, pts[0], pts[1], &ok);
    CHECK(ok == 1 && gy >= 180u,
          "R0464 E2E human vis rejected gy=%u ok=%d", gy, ok);
    gy = z8p_b2_test_l5_eye_vis(rgb, pts[2], pts[3], &ok);
    CHECK(ok == 1 && gy >= 180u,
          "R0464 E2E human right vis rejected gy=%u ok=%d", gy, ok);

    /* ---- B. vertical tree-bark texture, REAL model inference ---------- */
    l5_rgb_tree_bark(rgb);
    rc = (uint32_t)z8ai_infer_guarded(z8_probe_land5_blob, Z8P_LAND5_BYTES,
                                      rgb, pts, scratch, sizeof(scratch),
                                      NULL, 0u);
    CHECK(rc == 0u, "R0464 E2E bark land5 inference rc=%u", rc);
    for (i = 0u; i < 4u; i++) {
        CHECK(pts[i] >= 0 && pts[i] <= 4096,
              "R0464 E2E bark pts[%u]=%d outside normalized [0,4096]",
              i, pts[i]);
    }
    ok = 0;
    gy = z8p_b2_test_l5_eye_vis(rgb, pts[0], pts[1], &ok);
    CHECK(ok == 0, "R0464 E2E vertical bark passed the eye gate gy=%u", gy);
    CHECK(gy < 180u, "R0464 E2E bark grad_y=%u should stay below 180", gy);

    /* Low-contrast horizontal texture: the 5x5 gate fails on the 180 floor
     * but the computed gy is real.  The published vis-gate-fail trace slot
     * must record those exact gradients (04.64.00 Fix #2), never 0,0. */
    {
        uint32_t x, y, gy0, gy1, head, idx;
        uint8_t *ws;

        for (y = 0u; y < 48u; y++) {
            for (x = 0u; x < 48u; x++) {
                uint32_t v = ((y / 2u) & 1u) ? 66u : 64u;
                uint8_t *p = rgb + ((uint64_t)y * 48u + x) * 3u;
                p[0] = (uint8_t)v; p[1] = (uint8_t)v; p[2] = (uint8_t)v;
            }
        }
        ok = 0;
        gy0 = z8p_b2_test_l5_eye_vis(rgb, pts[0], pts[1], &ok);
        CHECK(ok == 0 && gy0 > 0u && gy0 < 180u,
              "R0464 E2E weak-eye vis gy0=%u ok=%d", gy0, ok);
        ok = 0;
        gy1 = z8p_b2_test_l5_eye_vis(rgb, pts[2], pts[3], &ok);
        CHECK(ok == 0 && gy1 > 0u && gy1 < 180u,
              "R0464 E2E weak-eye vis gy1=%u ok=%d", gy1, ok);

        memset(z8p_test_dma + Z8P_PPL_WS_OFF, 0, Z8P_PPL_WS_BYTES);
        z8p_ppl_init();
        ws = z8p_ppl_ws();
        CHECK(ws != NULL, "R0464 E2E PPL workspace NULL");
        b2_setup();
        res = b2_ddr(0x0000u);
        rec = res + 0x10u;
        l5_make_snap(res, 0x5922u, 900u);
        l5_set_part(rec, 0u, 1u, 4350u, 2745u, 700u, 500u, 900u, 0u);
        CHECK(z8p_b2_test_land5_publish(c, res, rgb, pts, 480u, 310u,
                                        120u, 120u, z8p_test_cv) == 0,
              "R0464 E2E weak texture published a fake P4");
        head = *(uint32_t *)(void *)(ws + Z8P_PPL_H_BUCKET +
                                     4u * Z8P_PPL_B_FAIL);
        idx = Z8P_PPL_B_FAIL * 8u + ((head - 1u) & 7u);
        CHECK(head != 0u &&
              *(uint32_t *)(void *)(ws + Z8P_PPL_TRACE_OFF +
                                    (uint64_t)idx * Z8P_PPL_SLOT_BYTES +
                                    Z8P_PPLS_ACTION) == Z8P_PPL_A_VIS_FAIL,
              "R0464 E2E vis-fail trace action missing (head=%u)", head);
        CHECK(*(uint32_t *)(void *)(ws + Z8P_PPL_TRACE_OFF +
                                    (uint64_t)idx * Z8P_PPL_SLOT_BYTES +
                                    Z8P_PPLS_GRADY0) == gy0 &&
              *(uint32_t *)(void *)(ws + Z8P_PPL_TRACE_OFF +
                                    (uint64_t)idx * Z8P_PPL_SLOT_BYTES +
                                    Z8P_PPLS_GRADY1) == gy1,
              "R0464 E2E vis-fail trace grads not real");
    }

    /* ---- C. SYNTH_P4 publish + apply with the REAL human pts --------- */
    l5_rgb_human_eye(rgb);
    rc = (uint32_t)z8ai_infer_guarded(z8_probe_land5_blob, Z8P_LAND5_BYTES,
                                      rgb, pts, scratch, sizeof(scratch),
                                      NULL, 0u);
    CHECK(rc == 0u, "R0464 E2E human re-inference rc=%u", rc);

    /* P0 head anchor: eye must sit inside P0 near its centre. */
    b2_setup();
    res = b2_ddr(0x0000u);
    rec = res + 0x10u;
    l5_make_snap(res, 0x5920u, 900u);
    l5_set_part(rec, 0u, 1u, 4350u, 2745u, 700u, 500u, 900u, 0u);
    CHECK(z8p_b2_test_land5_publish(c, res, rgb, pts, 480u, 310u,
                                    120u, 120u, z8p_test_cv) == 1,
          "R0464 E2E P0 SYNTH publish rejected");
    CHECK((c->af.r20.land5_flags & Z8P_R20_L5_FLAG_MASK) ==
          Z8P_R20_L5_FLAG_SYNTH,
          "R0464 E2E P0 SYNTH flags=%u", c->af.r20.land5_flags);
    ex = c->af.r20.land5_eye_x;
    ey = c->af.r20.land5_eye_y;
    CHECK(ex >= 4350u - 350u && ex <= 4350u + 350u &&
          ey >= 2745u - 250u && ey <= 2745u + 250u,
          "R0464 E2E P0 eye=%u,%u outside the P0 head box", ex, ey);
    CHECK(z8p_b2_land5_apply(c, res) == 1,
          "R0464 E2E P0 SYNTH apply rejected");
    phw = (uint32_t)(rec[0x78] | (rec[0x79] << 8));
    phh = (uint32_t)(rec[0x7A] | (rec[0x7B] << 8));
    CHECK((uint32_t)(rec[0x74] | (rec[0x75] << 8)) == ex &&
          (uint32_t)(rec[0x76] | (rec[0x77] << 8)) == ey,
          "R0464 E2E P0 applied P4=%u,%u want %u,%u",
          rec[0x74] | (rec[0x75] << 8), rec[0x76] | (rec[0x77] << 8),
          ex, ey);
    CHECK(phw == 700u / 6u && phh == 700u / 6u,
          "R0464 E2E P0 P4 size=%u/%u want aw/6=116", phw, phh);

    /* P1 body anchor: eye must land in the upper-torso region. */
    b2_setup();
    res = b2_ddr(0x0000u);
    rec = res + 0x10u;
    l5_make_snap(res, 0x5921u, 900u);
    l5_set_part(rec, 1u, 2u, 4000u, 2750u, 1716u, 2232u, 806u, 512u);
    CHECK(z8p_b2_test_land5_publish(c, res, rgb, pts, 440u, 180u,
                                    140u, 120u, z8p_test_cv) == 1,
          "R0464 E2E P1 SYNTH publish rejected");
    CHECK((c->af.r20.land5_flags & Z8P_R20_L5_FLAG_MASK) ==
          Z8P_R20_L5_FLAG_SYNTH,
          "R0464 E2E P1 SYNTH flags=%u", c->af.r20.land5_flags);
    ex = c->af.r20.land5_eye_x;
    ey = c->af.r20.land5_eye_y;
    CHECK(ex >= 4000u - 1716u / 2u && ex <= 4000u + 1716u / 2u &&
          ey >= 2750u - 2232u / 2u && ey <= 2750u,
          "R0464 E2E P1 eye=%u,%u outside the upper P1 torso", ex, ey);
    CHECK(z8p_b2_land5_apply(c, res) == 1,
          "R0464 E2E P1 SYNTH apply rejected");
    CHECK((uint32_t)(rec[0x74] | (rec[0x75] << 8)) == ex &&
          (uint32_t)(rec[0x76] | (rec[0x77] << 8)) == ey,
          "R0464 E2E P1 applied P4=%u,%u want %u,%u",
          rec[0x74] | (rec[0x75] << 8), rec[0x76] | (rec[0x77] << 8),
          ex, ey);
    CHECK((rec[0x78] | (rec[0x79] << 8)) == 1716u / 8u,
          "R0464 E2E P1 P4 w=%u want aw/8=214",
          rec[0x78] | (rec[0x79] << 8));

    printf("R0464 REAL land5 E2E PASS actual z8ai_infer_guarded pts "
           "1536/1668/2613/1681 in [0,4096], centre map, vis pass/bark "
           "reject, P0/P1 SYNTH apply\n");
}

/* 04.64.00 Fix #1/#3: translation-invariant REFINE/SYNTH delta, body-only P1
 * anchor + flag==512 + anchor score gate, 60 ms freshness and the
 * px/py/pw/ph overwrite fix. */
/* 04.64.00 Native-Eye Yield: SYNTH_P4 relative delta, body-only P1
 * anchor + flag==512 + anchor score gate, 60 ms freshness, and the
 * task-level proof that a native P4 yields with zero writeback. */
static void test_rel0464_fixes(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    const uint32_t ylen = 1024u * 680u;
    const uint32_t uvlen = 1024u * 340u;
    uint8_t *yb = NULL, *uvb = NULL;
    uint8_t *res, *rec;
    uint8_t rgb[48u * 48u * 3u];
    int32_t pts[10];
    uint32_t i, ex = 0u, ey = 0u, ew;

    l5_rgb_human_eye(rgb);
    pts[0] = 1707; pts[1] = 1536;
    pts[2] = 2389; pts[3] = 1536;
    for (i = 4u; i < 10u; i++) pts[i] = 0;

    /* ---- SYNTH_P4: relative delta survives lateral motion ----------- */
    b2_setup();
    res = b2_ddr(0x0000u);
    rec = res + 0x10u;
    l5_make_snap(res, 0x5911u, 900u);
    l5_set_part(rec, 0u, 1u, 4000u, 2000u, 400u, 400u, 900u, 0u);
    CHECK(z8p_b2_test_land5_publish(c, res, rgb, pts, 446u, 198u,
                                    100u, 100u, z8p_test_cv) == 1,
          "R0464 delta synth publish");
    ex = c->af.r20.land5_eye_x;
    ey = c->af.r20.land5_eye_y;
    l5_set_part(rec, 0u, 1u, 4200u, 2000u, 400u, 400u, 900u, 0u);
    CHECK(z8p_b2_land5_apply(c, res) == 1, "R0464 delta synth apply");
    CHECK((rec[0x74] | (rec[0x75] << 8)) == 4200u + (ex - 4000u) &&
          (rec[0x76] | (rec[0x77] << 8)) == ey,
          "R0464 delta synth P4=%u,%u want %u,%u",
          rec[0x74] | (rec[0x75] << 8), rec[0x76] | (rec[0x77] << 8),
          4200u + (ex - 4000u), ey);

    /* ---- Fix #3 P1 body-only + flag==512 + anchor score gate ------- */
    b2_setup();
    res = b2_ddr(0x0000u);
    rec = res + 0x10u;
    l5_make_snap(res, 0x5912u, 1u);          /* rec+0x1C == 1 */
    l5_set_part(rec, 1u, 2u, 3000u, 2500u, 400u, 800u, 806u, 512u);
    CHECK(z8p_b2_test_land5_publish(c, res, rgb, pts, 340u, 260u,
                                    60u, 80u, z8p_test_cv) == 1,
          "R0464 P1+flag512 body-only publish");
    CHECK(c->af.r20.land5_p4cx == 3000u && c->af.r20.land5_p4cy == 2500u &&
          c->af.r20.land5_p4w == 400u && c->af.r20.land5_p4h == 800u,
          "R0464 P1 anchor=%u,%u,%u,%u", c->af.r20.land5_p4cx,
          c->af.r20.land5_p4cy, c->af.r20.land5_p4w,
          c->af.r20.land5_p4h);
    CHECK(z8p_b2_land5_apply(c, res) == 1,
          "R0464 P1 anchor score 806 rejected");
    ew = rec[0x78] | (rec[0x79] << 8);
    CHECK(ew == 50u && (rec[0x7A] | (rec[0x7B] << 8)) == 50u,
          "R0464 P1 ew=%u want aw/8=50", ew);
    CHECK((rec[0x7C] | (rec[0x7D] << 8)) >= 400u,
          "R0464 P1 synth score too low");

    /* The real tree-occluded proof uses flag==0 on P1 with rec score 1. */
    b2_setup();
    res = b2_ddr(0x0000u);
    rec = res + 0x10u;
    l5_make_snap(res, 0x5913u, 1u);
    l5_set_part(rec, 1u, 2u, 3000u, 2500u, 400u, 800u, 806u, 0u);
    CHECK(z8p_b2_test_land5_publish(c, res, rgb, pts, 340u, 260u,
                                    60u, 80u, z8p_test_cv) == 1,
          "R0464 P1 flag0 body-only publish");

    /* ---- freshness: >60 ms is stale, 59 ms is fresh ----------------- */
    b2_setup();
    res = b2_ddr(0x0000u);
    rec = res + 0x10u;
    l5_make_snap(res, 0x5914u, 900u);
    l5_set_part(rec, 1u, 2u, 3000u, 2500u, 400u, 800u, 900u, 0u);
    c->af.r20.land5_flags = Z8P_R20_L5_FLAG_SYNTH;
    c->af.r20.land5_p4cx = 3000u;
    c->af.r20.land5_p4cy = 2500u;
    c->af.r20.land5_p4w = 400u;
    c->af.r20.land5_p4h = 800u;
    c->af.r20.land5_eye_x = 3010u;
    c->af.r20.land5_eye_y = 2500u;
    c->af.r20.land5_cv = z8p_test_cv - 60000001ull;   /* 60 ms + 1 tick */
    CHECK(z8p_b2_land5_apply(c, res) == 0 &&
          (c->af.r20.land5_flags & Z8P_R20_L5_FLAG_MASK) == 0u,
          "R0464 60ms freshness accepted a stale target");
    b2_setup();
    res = b2_ddr(0x0000u);
    rec = res + 0x10u;
    l5_make_snap(res, 0x5915u, 900u);
    l5_set_part(rec, 1u, 2u, 3000u, 2500u, 400u, 800u, 900u, 0u);
    c->af.r20.land5_flags = Z8P_R20_L5_FLAG_SYNTH;
    c->af.r20.land5_p4cx = 3000u;
    c->af.r20.land5_p4cy = 2500u;
    c->af.r20.land5_p4w = 400u;
    c->af.r20.land5_p4h = 800u;
    c->af.r20.land5_eye_x = 3010u;
    c->af.r20.land5_eye_y = 2500u;
    c->af.r20.land5_cv = z8p_test_cv - 59000000ull;   /* 59 ms */
    CHECK(z8p_b2_land5_apply(c, res) == 1,
          "R0464 59ms fresh target rejected");

    /* ---- Native P4 + P0: task yields, zero land5, 0-byte writeback -- */
    yb = (uint8_t *)aligned_alloc(64u, ylen);
    uvb = (uint8_t *)aligned_alloc(64u, uvlen);
    CHECK(yb != NULL && uvb != NULL, "R0464 P0+P4 alloc");
    if (yb != NULL && uvb != NULL) {
        for (i = 0u; i < ylen; i++) yb[i] = (uint8_t)(40u + (i * 7u) % 170u);
        for (i = 0u; i < uvlen; i++) uvb[i] = (uint8_t)(80u + (i * 3u) % 90u);
        b2_setup();
        res = b2_ddr(0x0000u);
        g_span_lo = 0u;
        g_span_hi = 0u;
        span_cover(yb, ylen);
        span_cover(uvb, uvlen);
        make_crop_chain(yb, uvb);
        memset(res, 0, 0x110u);
        put32le(res + 0x00u, 0u);
        put32le(res + 0x04u, 0x5920u);
        put32le(res + 0x08u, 0x00010101u);
        put32le(res + 0x10u + 0x10u, 2u);
        put32le(res + 0x10u + 0x14u, 1u);
        put32le(res + 0x10u + 0x18u, 1u);
        put16le(res + 0x10u + 0x1Cu, 900u);
        l5_set_part(res + 0x10u, 0u, 1u, 5255u, 1930u, 858u, 666u,
                    900u, 0u);
        /* Active P4: the retired REFINE path would refine THIS box. */
        l5_set_part(res + 0x10u, 4u, 5u, 3000u, 1000u, 200u, 200u,
                    900u, 0u);
        c->af.r20.land5_flags &= ~Z8P_R20_L5_FLAG_MASK;
        z8p_test_cv += 300000000ull;
        z8p_b2_people_tap(res, b2_ddr(0x0200u));
        {
            int prc = z8p_b2_people_task(c, 0u);

            CHECK(prc != 1, "R0464 native P4 still ran land5 (rc=%d)", prc);
        }
        CHECK(c->b2p.land5_runs == 0ull,
              "R0464 native P4 land5_runs=%llu",
              (unsigned long long)c->b2p.land5_runs);
        CHECK(c->b2p.land5_rec_count == 0u,
              "R0464 native P4 wrote a land5 record");
        CHECK((uint32_t)(res[0x84] | (res[0x85] << 8)) == 3000u &&
              (uint32_t)(res[0x86] | (res[0x87] << 8)) == 1000u,
              "R0464 CPU0 changed the native P4 to %u,%u",
              res[0x84] | (res[0x85] << 8), res[0x86] | (res[0x87] << 8));
        free(yb);
        free(uvb);
    }
    printf("R0464 fixes PASS SYNTH delta, P1+flag512+score806, 60ms "
           "freshness, native P4 yields 0 land5 runs / 0-byte writeback\n");
}

/* 04.64.00 BUG #2/#3/#4: real mode-1 People land5 run + apply, Animal
 * immunity, P0-over-P3 crop input and early-trace completeness. */
static void test_rel0464_mode1_people_land5(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    const uint32_t ylen = 1024u * 680u;
    const uint32_t uvlen = 1024u * 340u;
    uint8_t *yb = (uint8_t *)aligned_alloc(64u, ylen);
    uint8_t *uvb = (uint8_t *)aligned_alloc(64u, uvlen);
    uint8_t *res;
    uint8_t *ws;
    uint8_t rgb[48u * 48u * 3u];
    int32_t pts[10];
    const uint8_t *rec = NULL;
    uint16_t face[4];
    uint32_t r, cix, i, ex, ey, ring0;

    CHECK(yb != NULL && uvb != NULL, "R0464 mode1 alloc");
    if (yb == NULL || uvb == NULL) { free(yb); free(uvb); return; }
    for (r = 0u; r < 680u; r++) {
        for (cix = 0u; cix < 1024u; cix++) {
            yb[(uint64_t)r * 1024u + cix] =
                (uint8_t)(40u + (cix * 5u + r * 3u) % 170u);
        }
    }
    for (r = 0u; r < 340u; r++) {
        for (cix = 0u; cix < 1024u; cix += 2u) {
            uvb[(uint64_t)r * 1024u + cix] = 128u;
            uvb[(uint64_t)r * 1024u + cix + 1u] = 128u;
        }
    }

    b2_setup();
    res = b2_ddr(0x0000u);
    g_span_lo = 0u;
    g_span_hi = 0u;
    span_cover(yb, ylen);
    span_cover(uvb, uvlen);
    make_crop_chain(yb, uvb);

    /* ---- mode 1 / class 1 People: the full land5 pipeline runs ----- */
    memset(res, 0, 0x110u);
    put32le(res + 0x00u, 1u);
    put32le(res + 0x04u, 0x6101u);
    put32le(res + 0x08u, 0x00010101u);
    put32le(res + 0x10u + 0x10u, 2u);
    put32le(res + 0x10u + 0x14u, 1u);
    put32le(res + 0x10u + 0x18u, 1u);
    put16le(res + 0x10u + 0x1Cu, 900u);
    l5_set_part(res + 0x10u, 0u, 1u, 4128u, 2752u, 882u, 750u, 900u, 0u);
    l5_set_part(res + 0x10u, 1u, 2u, 4000u, 2900u, 984u, 1800u, 800u, 0u);
    z8p_b2_people_tap(res, b2_ddr(0x0200u));
    CHECK(z8p_b2_people_task(c, 0u) == 1,
          "R0464 mode1 class1 People land5 did no work");
    CHECK(c->b2p.land5_runs == 1ull && c->b2p.land5_mode1 == 1ull,
          "R0464 mode1 class1 runs=%llu mode1=%llu",
          (unsigned long long)c->b2p.land5_runs,
          (unsigned long long)c->b2p.land5_mode1);
    CHECK(z8p_b2_test_land5_rec(c, 0u, &rec) == 1 && rec != NULL,
          "R0464 mode1 land5 record missing");
    if (rec != NULL) {
        CHECK(b2_r3_get32(rec + 0x00u) == 0x6101u &&
              b2_r3_get32(rec + 0x04u) == 1u &&
              b2_r3_get32(rec + 0x08u) == 1u,
              "R0464 mode1 record seq/mode/cls=%u/%u/%u",
              b2_r3_get32(rec + 0x00u), b2_r3_get32(rec + 0x04u),
              b2_r3_get32(rec + 0x08u));
        face[0] = (uint16_t)(rec[0x18] | (rec[0x19] << 8));
        face[1] = (uint16_t)(rec[0x1A] | (rec[0x1B] << 8));
        face[2] = (uint16_t)(rec[0x1C] | (rec[0x1D] << 8));
        face[3] = (uint16_t)(rec[0x1E] | (rec[0x1F] << 8));
        /* P0 head (882x750) is the only active face box. */
        CHECK(face[0] == 4128u && face[1] == 2752u &&
              face[2] == 882u && face[3] == 750u,
              "R0464 land5 crop input=%u,%u,%u,%u want P0 4128,2752,882,750",
              face[0], face[1], face[2], face[3]);
        CHECK(b2_r3_get32(rec + 0x20u) < 1024u &&
              b2_r3_get32(rec + 0x28u) > 0u,
              "R0464 mode1 expanded ROI outside the preview grid");
    }

    /* ---- mode 1 / class 1 People: published target applies via tap -- */
    memset(res, 0, 0x110u);
    put32le(res + 0x00u, 1u);
    put32le(res + 0x04u, 0x6102u);
    put32le(res + 0x08u, 0x00010101u);
    put32le(res + 0x10u + 0x10u, 2u);
    put32le(res + 0x10u + 0x14u, 1u);
    put32le(res + 0x10u + 0x18u, 1u);
    put16le(res + 0x10u + 0x1Cu, 900u);
    l5_set_part(res + 0x10u, 0u, 1u, 4128u, 2752u, 882u, 750u, 900u, 0u);
    l5_rgb_human_eye(rgb);
    pts[0] = 1707; pts[1] = 1536;
    pts[2] = 2389; pts[3] = 1536;
    for (i = 4u; i < 10u; i++) pts[i] = 0;
    c->af.r20.land5_flags &= ~Z8P_R20_L5_FLAG_MASK;
    CHECK(z8p_b2_test_land5_publish(c, res, rgb, pts, 480u, 310u,
                                    120u, 120u, z8p_test_cv) == 1,
          "R0464 mode1 class1 publish rejected");
    ex = c->af.r20.land5_eye_x;
    ey = c->af.r20.land5_eye_y;
    CHECK(ex == l5_ref_x(480u, 120u, pts[0]) &&
          ey == l5_ref_y(310u, 120u, pts[1]),
          "R0464 mode1 eye=%u,%u ref=%u,%u", ex, ey,
          l5_ref_x(480u, 120u, pts[0]), l5_ref_y(310u, 120u, pts[1]));
    z8p_b2_people_tap(res, b2_ddr(0x0200u));
    CHECK((c->af.r20.land5_flags & Z8P_R20_L5_FLAG_MASK) == 0u,
          "R0464 mode1 class1 target did not apply on the tap frame");
    CHECK(c->af.r20.land5_applied >= 1ull,
          "R0464 mode1 class1 land5_applied stayed 0");
    CHECK((uint32_t)(res[0x84] | (res[0x85] << 8)) == ex &&
          (uint32_t)(res[0x86] | (res[0x87] << 8)) == ey,
          "R0464 mode1 P4=%u,%u want %u,%u",
          res[0x84] | (res[0x85] << 8), res[0x86] | (res[0x87] << 8),
          ex, ey);
    CHECK(ex >= (480u * 129u) >> 4 && ex <= ((600u * 129u) + 15u) >> 4 &&
          ey >= (uint32_t)(((uint64_t)310u * 33154ull) >> 12),
          "R0464 mode1 P4 eye outside the full-sensor crop");

    /* ---- mode 1 / class 2 Animal: zero runs, zero applies ----------- */
    b2_setup();
    res = b2_ddr(0x0000u);
    g_span_lo = 0u;
    g_span_hi = 0u;
    span_cover(yb, ylen);
    span_cover(uvb, uvlen);
    make_crop_chain(yb, uvb);
    memset(res, 0, 0x110u);
    put32le(res + 0x00u, 1u);
    put32le(res + 0x04u, 0x6103u);
    put32le(res + 0x08u, 0x00010101u);
    put32le(res + 0x10u + 0x10u, 2u);
    put32le(res + 0x10u + 0x14u, 2u);       /* class 2 Animal */
    put32le(res + 0x10u + 0x18u, 1u);
    put16le(res + 0x10u + 0x1Cu, 900u);
    l5_set_part(res + 0x10u, 0u, 1u, 4128u, 2752u, 882u, 750u, 900u, 0u);
    l5_set_part(res + 0x10u, 1u, 2u, 4000u, 2900u, 984u, 1800u, 800u, 0u);
    l5_set_part(res + 0x10u, 3u, 4u, 4160u, 2790u, 84u, 84u, 900u, 0u);
    z8p_b2_people_tap(res, b2_ddr(0x0200u));
    (void)z8p_b2_people_task(c, 0u);
    CHECK(c->b2p.land5_runs == 0ull && c->b2p.land5_mode1 == 0ull,
          "R0464 mode1 class2 Animal ran land5 (runs=%llu mode1=%llu)",
          (unsigned long long)c->b2p.land5_runs,
          (unsigned long long)c->b2p.land5_mode1);
    c->af.r20.land5_flags = Z8P_R20_L5_FLAG_SYNTH;
    c->af.r20.land5_cv = z8p_test_cv;
    res[0x84] = 0x11u; res[0x85] = 0x11u;
    res[0x86] = 0x22u; res[0x87] = 0x22u;
    CHECK(z8p_b2_land5_apply(c, res) == 0 &&
          res[0x84] == 0x11u && res[0x86] == 0x22u,
          "R0464 mode1 class2 Animal applied a P4 writeback");

    /* ---- BUG #4: mode1 People counter + early-reject trace slot ----- */
    memset(z8p_test_dma + Z8P_PPL_WS_OFF, 0, Z8P_PPL_WS_BYTES);
    z8p_ppl_init();
    ws = z8p_ppl_ws();
    CHECK(ws != NULL, "R0464 PPL workspace NULL");
    put32le(res + 0x24u, 1u);               /* class 1 */
    z8p_ppl_people(res, 1u);
    CHECK(*(uint32_t *)(void *)(ws + Z8P_PPL_H_MODE1PPL) == 1u,
          "R0464 mode1_ppl_calls=%u want 1",
          *(uint32_t *)(void *)(ws + Z8P_PPL_H_MODE1PPL));
    put32le(res + 0x24u, 2u);               /* Animal must not count */
    z8p_ppl_people(res, 1u);
    CHECK(*(uint32_t *)(void *)(ws + Z8P_PPL_H_MODE1PPL) == 1u,
          "R0464 Animal frame counted as mode1 People");
    /* ---- type 7 People with valid==0: the ONLY remaining early reject.
     * 04.64.00: rec.type no longer gates People, so this slot proves the
     * class/valid rejection path still leaves one trace slot. */
    memset(res, 0, 0x110u);
    put32le(res + 0x00u, 0u);
    put32le(res + 0x04u, 0x6104u);
    put32le(res + 0x08u, 0x00010101u);
    put32le(res + 0x10u + 0x10u, 7u);      /* type 7 People frame */
    put32le(res + 0x10u + 0x14u, 1u);      /* class 1 People */
    put32le(res + 0x10u + 0x18u, 0u);      /* valid 0 -> idle bg */
    ring0 = *(uint32_t *)(void *)(ws + Z8P_PPL_H_RING_SEQ);
    c->af.r20.land5_flags = 0u;
    CHECK(z8p_b2_test_land5_publish(c, res, rgb, pts, 480u, 310u,
                                    120u, 120u, z8p_test_cv) == 0,
          "R0464 type7 valid0 People frame published");
    CHECK(*(uint32_t *)(void *)(ws + Z8P_PPL_H_RING_SEQ) == ring0 + 1u,
          "R0464 early reject left trace_slots at %u",
          *(uint32_t *)(void *)(ws + Z8P_PPL_H_RING_SEQ));
    CHECK(*(uint32_t *)(void *)(ws + Z8P_PPL_TRACE_OFF + 16u * 156u +
                                Z8P_PPLS_ACTION) == Z8P_PPL_A_EARLY,
          "R0464 early trace action=%u",
          *(uint32_t *)(void *)(ws + Z8P_PPL_TRACE_OFF + 16u * 156u +
                                Z8P_PPLS_ACTION));
    CHECK(*(uint32_t *)(void *)(ws + Z8P_PPL_TRACE_OFF + 16u * 156u +
                                Z8P_PPLS_ACX) == 7u &&
          *(uint32_t *)(void *)(ws + Z8P_PPL_TRACE_OFF + 16u * 156u +
                                Z8P_PPLS_ACY) == 0u,
          "R0464 trace type/valid not logged");

    free(yb);
    free(uvb);
    printf("R0464 mode1 People PASS runs=1 P0-only crop/apply, Animal 0/0, "
           "mode1_ppl counter, early trace slot\n");
}

/* 04.64.00: People are type-agnostic.  REFINE_P4 and SYNTH_P4 must succeed for
 * every live rec.type value while cls == 1 && valid != 0, and must still reject
 * Animal (cls == 2) and idle background (valid == 0). */
static void test_rel0464_type_agnostic_people(void)
{
    static const uint32_t types[5] = {0u, 1u, 2u, 3u, 7u};
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    uint8_t *res;
    uint8_t *rec;
    uint8_t rgb[48u * 48u * 3u];
    int32_t pts[10];
    uint8_t p4before[12];
    uint32_t i, t, seq = 0x5B00u, ex, ey;

    l5_rgb_human_eye(rgb);
    pts[0] = 1707; pts[1] = 1536;
    pts[2] = 2389; pts[3] = 1536;
    for (i = 4u; i < 10u; i++) pts[i] = 0;

    for (i = 0u; i < 5u; i++) {
        t = types[i];

        /* ---- Native P4 active: no publish and no CPU0 mutation -------- */
        b2_setup();
        res = b2_ddr(0x0000u);
        rec = res + 0x10u;
        l5_make_snap(res, seq++, 900u);
        put32le(rec + 0x10u, t);            /* live rec.type */
        l5_set_part(rec, 0u, 1u, 4128u, 2752u, 882u, 750u, 900u, 0u);
        l5_set_part(rec, 4u, 5u, 4070u, 2712u, 200u, 200u, 900u, 0u);
        c->af.r20.land5_flags = 0u;
        CHECK(z8p_b2_test_land5_publish(c, res, rgb, pts, 480u, 310u,
                                        120u, 120u, z8p_test_cv) == 0,
              "R0464 native-P4 type=%u published", t);
        CHECK((c->af.r20.land5_flags & Z8P_R20_L5_FLAG_MASK) == 0u,
              "R0464 native-P4 type=%u flags=%u", t,
              c->af.r20.land5_flags);
        memcpy(p4before, rec + 0x74u, sizeof(p4before));
        c->af.r20.land5_flags = Z8P_R20_L5_FLAG_SYNTH;
        c->af.r20.land5_cv = z8p_test_cv;
        CHECK(z8p_b2_land5_apply(c, res) == 0,
              "R0464 native-P4 type=%u apply wrote", t);
        CHECK((c->af.r20.land5_flags & Z8P_R20_L5_FLAG_MASK) == 0u,
              "R0464 native-P4 type=%u did not clear flags", t);
        CHECK(memcmp(p4before, rec + 0x74u, sizeof(p4before)) == 0,
              "R0464 native-P4 type=%u descriptor mutated", t);

        /* ---- SYNTH_P4: no P4, P1 body anchor ------------------------- */
        b2_setup();
        res = b2_ddr(0x0000u);
        rec = res + 0x10u;
        l5_make_snap(res, seq++, 1u);
        put32le(rec + 0x10u, t);            /* live rec.type */
        l5_set_part(rec, 1u, 2u, 4000u, 2750u, 1716u, 2232u, 806u, 512u);
        c->af.r20.land5_flags = 0u;
        CHECK(z8p_b2_test_land5_publish(c, res, rgb, pts, 440u, 180u,
                                        140u, 120u, z8p_test_cv) == 1,
              "R0464 SYNTH type=%u publish rejected", t);
        CHECK((c->af.r20.land5_flags & Z8P_R20_L5_FLAG_MASK) ==
              Z8P_R20_L5_FLAG_SYNTH,
              "R0464 SYNTH type=%u flags=%u", t,
              c->af.r20.land5_flags);
        ex = c->af.r20.land5_eye_x;
        ey = c->af.r20.land5_eye_y;
        c->af.r20.land5_cv = z8p_test_cv;
        CHECK(z8p_b2_land5_apply(c, res) == 1,
              "R0464 SYNTH type=%u apply rejected", t);
        CHECK((uint32_t)(res[0x84] | (res[0x85] << 8)) == ex &&
              (uint32_t)(res[0x86] | (res[0x87] << 8)) == ey,
              "R0464 SYNTH type=%u P4=%u,%u want %u,%u", t,
              res[0x84] | (res[0x85] << 8), res[0x86] | (res[0x87] << 8),
              ex, ey);
    }

    /* ---- negatives: Animal and idle background stay rejected ---------- */
    for (i = 0u; i < 2u; i++) {
        uint32_t cls = (i == 0u) ? 2u : 1u;
        uint32_t valid = (i == 0u) ? 1u : 0u;

        b2_setup();
        res = b2_ddr(0x0000u);
        rec = res + 0x10u;
        l5_make_snap(res, seq++, 900u);
        put32le(rec + 0x10u, 7u);           /* type must not matter */
        put32le(rec + 0x14u, cls);
        put32le(rec + 0x18u, valid);
        l5_set_part(rec, 0u, 1u, 4128u, 2752u, 882u, 750u, 900u, 0u);
        l5_set_part(rec, 4u, 5u, 4070u, 2712u, 200u, 200u, 900u, 0u);
        c->af.r20.land5_flags = 0u;
        CHECK(z8p_b2_test_land5_publish(c, res, rgb, pts, 480u, 310u,
                                        120u, 120u, z8p_test_cv) == 0,
              "R0464 cls=%u valid=%u REFINE published", cls, valid);
        CHECK((c->af.r20.land5_flags & Z8P_R20_L5_FLAG_MASK) == 0u,
              "R0464 cls=%u valid=%u REFINE left flags=%u", cls, valid,
              c->af.r20.land5_flags);

        b2_setup();
        res = b2_ddr(0x0000u);
        rec = res + 0x10u;
        l5_make_snap(res, seq++, 1u);
        put32le(rec + 0x10u, 7u);
        put32le(rec + 0x14u, cls);
        put32le(rec + 0x18u, valid);
        l5_set_part(rec, 1u, 2u, 4000u, 2750u, 1716u, 2232u, 806u, 512u);
        c->af.r20.land5_flags = 0u;
        CHECK(z8p_b2_test_land5_publish(c, res, rgb, pts, 440u, 180u,
                                        140u, 120u, z8p_test_cv) == 0,
              "R0464 cls=%u valid=%u SYNTH published", cls, valid);
        CHECK((c->af.r20.land5_flags & Z8P_R20_L5_FLAG_MASK) == 0u,
              "R0464 cls=%u valid=%u SYNTH left flags=%u", cls, valid,
              c->af.r20.land5_flags);
    }

    printf("R0464 type-agnostic People PASS native-P4 yield + SYNTH types "
           "0/1/2/3/7, Animal and valid0 rejected\n");
}

/* 04.64.00 Feature #5: 4 KiB Z8BRPPL.BIN schema, CRC32 and CPU1 idle-write
 * guard.  The host FAT32 mock writes the file under g_outdir. */
static void test_rel0464_ppl_probe(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    uint8_t *res;
    uint8_t *ws;
    uint8_t file[Z8P_PPL_FILE_BYTES];
    char path[1200];
    FILE *f;
    uint32_t calls0, i;
    uint64_t cv;

    b2_setup();
    memset(z8p_test_dma + Z8P_PPL_WS_OFF, 0, Z8P_PPL_WS_BYTES);
    z8p_ppl_init();
    ws = z8p_ppl_ws();
    CHECK(ws != NULL, "PPL workspace NULL");
    res = b2_ddr(0x0000u);
    memset(res, 0, 0x110u);
    put32le(res + 0x24u, 1u);                /* class 1 People */

    /* A real No-P4 publish must fill trace bucket 0 (PEEK slot 0). */
    l5_make_snap(res, 0x5A01u, 900u);
    l5_set_part(res + 0x10u, 0u, 1u, 5000u, 2500u, 700u, 500u, 900u, 0u);
    {
        uint8_t rgb[48u * 48u * 3u];
        int32_t pts[10];
        l5_rgb_human_eye(rgb);
        pts[0] = 1707; pts[1] = 1536;
        pts[2] = 2389; pts[3] = 1536;
        for (i = 4u; i < 10u; i++) pts[i] = 0;
        CHECK(z8p_b2_test_land5_publish(c, res, rgb, pts, 446u, 198u,
                                        100u, 100u, z8p_test_cv) == 1,
              "PPL trace publish failed");
    }
    CHECK(*(uint32_t *)(void *)(ws + Z8P_PPL_H_BUCKET) == 1u,
          "PPL trace bucket head=%u",
          *(uint32_t *)(void *)(ws + Z8P_PPL_H_BUCKET));
    CHECK(*(uint32_t *)(void *)(ws + Z8P_PPL_TRACE_OFF + Z8P_PPLS_ACTION) ==
          Z8P_PPL_A_PEEK, "PPL trace action=%u",
          *(uint32_t *)(void *)(ws + Z8P_PPL_TRACE_OFF + Z8P_PPLS_ACTION));
    CHECK(*(uint32_t *)(void *)(ws + Z8P_PPL_TRACE_OFF + Z8P_PPLS_ACX) == 2u &&
          *(uint32_t *)(void *)(ws + Z8P_PPL_TRACE_OFF + Z8P_PPLS_ACY) == 1u,
          "PPL trace type/valid=%u/%u want 2/1",
          *(uint32_t *)(void *)(ws + Z8P_PPL_TRACE_OFF + Z8P_PPLS_ACX),
          *(uint32_t *)(void *)(ws + Z8P_PPL_TRACE_OFF + Z8P_PPLS_ACY));
    CHECK(*(uint32_t *)(void *)(ws + Z8P_PPL_TRACE_OFF + Z8P_PPLS_ANCHOR) ==
          0u, "PPL trace anchor=%u",
          *(uint32_t *)(void *)(ws + Z8P_PPL_TRACE_OFF + Z8P_PPLS_ANCHOR));

    /* Counters the writer must carry into the header. */
    l5_make_snap(res, 0x5A02u, 900u);
    z8p_ppl_people(res, 0u);
    z8p_ppl_infer(1234u, 1u);
    z8p_ppl_count(Z8P_PPLC_H9CALLS);
    z8p_ppl_count(Z8P_PPLC_P1);

    /* 1) A People frame younger than 500 ms blocks every write. */
    calls0 = g_card_fs_calls;
    z8p_test_cv += 400000000ull;
    z8p_ppl_poll(c);
    CHECK(g_card_fs_calls == calls0, "PPL wrote during a People burst");

    /* 2) Before 8 s the early proof write is forbidden. */
    z8p_test_cv = 7000000000ull;
    calls0 = g_card_fs_calls;
    z8p_ppl_poll(c);
    CHECK(g_card_fs_calls == calls0, "PPL early proof before 8 s");

    /* 3) At 10 s with a 9 s quiet gap: exactly one 4096 B file. */
    z8p_test_cv = 10000000000ull;
    calls0 = g_card_fs_calls;
    z8p_ppl_poll(c);
    CHECK(g_card_fs_calls > calls0, "PPL early proof did not write");
    snprintf(path, sizeof(path), "%s/Z8BRPPL.BIN", g_outdir);
    f = fopen(path, "rb");
    CHECK(f != NULL, "PPL file missing: %s", path);
    if (f != NULL) {
        CHECK(fread(file, 1, sizeof(file), f) == sizeof(file),
              "PPL file is not 4096 B");
        CHECK(fgetc(f) == EOF, "PPL file is longer than 4096 B");
        fclose(f);
    } else {
        memset(file, 0, sizeof(file));
    }
    CHECK(memcmp(file + Z8P_PPL_H_MAGIC, "Z8PPL001", 8u) == 0,
          "PPL magic");
    CHECK(*(uint32_t *)(void *)(file + Z8P_PPL_H_VERSION) == 1u,
          "PPL version");
    CHECK(memcmp(file + Z8P_PPL_H_FW_TAG, "04.64.00", 8u) == 0,
          "PPL fw tag");
    CHECK(*(uint32_t *)(void *)(file + Z8P_PPL_H_CNTFRQ) == 1000000000u,
          "PPL cntfrq");
    CHECK(*(uint32_t *)(void *)(file + Z8P_PPL_H_WRITES) == 1u,
          "PPL writes=%u", *(uint32_t *)(void *)(file + Z8P_PPL_H_WRITES));
    CHECK(*(uint32_t *)(void *)(file + Z8P_PPL_H_PEOPLE) == 1u,
          "PPL people=%u", *(uint32_t *)(void *)(file + Z8P_PPL_H_PEOPLE));
    CHECK(*(uint32_t *)(void *)(file + Z8P_PPL_H_MODE0) == 1u,
          "PPL mode0=%u", *(uint32_t *)(void *)(file + Z8P_PPL_H_MODE0));
    CHECK(*(uint32_t *)(void *)(file + Z8P_PPL_H_CLS + 4u) == 1u,
          "PPL cls_counts[1]=%u",
          *(uint32_t *)(void *)(file + Z8P_PPL_H_CLS + 4u));
    CHECK(*(uint32_t *)(void *)(file + Z8P_PPL_H_C_RUNS) == 1u,
          "PPL land5_runs");
    CHECK(*(uint32_t *)(void *)(file + Z8P_PPL_H_C_ISUM) == 1234u,
          "PPL infer sum");
    CHECK(*(uint32_t *)(void *)(file + Z8P_PPL_H_C_H9CALLS) == 1u,
          "PPL hook9 calls");
    CHECK(*(uint32_t *)(void *)(file + Z8P_PPL_H_C_P1) == 1u,
          "PPL p1 anchor hits");
    CHECK(*(uint32_t *)(void *)(file + Z8P_PPL_H_WRITE_CV) != 0u,
          "PPL write_cv");
    CHECK(*(uint32_t *)(void *)(file + Z8P_PPL_FOOTER_OFF) ==
          z8p_crc32(file, Z8P_PPL_FOOTER_OFF), "PPL CRC32 trailer");

    /* 4) Fresh People again: no write even with a >4 s write gap. */
    z8p_test_cv = 16000000000ull;
    z8p_ppl_people(res, 0u);
    calls0 = g_card_fs_calls;
    z8p_ppl_poll(c);
    CHECK(g_card_fs_calls == calls0, "PPL ignored a fresh People frame");

    /* 5) 600 ms quiet is still below the 800 ms settle. */
    z8p_test_cv += 600000000ull;
    calls0 = g_card_fs_calls;
    z8p_ppl_poll(c);
    CHECK(g_card_fs_calls == calls0, "PPL wrote before the 800 ms settle");

    /* 6) 1 s quiet writes #2; then the 4 s gap / 8 write cap hold. */
    z8p_test_cv += 400000000ull;
    z8p_ppl_poll(c);
    CHECK(g_card_fs_calls > calls0, "PPL settle write #2 missing");
    for (i = 2u; i < Z8P_PPL_MAX_WRITES; i++) {
        z8p_test_cv += 5000000000ull;
        cv = z8p_test_cv / 1000000ull;
        *(uint32_t *)(void *)(ws + Z8P_PPL_H_LAST_PEOPLE) =
            (uint32_t)(cv - 1000ull);
        z8p_ppl_poll(c);
    }
    calls0 = g_card_fs_calls;
    for (i = 0u; i < 3u; i++) {
        z8p_test_cv += 5000000000ull;
        cv = z8p_test_cv / 1000000ull;
        *(uint32_t *)(void *)(ws + Z8P_PPL_H_LAST_PEOPLE) =
            (uint32_t)(cv - 1000ull);
        z8p_ppl_poll(c);
    }
    CHECK(g_card_fs_calls == calls0, "PPL exceeded the 8 write cap");
    CHECK(*(uint32_t *)(void *)(ws + Z8P_PPL_H_WRITES) ==
          Z8P_PPL_MAX_WRITES, "PPL writes=%u",
          *(uint32_t *)(void *)(ws + Z8P_PPL_H_WRITES));

    /* The legacy no-card-log proof must still see ZERO FS calls. */
    g_card_fs_calls = 0u;
    printf("R0464 PPL probe PASS 4096 B magic/CRC32, 500 ms burst guard, "
           "8 s proof, 800 ms settle, 8 write cap\n");
}

/* Upper-P0 3-zone (center/left/right) peek-scan alternation on the real
 * CPU1 land5 crop path. */
static void test_rel0464_p0_peek_scan(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    const uint32_t ylen = 1024u * 680u;
    const uint32_t uvlen = 1024u * 340u;
    uint8_t *yb = (uint8_t *)aligned_alloc(64u, ylen);
    uint8_t *uvb = (uint8_t *)aligned_alloc(64u, uvlen);
    uint8_t *result;
    uint32_t r, cix, k;
    uint16_t x0[3];
    const uint8_t *rec = NULL;

    CHECK(yb != NULL && uvb != NULL, "R0464 peek-scan alloc");
    if (yb == NULL || uvb == NULL) { free(yb); free(uvb); return; }
    for (r = 0u; r < 680u; r++) {
        for (cix = 0u; cix < 1024u; cix++) {
            yb[(uint64_t)r * 1024u + cix] =
                (uint8_t)(40u + (cix * 5u + r * 3u) % 170u);
        }
    }
    for (r = 0u; r < 340u; r++) {
        for (cix = 0u; cix < 1024u; cix += 2u) {
            uvb[(uint64_t)r * 1024u + cix] =
                (uint8_t)(80u + (cix + r) % 70u);
            uvb[(uint64_t)r * 1024u + cix + 1u] =
                (uint8_t)(110u + (cix * 2u + r) % 80u);
        }
    }
    b2_setup();
    result = b2_ddr(0x0000u);
    g_span_lo = 0u; g_span_hi = 0u;
    span_cover(yb, ylen);
    span_cover(uvb, uvlen);
    make_crop_chain(yb, uvb);

    for (k = 0u; k < 3u; k++) {
        /* P0 body only, no P3 and no P4: the No-P4 peek path.  Keep the
         * live 3-zone counter (only clear the pending/synth bits). */
        memset(result, 0, 0x110u);
        put32le(result + 0x00u, 0u);
        put32le(result + 0x04u, 0x5900u + k);
        put32le(result + 0x08u, 0x00010101u);
        put32le(result + 0x10u + 0x10u, 2u);
        put32le(result + 0x10u + 0x14u, 1u);
        put32le(result + 0x10u + 0x18u, 1u);
        put16le(result + 0x10u + 0x1Cu, 900u);
        /* P0 body only: P3 and P4 stay inactive so the No-P4 upper-P0
         * peek scan is the only eligible crop. */
        l5_set_part(result + 0x10u, 0u, 1u, 5255u, 1930u, 858u, 666u,
                    900u, 0u);
        c->af.r20.land5_flags &= ~Z8P_R20_L5_FLAG_MASK;
        z8p_test_cv += 300000000ull;
        z8p_b2_people_tap(result, b2_ddr(0x0200u));
        CHECK(z8p_b2_people_task(c, 0u) == 1,
              "R0464 peek-scan land5 run %u rejected", k);
        CHECK(c->b2p.land5_rec_count == k + 1u &&
              z8p_b2_test_land5_rec(c, k, &rec) == 1 && rec != NULL,
              "R0464 peek-scan record %u missing", k);
        if (rec == NULL) { x0[k] = 0u; continue; }
        x0[k] = (uint16_t)(rec[0x20] | (rec[0x21] << 8));
    }
    CHECK(x0[0] != x0[1] && x0[1] != x0[2] && x0[0] != x0[2],
          "R0464 peek-scan did not alternate: %u/%u/%u",
          x0[0], x0[1], x0[2]);
    CHECK(x0[1] < x0[0] && x0[0] < x0[2],
          "R0464 peek-scan zones not left/center/right: %u/%u/%u",
          x0[0], x0[1], x0[2]);
    free(yb);
    free(uvb);
    printf("R0464 P0 peek-scan PASS left/center/right x0=%u/%u/%u\n",
           x0[1], x0[0], x0[2]);
}

/* ------------------------------------------------------------------ */
/* Phase R11: People/Animal Gear-2 class-aware eye/head selection      */
/* ------------------------------------------------------------------ */
/* ------------------------------------------------------------------ */
/* Phase R11: People/Animal Gear-2 class-aware eye/head selection      */
/* ------------------------------------------------------------------ */
static void r11_part(uint8_t *r, uint32_t slot, uint32_t cx, uint32_t cy,
                     uint32_t w, uint32_t h, uint32_t flag)
{
    uint8_t *d = r + 0x10u + 0x20u + 0x14u * slot;
    put16le(d + 0x00u, slot + 1u);
    put16le(d + 0x04u, (uint16_t)cx);
    put16le(d + 0x06u, (uint16_t)cy);
    put16le(d + 0x08u, (uint16_t)w);
    put16le(d + 0x0Au, (uint16_t)h);
    put16le(d + 0x0Cu, 900u);
    put16le(d + 0x0Eu, (uint16_t)flag);
}

static void r11_record(uint8_t *r, uint32_t mode, uint32_t seq,
                       uint32_t cls, uint32_t valid)
{
    b2_make_people(r, mode, seq, 0u, valid, 1u);
    put32le(r + 0x10u + 0x14u, cls);
}

static void r11_fill_grad(uint8_t *y, uint32_t x0)
{
    uint32_t x, row;
    uint32_t base = (x0 > 72u) ? x0 - 72u : 0u;
    for (row = 0u; row < 680u; row++) {
        for (x = 0u; x < 1024u; x++) {
            y[(uint64_t)row * 1024u + x] =
                (x >= x0 && x < x0 + 56u && x >= base)
                    ? (uint8_t)(x - base) : 100u;
        }
    }
}

static void r11_run_people_case(uint32_t mode, uint32_t cls,
                                uint32_t p0_sel, uint32_t p3, uint32_t p4,
                                uint32_t want_src, uint32_t x0)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    const uint32_t ylen = 1024u * 680u;
    const uint32_t uvlen = 1024u * 340u;
    uint8_t *yb = (uint8_t *)aligned_alloc(64u, ylen);
    uint8_t *uvb = (uint8_t *)aligned_alloc(64u, uvlen);
    uint8_t *result;
    uint64_t pub;
    uint32_t updates;

    CHECK(yb != NULL && uvb != NULL, "R11 people alloc");
    if (yb == NULL || uvb == NULL) { free(yb); free(uvb); return; }
    r11_fill_grad(yb, x0);
    memset(uvb, 128, uvlen);

    b2_setup();
    result = b2_ddr(0x0000u);
    g_span_lo = 0u; g_span_hi = 0u;
    span_cover(yb, ylen);
    span_cover(uvb, uvlen);
    make_crop_chain(yb, uvb);

    r11_record(result, mode, 0x7171u, cls, 1u);
    if (p0_sel == 1u) {                 /* Run #21 People head */
        r11_part(result, 0u, 2969u, 1597u, 882u, 600u, 0u);
    } else if (p0_sel == 2u) {          /* Run #22 Animal head */
        r11_part(result, 0u, 4859u, 3001u, 450u, 276u, 0u);
    } else if (p0_sel == 3u) {          /* small head-only P0 */
        r11_part(result, 0u, 4622u, 2401u, 408u, 234u, 0u);
    }
    if (p3 != 0u) {
        r11_part(result, 3u, 3260u, 1660u, 84u, 84u, 0u);
    }
    if (p4 != 0u) {
        r11_part(result, 4u, 4880u, 2971u, 150u, 126u, 0u);
    }
    z8p_b2_people_tap(result, b2_ddr(0x0200u));
    updates = c->l2.ff_updates;
    (void)z8p_b2_people_task(c, 0u);
    pub = __atomic_load_n(&c->l2.ff_pub, __ATOMIC_ACQUIRE);
    if (want_src != 0xFFFFFFFFu) {
        CHECK(c->l2.ff_updates == updates + 1u &&
              z8p_l2_ff_source(c) == Z8P_L2_FF_SRC_EYE,
              "R11 People/Animal case mode=%u cls=%u did not publish EYE "
              "(updates %u -> %u src=%u)", mode, cls, updates,
              c->l2.ff_updates, z8p_l2_ff_source(c));
        CHECK((pub & 0xFFu) == 100u && ((pub >> 8) & 0xFFu) == 2u,
              "R11 People/Animal case mode=%u cls=%u mean/grad=%u/%u",
              mode, cls, (uint32_t)(pub & 0xFFu),
              (uint32_t)((pub >> 8) & 0xFFu));
        CHECK(c->l2.ff_gear == 2u, "R11 People/Animal case cap=%u",
              c->l2.ff_gear);
    } else {
        CHECK(c->l2.ff_updates == updates,
              "R11 class4/empty case incorrectly published EYE");
    }
    free(yb);
    free(uvb);
}

static void test_b2p_r11_gear2_people(void)
{
    /* mode 0 People: P3 tight eye wins over P4 face and P0 head. */
    r11_run_people_case(0u, 1u, 1u, 1u, 1u, 0u, 404u - 28u);
    /* mode 0 People head fallback when P3/P4 are absent. */
    r11_run_people_case(0u, 2u, 3u, 0u, 0u, 0u, 573u - 28u);
    /* mode 1 class 1 Bird: P4 eye -> P3 head (P4 path). */
    r11_run_people_case(1u, 1u, 2u, 1u, 1u, 0u, 605u - 28u);
    /* mode 1 class 2 Animal: P4 eye. */
    r11_run_people_case(1u, 2u, 2u, 0u, 1u, 0u, 605u - 28u);
    /* mode 1 class 3 head-only: P0 head. */
    r11_run_people_case(1u, 3u, 3u, 0u, 0u, 0u, 573u - 28u);
    /* mode 1 class 4 body-only: ineligible for Gear 2. */
    r11_run_people_case(1u, 4u, 2u, 0u, 1u, 0xFFFFFFFFu, 0u);
    /* mode 0 empty P3/P4/P0: ineligible. */
    r11_run_people_case(0u, 1u, 0u, 0u, 0u, 0xFFFFFFFFu, 0u);
    printf("R11 People/Animal Gear2 PASS mode0 P3 eye/P0 head, "
           "class1 P4, class2 P4, class3 P0, class4 rejected\n");
}

/* ------------------------------------------------------------------ */
/* Phase R14 Upgrade #2: Gear-2 People/Animal EYE gating               */
/* ------------------------------------------------------------------ */
/* One flexible People/Animal case: every box is centred on the 8256x5504
 * grid centre.  P3/P4 are optional (0 = absent).  want_eye == 1 requires a
 * fresh Z8P_L2_FF_SRC_EYE publication and the Gear-2 cap. */
static void r14_people_case(uint32_t mode, uint32_t cls, uint32_t p0w,
                            uint32_t p0h, uint32_t p3w, uint32_t p4w,
                            uint32_t p4h, uint32_t want_eye, const char *tag)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    const uint32_t ylen = 1024u * 680u;
    const uint32_t uvlen = 1024u * 340u;
    uint8_t *yb = (uint8_t *)aligned_alloc(64u, ylen);
    uint8_t *uvb = (uint8_t *)aligned_alloc(64u, uvlen);
    uint8_t *result;
    uint32_t updates;

    CHECK(yb != NULL && uvb != NULL, "R14 %s alloc", tag);
    if (yb == NULL || uvb == NULL) { free(yb); free(uvb); return; }
    r11_fill_grad(yb, 484u);
    memset(uvb, 128, uvlen);
    b2_setup();
    result = b2_ddr(0x0000u);
    g_span_lo = 0u; g_span_hi = 0u;
    span_cover(yb, ylen);
    span_cover(uvb, uvlen);
    make_crop_chain(yb, uvb);
    r11_record(result, mode, 0x7171u, cls, 1u);
    if (p0w != 0u) r11_part(result, 0u, 4128u, 2752u, p0w, p0h, 0u);
    if (p3w != 0u) r11_part(result, 3u, 4128u, 2752u, p3w, p3w, 0u);
    if (p4w != 0u) r11_part(result, 4u, 4128u, 2752u, p4w, p4h, 0u);
    z8p_b2_people_tap(result, b2_ddr(0x0200u));
    updates = c->l2.ff_updates;
    (void)z8p_b2_people_task(c, 0u);
    if (want_eye != 0u) {
        CHECK(c->l2.ff_updates == updates + 1u &&
              z8p_l2_ff_source(c) == Z8P_L2_FF_SRC_EYE,
              "R14 %s did not publish EYE (updates %u -> %u src=%u)",
              tag, updates, c->l2.ff_updates, z8p_l2_ff_source(c));
        CHECK(c->l2.ff_gear == 2u, "R14 %s ff_gear=%u", tag,
              c->l2.ff_gear);
    } else {
        CHECK(c->l2.ff_updates == updates,
              "R14 %s incorrectly published EYE (updates %u -> %u)",
              tag, updates, c->l2.ff_updates);
    }
    free(yb);
    free(uvb);
}

static uint8_t *g_r14_tear_y;

static void r14_tear_wait(uint32_t us)
{
    uint32_t r, c;

    (void)us;
    if (g_r14_tear_y == NULL) return;
    /* Toggle a band that always contains the 96x64 tear-check window of the
     * centre face box used below, so h1 != h2 on every candidate row. */
    for (r = 250u; r < 450u; r++) {
        for (c = 400u; c < 700u; c++) {
            g_r14_tear_y[(uint64_t)r * 1024u + c] ^= 0x5Au;
        }
    }
}

static void test_r14_upgrade2_eye(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    const uint32_t ylen = 1024u * 680u;
    const uint32_t uvlen = 1024u * 340u;
    uint8_t *yb;
    uint8_t *uvb;
    uint8_t *result;
    uint32_t updates, u0;

    CHECK(Z8P_L2_FF_EYE_GATE_MS == 450u,
          "R14 EYE gate is %u ms (want 450)", Z8P_L2_FF_EYE_GATE_MS);

    /* --- Gear-2 progression matrix.  A P4 of 192x168 sensor px (24x21 in
     * the 1024x680 preview) is the Run #25 close-up Animal eye; an eye of
     * 520x400 sensor px (64x49 preview, area 3136 <= 4096) is the largest
     * close-up the new 64x64 gate accepts, and 530x400 (65x49) is outside.
     * A head of 1250x1250 (155x154 preview) is the largest the new 160x160
     * head gate accepts; 1300x1300 (161x161) is outside. */
    r14_people_case(1u, 2u, 450u, 276u, 0u, 192u, 168u, 1u,
                    "mode1 cls2 P4=192x168 eye");
    r14_people_case(1u, 2u, 450u, 276u, 0u, 192u, 168u, 1u,
                    "mode1 cls2 P4=192x168 eye (repeat)");
    r14_people_case(1u, 1u, 900u, 700u, 0u, 520u, 400u, 1u,
                    "mode1 cls1 P4=520x400 eye64");
    r14_people_case(1u, 1u, 900u, 700u, 0u, 530u, 400u, 0u,
                    "mode1 cls1 P4=530x400 eye65");
    r14_people_case(0u, 1u, 1250u, 1250u, 0u, 0u, 0u, 1u,
                    "mode0 P0 head155");
    r14_people_case(0u, 1u, 1300u, 1300u, 0u, 0u, 0u, 0u,
                    "mode0 P0 head161");
    r14_people_case(0u, 1u, 0u, 0u, 84u, 0u, 0u, 1u,
                    "mode0 P3 eye");
    r14_people_case(0u, 1u, 0u, 0u, 500u, 0u, 0u, 1u,
                    "mode0 P3 eye62");
    r14_people_case(0u, 1u, 0u, 0u, 530u, 0u, 0u, 0u,
                    "mode0 P3 eye65");

    /* --- EYE_GATE 450 ms: a FULL sample may not displace a <450 ms EYE. */
    b2_setup();
    z8p_test_cv = 1000000000ull;
    z8p_l2_ff_publish(c, 120u, 20u, 0u, 1000u);
    CHECK(c->l2.ff_updates == 1u && z8p_l2_ff_source(c) == Z8P_L2_FF_SRC_EYE,
          "R14 liveview fixture did not publish EYE");
    z8p_l2_ff_publish_liveview(c, 90u, 30u, 0u, 1000u + 449u);
    CHECK(c->l2.ff_updates == 1u &&
          z8p_l2_ff_source(c) == Z8P_L2_FF_SRC_EYE,
          "R14 FULL at 449 ms displaced the EYE sample (updates=%u src=%u)",
          c->l2.ff_updates, z8p_l2_ff_source(c));
    z8p_l2_ff_publish_liveview(c, 90u, 30u, 0u, 1000u + 450u);
    CHECK(c->l2.ff_updates == 2u &&
          z8p_l2_ff_source(c) == Z8P_L2_FF_SRC_FULL,
          "R14 FULL at exactly 450 ms was rejected (updates=%u src=%u)",
          c->l2.ff_updates, z8p_l2_ff_source(c));

    /* --- <60 ms EYE throttle + ff_updates return path.  One fixture, four
     * consecutive frames: the shared EYE sample is refreshed only after the
     * 60 ms throttle, and a torn tear-check (chain fail AFTER the publish)
     * still makes z8p_b2_people_task() return 2 because ff_updates moved. */
    yb = (uint8_t *)aligned_alloc(64u, ylen);
    uvb = (uint8_t *)aligned_alloc(64u, uvlen);
    CHECK(yb != NULL && uvb != NULL, "R14 age fixture alloc");
    if (yb == NULL || uvb == NULL) { free(yb); free(uvb); return; }
    r11_fill_grad(yb, 484u);
    memset(uvb, 128, uvlen);
    b2_setup();
    result = b2_ddr(0x0000u);
    g_span_lo = 0u; g_span_hi = 0u;
    span_cover(yb, ylen);
    span_cover(uvb, uvlen);
    make_crop_chain(yb, uvb);
    r11_record(result, 1u, 0x7001u, 2u, 1u);
    r11_part(result, 0u, 4128u, 2752u, 450u, 276u, 0u);
    r11_part(result, 4u, 4128u, 2752u, 192u, 168u, 0u);
    z8p_test_cv = 1000000000ull;
    z8p_b2_people_tap(result, b2_ddr(0x0200u));
    CHECK(z8p_b2_people_task(c, 0u) == 2,
          "R14 age frame 0 did not report Gear-2-only work");
    CHECK(c->l2.ff_updates == 1u && z8p_l2_ff_source(c) == Z8P_L2_FF_SRC_EYE,
          "R14 age frame 0 did not publish EYE (updates=%u)",
          c->l2.ff_updates);

    /* frame 1, +2 ms: EYE is younger than 60 ms -> no republish. */
    z8p_test_cv = 1000000000ull + 2000000ull;
    z8p_b2_people_tap(result, b2_ddr(0x0200u));
    u0 = c->l2.ff_updates;
    /* R15: mode 1 is the Animal shadow.  b2_g2_publish() still runs (which is
     * why frame 0 returned 1), but the land5 inference is now skipped, so a
     * frame that neither publishes EYE nor runs land5 does no work. */
    CHECK(z8p_b2_people_task(c, 0u) == 0,
          "R15 age frame 1 did unexpected work");
    CHECK(c->l2.ff_updates == u0,
          "R14 EYE republished after 2 ms (updates %u -> %u)", u0,
          c->l2.ff_updates);

    /* frame 2, +60 ms: throttle expired -> republish. */
    z8p_test_cv = 1000000000ull + 60000000ull;
    z8p_b2_people_tap(result, b2_ddr(0x0200u));
    u0 = c->l2.ff_updates;
    CHECK(z8p_b2_people_task(c, 0u) == 2,
          "R14 age frame 2 did not report Gear-2-only work");
    CHECK(c->l2.ff_updates == u0 + 1u &&
          z8p_l2_ff_source(c) == Z8P_L2_FF_SRC_EYE,
          "R14 EYE not republished at exactly 60 ms (updates %u -> %u)",
          u0, c->l2.ff_updates);

    /* frame 3, +120 ms, torn tear-check: publish still happens, the land5
     * chain fails, and the wrapper reports 1 from ff_updates alone. */
    z8p_test_cv = 1000000000ull + 120000000ull;
    z8p_b2_people_tap(result, b2_ddr(0x0200u));
    u0 = c->l2.ff_updates;
    g_r14_tear_y = yb;
    z8p_test_wait_hook = r14_tear_wait;
    CHECK(z8p_b2_people_task(c, 0u) == 2,
          "R14 people_task did not report the ff_updates-only success");
    z8p_test_wait_hook = 0;
    g_r14_tear_y = NULL;
    CHECK(c->l2.ff_updates == u0 + 1u,
          "R14 torn frame did not publish EYE (updates %u -> %u)",
          u0, c->l2.ff_updates);
    /* R15 Upgrade #4: mode-1 land5 inference is skipped, but the shared
     * Gear-2 eye/head cell publication still happened on every 60 ms frame. */
    CHECK(c->b2p.land5_runs == 0ull,
          "R15 land5 ran on the mode-1 Animal shadow");
    CHECK(c->b2p.land5_mode1 == 0u, "R15 land5_mode1=%u",
          c->b2p.land5_mode1);
    CHECK(c->l2.ff_updates >= 3u,
          "R15 mode-1 b2_g2_publish stopped publishing (updates=%u)",
          c->l2.ff_updates);
    free(yb);
    free(uvb);
    printf("R14 Upgrade #2 PASS eye<=64x64/4096, head<=160x160, P4=192x168, "
           "EYE_GATE=450, age<60 throttle, ff_updates return\n");
}


/* 04.64.00 Native-Eye Yield #3: the CPU1 People cadence and burst backoff. */
static void test_rel0464_people_cadence(void)
{
    uint32_t last;

    CHECK(Z8P_PEOPLE_ACTIVE_SLEEP_MS == 2u,
          "People active sleep=%u want 2 ms", Z8P_PEOPLE_ACTIVE_SLEEP_MS);
    CHECK(Z8P_PEOPLE_WARM_SLEEP_MS == 12u,
          "People warm sleep=%u want 12 ms", Z8P_PEOPLE_WARM_SLEEP_MS);
    CHECK(Z8P_PEOPLE_WARM_WINDOW_MS == 250u,
          "People warm window=%u", Z8P_PEOPLE_WARM_WINDOW_MS);
    CHECK(Z8P_ACTIVE_SLOW_INFER_US == 18000u,
          "People backoff threshold=%u", Z8P_ACTIVE_SLOW_INFER_US);
    CHECK(Z8P_ACTIVE_SLOW_SLEEP_MS == 25u,
          "People backoff sleep=%u", Z8P_ACTIVE_SLOW_SLEEP_MS);

    last = 17999u;
    CHECK(((last > Z8P_ACTIVE_SLOW_INFER_US)
               ? Z8P_ACTIVE_SLOW_SLEEP_MS : Z8P_PEOPLE_ACTIVE_SLEEP_MS)
          == Z8P_PEOPLE_ACTIVE_SLEEP_MS,
          "17.999 ms inference did not keep the 2 ms cadence");
    last = 18001u;
    CHECK(((last > Z8P_ACTIVE_SLOW_INFER_US)
               ? Z8P_ACTIVE_SLOW_SLEEP_MS : Z8P_PEOPLE_ACTIVE_SLEEP_MS)
          == 25u, "18.001 ms inference did not back off to 25 ms");
    last = 100300u;
    CHECK(((last > Z8P_ACTIVE_SLOW_INFER_US)
               ? Z8P_ACTIVE_SLOW_SLEEP_MS : Z8P_PEOPLE_ACTIVE_SLEEP_MS)
          == 25u, "100.3 ms (real Z8 worst case) did not back off");
    printf("R0464 People cadence PASS fast=2 ms warm=12 ms "
           "backoff=>18 ms->25 ms\n");
}

static void test_b2p_r3_warm_boot(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    const uint32_t seq = 0x5555u;
    uint8_t *ctx;

    b2_setup();
    ctx = b2_r3_ctx();
    b2_r3_clear_ctx(seq);
    b2_r3_bird(ctx, 0u, seq, 2u, 1u, 1u, 900u, 1u, 1000u, 900u,
               300u, 200u, 900u);
    z8p_b2_cand_tap(ctx, 0u, 2u, NULL, NULL);
    c->b2p.land5_runs = 3u;
    c->b2p.lock = 1u;
    c->b2p.hist_req.ready = 1u;
    z8p_b2_reset(c);
    CHECK(c->b2p.ready == 0u, "warm boot kept b2 ready");
    CHECK(c->b2p.lock == 0u, "warm boot kept the b2 lock");
    CHECK(c->b2p.reid.locked == 0u && c->b2p.reid.locks == 0ull,
          "warm boot kept the ReID lock");
    CHECK(c->b2p.land5_runs == 0ull && c->b2p.land5_rec_count == 0u,
          "warm boot kept land5 generation state");
    CHECK(c->b2p.hist_req.ready == 0u && c->b2p.hist_out.valid == 0u,
          "warm boot kept histogram state");
    CHECK(sizeof(z8p_b2_state_t) <= 2048u, "b2 state grew to %zu B",
          sizeof(z8p_b2_state_t));
    CHECK(Z8P_R3_COAST_MS == 180u,
          "R10 coast hold is %u ms (want 180)", Z8P_R3_COAST_MS);
    CHECK(Z8P_B2P_FILE_BYTES <= Z8P_B2P_IMAGE_STRIDE,
          "b2 image stride %u < file %u", Z8P_B2P_IMAGE_STRIDE,
          Z8P_B2P_FILE_BYTES);
    printf("R3 warm-boot reset PASS state=%zu B stride=%u file=%u\n",
           sizeof(z8p_b2_state_t), Z8P_B2P_IMAGE_STRIDE,
           Z8P_B2P_FILE_BYTES);
}

/* Phase R14 Upgrade #3: large-bird ROI -> 96x64 Bird Slim geometry.
 *
 * 8280x5520 grid -> 1024x680 preview, 1.20x expansion, exact 3:2 (96:64),
 * clamp [96..1020]x[64..680], even-aligned inside the preview.  The back
 * projection fx = (rx0*256 + xq*rw) * 8280 / (1024*256) is exact. */
static void test_r14_roi_geom(void)
{
    uint32_t rx0 = 0u, ry0 = 0u, rw = 0u, rh = 0u;
    uint32_t ex = 0u, ey = 0u, ex2 = 0u, ey2 = 0u;
    uint32_t cx = (4140u * 1024u + 4140u) / 8280u;
    uint32_t cy = (2760u * 680u + 2760u) / 5520u;
    uint64_t want;

    /* 4000x3000 body on the Run #25 subject. */
    CHECK(z8p_crop_roi_geom(4140u, 2760u, 4000u, 3000u,
                            &rx0, &ry0, &rw, &rh) == 1,
          "R14 roi_geom rejected a 4000x3000 body");
    CHECK(rw >= 96u && rw <= 1020u && rh >= 64u && rh <= 680u,
          "R14 roi size %ux%u outside the clamp", rw, rh);
    CHECK((rw & 1u) == 0u && (rh & 1u) == 0u &&
          (rx0 & 1u) == 0u && (ry0 & 1u) == 0u,
          "R14 roi not even: %u,%u %ux%u", rx0, ry0, rw, rh);
    CHECK((int64_t)((int64_t)rw * 2 - (int64_t)rh * 3) <= 2 &&
          (int64_t)((int64_t)rh * 3 - (int64_t)rw * 2) <= 2,
          "R14 roi aspect %u:%u is not 3:2", rw, rh);
    CHECK(rx0 + rw <= 1024u && ry0 + rh <= 680u,
          "R14 roi %u,%u %ux%u leaves the 1024x680 preview",
          rx0, ry0, rw, rh);
    CHECK(rx0 <= cx && cx < rx0 + rw && ry0 <= cy && cy < ry0 + rh,
          "R14 roi %u,%u %ux%u lost the mapped centre %u,%u",
          rx0, ry0, rw, rh, cx, cy);

    /* The degenerate 1x1 body clamps to the 96x64 minimum. */
    CHECK(z8p_crop_roi_geom(100u, 100u, 1u, 1u, &rx0, &ry0, &rw, &rh) == 1 &&
          rw == 96u && rh == 64u,
          "R14 roi minimum clamp gave %ux%u", rw, rh);
    /* A full-frame body clamps to 1020x680 at the preview edge. */
    CHECK(z8p_crop_roi_geom(4130u, 2750u, 8256u, 5504u,
                            &rx0, &ry0, &rw, &rh) == 1 &&
          rw == 1020u && rh == 680u && rx0 + rw <= 1024u &&
          ry0 + rh <= 680u && (rx0 & 1u) == 0u && (ry0 & 1u) == 0u,
          "R14 roi maximum clamp gave %u,%u %ux%u", rx0, ry0, rw, rh);
    CHECK(z8p_crop_roi_geom(0u, 0u, 0u, 0u, &rx0, &ry0, &rw, &rh) == 0,
          "R14 roi_geom accepted a zero body");

    /* Exact Q8 back projection: 0 and 256 map to the ROI edges. */
    CHECK(z8p_crop_roi_geom(4140u, 2760u, 4000u, 3000u,
                            &rx0, &ry0, &rw, &rh) == 1, "R14 roi re-geom");
    z8p_crop_roi_eye_to_full(rx0, ry0, rw, rh, 0, 0, &ex, &ey);
    want = ((uint64_t)rx0 * 8280ull + 512ull) / 1024ull;
    CHECK((uint64_t)ex == want, "R14 roi eye x(0)=%u want %llu", ex,
          (unsigned long long)want);
    want = ((uint64_t)ry0 * 5520ull + 340ull) / 680ull;
    CHECK((uint64_t)ey == want, "R14 roi eye y(0)=%u want %llu", ey,
          (unsigned long long)want);
    z8p_crop_roi_eye_to_full(rx0, ry0, rw, rh, 256, 256, &ex2, &ey2);
    want = ((uint64_t)(rx0 + rw) * 8280ull + 512ull) / 1024ull;
    CHECK((uint64_t)ex2 == want, "R14 roi eye x(256)=%u want %llu", ex2,
          (unsigned long long)want);
    want = ((uint64_t)(ry0 + rh) * 5520ull + 340ull) / 680ull;
    CHECK((uint64_t)ey2 == want, "R14 roi eye y(256)=%u want %llu", ey2,
          (unsigned long long)want);
    CHECK(ex2 > ex && ey2 > ey, "R14 roi eye projection is not monotonic");
    /* The ROI centre maps back onto the mapped P0 centre on the 8280x5520
     * grid within one preview pixel (8 grid px = 1 preview px). */
    z8p_crop_roi_eye_to_full(rx0, ry0, rw, rh, 128, 128, &ex, &ey);
    CHECK((ex > 4140u ? ex - 4140u : 4140u - ex) <= 8u &&
          (ey > 2760u ? ey - 2760u : 2760u - ey) <= 8u,
          "R14 roi centre -> %u,%u want 4140,2760", ex, ey);
    printf("R14 large-bird ROI geometry PASS %u,%u %ux%u 3:2 even "
           "centre=%u,%u\n", rx0, ry0, rw, rh, cx, cy);
}


static int host_legacy_window_hits(const char *path)
{
    FILE *f;
    char *buf;
    long n;
    long i;
    int hits = 0;

    f = fopen(path, "rb");
    if (f == NULL) return -1;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return -1; }
    n = ftell(f);
    if (n < 0) { fclose(f); return -1; }
    rewind(f);
    buf = (char *)malloc((size_t)n + 1u);
    if (buf == NULL) { fclose(f); return -1; }
    if (n > 0 && fread(buf, 1, (size_t)n, f) != (size_t)n) {
        free(buf);
        fclose(f);
        return -1;
    }
    fclose(f);
    for (i = 0; i + 3 < n; i++) {
        char a = buf[i], b = buf[i + 1u], c = buf[i + 2u], d = buf[i + 3u];
        if (a >= 'A' && a <= 'Z') a = (char)(a - 'A' + 'a');
        if (b >= 'A' && b <= 'Z') b = (char)(b - 'A' + 'a');
        if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
        if (d >= 'A' && d <= 'Z') d = (char)(d - 'A' + 'a');
        if (a == '1' && b == '5' && c == 'c' && d == '8') hits++;
    }
    free(buf);
    return hits;
}

static void test_r8_zero_legacy_window(const char *srcdir)
{
    static const char *const files[] = {
        "z8_probe.c", "z8_probe.h", "z8_probe_af.c", "z8_probe_af.h",
        "z8_probe_b2p.c", "z8_probe_b2p.h", "z8_probe_crop.c",
        "z8_probe_crop.h", "z8_probe_l2af.c", "z8_probe_l2af.h",
        "z8_probe_blobs.c", "z8_probe_hooks.S",
        "test_z8_probe_host.c", "test_z8_probe_af.c",
    };
    char path[2048];
    uint32_t i;

    for (i = 0u; i < (uint32_t)(sizeof(files) / sizeof(files[0])); i++) {
        snprintf(path, sizeof(path), "%s/%s", srcdir, files[i]);
        CHECK(host_legacy_window_hits(path) == 0,
              "R8 retired display window still in %s", files[i]);
    }
    printf("R8 zero legacy display-window references PASS %u C/asm sources\n",
           (unsigned)(sizeof(files) / sizeof(files[0])));
}


/* ------------------------------------------------------------------ */
/* Phase R16: 493-point depth-consistency vote + AF-C coasting        */
/* ------------------------------------------------------------------ */
struct r16_vote_rec {
    uint32_t id;
    int32_t key;
};

struct r16_vote_buf {
    uint8_t count;
    uint8_t med;
    uint16_t pad;
    struct r16_vote_rec e[16];
};

static void r16_vote_fill(struct r16_vote_buf *b, uint32_t n,
                          const int32_t *keys, const uint32_t *ids)
{
    uint32_t i;

    memset(b, 0, sizeof(*b));
    b->count = (uint8_t)n;
    b->med = (uint8_t)(n / 2u);
    for (i = 0u; i < n; i++) {
        b->e[i].id = ids[i];
        b->e[i].key = keys[i];
    }
}

/* R19 test helper: the live visual box (40,80) maps to row0=2, col0=1.
 * Fill the nine ctx+0x73930 cells around that point with one depth value
 * and mark their ctx+0x74C72 state valid (< 3), or invalidate all 493. */
static void r19_fill_grid(uint8_t *ctx, int32_t depth, uint32_t valid)
{
    uint32_t i, r, cc;

    for (i = 0u; i < 493u; i++) {
        *(uint16_t *)(void *)(ctx + 0x74C72 + (uint64_t)i * 2u) = 3u;
        *(int32_t *)(void *)(ctx + 0x73930 + (uint64_t)i * 4u) = 0;
    }
    if (valid == 0u) return;
    for (r = 1u; r <= 3u; r++) {
        for (cc = 0u; cc <= 2u; cc++) {
            uint32_t gi = r * 29u + cc;
            *(uint16_t *)(void *)(ctx + 0x74C72 + (uint64_t)gi * 2u) = 0u;
            *(int32_t *)(void *)(ctx + 0x73930 + (uint64_t)gi * 4u) = depth;
        }
    }
}

static void r19_part(uint8_t *rec, uint32_t slot, uint32_t cx, uint32_t cy,
                     uint32_t w, uint32_t h, uint32_t score, uint32_t flag)
{
    uint8_t *d = rec + 0x24u + 0x14u * slot;
    put16le(d + 0x00u, cx);
    put16le(d + 0x02u, cy);
    put16le(d + 0x04u, w);
    put16le(d + 0x06u, h);
    put16le(d + 0x08u, score);
    put16le(d + 0x0Au, flag);
}

static uint32_t r19_get16(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8);
}

static void test_r19_grid_vote(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    static uint8_t ctxbuf[0x76000];
    uint8_t outer[0x100];
    uint8_t *ctx = ctxbuf;
    struct r16_vote_buf buf;
    uint8_t copy[sizeof(buf)];
    int32_t twords[2];
    uint64_t ctxva, outerva;
    uint32_t i, vcx = 0u, vcy = 0u, vgear = 0u, vdb = 0u;
    int32_t r;
    /* Ascending Nikon order.  Test 1: key[0]=100 is the foreground twig and
     * key[1]=20000 is the bird; the 3x3 grid agrees with key[1]. */
    static const int32_t k2[2] = {100, 20000};
    static const uint32_t ids2[2] = {0u, 1u};
    static const int32_t k3[3] = {100, 20000, 40000};
    static const uint32_t ids3[3] = {0u, 1u, 2u};
    static const int32_t kasc[6] = {70, 80, 90, 100, 990, 1000};
    static const uint32_t ids6[6] = {0u, 1u, 2u, 3u, 4u, 5u};

    b2_setup();
    memset(ctxbuf, 0, sizeof(ctxbuf));
    memset(outer, 0, sizeof(outer));
    ctxva = (uint64_t)(uintptr_t)ctx;
    outerva = (uint64_t)(uintptr_t)outer;
    twords[0] = 0;
    twords[1] = 12800;
    *(uint64_t *)(void *)(outer + 0x98) =
        (uint64_t)(uintptr_t)&twords[0];
    *(uint64_t *)(void *)(outer + 0xC0) = ctxva;

    /* Test 6: the lenient visual-box reader accepts cx|cy != 0 even when the
     * deadband word is still zero (before Gear 1/2 engages). */
    c->magic = Z8P_B2P_CTL_MAGIC;
    z8p_r19_reset(c);
    z8p_r19_vis_box(c, 40u, 80u);
    CHECK(z8p_r19_test_vis_read(c, &vcx, &vcy, &vgear, &vdb) == 0,
          "R19 strict vis reader accepted db=0");
    vcx = 0u;
    vcy = 0u;
    CHECK(z8p_r19_test_vis_box_read(c, &vcx, &vcy) == 1 &&
          vcx == 40u && vcy == 80u,
          "R19 vis box read db=0 returned %u/%u", vcx, vcy);

    /* Magic gate. */
    c->magic = 0u;
    r16_vote_fill(&buf, 2u, k2, ids2);
    CHECK(z8p_r19_grid_vote(2u, (const uint8_t *)&buf, 0, ctxva,
                            outerva) == 0,
          "R19 vote magic gate");
    c->magic = Z8P_B2P_CTL_MAGIC;

    /* N <= 1 / NULL are exact Nikon pass-throughs. */
    CHECK(z8p_r19_grid_vote(0u, (const uint8_t *)&buf, 7, ctxva,
                            outerva) == 7, "R19 vote N=0");
    CHECK(z8p_r19_grid_vote(1u, (const uint8_t *)&buf, 0, ctxva,
                            outerva) == 0, "R19 vote N=1");
    CHECK(z8p_r19_grid_vote(2u, NULL, 0, ctxva, outerva) == 0,
          "R19 vote NULL buffer");

    /* T == INT_MAX is a pass-through but still counts N>=2 telemetry. */
    z8p_r19_reset(c);
    z8p_r19_vis_box(c, 40u, 80u);
    twords[1] = 0x7FFFFFFF;
    r16_vote_fill(&buf, 6u, kasc, ids6);
    CHECK(z8p_r19_grid_vote(6u, (const uint8_t *)&buf, 3, ctxva,
                            outerva) == 3, "R19 vote T=INT_MAX");
    CHECK(c->r19.vote.n2_calls == 1u && c->r19.vote.last_spread == 930 &&
          c->r19.vote.shadow_splits == 0u && c->r19.vote.splits == 0u,
          "R19 vote N>=2 telemetry without a valid T");

    /* The disable bit passes the rank through without a split decision. */
    z8p_r19_reset(c);
    z8p_r19_vis_box(c, 40u, 80u);
    twords[1] = 12800;
    c->flags |= Z8P_R19_DISABLE;
    r16_vote_fill(&buf, 2u, k2, ids2);
    CHECK(z8p_r19_grid_vote(2u, (const uint8_t *)&buf, 0, ctxva,
                            outerva) == 0, "R19 vote disable bit");
    CHECK(c->r19.vote.splits == 0u && c->r19.vote.overrides == 0u,
          "R19 disable bit still split");
    c->flags &= ~Z8P_R19_DISABLE;

    /* Test 1 (+ test 5): N==2 split, twig key[0], bird key[1] supported by
     * all nine live 3x3 cells.  Nikon's lower median is m=0, so a return of
     * 1 is a real override; the T_split shadow vote must override too. */
    z8p_r19_reset(c);
    z8p_r19_vis_box(c, 40u, 80u);
    r19_fill_grid(ctx, 20000, 1u);
    r16_vote_fill(&buf, 2u, k2, ids2);
    memcpy(copy, &buf, sizeof(copy));
    r = z8p_r19_grid_vote(2u, (const uint8_t *)&buf, 0, ctxva, outerva);
    CHECK(r == 1, "R19 3x3 bird override returned %d (want 1)", r);
    CHECK(c->r19.vote.splits == 1u && c->r19.vote.overrides == 1u &&
          c->r19.vote.vote_grid_ok == 1u,
          "R19 3x3 counters splits/overrides/grid_ok=%u/%u/%u",
          c->r19.vote.splits, c->r19.vote.overrides,
          c->r19.vote.vote_grid_ok);
    CHECK(c->r19.vote.vote_grid_cells_last ==
          (9u | (2u << 8) | (1u << 16)),
          "R19 grid cells packed=0x%08X",
          c->r19.vote.vote_grid_cells_last);
    CHECK(c->r19.vote.shadow_splits == 1u &&
          c->r19.vote.shadow_overrides == 1u &&
          c->r19.vote.shadow_last_out == 20000,
          "R19 3x3 shadow split/override/out=%u/%u/%d",
          c->r19.vote.shadow_splits, c->r19.vote.shadow_overrides,
          c->r19.vote.shadow_last_out);
    CHECK(c->r19.vote.prev_pos == 20000 && c->r19.vote.prev_valid == 1u &&
          c->r19.vote.last_out == 20000,
          "R19 3x3 live output/prev=%d/%d", c->r19.vote.last_out,
          c->r19.vote.prev_pos);
    CHECK(memcmp(&buf, copy, sizeof(buf)) == 0,
          "R19 vote mutated the caller buffer");

    /* Test 2: reverse polarity.  key[0]=100 is the bird supported by the
     * 3x3 grid; key[1]=20000 is background, so Nikon's m=0 is already the
     * supported key and the vote must return 0 with no override. */
    z8p_r19_reset(c);
    z8p_r19_vis_box(c, 40u, 80u);
    r19_fill_grid(ctx, 100, 1u);
    r16_vote_fill(&buf, 2u, k2, ids2);
    r = z8p_r19_grid_vote(2u, (const uint8_t *)&buf, 0, ctxva, outerva);
    CHECK(r == 0, "R19 reverse polarity returned %d (want 0)", r);
    CHECK(c->r19.vote.overrides == 0u &&
          c->r19.vote.shadow_overrides == 0u,
          "R19 reverse polarity counted overrides %u/%u",
          c->r19.vote.overrides, c->r19.vote.shadow_overrides);

    /* Test 3: temporal continuity tiebreak with g.count == 0.  prev_pos is
     * inside key[1]'s band and outside key[0]'s band, so key[1] wins. */
    z8p_r19_reset(c);
    z8p_r19_vis_box(c, 40u, 80u);
    r19_fill_grid(ctx, 0, 0u);
    r16_vote_fill(&buf, 2u, k2, ids2);
    c->r19.vote.prev_pos = 20000;
    c->r19.vote.prev_valid = 1u;
    r = z8p_r19_grid_vote(2u, (const uint8_t *)&buf, 0, ctxva, outerva);
    CHECK(r == 1, "R19 prev_pos tiebreak returned %d (want 1)", r);
    CHECK(c->r19.vote.overrides == 1u && c->r19.vote.vote_grid_ok == 0u,
          "R19 prev_pos counters overrides/grid_ok=%u/%u",
          c->r19.vote.overrides, c->r19.vote.vote_grid_ok);

    /* Test 4a: no grid support AND no temporal continuity -> exact Nikon
     * lower median, never the foreground twig. */
    z8p_r19_reset(c);
    z8p_r19_vis_box(c, 40u, 80u);
    r19_fill_grid(ctx, 0, 0u);
    r16_vote_fill(&buf, 2u, k2, ids2);
    r = z8p_r19_grid_vote(2u, (const uint8_t *)&buf, 0, ctxva, outerva);
    CHECK(r == 0, "R19 anti-twig fallback returned %d (want 0)", r);
    CHECK(c->r19.vote.overrides == 0u &&
          c->r19.vote.shadow_overrides == 0u,
          "R19 anti-twig fallback counted overrides %u/%u",
          c->r19.vote.overrides, c->r19.vote.shadow_overrides);

    /* Test 4b: exact score+dist tie across three unsupported clusters. */
    z8p_r19_reset(c);
    z8p_r19_vis_box(c, 40u, 80u);
    r19_fill_grid(ctx, 0, 0u);
    r16_vote_fill(&buf, 3u, k3, ids3);
    r = z8p_r19_grid_vote(3u, (const uint8_t *)&buf, 1, ctxva, outerva);
    CHECK(r == 1, "R19 exact-tie fallback returned %d (want 1)", r);
    CHECK(c->r19.vote.overrides == 0u,
          "R19 exact-tie fallback counted an override");

    /* m out of range is clamped to N/2 (T=0 -> live pass-through). */
    z8p_r19_reset(c);
    z8p_r19_vis_box(c, 40u, 80u);
    twords[1] = 0;
    r16_vote_fill(&buf, 6u, kasc, ids6);
    CHECK(z8p_r19_grid_vote(6u, (const uint8_t *)&buf, 99, ctxva,
                            outerva) == 3, "R19 vote M clamp");

    /* Warm-boot reset clears every counter, histogram, grid word and vis. */
    z8p_r19_reset(c);
    CHECK(c->r19.vote.calls == 0u && c->r19.vote.n2_calls == 0u &&
          c->r19.vote.splits == 0u && c->r19.vote.overrides == 0u &&
          c->r19.vote.vote_grid_ok == 0u &&
          c->r19.vote.vote_grid_cells_last == 0u &&
          c->r19.vote.spread_hist[0] == 0u &&
          c->r19.vis.seq == 0u && c->r19.coast.calls == 0u &&
          c->r19.ai.neon_runs == 0u, "R19 warm-boot reset incomplete");
    (void)i;
    printf("R19 grid vote PASS 3x3-bird-override/reverse/temporal/"
           "anti-twig/exact-tie/shadow-T_split/vis-db0/reset\n");
}

/* 04.64.00 Upgrade 2: People center-eye x3 weight and -8 non-center
 * anti-tree-trunk penalty.  A 2-cell center-eye cluster (score 36) MUST beat
 * a 3-cell neighbouring tree-trunk cluster (score 20); Bird (class 2) keeps
 * the exact 04.56.00 28-vs-20 ordering. */
static void test_rel0464_hook7_people_center(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    static uint8_t ctxbuf[0x76000];
    uint8_t outer[0x100];
    uint8_t *ctx = ctxbuf;
    struct r16_vote_buf buf;
    int32_t twords[2];
    uint64_t ctxva, outerva;
    uint32_t i, gi;
    int32_t r;
    static const int32_t keys[2] = {100, 60000};
    static const uint32_t ids[2] = {0u, 1u};

    b2_setup();
    memset(ctxbuf, 0, sizeof(ctxbuf));
    memset(outer, 0, sizeof(outer));
    ctxva = (uint64_t)(uintptr_t)ctx;
    outerva = (uint64_t)(uintptr_t)outer;
    twords[0] = 0;
    twords[1] = 12800;
    *(uint64_t *)(void *)(outer + 0x98) =
        (uint64_t)(uintptr_t)&twords[0];
    *(uint64_t *)(void *)(outer + 0xC0) = ctxva;
    c->magic = Z8P_B2P_CTL_MAGIC;

    for (i = 0u; i < 493u; i++) {
        put16le(ctx + 0x74C72u + 2u * i, 3u);
        put32le(ctx + 0x73930u + 4u * i, 0u);
    }
    /* 3 neighbouring tree-trunk cells at 100; 2 center-eye cells at 60000. */
    {
        static const uint32_t trunk[3] = {30u, 58u, 88u};
        for (i = 0u; i < 3u; i++) {
            gi = trunk[i];
            put16le(ctx + 0x74C72u + 2u * gi, 0u);
            put32le(ctx + 0x73930u + 4u * gi, 100u);
        }
        put16le(ctx + 0x74C72u + 2u * 59u, 0u);
        put32le(ctx + 0x73930u + 4u * 59u, 60000u);
        put16le(ctx + 0x74C72u + 2u * 60u, 0u);
        put32le(ctx + 0x73930u + 4u * 60u, 60000u);
    }
    z8p_r19_reset(c);
    z8p_r20_vis_box(c, 40u, 80u, 1u);
    r16_vote_fill(&buf, 2u, keys, ids);
    r = z8p_r19_grid_vote(2u, (const uint8_t *)&buf, 0, ctxva, outerva);
    CHECK(r == 1, "R0464 People center x3 returned %d (want 1)", r);

    z8p_r19_reset(c);
    z8p_r20_vis_box(c, 40u, 80u, 2u);
    r16_vote_fill(&buf, 2u, keys, ids);
    r = z8p_r19_grid_vote(2u, (const uint8_t *)&buf, 0, ctxva, outerva);
    CHECK(r == 0, "R0464 Bird class2 changed: returned %d (want 0)", r);

    z8p_r19_reset(c);
    z8p_r20_vis_box(c, 40u, 80u, 0u);
    r16_vote_fill(&buf, 2u, keys, ids);
    r = z8p_r19_grid_vote(2u, (const uint8_t *)&buf, 0, ctxva, outerva);
    CHECK(r == 0, "R0464 class0 got People weighting: %d", r);

    /* 04.64.00 Fix #4: People-only half-T lane.  T=12800 -> t_ppl=6400;
     * spread=7900 lies strictly inside (t_ppl, T] so the old code passed
     * through to Nikon.  The exact center cell votes 8000 and overrides. */
    {
        static const int32_t kh[2] = {100, 8000};
        uint8_t *ws;
        uint32_t split0, over0;

        memset(z8p_test_dma + Z8P_PPL_WS_OFF, 0, Z8P_PPL_WS_BYTES);
        z8p_ppl_init();
        ws = z8p_ppl_ws();
        split0 = *(uint32_t *)(void *)(ws + Z8P_PPL_H_C_H7SPLIT);
        over0 = *(uint32_t *)(void *)(ws + Z8P_PPL_H_C_H7OVER);

        for (i = 0u; i < 493u; i++) {
            put16le(ctx + 0x74C72u + 2u * i, 3u);
            put32le(ctx + 0x73930u + 4u * i, 0u);
        }
        {
            static const uint32_t trunk[3] = {30u, 58u, 88u};
            for (i = 0u; i < 3u; i++) {
                gi = trunk[i];
                put16le(ctx + 0x74C72u + 2u * gi, 0u);
                put32le(ctx + 0x73930u + 4u * gi, 100u);
            }
        }
        put16le(ctx + 0x74C72u + 2u * 59u, 0u);
        put32le(ctx + 0x73930u + 4u * 59u, 8000u);
        z8p_r19_reset(c);
        z8p_r20_vis_box(c, 40u, 80u, 1u);
        r16_vote_fill(&buf, 2u, kh, ids);
        r = z8p_r19_grid_vote(2u, (const uint8_t *)&buf, 0, ctxva, outerva);
        CHECK(r == 1, "R0464 People half-T lane returned %d (want 1)", r);
        CHECK(*(uint32_t *)(void *)(ws + Z8P_PPL_H_C_H7SPLIT) == split0 + 1u &&
              *(uint32_t *)(void *)(ws + Z8P_PPL_H_C_H7OVER) == over0 + 1u,
              "R0464 half-T counters split/over=%u/%u",
              *(uint32_t *)(void *)(ws + Z8P_PPL_H_C_H7SPLIT) - split0,
              *(uint32_t *)(void *)(ws + Z8P_PPL_H_C_H7OVER) - over0);

        /* Bird keeps the stock T gate: the same 7900 spread passes through. */
        z8p_r19_reset(c);
        z8p_r20_vis_box(c, 40u, 80u, 2u);
        r16_vote_fill(&buf, 2u, kh, ids);
        r = z8p_r19_grid_vote(2u, (const uint8_t *)&buf, 0, ctxva, outerva);
        CHECK(r == 0, "R0464 Bird got the half-T lane: %d", r);
        CHECK(*(uint32_t *)(void *)(ws + Z8P_PPL_H_C_H7SPLIT) == split0 + 1u,
              "R0464 Bird incremented the People half-T counter");
    }

    printf("R0464 Hook7 People center PASS x3=1, Bird/class0=0\n");
}

/* Phase R19 Fix #2: Nikon 0x40E0DBE8 sorts ASCENDING (proven at stock
 * 0x40E0DC5C: `cmp w17,w18; b.le`).  This test feeds a true ascending record
 * and proves a non-zero spread, the live + shadow splits, and a multi-bin
 * empirical histogram. */
static void test_r19_ascending_vote(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    static uint8_t ctxbuf[0x76000];
    uint8_t outer[0x100];
    uint8_t *ctx = ctxbuf;
    struct r16_vote_buf buf;
    int32_t twords[2];
    uint64_t ctxva, outerva;
    uint32_t i, bin, nonzero_bins = 0u;
    int32_t r;
    /* Ascending (the exact Nikon order), 70 <= 80 <= ... <= 1000. */
    static const int32_t keys6[6] = {70, 80, 90, 100, 990, 1000};
    static const uint32_t ids6[6] = {10u, 11u, 0u, 1u, 2u, 3u};
    static const int32_t keys0[6] = {1000, 1000, 1000, 1000, 1000, 1000};
    static const int32_t t_sweep[7] = {8000, 4000, 2000, 1000, 600, 300, 100};

    b2_setup();
    memset(ctxbuf, 0, sizeof(ctxbuf));
    memset(outer, 0, sizeof(outer));
    ctxva = (uint64_t)(uintptr_t)ctx;
    outerva = (uint64_t)(uintptr_t)outer;

    /* Live grid: target cell 0; ids 0 and 1 are inside its 3x3 window. */
    *(int32_t *)(void *)(ctx + 0x73930) = 0;
    for (i = 0u; i < 493u; i++) {
        *(uint16_t *)(void *)(ctx + 0x74C72 + (uint64_t)i * 2u) = 3u;
    }
    *(uint16_t *)(void *)(ctx + 0x74C72 + 0u) = 0u;
    *(uint16_t *)(void *)(ctx + 0x74C72 + 2u) = 1u;
    *(uint16_t *)(void *)(ctx + 0x74C72 + 58u) = 2u;
    *(uint16_t *)(void *)(ctx + 0x74C72 + 60u) = 0u;
    twords[0] = 0;
    twords[1] = 50;
    *(uint64_t *)(void *)(outer + 0x98) = (uint64_t)(uintptr_t)&twords[0];
    *(uint64_t *)(void *)(outer + 0xC0) = ctxva;

    z8p_r19_reset(c);
    /* Nikon's lower-median rank for N=6 is 3; prev_pos 100 makes the live
     * cluster [70..100] return rank 3 (key 100), so M=2 is an override. */
    c->r19.vote.prev_pos = 100;
    c->r19.vote.prev_valid = 1u;
    r16_vote_fill(&buf, 6u, keys6, ids6);
    r = z8p_r19_grid_vote(6u, (const uint8_t *)&buf, 2, ctxva, outerva);
    CHECK(r == 3, "R19 ascending vote returned %d (want 3)", r);
    CHECK(c->r19.vote.n2_calls == 1u && c->r19.vote.splits == 1u &&
          c->r19.vote.overrides == 1u && c->r19.vote.last_out == 100,
          "R19 ascending live split counters calls/splits/overrides/out="
          "%u/%u/%u/%d", c->r19.vote.n2_calls, c->r19.vote.splits,
          c->r19.vote.overrides, c->r19.vote.last_out);
    CHECK(c->r19.vote.last_spread == 930 && c->r19.vote.max_spread == 930 &&
          c->r19.vote.n2_sum == 930u,
          "R19 ascending spread last/max/sum=%d/%d/%u",
          c->r19.vote.last_spread, c->r19.vote.max_spread,
          c->r19.vote.n2_sum);
    CHECK(c->r19.vote.spread_hist[7] == 1u,
          "R19 ascending spread hist7=%u", c->r19.vote.spread_hist[7]);
    CHECK(c->r19.vote.shadow_splits == 1u &&
          c->r19.vote.shadow_overrides == 1u &&
          c->r19.vote.shadow_last_out == 100,
          "R19 ascending shadow splits/overrides/out=%u/%u/%d",
          c->r19.vote.shadow_splits, c->r19.vote.shadow_overrides,
          c->r19.vote.shadow_last_out);

    /* Sweep T so the same 930 spread lands in bins 1..7, then feed an
     * all-equal ascending record for bin 0. */
    for (i = 0u; i < 7u; i++) {
        twords[1] = t_sweep[i];
        r16_vote_fill(&buf, 6u, keys6, ids6);
        (void)z8p_r19_grid_vote(6u, (const uint8_t *)&buf, 2, ctxva, outerva);
    }
    r16_vote_fill(&buf, 6u, keys0, ids6);
    twords[1] = 100;
    (void)z8p_r19_grid_vote(6u, (const uint8_t *)&buf, 2, ctxva, outerva);

    for (bin = 0u; bin < 8u; bin++) {
        if (c->r19.vote.spread_hist[bin] != 0u) nonzero_bins++;
    }
    CHECK(nonzero_bins == 8u, "R19 ascending histogram bins=%u (want 8)",
          nonzero_bins);
    CHECK(c->r19.vote.spread_hist[0] == 1u &&
          c->r19.vote.spread_hist[7] == 2u,
          "R19 ascending hist0/hist7=%u/%u",
          c->r19.vote.spread_hist[0], c->r19.vote.spread_hist[7]);
    CHECK(c->r19.vote.n2_calls == 9u && c->r19.vote.last_spread == 0 &&
          c->r19.vote.n2_sum == 7440u,
          "R19 ascending N>=2/spread-sum=%u/%u", c->r19.vote.n2_calls,
          c->r19.vote.n2_sum);
    CHECK(c->r19.vote.splits >= 4u && c->r19.vote.shadow_splits >= 4u,
          "R19 ascending live/shadow splits=%u/%u",
          c->r19.vote.splits, c->r19.vote.shadow_splits);
    printf("R19 ascending vote PASS spread=930 bins=8/8 live_splits=%u "
           "shadow_splits=%u n2=%u\n", c->r19.vote.splits,
           c->r19.vote.shadow_splits, c->r19.vote.n2_calls);
}

static void test_r19_err_coast(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    uint8_t g[0x80];
    uint64_t gva;
    int32_t r;

    b2_setup();
    z8p_r19_reset(c);
    memset(g, 0, sizeof(g));
    gva = (uint64_t)(uintptr_t)g;
    put32le(g + 0x5C, 0x8000u);            /* raw band -> T=0x1000 */

    z8p_r19_vis_box(c, 500u, 300u);
    z8p_r19_vis_gear_db(c, 56u, 100u);

    c->magic = 0u;
    CHECK(z8p_r19_err_coast(10, gva) == 10, "R19 coast magic gate");
    c->magic = Z8P_B2P_CTL_MAGIC;

    /* First frame seeds prev_err with Nikon's raw error. */
    CHECK(z8p_r19_err_coast(1000, gva) == 1000, "R19 coast first frame");
    CHECK(c->r19.coast.calls == 1u && c->r19.coast.prev_err == 1000 &&
          c->r19.coast.prev_valid == 1u && c->r19.coast.run == 0u &&
          c->r19.coast.min_err == 1000 && c->r19.coast.max_err == 1000 &&
          c->r19.coast.last_raw == 1000 && c->r19.coast.last_out == 1000,
          "R19 coast seed state");
    CHECK(c->r19.coast.last_t == 0x1000, "R19 coast T=%d want 0x1000",
          c->r19.coast.last_t);

    /* Stationary visual box + a > 2T jump: hold prev_err for two frames. */
    r = z8p_r19_err_coast(1000 + 0x3001, gva);
    CHECK(r == 1000 && c->r19.coast.holds == 1u && c->r19.coast.run == 1u,
          "R19 coast hold #1 r=%d holds=%u run=%u", r, c->r19.coast.holds,
          c->r19.coast.run);
    r = z8p_r19_err_coast(1000 + 0x3002, gva);
    CHECK(r == 1000 && c->r19.coast.holds == 2u && c->r19.coast.run == 2u,
          "R19 coast hold #2 r=%d holds=%u run=%u", r, c->r19.coast.holds,
          c->r19.coast.run);
    /* Third consecutive jump exceeds the 2-frame budget: trust Nikon. */
    r = z8p_r19_err_coast(1000 + 0x3003, gva);
    CHECK(r == 1000 + 0x3003 && c->r19.coast.releases == 1u &&
          c->r19.coast.run == 0u && c->r19.coast.prev_err == r,
          "R19 coast release r=%d releases=%u run=%u", r,
          c->r19.coast.releases, c->r19.coast.run);
    CHECK(c->r19.coast.min_err == 1000 && c->r19.coast.max_err == 1000 + 0x3003,
          "R19 coast min/max tracking");

    /* Moving subject box (|dcx| + |dcy| >= 8): never coast. */
    z8p_r19_vis_box(c, 508u, 300u);
    {
        int32_t base = c->r19.coast.prev_err;
        uint32_t holds = c->r19.coast.holds;
        r = z8p_r19_err_coast(base + 0x3001, gva);
        CHECK(r == base + 0x3001 && c->r19.coast.holds == holds,
              "R19 coast moving-box pass-through");
    }

    /* Visual seqlock unavailable: fail safe to pass-through. */
    c->r19.vis.seq = 1u;
    {
        int32_t base = c->r19.coast.prev_err;
        uint32_t holds = c->r19.coast.holds;
        r = z8p_r19_err_coast(base + 0x3001, gva);
        CHECK(r == base + 0x3001 && c->r19.coast.holds == holds,
              "R19 coast vis-unavailable pass-through");
        c->r19.vis.seq = 2u;   /* restore an even (stable) sequence */
    }

    /* raw_T <= 0 -> 0x640; tiny -> 0x200; huge -> 0x3200. */
    put32le(g + 0x5C, 0u);
    (void)z8p_r19_err_coast(4000, gva);
    CHECK(c->r19.coast.last_t == 0x640, "R19 coast T=0 -> %d",
          c->r19.coast.last_t);
    put32le(g + 0x5C, 1u);
    (void)z8p_r19_err_coast(4000, gva);
    CHECK(c->r19.coast.last_t == 0x200, "R19 coast T clamp low -> %d",
          c->r19.coast.last_t);
    put32le(g + 0x5C, 0x20000u);
    (void)z8p_r19_err_coast(4000, gva);
    CHECK(c->r19.coast.last_t == 0x3200, "R19 coast T clamp high -> %d",
          c->r19.coast.last_t);

    /* G outside both DDR apertures: T=0x640 fallback, still pass-through. */
    r = z8p_r19_err_coast(5000, 0ull);
    CHECK(r == 5000 && c->r19.coast.last_t == 0x640,
          "R19 coast bad G defaults");

    /* Disable bit: hold logic is bypassed. */
    c->flags |= Z8P_R19_DISABLE;
    {
        int32_t base = c->r19.coast.prev_err;
        r = z8p_r19_err_coast(base + 0x3001, gva);
        CHECK(r == base + 0x3001, "R19 coast disable bit");
    }
    c->flags &= ~Z8P_R19_DISABLE;

    /* 04.64.00 Fix #4: People class 1 never freezes two frames. */
    z8p_r19_reset(c);
    z8p_r20_vis_box(c, 500u, 300u, 1u);
    z8p_r19_vis_gear_db(c, 56u, 100u);
    put32le(g + 0x5C, 0x8000u);
    (void)z8p_r19_err_coast(1000, gva);
    {
        uint32_t holds = c->r19.coast.holds;
        r = z8p_r19_err_coast(1000 + 0x3001, gva);
        CHECK(r == 1000 + 0x3001 && c->r19.coast.holds == holds,
              "R0464 People coast froze a frame r=%d holds=%u", r,
              c->r19.coast.holds);
    }
    /* Bird class 2 still takes the identical two-frame hold. */
    z8p_r19_reset(c);
    z8p_r20_vis_box(c, 500u, 300u, 2u);
    z8p_r19_vis_gear_db(c, 56u, 100u);
    (void)z8p_r19_err_coast(1000, gva);
    r = z8p_r19_err_coast(1000 + 0x3001, gva);
    CHECK(r == 1000 && c->r19.coast.holds == 1u,
          "R0464 Bird coast regression r=%d holds=%u", r,
          c->r19.coast.holds);

    printf("R19 coast PASS seed/hold/release/moving/vis-miss/T-shift-clamp/"
           "bad-G/disable calls=%u holds=%u releases=%u\n",
           c->r19.coast.calls, c->r19.coast.holds, c->r19.coast.releases);
}

static void test_r19_animal_apply(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    uint8_t r[0x710];
    uint16_t p0cx, p0cy, p0w, p0h;
    uint32_t score, src, seq;
    uint32_t i;

    b2_setup();
    z8p_r19_reset(c);
    memset(r, 0, sizeof(r));
    put32le(r + 0x00u, 1u);                 /* mode 1 */
    put32le(r + 0x04u, 77u);                /* result seq */
    put32le(r + 0x08u, 0x00010101u);        /* header */
    put32le(r + 0x10u + 0x10u, 2u);         /* type 2 */
    put32le(r + 0x10u + 0x14u, 2u);         /* class 2 */
    put32le(r + 0x10u + 0x18u, 1u);         /* valid */
    r19_part(r + 0x10u, 0u, 1000u, 1000u, 200u, 200u, 900u, 0u);
    r19_part(r + 0x10u, 4u, 1100u, 1000u, 80u, 80u, 900u, 0u);

    /* Activation: P4 eye wins, P0 remains the crop anchor. */
    CHECK(z8p_r19_animal_is_active(r, &p0cx, &p0cy, &p0w, &p0h,
                                   &score, &src, &seq) == 1 &&
          p0cx == 1000u && p0cy == 1000u && p0w == 200u && p0h == 200u &&
          score == 900u && src == Z8P_AF_SRC_P4 && seq == 77u,
          "R19 animal P4 activation");
    r19_part(r + 0x10u, 4u, 1100u, 1000u, 0u, 0u, 900u, 0u);
    CHECK(z8p_r19_animal_is_active(r, &p0cx, &p0cy, &p0w, &p0h,
                                   &score, &src, &seq) == 1 &&
          src == Z8P_AF_SRC_P0, "R19 animal P0 fallback");
    r19_part(r + 0x10u, 4u, 1100u, 1000u, 80u, 80u, 100u, 0u);
    CHECK(z8p_r19_animal_is_active(r, NULL, NULL, NULL, NULL,
                                   NULL, &src, NULL) == 1 &&
          src == Z8P_AF_SRC_P0, "R19 animal P4 low-score rejected");
    r19_part(r + 0x10u, 4u, 1100u, 1000u, 80u, 80u, 900u, 1u);
    CHECK(z8p_r19_animal_is_active(r, NULL, NULL, NULL, NULL,
                                   NULL, &src, NULL) == 1 &&
          src == Z8P_AF_SRC_P0, "R19 animal P4 flag!=0 rejected");
    r19_part(r + 0x10u, 4u, 1100u, 1000u, 80u, 80u, 900u, 0u);

    /* Mode 0 (Human) immunity: zero activation and zero writeback. */
    put32le(r + 0x00u, 0u);
    CHECK(z8p_r19_animal_is_active(r, NULL, NULL, NULL, NULL,
                                   NULL, NULL, NULL) == 0,
          "R19 animal mode0 rejected");
    CHECK(z8p_r19_animal_try_apply(c, r, 1000u) == 0, "R19 animal mode0 write");
    put32le(r + 0x00u, 1u);
    /* Class 1 / type 7 are never Animal records. */
    put32le(r + 0x10u + 0x14u, 1u);
    CHECK(z8p_r19_animal_is_active(r, NULL, NULL, NULL, NULL,
                                   NULL, NULL, NULL) == 0,
          "R19 animal class1 rejected");
    put32le(r + 0x10u + 0x14u, 2u);
    put32le(r + 0x10u + 0x10u, 7u);
    CHECK(z8p_r19_animal_is_active(r, NULL, NULL, NULL, NULL,
                                   NULL, NULL, NULL) == 0,
          "R19 animal type7 rejected");
    put32le(r + 0x10u + 0x10u, 2u);

    /* P4 writeback with a fresh, matching ff record. */
    c->af.ff.seq = 2u;
    c->af.ff.valid = 1u;
    c->af.ff.animal = 1u;
    c->af.ff.src_slot = Z8P_AF_SRC_P4;
    c->af.ff.head_w = 200u;
    c->af.ff.head_h = 200u;
    c->af.ff.dx_eye = 30;
    c->af.ff.dy_eye = 20;
    c->af.ff.cv = 1000u;
    CHECK(z8p_r19_animal_try_apply(c, r, 1000u) == 1, "R19 animal P4 write");
    CHECK(r19_get16(r + 0x10u + 0x74u) == 1030u && r19_get16(r + 0x10u + 0x76u) == 1020u &&
          r19_get16(r + 0x10u + 0x24u) == 1000u && r19_get16(r + 0x10u + 0x26u) == 1000u,
          "R19 animal P4 target %u,%u P0 %u,%u",
          r19_get16(r + 0x10u + 0x74u), r19_get16(r + 0x10u + 0x76u),
          r19_get16(r + 0x10u + 0x24u), r19_get16(r + 0x10u + 0x26u));
    CHECK(r19_get16(r + 0x10u + 0x78u) == 80u && r19_get16(r + 0x10u + 0x7Au) == 80u &&
          r19_get16(r + 0x10u + 0x7Cu) == 900u && r19_get16(r + 0x10u + 0x7Eu) == 0u &&
          r19_get16(r + 0x10u + 0x28u) == 200u && r19_get16(r + 0x10u + 0x2Cu) == 900u,
          "R19 animal P4 write touched w/h/score/flag");
    CHECK(c->r19.ai.animal_write_p4 == 1u, "R19 animal p4 counter");

    /* P0 writeback: src P0 and the P4 descriptor untouched. */
    put32le(r + 0x00u, 1u);
    r19_part(r + 0x10u, 4u, 1100u, 1000u, 0u, 0u, 0u, 1u);
    c->af.ff.src_slot = Z8P_AF_SRC_P0;
    c->af.ff.dx_eye = 40;
    c->af.ff.dy_eye = -10;
    c->af.ff.cv = 1000u;
    CHECK(z8p_r19_animal_try_apply(c, r, 1000u) == 1, "R19 animal P0 write");
    CHECK(r19_get16(r + 0x10u + 0x24u) == 1040u && r19_get16(r + 0x10u + 0x26u) == 990u &&
          r19_get16(r + 0x10u + 0x74u) == 1100u,
          "R19 animal P0 target");
    CHECK(c->r19.ai.animal_write_p0 == 1u, "R19 animal p0 counter");

    /* Source transition and stale record are safe pass-throughs. */
    c->af.ff.src_slot = Z8P_AF_SRC_P4;
    CHECK(z8p_r19_animal_try_apply(c, r, 1000u) == 0,
          "R19 animal source transition");
    r19_part(r + 0x10u, 4u, 1100u, 1000u, 80u, 80u, 900u, 0u);
    c->af.ff.src_slot = Z8P_AF_SRC_P4;
    c->af.ff.cv = 0u;
    CHECK(z8p_r19_animal_try_apply(c, r, 1000000000u) == 0,
          "R19 animal stale ff");

    /* 45% P4 shift bound: dx=200 on an 80 px eye is rejected. */
    c->af.ff.cv = 1000u;
    c->af.ff.dx_eye = 200;
    c->af.ff.dy_eye = 0;
    CHECK(z8p_r19_animal_try_apply(c, r, 1000u) == 0,
          "R19 animal P4 shift bound");

    /* Non-Animal ff (bird) is never applied by the Animal path. */
    c->af.ff.animal = 0u;
    c->af.ff.dx_eye = 50;
    CHECK(z8p_r19_animal_try_apply(c, r, 1000u) == 0,
          "R19 animal bird-ff immunity");

    /* The Bird writeback never consumes an Animal ff record. */
    c->af.ff.animal = 1u;
    c->af.ff.src_slot = Z8P_AF_SRC_P3;
    CHECK(z8p_af_try_apply(c, r) == 0, "R19 bird ff animal immunity");

    for (i = 1u; i < 4u; i++) {
        const uint8_t *rec = r + 0x10u + (uint64_t)i * 0x100u;
        CHECK(r19_get16(rec + 0x24u) == 0u && r19_get16(rec + 0x28u) == 0u &&
              r19_get16(rec + 0x74u) == 0u && r19_get16(rec + 0x78u) == 0u,
              "R19 animal touched non-primary record %u", i);
    }
    printf("R19 animal PASS activation P4/P0, mode0/class immunity, "
           "P4/P0 writeback, shift/stale/source gates\n");
}


/* ------------------------------------------------------------------ */
/* 04.64.00 NP2K pure read-only probe: schema, copies, timing, gates   */
/* ------------------------------------------------------------------ */
static void np2k_put64(uint8_t *p, uint64_t v)
{
    put32le(p, (uint32_t)v);
    put32le(p + 4u, (uint32_t)(v >> 32));
}

static void np2k_put16(uint8_t *p, uint16_t v)
{
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8);
}

static uint32_t np2k_get16(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8);
}

static uint32_t np2k_get32(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static void np2k_fill_box12(uint8_t *p, uint32_t idx, uint32_t cls)
{
    np2k_put16(p + 0u, (uint16_t)(10u + idx));
    np2k_put16(p + 2u, (uint16_t)(20u + idx));
    np2k_put16(p + 4u, (uint16_t)(30u + idx));
    np2k_put16(p + 6u, (uint16_t)(40u + idx));
    np2k_put16(p + 8u, (uint16_t)(800u + idx));
    np2k_put16(p + 10u, (uint16_t)cls);
}

static void np2k_setup_v2(void)
{
    uint8_t *x = g_np2k_ctx;
    uint8_t *a = g_np2k_arena;
    uint8_t *s;
    uint32_t i;

    memset(g_np2k_ctx, 0, sizeof(g_np2k_ctx));
    memset(g_np2k_stream, 0, sizeof(g_np2k_stream));
    memset(g_np2k_arena, 0, sizeof(g_np2k_arena));
    memset(g_np2k_block, 0, sizeof(g_np2k_block));
    memset(g_np2k_frame, 0, sizeof(g_np2k_frame));
    memset(g_np2k_ctx2, 0, sizeof(g_np2k_ctx2));
    memset(g_np2k_d, 0, sizeof(g_np2k_d));
    memset(g_np2k_pd, 0, sizeof(g_np2k_pd));
    memset(g_np2k_grid, 0, sizeof(g_np2k_grid));
    memset(g_np2k_pself, 0, sizeof(g_np2k_pself));
    g_np2k_map_calls = 0u;
    g_np2k_bad_va = 0u;

    /* Real Z8 cached-DDR np2k_ptr0 observed in C 4.65 Z8BRNP2K.BIN. */
    np2k_put64(x + 0x000u, 0x0E19421800ull);
    /* 0xA03BD25D0 + 5576 (DSP session booted) and +0x1D50 (pending 0x1D). */
    g_np2k_frame[Z8P_NP2K_BOOT_FLAG_OFF] = 1u;
    g_np2k_frame[Z8P_NP2K_PEND_1D_OFF] = 0u;

    /* H1 @ 0x40FEBA20: ctx+0x58 -> frame, *(frame+0x9E0) -> cfg, cfg+0x2C94 -> mode. */
    np2k_put64(g_np2k_ctx2 + 0x58u, NP2K_ARENA_VA_T);
    np2k_put64(a + 0x9E0u, NP2K_ARENA_VA_T + 0x1000u);
    put32le(a + 0x1000u + 0x2C94u, 5u); /* Bird mode */
    put32le(g_np2k_ctx2 + 0x28u, 0x721u); /* stock Bird: IPU 744 (0x20), no NP2K */

    /* H2/H3 NeuPro-S (w2==1) output descriptors and 12-byte ELF3 box arrays. */
    put32le(x + Z8P_NP2K_IS_NP2K_1F_OFF, 1u);
    put32le(x + Z8P_NP2K_IS_NP2K_20_OFF, 1u);
    np2k_put64(x + Z8P_NP2K_OUT_1F_OFF, NP2K_ARENA_VA_T + 0xA00u);
    np2k_put64(x + Z8P_NP2K_OUT_20_OFF, NP2K_ARENA_VA_T + 0xC00u);
    np2k_put16(a + 0xA00u, 0u);
    np2k_put64(a + 0xA08u, NP2K_ARENA_VA_T + 0xB00u);
    np2k_put16(a + 0xC00u, 0u);
    np2k_put64(a + 0xC08u, NP2K_ARENA_VA_T + 0xD00u);
    for (i = 0u; i < 16u; i++) {
        np2k_fill_box12(a + 0xB00u + 12u * i, i, 9u);
        np2k_fill_box12(a + 0xD00u + 12u * i, i, 7u);
    }
    /* Read-only stock IPU threshold tables (+0x598 / +0x760). */
    for (i = 0u; i < Z8P_NP2K_THR1F_COUNT; i++)
        np2k_put16(x + Z8P_NP2K_THR_1F_OFF + 2u * i, (uint16_t)(801u + i));
    for (i = 0u; i < Z8P_NP2K_THR20_COUNT; i++)
        np2k_put16(x + Z8P_NP2K_THR_20_OFF + 2u * i, (uint16_t)(900u + i));
    /* Active 384x256 stream slot 2. */
    s = g_np2k_stream + 2u * 0x1A0u + 0x120u;
    np2k_put16(s + 0x36u, 384u);
    np2k_put16(s + 0x38u, 256u);
}

/* 04.68: build a private ctx -> frame -> cfg chain inside one aperture. */
static void np2k_chain_in(uint8_t *buf, uint64_t base, uint32_t mode,
                          uint32_t mask)
{
    memset(buf, 0, 0x8000u);
    np2k_put64(buf + 0x0058u, base + 0x1000ull);          /* ctx+0x58 */
    np2k_put64(buf + 0x1000u + 0x09E0u, base + 0x3000ull);/* frame+0x9E0 */
    put32le(buf + 0x3000u + 0x2C94u, mode);               /* cfg+0x2C94 */
    put32le(buf + 0x0028u, mask);                         /* ctx+0x28 */
}

static void test_rel0468_cal_apertures(void)
{
    z8p_control_t *c = z8p_get_control();
    z8p_np2k_dual_t *d = &c->np2k_dual;
    uint8_t *x = g_np2k_ctx;
    uint8_t *a = g_np2k_arena;
    uint64_t bases[3] = { NP2K_LOW_VA_T, NP2K_PRI_VA_T, NP2K_HIGH_VA_T };
    uint64_t ptrs[3] = { 0x50000000ull, 0x900000000ull, 0xE19421800ull };
    uint8_t *bufs[3] = { g_np2k_low, g_np2k_pri, g_np2k_high };
    uint32_t i, m0;

    memset(z8p_test_control, 0, 16384u);
    memset(z8p_test_dma, 0, sizeof(z8p_test_dma));
    c->cntfrq = 1000000000ull;
    np2k_setup_v2();
    c->r16.lv_on = 1u;

    /* ---------------- H1 accepts ALL THREE real-Z8 RAM apertures ------- */
    for (i = 0u; i < 3u; i++) {
        np2k_chain_in(bufs[i], bases[i], 2u, 0x703u);
        np2k_put64(x + 0x000u, ptrs[i]);
        memset(d, 0, sizeof(*d));
        z8p_h1_safe_launch(bases[i], NP2K_FRAME_VA_T);
        CHECK(d->h1_hits == 1u && d->h1_fail_mask == 0u &&
              d->h1_launch_1f == 1u && d->h1_launch_20 == 0u &&
              d->h1_last_ctx == bases[i] &&
              d->h1_last_frame == bases[i] + 0x1000ull &&
              d->h1_last_cfg == bases[i] + 0x3000ull &&
              d->np2k_ptr0 == ptrs[i] &&
              d->np2k_0x1d_loaded == 1u &&
              d->stream_w == 384u && d->stream_h == 256u &&
              *(uint32_t *)(void *)(bufs[i] + 0x28u) == 0x713u,
              "H1 aperture %u ctx=0x%llx mask=0x%x fail=0x%x",
              i, (unsigned long long)bases[i],
              *(uint32_t *)(void *)(bufs[i] + 0x28u), d->h1_fail_mask);
    }

    /* ---------------- H1 rejects MMIO with exact fail bits ------------- */
    np2k_chain_in(g_np2k_low, NP2K_LOW_VA_T, 2u, 0x703u);
    np2k_put64(x + 0x000u, 0x50000000ull);
    m0 = *(uint32_t *)(void *)(g_np2k_low + 0x28u);
    memset(d, 0, sizeof(*d));
    z8p_h1_safe_launch(0x10000000ull, NP2K_FRAME_VA_T);
    CHECK(d->h1_fail_mask == Z8P_NP2K_H1_FAIL_CTX &&
          d->h1_last_ctx == 0x10000000ull &&
          d->h1_hits == 1u,
          "H1 MMIO ctx fail=0x%x last=0x%llx", d->h1_fail_mask,
          (unsigned long long)d->h1_last_ctx);
    memset(d, 0, sizeof(*d));
    z8p_h1_safe_launch(0xB8000000ull, NP2K_FRAME_VA_T);
    CHECK(d->h1_fail_mask == Z8P_NP2K_H1_FAIL_CTX &&
          d->h1_last_ctx == 0xB8000000ull,
          "H1 MMIO 0xB8000000 ctx fail=0x%x", d->h1_fail_mask);

    memset(d, 0, sizeof(*d));
    z8p_h1_safe_launch(NP2K_LOW_VA_T, 0xB8000000ull);
    CHECK(d->h1_fail_mask == Z8P_NP2K_H1_FAIL_X21 &&
          d->h1_last_ctx == NP2K_LOW_VA_T,
          "H1 MMIO x21 fail=0x%x", d->h1_fail_mask);

    memset(d, 0, sizeof(*d));
    np2k_put64(g_np2k_low + 0x0058u, 0x10000000ull);
    z8p_h1_safe_launch(NP2K_LOW_VA_T, NP2K_FRAME_VA_T);
    CHECK(d->h1_fail_mask == Z8P_NP2K_H1_FAIL_FRAME &&
          d->h1_last_frame == 0x10000000ull &&
          d->h1_last_ctx == NP2K_LOW_VA_T,
          "H1 MMIO frame fail=0x%x frame=0x%llx", d->h1_fail_mask,
          (unsigned long long)d->h1_last_frame);

    memset(d, 0, sizeof(*d));
    np2k_chain_in(g_np2k_low, NP2K_LOW_VA_T, 2u, 0x703u);
    np2k_put64(g_np2k_low + 0x1000u + 0x09E0u, 0xB8000000ull);
    z8p_h1_safe_launch(NP2K_LOW_VA_T, NP2K_FRAME_VA_T);
    CHECK(d->h1_fail_mask == Z8P_NP2K_H1_FAIL_CFG &&
          d->h1_last_cfg == 0xB8000000ull &&
          d->h1_last_frame == NP2K_LOW_VA_T + 0x1000ull,
          "H1 MMIO cfg fail=0x%x cfg=0x%llx", d->h1_fail_mask,
          (unsigned long long)d->h1_last_cfg);

    memset(d, 0, sizeof(*d));
    np2k_chain_in(g_np2k_high, NP2K_HIGH_VA_T, 5u, 0x721u);
    c->r16.lv_on = 0u;
    z8p_h1_safe_launch(NP2K_HIGH_VA_T, NP2K_FRAME_VA_T);
    CHECK(d->h1_fail_mask == Z8P_NP2K_H1_FAIL_LV_OFF &&
          *(uint32_t *)(void *)(g_np2k_high + 0x28u) == 0x721u,
          "H1 LV-off fail=0x%x", d->h1_fail_mask);
    c->r16.lv_on = 1u;

    memset(d, 0, sizeof(*d));
    np2k_put64(x + 0x000u, 0x10000000ull);
    z8p_h1_safe_launch(NP2K_HIGH_VA_T, NP2K_FRAME_VA_T);
    CHECK(d->h1_fail_mask == Z8P_NP2K_H1_FAIL_PTR0_BAD &&
          d->h1_last_ctx == NP2K_HIGH_VA_T &&
          *(uint32_t *)(void *)(g_np2k_high + 0x28u) == 0x721u,
          "H1 bad ptr0 fail=0x%x", d->h1_fail_mask);
    /* The three accepted ptr0 apertures (0xE19421800 was the live C 4.66
     * value) plus the low-RAM one are all reflected verbatim. */
    CHECK(d->np2k_ptr0 == 0x10000000ull, "H1 ptr0 snapshot=0x%llx",
          (unsigned long long)d->np2k_ptr0);
    (void)m0;

    /* ---------------- H2 diagnostics: cadence, hist, peak, latch ------ */
    np2k_setup_v2();
    c->r16.lv_on = 1u;
    memset(d, 0, sizeof(*d));
    z8p_test_cv = 1000u;
    np2k_put16(a + 0xA00u, 6u);
    for (i = 0u; i < 6u; i++) np2k_fill_box12(a + 0xB00u + 12u * i, i, i);
    z8p_h2_people_capture(0ull);
    CHECK(d->last_1f_count == 6u && d->min_dt_1f_all == 0u &&
          d->cls_hits_1f[0] == 1u && d->cls_hits_1f[5] == 1u &&
          d->cls_hits_1f[6] == 0u && d->cls_hits_1f[9] == 0u &&
          d->peak_score_1f == 805u,
          "H2 first frame count=%u hist=%u/%u/%u peak=%u",
          d->last_1f_count, d->cls_hits_1f[0], d->cls_hits_1f[5],
          d->cls_hits_1f[6], d->peak_score_1f);

    z8p_test_cv += 20000u;
    np2k_put16(a + 0xA00u, 0u);
    z8p_h2_people_capture(0ull);
    CHECK(d->min_dt_1f_all == 20000u && d->last_1f_count == 6u,
          "H2 all-frame cadence empty dt=%u cnt=%u", d->min_dt_1f_all,
          d->last_1f_count);

    z8p_test_cv += 10000u;
    np2k_put16(a + 0xA00u, 1u);
    np2k_fill_box12(a + 0xB00u, 9u, 9u);
    z8p_h2_people_capture(0ull);
    CHECK(d->last_1f_count == 6u &&
          np2k_get16(d->last_1f_boxes[0] + 0u) == 10u &&
          *(uint32_t *)(void *)(d->last_1f_boxes[0] + 8u) == 0u &&
          d->cls_hits_1f[9] == 1u && d->peak_score_1f == 809u &&
          d->min_dt_1f_all == 10000u,
          "H2 richest latch cnt=%u box0x=%u cls0=%u hist9=%u peak=%u dt=%u",
          d->last_1f_count, np2k_get16(d->last_1f_boxes[0] + 0u),
          *(uint32_t *)(void *)(d->last_1f_boxes[0] + 8u),
          d->cls_hits_1f[9], d->peak_score_1f, d->min_dt_1f_all);

    d->cls_hits_1f[9] = 255u;
    z8p_test_cv += 10000u;
    np2k_put16(a + 0xA00u, 1u);
    z8p_h2_people_capture(0ull);
    CHECK(d->cls_hits_1f[9] == 255u && d->last_1f_count == 6u,
          "H2 histogram saturation=%u", d->cls_hits_1f[9]);

    z8p_test_cv += 10000u;
    np2k_put16(a + 0xA00u, 6u);
    for (i = 0u; i < 6u; i++) {
        np2k_fill_box12(a + 0xB00u + 12u * i, 100u + i, i);
    }
    z8p_h2_people_capture(0ull);
    CHECK(d->last_1f_count == 6u &&
          np2k_get16(d->last_1f_boxes[0] + 0u) == 110u,
          "H2 equal-count refresh cnt=%u box0x=%u", d->last_1f_count,
          np2k_get16(d->last_1f_boxes[0] + 0u));

    /* ---------------- H3 diagnostics --------------------------------- */
    memset(d, 0, sizeof(*d));
    z8p_test_cv = 1000u;
    np2k_put16(a + 0xC00u, 5u);
    for (i = 0u; i < 5u; i++) np2k_fill_box12(a + 0xD00u + 12u * i, i, i);
    z8p_h3_bird_capture(0ull);
    CHECK(d->last_20_count == 5u && d->min_dt_20_all == 0u &&
          d->cls_hits_20[0] == 1u && d->cls_hits_20[4] == 1u &&
          d->cls_hits_20[5] == 0u && d->cls_hits_20[7] == 0u &&
          d->peak_score_20 == 804u,
          "H3 first frame count=%u hist=%u/%u peak=%u",
          d->last_20_count, d->cls_hits_20[0], d->cls_hits_20[4],
          d->peak_score_20);

    z8p_test_cv += 25000u;
    np2k_put16(a + 0xC00u, 0u);
    z8p_h3_bird_capture(0ull);
    CHECK(d->min_dt_20_all == 25000u && d->last_20_count == 5u,
          "H3 all-frame cadence empty dt=%u cnt=%u", d->min_dt_20_all,
          d->last_20_count);

    z8p_test_cv += 10000u;
    np2k_put16(a + 0xC00u, 1u);
    np2k_fill_box12(a + 0xD00u, 7u, 7u);
    z8p_h3_bird_capture(0ull);
    CHECK(d->last_20_count == 5u &&
          np2k_get16(d->last_20_boxes[0] + 0u) == 10u &&
          d->cls_hits_20[7] == 1u && d->peak_score_20 == 807u &&
          d->min_dt_20_all == 10000u,
          "H3 richest latch cnt=%u box0x=%u hist7=%u peak=%u dt=%u",
          d->last_20_count, np2k_get16(d->last_20_boxes[0] + 0u),
          d->cls_hits_20[7], d->peak_score_20, d->min_dt_20_all);
    d->cls_hits_20[7] = 255u;
    z8p_test_cv += 10000u;
    np2k_put16(a + 0xC00u, 1u);
    z8p_h3_bird_capture(0ull);
    CHECK(d->cls_hits_20[7] == 255u && d->last_20_count == 5u,
          "H3 histogram saturation=%u", d->cls_hits_20[7]);

    printf("R0468 cal PASS H1 3 RAM apertures + exact MMIO fail bits, "
           "H2/H3 all-frame cadence + class histograms + peak scores + "
           "richest-frame latch\n");
}

static void test_rel0468_cal_hooks(void)
{
    z8p_control_t *c = z8p_get_control();
    z8p_np2k_dual_t *d = &c->np2k_dual;
    uint8_t *x = g_np2k_ctx;
    uint8_t *a = g_np2k_arena;
    uint8_t *img = z8p_test_dma + Z8P_NP2K_IMAGE_OFF;
    z8p_np2k_file_t *vf = (z8p_np2k_file_t *)(void *)img;
    z8p_np2k_state_t *st = (z8p_np2k_state_t *)(void *)(z8p_test_dma + Z8P_NP2K_STATE_OFF);
    char path[1200];
    FILE *fh;
    uint8_t file[Z8P_NP2K_FILE_BYTES];
    uint32_t i, calls0;

    memset(z8p_test_control, 0, 16384u);
    memset(z8p_test_dma, 0, sizeof(z8p_test_dma));
    c->cntfrq = 1000000000ull;
    np2k_setup_v2();

    /* ---------------- H2: IPU 740/744 (is_np2k==0) MUST be untouched -- */
    put32le(x + Z8P_NP2K_IS_NP2K_1F_OFF, 0u);
    np2k_put16(a + 0xA00u, 5u);
    z8p_h2_people_capture(0ull);
    CHECK(d->h2_hits == 0u && np2k_get16(a + 0xA00u) == 5u,
          "H2 touched IPU 740/744 (w2==0) hits=%u cnt=%u",
          d->h2_hits, np2k_get16(a + 0xA00u));

    /* ---------------- H2: ELF3 0x1F capture + UI suppression ---------- */
    put32le(x + Z8P_NP2K_IS_NP2K_1F_OFF, 1u);
    np2k_put16(a + 0xA00u, 3u);
    z8p_h2_people_capture(0ull);
    CHECK(d->h2_hits == 1u && d->last_1f_count == 3u &&
          d->h2_nonzero_hits == 1u, "H2 hits/count/nz=%u/%u/%u",
          d->h2_hits, d->last_1f_count, d->h2_nonzero_hits);
    CHECK(np2k_get16(a + 0xA00u) == 0u,
          "H2 did not zero the ELF3 0x1F UI count");
    CHECK(np2k_get16(d->last_1f_boxes[0] + 0u) == 10u &&
          np2k_get16(d->last_1f_boxes[2] + 0u) == 12u &&
          *(uint32_t *)(void *)(d->last_1f_boxes[0] + 8u) == 9u &&
          *(uint32_t *)(void *)(d->last_1f_boxes[0] + 12u) == 800u,
          "H2 12B->16B box unpack");
    CHECK(d->max_1f_seen == 3u && d->last_1f_cv_lo != 0u && d->min_dt_1f == 0u,
          "H2 max/cv/min");

    /* Empty frame (n==0) MUST NOT erase latched last_1f_boxes! */
    np2k_put16(a + 0xA00u, 0u);
    z8p_h2_people_capture(0ull);
    CHECK(d->h2_hits == 2u && d->last_1f_count == 3u &&
          np2k_get16(d->last_1f_boxes[0] + 0u) == 10u,
          "H2 empty frame wiped latched boxes cnt=%u", d->last_1f_count);

    /* Clamp 99 -> 16. */
    np2k_put16(a + 0xA00u, 99u);
    z8p_test_cv += 1000u;
    z8p_h2_people_capture(0ull);
    CHECK(d->last_1f_count == 16u && d->max_1f_seen == 16u &&
          np2k_get16(a + 0xA00u) == 0u, "H2 clamp 16");
    CHECK(d->min_dt_1f == 1000u, "H2 min_dt=%u", d->min_dt_1f);

    /* Invalid descriptor: rejected before any dereference. */
    np2k_put64(x + Z8P_NP2K_OUT_1F_OFF, 0x1FC00000ull);
    g_np2k_bad_va = 0u;
    z8p_h2_people_capture(0ull);
    CHECK(d->h2_hits == 4u && g_np2k_bad_va == 0u,
          "H2 bad desc not rejected badva=0x%llx",
          (unsigned long long)g_np2k_bad_va);

    /* ---------------- H3: IPU 750/770 (is_np2k==0) MUST be untouched -- */
    np2k_put64(x + Z8P_NP2K_OUT_1F_OFF, NP2K_ARENA_VA_T + 0xA00u);
    put32le(x + Z8P_NP2K_IS_NP2K_20_OFF, 0u);
    np2k_put16(a + 0xC00u, 6u);
    z8p_h3_bird_capture(0ull);
    CHECK(d->h3_hits == 0u && np2k_get16(a + 0xC00u) == 6u,
          "H3 touched IPU 750/770 (w2==0)");

    /* ---------------- H3: ELF3 0x20 capture + UI suppression ---------- */
    put32le(x + Z8P_NP2K_IS_NP2K_20_OFF, 1u);
    np2k_put16(a + 0xC00u, 4u);
    z8p_h3_bird_capture(0ull);
    CHECK(d->h3_hits == 1u && d->last_20_count == 4u &&
          d->h3_nonzero_hits == 1u, "H3 hits/count/nz=%u/%u/%u",
          d->h3_hits, d->last_20_count, d->h3_nonzero_hits);
    CHECK(np2k_get16(a + 0xC00u) == 0u,
          "H3 did not zero the ELF3 0x20 UI count");
    CHECK(np2k_get16(d->last_20_boxes[1] + 0u) == 11u &&
          *(uint32_t *)(void *)(d->last_20_boxes[1] + 8u) == 7u &&
          *(uint32_t *)(void *)(d->last_20_boxes[1] + 12u) == 801u,
          "H3 12B->16B box unpack");

    /* NULL descriptor (0) rejected cleanly. */
    np2k_put64(x + Z8P_NP2K_OUT_20_OFF, 0ull);
    z8p_h3_bird_capture(0ull);
    CHECK(d->h3_hits == 2u, "H3 NULL desc hit counter");

    /* ---------------- H1 @ 0x40FEBA20: native bitmask injection ------- */
    np2k_put64(x + Z8P_NP2K_OUT_20_OFF, NP2K_ARENA_VA_T + 0xC00u);
    memset(d, 0, sizeof(*d));
    c->r16.lv_on = 1u;
    /* Bird mode (mode==5, stock mask 0x721 = IPU 744) -> ORs 0x04 (NP2K 0x20). */
    z8p_h1_safe_launch(NP2K_CTX2_VA_T, NP2K_FRAME_VA_T);
    CHECK(d->h1_hits == 1u && d->mode_2c94 == 5u &&
          d->h1_launch_20 == 1u && d->h1_launch_1f == 0u &&
          *(uint32_t *)(void *)(g_np2k_ctx2 + 0x28u) == 0x725u &&
          d->np2k_0x1d_loaded == 1u && d->np2k_ptr0 == 0x0E19421800ull &&
          d->stream_w == 384u && d->stream_h == 256u,
          "H1 Bird inject mask=0x%x l20=%u loaded=%u ptr0=0x%llx",
          *(uint32_t *)(void *)(g_np2k_ctx2 + 0x28u), d->h1_launch_20,
          d->np2k_0x1d_loaded, (unsigned long long)d->np2k_ptr0);
    /* Stock IPU thresholds (+0x598/+0x760) MUST NOT be overwritten! */
    CHECK(np2k_get16(x + Z8P_NP2K_THR_1F_OFF) == 801u &&
          np2k_get16(x + Z8P_NP2K_THR_20_OFF) == 900u,
          "H1 corrupted stock IPU thresholds!");

    /* People mode (mode==2, stock mask 0x703 = IPU 700) -> ORs 0x10 (NP2K 0x1F). */
    put32le(a + 0x1000u + 0x2C94u, 2u);
    put32le(g_np2k_ctx2 + 0x28u, 0x703u);
    z8p_h1_safe_launch(NP2K_CTX2_VA_T, NP2K_FRAME_VA_T);
    CHECK(d->mode_2c94 == 2u && d->h1_launch_1f == 1u &&
          *(uint32_t *)(void *)(g_np2k_ctx2 + 0x28u) == 0x713u,
          "H1 People inject mask=0x%x l1f=%u",
          *(uint32_t *)(void *)(g_np2k_ctx2 + 0x28u), d->h1_launch_1f);

    /* Slot-collision guard: mode==2 with 0x20 active or mode==5 with 0x08 active -> untouched! */
    put32le(g_np2k_ctx2 + 0x28u, 0x721u);
    z8p_h1_safe_launch(NP2K_CTX2_VA_T, NP2K_FRAME_VA_T);
    CHECK(*(uint32_t *)(void *)(g_np2k_ctx2 + 0x28u) == 0x721u &&
          d->h1_launch_1f == 1u, "H1 People slot-collision guard failed");
    put32le(a + 0x1000u + 0x2C94u, 5u);
    put32le(g_np2k_ctx2 + 0x28u, 0x709u);
    z8p_h1_safe_launch(NP2K_CTX2_VA_T, NP2K_FRAME_VA_T);
    CHECK(*(uint32_t *)(void *)(g_np2k_ctx2 + 0x28u) == 0x709u &&
          d->h1_launch_20 == 1u, "H1 Bird slot-collision guard failed");

    /* Auto mode (mode==1): stock already set 0x10 -> untouched; missing -> injects. */
    put32le(a + 0x1000u + 0x2C94u, 1u);
    put32le(g_np2k_ctx2 + 0x28u, 0x713u);
    z8p_h1_safe_launch(NP2K_CTX2_VA_T, NP2K_FRAME_VA_T);
    CHECK(*(uint32_t *)(void *)(g_np2k_ctx2 + 0x28u) == 0x713u &&
          d->h1_launch_1f == 1u && d->h1_launch_20 == 1u,
          "H1 Auto double-inject when stock already set 0x10");

    /* LV off -> mask untouched. */
    c->r16.lv_on = 0u;
    put32le(a + 0x1000u + 0x2C94u, 2u);
    put32le(g_np2k_ctx2 + 0x28u, 0x703u);
    z8p_h1_safe_launch(NP2K_CTX2_VA_T, NP2K_FRAME_VA_T);
    CHECK(*(uint32_t *)(void *)(g_np2k_ctx2 + 0x28u) == 0x703u,
          "H1 injected while LV off");

    /* Invalid np2k_ptr0 -> mask untouched. */
    c->r16.lv_on = 1u;
    np2k_put64(x + 0x000u, 0x1FC00000ull);
    z8p_h1_safe_launch(NP2K_CTX2_VA_T, NP2K_FRAME_VA_T);
    CHECK(*(uint32_t *)(void *)(g_np2k_ctx2 + 0x28u) == 0x703u,
          "H1 injected with invalid np2k_ptr0");

    /* ---------------- v2 file builder + writer policy ----------------- */
    np2k_setup_v2();
    memset(d, 0, sizeof(*d));
    c->r16.lv_on = 1u;
    d->np2k_ptr0 = 0x0E19421800ull;
    d->mode_2c94 = 2u;
    d->mode_seen_mask = (1u << 2) | (1u << 5);
    d->ctx_mask = 0x713u;
    d->init_flag_1d50 = 0u;
    d->np2k_0x1d_loaded = 1u;
    d->stream_w = 384u;
    d->stream_h = 256u;
    d->h1_hits = 40u;
    d->h1_cmd1d_calls = 1u;
    d->h2_hits = 5u;
    d->h2_nonzero_hits = 3u;
    d->h3_hits = 6u;
    d->h3_nonzero_hits = 4u;
    d->min_dt_1f = 33333u;
    d->min_dt_20 = 40000u;
    d->last_1f_count = 3u;
    d->last_20_count = 2u;
    d->last_1f_cv_lo = 0x11223344u;
    d->last_20_cv_lo = 0x55667788u;
    d->max_1f_seen = 16u;
    d->max_20_seen = 9u;
    d->desc_1f = NP2K_ARENA_VA_T + 0xA00u;
    d->desc_20 = NP2K_ARENA_VA_T + 0xC00u;
    for (i = 0u; i < 3u; i++) {
        np2k_put16(d->last_1f_boxes[i] + 0u, (uint16_t)(10u + i));
        put32le(d->last_1f_boxes[i] + 8u, 9u);
        put32le(d->last_1f_boxes[i] + 12u, 800u + i);
    }
    for (i = 0u; i < 2u; i++) {
        np2k_put16(d->last_20_boxes[i] + 0u, (uint16_t)(50u + i));
        put32le(d->last_20_boxes[i] + 8u, 7u);
        put32le(d->last_20_boxes[i] + 12u, 900u + i);
    }

    memset(z8p_test_dma, 0, sizeof(z8p_test_dma));
    CHECK(z8p_np2k_build(img, (uint8_t *)(void *)st) == Z8P_NP2K_FILE_BYTES,
          "v2 build size");
    CHECK(memcmp(img, "NP2K", 4u) == 0 && vf->version == 2u &&
          vf->hdr_bytes == 0x40u && vf->total_bytes == 2048u,
          "v2 identity version=%u hdr=0x%x total=%u", vf->version,
          vf->hdr_bytes, vf->total_bytes);
    CHECK(vf->crc32 == z8p_crc32(img, 0x7FCu), "v2 CRC32");
    CHECK((vf->flags & 0x3FFu) == 0x3FFu, "v2 flags=0x%x", vf->flags);
    CHECK(vf->h1_hits == 40u && vf->h2_hits == 5u && vf->h3_hits == 6u &&
          vf->h2_nonzero_hits == 3u && vf->h3_nonzero_hits == 4u &&
          vf->min_dt_1f == 33333u && vf->min_dt_20 == 40000u,
          "v2 counters");
    CHECK(vf->mode_2c94 == 2u && vf->mode_seen_mask == ((1u << 2) | (1u << 5)) &&
          vf->ctx_mask == 0x713u && vf->np2k_0x1d_loaded == 1u &&
          vf->stream_w == 384u && vf->stream_h == 256u &&
          vf->np2k_ptr0 == 0x0E19421800ull,
          "v2 telemetry");
    CHECK(vf->ani_count == 3u && vf->veh_count == 2u &&
          memcmp(vf->ani_boxes[0], d->last_1f_boxes[0], 16u) == 0 &&
          memcmp(vf->veh_boxes[1], d->last_20_boxes[1], 16u) == 0,
          "v2 dual boxes");
    CHECK(vf->thr_1f[0] == 801u && vf->thr_1f[9] == 810u &&
          vf->thr_20[0] == 900u && vf->thr_20[7] == 907u,
          "v2 RO threshold copies");
    img[0x100] ^= 0x5Au;
    CHECK(z8p_crc32(img, 0x7FCu) != vf->crc32, "v2 CRC does not detect damage");
    img[0x100] ^= 0x5Au;

    /* Writer policy: first live write, same-mode silence, mode change, 5 s
     * refresh, and the hard 4-write cap. */
    memset(z8p_test_dma, 0, sizeof(z8p_test_dma));
    calls0 = g_card_fs_calls;
    z8p_test_cv = 1000000000ull;
    z8p_np2k_poll(c);
    CHECK(st->writes == 1u && g_card_fs_calls > calls0,
          "v2 first write writes=%u calls=%u", st->writes, g_card_fs_calls);
    snprintf(path, sizeof(path), "%s/Z8BRNP2K.BIN", g_outdir);
    fh = fopen(path, "rb");
    CHECK(fh != NULL, "v2 file missing: %s", path);
    if (fh != NULL) {
        CHECK(fread(file, 1, sizeof(file), fh) == sizeof(file) &&
              fgetc(fh) == EOF, "v2 file is not 2048 B");
        fclose(fh);
    } else {
        memset(file, 0, sizeof(file));
    }
    CHECK(memcmp(file, "NP2K", 4u) == 0 &&
          *(uint32_t *)(void *)(file + 0x7FC) == z8p_crc32(file, 0x7FCu),
          "v2 file CRC32");
    calls0 = g_card_fs_calls;
    z8p_test_cv += 1000ull;
    z8p_np2k_poll(c);
    CHECK(st->writes == 1u && g_card_fs_calls == calls0,
          "v2 same-mode early rewrite");
    c->np2k_dual.mode_2c94 = 5u;
    z8p_np2k_poll(c);
    CHECK(st->writes == 2u && g_card_fs_calls > calls0, "v2 mode-change write");
    z8p_test_cv += 6000000000ull;
    z8p_np2k_poll(c);
    CHECK(st->writes == 3u, "v2 5s refresh writes=%u", st->writes);
    while (st->writes < Z8P_NP2K_MAX_WRITES) {
        z8p_test_cv += 6000000000ull;
        z8p_np2k_poll(c);
    }
    CHECK(st->writes == Z8P_NP2K_MAX_WRITES &&
          Z8P_NP2K_MAX_WRITES == 30u,
          "v2 reached 30-write cap writes=%u max=%u",
          st->writes, (unsigned)Z8P_NP2K_MAX_WRITES);
    z8p_test_cv += 6000000000ull;
    z8p_np2k_poll(c);
    CHECK(st->writes == Z8P_NP2K_MAX_WRITES,
          "v2 exceeded 30-write cap writes=%u", st->writes);

    /* No live data: the poll stays silent. */
    memset(d, 0, sizeof(*d));
    memset(z8p_test_dma, 0, sizeof(z8p_test_dma));
    calls0 = g_card_fs_calls;
    z8p_np2k_poll(c);
    CHECK(st->writes == 0u && g_card_fs_calls == calls0,
          "v2 wrote without live data");

    printf("R0468 cal PASS H1@0x40FEBA20 native-mask, H2/H3 ELF3-only 12B->16B "
           "capture + IPU-untouched + UI-zero + non-empty latch, Z8BRNP2K.BIN v2 CRC32\n");
    g_card_fs_calls = 0u;
}

/* ------------------------------------------------------------------ */
/* 04.68 direct dual-skeleton AF fusion                                */
/* ------------------------------------------------------------------ */
typedef struct np2k_tbox {
    uint16_t x, y, w, h, score, cls;
} np2k_tbox_t;

static void np2k_put_box12(uint8_t *p, const np2k_tbox_t *b)
{
    np2k_put16(p + 0u, b->x);
    np2k_put16(p + 2u, b->y);
    np2k_put16(p + 4u, b->w);
    np2k_put16(p + 6u, b->h);
    np2k_put16(p + 8u, b->score);
    np2k_put16(p + 10u, b->cls);
}

static void np2k_h2_boxes(const np2k_tbox_t *b, uint32_t n)
{
    uint8_t *a = g_np2k_arena;
    uint32_t i;
    for (i = 0u; i < n; i++) np2k_put_box12(a + 0xB00u + 12u * i, &b[i]);
    np2k_put16(a + 0xA00u, (uint16_t)n);
    z8p_h2_people_capture(0ull);
}

static void np2k_h3_boxes(const np2k_tbox_t *b, uint32_t n)
{
    uint8_t *a = g_np2k_arena;
    uint32_t i;
    for (i = 0u; i < n; i++) np2k_put_box12(a + 0xD00u + 12u * i, &b[i]);
    np2k_put16(a + 0xC00u, (uint16_t)n);
    z8p_h3_bird_capture(0ull);
}

static void np2k_part(uint8_t *rec, uint32_t slot, uint32_t cx, uint32_t cy,
                      uint32_t w, uint32_t h, uint32_t score, uint32_t flag)
{
    uint8_t *d = rec + 0x24u + 0x14u * slot;
    np2k_put16(d + 0x00u, (uint16_t)cx);
    np2k_put16(d + 0x02u, (uint16_t)cy);
    np2k_put16(d + 0x04u, (uint16_t)w);
    np2k_put16(d + 0x06u, (uint16_t)h);
    np2k_put16(d + 0x08u, (uint16_t)score);
    np2k_put16(d + 0x0Au, (uint16_t)flag);
}

static uint8_t *np2k_new_result(uint32_t off, uint32_t mode, uint32_t seq)
{
    uint8_t *r = b2_ddr(off);
    memset(r, 0, 0x710u);
    put32le(r + 0x00u, mode);
    put32le(r + 0x04u, seq);
    put32le(r + 0x08u, 0x00010101u);
    return r;
}

static void np2k_people_rec(uint8_t *r, uint32_t score)
{
    uint8_t *rec = r + 0x10u;
    put32le(rec + 0x10u, 2u);
    put32le(rec + 0x14u, 1u);
    put32le(rec + 0x18u, 1u);
    put32le(rec + 0x1Cu, score);
}

static void test_rel0468_np2k_fusion(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    z8p_np2k_live_t *live;
    z8p_np2k_fuse_stats_t *fs;
    uint8_t *r, *rec;
    uint32_t i, seq;
    np2k_tbox_t eye, head;
    char path[1200];
    FILE *fh;
    uint8_t fbuf[Z8P_NP2K_FILE_BYTES];

    memset(z8p_test_control, 0, 16384u);
    memset(z8p_test_dma, 0, sizeof(z8p_test_dma));
    b2_setup();
    np2k_setup_v2();
    c->cntfrq = 1000000000ull;
    c->r16.lv_on = 1u;
    z8p_test_cv = 1000000000ull;

    /* ---- exact 384x256 -> 8256x5504 mapping ------------------------- */
    CHECK(z8p_np2k_map_x(0u) == 0u && z8p_np2k_map_y(0u) == 0u,
          "map origin");
    CHECK(z8p_np2k_map_x(192u) == 4128u && z8p_np2k_map_y(128u) == 2752u,
          "map centre %u,%u", z8p_np2k_map_x(192u), z8p_np2k_map_y(128u));
    CHECK(z8p_np2k_map_x(383u) == 8235u && z8p_np2k_map_y(255u) == 5483u,
          "map corner %u,%u", z8p_np2k_map_x(383u), z8p_np2k_map_y(255u));

    /* ---- warm-boot reset clears dual, live and the state magic ------ */
    memset(&c->np2k_dual, 0xA5, sizeof(c->np2k_dual));
    live = z8p_np2k_live();
    memset(live, 0x5A, sizeof(*live));
    ((z8p_np2k_state_t *)(void *)(z8p_test_dma + Z8P_NP2K_STATE_OFF))->magic =
        Z8P_NP2K_STATE_MAGIC;
    ((z8p_np2k_state_t *)(void *)(z8p_test_dma + Z8P_NP2K_STATE_OFF))->writes = 4u;
    z8p_np2k_reset(c);
    CHECK(c->np2k_dual.h1_hits == 0u && c->np2k_dual.writes == 0u,
          "reset dual state");
    CHECK(live->magic == 0u && live->seq_1f == 0u && live->fuse.ppl_calls == 0u,
          "reset live state magic=0x%x", live->magic);
    CHECK(((z8p_np2k_state_t *)(void *)(z8p_test_dma +
           Z8P_NP2K_STATE_OFF))->magic == 0u, "reset state magic");
    z8p_np2k_poll(c);
    CHECK(((z8p_np2k_state_t *)(void *)(z8p_test_dma +
           Z8P_NP2K_STATE_OFF))->writes == 0u,
          "reset warm boot writes=%u",
          ((z8p_np2k_state_t *)(void *)(z8p_test_dma +
           Z8P_NP2K_STATE_OFF))->writes);

    /* ---- People Case 1: P0 head + uncorroborated eye --------------- */
    seq = 100u;
    r = np2k_new_result(0x100000u, 0u, seq);
    rec = r + 0x10u;
    np2k_people_rec(r, 900u);
    np2k_part(rec, 0u, 4128u, 2752u, 400u, 400u, 900u, 0u);
    eye.x = 192u; eye.y = 128u; eye.w = 10u; eye.h = 8u;
    eye.score = 400u; eye.cls = 0u; /* uncorroborated P0 eye needs >= 380 */
    np2k_h2_boxes(&eye, 1u);
    CHECK(live->n_1f == 1u && live->seq_1f == 2u &&
          live->cv_1f == z8p_test_cv,
          "H2 live publish n=%u seq=%u cv=%llu", live->n_1f, live->seq_1f,
          (unsigned long long)live->cv_1f);
    CHECK(z8p_np2k_people_fuse(c, r) == 1, "People P0 eye synthesis");
    CHECK(np2k_get16(rec + 0x74u) == 4128u &&
          np2k_get16(rec + 0x76u) == 2752u &&
          np2k_get16(rec + 0x78u) == ((400u * 43u) >> 8) &&
          np2k_get16(rec + 0x7Au) == ((400u * 43u) >> 8) &&
          np2k_get16(rec + 0x7Cu) == 900u &&
          np2k_get16(rec + 0x7Eu) == 0u,
          "People P4 %u,%u w=%u score=%u flag=%u",
          np2k_get16(rec + 0x74u), np2k_get16(rec + 0x76u),
          np2k_get16(rec + 0x78u), np2k_get16(rec + 0x7Cu),
          np2k_get16(rec + 0x7Eu));
    CHECK(live->fuse.ppl_synth_p4 == 1u &&
          live->fuse.ppl_last_eye_xy == (4128u | (2752u << 16)),
          "People synth telemetry %u 0x%x", live->fuse.ppl_synth_p4,
          live->fuse.ppl_last_eye_xy);
    /* Same-frame Hook #7 publish. */
    z8p_b2_vis_any(r);
    {
        uint32_t px, py;
        z8p_r20_map_preview(4128u, 2752u, &px, &py);
        CHECK(c->r19.vis.cx == px && c->r19.vis.cy == py &&
              c->r19.vis.vis_class == 1u,
              "People vis %u,%u cls=%u want %u,%u", c->r19.vis.cx,
              c->r19.vis.cy, c->r19.vis.vis_class, px, py);
    }

    /* ---- native-eye yield: P4 then P3 ------------------------------ */
    r = np2k_new_result(0x100000u, 0u, ++seq);
    rec = r + 0x10u;
    np2k_people_rec(r, 900u);
    np2k_part(rec, 0u, 4128u, 2752u, 400u, 400u, 900u, 0u);
    np2k_part(rec, 4u, 4200u, 2800u, 30u, 30u, 800u, 0u);
    np2k_h2_boxes(&eye, 1u);
    CHECK(z8p_np2k_people_fuse(c, r) == 0 &&
          live->fuse.ppl_yield_native == 1u,
          "People P4 native yield");
    np2k_part(rec, 4u, 0u, 0u, 0u, 0u, 0u, 0u);
    np2k_part(rec, 3u, 4200u, 2800u, 30u, 30u, 800u, 0u);
    /* 04.74: P3-only is NOT a native eye; it must synthesize P4 and must
     * never shrink the already-valid P3 head box. */
    CHECK(z8p_np2k_people_fuse(c, r) == 1 &&
          live->fuse.ppl_yield_native == 1u &&
          live->fuse.ppl_synth_p4 >= 1u &&
          np2k_get16(rec + 0x74u) == 4128u &&
          np2k_get16(rec + 0x76u) == 2752u &&
          np2k_get16(rec + 0x60u) == 4200u &&
          np2k_get16(rec + 0x62u) == 2800u &&
          np2k_get16(rec + 0x64u) == 30u,
          "People P3-only synth P4=%u,%u P3=%u,%u,%u",
          np2k_get16(rec + 0x74u), np2k_get16(rec + 0x76u),
          np2k_get16(rec + 0x60u), np2k_get16(rec + 0x62u),
          np2k_get16(rec + 0x64u));

    /* ---- monitor-edge/low-score rejection ------------------------- */
    r = np2k_new_result(0x100000u, 0u, ++seq);
    rec = r + 0x10u;
    np2k_people_rec(r, 900u);
    np2k_part(rec, 0u, 4128u, 2752u, 400u, 400u, 900u, 0u);
    eye.x = 10u; eye.y = 10u; eye.score = 500u;
    np2k_h2_boxes(&eye, 1u);
    CHECK(z8p_np2k_people_fuse(c, r) == 0, "People out-of-ROI rejected");
    eye.x = 192u; eye.y = 128u; eye.score = 240u;
    np2k_h2_boxes(&eye, 1u);
    CHECK(z8p_np2k_people_fuse(c, r) == 0, "People low-score rejected");

    /* ---- P1 torso-only instant eye -------------------------------- */
    r = np2k_new_result(0x100000u, 0u, ++seq);
    rec = r + 0x10u;
    np2k_people_rec(r, 800u);
    np2k_part(rec, 0u, 0u, 0u, 0u, 0u, 0u, 1u);
    np2k_part(rec, 1u, 4128u, 2752u, 800u, 1200u, 800u, 0u);
    eye.x = 192u; eye.y = 128u; eye.score = 380u;
    {
        np2k_tbox_t bb[2];
        bb[0] = eye;
        bb[1].x = 192u; bb[1].y = 150u; bb[1].w = 20u; bb[1].h = 20u;
        bb[1].score = 300u; bb[1].cls = 7u; /* shoulder below the eye */
        np2k_h2_boxes(bb, 2u);
    }
    CHECK(z8p_np2k_people_fuse(c, r) == 1, "People P1 torso eye");
    CHECK(np2k_get16(rec + 0x74u) == 4128u &&
          np2k_get16(rec + 0x78u) == 100u,
          "People P1 eye w=%u", np2k_get16(rec + 0x78u));

    /* ---- P1 body-only head_box promotion -------------------------- */
    r = np2k_new_result(0x100000u, 0u, ++seq);
    rec = r + 0x10u;
    np2k_people_rec(r, 800u);
    np2k_part(rec, 0u, 0u, 0u, 0u, 0u, 0u, 1u);
    np2k_part(rec, 1u, 4128u, 2752u, 800u, 1200u, 800u, 0u);
    head.x = 192u; head.y = 128u; head.w = 20u; head.h = 20u;
    head.score = 500u; head.cls = 3u;
    np2k_h2_boxes(&head, 1u);
    CHECK(z8p_np2k_people_fuse(c, r) == 1 &&
          live->fuse.ppl_head_promote == 1u, "People head promote");
    CHECK(np2k_get16(rec + 0x24u) == 4128u &&
          np2k_get16(rec + 0x26u) == 2752u &&
          np2k_get16(rec + 0x28u) == 430u &&
          np2k_get16(rec + 0x2Cu) == 500u &&
          np2k_get16(rec + 0x2Eu) == 0u,
          "People P0 head %u,%u %ux%u sc=%u fl=%u",
          np2k_get16(rec + 0x24u), np2k_get16(rec + 0x26u),
          np2k_get16(rec + 0x28u), np2k_get16(rec + 0x2Au),
          np2k_get16(rec + 0x2Cu), np2k_get16(rec + 0x2Eu));

    /* Re-seed an active prototype for the drop bridge. */
    r = np2k_new_result(0x100000u, 0u, ++seq);
    rec = r + 0x10u;
    np2k_people_rec(r, 900u);
    np2k_part(rec, 0u, 4128u, 2752u, 400u, 400u, 900u, 0u);
    eye.x = 192u; eye.y = 128u; eye.score = 380u;
    np2k_h2_boxes(&eye, 1u);
    CHECK(z8p_np2k_people_fuse(c, r) == 1, "People bridge prototype");
    /* 04.77: a real drop is > 28 ms after the last live Case 1 frame. */
    z8p_test_cv += 30000000ull; /* +30 ms @ 1 GHz */

    /* ---- Case 2: 20 fps idle-bg drop bridge, capped at 30 --------- */
    for (i = 0u; i < 30u; i++) {
        r = np2k_new_result(0x100000u, 0u, 200u + i);
        rec = r + 0x10u;
        put32le(rec + 0x10u, 7u);
        put32le(rec + 0x14u, 6u);
        put32le(rec + 0x18u, 0u);
        eye.x = 192u; eye.y = 128u; eye.score = 450u; eye.cls = 0u;
        head.x = 192u; head.y = 128u; head.w = 20u; head.h = 20u;
        head.score = 400u; head.cls = 3u;
        {
            np2k_tbox_t bb[2];
            bb[0] = eye; bb[1] = head;
            z8p_test_cv += 1000000ull;
            np2k_h2_boxes(bb, 2u);
        }
        CHECK(z8p_np2k_people_fuse(c, r) == 1, "People bridge %u", i);
        CHECK(np2k_get16(r + 0x10u + 0x74u) == 4128u &&
              np2k_get16(r + 0x10u + 0x76u) == 2752u &&
              np2k_get32(r + 0x10u + 0x14u) == 1u &&
              np2k_get32(r + 0x10u + 0x18u) == 1u &&
              np2k_get32(r + 0x10u) == 200u + i &&
              np2k_get32(r + 0x08u) == 0x00000001u,
              "People bridge record %u", i);
    }
    /* Bridge cap check at 240 frames (4 s at 60 fps): push bridge_run to 240
     * and confirm uncorroborated/over-cap frame is rejected cleanly. */
    CHECK(live->saved_ppl_bridge_run == 30u &&
          live->fuse.ppl_bridge_drop == 30u,
          "People bridge run=%u drops=%u", live->saved_ppl_bridge_run,
          live->fuse.ppl_bridge_drop);
    live->saved_ppl_bridge_run = 240u;
    r = np2k_new_result(0x100000u, 0u, 300u);
    put32le(r + 0x10u + 0x10u, 7u);
    put32le(r + 0x10u + 0x14u, 6u);
    np2k_h2_boxes(&eye, 1u);
    CHECK(z8p_np2k_people_fuse(c, r) == 0, "People bridge cap");

    /* Uncorroborated high-score eye: no bridge. */
    live->saved_ppl_bridge_run = 0u;
    live->saved_ppl_cv = z8p_test_cv;
    r = np2k_new_result(0x100000u, 0u, 301u);
    put32le(r + 0x10u + 0x10u, 7u);
    put32le(r + 0x10u + 0x14u, 6u);
    eye.score = 450u;
    np2k_h2_boxes(&eye, 1u);
    CHECK(z8p_np2k_people_fuse(c, r) == 0,
          "People bridge uncorroborated rejected");

    /* Far jump from the saved prototype: rejected. */
    live->saved_ppl_cx = 0u;
    live->saved_ppl_cy = 0u;
    {
        np2k_tbox_t bb[2];
        bb[0] = eye; bb[1] = head;
        np2k_h2_boxes(bb, 2u);
    }
    r = np2k_new_result(0x100000u, 0u, 302u);
    put32le(r + 0x10u + 0x10u, 7u);
    put32le(r + 0x10u + 0x14u, 6u);
    CHECK(z8p_np2k_people_fuse(c, r) == 0,
          "People bridge far jump rejected");

    /* Stale prototype (>1500 ms) with eye (240 < 245) & head (200 < 240)
     * below the 04.77 aligned floor: rejected. */
    live->saved_ppl_cx = 4128u;
    live->saved_ppl_cy = 2752u;
    live->saved_ppl_cv = z8p_test_cv;
    z8p_test_cv += 1800000000ull;
    {
        np2k_tbox_t bb[2];
        bb[0] = eye; bb[0].score = 240u;
        bb[1] = head; bb[1].score = 200u;
        np2k_h2_boxes(bb, 2u);
    }
    r = np2k_new_result(0x100000u, 0u, 303u);
    put32le(r + 0x10u + 0x10u, 7u);
    put32le(r + 0x10u + 0x14u, 6u);
    CHECK(z8p_np2k_people_fuse(c, r) == 0,
          "People bridge stale rejected");

    /* ---- 0x1F n==0 clears live fresh count ------------------------ */
    np2k_h2_boxes(&eye, 0u);
    CHECK(live->n_1f == 0u && (live->seq_1f & 1u) == 0u,
          "H2 empty live n=%u seq=%u", live->n_1f, live->seq_1f);

    /* ---- Bird mode==2 live P3 yields (Rev7 People parity) ---------- */
    eye.x = 192u; eye.y = 128u; eye.w = 10u; eye.h = 8u;
    eye.score = 400u; eye.cls = 0u;
    np2k_h3_boxes(&eye, 1u);
    CHECK(live->n_20 == 1u && live->seq_20 == 2u &&
          live->cv_20 == z8p_test_cv,
          "H3 live n=%u seq=%u", live->n_20, live->seq_20);
    r = np2k_new_result(0x100000u, 2u, 400u);
    rec = r + 0x10u;
    put32le(rec + 0x10u, 2u);
    put32le(rec + 0x14u, 1u);
    put32le(rec + 0x18u, 1u);
    put32le(rec + 0x1Cu, 900u);
    np2k_part(rec, 3u, 4128u, 2752u, 400u, 300u, 800u, 0u);
    CHECK(z8p_np2k_bird_fuse(c, r) == 0 &&
          live->fuse.bird_refine_p3 == 0u,
          "Bird live P3 yields");
    CHECK(np2k_get16(rec + 0x60u) == 4128u &&
          np2k_get16(rec + 0x62u) == 2752u &&
          live->fuse.bird_last_eye_xy == (4128u | (2752u << 16)) &&
          live->bird_last_eye_cv != 0u,
          "Bird P3 eye %u,%u eye=0x%x", np2k_get16(rec + 0x60u),
          np2k_get16(rec + 0x62u), live->fuse.bird_last_eye_xy);

    /* ---- Bird P0 -> synthetic P3 promotion ----------------------- */
    r = np2k_new_result(0x100000u, 2u, 401u);
    rec = r + 0x10u;
    put32le(rec + 0x10u, 2u);
    put32le(rec + 0x14u, 1u);
    put32le(rec + 0x18u, 1u);
    put32le(rec + 0x1Cu, 900u);
    np2k_part(rec, 0u, 4128u, 2752u, 400u, 300u, 900u, 0u);
    CHECK(z8p_np2k_bird_fuse(c, r) == 1 &&
          live->fuse.bird_promote_p3 == 1u,
          "Bird P0 promote");
    CHECK(np2k_get16(rec + 0x60u) == 4128u &&
          np2k_get16(rec + 0x64u) == ((400u * 115u + 128u) >> 8) &&
          np2k_get16(rec + 0x68u) == 900u &&
          np2k_get16(rec + 0x6Au) == 0u,
          "Bird synthetic P3 %u,%u %ux%u sc=%u", np2k_get16(rec + 0x60u),
          np2k_get16(rec + 0x62u), np2k_get16(rec + 0x64u),
          np2k_get16(rec + 0x66u), np2k_get16(rec + 0x68u));

    /* ---- beak+crown branch-occlusion fallback -------------------- */
    {
        np2k_tbox_t bb[2];
        bb[0].x = 180u; bb[0].y = 120u; bb[0].w = 8u; bb[0].h = 8u;
        bb[0].score = 450u; bb[0].cls = 2u;
        bb[1].x = 184u; bb[1].y = 124u; bb[1].w = 8u; bb[1].h = 8u;
        bb[1].score = 430u; bb[1].cls = 3u;
        np2k_h3_boxes(bb, 2u);
    }
    r = np2k_new_result(0x100000u, 2u, 402u);
    rec = r + 0x10u;
    put32le(rec + 0x10u, 2u);
    put32le(rec + 0x14u, 1u);
    put32le(rec + 0x18u, 1u);
    put32le(rec + 0x1Cu, 800u);
    np2k_part(rec, 3u, 3900u, 2600u, 400u, 300u, 800u, 0u);
    CHECK(z8p_np2k_bird_fuse(c, r) == 0 &&
          np2k_get16(rec + 0x60u) == 3900u &&
          np2k_get16(rec + 0x62u) == 2600u &&
          live->fuse.bird_refine_p3 == 0u &&
          live->fuse.bird_last_eye_xy == (3900u | (2600u << 16)),
          "Bird live P3 yields even with beak+crown");
    /* Any live P3 eye box yields, regardless of width. */
    np2k_part(rec, 3u, 3900u, 2600u, 200u, 160u, 800u, 0u);
    CHECK(z8p_np2k_bird_fuse(c, r) == 0 &&
          np2k_get16(rec + 0x60u) == 3900u,
          "Bird tight P3 yields");
    /* Body-only P0 gains a synthetic P3 head from beak+crown. */
    r = np2k_new_result(0x100000u, 2u, 402u);
    rec = r + 0x10u;
    put32le(rec + 0x10u, 2u);
    put32le(rec + 0x14u, 1u);
    put32le(rec + 0x18u, 1u);
    put32le(rec + 0x1Cu, 800u);
    np2k_part(rec, 0u, 3900u, 2600u, 400u, 300u, 800u, 0u);
    CHECK(z8p_np2k_bird_fuse(c, r) == 1 &&
          live->fuse.bird_promote_p3 == 2u,
          "Bird beak+crown fallback");
    {
        uint32_t wx = ((3u * 184u + 2u * 180u) * 51u) >> 8;
        uint32_t wy = ((3u * 124u + 2u * 120u) * 51u) >> 8;
        CHECK(np2k_get16(rec + 0x60u) == z8p_np2k_map_x(wx) &&
              np2k_get16(rec + 0x62u) == z8p_np2k_map_y(wy),
              "Bird fallback eye %u,%u want %u,%u",
              np2k_get16(rec + 0x60u), np2k_get16(rec + 0x62u),
              z8p_np2k_map_x(wx), z8p_np2k_map_y(wy));
        /* Rev10: a small P0 mirrors the solved eye into the P0 anchor. */
        CHECK(np2k_get16(rec + 0x24u) == z8p_np2k_map_x(wx) &&
              np2k_get16(rec + 0x26u) == z8p_np2k_map_y(wy),
              "Bird fallback P0 mirror %u,%u want %u,%u",
              np2k_get16(rec + 0x24u), np2k_get16(rec + 0x26u),
              z8p_np2k_map_x(wx), z8p_np2k_map_y(wy));
    }

    /* ---- mode==1 class==2 Full-Area Bird P4 apply ---------------- */
    {
        np2k_tbox_t e2;
        e2.x = 191u; e2.y = 127u; e2.w = 10u; e2.h = 8u;
        e2.score = 400u; e2.cls = 0u;
        np2k_h3_boxes(&e2, 1u);
    }
    r = np2k_new_result(0x100000u, 1u, 403u);
    put32le(r + 0x08u, 0x00010101u);
    rec = r + 0x10u;
    put32le(rec + 0x10u, 2u);
    put32le(rec + 0x14u, 2u);
    put32le(rec + 0x18u, 1u);
    put32le(rec + 0x1Cu, 900u);
    np2k_part(rec, 0u, 4000u, 2600u, 400u, 300u, 900u, 0u);
    np2k_part(rec, 4u, 4086u, 2709u, 80u, 80u, 900u, 0u);
    CHECK(z8p_np2k_bird_fuse(c, r) == 0 &&
          live->fuse.bird_fullarea_apply == 0u &&
          np2k_get16(rec + 0x74u) == 4086u &&
          np2k_get16(rec + 0x76u) == 2709u,
          "Bird native P4 yields untouched");
    r = np2k_new_result(0x100000u, 1u, 403u);
    put32le(r + 0x08u, 0x00010101u);
    rec = r + 0x10u;
    put32le(rec + 0x10u, 2u);
    put32le(rec + 0x14u, 2u);
    put32le(rec + 0x18u, 1u);
    put32le(rec + 0x1Cu, 900u);
    np2k_part(rec, 0u, 4000u, 2600u, 400u, 300u, 900u, 0u);
    np2k_part(rec, 4u, 0u, 0u, 0u, 0u, 0u, 1u);
    CHECK(z8p_np2k_bird_fuse(c, r) == 1 &&
          live->fuse.bird_fullarea_apply == 1u,
          "Bird Full-Area apply");
    CHECK(np2k_get16(rec + 0x74u) == 4107u &&
          np2k_get16(rec + 0x76u) == 2731u,
          "Bird Full-Area P4 %u,%u", np2k_get16(rec + 0x74u),
          np2k_get16(rec + 0x76u));

    /* ---- Hook #1 clean yield when Slim already applied ----------- */
    r = np2k_new_result(0x100000u, 2u, 500u);
    rec = r + 0x10u;
    put32le(rec + 0x10u, 2u);
    put32le(rec + 0x14u, 1u);
    put32le(rec + 0x18u, 1u);
    put32le(rec + 0x1Cu, 900u);
    np2k_part(rec, 3u, 4128u, 2752u, 400u, 300u, 800u, 0u);
    np2k_h3_boxes(&eye, 1u);
    live->fuse.bird_yield_slim = 0u;
    {
        uint32_t calls0 = live->fuse.bird_calls;
        c->af.ff.seq = 2u;
        c->af.ff.valid = 1u;
        c->af.ff.cv = z8p_test_cv;
        c->af.ff.result_seq = 500u;
        c->af.ff.head_cx = 4128u;
        c->af.ff.head_cy = 2752u;
        c->af.ff.head_w = 400u;
        c->af.ff.head_h = 300u;
        c->af.ff.dx_eye = 10;
        c->af.ff.dy_eye = 0;
        c->af.ff.src_slot = Z8P_AF_SRC_P3;
        c->af.ff.animal = 0u;
        c->af.ff.synthetic = 0u;
        z8p_result_hook(r, 0);
        CHECK(live->fuse.bird_yield_slim == 1u &&
              live->fuse.bird_calls == calls0,
              "Bird Slim yield=%u calls=%u", live->fuse.bird_yield_slim,
              live->fuse.bird_calls);
        CHECK(np2k_get16(rec + 0x60u) == 4138u,
              "Bird Slim wrote P3=%u", np2k_get16(rec + 0x60u));
    }

    /* ---- fresh-but-empty 0x20 frame rejects cleanly -------------- */
    np2k_h3_boxes(&eye, 0u);
    CHECK(live->n_20 == 0u && (live->seq_20 & 1u) == 0u,
          "H3 empty live n=%u seq=%u", live->n_20, live->seq_20);
    {
        /* Rev7: an inactive Bird record (no live P0/P3) is rejected. */
        uint32_t rg0 = live->fuse.bird_reject_gate;
        r = np2k_new_result(0x100000u, 2u, 501u);
        rec = r + 0x10u;
        put32le(rec + 0x10u, 2u);
        put32le(rec + 0x14u, 1u);
        put32le(rec + 0x18u, 1u);
        put32le(rec + 0x1Cu, 900u);
        CHECK(z8p_np2k_bird_fuse(c, r) == 0 &&
              live->fuse.bird_reject_gate == rg0 + 1u,
              "Bird empty frame rejected");
    }

    /* ---- FUS1 telemetry in Z8BRNP2K.BIN -------------------------- */
    memset(z8p_test_dma + Z8P_NP2K_STATE_OFF, 0, 0x100u);
    CHECK(z8p_np2k_build(z8p_test_dma + Z8P_NP2K_IMAGE_OFF,
                         z8p_test_dma + Z8P_NP2K_STATE_OFF) ==
          Z8P_NP2K_FILE_BYTES, "build FUS1 file");
    {
        z8p_np2k_file_t *f = (z8p_np2k_file_t *)(void *)
            (z8p_test_dma + Z8P_NP2K_IMAGE_OFF);
        CHECK(f->fuse_magic == Z8P_NP2K_FUSE_MAGIC,
              "FUS1 magic 0x%x", f->fuse_magic);
        CHECK(f->fuse.ppl_synth_p4 >= 3u && f->fuse.ppl_bridge_drop == 30u &&
              f->fuse.ppl_head_promote >= 1u &&
              f->fuse.bird_refine_p3 == 0u &&
              f->fuse.bird_promote_p3 >= 2u &&
              f->fuse.bird_fullarea_apply >= 1u,
              "FUS1 counters ppl=%u bridge=%u bird=%u/%u/%u",
              f->fuse.ppl_synth_p4, f->fuse.ppl_bridge_drop,
              f->fuse.bird_refine_p3, f->fuse.bird_promote_p3,
              f->fuse.bird_fullarea_apply);
        CHECK(f->skm_magic == Z8P_NP2K_SKM_MAGIC &&
              f->hz60_magic == Z8P_NP2K_HZ60_MAGIC,
              "SKM1/HZ60 magics 0x%x 0x%x", f->skm_magic, f->hz60_magic);
        CHECK(f->crc32 == z8p_crc32(f, 0x7FCu), "FUS1 file CRC");
    }
    fs = &live->fuse;
    CHECK(fs->ppl_reject_gate >= 3u && fs->bird_reject_gate >= 1u,
          "FUS1 reject counters ppl=%u bird=%u", fs->ppl_reject_gate,
          fs->bird_reject_gate);

    /* Persist a host file for the independent parser in the build script. */
    snprintf(path, sizeof(path), "%s/Z8BRNP2K.BIN", g_outdir);
    fh = fopen(path, "wb");
    CHECK(fh != 0, "FUS1 file open %s", path);
    if (fh != 0) {
        memcpy(fbuf, z8p_test_dma + Z8P_NP2K_IMAGE_OFF,
               Z8P_NP2K_FILE_BYTES);
        CHECK(fwrite(fbuf, 1u, sizeof(fbuf), fh) == sizeof(fbuf),
              "FUS1 file write");
        (void)fclose(fh);
    }

    printf("R0468 fuse PASS warm reset, People P0/P1 synth + native yield + "
           "head promote + 30-frame bridge gates, Bird P3/P0/beak+crown/"
           "Full-Area + Slim yield, exact 43/2 map, FUS1+SKM1+HZ60 file\n");
}

/* ------------------------------------------------------------------ */
/* 04.71.00 Skeleton-Master + 60 Hz H1 + Hook #7 Depth Memory suite    */
/* ------------------------------------------------------------------ */
static void test_rel0471_skelmaster_60hz(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    z8p_np2k_live_t *live;
    uint8_t *r, *rec;
    np2k_tbox_t bb[4];
    uint32_t seq = 700u;

    memset(z8p_test_control, 0, 16384u);
    memset(z8p_test_dma, 0, sizeof(z8p_test_dma));
    b2_setup();
    np2k_setup_v2();
    z8p_test_cv = 20000000000ull;
    c->cntfrq = 62500000ull;
    c->r16.lv_on = 1u;
    z8p_np2k_reset(c);
    live = z8p_np2k_live();

    /* 1. People Tier 2 (head_box + nose/ear semi-occluded eye line). */
    r = np2k_new_result(0x100000u, 1u, ++seq);
    rec = r + 0x10u;
    np2k_people_rec(r, 850u);
    np2k_part(rec, 0u, 4580u, 2500u, 600u, 600u, 850u, 0u);
    memset(bb, 0, sizeof(bb));
    bb[0].x = 213u; bb[0].y = 121u; bb[0].w = 24u; bb[0].h = 24u; bb[0].score = 450u; bb[0].cls = 3u;
    bb[1].x = 216u; bb[1].y = 114u; bb[1].w = 8u;  bb[1].h = 8u;  bb[1].score = 420u; bb[1].cls = 1u;
    bb[2].x = 205u; bb[2].y = 112u; bb[2].w = 8u;  bb[2].h = 8u;  bb[2].score = 390u; bb[2].cls = 2u;
    np2k_h2_boxes(bb, 3u);
    /* 05.29: Tier 2 has no real eye.  A Face P0 record is left untouched. */
    CHECK(z8p_np2k_people_fuse(c, r) == 0 && live->skm.ppl_tier2_head == 0u &&
          np2k_get16(rec + 0x24u) == 4580u &&
          np2k_get16(rec + 0x78u) == 0u && np2k_get16(rec + 0x74u) == 0u,
          "0471 Tier 2 Face record never gains a P4 eye");
    /* A Body-only record gains a P0 head, still never a P4 eye. */
    r = np2k_new_result(0x100000u, 1u, ++seq);
    rec = r + 0x10u;
    np2k_people_rec(r, 850u);
    np2k_part(rec, 0u, 0u, 0u, 0u, 0u, 0u, 1u);
    np2k_part(rec, 1u, 4580u, 2900u, 1200u, 1400u, 850u, 0u);
    np2k_part(rec, 4u, 0u, 0u, 0u, 0u, 0u, 1u);
    np2k_h2_boxes(bb, 3u);
    CHECK(z8p_np2k_people_fuse(c, r) == 1 && live->skm.ppl_tier2_head == 1u &&
          np2k_get16(rec + 0x24u) == z8p_np2k_map_x(213u) &&
          np2k_get16(rec + 0x2Eu) == 0u,
          "0471 People Tier 2 head+nose+ear promotes P0");
    CHECK(np2k_get16(rec + 0x7Eu) == 1u && np2k_get16(rec + 0x74u) == 0u,
          "0471 Tier 2 P4 stays inactive flag=%u", np2k_get16(rec + 0x7Eu));

    /* 2. People Tier 3 (back-turned shoulders -> neck-up head projection). */
    r = np2k_new_result(0x100000u, 1u, ++seq);
    rec = r + 0x10u;
    np2k_people_rec(r, 820u);
    np2k_part(rec, 0u, 0u, 0u, 0u, 0u, 0u, 1u);
    np2k_part(rec, 1u, 4600u, 2900u, 1200u, 1400u, 820u, 0u);
    memset(bb, 0, sizeof(bb));
    bb[0].x = 231u; bb[0].y = 136u; bb[0].w = 26u; bb[0].h = 27u; bb[0].score = 700u; bb[0].cls = 7u;
    bb[1].x = 197u; bb[1].y = 136u; bb[1].w = 28u; bb[1].h = 28u; bb[1].score = 680u; bb[1].cls = 7u;
    np2k_h2_boxes(bb, 2u);
    CHECK(z8p_np2k_people_fuse(c, r) == 1 && live->skm.ppl_tier3_shldr == 1u,
          "0471 People Tier 3 shoulders->neck-up");
    CHECK(np2k_get16(rec + 0x24u) == z8p_np2k_map_x(214u) &&
          np2k_get16(rec + 0x26u) == z8p_np2k_map_y(118u) &&
          np2k_get16(rec + 0x2Eu) == 0u,
          "0471 Tier 3 head=%u,%u", np2k_get16(rec + 0x24u), np2k_get16(rec + 0x26u));

    /* 3. People mode==1 (mode_2c94==2) drop bridge + velocity lead + Bird isolation. */
    c->np2k_dual.mode_2c94 = 2u;
    live->vel_ppl.valid = 0u;
    z8p_test_cv += 1600000ull; /* +25.6 ms */
    r = np2k_new_result(0x100000u, 1u, ++seq);
    rec = r + 0x10u;
    np2k_people_rec(r, 900u);
    np2k_part(rec, 0u, 4128u, 2752u, 400u, 400u, 900u, 0u);
    np2k_part(rec, 4u, 4128u, 2752u, 64u, 64u, 850u, 0u);
    np2k_h2_boxes(bb, 0u);
    CHECK(z8p_np2k_people_fuse(c, r) == 0, "0471 warm vel step 1");
    z8p_test_cv += 1600000ull;
    np2k_part(rec, 4u, 4328u, 2752u, 64u, 64u, 850u, 0u);
    CHECK(z8p_np2k_people_fuse(c, r) == 0 && live->vel_ppl.vx >= 80,
          "0471 warm vel step 2 vx=%d", live->vel_ppl.vx);

    /* 04.73 H20 Red-Box Fix: when Nikon already has a native eye, ALWAYS yield
     * 100% (never hijack native sub-pixel eye with 384x256 takeover)! */
    z8p_test_cv += 1600000ull;
    r = np2k_new_result(0x100000u, 1u, ++seq);
    rec = r + 0x10u;
    np2k_people_rec(r, 900u);
    np2k_part(rec, 0u, 4328u, 2752u, 400u, 400u, 900u, 0u);
    np2k_part(rec, 4u, 4328u, 2752u, 64u, 64u, 850u, 0u);
    memset(bb, 0, sizeof(bb));
    bb[0].x = 216u; bb[0].y = 128u; bb[0].score = 520u; bb[0].cls = 0u; /* x=4644, div=316 */
    bb[1].x = 216u; bb[1].y = 132u; bb[1].w = 20u; bb[1].h = 20u; bb[1].score = 450u; bb[1].cls = 3u;
    np2k_h2_boxes(bb, 2u);
    CHECK(z8p_np2k_people_fuse(c, r) == 0 &&
          live->skm.ppl_master_takeover == 0u &&
          np2k_get16(rec + 0x74u) == 4328u,
          "0473 People native-eye always yields x=%u tk=%u",
          np2k_get16(rec + 0x74u), live->skm.ppl_master_takeover);

    /* 04.79: mode==1/2 active tracker records are NEVER bridged; only mode==0
     * idle-bg may bridge, with exact pose.ex/pose.ey and zero velocity lead.
     * 04.77: this is a real drop 38.4 ms after the live Case 1 yield. */
    z8p_test_cv += 2400000ull;
    r = np2k_new_result(0x100000u, 1u, ++seq);
    put32le(r + 0x10u + 0x10u, 7u);
    put32le(r + 0x10u + 0x14u, 6u);
    put32le(r + 0x10u + 0x18u, 0u);
    np2k_h2_boxes(bb, 2u);
    CHECK(z8p_np2k_people_fuse(c, r) == 0 &&
          live->skm.ppl_bridge_m1 == 0u,
          "0479 People mode==1 bridge rejected m1=%u",
          live->skm.ppl_bridge_m1);
    r = np2k_new_result(0x100000u, 0u, ++seq);
    put32le(r + 0x10u + 0x10u, 7u);
    put32le(r + 0x10u + 0x14u, 6u);
    put32le(r + 0x10u + 0x18u, 0u);
    CHECK(z8p_np2k_people_fuse(c, r) == 1 &&
          live->skm.ppl_vel_lead == 0u &&
          np2k_get16(r + 0x10u + 0x74u) == z8p_np2k_map_x(216u) &&
          np2k_get16(r + 0x10u + 0x76u) == z8p_np2k_map_y(128u),
          "0479 People mode==0 bridge exact no-lead lead=%u",
          live->skm.ppl_vel_lead);
    c->np2k_dual.mode_2c94 = 5u;
    r = np2k_new_result(0x100000u, 1u, ++seq);
    put32le(r + 0x10u + 0x10u, 7u);
    put32le(r + 0x10u + 0x14u, 6u);
    CHECK(z8p_np2k_people_fuse(c, r) == 0, "0471 People mode==1 Bird isolated");

    /* 4. Cold tree-trunk peek-out after >1.0 s idle! */
    c->np2k_dual.mode_2c94 = 2u;
    live->saved_ppl_cv = z8p_test_cv - 120000000ull; /* 1.92 s stale */
    r = np2k_new_result(0x100000u, 0u, ++seq);
    put32le(r + 0x10u + 0x10u, 7u);
    put32le(r + 0x10u + 0x14u, 6u);
    bb[0].x = 50u; bb[0].y = 100u; bb[0].score = 520u; bb[0].cls = 0u; /* opposite side of trunk! */
    bb[1].x = 52u; bb[1].y = 106u; bb[1].w = 20u; bb[1].h = 20u; bb[1].score = 450u; bb[1].cls = 3u;
    np2k_h2_boxes(bb, 2u);
    live->saved_ppl_valid = 1u;
    CHECK(z8p_np2k_people_fuse(c, r) == 0 && live->skm.ppl_cold_peek == 0u &&
          np2k_get32(r + 0x10u + 0x14u) == 6u &&
          np2k_get16(r + 0x10u + 0x78u) == 0u,
          "0471 People stale idle scene never cold-wakes");
    /* Warm (480 ms old) prototype near the peek-out: short bridge works. */
    live->saved_ppl_cv = z8p_test_cv - 30000000ull;
    live->saved_ppl_cx = (uint16_t)z8p_np2k_map_x(50u);
    live->saved_ppl_cy = (uint16_t)z8p_np2k_map_y(100u);
    live->saved_ppl_bridge_run = 0u;
    live->vel_ppl.valid = 0u;
    live->vel_ppl.vx = 0; live->vel_ppl.vy = 0;
    CHECK(z8p_np2k_people_fuse(c, r) == 1 &&
          np2k_get16(r + 0x10u + 0x74u) == z8p_np2k_map_x(50u) &&
          np2k_get16(r + 0x10u + 0x76u) == z8p_np2k_map_y(100u),
          "0471 People warm peek-out bridge");

    /* 5. Bird mode==1 P4 synthesis + wide corroborated ROI + 30-frame drop bridge. */
    c->np2k_dual.mode_2c94 = 5u;
    r = np2k_new_result(0x100000u, 1u, ++seq);
    put32le(r + 0x08u, 0x00010101u);
    rec = r + 0x10u;
    put32le(rec + 0x10u, 2u); put32le(rec + 0x14u, 2u);
    put32le(rec + 0x18u, 1u); put32le(rec + 0x1Cu, 880u);
    np2k_part(rec, 0u, 4000u, 2600u, 500u, 400u, 880u, 0u);
    np2k_part(rec, 4u, 0u, 0u, 0u, 0u, 0u, 1u); /* P4 dropped during H20 pan! */
    memset(bb, 0, sizeof(bb));
    bb[0].x = 212u; bb[0].y = 121u; bb[0].score = 520u; bb[0].cls = 0u; /* x=4558, >0.55w away! */
    bb[1].x = 218u; bb[1].y = 121u; bb[1].score = 600u; bb[1].cls = 2u; /* beak corroborates! */
    np2k_h3_boxes(bb, 2u);
    CHECK(z8p_np2k_bird_fuse(c, r) == 1 &&
          live->skm.bird_p4_synth == 1u &&
          live->skm.bird_wide_roi == 1u &&
          np2k_get16(rec + 0x7Eu) == 0u &&
          np2k_get16(rec + 0x74u) == z8p_np2k_map_x(212u),
          "0471 Bird H20 P4 synth + wide ROI");

    /* Rev7: inactive mode==1 Bird placeholder is rejected (no Case 2
     * synthetic bridge); the record is left untouched and no bridge run is
     * consumed. */
    z8p_test_cv += 1200000ull; /* +19.2 ms */
    r = np2k_new_result(0x100000u, 1u, ++seq);
    put32le(r + 0x10u + 0x10u, 7u);
    put32le(r + 0x10u + 0x14u, 6u);
    put32le(r + 0x10u + 0x18u, 0u);
    bb[0].x = 222u; bb[0].y = 121u; bb[0].score = 520u; bb[0].cls = 0u;
    bb[1].x = 228u; bb[1].y = 121u; bb[1].score = 600u; bb[1].cls = 2u;
    np2k_h3_boxes(bb, 2u);
    CHECK(z8p_np2k_bird_fuse(c, r) == 0 &&
          live->skm.bird_bridge_drop == 0u &&
          np2k_get32(r + 0x10u + 0x14u) == 6u &&
          np2k_get16(r + 0x10u + 0x7Eu) == 0u,
          "0471 inactive mode1 placeholder rejected (no Case2 bridge)");
    z8p_test_cv += 1200000ull; /* +19.2 ms */
    r = np2k_new_result(0x100000u, 1u, ++seq);
    put32le(r + 0x10u + 0x10u, 7u);
    put32le(r + 0x10u + 0x14u, 6u);
    put32le(r + 0x10u + 0x18u, 0u);
    bb[0].x = 232u; bb[0].y = 121u; bb[0].score = 520u; bb[0].cls = 0u;
    bb[1].x = 238u; bb[1].y = 121u; bb[1].score = 600u; bb[1].cls = 2u;
    np2k_h3_boxes(bb, 2u);
    CHECK(z8p_np2k_bird_fuse(c, r) == 0 &&
          live->skm.bird_bridge_drop == 0u &&
          live->skm.bird_vel_lead == 0u,
          "0479 inactive mode1 placeholder rejected");

    /* Rev7: inactive mode==1 type-7 placeholder (Tier 3 boxes prepared) is
     * rejected before the pose solver. */
    z8p_test_cv += 1200000ull;
    r = np2k_new_result(0x100000u, 1u, ++seq);
    put32le(r + 0x10u + 0x10u, 7u);
    put32le(r + 0x10u + 0x14u, 6u);
    memset(bb, 0, sizeof(bb));
    bb[0].x = 220u; bb[0].y = 120u; bb[0].score = 520u; bb[0].cls = 3u; /* crown */
    bb[1].x = 210u; bb[1].y = 150u; bb[1].score = 450u; bb[1].cls = 7u; /* body */
    np2k_h3_boxes(bb, 2u);
    CHECK(z8p_np2k_bird_fuse(c, r) == 0 &&
          np2k_get32(r + 0x10u + 0x14u) == 6u &&
          np2k_get16(r + 0x10u + 0x7Eu) == 0u,
          "0471 inactive mode1 placeholder rejected (Tier3 boxes)");

    /* Bird anti-wing-drift guard (active mode==1 frames, P4 dropped).
     * Live state is restored afterwards so later counters are unaffected. */
    {
        static z8p_np2k_live_t keep;
        uint32_t k;
        int rc;
        keep = *live;
        for (k = 0u; k < 3u; k++) {
            z8p_test_cv += 1200000ull;
            r = np2k_new_result(0x100000u, 1u, ++seq);
            put32le(r + 0x08u, 0x00010101u);
            rec = r + 0x10u;
            put32le(rec + 0x10u, 2u); put32le(rec + 0x14u, 2u);
            put32le(rec + 0x18u, 1u); put32le(rec + 0x1Cu, 880u);
            np2k_part(rec, 0u, 4000u, 2600u, 500u, 400u, 880u, 0u);
            np2k_part(rec, 4u, 0u, 0u, 0u, 0u, 0u, 1u);
            live->vel_bird.valid = 0u;
            live->vel_bird.vx = 0; live->vel_bird.vy = 0;
            memset(bb, 0, sizeof(bb));
            if (k == 0u) {
                /* A: wing false eye (higher score) vs beak-backed real eye. */
                bb[0].x = 162u; bb[0].y = 121u; bb[0].score = 560u; bb[0].cls = 0u;
                bb[1].x = 170u; bb[1].y = 121u; bb[1].score = 420u; bb[1].cls = 4u;
                bb[2].x = 206u; bb[2].y = 121u; bb[2].score = 440u; bb[2].cls = 0u;
                bb[3].x = 212u; bb[3].y = 127u; bb[3].score = 400u; bb[3].cls = 2u;
                np2k_h3_boxes(bb, 4u);
                rc = z8p_np2k_bird_fuse(c, r);
                CHECK(rc == 1 &&
                      np2k_get16(rec + 0x74u) == z8p_np2k_map_x(206u) &&
                      np2k_get16(rec + 0x76u) == z8p_np2k_map_y(121u),
                      "0529 Bird wing trap loses to head-backed eye rc=%d x=%u",
                      rc, np2k_get16(rec + 0x74u));
            } else if (k == 1u) {
                /* B: lone wing false eye + body, no beak/crown. */
                bb[0].x = 176u; bb[0].y = 121u; bb[0].score = 560u; bb[0].cls = 0u;
                bb[1].x = 184u; bb[1].y = 121u; bb[1].score = 420u; bb[1].cls = 4u;
                bb[2].x = 190u; bb[2].y = 140u; bb[2].score = 600u; bb[2].cls = 7u;
                np2k_h3_boxes(bb, 3u);
                rc = z8p_np2k_bird_fuse(c, r);
                CHECK(rc == 0, "0529 Bird lone wing trap rejected rc=%d", rc);
            } else {
                /* C: real eye near a wing but with beak still locks. */
                bb[0].x = 190u; bb[0].y = 121u; bb[0].score = 460u; bb[0].cls = 0u;
                bb[1].x = 206u; bb[1].y = 121u; bb[1].score = 420u; bb[1].cls = 4u;
                bb[2].x = 180u; bb[2].y = 121u; bb[2].score = 360u; bb[2].cls = 2u;
                np2k_h3_boxes(bb, 3u);
                rc = z8p_np2k_bird_fuse(c, r);
                CHECK(rc == 1 &&
                      np2k_get16(rec + 0x74u) == z8p_np2k_map_x(190u) &&
                      np2k_get16(rec + 0x76u) == z8p_np2k_map_y(121u),
                      "0529 Bird eye near wing with beak locks rc=%d x=%u",
                      rc, np2k_get16(rec + 0x74u));
            }
        }
        *live = keep;
    }

    /* 6. H1 60 Hz People alternating IPU-700 skip + H20 cadence telemetry! */
    {
        uint8_t *a = g_np2k_arena;
        np2k_put64(g_np2k_ctx2 + 0x10u, NP2K_ARENA_VA_T + 0xE00u);
        put32le(a + 0xE04u, 0x20Bu); /* LiveView/H20 mode ID */
        put32le(a + 0x1000u + 0x2C94u, 2u); /* People */
        put32le(g_np2k_frame + 0x218u, 1u);
        put32le(g_np2k_frame + 0x21Cu, 2u);
        put32le(g_np2k_frame + 0x220u, 3u);
        g_np2k_frame[0x224u] = 1u;
        g_np2k_frame[Z8P_NP2K_BOOT_FLAG_OFF] = 1u;
        c->np2k_dual.h1_launch_1f = 0u;
        c->np2k_dual.h2_nonzero_hits = 5u;
        live->saved_ppl_has_tmpl = 1u;
        live->n_1f = 2u;
        live->cv_1f = z8p_test_cv;
        live->up_last_ok_cv = 0ull;
        live->native_case1_cv = 0ull;
        live->sp74_h1_vsync_saves = 0u;

        /* 04.77: full 60 Hz parallel IPU-700 + 0x1F even during active
         * half-press (smode 0x20B) with VSync-locked scheduler config. */
        put32le(g_np2k_ctx2 + 0x28u, 0x703u);
        z8p_h1_safe_launch(Z8P_NP2K_CTX_STATE_VA, Z8P_NP2K_FRAME_LO_VA);
        CHECK(np2k_get32(g_np2k_ctx2 + 0x28u) == 0x713u &&
              live->sp74_h1_vsync_saves == 0u &&
              c->np2k_dual.h1_launch_1f == 1u,
              "0477 H1 frame1 parallel IPU700+0x1F mask=0x%x saves=%u",
              np2k_get32(g_np2k_ctx2 + 0x28u),
              live->sp74_h1_vsync_saves);

        put32le(g_np2k_ctx2 + 0x28u, 0x703u);
        z8p_h1_safe_launch(Z8P_NP2K_CTX_STATE_VA, Z8P_NP2K_FRAME_LO_VA);
        CHECK(np2k_get32(g_np2k_ctx2 + 0x28u) == 0x713u &&
              live->sp74_h1_vsync_saves == 0u &&
              c->np2k_dual.h1_launch_1f == 2u &&
              live->hz60.shoot_mode_last == 0x20Bu &&
              (live->hz60.shoot_mode_mask & (1u << 0x0Bu)) != 0u &&
              live->hz60.sched_cfg_last == 0x01030201u,
              "0477 H1 frame2 parallel mask=0x%x sched=0x%x saves=%u",
              np2k_get32(g_np2k_ctx2 + 0x28u), live->hz60.sched_cfg_last,
              live->sp74_h1_vsync_saves);
    }

    /* 7. Hook #7 Foreground Depth Memory (zero div, 3-frame lock, 6-split rack). */
    {
        static uint8_t h7_ctx[0x76000];
        uint8_t h7_buf[8u + 8u * 6u];
        int32_t h7_tp[2];
        uint8_t h7_sp[0x100];
        uint32_t k;
        /* 04.78 people-clean-af: People mode (mode_2c94 == 2) now bypasses
         * Hook #7 completely, so keep this 04.71 depth-memory regression on
         * the active non-People path; the People bypass is covered by
         * test_rel0478_people_clean_af(). */
        c->np2k_dual.mode_2c94 = 0u;
        live->hz60.shoot_mode_last = 0x200u;
        memset(h7_ctx, 0, sizeof(h7_ctx));
        memset(h7_sp, 0, sizeof(h7_sp));
        h7_tp[0] = 0; h7_tp[1] = 2000; /* T = 2000 */
        *(uint64_t *)(void *)(h7_sp + 0x98u) = (uint64_t)(uintptr_t)&h7_tp[0];
        r = np2k_new_result(0x100000u, 0u, ++seq);
        np2k_people_rec(r, 900u);
        np2k_part(r + 0x10u, 4u, 4128u, 2752u, 80u, 80u, 900u, 0u);
        z8p_b2_vis_any(r);
        c->r19.vote.prev_valid = 0u;
        live->depth_conf = 0u;

        /* 3 clean non-split frames at subject depth 10000 build depth_conf=3. */
        memset(h7_buf, 0, sizeof(h7_buf));
        for (k = 0u; k < 4u; k++) put32le(h7_buf + 8u + 8u * k, 10000u);
        for (k = 0u; k < 3u; k++) {
            z8p_test_cv += 1000000ull;
            (void)z8p_r19_grid_vote(4u, h7_buf, 2, (uint64_t)(uintptr_t)h7_ctx,
                                    (uint64_t)(uintptr_t)h7_sp);
        }
        CHECK(live->depth_conf == 3u && live->depth_pos == 10000,
              "0471 H7 depth build conf=%u pos=%d", live->depth_conf, live->depth_pos);

        /* Intruding foreground trunk: 2 keys at 2000 (trunk) + 2 keys at 10000 (eye);
         * 3x3 grid has 2 cells at 2000 (trunk) vs 1 cell at 10000 (eye, off-center).
         * Without depth memory trunk (2*8+8=24) beats eye (1*8+8+4=20); WITH depth
         * memory (+12) eye wins (32 vs 24) and holds behind-trunk depth! */
        {
            uint32_t col0 = (512u * 29u) >> 10;
            uint32_t row0 = (340u * 1638u + 32768u) >> 16;
            uint32_t gi;
            for (gi = 0u; gi < 493u; gi++) {
                put16le(h7_ctx + 0x74C72u + 2u * gi, 9u); /* invalid */
            }
            /* Center cell invalid (trunk edge), 2 neighbours at 2000, 1 at 10000. */
            gi = (row0 - 1u) * 29u + col0;
            put16le(h7_ctx + 0x74C72u + 2u * gi, 0u);
            put32le(h7_ctx + 0x73930u + 4u * gi, 2000u);
            gi = row0 * 29u + (col0 - 1u);
            put16le(h7_ctx + 0x74C72u + 2u * gi, 0u);
            put32le(h7_ctx + 0x73930u + 4u * gi, 2000u);
            gi = row0 * 29u + (col0 + 1u);
            put16le(h7_ctx + 0x74C72u + 2u * gi, 0u);
            put32le(h7_ctx + 0x73930u + 4u * gi, 10000u);

            put32le(h7_buf + 8u + 0u, 2000u);
            put32le(h7_buf + 8u + 8u, 2000u);
            put32le(h7_buf + 8u + 16u, 10000u);
            put32le(h7_buf + 8u + 24u, 10000u);
            z8p_test_cv += 1000000ull;
            {
                int32_t chosen = z8p_r19_grid_vote(4u, h7_buf, 1,
                                                   (uint64_t)(uintptr_t)h7_ctx,
                                                   (uint64_t)(uintptr_t)h7_sp);
                CHECK(chosen >= 2 && live->skm.h7_depth_hold == 1u,
                      "0471 H7 depth hold chosen=%d hold=%u", chosen,
                      live->skm.h7_depth_hold);
            }
        }
    }

    printf("R0471 skelmaster+60Hz PASS People T2/T3/takeover/m1-bridge/cold-peek, "
           "Bird P4-synth/wide-ROI/T3/m1-bridge, H1 keeps-IPU700, H7 depth-mem\n");
}

/* ------------------------------------------------------------------ */
/* 04.72.00 Upstream Native IPU-700 Injection + Downstream Fixes       */
/* ------------------------------------------------------------------ */
static void np2k_init_h2_frame(uint32_t ctx_mask, uint8_t done0, uint8_t done4)
{
    uint8_t *fc = g_np2k_ctx2;
    uint8_t *h2 = fc + 0x29A8u;
    memset(fc + 0x60u, 0, 0x2A00u - 0x60u);
    put32le(fc + 0x28u, ctx_mask);
    fc[0x26D0u] = done0;
    fc[0x26D4u] = done4;
    /* img_w = 1920, img_h = 1280, off_x = 0, off_y = 0, scale = 5*1024 = 5120 */
    np2k_put16(h2 + 0x10u, 1920u);
    np2k_put16(h2 + 0x12u, 1280u);
    np2k_put64(h2 + 0x20u, 0ull);
    np2k_put64(h2 + 0x28u, 0ull);
    np2k_put64(h2 + 0x30u, 5120ull);
    np2k_put64(h2 + 0x40u, Z8P_NP2K_CTX_STATE_VA + 0x60ull);
}

static void np2k_h2_boxes_arg(const np2k_tbox_t *b, uint32_t n, uint64_t h2_arg)
{
    uint8_t *a = g_np2k_arena;
    uint32_t i;
    for (i = 0u; i < n; i++) np2k_put_box12(a + 0xB00u + 12u * i, &b[i]);
    np2k_put16(a + 0xA00u, (uint16_t)n);
    z8p_h2_people_capture(h2_arg);
}

static void test_rel0472_tree_upstream(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    z8p_np2k_live_t *live;
    uint8_t *fc = g_np2k_ctx2;
    uint8_t *bkt = fc + 0x60u;
    uint8_t *r, *rec;
    uint64_t h2_va = Z8P_NP2K_CTX_STATE_VA + 0x29A8ull;
    np2k_tbox_t bb[6];
    uint8_t fbuf[Z8P_NP2K_FILE_BYTES];
    uint32_t seq = 700u;

    memset(z8p_test_control, 0, 16384u);
    memset(z8p_test_dma, 0, sizeof(z8p_test_dma));
    b2_setup();
    np2k_setup_v2();
    c->cntfrq = 62500000ull;
    c->r16.lv_on = 1u;
    z8p_test_cv = 1000000000ull;
    z8p_np2k_reset(c);
    c->np2k_dual.mode_2c94 = 2u;
    c->np2k_dual.h1_last_ctx = Z8P_NP2K_CTX_STATE_VA;
    live = z8p_np2k_live();

    /* 1. Upstream U2 (IPU 700 ran, missed behind tree -> 0 boxes) with REAL Z8
     *    Person #2 scores: shoulders 355/347 (spx=10!), elbow 335, ear 323! */
    np2k_init_h2_frame(0x713u, 1u, 0u);
    memset(bb, 0, sizeof(bb));
    bb[0].x = 26u; bb[0].y = 171u; bb[0].w = 23u; bb[0].h = 23u; bb[0].score = 355u; bb[0].cls = 7u;
    bb[1].x = 36u; bb[1].y = 172u; bb[1].w = 24u; bb[1].h = 23u; bb[1].score = 347u; bb[1].cls = 7u;
    bb[2].x = 43u; bb[2].y = 183u; bb[2].w = 33u; bb[2].h = 32u; bb[2].score = 335u; bb[2].cls = 8u;
    bb[3].x = 29u; bb[3].y = 168u; bb[3].w = 8u;  bb[3].h = 8u;  bb[3].score = 323u; bb[3].cls = 2u;
    live->magic = Z8P_NP2K_LIVE_MAGIC;
    live->up_native_seen_cv = z8p_test_cv;
    live->up_lock_valid = 1u; live->up_lock_x = 31u; live->up_lock_y = 168u;
    live->up_lock_cv = z8p_test_cv;
    np2k_h2_boxes_arg(bb, 4u, h2_va);
    CHECK(live->upin.up_inject_total == 1u && live->upin.up_inject_miss == 1u &&
          ((live->upin.up_tier_pack >> 16) & 0xFFu) == 1u &&
          np2k_get32(bkt + 0u * 0x148u + 0x140u) == 1u && /* 04.77 T3a ear anchors Face */
          np2k_get32(bkt + 1u * 0x148u + 0x140u) == 1u && /* Body injected */
          np2k_get32(bkt + 2u * 0x148u + 0x140u) == 1u && /* Head injected */
          np2k_get32(bkt + 2u * 0x148u + 0x18u) == 2u &&  /* bkt_idx = 2 */
          np2k_get32(bkt + 2u * 0x148u + 0x1Cu) == 2u &&  /* raw_cls = 2 */
          np2k_get32(bkt + 2u * 0x148u + 0x14u) == 900u &&/* passes 800 thr */
          np2k_get32(bkt + 2u * 0x148u + 0x00u) == 150u &&/* ((31+29)/2)*5=150 */
          np2k_get32(bkt + 2u * 0x148u + 0x04u) == 840u &&/* 168*5=840 */
          fc[0x26D4u] == 0u,
          "0472 U2 real-Z8 Person#2 T3 inject tot=%u bkt2=%u (%u,%u)",
          live->upin.up_inject_total, np2k_get32(bkt + 2u * 0x148u + 0x140u),
          np2k_get32(bkt + 2u * 0x148u + 0x00u), np2k_get32(bkt + 2u * 0x148u + 0x04u));

    /* 2. Upstream U1 (60 Hz odd-skip frame, bit1==0, done0==0): Tier 1 with
     *    REAL Z8 Person #1 scores (eyes 443/326, head=518) -> writes
     *    Buckets 0,1,2,4,5 AND arms done_flags[0]=1 & done_flags[4]=1!
     *    v4 merged eye class: smaller x -> Bucket 4, larger x -> Bucket 5. */
    np2k_init_h2_frame(0x711u, 0u, 0u);
    memset(bb, 0, sizeof(bb));
    bb[0].x = 233u; bb[0].y = 94u;  bb[0].w = 9u;  bb[0].h = 9u;  bb[0].score = 443u; bb[0].cls = 0u;
    bb[1].x = 246u; bb[1].y = 93u;  bb[1].w = 8u;  bb[1].h = 9u;  bb[1].score = 326u; bb[1].cls = 0u;
    bb[2].x = 235u; bb[2].y = 100u; bb[2].w = 41u; bb[2].h = 37u; bb[2].score = 518u; bb[2].cls = 3u;
    live->up_native_seen_cv = z8p_test_cv;
    live->up_lock_valid = 1u; live->up_lock_x = 235u; live->up_lock_y = 100u;
    live->up_lock_cv = z8p_test_cv;
    np2k_h2_boxes_arg(bb, 3u, h2_va);
    CHECK(live->upin.up_inject_odd60 == 1u &&
          (live->upin.up_tier_pack & 0xFFu) == 1u &&
          ((live->upin.up_tier_pack >> 24) & 0xFFu) == 1u &&
          fc[0x26D0u] == 1u && fc[0x26D4u] == 1u &&
          np2k_get16(fc + 0x2788u) == 1u &&
          np2k_get32(bkt + 0u * 0x148u + 0x140u) == 1u &&
          np2k_get32(bkt + 2u * 0x148u + 0x140u) == 1u &&
          np2k_get32(bkt + 4u * 0x148u + 0x140u) == 1u &&
          np2k_get32(bkt + 5u * 0x148u + 0x140u) == 1u &&
          np2k_get32(bkt + 4u * 0x148u + 0x00u) == 1165u && /* 233*5 */
          np2k_get32(bkt + 4u * 0x148u + 0x04u) == 470u &&  /* 94*5 */
          np2k_get32(bkt + 5u * 0x148u + 0x00u) == 1230u && /* 246*5 */
          np2k_get32(bkt + 5u * 0x148u + 0x04u) == 465u &&  /* 93*5 */
          np2k_get16(bkt + 5u * 0x148u + 0x144u) == 500u,
          "0472 U1 odd60 T1 Face+Head+LEye+REye odd=%u d0=%u d4=%u",
          live->upin.up_inject_odd60, fc[0x26D0u], fc[0x26D4u]);

    /* 3. Upstream U3 (IPU 700 Body-only -> promote to Head+Face!) */
    np2k_init_h2_frame(0x713u, 1u, 0u);
    put32le(bkt + 1u * 0x148u + 0x140u, 1u); /* IPU Body count = 1 */
    memset(bb, 0, sizeof(bb));
    bb[0].x = 200u; bb[0].y = 100u; bb[0].w = 32u; bb[0].h = 32u; bb[0].score = 410u; bb[0].cls = 3u;
    bb[1].x = 205u; bb[1].y = 102u; bb[1].w = 8u;  bb[1].h = 8u;  bb[1].score = 350u; bb[1].cls = 1u;
    live->up_native_seen_cv = z8p_test_cv;
    live->up_lock_valid = 1u; live->up_lock_x = 200u; live->up_lock_y = 100u;
    live->up_lock_cv = z8p_test_cv;
    np2k_h2_boxes_arg(bb, 2u, h2_va);
    CHECK(live->upin.up_inject_promote == 1u &&
          np2k_get32(bkt + 0u * 0x148u + 0x140u) == 1u &&
          np2k_get32(bkt + 1u * 0x148u + 0x140u) == 1u && /* did not duplicate Body */
          np2k_get32(bkt + 2u * 0x148u + 0x140u) == 1u,
          "0472 U3 Body-only promote cnt0=%u cnt1=%u cnt2=%u",
          np2k_get32(bkt + 0u * 0x148u + 0x140u),
          np2k_get32(bkt + 1u * 0x148u + 0x140u),
          np2k_get32(bkt + 2u * 0x148u + 0x140u));

    /* 4. Upstream U5 (IPU 700 already has Face) -> yields cleanly! */
    np2k_init_h2_frame(0x713u, 1u, 0u);
    put32le(bkt + 0u * 0x148u + 0x140u, 1u);
    np2k_h2_boxes_arg(bb, 2u, h2_va);
    CHECK(np2k_get32(bkt + 0u * 0x148u + 0x140u) == 1u &&
          np2k_get32(bkt + 2u * 0x148u + 0x140u) == 0u &&
          ((live->upin.up_skip_pack >> 16) & 0xFFu) == 1u,
          "0472 U5 IPU Face present yields");

    /* 5. Anti-false-positive: isolated single keypoint with NO fresh lock and
     *    NO temporal history NEVER injects on its first frame (Tier 1b needs
     *    either a fresh lock <=56 px or >= 2 consecutive frames <= 32 px). */
    live->up_lock_valid = 0u;
    live->up_lone_eye_cv = 0ull;
    live->up_lone_eye_streak = 0u;
    np2k_init_h2_frame(0x713u, 1u, 0u);
    memset(bb, 0, sizeof(bb));
    bb[0].x = 180u; bb[0].y = 120u; bb[0].w = 10u; bb[0].h = 10u; bb[0].score = 600u; bb[0].cls = 0u;
    np2k_h2_boxes_arg(bb, 1u, h2_va);
    CHECK(np2k_get32(bkt + 0u * 0x148u + 0x140u) == 0u &&
          np2k_get32(bkt + 2u * 0x148u + 0x140u) == 0u &&
          ((live->upin.up_skip_pack >> 24) & 0xFFu) == 1u,
          "0472 single-keypoint false positive rejected");

    /* 6. Bird mode isolation + mismatched frame_ctx isolation -> ZERO writes! */
    c->np2k_dual.mode_2c94 = 5u;
    np2k_init_h2_frame(0x713u, 1u, 0u);
    bb[1].x = 185u; bb[1].y = 120u; bb[1].w = 24u; bb[1].h = 24u; bb[1].score = 500u; bb[1].cls = 3u;
    np2k_h2_boxes_arg(bb, 2u, h2_va);
    CHECK(np2k_get32(bkt + 0u * 0x148u + 0x140u) == 0u, "0472 Bird mode zero upstream writes");
    c->np2k_dual.mode_2c94 = 2u;
    np2k_h2_boxes_arg(bb, 2u, h2_va + 0x100ull); /* wrong frame_ctx */
    CHECK(np2k_get32(bkt + 0u * 0x148u + 0x140u) == 0u &&
          (live->upin.up_skip_pack & 0xFFu) == 1u,
          "0472 bad h2_arg zero writes");

    /* 04.77: let the last live Case 1 / native IPU-700 stamp age past 28 ms
     * so the downstream drop bridge is not suppressed as a same-frame call. */
    z8p_test_cv += 3000000ull; /* +48 ms @ 62.5 MHz */

    /* 7. Downstream: no-template + result[8]==0 + rec[8]==1 (Nikon dropped
     *    subject behind tree!) + mode==0.  Cold never wakes; warm bridges.
     *    04.79: mode 1/2 records are never overwritten by the bridge.
     *    04.73: rec+0x0C is clean state=1 (not 0/3), r[9..10]==0 (single rec0),
     *    and trailing 2 status bytes of P4/P3 are cleared! */
    live->saved_ppl_has_tmpl = 0u;
    live->saved_ppl_valid = 0u;
    live->saved_ppl_cold_run = 0u;
    r = np2k_new_result(0x100000u, 0u, ++seq);
    rec = r + 0x10u;
    r[8] = 0u;                        /* Nikon: no subject copied! */
    r[9] = 1u; r[10] = 1u;            /* stale dirty rec1/rec2!    */
    rec[8] = 1u;                      /* Nikon: drop_flag = 1!     */
    put32le(rec + 0x0Cu, 3u);         /* Nikon: stale state = 3!   */
    put32le(rec + 0x14u, 1u);         /* stale cls = 1             */
    put32le(rec + 0x18u, 1u);         /* stale valid = 1           */
    np2k_put16(rec + 0x80u, 0x0101u); /* dirty P4 trailing flags!  */
    /* Real Z8 Person #1 eye=443 + head=518 via z8p_result_hook (mode==2!) */
    memset(bb, 0, sizeof(bb));
    bb[0].x = 233u; bb[0].y = 94u;  bb[0].w = 9u;  bb[0].h = 9u;  bb[0].score = 443u; bb[0].cls = 0u;
    bb[1].x = 235u; bb[1].y = 100u; bb[1].w = 41u; bb[1].h = 37u; bb[1].score = 518u; bb[1].cls = 3u;
    np2k_h2_boxes(bb, 2u);
    CHECK(z8p_np2k_people_fuse(c, r) == 0 && r[8] == 0u && rec[8] == 1u &&
          np2k_get16(rec + 0x78u) == 0u && live->skm.ppl_cold_peek == 0u,
          "0479 mode0 People cold empty scene returns 0");
    live->saved_ppl_valid = 1u;
    live->saved_ppl_cv = z8p_test_cv;
    live->saved_ppl_cx = (uint16_t)z8p_np2k_map_x(233u);
    live->saved_ppl_cy = (uint16_t)z8p_np2k_map_y(94u);
    live->saved_ppl_bridge_run = 0u;
    live->vel_ppl.valid = 0u;
    live->vel_ppl.vx = 0; live->vel_ppl.vy = 0;
    {
        int pfr = z8p_np2k_people_fuse(c, r);
        CHECK(pfr == 1 && r[8] == 1u && r[9] == 0u && r[10] == 0u &&
          rec[8] == 0u && np2k_get32(rec + 0x0Cu) == 1u &&
          np2k_get32(rec + 0x10u) == 2u && np2k_get32(rec + 0x14u) == 1u &&
          np2k_get32(rec + 0x18u) == 1u &&
          np2k_get16(rec + 0x74u) == z8p_np2k_map_x(233u) &&
          np2k_get16(rec + 0x80u) == 0u &&
          np2k_get16(rec + 0x74u + 0x0Au) == 0u &&
          np2k_get16(rec + 0x24u + 0x14u * 3u + 0x0Au) == 1u &&
          live->skm.ppl_vel_lead == 0u &&
          live->fuse.bird_calls == 0u && live->skm.ppl_cold_peek == 0u,
          "0479 mode0 People clean-rec0 state=%u r9=%u p4f2=%u cp=%u",
          np2k_get32(rec + 0x0Cu), r[9], np2k_get16(rec + 0x80u),
          live->skm.ppl_cold_peek);
    }

    /* 8. UPIN + UP73 blocks serialize cleanly with valid CRC32. */
    CHECK(z8p_np2k_build(fbuf, z8p_test_dma + Z8P_NP2K_STATE_OFF) == Z8P_NP2K_FILE_BYTES &&
          np2k_get32(fbuf + 0x420u) == Z8P_NP2K_UPIN_MAGIC &&
          np2k_get32(fbuf + 0x428u) == live->upin.up_inject_total &&
          np2k_get32(fbuf + 0x440u) == Z8P_NP2K_UP73_MAGIC &&
          np2k_get32(fbuf + 0x7FCu) == z8p_crc32(fbuf, 0x7FCu),
          "0473 UPIN+UP73 serialize magic=0x%x/0x%x tot=%u",
          np2k_get32(fbuf + 0x420u), np2k_get32(fbuf + 0x440u),
          np2k_get32(fbuf + 0x428u));

    printf("R0472 tree+upstream PASS U1-odd60/U2-Person2/U3-promote/U5-yield/"
           "AFP-reject/Bird-iso/mode2-clean-rec0/UPIN+UP73\n");
}

/* ------------------------------------------------------------------ */
/* 04.73.00 a7R6-style 3-State Switching, Tier-3b/4 Tree Occlusion,   */
/* Same-Source Clamped Motion Prediction & Native IPU-700 ID Welding  */
/* ------------------------------------------------------------------ */
static void test_rel0473_a7r6_clean_tree(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    z8p_np2k_live_t *live;
    uint8_t *fc = g_np2k_ctx2;
    uint8_t *bkt = fc + 0x60u;
    uint64_t h2_va = Z8P_NP2K_CTX_STATE_VA + 0x29A8ull;
    np2k_tbox_t bb[6];

    memset(z8p_test_control, 0, 16384u);
    memset(z8p_test_dma, 0, sizeof(z8p_test_dma));
    b2_setup();
    np2k_setup_v2();
    c->cntfrq = 62500000ull;
    c->r16.lv_on = 1u;
    z8p_test_cv = 5000000000ull;
    z8p_np2k_reset(c);
    c->np2k_dual.mode_2c94 = 2u;
    c->np2k_dual.h1_last_ctx = Z8P_NP2K_CTX_STATE_VA;
    live = z8p_np2k_live();

    /* T1: State 0 (NATIVE_LOCK) + 2-frame hysteresis + IPU-700 ID Welding!
     * IPU-700 locks Person A at (100,100) [img: 500,500] while Person B stands
     * brighter at (300,100).  2 consecutive IPU-700 frames clear up_miss_active
     * and weld up_lock onto Person A (NOT Person B!).  Then calm odd60 YIELDS
     * with ZERO bucket writes -> ZERO H20 30Hz rough-eye jitter! */
    memset(bb, 0, sizeof(bb));
    /* Person A (at x=100,y=100, lower score 420) */
    bb[0].x = 100u; bb[0].y = 100u; bb[0].w = 24u; bb[0].h = 24u; bb[0].score = 420u; bb[0].cls = 3u;
    bb[1].x = 100u; bb[1].y = 96u;  bb[1].w = 8u;  bb[1].h = 8u;  bb[1].score = 380u; bb[1].cls = 0u;
    /* Person B (at x=300,y=100, higher score 680!) */
    bb[2].x = 300u; bb[2].y = 100u; bb[2].w = 24u; bb[2].h = 24u; bb[2].score = 680u; bb[2].cls = 3u;
    bb[3].x = 300u; bb[3].y = 96u;  bb[3].w = 8u;  bb[3].h = 8u;  bb[3].score = 640u; bb[3].cls = 0u;
    for (uint32_t f = 0u; f < 2u; f++) {
        z8p_test_cv += 1050000ull; /* +16.8 ms */
        np2k_init_h2_frame(0x713u, 1u, 0u);
        put32le(bkt + 0u * 0x148u + 0x00u, 500u); /* IPU Face cx=100*5 */
        put32le(bkt + 0u * 0x148u + 0x04u, 500u); /* IPU Face cy=100*5 */
        put32le(bkt + 0u * 0x148u + 0x08u, 120u); /* IPU Face bw */
        put32le(bkt + 0u * 0x148u + 0x140u, 1u);
        np2k_h2_boxes_arg(bb, 4u, h2_va);
    }
    CHECK(live->up_native_streak == 2u && live->up_miss_active == 0u &&
          live->up_lock_valid == 1u && live->up_lock_x == 100u,
          "0473 T1 IPU-700 welded to Person A lock_x=%u streak=%u",
          live->up_lock_x, live->up_native_streak);

    /* Calm odd60 frame right after NATIVE_LOCK MUST YIELD (zero bucket writes)! */
    z8p_test_cv += 1050000ull;
    np2k_init_h2_frame(0x711u, 0u, 0u);
    np2k_h2_boxes_arg(bb, 4u, h2_va);
    CHECK(live->up73.up_odd60_yield == 1u &&
          np2k_get32(bkt + 0u * 0x148u + 0x140u) == 0u &&
          np2k_get32(bkt + 4u * 0x148u + 0x140u) == 0u &&
          fc[0x26D0u] == 0u,
          "0473 T1 calm odd60 yields cleanly yield=%u", live->up73.up_odd60_yield);

    /* T2: Person A ducks behind tree -> IPU-700 misses (cnt0=0,cnt2=0)!
     * Even though bystander Person B (score 680!) is still visible at x=300,
     * Person A (now semi-occluded at x=104 with ONLY single shoulder + elbow
     * PAF chain, Tier 3b!) MUST stay welded via Spatial+Scale priority?
     * Check two subcases:
     *  (a) Person A half-hidden with Head+Shoulder (score 430) vs Person B (520)
     *      -> Spatial(+220)+Scale(+60) welds Person A (x=104*5=520)! */
    z8p_test_cv += 1050000ull;
    np2k_init_h2_frame(0x713u, 1u, 0u);
    fc[0x2730u] = 1u; /* Nikon skip_flags[0] set -> MUST be cleared to 0! */
    memset(bb, 0, sizeof(bb));
    bb[0].x = 104u; bb[0].y = 100u; bb[0].w = 22u; bb[0].h = 22u; bb[0].score = 430u; bb[0].cls = 3u;
    bb[1].x = 112u; bb[1].y = 132u; bb[1].w = 24u; bb[1].h = 24u; bb[1].score = 340u; bb[1].cls = 7u;
    bb[2].x = 300u; bb[2].y = 100u; bb[2].w = 24u; bb[2].h = 24u; bb[2].score = 520u; bb[2].cls = 3u;
    bb[3].x = 310u; bb[3].y = 132u; bb[3].w = 24u; bb[3].h = 24u; bb[3].score = 480u; bb[3].cls = 7u;
    np2k_h2_boxes_arg(bb, 4u, h2_va);
    CHECK(live->up_miss_active == 1u && live->up73.up_id_welds >= 1u &&
          fc[0x2730u] == 0u && (live->up73.up_diag_pack & 0xFFu) == 1u &&
          np2k_get32(bkt + 2u * 0x148u + 0x140u) == 1u &&
          np2k_get32(bkt + 2u * 0x148u + 0x00u) == 520u && /* Person A 104*5! */
          np2k_get16(bkt + 2u * 0x148u + 0x144u) == 500u &&
          np2k_get16(bkt + 0u * 0x148u + 0x144u) == 500u,
          "0473 T2 ID weld kept Person A cx=%u skip0=%u welds=%u",
          np2k_get32(bkt + 2u * 0x148u + 0x00u), fc[0x2730u],
          live->up73.up_id_welds);

    /*  (b) Next frame is odd60 while up_miss_active==1 -> injects at 60 fps!
     *      Person A now shows ONLY single left shoulder + left elbow below it
     *      (Tier 3b PAF vertical arm chain)! */
    z8p_test_cv += 1050000ull;
    np2k_init_h2_frame(0x711u, 0u, 0u);
    memset(bb, 0, sizeof(bb));
    bb[0].x = 106u; bb[0].y = 132u; bb[0].w = 28u; bb[0].h = 28u; bb[0].score = 350u; bb[0].cls = 7u;
    bb[1].x = 108u; bb[1].y = 164u; bb[1].w = 24u; bb[1].h = 24u; bb[1].score = 310u; bb[1].cls = 8u;
    np2k_h2_boxes_arg(bb, 2u, h2_va);
    CHECK(live->up73.up_tree_ext_hits >= 1u &&
          live->upin.up_inject_odd60 >= 1u &&
          fc[0x26D0u] == 1u &&
          np2k_get32(bkt + 2u * 0x148u + 0x140u) == 1u &&
          np2k_get32(bkt + 1u * 0x148u + 0x140u) == 1u,
          "0473 T2b Tier-3b single-shldr+elbow odd60 60fps ext=%u",
          live->up73.up_tree_ext_hits);

    /* T3: Tier 4  E2-frame temporally confirmed lone head_box vs 1-frame flicker! */
    z8p_np2k_reset(c);
    c->np2k_dual.mode_2c94 = 2u;
    c->np2k_dual.h1_last_ctx = Z8P_NP2K_CTX_STATE_VA;
    live = z8p_np2k_live();

    /* T2c: COLD START (no locked person AND no Nikon person) must REJECT weak
     * lone-eye (sc=250), lone-head (sc=260 x2 frames) and limb-only (sc=250)
     * triggers, yet still accept a genuine multi-part human (sc >= 340). */
    memset(bb, 0, sizeof(bb));
    bb[0].x = 180u; bb[0].y = 120u; bb[0].w = 10u; bb[0].h = 10u; bb[0].score = 250u; bb[0].cls = 0u;
    for (uint32_t f = 0u; f < 3u; f++) { /* 3 frames: even streak>=2 must not fire */
        z8p_test_cv += 1050000ull;
        np2k_init_h2_frame(0x713u, 1u, 0u);
        np2k_h2_boxes_arg(bb, 1u, h2_va);
    }
    CHECK(live->upin.up_inject_total == 0u &&
          np2k_get32(bkt + 0u * 0x148u + 0x140u) == 0u &&
          np2k_get32(bkt + 2u * 0x148u + 0x140u) == 0u,
          "0473 T2c cold-start lone eye rejected tot=%u", live->upin.up_inject_total);
    memset(bb, 0, sizeof(bb));
    bb[0].x = 190u; bb[0].y = 92u; bb[0].w = 14u; bb[0].h = 14u; bb[0].score = 260u; bb[0].cls = 3u;
    for (uint32_t f = 0u; f < 3u; f++) {
        z8p_test_cv += 1050000ull;
        np2k_init_h2_frame(0x713u, 1u, 0u);
        np2k_h2_boxes_arg(bb, 1u, h2_va);
    }
    CHECK(live->upin.up_inject_total == 0u &&
          np2k_get32(bkt + 2u * 0x148u + 0x140u) == 0u,
          "0473 T2c cold-start lone head rejected tot=%u", live->upin.up_inject_total);
    memset(bb, 0, sizeof(bb));
    bb[0].x = 106u; bb[0].y = 132u; bb[0].w = 28u; bb[0].h = 28u; bb[0].score = 250u; bb[0].cls = 7u;
    bb[1].x = 108u; bb[1].y = 164u; bb[1].w = 24u; bb[1].h = 24u; bb[1].score = 250u; bb[1].cls = 8u;
    bb[2].x = 104u; bb[2].y = 124u; bb[2].w = 8u;  bb[2].h = 8u;  bb[2].score = 250u; bb[2].cls = 2u;
    z8p_test_cv += 1050000ull;
    np2k_init_h2_frame(0x713u, 1u, 0u);
    np2k_h2_boxes_arg(bb, 3u, h2_va);
    CHECK(live->upin.up_inject_total == 0u &&
          np2k_get32(bkt + 2u * 0x148u + 0x140u) == 0u,
          "0473 T2c cold-start limb-only rejected tot=%u", live->upin.up_inject_total);
    /* 05.29 anti-FP: real-Z8 empty-scene peaks (263 / 444) never inject. */
    for (uint32_t s = 0u; s < 2u; s++) {
        uint32_t noise = (s == 0u) ? 263u : 444u;
        memset(bb, 0, sizeof(bb));
        bb[0].x = 200u; bb[0].y = 100u; bb[0].w = 32u; bb[0].h = 32u; bb[0].score = (uint16_t)noise; bb[0].cls = 3u;
        bb[1].x = 205u; bb[1].y = 98u;  bb[1].w = 8u;  bb[1].h = 8u;  bb[1].score = (uint16_t)noise; bb[1].cls = 0u;
        for (uint32_t f = 0u; f < 3u; f++) {
            z8p_test_cv += 1050000ull;
            np2k_init_h2_frame(0x713u, 1u, 0u);
            np2k_h2_boxes_arg(bb, 2u, h2_va);
        }
        CHECK(live->upin.up_inject_total == 0u &&
              np2k_get32(bkt + 2u * 0x148u + 0x140u) == 0u,
              "0529 empty-scene noise %u rejected tot=%u", noise,
              live->upin.up_inject_total);
    }
    /* 05.29: a real cold-start human needs 2 consecutive frames. */
    memset(bb, 0, sizeof(bb));
    bb[0].x = 200u; bb[0].y = 100u; bb[0].w = 32u; bb[0].h = 32u; bb[0].score = 400u; bb[0].cls = 3u;
    bb[1].x = 205u; bb[1].y = 98u;  bb[1].w = 8u;  bb[1].h = 8u;  bb[1].score = 520u; bb[1].cls = 0u;
    z8p_test_cv += 1050000ull;
    np2k_init_h2_frame(0x713u, 1u, 0u);
    np2k_h2_boxes_arg(bb, 2u, h2_va);
    CHECK(live->upin.up_inject_total == 0u && live->up_cold_streak == 1u &&
          np2k_get32(bkt + 2u * 0x148u + 0x140u) == 0u,
          "0529 cold frame1 held tot=%u", live->upin.up_inject_total);
    z8p_test_cv += 1050000ull;
    np2k_init_h2_frame(0x713u, 1u, 0u);
    np2k_h2_boxes_arg(bb, 2u, h2_va);
    CHECK(live->upin.up_inject_total == 1u && live->up_native_seen_cv == 0ull &&
          np2k_get32(bkt + 2u * 0x148u + 0x140u) == 1u,
          "0529 cold frame2 injects, still cold tot=%u",
          live->upin.up_inject_total);
    /* 05.29: Tier 2 (head + nose, no eye) never writes Buckets 4/5. */
    memset(bb, 0, sizeof(bb));
    bb[0].x = 300u; bb[0].y = 150u; bb[0].w = 32u; bb[0].h = 32u; bb[0].score = 520u; bb[0].cls = 3u;
    bb[1].x = 305u; bb[1].y = 152u; bb[1].w = 8u;  bb[1].h = 8u;  bb[1].score = 400u; bb[1].cls = 1u;
    for (uint32_t f = 0u; f < 2u; f++) {
        z8p_test_cv += 1050000ull;
        np2k_init_h2_frame(0x713u, 1u, 0u);
        np2k_h2_boxes_arg(bb, 2u, h2_va);
    }
    CHECK(live->upin.up_inject_total == 2u &&
          live->up_native_seen_cv == 0ull &&
          np2k_get32(bkt + 2u * 0x148u + 0x140u) == 1u &&
          np2k_get32(bkt + 4u * 0x148u + 0x140u) == 0u &&
          np2k_get32(bkt + 5u * 0x148u + 0x140u) == 0u,
          "0529 Tier 2 is head-only tot=%u", live->upin.up_inject_total);

    /* T3 setup: tree-peek tracking implies an active fresh locked person. */
    z8p_np2k_reset(c);
    c->np2k_dual.mode_2c94 = 2u;
    c->np2k_dual.h1_last_ctx = Z8P_NP2K_CTX_STATE_VA;
    live = z8p_np2k_live();
    live->magic = Z8P_NP2K_LIVE_MAGIC;
    live->up_lock_valid = 1u;
    live->up_lock_x = 190u;
    live->up_lock_y = 92u;
    live->up_lock_cv = z8p_test_cv;
    live->up_native_seen_cv = z8p_test_cv;   /* 05.29: warm, not cold */
    memset(bb, 0, sizeof(bb));
    bb[0].x = 190u; bb[0].y = 92u; bb[0].w = 14u; bb[0].h = 14u; bb[0].score = 365u; bb[0].cls = 3u;
    /* Frame 1: single lone head -> MUST reject (anti-flicker)! */
    z8p_test_cv += 1050000ull;
    np2k_init_h2_frame(0x713u, 1u, 0u);
    np2k_h2_boxes_arg(bb, 1u, h2_va);
    CHECK(np2k_get32(bkt + 2u * 0x148u + 0x140u) == 0u &&
          live->up_lone_streak == 1u,
          "0473 T3 frame1 lone head rejected streak=%u", live->up_lone_streak);
    /* Frame 2 (+16.8 ms, +3 px shift): CONFIRMED -> injects Head+Face+Body! */
    z8p_test_cv += 1050000ull;
    bb[0].x = 193u; bb[0].y = 92u;
    np2k_init_h2_frame(0x713u, 1u, 0u);
    np2k_h2_boxes_arg(bb, 1u, h2_va);
    CHECK(np2k_get32(bkt + 2u * 0x148u + 0x140u) == 1u &&
          np2k_get32(bkt + 0u * 0x148u + 0x140u) == 1u &&
          live->up73.up_tree_ext_hits == 1u,
          "0473 T3 frame2 lone head confirmed ext=%u bkt2=%u",
          live->up73.up_tree_ext_hits, np2k_get32(bkt + 2u * 0x148u + 0x140u));

    /* T4: Same-source 2-frame-confirmed PDAF-safe clamped upstream motion lead
     *     + fast whip-pan odd60 injects Head+Face ONLY (ZERO rough eyes!). */
    z8p_np2k_reset(c);
    c->np2k_dual.mode_2c94 = 2u;
    c->np2k_dual.h1_last_ctx = Z8P_NP2K_CTX_STATE_VA;
    live = z8p_np2k_live();
    /* 3 coherent +10 px/frame even IPU-700 frames build native_streak>=2 AND
     * same-source velocity vx ~ +10 px/frame! */
    for (uint32_t f = 0u; f < 3u; f++) {
        uint32_t px = 120u + 10u * f;
        z8p_test_cv += 1050000ull;
        np2k_init_h2_frame(0x713u, 1u, 0u);
        put32le(bkt + 0u * 0x148u + 0x00u, px * 5u);
        put32le(bkt + 0u * 0x148u + 0x04u, 500u);
        put32le(bkt + 0u * 0x148u + 0x08u, 120u);
        put32le(bkt + 0u * 0x148u + 0x140u, 1u);
        memset(bb, 0, sizeof(bb));
        bb[0].x = (uint16_t)px; bb[0].y = 100u; bb[0].w = 24u; bb[0].h = 24u; bb[0].score = 520u; bb[0].cls = 3u;
        bb[1].x = (uint16_t)px; bb[1].y = 96u;  bb[1].w = 8u;  bb[1].h = 8u;  bb[1].score = 480u; bb[1].cls = 0u;
        np2k_h2_boxes_arg(bb, 2u, h2_va);
    }
    /* Now fast whip-pan odd60 frame at x=150 -> injects Head+Face WITH clamped
     * motion lead (150 < cx/5 <= 160), and ZERO rough eyes (bkt4==0, bkt5==0)! */
    z8p_test_cv += 1050000ull;
    np2k_init_h2_frame(0x711u, 0u, 0u);
    bb[0].x = 150u; bb[1].x = 150u;
    np2k_h2_boxes_arg(bb, 2u, h2_va);
    CHECK(live->up73.up_vel_leads >= 1u &&
          np2k_get32(bkt + 2u * 0x148u + 0x140u) == 1u &&
          np2k_get32(bkt + 2u * 0x148u + 0x00u) > 750u &&
          np2k_get32(bkt + 2u * 0x148u + 0x00u) <= 800u && /* clamped <= 10px! */
          np2k_get32(bkt + 4u * 0x148u + 0x140u) == 0u &&  /* NO rough LEye! */
          np2k_get32(bkt + 5u * 0x148u + 0x140u) == 0u,    /* NO rough REye! */
          "0473 T4 fast-pan odd60 head-only clamped lead cx=%u leads=%u e4=%u",
          np2k_get32(bkt + 2u * 0x148u + 0x00u), live->up73.up_vel_leads,
          np2k_get32(bkt + 4u * 0x148u + 0x140u));

    printf("R0473 a7R6-clean-tree PASS NATIVE_LOCK-odd60-yield/ID-weld/skip0-clear/"
           "Tier3b-PAF/Tier4-2f-head/PDAF-clamped-vel-lead/head-only-whip\n");
}

/* ------------------------------------------------------------------ */
/* 04.77.00 H20-Fast-Lock: Hook #13 Stage-2 bypass, H1 IPU-700 parallel,   */
/* UPIN promotion/DSH B2+B4/Tier 1b+2b, FUS1 P3 rescue, SP74/PD74.     */
/* ------------------------------------------------------------------ */
static void test_rel0477_h20_fast_lock(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    z8p_np2k_live_t *live;
    uint8_t *fc = g_np2k_ctx2;
    uint8_t *bkt = fc + 0x60u;
    uint8_t *a = g_np2k_arena;
    uint8_t *r, *rec;
    uint64_t h2_va = Z8P_NP2K_CTX_STATE_VA + 0x29A8ull;
    np2k_tbox_t bb[6];
    uint8_t fbuf[Z8P_NP2K_FILE_BYTES];
    uint32_t seq = 900u;
    uint32_t i, k;

    memset(z8p_test_control, 0, 16384u);
    memset(z8p_test_dma, 0, sizeof(z8p_test_dma));
    b2_setup();
    np2k_setup_v2();
    c->cntfrq = 62500000ull;
    c->r16.lv_on = 1u;
    z8p_test_cv = 9000000000ull;
    z8p_np2k_reset(c);
    c->np2k_dual.mode_2c94 = 2u;
    c->np2k_dual.h1_last_ctx = Z8P_NP2K_CTX_STATE_VA;
    live = z8p_np2k_live();

    /* ---- A. Hook #13 04.79: ALWAYS keeps native Stage-2 fine eyes --- */
    np2k_init_h2_frame(0x713u, 1u, 0u);
    put32le(bkt + 0x140u, 1u);          /* cnt0 = 1 */
    put32le(bkt + 0x08u, 400u);         /* fw = 400 */
    np2k_put16(fc + 0x28C0u, 1920u);    /* img_w = 1920 */
    live->magic = Z8P_NP2K_LIVE_MAGIC;
    live->up_eye_streak = 2u;
    live->up_eye_cv = z8p_test_cv;
    live->up_s2_skipped_flag = 1u;
    live->hz60.h1_ppl_60hz_skips = 0u;
    live->hz60.h1_ppl_60hz_bail = 0u;
    live->hz60.h1_ppl_60hz_elig = 0u;
    live->h1_start_cv_lo = 0u;
    live->s1_dt_min = 0u; live->s1_dt_max = 0u; live->s1_dt_last = 0u;
    CHECK(z8p_s2_should_skip(Z8P_NP2K_CTX_STATE_VA) == 0u &&
          live->up_s2_skipped_flag == 0u &&
          live->hz60.h1_ppl_60hz_skips == 0u &&
          live->hz60.h1_ppl_60hz_bail == 1u &&
          live->hz60.h1_ppl_60hz_elig == 1u &&
          live->native_case1_cv == z8p_test_cv,
          "0479 H13 medium face never skips flag=%u skips=%u bail=%u",
          live->up_s2_skipped_flag, live->hz60.h1_ppl_60hz_skips,
          live->hz60.h1_ppl_60hz_bail);

    /* Distant tiny face also never skips now (bail still increments). */
    put32le(bkt + 0x08u, 100u);
    CHECK(z8p_s2_should_skip(Z8P_NP2K_CTX_STATE_VA) == 0u &&
          live->up_s2_skipped_flag == 0u &&
          live->hz60.h1_ppl_60hz_bail == 2u,
          "0479 H13 distant tiny face never skips");
    put32le(bkt + 0x08u, 400u);

    /* Unsteady eye lock (< 2) also never skips. */
    live->up_eye_streak = 1u;
    CHECK(z8p_s2_should_skip(Z8P_NP2K_CTX_STATE_VA) == 0u &&
          live->up_s2_skipped_flag == 0u &&
          live->hz60.h1_ppl_60hz_bail == 3u,
          "0479 H13 streak<2 never skips");
    live->up_eye_streak = 2u;

    /* Bird / Animal never skip and do not touch People counters. */
    c->np2k_dual.mode_2c94 = 5u;
    CHECK(z8p_s2_should_skip(Z8P_NP2K_CTX_STATE_VA) == 0u,
          "0474 H13 Bird never skips");
    c->np2k_dual.mode_2c94 = 1u;
    CHECK(z8p_s2_should_skip(Z8P_NP2K_CTX_STATE_VA) == 0u,
          "0474 H13 Animal never skips");
    c->np2k_dual.mode_2c94 = 2u;
    CHECK(live->hz60.h1_ppl_60hz_bail == 3u &&
          live->hz60.h1_ppl_60hz_elig == 3u,
          "0479 H13 Bird/Animal leave People counters alone");
    /* Wrong frame_ctx keeps native Stage 2 and does not stamp native cv. */
    live->native_case1_cv = 0ull;
    CHECK(z8p_s2_should_skip(Z8P_NP2K_CTX_STATE_VA + 0x100ull) == 0u &&
          live->native_case1_cv == 0ull &&
          live->hz60.h1_ppl_60hz_bail == 4u,
          "0474 H13 wrong frame_ctx keeps stock");

    /* ---- A2. Hook #13 04.79: calm/active/motion all keep Stage 2 ---- */
    np2k_init_h2_frame(0x713u, 1u, 0u);
    put32le(bkt + 0x140u, 1u);
    put32le(bkt + 0x08u, 400u);
    np2k_put16(fc + 0x28C0u, 1920u);
    live->magic = Z8P_NP2K_LIVE_MAGIC;
    live->up_eye_streak = 2u;
    live->up_eye_cv = z8p_test_cv;
    live->up_vel_vx = 0; live->up_vel_vy = 0;
    live->up_vel_sx = 0u; live->up_vel_sy = 0u;
    live->hz60.shoot_mode_last = 0x200u;
    live->hz60.sched_cfg_last = 0u;
    live->hz60.h1_ppl_60hz_bail = 0u;
    live->up_s2_skipped_flag = 1u;
    CHECK(z8p_s2_should_skip(Z8P_NP2K_CTX_STATE_VA) == 0u &&
          live->up_s2_skipped_flag == 0u &&
          live->hz60.h1_ppl_60hz_bail == 1u &&
          live->hz60.h1_ppl_60hz_skips == 0u,
          "0479 H13 calm unpressed still runs native Stage 2");
    live->hz60.shoot_mode_last = 0x20Du;
    CHECK(z8p_s2_should_skip(Z8P_NP2K_CTX_STATE_VA) == 0u &&
          live->up_s2_skipped_flag == 0u &&
          live->hz60.h1_ppl_60hz_bail == 2u,
          "0477 H13 half/full-press 0x20d keeps native Stage 2");
    live->hz60.shoot_mode_last = 0x200u;
    live->hz60.sched_cfg_last = 0x0101u;
    CHECK(z8p_s2_should_skip(Z8P_NP2K_CTX_STATE_VA) == 0u &&
          live->up_s2_skipped_flag == 0u &&
          live->hz60.h1_ppl_60hz_bail == 3u,
          "0477 H13 sched 0x0101 keeps native Stage 2");
    live->hz60.sched_cfg_last = 0u;
    live->up_vel_vx = 32; live->up_vel_sx = 2u;
    CHECK(z8p_s2_should_skip(Z8P_NP2K_CTX_STATE_VA) == 0u &&
          live->up_s2_skipped_flag == 0u &&
          live->hz60.h1_ppl_60hz_bail == 4u,
          "0477 H13 fast motion >=32 keeps native Stage 2");
    live->up_vel_vx = 31;
    CHECK(z8p_s2_should_skip(Z8P_NP2K_CTX_STATE_VA) == 0u &&
          live->up_s2_skipped_flag == 0u &&
          live->hz60.h1_ppl_60hz_bail == 5u,
          "0479 H13 calm motion <32 also keeps native Stage 2");
    live->up_vel_vx = 0; live->up_vel_sy = 0u;
    put32le(bkt + 0x08u, 90u);
    CHECK(z8p_s2_should_skip(Z8P_NP2K_CTX_STATE_VA) == 0u &&
          live->hz60.h1_ppl_60hz_bail == 6u,
          "0477 H13 tiny face keeps stock");
    put32le(bkt + 0x08u, 400u);

    /* ---- B. H1 keeps IPU-700 bit 1 ON every People frame ------------ */
    memset(&c->np2k_dual, 0, sizeof(c->np2k_dual));
    c->np2k_dual.mode_2c94 = 2u;
    c->np2k_dual.h1_last_ctx = Z8P_NP2K_CTX_STATE_VA;
    c->r16.lv_on = 1u;
    np2k_put64(g_np2k_ctx + 0x000u, 0x0E19421800ull);
    put32le(a + 0x1000u + 0x2C94u, 2u);   /* H1 cfg People mode */
    for (i = 0u; i < 2u; i++) {
        put32le(fc + 0x28u, 0x703u);      /* fresh stock IPU-700 mask */
        z8p_h1_safe_launch(Z8P_NP2K_CTX_STATE_VA, Z8P_NP2K_FRAME_LO_VA);
    }
    CHECK((np2k_get32(fc + 0x28u) & 0x12u) == 0x12u &&
          c->np2k_dual.h1_launch_1f == 2u &&
          c->np2k_dual.h1_fail_mask == 0u,
          "0474 H1 keeps IPU700+0x1F mask=0x%x launch=%llu",
          np2k_get32(fc + 0x28u),
          (unsigned long long)c->np2k_dual.h1_launch_1f);

    /* ---- B2. 04.77: IPU-760 untouched + full 60 Hz parallel -------- */
    {
        uint32_t f;
        static const uint32_t modes[3] = {2u, 1u, 5u};
        memset(&c->np2k_dual, 0, sizeof(c->np2k_dual));
        c->np2k_dual.mode_2c94 = 2u;
        c->np2k_dual.h1_last_ctx = Z8P_NP2K_CTX_STATE_VA;
        c->r16.lv_on = 1u;
        live = z8p_np2k_live();
        live->magic = Z8P_NP2K_LIVE_MAGIC;
        np2k_put64(g_np2k_ctx + 0x000u, 0x0E19421800ull);
        put32le(a + 0x1000u + 0x2C94u, 2u);
        np2k_put64(fc + 0x10u, NP2K_ARENA_VA_T + 0xE00ull);
        put32le(a + 0xE04u, 0x20Du);          /* H20 half/full-press */
        put32le(g_np2k_frame + 0x218u, 1u);   /* pack low16 = 0x0101 */
        put32le(g_np2k_frame + 0x21Cu, 1u);
        put32le(g_np2k_frame + 0x220u, 0u);
        g_np2k_frame[0x224u] = 0u;
        live->h1_burst_phase = 0u;
        live->up_last_ok_cv = 0ull;
        live->native_case1_cv = 0ull;
        live->sp74_h1_vsync_saves = 0u;
        live->ipu760_last_cv = 0ull;
        live->up_s2_skipped_flag = 1u;        /* cleared at H1 entry */
        /* 0x703 -> 0x713 on EVERY detector frame even during active
         * half-press with sched_cfg low16 = 0x0101. */
        for (f = 0u; f < 4u; f++) {
            put32le(fc + 0x28u, 0x703u);
            z8p_h1_safe_launch(Z8P_NP2K_CTX_STATE_VA, Z8P_NP2K_FRAME_LO_VA);
            CHECK(np2k_get32(fc + 0x28u) == 0x713u &&
                  live->sp74_h1_vsync_saves == 0u &&
                  live->up_s2_skipped_flag == 0u &&
                  c->np2k_dual.h1_launch_1f == f + 1u,
                  "0477 H1 full 60Hz frame%u mask=0x%x launch1f=%llu", f,
                  np2k_get32(fc + 0x28u),
                  (unsigned long long)c->np2k_dual.h1_launch_1f);
        }
        /* IPU-760 120 Hz correlation tracker (mask bit 7): untouched across
         * ALL modes, never attaches 0x10/0x04, stamps ipu760_last_cv. */
        for (f = 0u; f < 3u; f++) {
            put32le(a + 0x1000u + 0x2C94u, modes[f]);
            put32le(fc + 0x28u, 0x780u);
            z8p_h1_safe_launch(Z8P_NP2K_CTX_STATE_VA, Z8P_NP2K_FRAME_LO_VA);
            CHECK(np2k_get32(fc + 0x28u) == 0x780u &&
                  live->ipu760_last_cv == z8p_test_cv &&
                  live->sp74_h1_vsync_saves == f + 1u,
                  "0477 H1 IPU760 mode%u untouched mask=0x%x saves=%u",
                  modes[f], np2k_get32(fc + 0x28u),
                  live->sp74_h1_vsync_saves);
        }
        put32le(a + 0x1000u + 0x2C94u, 2u);
        c->np2k_dual.mode_2c94 = 2u;
        /* Hook #13 stamps native_case1_cv on pure IPU-700 hit, clears on miss. */
        put32le(bkt + 0x140u, 1u);
        put32le(bkt + 2u * 0x148u + 0x140u, 0u);
        (void)z8p_s2_should_skip(Z8P_NP2K_CTX_STATE_VA);
        CHECK(live->native_case1_cv == z8p_test_cv, "0477 H13 native hit stamps cv");
        put32le(bkt + 0x140u, 0u);
        (void)z8p_s2_should_skip(Z8P_NP2K_CTX_STATE_VA);
        CHECK(live->native_case1_cv == 0ull, "0477 H13 native miss clears cv");
    }

    /* ---- C. UPIN Stage-2-skipped eye promotion (DSH B2 + Hook #13) -- */
    z8p_np2k_reset(c);
    c->np2k_dual.mode_2c94 = 2u;
    c->np2k_dual.h1_last_ctx = Z8P_NP2K_CTX_STATE_VA;
    live = z8p_np2k_live();
    z8p_test_cv += 1050000ull;
    np2k_init_h2_frame(0x713u, 1u, 0u);
    put32le(bkt + 0x00u, 1000u);        /* IPU-700 Face cx */
    put32le(bkt + 0x04u, 500u);         /* IPU-700 Face cy */
    put32le(bkt + 0x08u, 120u);         /* IPU-700 Face bw */
    put32le(bkt + 0x140u, 1u);          /* cnt0 = 1 */
    np2k_put64(fc + 0x2720u, Z8P_NP2K_CTX_STATE_VA + 0x60ull);
    np2k_put64(a + 0xA00u + 0x18u, NP2K_ARENA_VA_T + 0x2000ull);
    for (k = 0u; k < 0xD0u; k++) a[0x2000u + k] = (uint8_t)(0xA0u + k);
    memset(bb, 0, sizeof(bb));
    bb[0].x = 200u; bb[0].y = 100u; bb[0].w = 24u; bb[0].h = 24u;
    bb[0].score = 520u; bb[0].cls = 3u;
    bb[1].x = 200u; bb[1].y = 100u; bb[1].w = 8u;  bb[1].h = 8u;
    bb[1].score = 380u; bb[1].cls = 0u;
    /* Stage 2 in flight (done4 == 0 && up_s2_skipped_flag == 0): State 0
     * MUST NOT write Buckets 4/5 or done_flags[4]. */
    np2k_h2_boxes_arg(bb, 2u, h2_va);
    CHECK(live->upin.up_inject_promote == 0u &&
          live->upin.up_inject_total == 0u &&
          np2k_get32(bkt + 4u * 0x148u + 0x140u) == 0u &&
          np2k_get32(bkt + 5u * 0x148u + 0x140u) == 0u &&
          fc[0x26D4u] == 0u &&
          (live->sp74_flags & 8u) != 0u,
          "0477 UPIN State0 in-flight blocks e4/done4 promote=%u total=%u e4=%u d4=%u",
          live->upin.up_inject_promote, live->upin.up_inject_total,
          np2k_get32(bkt + 4u * 0x148u + 0x140u), fc[0x26D4u]);
    CHECK((live->sp74_flags & 3u) == 3u &&
          live->sp74_buf2_va == NP2K_ARENA_VA_T + 0x2000ull &&
          memcmp(live->sp74_buf2, a + 0x2000u, 0xD0u) == 0 &&
          live->sp74_box[5] == 0u,
          "0477 SP74 latch flags=0x%x buf2=0x%llx",
          live->sp74_flags, (unsigned long long)live->sp74_buf2_va);

    /* Stage 2 completed with 0 eyes (done4 == 1): promote 0x1F eye. */
    z8p_test_cv += 1050000ull;
    np2k_init_h2_frame(0x713u, 1u, 1u);
    put32le(bkt + 0x00u, 1000u);
    put32le(bkt + 0x04u, 500u);
    put32le(bkt + 0x08u, 120u);
    put32le(bkt + 0x140u, 1u);
    np2k_put64(fc + 0x2720u, Z8P_NP2K_CTX_STATE_VA + 0x60ull);
    np2k_h2_boxes_arg(bb, 2u, h2_va);
    CHECK(live->upin.up_inject_promote == 1u &&
          live->upin.up_inject_total == 1u &&
          np2k_get32(bkt + 4u * 0x148u + 0x140u) == 1u &&
          np2k_get32(bkt + 4u * 0x148u + 0x00u) == 1000u &&
          np2k_get32(bkt + 4u * 0x148u + 0x04u) == 500u &&
          fc[0x26D4u] == 1u,
          "0477 UPIN done4=1 empty promotes e4=%u promote=%u",
          np2k_get32(bkt + 4u * 0x148u + 0x140u),
          live->upin.up_inject_promote);

    /* Stage 2 genuinely skipped (up_s2_skipped_flag == 1, done4 == 0):
     * promote and arm done_flags[4] + head count. */
    z8p_test_cv += 1050000ull;
    np2k_init_h2_frame(0x713u, 1u, 0u);
    put32le(bkt + 0x00u, 1000u);
    put32le(bkt + 0x04u, 500u);
    put32le(bkt + 0x08u, 120u);
    put32le(bkt + 0x140u, 1u);
    np2k_put64(fc + 0x2720u, Z8P_NP2K_CTX_STATE_VA + 0x60ull);
    live->up_s2_skipped_flag = 1u;
    np2k_h2_boxes_arg(bb, 2u, h2_va);
    CHECK(live->upin.up_inject_promote == 2u &&
          live->upin.up_inject_total == 2u &&
          np2k_get32(bkt + 4u * 0x148u + 0x140u) == 1u &&
          fc[0x26D4u] == 1u && np2k_get16(fc + 0x2788u) == 1u,
          "0477 UPIN skipped-flag promotes e4=%u d4=%u hcnt=%u",
          np2k_get32(bkt + 4u * 0x148u + 0x140u), fc[0x26D4u],
          np2k_get16(fc + 0x2788u));

    /* Stage 2 produced a native eye: 100% yield, never touch Buckets 4/5. */
    {
        uint32_t ip0 = (live->upin.up_skip_pack >> 16) & 0xFFu;
        uint32_t total0 = live->upin.up_inject_total;
        z8p_test_cv += 1050000ull;
        np2k_init_h2_frame(0x713u, 1u, 0u);
        put32le(bkt + 0x00u, 1000u);
        put32le(bkt + 0x04u, 500u);
        put32le(bkt + 0x08u, 120u);
        put32le(bkt + 0x140u, 1u);
        put32le(bkt + 4u * 0x148u + 0x140u, 1u);
        np2k_put64(fc + 0x2720u, Z8P_NP2K_CTX_STATE_VA + 0x60ull);
        np2k_h2_boxes_arg(bb, 2u, h2_va);
        CHECK(np2k_get32(bkt + 4u * 0x148u + 0x140u) == 1u &&
              live->upin.up_inject_total == total0 &&
              ((live->upin.up_skip_pack >> 16) & 0xFFu) > ip0,
              "0474 UPIN native-eye yields e4=%u total=%u",
              np2k_get32(bkt + 4u * 0x148u + 0x140u),
              live->upin.up_inject_total);
    }

    /* DSH B2 mismatch: never write Buckets 4/5. */
    z8p_np2k_reset(c);
    c->np2k_dual.mode_2c94 = 2u;
    c->np2k_dual.h1_last_ctx = Z8P_NP2K_CTX_STATE_VA;
    live = z8p_np2k_live();
    z8p_test_cv += 1050000ull;
    np2k_init_h2_frame(0x713u, 1u, 0u);
    put32le(bkt + 0x00u, 1000u);
    put32le(bkt + 0x04u, 500u);
    put32le(bkt + 0x08u, 120u);
    put32le(bkt + 0x140u, 1u);
    np2k_put64(fc + 0x2720u, Z8P_NP2K_CTX_STATE_VA + 0x2000ull);
    np2k_h2_boxes_arg(bb, 2u, h2_va);
    CHECK(live->sp74_bkt_mismatch >= 1u &&
          np2k_get32(bkt + 4u * 0x148u + 0x140u) == 0u,
          "0477 DSH B2 mismatch blocks e4 mismatch=%u",
          live->sp74_bkt_mismatch);

    /* ---- C3. 04.77 UPIN guards + border/anatomical filters ---------- */
    /* IPU-760 frame: never inject, increment up_odd60_yield only. */
    z8p_np2k_reset(c);
    c->np2k_dual.mode_2c94 = 2u;
    c->np2k_dual.h1_last_ctx = Z8P_NP2K_CTX_STATE_VA;
    live = z8p_np2k_live();
    z8p_test_cv += 1050000ull;
    np2k_init_h2_frame(0x780u, 1u, 1u);
    live->magic = Z8P_NP2K_LIVE_MAGIC;
    live->up_eye_streak = 2u;
    np2k_h2_boxes_arg(bb, 2u, h2_va);
    CHECK(live->up73.up_odd60_yield == 1u &&
          live->upin.up_inject_total == 0u &&
          live->up_eye_streak == 2u &&
          np2k_get32(bkt + 0u * 0x148u + 0x140u) == 0u &&
          np2k_get32(bkt + 4u * 0x148u + 0x140u) == 0u &&
          fc[0x26D0u] == 1u && fc[0x26D4u] == 1u,
          "0477 UPIN IPU-760 guard yield=%u inj=%u streak=%u",
          live->up73.up_odd60_yield, live->upin.up_inject_total,
          live->up_eye_streak);

    /* IPU-700 scheduled but Stage 1 not done (done0 == 0): clean return,
     * done0_0 counter increments, zero bucket writes. */
    z8p_np2k_reset(c);
    c->np2k_dual.mode_2c94 = 2u;
    c->np2k_dual.h1_last_ctx = Z8P_NP2K_CTX_STATE_VA;
    live = z8p_np2k_live();
    z8p_test_cv += 1050000ull;
    np2k_init_h2_frame(0x713u, 0u, 0u);
    live->magic = Z8P_NP2K_LIVE_MAGIC;
    live->up_eye_streak = 2u;
    np2k_h2_boxes_arg(bb, 2u, h2_va);
    CHECK(((live->upin.up_skip_pack >> 8) & 0xFFu) == 1u &&
          live->upin.up_inject_total == 0u &&
          live->up_eye_streak == 2u &&
          np2k_get32(bkt + 0u * 0x148u + 0x140u) == 0u &&
          np2k_get32(bkt + 2u * 0x148u + 0x140u) == 0u &&
          np2k_get32(bkt + 4u * 0x148u + 0x140u) == 0u &&
          fc[0x26D0u] == 0u && fc[0x26D4u] == 0u,
          "0477 UPIN d0_0 guard cnt=%u inj=%u streak=%u",
          (uint32_t)((live->upin.up_skip_pack >> 8) & 0xFFu),
          live->upin.up_inject_total, live->up_eye_streak);

    /* Bottom-border phantom eye (165,235) sc=306 + shoulder (152,244) sc=284:
     * BOTH filtered, zero injection. */
    z8p_np2k_reset(c);
    c->np2k_dual.mode_2c94 = 2u;
    c->np2k_dual.h1_last_ctx = Z8P_NP2K_CTX_STATE_VA;
    live = z8p_np2k_live();
    z8p_test_cv += 1050000ull;
    np2k_init_h2_frame(0x713u, 1u, 1u);
    memset(bb, 0, sizeof(bb));
    bb[0].x = 165u; bb[0].y = 235u; bb[0].w = 10u; bb[0].h = 10u;
    bb[0].score = 306u; bb[0].cls = 0u;
    bb[1].x = 152u; bb[1].y = 244u; bb[1].w = 14u; bb[1].h = 14u;
    bb[1].score = 284u; bb[1].cls = 7u;
    np2k_h2_boxes_arg(bb, 2u, h2_va);
    CHECK(live->upin.up_inject_total == 0u &&
          np2k_get32(bkt + 2u * 0x148u + 0x140u) == 0u &&
          np2k_get32(bkt + 4u * 0x148u + 0x140u) == 0u,
          "0477 UPIN border phantom filtered inj=%u",
          live->upin.up_inject_total);

    /* Real edge subject (score >= 360) at x <= 6 is preserved. */
    z8p_np2k_reset(c);
    c->np2k_dual.mode_2c94 = 2u;
    c->np2k_dual.h1_last_ctx = Z8P_NP2K_CTX_STATE_VA;
    live = z8p_np2k_live();
    z8p_test_cv += 1050000ull;
    np2k_init_h2_frame(0x713u, 1u, 1u);
    memset(bb, 0, sizeof(bb));
    bb[0].x = 3u; bb[0].y = 128u; bb[0].w = 12u; bb[0].h = 12u;
    bb[0].score = 520u; bb[0].cls = 0u;
    bb[1].x = 5u; bb[1].y = 130u; bb[1].w = 24u; bb[1].h = 24u;
    bb[1].score = 450u; bb[1].cls = 3u;
    np2k_h2_boxes_arg(bb, 2u, h2_va);
    CHECK(live->upin.up_inject_total == 0u,
          "0529 UPIN cold edge subject waits for frame 2");
    z8p_test_cv += 1050000ull;
    np2k_init_h2_frame(0x713u, 1u, 1u);
    np2k_h2_boxes_arg(bb, 2u, h2_va);
    CHECK(live->upin.up_inject_total >= 1u &&
          np2k_get32(bkt + 2u * 0x148u + 0x140u) == 1u,
          "0477 UPIN real edge subject kept inj=%u e2=%u",
          live->upin.up_inject_total,
          np2k_get32(bkt + 2u * 0x148u + 0x140u));

    /* Anatomical Tier-1 rule: neck/shoulder (cls 4/7) level/above the eye
     * must NOT corroborate; strictly below (ey_y + 10) corroborates. */
    z8p_np2k_reset(c);
    c->np2k_dual.mode_2c94 = 2u;
    c->np2k_dual.h1_last_ctx = Z8P_NP2K_CTX_STATE_VA;
    live = z8p_np2k_live();
    z8p_test_cv += 1050000ull;
    np2k_init_h2_frame(0x713u, 1u, 1u);
    memset(bb, 0, sizeof(bb));
    bb[0].x = 150u; bb[0].y = 100u; bb[0].w = 9u; bb[0].h = 9u;
    bb[0].score = 350u; bb[0].cls = 0u;
    bb[1].x = 152u; bb[1].y = 104u; bb[1].w = 20u; bb[1].h = 20u;
    bb[1].score = 300u; bb[1].cls = 7u;
    live->magic = Z8P_NP2K_LIVE_MAGIC;
    live->up_native_seen_cv = z8p_test_cv; /* warm: test anatomy, not cold */
    np2k_h2_boxes_arg(bb, 2u, h2_va);
    CHECK(live->upin.up_inject_total == 0u &&
          np2k_get32(bkt + 2u * 0x148u + 0x140u) == 0u,
          "0477 UPIN eye+level-shoulder rejected inj=%u",
          live->upin.up_inject_total);

    z8p_np2k_reset(c);
    c->np2k_dual.mode_2c94 = 2u;
    c->np2k_dual.h1_last_ctx = Z8P_NP2K_CTX_STATE_VA;
    live = z8p_np2k_live();
    z8p_test_cv += 1050000ull;
    np2k_init_h2_frame(0x713u, 1u, 1u);
    bb[1].y = 140u;
    live->magic = Z8P_NP2K_LIVE_MAGIC;
    live->up_native_seen_cv = z8p_test_cv;
    np2k_h2_boxes_arg(bb, 2u, h2_va);
    CHECK(live->upin.up_inject_total >= 1u &&
          np2k_get32(bkt + 4u * 0x148u + 0x140u) == 1u,
          "0477 UPIN eye+below-shoulder accepted inj=%u e4=%u",
          live->upin.up_inject_total,
          np2k_get32(bkt + 4u * 0x148u + 0x140u));

    /* Tier 1: eye + shoulder (cls 7) corroborates, and 2 frames build the
     * steady corroborated-eye lock consumed by Hook #13. */
    z8p_np2k_reset(c);
    c->np2k_dual.mode_2c94 = 2u;
    c->np2k_dual.h1_last_ctx = Z8P_NP2K_CTX_STATE_VA;
    live = z8p_np2k_live();
    memset(bb, 0, sizeof(bb));
    bb[0].x = 120u; bb[0].y = 100u; bb[0].w = 9u;  bb[0].h = 9u;
    bb[0].score = 360u; bb[0].cls = 0u;
    bb[1].x = 124u; bb[1].y = 140u; bb[1].w = 24u; bb[1].h = 24u;
    bb[1].score = 330u; bb[1].cls = 7u;
    z8p_test_cv += 1050000ull;
    live->magic = Z8P_NP2K_LIVE_MAGIC;
    live->up_native_seen_cv = z8p_test_cv;
    np2k_init_h2_frame(0x713u, 1u, 0u);
    np2k_h2_boxes_arg(bb, 2u, h2_va);
    CHECK(live->up_eye_streak == 1u &&
          np2k_get32(bkt + 4u * 0x148u + 0x140u) == 1u &&
          (live->upin.up_tier_pack & 0xFFu) >= 1u,
          "0474 UPIN eye+shoulder Tier1 streak=%u e4=%u",
          live->up_eye_streak,
          np2k_get32(bkt + 4u * 0x148u + 0x140u));
    z8p_test_cv += 1050000ull;
    np2k_init_h2_frame(0x713u, 1u, 0u);
    np2k_h2_boxes_arg(bb, 2u, h2_va);
    CHECK(live->up_eye_streak == 2u && live->up_eye_cv == z8p_test_cv,
          "0474 UPIN eye+shoulder Tier1 streak2=%u", live->up_eye_streak);
    /* Integrated Hook #13 04.79: the just-updated corroborated eye lock +
     * medium face still keeps native Stage 2 (never skips). */
    put32le(bkt + 0x140u, 1u);
    put32le(bkt + 0x08u, 400u);
    np2k_put16(fc + 0x28C0u, 1920u);
    CHECK(z8p_s2_should_skip(Z8P_NP2K_CTX_STATE_VA) == 0u &&
          live->up_s2_skipped_flag == 0u &&
          live->native_case1_cv == z8p_test_cv,
          "0479 H13 integrated never skips on steady eye lock");

    /* Regression check: up_eye_streak MUST also increment during NATIVE_LOCK
     * (normal every-frame Nikon IPU-700 cnt0 == 1). */
    z8p_np2k_reset(c);
    c->np2k_dual.mode_2c94 = 2u;
    c->np2k_dual.h1_last_ctx = Z8P_NP2K_CTX_STATE_VA;
    live = z8p_np2k_live();
    z8p_test_cv += 1050000ull;
    np2k_init_h2_frame(0x713u, 1u, 0u);
    put32le(bkt + 0x00u, 600u);         /* welded Nikon face at (120,100)*5 */
    put32le(bkt + 0x04u, 500u);
    put32le(bkt + 0x08u, 400u);
    put32le(bkt + 0x140u, 1u);          /* Nikon IPU-700 already found Face */
    np2k_put16(fc + 0x28C0u, 1920u);
    np2k_h2_boxes_arg(bb, 2u, h2_va);
    CHECK(live->up_eye_streak == 1u && live->up_eye_cv == z8p_test_cv &&
          np2k_get32(bkt + 4u * 0x148u + 0x140u) == 0u &&
          fc[0x26D4u] == 0u,
          "0477 NATIVE_LOCK streak1=%u e4=%u d4=%u",
          live->up_eye_streak, np2k_get32(bkt + 4u * 0x148u + 0x140u),
          fc[0x26D4u]);
    z8p_test_cv += 1050000ull;
    np2k_init_h2_frame(0x713u, 1u, 0u);
    put32le(bkt + 0x00u, 600u);
    put32le(bkt + 0x04u, 500u);
    put32le(bkt + 0x08u, 400u);
    put32le(bkt + 0x140u, 1u);
    np2k_put16(fc + 0x28C0u, 1920u);
    np2k_h2_boxes_arg(bb, 2u, h2_va);
    CHECK(live->up_eye_streak == 2u && live->up_eye_cv == z8p_test_cv &&
          z8p_s2_should_skip(Z8P_NP2K_CTX_STATE_VA) == 0u &&
          live->up_s2_skipped_flag == 0u,
          "0479 NATIVE_LOCK streak2=%u never skips H13", live->up_eye_streak);

    /* Tier 1b: a single tree-peek eye needs >= 360 AND a fresh lock <= 40 px. */
    z8p_np2k_reset(c);
    c->np2k_dual.mode_2c94 = 2u;
    c->np2k_dual.h1_last_ctx = Z8P_NP2K_CTX_STATE_VA;
    live = z8p_np2k_live();
    memset(bb, 0, sizeof(bb));
    bb[0].x = 250u; bb[0].y = 120u; bb[0].w = 9u; bb[0].h = 9u;
    bb[0].score = 400u; bb[0].cls = 0u;
    z8p_test_cv += 1050000ull;
    live->magic = Z8P_NP2K_LIVE_MAGIC;
    live->up_native_seen_cv = z8p_test_cv;
    live->up_lock_valid = 1u; live->up_lock_x = 60u; live->up_lock_y = 60u;
    live->up_lock_cv = z8p_test_cv;
    np2k_init_h2_frame(0x713u, 1u, 0u);
    np2k_h2_boxes_arg(bb, 1u, h2_va);
    CHECK(np2k_get32(bkt + 2u * 0x148u + 0x140u) == 0u &&
          live->up_lone_eye_streak == 0u,
          "0474 UPIN Tier1b far from lock rejected streak=%u",
          live->up_lone_eye_streak);
    z8p_test_cv += 1050000ull;
    bb[0].x = 252u;
    live->up_lock_x = 250u; live->up_lock_y = 120u;
    live->up_lock_cv = z8p_test_cv;
    np2k_init_h2_frame(0x713u, 1u, 0u);
    np2k_h2_boxes_arg(bb, 1u, h2_va);
    CHECK(np2k_get32(bkt + 2u * 0x148u + 0x140u) == 1u &&
          np2k_get32(bkt + 0u * 0x148u + 0x140u) == 1u &&
          live->up73.up_tree_ext_hits >= 1u && live->up_eye_streak == 0u,
          "0474 UPIN Tier1b near-lock accepted ext=%u e2=%u",
          live->up73.up_tree_ext_hits,
          np2k_get32(bkt + 2u * 0x148u + 0x140u));

    /* Tier 2b: nose + shoulder synthesizes a head/eye candidate. */
    z8p_np2k_reset(c);
    c->np2k_dual.mode_2c94 = 2u;
    c->np2k_dual.h1_last_ctx = Z8P_NP2K_CTX_STATE_VA;
    live = z8p_np2k_live();
    memset(bb, 0, sizeof(bb));
    bb[0].x = 150u; bb[0].y = 120u; bb[0].w = 12u; bb[0].h = 10u;
    bb[0].score = 330u; bb[0].cls = 1u;
    bb[1].x = 150u; bb[1].y = 150u; bb[1].w = 24u; bb[1].h = 24u;
    bb[1].score = 260u; bb[1].cls = 7u;
    z8p_test_cv += 1050000ull;
    live->magic = Z8P_NP2K_LIVE_MAGIC;
    live->up_native_seen_cv = z8p_test_cv;
    live->up_lock_valid = 1u; live->up_lock_x = 150u; live->up_lock_y = 120u;
    live->up_lock_cv = z8p_test_cv;
    np2k_init_h2_frame(0x713u, 1u, 0u);
    np2k_h2_boxes_arg(bb, 2u, h2_va);
    CHECK(np2k_get32(bkt + 2u * 0x148u + 0x140u) == 1u &&
          ((live->upin.up_tier_pack >> 8) & 0xFFu) >= 1u &&
          live->up73.up_tree_ext_hits >= 1u,
          "0474 UPIN Tier2b nose+shoulder e2=%u tier2=%u",
          np2k_get32(bkt + 2u * 0x148u + 0x140u),
          (live->upin.up_tier_pack >> 8) & 0xFFu);

    /* DSH B4: Nikon missed Body behind the tree -> append Bucket 1. */
    z8p_np2k_reset(c);
    c->np2k_dual.mode_2c94 = 2u;
    c->np2k_dual.h1_last_ctx = Z8P_NP2K_CTX_STATE_VA;
    live = z8p_np2k_live();
    memset(bb, 0, sizeof(bb));
    bb[0].x = 200u; bb[0].y = 100u; bb[0].w = 24u; bb[0].h = 24u;
    bb[0].score = 340u; bb[0].cls = 7u;
    bb[1].x = 208u; bb[1].y = 100u; bb[1].w = 24u; bb[1].h = 24u;
    bb[1].score = 345u; bb[1].cls = 7u; /* Tier 3a: both >= 340 */
    z8p_test_cv += 1050000ull;
    /* Tier 3a is lock-gated even in State 0. */
    live->magic = Z8P_NP2K_LIVE_MAGIC;
    live->up_lock_valid = 1u; live->up_lock_x = 204u; live->up_lock_y = 100u;
    live->up_lock_cv = z8p_test_cv;
    np2k_init_h2_frame(0x713u, 1u, 0u);
    put32le(bkt + 0x00u, 1020u);        /* welded candidate at (204,100)*5 */
    put32le(bkt + 0x04u, 500u);
    put32le(bkt + 0x08u, 120u);
    put32le(bkt + 0x140u, 1u);
    np2k_put64(fc + 0x2720u, Z8P_NP2K_CTX_STATE_VA + 0x60ull);
    np2k_h2_boxes_arg(bb, 2u, h2_va);
    CHECK(np2k_get32(bkt + 1u * 0x148u + 0x140u) == 1u &&
          np2k_get16(bkt + 1u * 0x148u + 0x144u) == 500u &&
          np2k_get32(bkt + 4u * 0x148u + 0x140u) == 0u,
          "0474 DSH B4 body append cnt1=%u",
          np2k_get32(bkt + 1u * 0x148u + 0x140u));

    /* ---- C2. UPIN medium-distance SP74-like rescue (ELF3 240 floor) -- */
    z8p_np2k_reset(c);
    c->np2k_dual.mode_2c94 = 2u;
    c->np2k_dual.h1_last_ctx = Z8P_NP2K_CTX_STATE_VA;
    live = z8p_np2k_live();
    memset(bb, 0, sizeof(bb));
    bb[0].x = 200u; bb[0].y = 100u; bb[0].w = 24u; bb[0].h = 24u;
    bb[0].score = 250u; bb[0].cls = 3u;   /* medium head_box */
    bb[1].x = 200u; bb[1].y = 100u; bb[1].w = 10u; bb[1].h = 8u;
    bb[1].score = 230u; bb[1].cls = 1u;   /* nose cue */
    z8p_test_cv += 1050000ull;
    live->magic = Z8P_NP2K_LIVE_MAGIC;
    live->up_native_seen_cv = z8p_test_cv;
    live->up_lock_valid = 1u; live->up_lock_x = 200u; live->up_lock_y = 100u;
    live->up_lock_cv = z8p_test_cv;
    np2k_init_h2_frame(0x713u, 1u, 0u);
    np2k_h2_boxes_arg(bb, 2u, h2_va);
    CHECK(live->upin.up_inject_total == 0u &&
          np2k_get32(bkt + 2u * 0x148u + 0x140u) == 0u,
          "0529 UPIN low head 250+nose 230 rejected");
    bb[0].score = 350u; bb[1].score = 280u;
    z8p_test_cv += 1050000ull;
    live->up_lock_cv = z8p_test_cv;
    np2k_init_h2_frame(0x713u, 1u, 0u);
    np2k_h2_boxes_arg(bb, 2u, h2_va);
    CHECK(np2k_get32(bkt + 0u * 0x148u + 0x140u) == 1u &&
          np2k_get32(bkt + 1u * 0x148u + 0x140u) == 1u &&
          np2k_get32(bkt + 2u * 0x148u + 0x140u) == 1u &&
          ((live->upin.up_tier_pack >> 8) & 0xFFu) >= 1u,
          "0477 UPIN medium T2 head 350+nose 280 e0=%u e1=%u e2=%u t2=%u",
          np2k_get32(bkt + 0u * 0x148u + 0x140u),
          np2k_get32(bkt + 1u * 0x148u + 0x140u),
          np2k_get32(bkt + 2u * 0x148u + 0x140u),
          (live->upin.up_tier_pack >> 8) & 0xFFu);

    z8p_np2k_reset(c);
    c->np2k_dual.mode_2c94 = 2u;
    c->np2k_dual.h1_last_ctx = Z8P_NP2K_CTX_STATE_VA;
    live = z8p_np2k_live();
    memset(bb, 0, sizeof(bb));
    bb[0].x = 150u; bb[0].y = 150u; bb[0].w = 24u; bb[0].h = 24u;
    bb[0].score = 259u; bb[0].cls = 7u;   /* SP74-like left shoulder */
    bb[1].x = 210u; bb[1].y = 150u; bb[1].w = 24u; bb[1].h = 24u;
    bb[1].score = 259u; bb[1].cls = 7u;   /* SP74-like right shoulder */
    bb[2].x = 180u; bb[2].y = 140u; bb[2].w = 8u;  bb[2].h = 8u;
    bb[2].score = 225u; bb[2].cls = 2u;   /* ear anchor */
    z8p_test_cv += 1050000ull;
    live->magic = Z8P_NP2K_LIVE_MAGIC;
    live->up_native_seen_cv = z8p_test_cv;
    live->up_lock_valid = 1u; live->up_lock_x = 180u; live->up_lock_y = 140u;
    live->up_lock_cv = z8p_test_cv;
    np2k_init_h2_frame(0x713u, 1u, 0u);
    np2k_h2_boxes_arg(bb, 3u, h2_va);
    CHECK(live->upin.up_inject_total == 0u &&
          np2k_get32(bkt + 2u * 0x148u + 0x140u) == 0u,
          "0529 UPIN low shoulders 259/259 rejected");
    bb[0].score = 320u; bb[1].score = 320u; bb[2].score = 270u;
    z8p_test_cv += 1050000ull;
    live->up_lock_cv = z8p_test_cv;
    np2k_init_h2_frame(0x713u, 1u, 0u);
    np2k_h2_boxes_arg(bb, 3u, h2_va);
    CHECK(np2k_get32(bkt + 0u * 0x148u + 0x140u) == 1u &&
          np2k_get32(bkt + 1u * 0x148u + 0x140u) == 1u &&
          np2k_get32(bkt + 2u * 0x148u + 0x140u) == 1u &&
          ((live->upin.up_tier_pack >> 16) & 0xFFu) >= 1u,
          "0477 UPIN medium T3 shoulders 320/320+ear e0=%u e1=%u e2=%u t3=%u",
          np2k_get32(bkt + 0u * 0x148u + 0x140u),
          np2k_get32(bkt + 1u * 0x148u + 0x140u),
          np2k_get32(bkt + 2u * 0x148u + 0x140u),
          (live->upin.up_tier_pack >> 16) & 0xFFu);

    /* ---- D. FUS1 P4-first yield + P3-only P4 rescue ----------------- */
    z8p_np2k_reset(c);
    c->np2k_dual.mode_2c94 = 2u;
    c->np2k_dual.h1_last_ctx = Z8P_NP2K_CTX_STATE_VA;
    live = z8p_np2k_live();
    z8p_test_cv += 1050000ull;
    memset(bb, 0, sizeof(bb));
    bb[0].x = 233u; bb[0].y = 94u;  bb[0].w = 9u;  bb[0].h = 9u;
    bb[0].score = 443u; bb[0].cls = 0u;
    bb[1].x = 235u; bb[1].y = 100u; bb[1].w = 41u; bb[1].h = 37u;
    bb[1].score = 518u; bb[1].cls = 3u;
    np2k_h2_boxes(bb, 2u);
    r = np2k_new_result(0x100000u, 2u, ++seq);
    rec = r + 0x10u;
    np2k_people_rec(r, 900u);
    np2k_part(rec, 0u, 5000u, 2100u, 400u, 400u, 900u, 0u);
    np2k_part(rec, 4u, 5010u, 2021u, 60u, 60u, 800u, 0u);
    CHECK(z8p_np2k_people_fuse(c, r) == 0 &&
          live->fuse.ppl_yield_native == 1u &&
          live->skm.ppl_master_takeover == 0u,
          "0474 FUS1 P4 active yields takeover=%u",
          live->skm.ppl_master_takeover);

    r = np2k_new_result(0x100000u, 2u, ++seq);
    rec = r + 0x10u;
    np2k_people_rec(r, 900u);
    np2k_part(rec, 0u, 0u, 0u, 0u, 0u, 0u, 1u);
    np2k_part(rec, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
    np2k_part(rec, 3u, 4200u, 2800u, 60u, 60u, 800u, 0u);
    CHECK(z8p_np2k_people_fuse(c, r) == 0 && np2k_get16(rec + 0x78u) == 0u,
          "0529 FUS1 eye outside P3 head ROI rejected");
    np2k_part(rec, 3u, 4900u, 2200u, 60u, 60u, 800u, 0u);
    CHECK(z8p_np2k_people_fuse(c, r) == 1 &&
          live->fuse.ppl_synth_p4 >= 1u &&
          np2k_get16(rec + 0x74u) == z8p_np2k_map_x(233u) &&
          np2k_get16(rec + 0x76u) == z8p_np2k_map_y(94u) &&
          np2k_get16(rec + 0x60u) == 4900u &&
          np2k_get16(rec + 0x64u) == 60u,
          "0474 FUS1 P3-only synth P4=%u,%u P3=%u,%u",
          np2k_get16(rec + 0x74u), np2k_get16(rec + 0x76u),
          np2k_get16(rec + 0x60u), np2k_get16(rec + 0x64u));

    /* ---- D2. FUS1 Case 2 stale P1/P3 ghost elimination (mode 0) ------ */
    z8p_np2k_reset(c);
    c->np2k_dual.mode_2c94 = 2u;
    c->np2k_dual.h1_last_ctx = Z8P_NP2K_CTX_STATE_VA;
    live = z8p_np2k_live();
    z8p_test_cv += 1050000ull;
    live->magic = Z8P_NP2K_LIVE_MAGIC; /* else first capture wipes saved_* */
    live->saved_ppl_has_tmpl = 1u;
    live->saved_ppl_valid = 1u;
    live->saved_ppl_cv = z8p_test_cv;
    live->saved_ppl_cx = (uint16_t)z8p_np2k_map_x(192u);
    live->saved_ppl_cy = (uint16_t)z8p_np2k_map_y(128u);
    live->saved_ppl_bridge_run = 0u;
    live->saved_ppl_cold_run = 0u;
    memset(live->saved_ppl_rec, 0, sizeof(live->saved_ppl_rec));
    np2k_part(live->saved_ppl_rec, 1u, 5000u, 3000u, 400u, 300u, 800u, 0u);
    np2k_part(live->saved_ppl_rec, 3u, 4200u, 2800u, 60u, 60u, 800u, 0u);
    np2k_part(live->saved_ppl_rec, 4u, 4210u, 2810u, 50u, 50u, 700u, 0u);

    /* mode == 0, tier == 3: only P0 may be re-armed.  The old frozen P1,
     * P3 and P4 must all carry flag == 1 (inactive), never ghost coords. */
    memset(bb, 0, sizeof(bb));
    bb[0].x = 150u; bb[0].y = 150u; bb[0].w = 24u; bb[0].h = 24u;
    bb[0].score = 259u; bb[0].cls = 7u;
    bb[1].x = 210u; bb[1].y = 150u; bb[1].w = 24u; bb[1].h = 24u;
    bb[1].score = 259u; bb[1].cls = 7u;
    np2k_h2_boxes(bb, 2u);
    r = np2k_new_result(0x100000u, 0u, ++seq);
    rec = r + 0x10u;
    put32le(rec + 0x10u, 7u);
    put32le(rec + 0x14u, 6u);
    put32le(rec + 0x18u, 0u);
    put32le(rec + 0x1Cu, 800u);
    CHECK(z8p_np2k_people_fuse(c, r) == 0 && np2k_get32(rec + 0x14u) == 6u,
          "0529 FUS1 Case2 low shoulders 259/259 rejected");
    bb[0].score = 345u; bb[1].score = 345u;
    np2k_h2_boxes(bb, 2u);
    CHECK(z8p_np2k_people_fuse(c, r) == 1 &&
          np2k_get16(rec + 0x24u + 0x14u * 1u + 0x0Au) == 1u &&
          np2k_get16(rec + 0x24u + 0x14u * 3u + 0x0Au) == 1u &&
          np2k_get16(rec + 0x24u + 0x14u * 4u + 0x0Au) == 1u &&
          np2k_get16(rec + 0x24u + 0x0Au) == 0u &&
          live->skm.ppl_vel_lead == 0u,
          "0479 FUS1 Case2 mode0 T3 stale P1/P3/P4 flags=%u/%u/%u",
          np2k_get16(rec + 0x24u + 0x14u * 1u + 0x0Au),
          np2k_get16(rec + 0x24u + 0x14u * 3u + 0x0Au),
          np2k_get16(rec + 0x24u + 0x14u * 4u + 0x0Au));

    /* mode == 0, tier == 2: only the P0 head is armed.  No real eye, so P4
     * is never written; P1/P3 stay deactivated and the lead stays 0. */
    memset(bb, 0, sizeof(bb));
    bb[0].x = 200u; bb[0].y = 100u; bb[0].w = 24u; bb[0].h = 24u;
    bb[0].score = 350u; bb[0].cls = 3u;
    bb[1].x = 200u; bb[1].y = 100u; bb[1].w = 10u; bb[1].h = 8u;
    bb[1].score = 280u; bb[1].cls = 1u;
    np2k_h2_boxes(bb, 2u);
    r = np2k_new_result(0x100000u, 0u, ++seq);
    rec = r + 0x10u;
    put32le(rec + 0x10u, 7u);
    put32le(rec + 0x14u, 6u);
    put32le(rec + 0x18u, 0u);
    put32le(rec + 0x1Cu, 800u);
    CHECK(z8p_np2k_people_fuse(c, r) == 1 &&
          np2k_get16(rec + 0x24u + 0x14u * 1u + 0x0Au) == 1u &&
          np2k_get16(rec + 0x24u + 0x14u * 3u + 0x0Au) == 1u &&
          np2k_get16(rec + 0x74u + 0x0Au) == 1u &&
          np2k_get16(rec + 0x24u + 0x0Au) == 0u &&
          live->skm.ppl_vel_lead == 0u &&
          np2k_get16(rec + 0x24u) == z8p_np2k_map_x(200u) &&
          np2k_get16(rec + 0x26u) == z8p_np2k_map_y(100u),
          "0479 FUS1 Case2 mode0 T2 P4=%u,%u P0=%u,%u P1/P3 flag=%u/%u",
          np2k_get16(rec + 0x74u), np2k_get16(rec + 0x76u),
          np2k_get16(rec + 0x24u), np2k_get16(rec + 0x26u),
          np2k_get16(rec + 0x24u + 0x14u * 1u + 0x0Au),
          np2k_get16(rec + 0x24u + 0x14u * 3u + 0x0Au));

    /* ---- D3. 04.77 FUS1 active-frame guard / 65 ms / non-People ---- */
    {
        uint32_t br0, rg0, m10, st0;
        /* Case 1 stamps last_case1_live_cv immediately (before native yield),
         * then a same-frame idle-bg call (< 28 ms) returns 0 cleanly. */
        z8p_np2k_reset(c);
        c->np2k_dual.mode_2c94 = 2u;
        c->np2k_dual.h1_last_ctx = Z8P_NP2K_CTX_STATE_VA;
        live = z8p_np2k_live();
        z8p_test_cv += 1050000ull;
        memset(bb, 0, sizeof(bb));
        bb[0].x = 233u; bb[0].y = 94u; bb[0].w = 9u; bb[0].h = 9u;
        bb[0].score = 443u; bb[0].cls = 0u;
        bb[1].x = 235u; bb[1].y = 100u; bb[1].w = 41u; bb[1].h = 37u;
        bb[1].score = 518u; bb[1].cls = 3u;
        np2k_h2_boxes(bb, 2u);
        r = np2k_new_result(0x100000u, 2u, ++seq);
        rec = r + 0x10u;
        np2k_people_rec(r, 900u);
        np2k_part(rec, 0u, 5000u, 2100u, 400u, 400u, 900u, 0u);
        np2k_part(rec, 4u, 5010u, 2021u, 60u, 60u, 800u, 0u);
        CHECK(z8p_np2k_people_fuse(c, r) == 0 &&
              live->last_case1_live_cv == z8p_test_cv &&
              live->fuse.ppl_yield_native >= 1u,
              "0477 FUS1 Case1 stamps last_case1_live_cv");
        br0 = live->fuse.ppl_bridge_drop;
        rg0 = live->fuse.ppl_reject_gate;
        m10 = live->skm.ppl_bridge_m1;
        z8p_test_cv += 500000ull; /* +8 ms @ 62.5 MHz */
        np2k_h2_boxes(bb, 2u);
        r = np2k_new_result(0x100000u, 0u, ++seq);
        put32le(r + 0x10u + 0x10u, 7u);
        put32le(r + 0x10u + 0x14u, 6u);
        put32le(r + 0x10u + 0x18u, 0u);
        CHECK(z8p_np2k_people_fuse(c, r) == 0 &&
              live->fuse.ppl_bridge_drop == br0 &&
              live->skm.ppl_bridge_m1 == m10 &&
              live->fuse.ppl_reject_gate == rg0 &&
              np2k_get32(r + 0x10u + 0x10u) == 7u &&
              np2k_get32(r + 0x10u + 0x14u) == 6u &&
              np2k_get32(r + 0x10u + 0x18u) == 0u,
              "0477 FUS1 same-frame idle-bg returns 0 (no bridge)");

        /* native_case1_cv and ipu760_last_cv guards behave identically. */
        live->last_case1_live_cv = 0ull;
        live->native_case1_cv = z8p_test_cv;
        r = np2k_new_result(0x100000u, 0u, ++seq);
        put32le(r + 0x10u + 0x10u, 7u);
        put32le(r + 0x10u + 0x14u, 6u);
        put32le(r + 0x10u + 0x18u, 0u);
        CHECK(z8p_np2k_people_fuse(c, r) == 0 &&
              live->fuse.ppl_bridge_drop == br0 &&
              np2k_get32(r + 0x10u + 0x14u) == 6u,
              "0477 FUS1 native_case1 guard returns 0");
        live->native_case1_cv = 0ull;
        live->ipu760_last_cv = z8p_test_cv;
        r = np2k_new_result(0x100000u, 0u, ++seq);
        put32le(r + 0x10u + 0x10u, 7u);
        put32le(r + 0x10u + 0x14u, 6u);
        put32le(r + 0x10u + 0x18u, 0u);
        CHECK(z8p_np2k_people_fuse(c, r) == 0 &&
              live->fuse.ppl_bridge_drop == br0 &&
              np2k_get32(r + 0x10u + 0x14u) == 6u,
              "0477 FUS1 ipu760 guard returns 0");

        /* True drop: all live stamps > 35 ms old + fresh (< 65 ms) 0x1F
         * pose -> Case 2 bridges cleanly on mode 0 (never mode 1/2). */
        live->last_case1_live_cv = z8p_test_cv - 2500000ull; /* 40 ms */
        live->native_case1_cv = z8p_test_cv - 2500000ull;
        live->ipu760_last_cv = z8p_test_cv - 2500000ull;
        z8p_test_cv += 1050000ull;
        np2k_h2_boxes(bb, 2u);
        r = np2k_new_result(0x100000u, 0u, ++seq);
        put32le(r + 0x10u + 0x10u, 7u);
        put32le(r + 0x10u + 0x14u, 6u);
        put32le(r + 0x10u + 0x18u, 0u);
        CHECK(z8p_np2k_people_fuse(c, r) == 1 &&
              live->fuse.ppl_bridge_drop == br0 + 1u &&
              live->skm.ppl_bridge_m1 == m10 &&
              live->skm.ppl_vel_lead == 0u && r[8] == 1u,
              "0477 FUS1 true drop bridges drop=%u",
              live->fuse.ppl_bridge_drop - br0);

        /* Stale > 70 ms 0x1F pose is rejected with rej_stale++. */
        live->last_case1_live_cv = 0ull;
        live->native_case1_cv = 0ull;
        live->ipu760_last_cv = 0ull;
        live->saved_ppl_has_tmpl = 1u;
        live->saved_ppl_valid = 1u;
        live->saved_ppl_bridge_run = 0u;
        np2k_h2_boxes(bb, 2u);
        z8p_test_cv += 5000000ull; /* 80 ms @ 62.5 MHz */
        live->saved_ppl_cv = z8p_test_cv;
        st0 = live->skm.ppl_rej_stale;
        rg0 = live->fuse.ppl_reject_gate;
        r = np2k_new_result(0x100000u, 0u, ++seq);
        put32le(r + 0x10u + 0x10u, 7u);
        put32le(r + 0x10u + 0x14u, 6u);
        put32le(r + 0x10u + 0x18u, 0u);
        CHECK(z8p_np2k_people_fuse(c, r) == 0 &&
              live->skm.ppl_rej_stale == st0 + 1u &&
              live->fuse.ppl_reject_gate == rg0 + 1u,
              "0477 FUS1 stale >70ms 1F pose rejected rej_stale=%u",
              live->skm.ppl_rej_stale - st0);

        /* Live non-People active record: rejected with rej_mode++. */
        z8p_np2k_reset(c);
        c->np2k_dual.mode_2c94 = 2u;
        c->np2k_dual.h1_last_ctx = Z8P_NP2K_CTX_STATE_VA;
        live = z8p_np2k_live();
        z8p_test_cv += 1050000ull;
        rg0 = live->fuse.ppl_reject_gate;
        st0 = live->skm.ppl_rej_mode;
        r = np2k_new_result(0x100000u, 0u, ++seq);
        rec = r + 0x10u;
        put32le(rec + 0x14u, 3u);   /* cls = 3 non-People */
        put32le(rec + 0x18u, 1u);   /* valid */
        CHECK(z8p_np2k_people_fuse(c, r) == 0 &&
              live->fuse.ppl_reject_gate == rg0 + 1u &&
              live->skm.ppl_rej_mode == st0 + 1u &&
              np2k_get32(rec + 0x14u) == 3u,
              "0477 FUS1 live non-People active record rejected");

        /* FUS1 384x256 border filtering: phantom bottom-border pair yields
         * zero tier and rej_roi++. */
        z8p_np2k_reset(c);
        c->np2k_dual.mode_2c94 = 2u;
        c->np2k_dual.h1_last_ctx = Z8P_NP2K_CTX_STATE_VA;
        live = z8p_np2k_live();
        z8p_test_cv += 1050000ull;
        memset(bb, 0, sizeof(bb));
        bb[0].x = 165u; bb[0].y = 235u; bb[0].w = 10u; bb[0].h = 10u;
        bb[0].score = 306u; bb[0].cls = 0u;
        bb[1].x = 152u; bb[1].y = 244u; bb[1].w = 14u; bb[1].h = 14u;
        bb[1].score = 284u; bb[1].cls = 7u;
        np2k_h2_boxes(bb, 2u);
        r = np2k_new_result(0x100000u, 2u, ++seq);
        rec = r + 0x10u;
        np2k_people_rec(r, 900u);
        np2k_part(rec, 0u, 4128u, 2752u, 400u, 400u, 900u, 0u);
        st0 = live->skm.ppl_rej_roi;
        CHECK(z8p_np2k_people_fuse(c, r) == 0 &&
              live->skm.ppl_rej_roi == st0 + 1u,
              "0477 FUS1 border phantom filtered rej_roi=%u",
              live->skm.ppl_rej_roi - st0);

        /* FUS1 anatomical Tier-1: eye + level shoulder rejected; eye +
         * below shoulder accepted. */
        z8p_np2k_reset(c);
        c->np2k_dual.mode_2c94 = 2u;
        c->np2k_dual.h1_last_ctx = Z8P_NP2K_CTX_STATE_VA;
        live = z8p_np2k_live();
        z8p_test_cv += 1050000ull;
        live->magic = Z8P_NP2K_LIVE_MAGIC;
        live->saved_ppl_has_tmpl = 1u;
        live->saved_ppl_valid = 1u;
        live->saved_ppl_cv = z8p_test_cv;
        live->saved_ppl_cx = (uint16_t)z8p_np2k_map_x(200u);
        live->saved_ppl_cy = (uint16_t)z8p_np2k_map_y(100u);
        live->saved_ppl_bridge_run = 0u;
        memset(live->saved_ppl_rec, 0, sizeof(live->saved_ppl_rec));
        np2k_part(live->saved_ppl_rec, 3u, 4128u, 2752u, 80u, 80u, 800u, 0u);
        memset(bb, 0, sizeof(bb));
        bb[0].x = 200u; bb[0].y = 100u; bb[0].w = 9u; bb[0].h = 9u;
        bb[0].score = 400u; bb[0].cls = 0u;
        bb[1].x = 202u; bb[1].y = 104u; bb[1].w = 20u; bb[1].h = 20u;
        bb[1].score = 300u; bb[1].cls = 7u;
        np2k_h2_boxes(bb, 2u);
        r = np2k_new_result(0x100000u, 0u, ++seq);
        put32le(r + 0x10u + 0x10u, 7u);
        put32le(r + 0x10u + 0x14u, 6u);
        put32le(r + 0x10u + 0x18u, 0u);
        CHECK(z8p_np2k_people_fuse(c, r) == 0,
              "0477 FUS1 eye+level-shoulder rejected");
        bb[1].y = 140u;
        np2k_h2_boxes(bb, 2u);
        r = np2k_new_result(0x100000u, 0u, ++seq);
        put32le(r + 0x10u + 0x10u, 7u);
        put32le(r + 0x10u + 0x14u, 6u);
        put32le(r + 0x10u + 0x18u, 0u);
        CHECK(z8p_np2k_people_fuse(c, r) == 1 &&
              live->skm.ppl_vel_lead == 0u,
              "0479 FUS1 eye+below-shoulder accepted exact no-lead");
    }

    /* ---- E. SP74 + PD74 build/serialize/CRC32 ----------------------- */
    z8p_np2k_reset(c);
    c->np2k_dual.mode_2c94 = 2u;
    c->np2k_dual.h1_last_ctx = Z8P_NP2K_CTX_STATE_VA;
    live = z8p_np2k_live();
    z8p_test_cv += 1050000ull;
    memset(bb, 0, sizeof(bb));
    bb[0].x = 200u; bb[0].y = 100u; bb[0].w = 9u; bb[0].h = 9u;
    bb[0].score = 380u; bb[0].cls = 0u;
    np2k_init_h2_frame(0x713u, 1u, 0u);
    np2k_put64(a + 0xA00u + 0x18u, NP2K_ARENA_VA_T + 0x2000ull);
    for (k = 0u; k < 0xD0u; k++) a[0x2000u + k] = (uint8_t)(k ^ 0x5Au);
    np2k_h2_boxes_arg(bb, 1u, h2_va);
    /* Set AFTER the capture, whose live_ready() initialises the reset struct. */
    live->sp74_h1_vsync_saves = 7u;
    CHECK((live->sp74_flags & 3u) == 3u &&
          memcmp(live->sp74_buf2, a + 0x2000u, 0xD0u) == 0,
          "0474 SP74 capture flags=0x%x", live->sp74_flags);

    /* PD74 sources: L/R profiles + metas + pool pointer + 4 center windows. */
    for (i = 0u; i < 65u; i++) {
        put32le(g_np2k_pd + 0x2D90u + 4u * i, 1u + i);
        put32le(g_np2k_pd + 0x2EA0u + 4u * i, 1000u + i);
    }
    put32le(g_np2k_pd + 0x2D90u + 0x104u, 0x11223344u);
    put32le(g_np2k_pd + 0x2D90u + 0x108u, 0x55667788u);
    put32le(g_np2k_pd + 0x2EA0u + 0x104u, 0x99AABBCCu);
    put32le(g_np2k_pd + 0x2EA0u + 0x108u, 0xDDEEFF00u);
    np2k_put64(g_np2k_pd + 0x2FD0u + 0x38u, 0xA037D3000ull);
    {
        /* Field-major 493-window grid at 0xA03870C80 + {73930,740E4,74898,
         * 74C72,7504C,75428} (relative to NP2K_GRID_VA_T = 0xA038E45B0). */
        static const uint16_t cidx[4] = { 245u, 246u, 247u, 275u };
        memset(g_np2k_grid, 0, sizeof(g_np2k_grid));
        for (k = 0u; k < 4u; k++) {
            uint32_t idx = (uint32_t)cidx[k];
            put32le(g_np2k_grid + 0x0000u + 4u * idx, 0x10000u + k * 0x100u + 1u);
            put32le(g_np2k_grid + 0x07B4u + 4u * idx, 0x20000u + k * 0x100u + 2u);
            put16le(g_np2k_grid + 0x0F68u + 2u * idx, (uint16_t)(0x300u + k));
            put16le(g_np2k_grid + 0x1342u + 2u * idx, (uint16_t)(0x400u + k));
            put16le(g_np2k_grid + 0x171Cu + 2u * idx, (uint16_t)(0x500u + k));
            put32le(g_np2k_grid + 0x1AF8u + 4u * idx, 0x60000u + k * 0x100u + 6u);
        }
    }
    np2k_put64(g_np2k_pself, 0xA03870C80ull);
    memset(z8p_test_dma + Z8P_NP2K_STATE_OFF, 0, Z8P_NP2K_STATE_BYTES);
    CHECK(z8p_np2k_build(fbuf,
                         z8p_test_dma + Z8P_NP2K_STATE_OFF) ==
          Z8P_NP2K_FILE_BYTES,
          "0474 build size");
    CHECK(np2k_get32(fbuf + 0x460u) == 0x34375053u &&
          np2k_get32(fbuf + 0x560u) == 0x34374450u,
          "0474 SP74/PD74 magic 0x%x/0x%x",
          np2k_get32(fbuf + 0x460u), np2k_get32(fbuf + 0x560u));
    CHECK(np2k_get32(fbuf + 0x7FCu) == z8p_crc32(fbuf, 0x7FCu),
          "0474 SP74/PD74 CRC32");
    CHECK((np2k_get32(fbuf + 0x460u + 0x04u) & 4u) != 0u &&
          np2k_get32(fbuf + 0x460u + 0x08u) ==
          (uint32_t)(NP2K_ARENA_VA_T + 0x2000u) &&
          np2k_get32(fbuf + 0x460u + 0x0Cu) ==
          (uint32_t)((NP2K_ARENA_VA_T + 0x2000u) >> 32) &&
          memcmp(fbuf + 0x460u + 0x30u, a + 0x2000u, 0x90u) == 0 &&
          np2k_get32(fbuf + 0x460u + 0x10u) == 0x03870C80u &&
          np2k_get32(fbuf + 0x460u + 0x14u) == 0x0000000Au &&
          np2k_get32(fbuf + 0x460u + 0x2Cu) == 7u,
          "0477 SP74 serialize p_self=0x%08x%08x saves=%u",
          np2k_get32(fbuf + 0x460u + 0x14u),
          np2k_get32(fbuf + 0x460u + 0x10u),
          np2k_get32(fbuf + 0x460u + 0x2Cu));
    CHECK(np2k_get32(fbuf + 0x560u + 0x04u) == 0x0Fu &&
          np2k_get32(fbuf + 0x560u + 0x10u) == 0x11223344u &&
          np2k_get32(fbuf + 0x560u + 0x14u) == 0x55667788u &&
          np2k_get32(fbuf + 0x560u + 0x18u) == 0x99AABBCCu &&
          np2k_get32(fbuf + 0x560u + 0x1Cu) == 0xDDEEFF00u &&
          np2k_get32(fbuf + 0x560u + 0x20u) == 1u &&
          np2k_get32(fbuf + 0x560u + 0x20u + 4u * 64u) == 65u &&
          np2k_get32(fbuf + 0x560u + 0x124u) == 1000u,
          "0474 PD74 profiles/flags flags=0x%x",
          np2k_get32(fbuf + 0x560u + 0x04u));
    {
        uint32_t ok = 1u;
        for (k = 0u; k < 4u; k++) {
            const uint8_t *w = fbuf + 0x560u + 0x228u + 20u * k;
            if (np2k_get32(w + 0u) != 0x10000u + k * 0x100u + 1u ||
                np2k_get32(w + 4u) != 0x20000u + k * 0x100u + 2u ||
                np2k_get16(w + 8u) != (uint16_t)(0x300u + k) ||
                np2k_get16(w + 10u) != (uint16_t)(0x400u + k) ||
                np2k_get16(w + 12u) != (uint16_t)(0x500u + k) ||
                np2k_get16(w + 14u) != 0u ||
                np2k_get32(w + 16u) != 0x60000u + k * 0x100u + 6u) {
                ok = 0u;
            }
        }
        CHECK(ok != 0u, "0474 PD74 center windows (field-major SoA)");
    }

    /* ---- F. SP74 raw CDNN INT16 tensor probe (full 0x78AC0 block) --- */
    z8p_np2k_reset(c);
    c->np2k_dual.mode_2c94 = 2u;
    c->np2k_dual.h1_last_ctx = Z8P_NP2K_CTX_STATE_VA;
    live = z8p_np2k_live();
    z8p_test_cv += 1050000ull;
    memset(bb, 0, sizeof(bb));
    bb[0].x = 200u; bb[0].y = 100u; bb[0].w = 10u; bb[0].h = 10u;
    bb[0].score = 380u; bb[0].cls = 0u;
    memset(g_np2k_block, 0, sizeof(g_np2k_block));
    /* desc = block + 0x40 -> block_va = desc - 0x40 = NP2K_BLOCK_VA_T. */
    np2k_put64(g_np2k_ctx + Z8P_NP2K_OUT_1F_OFF, NP2K_BLOCK_VA_T + 0x40ull);
    np2k_put16(g_np2k_block + 0x40u, 1u);
    np2k_put64(g_np2k_block + 0x48u, NP2K_ARENA_VA_T + 0xB00u);
    np2k_put_box12(a + 0xB00u, &bb[0]);
    np2k_put64(g_np2k_block + 0x58u, 0x99AABBCCDDEEFF00ull);
    np2k_put64(g_np2k_ctx + 0x438u, NP2K_BLOCK_VA_T);
    for (i = 0u; i < 64u; i++) {
        g_np2k_block[0x270u + i] = (uint8_t)(0x40u + i);
    }
    for (i = 0u; i < 16u; i++) {
        g_np2k_block[0x78C0u + 0x40u + i] = (uint8_t)(0x80u + i);
    }
    {
        uint32_t cell24 = ((100u >> 4) * 24u) + (200u >> 4);
        uint32_t cell12 = ((100u >> 5) * 12u) + (200u >> 5);
        for (i = 0u; i < 30u; i++) {
            np2k_put16(g_np2k_block + 0x78C0u + i * 768u + cell24 * 2u,
                       (uint16_t)(0x1000u + i));
        }
        for (i = 0u; i < 26u; i++) {
            np2k_put16(g_np2k_block + 0x78C0u + cell24 * 60u + 2u * i,
                       (uint16_t)(0x2000u + i));
        }
        np2k_init_h2_frame(0x713u, 1u, 0u);
        z8p_h2_people_capture(h2_va);
        CHECK((live->sp74_flags & 3u) == 3u &&
              (live->sp74_flags & 16u) != 0u &&
              live->sp74_buf2_va == NP2K_BLOCK_VA_T &&
              np2k_get32(live->sp74_buf2 + 0x00u) == 0x02000000u &&
              np2k_get32(live->sp74_buf2 + 0x04u) == 0x0000000Au &&
              np2k_get32(live->sp74_buf2 + 0x08u) == 0x01000B00u &&
              np2k_get32(live->sp74_buf2 + 0x0Cu) == 0x0000000Au &&
              np2k_get32(live->sp74_buf2 + 0x10u) == 0xDDEEFF00u &&
              np2k_get32(live->sp74_buf2 + 0x14u) == 0x99AABBCCu &&
              np2k_get16(live->sp74_buf2 + 0x18u) == (uint16_t)cell24 &&
              np2k_get16(live->sp74_buf2 + 0x1Au) == (uint16_t)cell12 &&
              np2k_get16(live->sp74_buf2 + 0x1Cu) == 0x27u &&
              np2k_get16(live->sp74_buf2 + 0x1Eu) == 4u &&
              memcmp(live->sp74_buf2 + 32u, g_np2k_block + 0x270u, 64u) == 0,
              "0477 SP74 raw probe cell=%u/%u nz=%u/%u flags=0x%x",
              cell24, cell12,
              np2k_get16(live->sp74_buf2 + 0x1Cu),
              np2k_get16(live->sp74_buf2 + 0x1Eu), live->sp74_flags);
        {
            uint32_t ok = 1u;
            for (i = 0u; i < 30u; i++) {
                if (np2k_get16(live->sp74_buf2 + 96u + 2u * i) !=
                    (uint16_t)(0x1000u + i)) ok = 0u;
            }
            for (i = 0u; i < 26u; i++) {
                if (np2k_get16(live->sp74_buf2 + 156u + 2u * i) !=
                    (uint16_t)(0x2000u + i)) ok = 0u;
            }
            CHECK(ok != 0u, "0477 SP74 raw NCHW/NHWC int16 tensors");
        }
    }

    /* ---- G. 04.77 L2 table[09]: Gear 0 in People mode (mode_2c94 == 2),
     *         normal Gear 1/2 adaptation resumes when mode_2c94 != 2. ------ */
    {
        uint8_t *l2ddr;
        static uint8_t l2file[Z8P_L2_FILE_BYTES] __attribute__((aligned(8)));
        const uint64_t span = (uint64_t)Z8P_L2_MOCK_SPAN;
        uint64_t t9o = Z8P_L2_TABLE09 - Z8P_L2_MOCK_BASE_VA;
        uint64_t d2o = Z8P_L2_D2 - Z8P_L2_MOCK_BASE_VA;
        uint64_t cfo = Z8P_L2_CONTAF - Z8P_L2_MOCK_BASE_VA;
        l2ddr = (uint8_t *)calloc(1u, (size_t)span);
        CHECK(l2ddr != NULL, "R0477 L2 mock alloc");
        if (l2ddr != NULL) {
            memset(z8p_test_control, 0, 16384u);
            c = (z8p_control_t *)z8p_test_control;
            c->cntfrq = 62500000ull;
            c->r16.lv_on = 1u;
            c->r16.lv_active_cv = z8p_test_cv;
            CHECK(z8p_l2_attach(c, l2file, Z8P_L2_FILE_BYTES,
                               (uint64_t)(uintptr_t)l2ddr) == 1,
                  "R0477 L2 attach");
            /* Start from a valid Gear 1 tuple (72x104 / 3744). */
            put32le(l2ddr + t9o + 0x18u, Z8P_L2_GEAR1_THR);
            put32le(l2ddr + t9o + 0x1Cu, Z8P_L2_GEAR1_X);
            put32le(l2ddr + t9o + 0x20u, Z8P_L2_GEAR1_Y);
            put32le(l2ddr + t9o + 0x24u, Z8P_L2_GEAR_W);
            put32le(l2ddr + t9o + 0x28u, Z8P_L2_GEAR_H);
            put32le(l2ddr + t9o + 0x2Cu, Z8P_L2_GEAR1_X);
            put32le(l2ddr + t9o + 0x30u, Z8P_L2_GEAR1_Y);
            c->np2k_dual.mode_2c94 = 2u;
            CHECK(z8p_l2_adapt_poll_at(c, 1000u) == 1 &&
                  c->l2.adapt_cur_gear == 1u,
                  "R0477 L2 init Gear1 gear=%u", c->l2.adapt_cur_gear);
            CHECK(z8p_l2_adapt_poll_at(c, 1030u) == 1 &&
                  c->l2.adapt_cur_gear == 0u &&
                  np2k_get32(l2ddr + t9o + 0x18u) == 4992u &&
                  np2k_get32(l2ddr + t9o + 0x1Cu) == 96u &&
                  np2k_get32(l2ddr + t9o + 0x20u) == 104u &&
                  np2k_get32(l2ddr + t9o + 0x2Cu) == 96u &&
                  np2k_get32(l2ddr + t9o + 0x30u) == 104u,
                  "R0477 L2 mode2 restores Gear0 table09 x=%u thr=%u",
                  np2k_get32(l2ddr + t9o + 0x1Cu),
                  np2k_get32(l2ddr + t9o + 0x18u));

            /* mode_2c94 == 5 (Bird): Rev11 keeps stock Gear 0 even after
             * dwell/cooldown (no L2AF window shrinking). */
            c->np2k_dual.mode_2c94 = 5u;
            put32le(l2ddr + d2o + 0x44u, 1u);
            put32le(l2ddr + cfo + 0x18u, 0u);
            z8p_l2_ff_publish(c, 100u, 30u, 40u, 1100u);
            (void)z8p_l2_adapt_poll_at(c, 1125u);
            CHECK(c->l2.adapt_cur_gear == 0u,
                  "R0477 L2 mode5 holds Gear0 before dwell");
            (void)z8p_l2_adapt_poll_at(c, 1430u);
            CHECK(c->l2.adapt_cur_gear == 0u,
                  "R0477 L2 mode5 600ms cooldown holds Gear0");
            CHECK(z8p_l2_adapt_poll_at(c, 1650u) == 0 &&
                  c->l2.adapt_cur_gear == 0u &&
                  np2k_get32(l2ddr + t9o + 0x18u) == 4992u &&
                  np2k_get32(l2ddr + t9o + 0x1Cu) == 96u &&
                  np2k_get32(l2ddr + t9o + 0x20u) == 104u,
                  "R0477 L2 mode5 keeps stock Gear0 after dwell x=%u thr=%u",
                  np2k_get32(l2ddr + t9o + 0x1Cu),
                  np2k_get32(l2ddr + t9o + 0x18u));
            /* mode_2c94 == 3 (Animal): active adaptive Gear 1/2 remains. */
            c->np2k_dual.mode_2c94 = 3u;
            z8p_l2_ff_publish(c, 100u, 30u, 40u, 1600u);
            (void)z8p_l2_adapt_poll_at(c, 1675u);
            CHECK(c->l2.adapt_cur_gear == 0u,
                  "R0477 L2 mode3 holds Gear0 before dwell");
            CHECK(z8p_l2_adapt_poll_at(c, 2000u) == 1 &&
                  c->l2.adapt_cur_gear == 1u &&
                  np2k_get32(l2ddr + t9o + 0x18u) == 3744u &&
                  np2k_get32(l2ddr + t9o + 0x1Cu) == 72u,
                  "R0477 L2 mode3 resumes Gear1 gear=%u",
                  c->l2.adapt_cur_gear);
            z8p_l2_ff_publish(c, 100u, 30u, 40u, 2050u);
            (void)z8p_l2_adapt_poll_at(c, 2100u);
            z8p_l2_ff_publish(c, 100u, 30u, 40u, 2500u);
            CHECK(z8p_l2_adapt_poll_at(c, 2650u) == 1 &&
                  c->l2.adapt_cur_gear == 2u &&
                  np2k_get32(l2ddr + t9o + 0x18u) == 2912u &&
                  np2k_get32(l2ddr + t9o + 0x1Cu) == 56u &&
                  np2k_get32(l2ddr + t9o + 0x20u) == 104u,
                  "R0477 L2 mode3 resumes Gear2 gear=%u",
                  c->l2.adapt_cur_gear);
            free(l2ddr);
        }
    }

    printf("R0477 h20-fast-lock PASS H13 calm-skip/half-press-native-Stage2, "
           "H1 IPU760-stock/full-60Hz-parallel, UPIN d0_0+IPU760 guards/border-filter/"
           "anatomical-eye/Tier1b-2b/DSH-B2-B4, FUS1 active-guard/65ms/non-People/"
           "ghost-kill, L2 People-Gear0/mode3-Gear1-2, SP74/PD74/CRC\n");
}

/* ------------------------------------------------------------------ */
/* 04.77.00 H20 Fast-Lock fixes: zero-contention open-view H20 stock   */
/* Stage 1+2, single-frame re-acquisition skip, FUS1 H20 non-hijack,    */
/* Harness #7/#9 H20 People liberation.                                  */
/* ------------------------------------------------------------------ */
static void test_host_rev_call(uint32_t op, int32_t target, uint32_t ms,
                               int32_t pos, int32_t vel,
                               int32_t *out_target, int32_t *out_vel,
                               uint32_t *out_op)
{
    z8p_servo_out_arg_t arg;
    int32_t cmd[3];
    uint32_t drive_op = op;
    uint64_t speed = 0x8877665544332211ull;

    cmd[0] = vel;
    cmd[1] = target;
    cmd[2] = 0xDEADBEEFu;
    z8p_test_rev_cur_ms = ms;
    g_test_rev_pos = pos;
    arg.cmd = cmd;
    arg.drive_op = &drive_op;
    arg.speed_limit = speed;
    z8p_rev_brake_hook(&arg);
    *out_target = cmd[1];
    *out_vel = cmd[0];
    *out_op = drive_op;
}

static void test_rel0477_h20_fixes(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    z8p_np2k_live_t *live;
    uint8_t *fc = g_np2k_ctx2;
    uint8_t *bkt = fc + 0x60u;
    uint8_t *a = g_np2k_arena;
    uint8_t *r, *rec;
    np2k_tbox_t bb[6];
    uint32_t seq = 950u;

    /* ---- 1. H1 continuous 0x1F launch in People mode (04.78) -------- */
    memset(z8p_test_control, 0, 16384u);
    memset(z8p_test_dma, 0, sizeof(z8p_test_dma));
    b2_setup();
    np2k_setup_v2();
    c->cntfrq = 62500000ull;
    c->r16.lv_on = 1u;
    z8p_test_cv = 12300000000ull;
    z8p_np2k_reset(c);
    c->np2k_dual.mode_2c94 = 2u;
    c->np2k_dual.h1_last_ctx = Z8P_NP2K_CTX_STATE_VA;
    live = z8p_np2k_live();
    live->magic = Z8P_NP2K_LIVE_MAGIC;
    np2k_put64(g_np2k_ctx + 0x000u, 0x0E19421800ull);
    put32le(a + 0x1000u + 0x2C94u, 2u);
    np2k_put64(fc + 0x10u, NP2K_ARENA_VA_T + 0xE00ull);
    put32le(a + 0xE04u, 0x20Du);
    put32le(g_np2k_frame + 0x218u, 1u);
    put32le(g_np2k_frame + 0x21Cu, 1u);
    put32le(g_np2k_frame + 0x220u, 0u);
    g_np2k_frame[0x224u] = 0u;
    live->h1_burst_phase = 0u;
    live->up_last_ok_cv = 0ull;
    live->sp74_h1_vsync_saves = 0u;

    /* 04.78: fresh native_case1_cv no longer suppresses 0x1F in H20. */
    live->native_case1_cv = z8p_test_cv;
    put32le(fc + 0x28u, 0x703u);
    z8p_h1_safe_launch(Z8P_NP2K_CTX_STATE_VA, Z8P_NP2K_FRAME_LO_VA);
    CHECK(np2k_get32(fc + 0x28u) == 0x713u &&
          c->np2k_dual.h1_launch_1f == 1u &&
          live->sp74_h1_vsync_saves == 0u &&
          live->hz60.shoot_mode_last == 0x20Du,
          "0478 H1 H20 fresh native still launches 0x713 mask=0x%x launch=%llu",
          np2k_get32(fc + 0x28u),
          (unsigned long long)c->np2k_dual.h1_launch_1f);

    /* H20 tree miss (native_case1_cv == 0) also launches 0x1F. */
    live->native_case1_cv = 0ull;
    put32le(fc + 0x28u, 0x703u);
    z8p_h1_safe_launch(Z8P_NP2K_CTX_STATE_VA, Z8P_NP2K_FRAME_LO_VA);
    CHECK(np2k_get32(fc + 0x28u) == 0x713u &&
          c->np2k_dual.h1_launch_1f == 2u &&
          live->sp74_h1_vsync_saves == 0u,
          "0478 H1 H20 tree miss launches 0x713 mask=0x%x launch=%llu",
          np2k_get32(fc + 0x28u),
          (unsigned long long)c->np2k_dual.h1_launch_1f);

    /* H20 stale native_case1_cv also launches 0x1F. */
    live->native_case1_cv = z8p_test_cv - 6000000ull;
    put32le(fc + 0x28u, 0x703u);
    z8p_h1_safe_launch(Z8P_NP2K_CTX_STATE_VA, Z8P_NP2K_FRAME_LO_VA);
    CHECK(np2k_get32(fc + 0x28u) == 0x713u &&
          c->np2k_dual.h1_launch_1f == 3u &&
          live->sp74_h1_vsync_saves == 0u,
          "0478 H1 H20 stale native launches 0x713 mask=0x%x launch=%llu",
          np2k_get32(fc + 0x28u),
          (unsigned long long)c->np2k_dual.h1_launch_1f);

    /* Half-press 0x20a keeps the same continuous 60 Hz launch. */
    put32le(a + 0xE04u, 0x20Au);
    live->native_case1_cv = z8p_test_cv;
    put32le(fc + 0x28u, 0x703u);
    z8p_h1_safe_launch(Z8P_NP2K_CTX_STATE_VA, Z8P_NP2K_FRAME_LO_VA);
    CHECK(np2k_get32(fc + 0x28u) == 0x713u &&
          c->np2k_dual.h1_launch_1f == 4u &&
          live->sp74_h1_vsync_saves == 0u &&
          live->hz60.shoot_mode_last == 0x20Au,
          "0478 H1 half-press 0x20a still launches 0x713 mask=0x%x launch=%llu",
          np2k_get32(fc + 0x28u),
          (unsigned long long)c->np2k_dual.h1_launch_1f);

    /* ---- 2. Hook #13 H20 Rule 2 removed (04.78) --------------------- */
    np2k_init_h2_frame(0x713u, 1u, 0u);
    put32le(bkt + 0x140u, 1u);
    put32le(bkt + 0x08u, 400u);
    np2k_put16(fc + 0x28C0u, 1920u);
    c->np2k_dual.mode_2c94 = 2u;
    c->np2k_dual.h1_last_ctx = Z8P_NP2K_CTX_STATE_VA;
    c->np2k_dual.ctx_mask = 0x713u;
    live->magic = Z8P_NP2K_LIVE_MAGIC;
    live->hz60.shoot_mode_last = 0x20Du;
    live->up_last_ok_cv = z8p_test_cv;
    live->up_eye_streak = 0u;
    live->up_eye_cv = 0ull;
    live->up_vel_vx = 0;
    live->up_vel_vy = 0;
    live->hz60.sched_cfg_last = 0u;
    live->up_s2_skipped_flag = 0u;
    live->hz60.h1_ppl_60hz_skips = 0u;
    CHECK(z8p_s2_should_skip(Z8P_NP2K_CTX_STATE_VA) == 0u &&
          live->up_s2_skipped_flag == 0u &&
          live->hz60.h1_ppl_60hz_skips == 0u,
          "0478 H13 H20 reacq no longer skips Stage2 (Rule2 removed)");

    /* Pure-stock 0x703 H20 frame must NOT skip Stage 2 either. */
    c->np2k_dual.ctx_mask = 0x703u;
    live->up_s2_skipped_flag = 0u;
    {
        uint32_t sk0 = live->hz60.h1_ppl_60hz_skips;
        CHECK(z8p_s2_should_skip(Z8P_NP2K_CTX_STATE_VA) == 0u &&
              live->up_s2_skipped_flag == 0u &&
              live->hz60.h1_ppl_60hz_skips == sk0,
              "0478 H13 pure-stock 0x703 H20 does not skip");
    }
    /* Stale up_last_ok_cv (> 90 ms) must not skip. */
    c->np2k_dual.ctx_mask = 0x713u;
    live->up_last_ok_cv = z8p_test_cv - 6000000ull;
    live->up_s2_skipped_flag = 0u;
    CHECK(z8p_s2_should_skip(Z8P_NP2K_CTX_STATE_VA) == 0u &&
          live->up_s2_skipped_flag == 0u,
          "0478 H13 stale UPIN H20 does not skip");

    /* ---- 3. FUS1 live cls!=1 stamp + H20 Case 2 bridge (04.78) ------ */
    z8p_np2k_reset(c);
    c->np2k_dual.mode_2c94 = 2u;
    c->np2k_dual.h1_last_ctx = Z8P_NP2K_CTX_STATE_VA;
    live = z8p_np2k_live();
    live->magic = Z8P_NP2K_LIVE_MAGIC;
    live->hz60.shoot_mode_last = 0x200u;
    memset(bb, 0, sizeof(bb));
    bb[0].x = 233u; bb[0].y = 94u; bb[0].w = 9u; bb[0].h = 9u;
    bb[0].score = 443u; bb[0].cls = 0u;
    bb[1].x = 235u; bb[1].y = 100u; bb[1].w = 41u; bb[1].h = 37u;
    bb[1].score = 518u; bb[1].cls = 3u;
    np2k_h2_boxes(bb, 2u);
    r = np2k_new_result(0x100000u, 2u, ++seq);
    rec = r + 0x10u;
    np2k_people_rec(r, 900u);
    np2k_part(rec, 0u, 5000u, 2100u, 400u, 400u, 900u, 0u);
    np2k_part(rec, 4u, 5010u, 2021u, 60u, 60u, 800u, 0u);
    CHECK(z8p_np2k_people_fuse(c, r) == 0 &&
          live->last_case1_live_cv == z8p_test_cv,
          "0477 FUS1 Case1 populates live People template");

    {
        uint32_t rg0 = live->fuse.ppl_reject_gate;
        uint32_t md0 = live->skm.ppl_rej_mode;
        uint32_t br0, m10;
        r = np2k_new_result(0x100000u, 0u, ++seq);
        rec = r + 0x10u;
        put32le(rec + 0x14u, 3u);   /* cls != 1 */
        put32le(rec + 0x18u, 1u);   /* valid */
        CHECK(z8p_np2k_people_fuse(c, r) == 0 &&
              live->last_case1_live_cv == z8p_test_cv &&
              live->fuse.ppl_reject_gate == rg0 + 1u &&
              live->skm.ppl_rej_mode == md0 + 1u,
              "0477 FUS1 live cls!=1 People-mode stamps last_case1_live_cv");

        /* Same-frame idle-bg sub-pass must return 0 (no bridge hijack). */
        br0 = live->fuse.ppl_bridge_drop;
        m10 = live->skm.ppl_bridge_m1;
        r = np2k_new_result(0x100000u, 0u, ++seq);
        put32le(r + 0x10u + 0x10u, 7u);
        put32le(r + 0x10u + 0x14u, 6u);
        put32le(r + 0x10u + 0x18u, 0u);
        CHECK(z8p_np2k_people_fuse(c, r) == 0 &&
              live->fuse.ppl_bridge_drop == br0 &&
              live->skm.ppl_bridge_m1 == m10,
              "0477 FUS1 same-frame idle-bg returns 0 (bridge==0)");

        /* Non-H20 true drop still bridges (baseline for the H20 guard). */
        z8p_test_cv += 1050000ull;
        live->last_case1_live_cv = z8p_test_cv - 2500000ull;
        live->native_case1_cv = 0ull;
        live->ipu760_last_cv = 0ull;
        live->saved_ppl_valid = 1u;
        live->saved_ppl_cv = z8p_test_cv;
        live->saved_ppl_bridge_run = 0u;
        np2k_h2_boxes(bb, 2u);
        r = np2k_new_result(0x100000u, 0u, ++seq);
        put32le(r + 0x10u + 0x10u, 7u);
        put32le(r + 0x10u + 0x14u, 6u);
        put32le(r + 0x10u + 0x18u, 0u);
        CHECK(z8p_np2k_people_fuse(c, r) == 1 &&
              live->fuse.ppl_bridge_drop == br0 + 1u &&
              live->skm.ppl_bridge_m1 == m10 &&
              live->skm.ppl_vel_lead == 0u,
              "0477 FUS1 non-H20 true drop bridges exact no-lead");

        /* H20 full-press: a genuine mode-0 drop with zero recent active
         * stamps still bridges (never mode 1/2). */
        live->hz60.shoot_mode_last = 0x20Du;
        z8p_test_cv += 1050000ull;
        live->last_case1_live_cv = 0ull;
        live->native_case1_cv = 0ull;
        live->ipu760_last_cv = 0ull;
        live->saved_ppl_valid = 1u;
        live->saved_ppl_cv = z8p_test_cv;
        live->saved_ppl_bridge_run = 0u;
        np2k_h2_boxes(bb, 2u);
        r = np2k_new_result(0x100000u, 0u, ++seq);
        put32le(r + 0x10u + 0x10u, 7u);
        put32le(r + 0x10u + 0x14u, 6u);
        put32le(r + 0x10u + 0x18u, 0u);
        br0 = live->fuse.ppl_bridge_drop;
        m10 = live->skm.ppl_bridge_m1;
        CHECK(z8p_np2k_people_fuse(c, r) == 1 &&
              live->fuse.ppl_bridge_drop == br0 + 1u &&
              live->skm.ppl_bridge_m1 == m10 &&
              live->skm.ppl_vel_lead == 0u &&
              np2k_get32(r + 0x10u + 0x14u) == 1u,
              "0479 FUS1 H20 mode0 Case2 no-longer bails on shoot_mode");
    }

    /* ---- 4. Hook #7 People stock pass-through (04.78) -------------- */
    {
        static uint8_t h7_ctx[0x76000];
        uint8_t h7_buf[8u + 8u * 6u];
        int32_t h7_tp[2];
        uint8_t h7_sp[0x100];
        uint32_t k, gi, col0, row0;

        memset(z8p_test_control, 0, 16384u);
        memset(z8p_test_dma, 0, sizeof(z8p_test_dma));
        b2_setup();
        np2k_setup_v2();
        c->cntfrq = 62500000ull;
        c->r16.lv_on = 1u;
        z8p_test_cv = 15000000000ull;
        z8p_np2k_reset(c);
        c->np2k_dual.mode_2c94 = 2u;
        c->np2k_dual.h1_last_ctx = Z8P_NP2K_CTX_STATE_VA;
        live = z8p_np2k_live();
        live->magic = Z8P_NP2K_LIVE_MAGIC;

        memset(h7_ctx, 0, sizeof(h7_ctx));
        memset(h7_sp, 0, sizeof(h7_sp));
        memset(h7_buf, 0, sizeof(h7_buf));
        h7_tp[0] = 0;
        h7_tp[1] = 2000;
        *(uint64_t *)(void *)(h7_sp + 0x98u) =
            (uint64_t)(uintptr_t)&h7_tp[0];
        r = np2k_new_result(0x100000u, 0u, ++seq);
        np2k_people_rec(r, 900u);
        np2k_part(r + 0x10u, 4u, 4128u, 2752u, 80u, 80u, 900u, 0u);
        z8p_b2_vis_any(r);
        c->r19.vote.prev_valid = 0u;
        live->depth_conf = 0u;
        live->depth_miss = 0u;
        live->skm.h7_depth_hold = 0u;

        /* Build the exact trunk-vs-eye grid split: without depth memory the
         * trunk wins; with depth memory the eye wins (+12). */
        col0 = (512u * 29u) >> 10;
        row0 = (340u * 1638u + 32768u) >> 16;
        for (gi = 0u; gi < 493u; gi++) {
            put16le(h7_ctx + 0x74C72u + 2u * gi, 9u);
        }
        gi = (row0 - 1u) * 29u + col0;
        put16le(h7_ctx + 0x74C72u + 2u * gi, 0u);
        put32le(h7_ctx + 0x73930u + 4u * gi, 2000u);
        gi = row0 * 29u + (col0 - 1u);
        put16le(h7_ctx + 0x74C72u + 2u * gi, 0u);
        put32le(h7_ctx + 0x73930u + 4u * gi, 2000u);
        gi = row0 * 29u + (col0 + 1u);
        put16le(h7_ctx + 0x74C72u + 2u * gi, 0u);
        put32le(h7_ctx + 0x73930u + 4u * gi, 10000u);
        put32le(h7_buf + 8u + 0u, 2000u);
        put32le(h7_buf + 8u + 8u, 2000u);
        put32le(h7_buf + 8u + 16u, 10000u);
        put32le(h7_buf + 8u + 24u, 10000u);

        /* 04.78 People mode bypasses Hook #7 unconditionally (H20 and
         * non-H20): exact stock rank m=1, no grid vote / depth update. */
        live->hz60.shoot_mode_last = 0x20Du;
        memset(&c->r19.vote, 0, sizeof(c->r19.vote));
        live->depth_conf = 3u;
        live->depth_pos = 10000;
        live->depth_cls = 1u;
        live->depth_cv = z8p_test_cv;
        live->depth_miss = 0u;
        live->skm.h7_depth_hold = 0u;
        CHECK(z8p_r19_grid_vote(4u, h7_buf, 1,
                                (uint64_t)(uintptr_t)h7_ctx,
                                (uint64_t)(uintptr_t)h7_sp) == 1 &&
              c->r19.vote.prev_pos == 2000 &&
              c->r19.vote.prev_valid == 1u &&
              c->r19.vote.last_out == 2000 &&
              c->r19.vote.overrides == 0u &&
              c->r19.vote.splits == 0u &&
              live->skm.h7_depth_hold == 0u &&
              live->depth_pos == 10000 && live->depth_conf == 3u,
              "0478 H7 People stock pass-through hold=%u pos=%d",
              live->skm.h7_depth_hold, live->depth_pos);

        /* Non-People (Bird mode 5): depth memory active (Rev11 restored). */
        c->np2k_dual.mode_2c94 = 5u;
        live->hz60.shoot_mode_last = 0x200u;
        memset(&c->r19.vote, 0, sizeof(c->r19.vote));
        live->depth_conf = 3u;
        live->depth_pos = 10000;
        live->depth_cls = 1u;
        live->depth_cv = z8p_test_cv;
        live->depth_miss = 0u;
        live->skm.h7_depth_hold = 0u;
        CHECK(z8p_r19_grid_vote(4u, h7_buf, 1,
                                (uint64_t)(uintptr_t)h7_ctx,
                                (uint64_t)(uintptr_t)h7_sp) >= 2 &&
              live->skm.h7_depth_hold == 1u,
              "0478 H7 Bird mode5 depth hold baseline=%u",
              live->skm.h7_depth_hold);

        /* Animal mode 4: depth memory active. */
        c->np2k_dual.mode_2c94 = 4u;
        live->hz60.shoot_mode_last = 0x200u;
        memset(&c->r19.vote, 0, sizeof(c->r19.vote));
        live->depth_conf = 3u;
        live->depth_pos = 10000;
        live->depth_cls = 1u;
        live->depth_cv = z8p_test_cv;
        live->depth_miss = 0u;
        live->skm.h7_depth_hold = 0u;
        CHECK(z8p_r19_grid_vote(4u, h7_buf, 1,
                                (uint64_t)(uintptr_t)h7_ctx,
                                (uint64_t)(uintptr_t)h7_sp) >= 2 &&
              live->skm.h7_depth_hold == 1u,
              "0478 H7 Animal mode4 depth hold baseline=%u",
              live->skm.h7_depth_hold);
    }

    /* ---- 5. Hook #9 People unconditional 1.0x stock lens speed ----- */
    {
        int32_t ot, ov;
        uint32_t oo;

        memset(z8p_test_control, 0, 16384u);
        memset(z8p_test_dma, 0, sizeof(z8p_test_dma));
        c->magic = Z8P_CTRL_MAGIC;
        c->cntfrq = 62500000ull;
        c->r16.lv_on = 1u;
        z8p_np2k_reset(c);
        c->np2k_dual.mode_2c94 = 2u;
        live = z8p_np2k_live();
        live->magic = Z8P_NP2K_LIVE_MAGIC;
        live->hz60.shoot_mode_last = 0x20Du;
        z8p_test_rev_mnt_ptr = 0ull;
        z8p_test_rev_hist[0] = 0x11111111;
        z8p_test_rev_hist[1] = 0x22222222;

        test_host_rev_call(3u, 2000, 1000u, 1000, 1234, &ot, &ov, &oo);
        CHECK(ot == 2000 && ov == 1234 && oo == 3u &&
              z8p_test_rev_hist[0] == 0x11111111 &&
              z8p_test_rev_hist[1] == 0x22222222 &&
              c->r16.rev_last_dir == 1 && c->r16.rev_last_ms == 1000u &&
              c->r16.rev_count == 0u && c->r16.rev_same_streak == 0u,
              "0477 H9 H20 People first move 1.0x untouched op=%u", oo);

        test_host_rev_call(3u, 0, 1010u, 1000, 1234, &ot, &ov, &oo);
        CHECK(ot == 0 && ov == 1234 && oo == 3u &&
              z8p_test_rev_hist[0] == 0x11111111 &&
              z8p_test_rev_hist[1] == 0x22222222 &&
              c->r16.rev_last_dir == -1 && c->r16.rev_last_ms == 1010u &&
              c->r16.rev_count == 0u && c->r16.rev_same_streak == 0u,
              "0477 H9 H20 People reversal 1.0x untouched op=%u cmd=%d,%d",
              oo, ot, ov);

        /* 04.78: People mode bypass is unconditional (shoot_mode 0x200
         * unpressed still returns byte-for-byte 1.0x). */
        live->hz60.shoot_mode_last = 0x200u;
        test_host_rev_call(3u, 2000, 2000u, 1000, 1234, &ot, &ov, &oo);
        test_host_rev_call(3u, 0, 2010u, 1000, 1234, &ot, &ov, &oo);
        CHECK(ot == 0 && ov == 1234 && oo == 3u &&
              z8p_test_rev_hist[0] == 0x11111111 &&
              z8p_test_rev_hist[1] == 0x22222222 &&
              c->r16.rev_last_dir == -1 && c->r16.rev_last_ms == 2010u &&
              c->r16.rev_count == 0u && c->r16.rev_same_streak == 0u,
              "0478 H9 People reversal 1.0x regardless of shoot_mode");

        /* Bird mode 5 also returns 1.0x untouched (Rev9). */
        c->np2k_dual.mode_2c94 = 5u;
        live->hz60.shoot_mode_last = 0x20Du;
        c->r16.rev_count = 0u;
        c->r16.rev_same_streak = 0u;
        test_host_rev_call(3u, 2000, 3000u, 1000, 1234, &ot, &ov, &oo);
        test_host_rev_call(3u, 0, 3010u, 1000, 1234, &ot, &ov, &oo);
        CHECK(ot == 0 && ov == 1234 && oo == 3u &&
              c->r16.rev_count == 0u,
              "0477 H9 Bird mode5 reversal 1.0x untouched op=%u", oo);
        /* Animal mode 4 stays on the proven brake path. */
        c->np2k_dual.mode_2c94 = 4u;
        c->r16.rev_count = 0u;
        c->r16.rev_same_streak = 0u;
        test_host_rev_call(3u, 2000, 3000u, 1000, 1234, &ot, &ov, &oo);
        test_host_rev_call(3u, 0, 3010u, 1000, 1234, &ot, &ov, &oo);
        CHECK(ot == 500 && ov == 0 && oo == 4u &&
              c->r16.rev_count == 1u,
              "0477 H9 Animal mode4 reversal still brakes");
    }

    printf("R0477 h20-fast-lock fixes PASS (updated 04.78) "
           "H1-continuous-0x1F, H13-rule2-removed, FUS1-H20-case2-bridges, "
           "H7-H9-people-stock-bypass\n");
}

/* ------------------------------------------------------------------ */
/* 04.78.00 People-Clean-AF: unconditional People-mode (mode_2c94==2)  */
/* stock bypass for Hooks #4/#7/#9, continuous H1 0x1F, Rule 2 removal, */
/* FUS1 H20 Case 2, H20D telemetry and MAX_WRITES=30.                  */
/* ------------------------------------------------------------------ */
static void test_rel0478_people_clean_af(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    z8p_np2k_live_t *live;
    uint8_t *fc = g_np2k_ctx2;
    uint8_t *bkt = fc + 0x60u;
    uint8_t *a = g_np2k_arena;
    uint8_t *r, *rec;
    np2k_tbox_t bb[6];
    uint8_t fbuf[Z8P_NP2K_FILE_BYTES];
    uint32_t seq = 1100u;
    uint32_t k;
    int rc;

    /* ---- 1. Hook #4 People stock bypass vs Bird/0 active ------------ */
    memset(z8p_test_control, 0, 16384u);
    c->magic = Z8P_CTRL_MAGIC;
    c->cntfrq = 62500000ull;
    c->r16.lv_on = 1u;
    c->np2k_dual.mode_2c94 = 2u;
    c->r16.static_af_damped_flag = 1u;
    c->r16.static_af_sign = -1;
    c->r16.static_af_ms = 77u;
    rc = z8p_static_af_decide(0x3200u, 100, 1024u, 100u);
    CHECK(rc == Z8P_STATIC_AF_STOCK && c->r16.static_af_sign == 0 &&
          c->r16.static_af_damped_flag == 0u &&
          c->r16.static_af_ms == 77u,
          "0478 H4 People big-error STOCK rc=%d sign=%d flag=%u",
          rc, (int)c->r16.static_af_sign, c->r16.static_af_damped_flag);
    c->r16.static_af_sign = 1;
    rc = z8p_static_af_decide(0x600u, 100, 362u, 101u);
    CHECK(rc == Z8P_STATIC_AF_STOCK && c->r16.static_af_sign == 0,
          "0478 H4 People deadband STOCK rc=%d", rc);

    c->np2k_dual.mode_2c94 = 5u;
    c->r16.static_af_sign = 0;
    c->r16.static_af_ms = 0u;
    rc = z8p_static_af_decide(0x3200u, 100, 1024u, 100u);
    CHECK(rc == Z8P_STATIC_AF_STOCK && c->r16.static_af_sign == 0,
          "0478 H4 Bird mode5 STOCK rc=%d sign=%d", rc,
          (int)c->r16.static_af_sign);
    c->np2k_dual.mode_2c94 = 0u;
    c->r16.static_af_sign = 0;
    c->r16.static_af_ms = 0u;
    rc = z8p_static_af_decide(0x1400u, 100, 1024u, 100u);
    CHECK(rc == Z8P_STATIC_AF_HOLD && c->r16.static_af_sign == 0,
          "0478 H4 mode0 active deadband HOLD rc=%d", rc);
    c->r16.static_af_sign = 0;
    c->r16.static_af_ms = 0u;
    rc = z8p_static_af_decide(0x3200u, 100, 1024u, 100u);
    CHECK(rc == Z8P_STATIC_AF_PASS && c->r16.static_af_sign == 1,
          "0478 H4 mode0 active big-error PASS rc=%d", rc);

    /* ---- 2. Hook #7 People exact stock rank pass-through ------------ */
    {
        static uint8_t h7_ctx[0x76000];
        uint8_t h7_buf[8u + 8u * 6u];
        int32_t h7_tp[2];
        uint8_t h7_sp[0x100];
        uint32_t gi, col0, row0, m;
        static const uint32_t active_modes[2] = {5u, 0u};

        memset(z8p_test_control, 0, 16384u);
        memset(z8p_test_dma, 0, sizeof(z8p_test_dma));
        b2_setup();
        np2k_setup_v2();
        c->cntfrq = 62500000ull;
        c->r16.lv_on = 1u;
        z8p_test_cv = 31000000000ull;
        z8p_np2k_reset(c);
        c->np2k_dual.mode_2c94 = 2u;
        c->np2k_dual.h1_last_ctx = Z8P_NP2K_CTX_STATE_VA;
        live = z8p_np2k_live();
        live->magic = Z8P_NP2K_LIVE_MAGIC;

        memset(h7_ctx, 0, sizeof(h7_ctx));
        memset(h7_sp, 0, sizeof(h7_sp));
        memset(h7_buf, 0, sizeof(h7_buf));
        h7_tp[0] = 0;
        h7_tp[1] = 2000;
        *(uint64_t *)(void *)(h7_sp + 0x98u) =
            (uint64_t)(uintptr_t)&h7_tp[0];
        r = np2k_new_result(0x100000u, 0u, ++seq);
        np2k_people_rec(r, 900u);
        np2k_part(r + 0x10u, 4u, 4128u, 2752u, 80u, 80u, 900u, 0u);
        z8p_b2_vis_any(r);
        c->r19.vote.prev_valid = 0u;
        live->depth_conf = 0u;
        live->depth_miss = 0u;
        live->skm.h7_depth_hold = 0u;

        col0 = (512u * 29u) >> 10;
        row0 = (340u * 1638u + 32768u) >> 16;
        for (gi = 0u; gi < 493u; gi++) {
            put16le(h7_ctx + 0x74C72u + 2u * gi, 9u);
        }
        gi = (row0 - 1u) * 29u + col0;
        put16le(h7_ctx + 0x74C72u + 2u * gi, 0u);
        put32le(h7_ctx + 0x73930u + 4u * gi, 2000u);
        gi = row0 * 29u + (col0 - 1u);
        put16le(h7_ctx + 0x74C72u + 2u * gi, 0u);
        put32le(h7_ctx + 0x73930u + 4u * gi, 2000u);
        gi = row0 * 29u + (col0 + 1u);
        put16le(h7_ctx + 0x74C72u + 2u * gi, 0u);
        put32le(h7_ctx + 0x73930u + 4u * gi, 10000u);
        put32le(h7_buf + 8u + 0u, 2000u);
        put32le(h7_buf + 8u + 8u, 2000u);
        put32le(h7_buf + 8u + 16u, 10000u);
        put32le(h7_buf + 8u + 24u, 10000u);

        live->hz60.shoot_mode_last = 0x20Du;
        live->depth_conf = 3u;
        live->depth_pos = 10000;
        live->depth_cls = 1u;
        live->depth_cv = z8p_test_cv;
        live->depth_miss = 0u;
        live->skm.h7_depth_hold = 0u;
        memset(&c->r19.vote, 0, sizeof(c->r19.vote));
        CHECK(z8p_r19_grid_vote(4u, h7_buf, 1,
                                (uint64_t)(uintptr_t)h7_ctx,
                                (uint64_t)(uintptr_t)h7_sp) == 1 &&
              c->r19.vote.overrides == 0u &&
              c->r19.vote.splits == 0u &&
              c->r19.vote.prev_pos == 2000 &&
              c->r19.vote.prev_valid == 1u &&
              c->r19.vote.last_out == 2000 &&
              live->skm.h7_depth_hold == 0u &&
              live->depth_pos == 10000 && live->depth_conf == 3u,
              "0478 H7 People stock pass-through overrides=%u splits=%u",
              c->r19.vote.overrides, c->r19.vote.splits);

        for (m = 0u; m < 2u; m++) {
            c->np2k_dual.mode_2c94 = active_modes[m];
            live->hz60.shoot_mode_last = 0x200u;
            memset(&c->r19.vote, 0, sizeof(c->r19.vote));
            live->depth_conf = 3u;
            live->depth_pos = 10000;
            live->depth_cls = 1u;
            live->depth_cv = z8p_test_cv;
            live->depth_miss = 0u;
            live->skm.h7_depth_hold = 0u;
            CHECK(z8p_r19_grid_vote(4u, h7_buf, 1,
                                    (uint64_t)(uintptr_t)h7_ctx,
                                    (uint64_t)(uintptr_t)h7_sp) >= 2 &&
                  live->skm.h7_depth_hold == 1u &&
                  c->r19.vote.overrides >= 1u,
                  "0478 H7 mode%u active depth vote hold=%u overrides=%u",
                  active_modes[m], live->skm.h7_depth_hold,
                  c->r19.vote.overrides);
        }
    }

    /* ---- 3. Hook #13 Rule 2 removed, Rule 1 + motion bail intact ---- */
    memset(z8p_test_control, 0, 16384u);
    memset(z8p_test_dma, 0, sizeof(z8p_test_dma));
    b2_setup();
    np2k_setup_v2();
    c->cntfrq = 62500000ull;
    c->r16.lv_on = 1u;
    z8p_test_cv = 32000000000ull;
    z8p_np2k_reset(c);
    c->np2k_dual.mode_2c94 = 2u;
    c->np2k_dual.h1_last_ctx = Z8P_NP2K_CTX_STATE_VA;
    live = z8p_np2k_live();
    live->magic = Z8P_NP2K_LIVE_MAGIC;
    np2k_init_h2_frame(0x713u, 1u, 0u);
    put32le(bkt + 0x140u, 1u);
    put32le(bkt + 0x08u, 400u);
    np2k_put16(fc + 0x28C0u, 1920u);
    c->np2k_dual.ctx_mask = 0x713u;
    live->up_last_ok_cv = z8p_test_cv;
    live->up_eye_streak = 0u;
    live->up_eye_cv = 0ull;
    live->up_vel_vx = 0;
    live->up_vel_vy = 0;
    live->up_vel_sx = 0u;
    live->up_vel_sy = 0u;
    live->hz60.shoot_mode_last = 0x20Du;
    live->hz60.sched_cfg_last = 0u;
    live->up_s2_skipped_flag = 0u;
    live->hz60.h1_ppl_60hz_skips = 0u;
    live->hz60.h1_ppl_60hz_bail = 0u;
    CHECK(z8p_s2_should_skip(Z8P_NP2K_CTX_STATE_VA) == 0u &&
          live->up_s2_skipped_flag == 0u &&
          live->hz60.h1_ppl_60hz_skips == 0u &&
          live->hz60.h1_ppl_60hz_bail == 1u,
          "0478 H13 Rule2 removed shoot_mode>=0x20b does not skip");

    live->hz60.shoot_mode_last = 0x200u;
    live->up_eye_streak = 2u;
    live->up_eye_cv = z8p_test_cv;
    live->up_s2_skipped_flag = 1u;
    uint32_t sk0 = live->hz60.h1_ppl_60hz_skips;
    uint32_t bail0 = live->hz60.h1_ppl_60hz_bail;
    CHECK(z8p_s2_should_skip(Z8P_NP2K_CTX_STATE_VA) == 0u &&
          live->up_s2_skipped_flag == 0u &&
          live->hz60.h1_ppl_60hz_skips == sk0 &&
          live->hz60.h1_ppl_60hz_bail == bail0 + 1u,
          "0479 H13 calm unpressed steady never skips");
    live->up_vel_vx = 32;
    live->up_vel_sx = 2u;
    live->up_s2_skipped_flag = 0u;
    CHECK(z8p_s2_should_skip(Z8P_NP2K_CTX_STATE_VA) == 0u &&
          live->up_s2_skipped_flag == 0u &&
          live->hz60.h1_ppl_60hz_bail == bail0 + 2u,
          "0478 H13 motion >=32 Q4 px/frame keeps native Stage2");
    live->up_vel_vx = 0;
    live->up_vel_sx = 0u;
    live->hz60.shoot_mode_last = 0x20Du;
    live->up_s2_skipped_flag = 0u;
    CHECK(z8p_s2_should_skip(Z8P_NP2K_CTX_STATE_VA) == 0u &&
          live->up_s2_skipped_flag == 0u &&
          live->hz60.h1_ppl_60hz_bail == bail0 + 3u,
          "0478 H13 active shoot_mode 0x20d keeps native Stage2");

    /* ---- 4. FUS1 H20 Case 2 + cls!=1 stamp + 28/65 ms guards -------- */
    z8p_np2k_reset(c);
    c->np2k_dual.mode_2c94 = 2u;
    c->np2k_dual.h1_last_ctx = Z8P_NP2K_CTX_STATE_VA;
    live = z8p_np2k_live();
    live->magic = Z8P_NP2K_LIVE_MAGIC;
    live->hz60.shoot_mode_last = 0x20Du;
    memset(bb, 0, sizeof(bb));
    bb[0].x = 233u; bb[0].y = 94u; bb[0].w = 9u; bb[0].h = 9u;
    bb[0].score = 443u; bb[0].cls = 0u;
    bb[1].x = 235u; bb[1].y = 100u; bb[1].w = 41u; bb[1].h = 37u;
    bb[1].score = 518u; bb[1].cls = 3u;
    np2k_h2_boxes(bb, 2u);
    r = np2k_new_result(0x100000u, 2u, ++seq);
    rec = r + 0x10u;
    np2k_people_rec(r, 900u);
    np2k_part(rec, 0u, 5000u, 2100u, 400u, 400u, 900u, 0u);
    np2k_part(rec, 4u, 5010u, 2021u, 60u, 60u, 800u, 0u);
    CHECK(z8p_np2k_people_fuse(c, r) == 0 &&
          live->last_case1_live_cv == z8p_test_cv,
          "0478 FUS1 Case1 stamps live People template under H20");

    {
        uint32_t rg0 = live->fuse.ppl_reject_gate;
        uint32_t md0 = live->skm.ppl_rej_mode;
        uint32_t br0, m10, st0;
        r = np2k_new_result(0x100000u, 0u, ++seq);
        rec = r + 0x10u;
        put32le(rec + 0x14u, 3u);
        put32le(rec + 0x18u, 1u);
        CHECK(z8p_np2k_people_fuse(c, r) == 0 &&
              live->last_case1_live_cv == z8p_test_cv &&
              live->fuse.ppl_reject_gate == rg0 + 1u &&
              live->skm.ppl_rej_mode == md0 + 1u,
              "0478 FUS1 live cls!=1 stamps last_case1_live_cv");

        br0 = live->fuse.ppl_bridge_drop;
        m10 = live->skm.ppl_bridge_m1;
        r = np2k_new_result(0x100000u, 0u, ++seq);
        put32le(r + 0x10u + 0x10u, 7u);
        put32le(r + 0x10u + 0x14u, 6u);
        put32le(r + 0x10u + 0x18u, 0u);
        CHECK(z8p_np2k_people_fuse(c, r) == 0 &&
              live->fuse.ppl_bridge_drop == br0 &&
              live->skm.ppl_bridge_m1 == m10,
              "0478 FUS1 28ms active-frame guard still blocks same-frame bridge");

        z8p_test_cv += 2500000ull; /* 40 ms @ 62.5 MHz */
        live->last_case1_live_cv = z8p_test_cv - 2500000ull;
        live->native_case1_cv = 0ull;
        live->ipu760_last_cv = 0ull;
        live->saved_ppl_valid = 1u;
        live->saved_ppl_cv = z8p_test_cv;
        live->saved_ppl_bridge_run = 0u;
        np2k_h2_boxes(bb, 2u);
        r = np2k_new_result(0x100000u, 0u, ++seq);
        put32le(r + 0x10u + 0x10u, 7u);
        put32le(r + 0x10u + 0x14u, 6u);
        put32le(r + 0x10u + 0x18u, 0u);
        CHECK(z8p_np2k_people_fuse(c, r) == 1 &&
              live->fuse.ppl_bridge_drop == br0 + 1u &&
              live->skm.ppl_bridge_m1 == m10 &&
              live->skm.ppl_vel_lead == 0u &&
              np2k_get16(r + 0x10u + 0x74u) == z8p_np2k_map_x(233u) &&
              np2k_get16(r + 0x10u + 0x76u) == z8p_np2k_map_y(94u),
              "0479 FUS1 H20 mode0 true drop bridges exact no-lead");

        /* 65 ms freshness kept: 0x1F pose 80 ms old is rejected. */
        z8p_test_cv += 5000000ull; /* 80 ms */
        live->last_case1_live_cv = 0ull;
        live->native_case1_cv = 0ull;
        live->ipu760_last_cv = 0ull;
        live->saved_ppl_valid = 1u;
        live->saved_ppl_cv = z8p_test_cv;
        live->saved_ppl_bridge_run = 0u;
        st0 = live->skm.ppl_rej_stale;
        r = np2k_new_result(0x100000u, 0u, ++seq);
        put32le(r + 0x10u + 0x10u, 7u);
        put32le(r + 0x10u + 0x14u, 6u);
        put32le(r + 0x10u + 0x18u, 0u);
        CHECK(z8p_np2k_people_fuse(c, r) == 0 &&
              live->skm.ppl_rej_stale == st0 + 1u,
              "0478 FUS1 65ms freshness still rejects stale 0x1F pose");
    }

    /* ---- 5. H1 continuous 0x1F + telemetry + mask 0x80 untouched ---- */
    memset(z8p_test_control, 0, 16384u);
    memset(z8p_test_dma, 0, sizeof(z8p_test_dma));
    b2_setup();
    np2k_setup_v2();
    c->cntfrq = 62500000ull;
    c->r16.lv_on = 1u;
    z8p_test_cv = 33000000000ull;
    z8p_np2k_reset(c);
    c->np2k_dual.mode_2c94 = 2u;
    c->np2k_dual.h1_last_ctx = Z8P_NP2K_CTX_STATE_VA;
    live = z8p_np2k_live();
    live->magic = Z8P_NP2K_LIVE_MAGIC;
    np2k_put64(g_np2k_ctx + 0x000u, 0x0E19421800ull);
    put32le(a + 0x1000u + 0x2C94u, 2u);
    np2k_put64(fc + 0x10u, NP2K_ARENA_VA_T + 0xE00ull);
    put32le(a + 0xE04u, 0x206u);
    put32le(g_np2k_frame + 0x218u, 1u);
    put32le(g_np2k_frame + 0x21Cu, 1u);
    put32le(g_np2k_frame + 0x220u, 0u);
    g_np2k_frame[0x224u] = 0u;
    g_np2k_d[0x244u] = 1u; /* D[2]+0x44 AF active */
    live->native_case1_cv = z8p_test_cv;
    live->up_lock_valid = 1u;
    live->up_lock_cv = z8p_test_cv;
    live->sp74_h1_vsync_saves = 0u;
    live->ipu760_last_cv = 0ull;
    live->h1_mask_or = 0u;
    live->h1_d2_on_hits = 0u;
    live->h1_d2_mask80_hits = 0u;
    {
        static const uint32_t smodes[2] = {0x206u, 0x20Du};
        for (k = 0u; k < 2u; k++) {
            put32le(a + 0xE04u, smodes[k]);
            put32le(fc + 0x28u, 0x703u);
            z8p_h1_safe_launch(Z8P_NP2K_CTX_STATE_VA, Z8P_NP2K_FRAME_LO_VA);
            CHECK(np2k_get32(fc + 0x28u) == 0x713u &&
                  c->np2k_dual.h1_launch_1f == k + 1u &&
                  live->sp74_h1_vsync_saves == 0u &&
                  live->h1_mask_or == 0x703u &&
                  live->h1_d2_on_hits == k + 1u &&
                  live->h1_d2_mask80_hits == 0u &&
                  live->up_lock_valid == 1u &&
                  live->hz60.shoot_mode_last == smodes[k],
                  "0478 H1 mode2 smode0x%x launch=0x%x l1f=%llu maskOr=0x%x d2=%u/%u",
                  smodes[k], np2k_get32(fc + 0x28u),
                  (unsigned long long)c->np2k_dual.h1_launch_1f,
                  live->h1_mask_or, live->h1_d2_on_hits,
                  live->h1_d2_mask80_hits);
        }
    }
    put32le(a + 0xE04u, 0x20Du);
    put32le(fc + 0x28u, 0x780u);
    z8p_h1_safe_launch(Z8P_NP2K_CTX_STATE_VA, Z8P_NP2K_FRAME_LO_VA);
    CHECK(np2k_get32(fc + 0x28u) == 0x780u &&
          c->np2k_dual.h1_launch_1f == 2u &&
          live->sp74_h1_vsync_saves == 1u &&
          live->ipu760_last_cv == z8p_test_cv &&
          live->h1_mask_or == 0x783u &&
          live->h1_d2_on_hits == 3u &&
          live->h1_d2_mask80_hits == 1u,
          "0478 H1 mask0x80 untouched saves=%u cv=%llu maskOr=0x%x d2=%u/%u",
          live->sp74_h1_vsync_saves,
          (unsigned long long)live->ipu760_last_cv,
          live->h1_mask_or, live->h1_d2_on_hits,
          live->h1_d2_mask80_hits);

    /* ---- 6. H20D tail block in z8p_np2k_build + MAX_WRITES=30 ------- */
    CHECK(Z8P_NP2K_MAX_WRITES == 30u, "0478 MAX_WRITES=%u",
          (unsigned)Z8P_NP2K_MAX_WRITES);
    CHECK(sizeof(z8p_np2k_live_t) <= Z8P_NP2K_LIVE_BYTES &&
          __builtin_offsetof(z8p_np2k_live_t, fuse) == 0x2C4u,
          "0478 NP2K live layout size=%zu",
          sizeof(z8p_np2k_live_t));
    memset(z8p_test_control, 0, 16384u);
    memset(z8p_test_dma, 0, sizeof(z8p_test_dma));
    b2_setup();
    np2k_setup_v2();
    c->cntfrq = 62500000ull;
    c->r16.lv_on = 1u;
    z8p_test_cv = 34000000000ull;
    z8p_np2k_reset(c);
    c->np2k_dual.mode_2c94 = 2u;
    c->np2k_dual.h1_hits = 2u;
    live = z8p_np2k_live();
    live->magic = Z8P_NP2K_LIVE_MAGIC;
    live->h1_mask_or = 0x713u;
    live->h1_d2_on_hits = 17u;
    live->h1_d2_mask80_hits = 5u;
    live->s1_dt_min = 0x111u;
    live->s1_dt_max = 0x222u;
    live->s1_dt_last = 0x333u;
    live->f1_dt_min = 0x444u;
    live->f1_dt_max = 0x555u;
    live->f1_dt_last = 0x666u;
    live->h1_hp_skips = 0x777u;
    live->s1_stk_min = 0x888u;
    live->s1_stk_max = 0x999u;
    live->s1_stk_last = 0xAAAu;
    live->up_d0_relays = 0x0D0D0A01u;
    live->sp74_flags = 3u;
    for (k = 0u; k < 208u; k++) {
        live->sp74_buf2[k] = (uint8_t)(k ^ 0x5Au);
    }
    memset(g_np2k_d, 0, sizeof(g_np2k_d));
    put32le(g_np2k_d + 0x244u, 0xD2440001u); /* D[2]+0x44 (04.80 only) */
    put32le(g_np2k_d + 0x24Cu, 0xD24C0002u); /* D[2]+0x4C */
    memset(fbuf, 0xA5, sizeof(fbuf));
    memset(z8p_test_dma + Z8P_NP2K_STATE_OFF, 0, Z8P_NP2K_STATE_BYTES);
    CHECK(z8p_np2k_build(fbuf, z8p_test_dma + Z8P_NP2K_STATE_OFF) ==
          Z8P_NP2K_FILE_BYTES, "0478/0480 H20D build size");
    {
        const uint32_t b2o = 0x460u + 0x30u; /* SP74 buf2 file offset */
        CHECK(np2k_get32(fbuf + 0x460u) == Z8P_NP2K_SP74_MAGIC &&
              np2k_get32(fbuf + b2o + 144u) == Z8P_NP2K_H20D_MAGIC &&
              np2k_get32(fbuf + b2o + 148u) == 0x713u &&
              np2k_get32(fbuf + b2o + 152u) == 17u &&
              np2k_get32(fbuf + b2o + 156u) == 5u,
              "0478/0480 H20D header magic=0x%08x tele=%u/%u/%u",
              np2k_get32(fbuf + b2o + 144u),
              np2k_get32(fbuf + b2o + 148u),
              np2k_get32(fbuf + b2o + 152u),
              np2k_get32(fbuf + b2o + 156u));
        CHECK(memcmp(fbuf + b2o, live->sp74_buf2, 144u) == 0,
              "0478/0480 H20D preserves SP74 buf2[0..143]");
        CHECK(np2k_get32(fbuf + b2o + 160u) == 0x111u &&
              np2k_get32(fbuf + b2o + 164u) == 0x222u &&
              np2k_get32(fbuf + b2o + 168u) == 0x333u &&
              np2k_get32(fbuf + b2o + 172u) == 0x444u &&
              np2k_get32(fbuf + b2o + 176u) == 0x555u &&
              np2k_get32(fbuf + b2o + 180u) == 0x666u,
              "0478/0480 H20D serializes s1/f1 dt min/max/last");
        CHECK(np2k_get32(fbuf + b2o + 184u) == 0x777u &&
              np2k_get32(fbuf + b2o + 188u) == 0x888u &&
              np2k_get32(fbuf + b2o + 192u) == 0x999u &&
              np2k_get32(fbuf + b2o + 196u) == 0xAAAu,
              "0478/0480 H20D serializes pressure-guard fields");
        CHECK(np2k_get32(fbuf + b2o + 200u) == 0x0D0D0A01u &&
              np2k_get32(fbuf + b2o + 204u) == 0xD24C0002u,
              "0478/0481 H20D up_d0_relays + guarded D[2]+0x4C read");
        CHECK(np2k_get32(fbuf + 0x7FCu) == z8p_crc32(fbuf, 0x7FCu),
              "0478/0480 H20D CRC32");
    }
    /* Live state not ready: H20D still written with zero telemetry and the
     * guarded D reads never fault. */
    live->magic = 0u;
    memset(fbuf, 0, sizeof(fbuf));
    memset(z8p_test_dma + Z8P_NP2K_STATE_OFF, 0, Z8P_NP2K_STATE_BYTES);
    CHECK(z8p_np2k_build(fbuf, z8p_test_dma + Z8P_NP2K_STATE_OFF) ==
          Z8P_NP2K_FILE_BYTES &&
          np2k_get32(fbuf + 0x460u + 0x30u + 144u) == Z8P_NP2K_H20D_MAGIC &&
          np2k_get32(fbuf + 0x460u + 0x30u + 148u) == 0u &&
          np2k_get32(fbuf + 0x460u + 0x30u + 152u) == 0u &&
          np2k_get32(fbuf + 0x460u + 0x30u + 156u) == 0u &&
          np2k_get32(fbuf + 0x460u + 0x30u + 160u) == 0u &&
          np2k_get32(fbuf + 0x460u + 0x30u + 164u) == 0u &&
          np2k_get32(fbuf + 0x460u + 0x30u + 168u) == 0u &&
          np2k_get32(fbuf + 0x460u + 0x30u + 172u) == 0u &&
          np2k_get32(fbuf + 0x460u + 0x30u + 176u) == 0u &&
          np2k_get32(fbuf + 0x460u + 0x30u + 180u) == 0u &&
          np2k_get32(fbuf + 0x460u + 0x30u + 184u) == 0u &&
          np2k_get32(fbuf + 0x460u + 0x30u + 188u) == 0u &&
          np2k_get32(fbuf + 0x460u + 0x30u + 192u) == 0u &&
          np2k_get32(fbuf + 0x460u + 0x30u + 196u) == 0u &&
          np2k_get32(fbuf + 0x460u + 0x30u + 200u) == 0u,
          "0478/0480 H20D live-not-ready zero telemetry");

    printf("R0478 people-clean-af PASS H4/H7/H9 People-stock-bypass, "
           "H1-continuous-0x1F+telemetry, H13-rule2-removed, "
           "FUS1-H20-bridge+guards, H20D/MAX_WRITES=30\n");
}

/* ------------------------------------------------------------------ */
/* 04.79.00 clean-merge-af: Hook #8 People-mode unconditional bypass,  */
/* H2 skip[2]=1 Animal-merger protection, FUS1 Case 2 mode0-only exact */
/* no-lead bridge, Hook #13 never-skip + Stage-1/0x1F latency H20D.    */
/* ------------------------------------------------------------------ */
static void test_rel0479_clean_merge_af(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    z8p_np2k_live_t *live;
    uint8_t *fc = g_np2k_ctx2;
    uint8_t *bkt = fc + 0x60u;
    uint8_t *a = g_np2k_arena;
    uint8_t *r, *rec;
    np2k_tbox_t bb[6];
    uint8_t fbuf[Z8P_NP2K_FILE_BYTES];
    uint64_t h2_va = Z8P_NP2K_CTX_STATE_VA + 0x29A8ull;
    uint32_t seq = 1300u;
    uint32_t k, holds0;

    /* ---- 1. Hook #8 bypass on mode_2c94==2 regardless of vis class -- */
    {
        uint8_t g[0x80];
        uint64_t gva;
        int32_t rr;
        memset(z8p_test_control, 0, 16384u);
        memset(z8p_test_dma, 0, sizeof(z8p_test_dma));
        b2_setup();
        z8p_r19_reset(c);
        memset(g, 0, sizeof(g));
        gva = (uint64_t)(uintptr_t)g;
        put32le(g + 0x5Cu, 0x8000u);
        z8p_r19_vis_gear_db(c, 56u, 100u);

        /* People mode + vis_class 0: raw_err passes straight through. */
        c->np2k_dual.mode_2c94 = 2u;
        z8p_r20_vis_box(c, 500u, 300u, 0u);
        (void)z8p_r19_err_coast(1000, gva);
        holds0 = c->r19.coast.holds;
        rr = z8p_r19_err_coast(1000 + 0x3001, gva);
        CHECK(rr == 1000 + 0x3001 && c->r19.coast.holds == holds0,
              "0479 H8 People mode2 cls0 bypass r=%d holds=%u", rr,
              c->r19.coast.holds);

        /* People mode + vis_class 2: still raw_err straight through. */
        z8p_r19_reset(c);
        c->np2k_dual.mode_2c94 = 2u;
        z8p_r20_vis_box(c, 500u, 300u, 2u);
        z8p_r19_vis_gear_db(c, 56u, 100u);
        (void)z8p_r19_err_coast(1000, gva);
        holds0 = c->r19.coast.holds;
        rr = z8p_r19_err_coast(1000 + 0x3001, gva);
        CHECK(rr == 1000 + 0x3001 && c->r19.coast.holds == holds0,
              "0479 H8 People mode2 cls2 bypass r=%d holds=%u", rr,
              c->r19.coast.holds);

        /* Bird mode 5 + vis_class 2: raw_err straight through (Rev9). */
        z8p_r19_reset(c);
        c->np2k_dual.mode_2c94 = 5u;
        z8p_r20_vis_box(c, 500u, 300u, 2u);
        z8p_r19_vis_gear_db(c, 56u, 100u);
        (void)z8p_r19_err_coast(1000, gva);
        rr = z8p_r19_err_coast(1000 + 0x3001, gva);
        CHECK(rr == 1000 + 0x3001 && c->r19.coast.holds == 0u,
              "0479 H8 Bird mode5 cls2 bypass r=%d holds=%u", rr,
              c->r19.coast.holds);

        /* Animal mode 4 + vis_class 2: exact two-frame coast preserved. */
        z8p_r19_reset(c);
        c->np2k_dual.mode_2c94 = 4u;
        z8p_r20_vis_box(c, 500u, 300u, 2u);
        z8p_r19_vis_gear_db(c, 56u, 100u);
        (void)z8p_r19_err_coast(1000, gva);
        rr = z8p_r19_err_coast(1000 + 0x3001, gva);
        CHECK(rr == 1000 && c->r19.coast.holds == 1u,
              "0479 H8 Animal mode4 cls2 still coasts r=%d holds=%u", rr,
              c->r19.coast.holds);
    }

    /* ---- 2. H2 writes frame_ctx+0x2732 = 1 unconditionally ---------- */
    memset(z8p_test_control, 0, 16384u);
    memset(z8p_test_dma, 0, sizeof(z8p_test_dma));
    b2_setup();
    np2k_setup_v2();
    c->cntfrq = 62500000ull;
    c->r16.lv_on = 1u;
    z8p_test_cv = 1400000000ull;
    z8p_np2k_reset(c);
    c->np2k_dual.mode_2c94 = 2u;
    c->np2k_dual.h1_last_ctx = Z8P_NP2K_CTX_STATE_VA;
    live = z8p_np2k_live();
    live->magic = Z8P_NP2K_LIVE_MAGIC;

    /* (a) Zero boxes / lpub == 0 still sets skip[2] = 1. */
    memset(bb, 0, sizeof(bb));
    np2k_init_h2_frame(0x713u, 1u, 0u);
    np2k_h2_boxes_arg(bb, 0u, h2_va);
    CHECK(fc[0x2732u] == 1u && fc[0x2730u] == 0u && fc[0x2734u] == 0u &&
          fc[0x26D0u] == 1u && fc[0x26D4u] == 0u &&
          np2k_get32(bkt + 0u * 0x148u + 0x140u) == 0u &&
          np2k_get32(bkt + 1u * 0x148u + 0x140u) == 0u &&
          np2k_get32(bkt + 2u * 0x148u + 0x140u) == 0u &&
          np2k_get32(bkt + 4u * 0x148u + 0x140u) == 0u &&
          np2k_get32(bkt + 5u * 0x148u + 0x140u) == 0u,
          "0479 H2 zero-box lpub0 sets skip2=%u skip0=%u skip4=%u",
          fc[0x2732u], fc[0x2730u], fc[0x2734u]);

    /* (b) Real U2 Person#2 boxes: UPIN Buckets 0/1/2 intact + skip2=1. */
    live->up_native_seen_cv = z8p_test_cv;
    live->up_lock_valid = 1u; live->up_lock_x = 31u; live->up_lock_y = 168u;
    live->up_lock_cv = z8p_test_cv;
    np2k_init_h2_frame(0x713u, 1u, 0u);
    memset(bb, 0, sizeof(bb));
    bb[0].x = 26u; bb[0].y = 171u; bb[0].w = 23u; bb[0].h = 23u;
    bb[0].score = 355u; bb[0].cls = 7u;
    bb[1].x = 36u; bb[1].y = 172u; bb[1].w = 24u; bb[1].h = 23u;
    bb[1].score = 347u; bb[1].cls = 7u;
    bb[2].x = 43u; bb[2].y = 183u; bb[2].w = 33u; bb[2].h = 32u;
    bb[2].score = 335u; bb[2].cls = 8u;
    bb[3].x = 29u; bb[3].y = 168u; bb[3].w = 8u;  bb[3].h = 8u;
    bb[3].score = 323u; bb[3].cls = 2u;
    np2k_h2_boxes_arg(bb, 4u, h2_va);
    CHECK(fc[0x2732u] == 1u && fc[0x2730u] == 0u && fc[0x2734u] == 0u &&
          np2k_get32(bkt + 0u * 0x148u + 0x140u) == 1u &&
          np2k_get32(bkt + 1u * 0x148u + 0x140u) == 1u &&
          np2k_get32(bkt + 2u * 0x148u + 0x140u) == 1u,
          "0479 H2 U2 buckets 0/1/2 intact skip2=%u", fc[0x2732u]);

    /* (c) done0 == 0 odd60 U1 eye+head boxes: Buckets 0/2/4/5 intact,
     * skip[2] = 1 and skip[0]/skip[4]/done flags unaffected. */
    live->up_lock_x = 235u; live->up_lock_y = 100u;
    live->up_lock_cv = z8p_test_cv;
    np2k_init_h2_frame(0x711u, 0u, 0u);
    memset(bb, 0, sizeof(bb));
    bb[0].x = 233u; bb[0].y = 94u;  bb[0].w = 9u;  bb[0].h = 9u;
    bb[0].score = 443u; bb[0].cls = 0u;
    bb[1].x = 246u; bb[1].y = 93u;  bb[1].w = 8u;  bb[1].h = 9u;
    bb[1].score = 326u; bb[1].cls = 0u;
    bb[2].x = 235u; bb[2].y = 100u; bb[2].w = 41u; bb[2].h = 37u;
    bb[2].score = 518u; bb[2].cls = 3u;
    np2k_h2_boxes_arg(bb, 3u, h2_va);
    CHECK(fc[0x2732u] == 1u && fc[0x2730u] == 0u && fc[0x2734u] == 0u &&
          fc[0x26D0u] == 1u && fc[0x26D4u] == 1u &&
          np2k_get32(bkt + 0u * 0x148u + 0x140u) == 1u &&
          np2k_get32(bkt + 2u * 0x148u + 0x140u) == 1u &&
          np2k_get32(bkt + 4u * 0x148u + 0x140u) == 1u &&
          np2k_get32(bkt + 5u * 0x148u + 0x140u) == 1u,
          "0479 H2 U1 buckets 0/2/4/5 intact skip2=%u d0=%u d4=%u",
          fc[0x2732u], fc[0x26D0u], fc[0x26D4u]);

    /* ---- 3. H1 stamp + Hook #13 always 0 + s1/f1 latency + H20D ---- */
    memset(z8p_test_control, 0, 16384u);
    memset(z8p_test_dma, 0, sizeof(z8p_test_dma));
    b2_setup();
    np2k_setup_v2();
    c->cntfrq = 62500000ull;
    c->r16.lv_on = 1u;
    z8p_test_cv = 0x10000000ull;
    z8p_np2k_reset(c);
    c->np2k_dual.mode_2c94 = 2u;
    c->np2k_dual.h1_last_ctx = Z8P_NP2K_CTX_STATE_VA;
    live = z8p_np2k_live();
    live->magic = Z8P_NP2K_LIVE_MAGIC;
    np2k_put64(g_np2k_ctx + 0x000u, 0x0E19421800ull);
    put32le(a + 0x1000u + 0x2C94u, 2u);
    np2k_put64(fc + 0x10u, NP2K_ARENA_VA_T + 0xE00u);
    put32le(a + 0xE04u, 0x20Du);
    put32le(g_np2k_frame + 0x218u, 1u);
    put32le(g_np2k_frame + 0x21Cu, 1u);
    put32le(g_np2k_frame + 0x220u, 0u);
    g_np2k_frame[0x224u] = 0u;
    put32le(fc + 0x28u, 0x703u);
    z8p_h1_safe_launch(Z8P_NP2K_CTX_STATE_VA, Z8P_NP2K_FRAME_LO_VA);
    CHECK(np2k_get32(fc + 0x28u) == 0x713u &&
          live->h1_start_cv_lo == (((uint32_t)z8p_test_cv) | 1u),
          "0479 H1 stamps h1_start_cv_lo=0x%x mask=0x%x",
          live->h1_start_cv_lo, np2k_get32(fc + 0x28u));
    /* Non-People-launch frame clears the sentinel back to 0. */
    put32le(fc + 0x28u, 0x780u);
    z8p_h1_safe_launch(Z8P_NP2K_CTX_STATE_VA, Z8P_NP2K_FRAME_LO_VA);
    CHECK(np2k_get32(fc + 0x28u) == 0x780u &&
          live->h1_start_cv_lo == 0u,
          "0479 H1 clears h1_start_cv_lo on mask0x80");
    /* Re-stamp People launch for latency measurement. */
    put32le(fc + 0x28u, 0x703u);
    z8p_h1_safe_launch(Z8P_NP2K_CTX_STATE_VA, Z8P_NP2K_FRAME_LO_VA);
    CHECK(live->h1_start_cv_lo == 0x10000001u,
          "0479 H1 re-stamp h1_start_cv_lo=0x%x", live->h1_start_cv_lo);

    /* Hook #13: always returns 0, refreshes native_case1_cv, records
     * s1_dt min/max/last via zero-division low-tick deltas. */
    np2k_init_h2_frame(0x713u, 1u, 0u);
    put32le(bkt + 0x140u, 1u);
    put32le(bkt + 0x08u, 400u);
    np2k_put16(fc + 0x28C0u, 1920u);
    c->np2k_dual.ctx_mask = 0x713u;
    live->up_eye_streak = 2u;
    live->up_eye_cv = 0x10000000ull;
    live->up_s2_skipped_flag = 1u;
    live->hz60.shoot_mode_last = 0x200u;
    live->hz60.sched_cfg_last = 0u;
    live->hz60.h1_ppl_60hz_skips = 0u;
    live->hz60.h1_ppl_60hz_bail = 0u;
    live->s1_dt_min = 0u; live->s1_dt_max = 0u; live->s1_dt_last = 0u;
    z8p_test_cv = 0x100003E8ull; /* low = 0x100003E8, dt = 0x3E7 */
    CHECK(z8p_s2_should_skip(Z8P_NP2K_CTX_STATE_VA) == 0u &&
          live->up_s2_skipped_flag == 0u &&
          live->native_case1_cv == z8p_test_cv &&
          live->s1_dt_min == 0x3E7u && live->s1_dt_max == 0x3E7u &&
          live->s1_dt_last == 0x3E7u &&
          live->hz60.h1_ppl_60hz_skips == 0u &&
          live->hz60.h1_ppl_60hz_bail == 1u,
          "0479 H13 always0 + s1 dt=%u hit=%llu",
          live->s1_dt_last,
          (unsigned long long)live->native_case1_cv);
    z8p_test_cv = 0x100005DCull; /* dt = 0x5DB */
    CHECK(z8p_s2_should_skip(Z8P_NP2K_CTX_STATE_VA) == 0u &&
          live->s1_dt_min == 0x3E7u && live->s1_dt_max == 0x5DBu &&
          live->s1_dt_last == 0x5DBu,
          "0479 H13 s1 dt max update min/max/last=%u/%u/%u",
          live->s1_dt_min, live->s1_dt_max, live->s1_dt_last);
    z8p_test_cv = 0x10000640ull; /* dt = 0x63F */
    CHECK(z8p_s2_should_skip(Z8P_NP2K_CTX_STATE_VA) == 0u &&
          live->s1_dt_min == 0x3E7u && live->s1_dt_max == 0x63Fu &&
          live->s1_dt_last == 0x63Fu,
          "0479 H13 s1 dt last min/max/last=%u/%u/%u",
          live->s1_dt_min, live->s1_dt_max, live->s1_dt_last);

    /* Native miss clears native_case1_cv while still never skipping. */
    put32le(bkt + 0x140u, 0u);
    put32le(bkt + 2u * 0x148u + 0x140u, 0u);
    z8p_test_cv = 0x10000641ull;
    CHECK(z8p_s2_should_skip(Z8P_NP2K_CTX_STATE_VA) == 0u &&
          live->native_case1_cv == 0ull &&
          live->up_s2_skipped_flag == 0u,
          "0479 H13 native miss clears cv and never skips");

    /* H2 0x1F completion f1_dt min/max/last (H1 stamp still 0x10000001). */
    memset(bb, 0, sizeof(bb));
    bb[0].x = 200u; bb[0].y = 100u; bb[0].w = 10u; bb[0].h = 8u;
    bb[0].score = 500u; bb[0].cls = 0u;
    np2k_init_h2_frame(0x713u, 1u, 0u);
    z8p_test_cv = 0x100007D0ull; /* dt = 0x7CF */
    np2k_h2_boxes_arg(bb, 1u, h2_va);
    CHECK(fc[0x2732u] == 1u &&
          live->f1_dt_min == 0x7CFu && live->f1_dt_max == 0x7CFu &&
          live->f1_dt_last == 0x7CFu,
          "0479 H2 f1 dt=%u skip2=%u", live->f1_dt_last, fc[0x2732u]);
    np2k_init_h2_frame(0x713u, 1u, 0u);
    z8p_test_cv = 0x10000BB8ull; /* dt = 0xBB7 */
    np2k_h2_boxes_arg(bb, 1u, h2_va);
    CHECK(live->f1_dt_min == 0x7CFu && live->f1_dt_max == 0xBB7u &&
          live->f1_dt_last == 0xBB7u,
          "0479 H2 f1 dt min/max/last=%u/%u/%u",
          live->f1_dt_min, live->f1_dt_max, live->f1_dt_last);

    /* H20D serializes the live s1/f1 timing fields cleanly. */
    memset(fbuf, 0, sizeof(fbuf));
    memset(z8p_test_dma + Z8P_NP2K_STATE_OFF, 0, Z8P_NP2K_STATE_BYTES);
    CHECK(z8p_np2k_build(fbuf, z8p_test_dma + Z8P_NP2K_STATE_OFF) ==
          Z8P_NP2K_FILE_BYTES, "0479 H20D build");
    {
        const uint32_t b2o = 0x460u + 0x30u;
        CHECK(np2k_get32(fbuf + b2o + 144u) == Z8P_NP2K_H20D_MAGIC &&
              np2k_get32(fbuf + b2o + 160u) == live->s1_dt_min &&
              np2k_get32(fbuf + b2o + 164u) == live->s1_dt_max &&
              np2k_get32(fbuf + b2o + 168u) == live->s1_dt_last &&
              np2k_get32(fbuf + b2o + 172u) == live->f1_dt_min &&
              np2k_get32(fbuf + b2o + 176u) == live->f1_dt_max &&
              np2k_get32(fbuf + b2o + 180u) == live->f1_dt_last,
              "0479 H20D s1=%u/%u/%u f1=%u/%u/%u",
              np2k_get32(fbuf + b2o + 160u),
              np2k_get32(fbuf + b2o + 164u),
              np2k_get32(fbuf + b2o + 168u),
              np2k_get32(fbuf + b2o + 172u),
              np2k_get32(fbuf + b2o + 176u),
              np2k_get32(fbuf + b2o + 180u));
    }

    /* ---- 4. FUS1 Case 2 rejects mode 1/2; mode 0 exact no-lead ------ */
    memset(z8p_test_control, 0, 16384u);
    memset(z8p_test_dma, 0, sizeof(z8p_test_dma));
    b2_setup();
    np2k_setup_v2();
    c->cntfrq = 62500000ull;
    c->r16.lv_on = 1u;
    z8p_test_cv = 1500000000ull;
    z8p_np2k_reset(c);
    c->np2k_dual.mode_2c94 = 2u;
    c->np2k_dual.h1_last_ctx = Z8P_NP2K_CTX_STATE_VA;
    live = z8p_np2k_live();
    live->magic = Z8P_NP2K_LIVE_MAGIC;
    live->saved_ppl_has_tmpl = 1u;
    live->saved_ppl_valid = 1u;
    live->saved_ppl_cv = z8p_test_cv;
    live->saved_ppl_cx = (uint16_t)z8p_np2k_map_x(192u);
    live->saved_ppl_cy = (uint16_t)z8p_np2k_map_y(128u);
    live->saved_ppl_bridge_run = 0u;
    live->saved_ppl_cold_run = 0u;
    memset(live->saved_ppl_rec, 0, sizeof(live->saved_ppl_rec));
    np2k_part(live->saved_ppl_rec, 1u, 5000u, 3000u, 400u, 300u, 800u, 0u);
    np2k_part(live->saved_ppl_rec, 3u, 4200u, 2800u, 60u, 60u, 800u, 0u);
    np2k_part(live->saved_ppl_rec, 4u, 4210u, 2810u, 50u, 50u, 700u, 0u);
    memset(bb, 0, sizeof(bb));
    bb[0].x = 233u; bb[0].y = 94u; bb[0].w = 9u; bb[0].h = 9u;
    bb[0].score = 443u; bb[0].cls = 0u;
    bb[1].x = 235u; bb[1].y = 100u; bb[1].w = 41u; bb[1].h = 37u;
    bb[1].score = 518u; bb[1].cls = 3u;
    np2k_h2_boxes(bb, 2u);

    /* mode == 1 active tracker record: rejected, zero bridge counters. */
    r = np2k_new_result(0x100000u, 1u, ++seq);
    rec = r + 0x10u;
    put32le(rec + 0x10u, 7u);
    put32le(rec + 0x14u, 6u);
    put32le(rec + 0x18u, 0u);
    put32le(rec + 0x1Cu, 800u);
    CHECK(z8p_np2k_people_fuse(c, r) == 0 &&
          live->skm.ppl_bridge_m1 == 0u &&
          live->fuse.ppl_bridge_drop == 0u &&
          np2k_get32(rec + 0x10u) == 7u &&
          np2k_get32(rec + 0x14u) == 6u,
          "0479 FUS1 Case2 mode1 rejected m1=%u", live->skm.ppl_bridge_m1);

    /* mode == 2 active tracker record: rejected as well. */
    r = np2k_new_result(0x100000u, 2u, ++seq);
    rec = r + 0x10u;
    put32le(rec + 0x10u, 7u);
    put32le(rec + 0x14u, 6u);
    put32le(rec + 0x18u, 0u);
    CHECK(z8p_np2k_people_fuse(c, r) == 0 &&
          live->skm.ppl_bridge_m1 == 0u &&
          live->fuse.ppl_bridge_drop == 0u,
          "0479 FUS1 Case2 mode2 rejected");

    /* mode == 0: positive velocity is observed but never extrapolated. */
    live->vel_ppl.valid = 1u;
    live->vel_ppl.last_cv = z8p_test_cv - 1000000ull;
    live->vel_ppl.last_x = (uint16_t)(z8p_np2k_map_x(233u) - 200u);
    live->vel_ppl.last_y = (uint16_t)z8p_np2k_map_y(94u);
    live->vel_ppl.vx = 160;
    live->vel_ppl.vy = 0;
    live->vel_ppl.streak_x = 5u;
    live->vel_ppl.streak_y = 0u;
    live->skm.ppl_vel_lead = 0u;
    np2k_h2_boxes(bb, 2u);
    r = np2k_new_result(0x100000u, 0u, ++seq);
    rec = r + 0x10u;
    put32le(rec + 0x10u, 7u);
    put32le(rec + 0x14u, 6u);
    put32le(rec + 0x18u, 0u);
    put32le(rec + 0x1Cu, 800u);
    CHECK(z8p_np2k_people_fuse(c, r) == 1 &&
          live->skm.ppl_vel_lead == 0u &&
          live->skm.ppl_bridge_m1 == 0u &&
          live->vel_ppl.vx > 0 &&
          np2k_get16(rec + 0x74u) == z8p_np2k_map_x(233u) &&
          np2k_get16(rec + 0x76u) == z8p_np2k_map_y(94u) &&
          np2k_get32(rec + 0x14u) == 1u && r[8] == 1u,
          "0479 FUS1 Case2 mode0 exact no-lead vx=%d lead=%u P4=%u,%u",
          live->vel_ppl.vx, live->skm.ppl_vel_lead,
          np2k_get16(rec + 0x74u), np2k_get16(rec + 0x76u));

    (void)k;
    printf("R0479 clean-merge-af PASS H8-People-uncond, "
           "H2-skip2-uncond+UPIN-intact, FUS1-Case2-mode0-exact-no-lead, "
           "H13-always0+s1/f1-latency, H20D-timing\n");
}

/* ------------------------------------------------------------------ */
/* 04.80.00 h20-pressure-guard: closed-loop silicon DDR-pressure      */
/* pacing on H20 frames, pure-stock relief frames & 64-byte H20D.    */
/* ------------------------------------------------------------------ */
static void np2k_0480_setup(z8p_control_t *c, uint64_t cv0)
{
    uint8_t *fc = g_np2k_ctx2;
    uint8_t *a = g_np2k_arena;

    memset(z8p_test_control, 0, 16384u);
    memset(z8p_test_dma, 0, sizeof(z8p_test_dma));
    b2_setup();
    np2k_setup_v2();
    c->cntfrq = 24000000ull;           /* real-Z8 24 MHz CNTPCT */
    c->r16.lv_on = 1u;
    z8p_test_cv = cv0;
    z8p_np2k_reset(c);
    c->np2k_dual.mode_2c94 = 2u;
    c->np2k_dual.h1_last_ctx = Z8P_NP2K_CTX_STATE_VA;
    np2k_put64(g_np2k_ctx + 0x000u, 0x0E19421800ull);
    put32le(a + 0x1000u + 0x2C94u, 2u);
    np2k_put64(fc + 0x10u, NP2K_ARENA_VA_T + 0xE00u);
    put32le(a + 0xE04u, 0x20Du);
    put32le(g_np2k_frame + 0x218u, 1u);
    put32le(g_np2k_frame + 0x21Cu, 1u);
    put32le(g_np2k_frame + 0x220u, 0u);
    g_np2k_frame[0x224u] = 0u;
    np2k_init_h2_frame(0x703u, 1u, 0u);
    put32le(fc + 0x60u + 0x140u, 1u);  /* native IPU-700 cnt0 = 1 */
}

static void test_rel0480_h20_pressure_guard(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    z8p_np2k_live_t *live;
    uint8_t *fc = g_np2k_ctx2;
    uint8_t fbuf[Z8P_NP2K_FILE_BYTES];
    np2k_tbox_t bb[6];
    const uint32_t ms = 24000u;        /* 24 MHz: 1 ms = 24,000 ticks */
    uint64_t h2_va = Z8P_NP2K_CTX_STATE_VA + 0x29A8ull;
    uint32_t i, before, before_dt, stk_start, exp_dt;

    /* ---- 1. Low DDR pressure (5 ms <= 11 ms): 100% 0x1F ------------ */
    np2k_0480_setup(c, 0x10000000ull);
    live = z8p_np2k_live();
    live->magic = Z8P_NP2K_LIVE_MAGIC;
    live->s1_dt_last = 5u * ms;
    live->s1_dt_cv = z8p_test_cv;
    live->native_case1_cv = z8p_test_cv;
    live->h1_hp_skip_next = 0u;
    live->h1_hp_skips = 0u;
    for (i = 0u; i < 6u; i++) {
        put32le(fc + 0x28u, 0x703u);
        z8p_h1_safe_launch(Z8P_NP2K_CTX_STATE_VA, Z8P_NP2K_FRAME_LO_VA);
        CHECK(np2k_get32(fc + 0x28u) == 0x713u &&
              live->h1_start_was_1f == 1u &&
              live->h1_hp_skip_next == 0u &&
              live->h1_hp_skips == 0u,
              "0480 low-pressure frame %u mask=0x%x skips=%u was1f=%u", i,
              np2k_get32(fc + 0x28u), live->h1_hp_skips,
              (unsigned)live->h1_start_was_1f);
        z8p_test_cv += 2000ull;
        CHECK(z8p_s2_should_skip(Z8P_NP2K_CTX_STATE_VA) == 0u &&
              live->s1_dt_cv == z8p_test_cv &&
              live->s1_stk_last == 0u &&
              live->h1_hp_skips == 0u,
              "0480 low-pressure H13 dt=%u cv=0x%llx", live->s1_dt_last,
              (unsigned long long)live->s1_dt_cv);
    }

    /* ---- 2. High DDR pressure (14 ms > 11 ms) + fresh native: strict
     *         1-on/1-off alternating 0x713 -> 0x703 -> 0x713 -> 0x703 -- */
    np2k_0480_setup(c, 0x20000000ull);
    live = z8p_np2k_live();
    live->magic = Z8P_NP2K_LIVE_MAGIC;
    live->s1_dt_last = 14u * ms;
    live->s1_dt_cv = z8p_test_cv;
    live->native_case1_cv = z8p_test_cv;
    live->h1_hp_skip_next = 0u;
    live->h1_hp_skips = 0u;
    live->s1_dt_min = 0u;
    live->s1_dt_max = 0u;
    live->s1_stk_min = 0u;
    live->s1_stk_max = 0u;
    live->s1_stk_last = 0u;
    for (i = 0u; i < 8u; i++) {
        before = live->h1_hp_skips;
        before_dt = live->s1_dt_last;
        put32le(fc + 0x28u, 0x703u);
        z8p_h1_safe_launch(Z8P_NP2K_CTX_STATE_VA, Z8P_NP2K_FRAME_LO_VA);
        if ((i & 1u) == 0u) {
            CHECK(np2k_get32(fc + 0x28u) == 0x713u &&
                  live->h1_start_was_1f == 1u &&
                  live->h1_hp_skip_next == 1u &&
                  live->h1_hp_skips == before,
                  "0480 high-pressure frame %u launches 0x1F mask=0x%x "
                  "skips=%u/%u", i, np2k_get32(fc + 0x28u),
                  live->h1_hp_skips, before);
            z8p_test_cv += 400000ull; /* ~16.67 ms > 11 ms */
            CHECK(z8p_s2_should_skip(Z8P_NP2K_CTX_STATE_VA) == 0u &&
                  live->s1_dt_cv == z8p_test_cv &&
                  live->s1_dt_last > 11u * ms &&
                  live->native_case1_cv == z8p_test_cv,
                  "0480 high-pressure H13 1F dt=%u s1dtcv=0x%llx",
                  live->s1_dt_last,
                  (unsigned long long)live->s1_dt_cv);
        } else {
            stk_start = live->h1_start_cv_lo;
            CHECK(np2k_get32(fc + 0x28u) == 0x703u &&
                  live->h1_start_was_1f == 0u &&
                  live->h1_hp_skip_next == 0u &&
                  live->h1_hp_skips == before + 1u,
                  "0480 high-pressure frame %u relief 0x703 skips=%u/%u",
                  i, live->h1_hp_skips, before);
            z8p_test_cv += 100000ull; /* ~4.17 ms pure-stock Stage-1 */
            exp_dt = (uint32_t)z8p_test_cv - stk_start;
            CHECK(z8p_s2_should_skip(Z8P_NP2K_CTX_STATE_VA) == 0u &&
                  live->s1_dt_last == before_dt &&
                  live->s1_stk_last == exp_dt &&
                  live->s1_stk_min > 0u &&
                  live->s1_stk_max >= live->s1_stk_min &&
                  live->s1_stk_last <= live->s1_stk_max,
                  "0480 high-pressure relief stk=%u/%u/%u dt_last=%u/%u",
                  live->s1_stk_min, live->s1_stk_max, live->s1_stk_last,
                  live->s1_dt_last, before_dt);
        }
    }
    CHECK(live->h1_hp_skips == 4u &&
          live->s1_stk_min == 99999u &&
          live->s1_stk_max == 99999u &&
          live->s1_stk_last == 99999u &&
          live->s1_dt_last > 11u * ms,
          "0480 alternating totals skips=%u stk=%u/%u/%u dt_last=%u",
          live->h1_hp_skips, live->s1_stk_min, live->s1_stk_max,
          live->s1_stk_last, live->s1_dt_last);

    /* H2 0x1F completion must NOT update f1_dt on a pure-stock relief frame. */
    np2k_0480_setup(c, 0x30000000ull);
    live = z8p_np2k_live();
    live->magic = Z8P_NP2K_LIVE_MAGIC;
    live->s1_dt_last = 14u * ms;
    live->s1_dt_cv = z8p_test_cv;
    live->native_case1_cv = z8p_test_cv;
    live->h1_hp_skip_next = 1u;
    live->h1_hp_skips = 0u;
    live->f1_dt_min = 0x1234u;
    live->f1_dt_max = 0x1234u;
    live->f1_dt_last = 0x1234u;
    put32le(fc + 0x28u, 0x703u);
    z8p_h1_safe_launch(Z8P_NP2K_CTX_STATE_VA, Z8P_NP2K_FRAME_LO_VA);
    CHECK(np2k_get32(fc + 0x28u) == 0x703u &&
          live->h1_start_was_1f == 0u && live->h1_hp_skips == 1u,
          "0480 relief H1 mask=0x%x was1f=%u skips=%u",
          np2k_get32(fc + 0x28u), (unsigned)live->h1_start_was_1f,
          live->h1_hp_skips);
    z8p_test_cv += 5000ull;
    memset(bb, 0, sizeof(bb));
    bb[0].x = 200u; bb[0].y = 100u; bb[0].w = 10u; bb[0].h = 8u;
    bb[0].score = 500u; bb[0].cls = 0u;
    np2k_init_h2_frame(0x703u, 1u, 0u);
    np2k_h2_boxes_arg(bb, 1u, h2_va);
    CHECK(live->f1_dt_min == 0x1234u && live->f1_dt_max == 0x1234u &&
          live->f1_dt_last == 0x1234u && live->h1_start_was_1f == 0u,
          "0480 H2 skips f1_dt on pure-stock relief frame f1=%u/%u/%u",
          live->f1_dt_min, live->f1_dt_max, live->f1_dt_last);

    /* ---- 3. Behind-tree occlusion during high pressure: ZERO skips -- */
    np2k_0480_setup(c, 0x40000000ull);
    live = z8p_np2k_live();
    live->magic = Z8P_NP2K_LIVE_MAGIC;
    live->h1_hp_skips = 0u;
    for (i = 0u; i < 4u; i++) {
        live->s1_dt_last = 14u * ms;
        live->s1_dt_cv = z8p_test_cv;
        live->native_case1_cv = 0ull;          /* native missed behind tree */
        live->h1_hp_skip_next = 1u;            /* armed, must NOT skip */
        put32le(fc + 0x28u, 0x703u);
        z8p_h1_safe_launch(Z8P_NP2K_CTX_STATE_VA, Z8P_NP2K_FRAME_LO_VA);
        CHECK(np2k_get32(fc + 0x28u) == 0x713u &&
              live->h1_hp_skips == 0u &&
              live->h1_hp_skip_next == 0u &&
              live->h1_start_was_1f == 1u,
              "0480 occlusion native=0 frame %u mask=0x%x skips=%u",
              i, np2k_get32(fc + 0x28u), live->h1_hp_skips);
        z8p_test_cv += 1000ull;
    }
    /* Stale native_case1_cv (> 60 ms old) during high pressure. */
    live->s1_dt_last = 14u * ms;
    live->s1_dt_cv = z8p_test_cv;
    live->native_case1_cv = z8p_test_cv - (60u * ms + 1u);
    live->h1_hp_skip_next = 1u;
    put32le(fc + 0x28u, 0x703u);
    z8p_h1_safe_launch(Z8P_NP2K_CTX_STATE_VA, Z8P_NP2K_FRAME_LO_VA);
    CHECK(np2k_get32(fc + 0x28u) == 0x713u &&
          live->h1_hp_skips == 0u &&
          live->h1_hp_skip_next == 0u &&
          live->h1_start_was_1f == 1u,
          "0480 occlusion stale-native(>60ms) mask=0x%x skips=%u",
          np2k_get32(fc + 0x28u), live->h1_hp_skips);

    /* ---- 4. Stale pressure (> 200 ms old / never sampled): no skip -- */
    np2k_0480_setup(c, 0x50000000ull);
    live = z8p_np2k_live();
    live->magic = Z8P_NP2K_LIVE_MAGIC;
    live->h1_hp_skips = 0u;
    live->s1_dt_last = 14u * ms;
    live->s1_dt_cv = z8p_test_cv - (200u * ms + 1u);
    live->native_case1_cv = z8p_test_cv;
    live->h1_hp_skip_next = 1u;
    put32le(fc + 0x28u, 0x703u);
    z8p_h1_safe_launch(Z8P_NP2K_CTX_STATE_VA, Z8P_NP2K_FRAME_LO_VA);
    CHECK(np2k_get32(fc + 0x28u) == 0x713u &&
          live->h1_hp_skips == 0u &&
          live->h1_hp_skip_next == 0u &&
          live->h1_start_was_1f == 1u,
          "0480 stale-pressure(>200ms) mask=0x%x skips=%u",
          np2k_get32(fc + 0x28u), live->h1_hp_skips);
    z8p_test_cv += 1000ull;
    live->s1_dt_last = 14u * ms;
    live->s1_dt_cv = 0ull;
    live->native_case1_cv = z8p_test_cv;
    live->h1_hp_skip_next = 1u;
    put32le(fc + 0x28u, 0x703u);
    z8p_h1_safe_launch(Z8P_NP2K_CTX_STATE_VA, Z8P_NP2K_FRAME_LO_VA);
    CHECK(np2k_get32(fc + 0x28u) == 0x713u &&
          live->h1_hp_skips == 0u &&
          live->h1_hp_skip_next == 0u &&
          live->h1_start_was_1f == 1u,
          "0480 pressure-never-sampled mask=0x%x skips=%u",
          np2k_get32(fc + 0x28u), live->h1_hp_skips);

    /* ---- 5. Auto-recovery at s1_dt_last <= 11 ms: 100% 0x1F -------- */
    np2k_0480_setup(c, 0x60000000ull);
    live = z8p_np2k_live();
    live->magic = Z8P_NP2K_LIVE_MAGIC;
    live->h1_hp_skips = 0u;
    live->s1_dt_last = 11u * ms;           /* exactly threshold: NOT > */
    live->s1_dt_cv = z8p_test_cv;
    live->native_case1_cv = z8p_test_cv;
    live->h1_hp_skip_next = 1u;            /* armed from prior high-pressure */
    put32le(fc + 0x28u, 0x703u);
    z8p_h1_safe_launch(Z8P_NP2K_CTX_STATE_VA, Z8P_NP2K_FRAME_LO_VA);
    CHECK(np2k_get32(fc + 0x28u) == 0x713u &&
          live->h1_hp_skips == 0u &&
          live->h1_hp_skip_next == 0u &&
          live->h1_start_was_1f == 1u,
          "0480 auto-recovery at 11ms threshold mask=0x%x skips=%u",
          np2k_get32(fc + 0x28u), live->h1_hp_skips);
    for (i = 0u; i < 4u; i++) {
        put32le(fc + 0x28u, 0x703u);
        z8p_h1_safe_launch(Z8P_NP2K_CTX_STATE_VA, Z8P_NP2K_FRAME_LO_VA);
        CHECK(np2k_get32(fc + 0x28u) == 0x713u &&
              live->h1_hp_skips == 0u &&
              live->h1_hp_skip_next == 0u &&
              live->h1_start_was_1f == 1u,
              "0480 auto-recovery frame %u mask=0x%x skips=%u", i,
              np2k_get32(fc + 0x28u), live->h1_hp_skips);
        z8p_test_cv += 5u * ms;
        CHECK(z8p_s2_should_skip(Z8P_NP2K_CTX_STATE_VA) == 0u &&
              live->s1_dt_last <= 11u * ms &&
              live->s1_dt_cv == z8p_test_cv,
              "0480 auto-recovery H13 dt=%u cv=0x%llx",
              live->s1_dt_last, (unsigned long long)live->s1_dt_cv);
    }

    /* ---- 6. H20D serializes h1_hp_skips + s1_stk_* at [184..199] --- */
    np2k_0480_setup(c, 0x70000000ull);
    live = z8p_np2k_live();
    live->magic = Z8P_NP2K_LIVE_MAGIC;
    live->h1_mask_or = 0x713u;
    live->h1_d2_on_hits = 19u;
    live->h1_d2_mask80_hits = 7u;
    live->s1_dt_min = 0x101u;
    live->s1_dt_max = 0x202u;
    live->s1_dt_last = 0x303u;
    live->f1_dt_min = 0x404u;
    live->f1_dt_max = 0x505u;
    live->f1_dt_last = 0x606u;
    live->h1_hp_skips = 0x707u;
    live->s1_stk_min = 0x808u;
    live->s1_stk_max = 0x909u;
    live->s1_stk_last = 0xA0Au;
    live->up_d0_relays = 0x1234ABCDu;
    for (i = 0u; i < 208u; i++) {
        live->sp74_buf2[i] = (uint8_t)(i ^ 0x3Cu);
    }
    memset(g_np2k_d, 0, sizeof(g_np2k_d));
    put32le(g_np2k_d + 0x244u, 0xD2440044u);
    put32le(g_np2k_d + 0x24Cu, 0xD24C004Cull);
    memset(fbuf, 0xA5, sizeof(fbuf));
    memset(z8p_test_dma + Z8P_NP2K_STATE_OFF, 0, Z8P_NP2K_STATE_BYTES);
    CHECK(z8p_np2k_build(fbuf, z8p_test_dma + Z8P_NP2K_STATE_OFF) ==
          Z8P_NP2K_FILE_BYTES, "0480 H20D build");
    {
        const uint32_t b2o = 0x460u + 0x30u;
        CHECK(np2k_get32(fbuf + b2o + 144u) == Z8P_NP2K_H20D_MAGIC &&
              np2k_get32(fbuf + b2o + 148u) == 0x713u &&
              np2k_get32(fbuf + b2o + 152u) == 19u &&
              np2k_get32(fbuf + b2o + 156u) == 7u &&
              np2k_get32(fbuf + b2o + 160u) == 0x101u &&
              np2k_get32(fbuf + b2o + 164u) == 0x202u &&
              np2k_get32(fbuf + b2o + 168u) == 0x303u &&
              np2k_get32(fbuf + b2o + 172u) == 0x404u &&
              np2k_get32(fbuf + b2o + 176u) == 0x505u &&
              np2k_get32(fbuf + b2o + 180u) == 0x606u &&
              np2k_get32(fbuf + b2o + 184u) == 0x707u &&
              np2k_get32(fbuf + b2o + 188u) == 0x808u &&
              np2k_get32(fbuf + b2o + 192u) == 0x909u &&
              np2k_get32(fbuf + b2o + 196u) == 0xA0Au &&
              np2k_get32(fbuf + b2o + 200u) == 0x1234ABCDu &&
              np2k_get32(fbuf + b2o + 204u) == 0xD24C004Cull,
              "0480/0481 H20D pressure fields [184..199] + d0_relays + D[2]+0x4C");
        CHECK(memcmp(fbuf + b2o, live->sp74_buf2, 144u) == 0 &&
              np2k_get32(fbuf + 0x7FCu) == z8p_crc32(fbuf, 0x7FCu),
              "0480 H20D preserves buf2[0..143] + CRC32");
    }

    printf("R0480 h20-pressure-guard PASS low-100%%-1F, "
           "high-1on1off-0x713/0x703, occlusion-zero-skip, "
           "stale-pressure-no-skip, auto-recovery, H20D-pressure-fields\n");
}

/* ------------------------------------------------------------------ */
/* 05.29 anti-false-positive regressions.                              */
/* ------------------------------------------------------------------ */
static z8p_np2k_live_t *np2k_0529_setup(z8p_control_t *c)
{
    z8p_np2k_live_t *live;

    memset(z8p_test_control, 0, 16384u);
    memset(z8p_test_dma, 0, sizeof(z8p_test_dma));
    b2_setup();
    np2k_setup_v2();
    c->cntfrq = 62500000ull;
    c->r16.lv_on = 1u;
    z8p_test_cv = 3000000000ull;
    z8p_np2k_reset(c);
    c->np2k_dual.mode_2c94 = 2u;
    c->np2k_dual.h1_last_ctx = Z8P_NP2K_CTX_STATE_VA;
    live = z8p_np2k_live();
    live->magic = Z8P_NP2K_LIVE_MAGIC;
    return live;
}

static void np2k_0529_warm_lock(z8p_np2k_live_t *live, uint32_t x, uint32_t y)
{
    live->up_native_seen_cv = z8p_test_cv;
    live->up_lock_valid = 1u;
    live->up_lock_x = (uint16_t)x;
    live->up_lock_y = (uint16_t)y;
    live->up_lock_cv = z8p_test_cv;
}

static void test_rel0529_anti_fp(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    z8p_np2k_live_t *live;
    uint8_t *bkt = g_np2k_ctx2 + 0x60u;
    uint64_t h2_va = Z8P_NP2K_CTX_STATE_VA + 0x29A8ull;
    np2k_tbox_t bb[3];
    uint8_t before[0x110];
    uint8_t *r, *rec;
    uint32_t i, warm;

    /* 1. Case 2 empty-scene noise (263 / 444), cold and warm: no writes. */
    for (warm = 0u; warm < 2u; warm++) {
        for (i = 0u; i < 2u; i++) {
            live = np2k_0529_setup(c);
            if (warm != 0u) {
                live->saved_ppl_valid = 1u;
                live->saved_ppl_cv = z8p_test_cv;
                live->saved_ppl_cx = (uint16_t)z8p_np2k_map_x(192u);
                live->saved_ppl_cy = (uint16_t)z8p_np2k_map_y(128u);
            }
            memset(bb, 0, sizeof(bb));
            bb[0].x = 192u; bb[0].y = 128u; bb[0].w = 10u; bb[0].h = 8u;
            bb[0].score = (i == 0u) ? 263u : 444u; bb[0].cls = 0u;
            np2k_h2_boxes(bb, 1u);
            r = np2k_new_result(0x100000u, 0u, 1u);
            put32le(r + 0x10u + 0x14u, 6u);
            memcpy(before, r, sizeof(before));
            CHECK(z8p_np2k_people_fuse(c, r) == 0 &&
                  memcmp(before, r, sizeof(before)) == 0,
                  "0529 Case2 noise sc=%u warm=%u fabricates nothing",
                  bb[0].score, warm);
        }
    }

    /* 2a. Tier 2 (head + nose, no eye): Case 1 Face record untouched. */
    memset(bb, 0, sizeof(bb));
    bb[0].x = 200u; bb[0].y = 100u; bb[0].w = 24u; bb[0].h = 24u;
    bb[0].score = 400u; bb[0].cls = 3u;
    bb[1].x = 200u; bb[1].y = 100u; bb[1].w = 8u; bb[1].h = 8u;
    bb[1].score = 350u; bb[1].cls = 1u;
    (void)np2k_0529_setup(c);
    np2k_h2_boxes(bb, 2u);
    r = np2k_new_result(0x100000u, 2u, 2u);
    rec = r + 0x10u;
    np2k_people_rec(r, 900u);
    np2k_part(rec, 0u, (uint32_t)z8p_np2k_map_x(200u),
              (uint32_t)z8p_np2k_map_y(100u), 600u, 600u, 900u, 0u);
    memcpy(before, r, sizeof(before));
    CHECK(z8p_np2k_people_fuse(c, r) == 0 &&
          memcmp(before, r, sizeof(before)) == 0,
          "0529 Tier2 Case1 never writes P4");

    /* 2b. Tier 2 through the Case 2 warm bridge: P4 stays inactive. */
    live = np2k_0529_setup(c);
    live->saved_ppl_valid = 1u;
    live->saved_ppl_cv = z8p_test_cv;
    live->saved_ppl_cx = (uint16_t)z8p_np2k_map_x(200u);
    live->saved_ppl_cy = (uint16_t)z8p_np2k_map_y(100u);
    np2k_h2_boxes(bb, 2u);
    r = np2k_new_result(0x100000u, 0u, 3u);
    rec = r + 0x10u;
    put32le(rec + 0x14u, 6u);
    CHECK(z8p_np2k_people_fuse(c, r) == 1 &&
          np2k_get16(rec + 0x7Eu) == 1u && np2k_get16(rec + 0x74u) == 0u &&
          np2k_get16(rec + 0x2Eu) == 0u,
          "0529 Tier2 Case2 P0 only, P4 flag=%u", np2k_get16(rec + 0x7Eu));

    /* 2c. Tier 2 in UPIN State 0: never Buckets 4/5. */
    live = np2k_0529_setup(c);
    np2k_0529_warm_lock(live, 200u, 100u);
    np2k_init_h2_frame(0x713u, 1u, 1u);
    put32le(bkt + 0x00u, 1000u);
    put32le(bkt + 0x04u, 500u);
    put32le(bkt + 0x08u, 120u);
    put32le(bkt + 0x140u, 1u);
    np2k_h2_boxes_arg(bb, 2u, h2_va);
    CHECK(np2k_get32(bkt + 4u * 0x148u + 0x140u) == 0u &&
          np2k_get32(bkt + 5u * 0x148u + 0x140u) == 0u,
          "0529 Tier2 State0 never writes eye buckets");

    /* 3. Downstream Tier 2b (nose + shoulder) obeys the record ROI. */
    for (i = 0u; i < 2u; i++) {
        uint32_t x = (i == 0u) ? 20u : 192u;
        uint32_t y = (i == 0u) ? 40u : 128u;
        int got;
        (void)np2k_0529_setup(c);
        memset(bb, 0, sizeof(bb));
        bb[0].x = (uint16_t)x; bb[0].y = (uint16_t)y;
        bb[0].w = 8u; bb[0].h = 8u; bb[0].score = 400u; bb[0].cls = 1u;
        bb[1].x = (uint16_t)x; bb[1].y = (uint16_t)(y + 22u);
        bb[1].w = 24u; bb[1].h = 24u; bb[1].score = 400u; bb[1].cls = 7u;
        np2k_h2_boxes(bb, 2u);
        r = np2k_new_result(0x100000u, 2u, 4u);
        rec = r + 0x10u;
        np2k_people_rec(r, 900u);
        np2k_part(rec, 1u, 4128u, 2752u, 800u, 1200u, 800u, 0u);
        got = z8p_np2k_people_fuse(c, r);
        CHECK(got == (int)i && np2k_get16(rec + 0x74u) == 0u &&
              (np2k_get16(rec + 0x28u) != 0u) == (i != 0u),
              "0529 Tier2b ROI case=%u ret=%d", i, got);
        if (i != 0u) {
            /* P0 w/h must be sensor-scaled, not raw 384x256 units. */
            CHECK(np2k_get16(rec + 0x28u) >= 180u &&
                  np2k_get16(rec + 0x2Au) >= 180u,
                  "0529 Tier2b head size %ux%u",
                  np2k_get16(rec + 0x28u), np2k_get16(rec + 0x2Au));
        }
    }

    /* 4. Warm behind-tree rescue near the lock; distant clutter rejected. */
    for (i = 0u; i < 2u; i++) {
        uint32_t x = (i == 0u) ? 300u : 104u; /* 200 px / 4 px from lock */
        live = np2k_0529_setup(c);
        np2k_0529_warm_lock(live, 100u, 100u);
        memset(bb, 0, sizeof(bb));
        bb[0].x = (uint16_t)x; bb[0].y = 100u; bb[0].w = 9u; bb[0].h = 9u;
        bb[0].score = 350u; bb[0].cls = 0u;
        bb[1].x = (uint16_t)x; bb[1].y = 140u; bb[1].w = 20u; bb[1].h = 20u;
        bb[1].score = 300u; bb[1].cls = 7u;
        np2k_init_h2_frame(0x713u, 1u, 0u);
        np2k_h2_boxes_arg(bb, 2u, h2_va);
        CHECK(live->upin.up_inject_total == i &&
              np2k_get32(bkt + 2u * 0x148u + 0x140u) == i,
              "0529 behind-tree x=%u inj=%u", x, live->upin.up_inject_total);
    }

    /* 5. Cold-start thresholds and 2-frame confirm; never turns warm. */
    {
        static const struct {
            uint16_t s0, c0, s1, c1, y1, frames, inj;
        } k[10] = {
            {444u, 0u, 450u, 3u, 100u, 3u, 0u}, /* eye < 450            */
            {450u, 0u, 290u, 3u, 100u, 3u, 0u}, /* head < 300           */
            {450u, 0u, 310u, 7u, 140u, 3u, 0u}, /* shoulder < 320       */
            {450u, 0u, 300u, 3u, 100u, 2u, 1u}, /* eye + head accept    */
            {450u, 0u, 320u, 7u, 140u, 2u, 1u}, /* eye + shoulder       */
            {430u, 3u, 400u, 1u, 104u, 3u, 0u}, /* T2 head < 440        */
            {440u, 3u, 310u, 1u, 104u, 3u, 0u}, /* T2 nose < 320        */
            {440u, 3u, 600u, 7u, 140u, 3u, 0u}, /* T2 face cue only     */
            {440u, 3u, 320u, 1u, 104u, 2u, 1u}, /* T2 accept, head only */
            {450u, 0u, 300u, 3u, 100u, 1u, 0u}, /* single frame         */
        };
        for (i = 0u; i < 10u; i++) {
            uint32_t f;
            live = np2k_0529_setup(c);
            memset(bb, 0, sizeof(bb));
            bb[0].x = 200u; bb[0].y = 100u;
            bb[0].w = (k[i].c0 == 3u) ? 32u : 8u; bb[0].h = bb[0].w;
            bb[0].score = k[i].s0; bb[0].cls = k[i].c0;
            bb[1].x = 200u; bb[1].y = k[i].y1; bb[1].w = 24u; bb[1].h = 24u;
            bb[1].score = k[i].s1; bb[1].cls = k[i].c1;
            for (f = 0u; f < k[i].frames; f++) {
                z8p_test_cv += 1050000ull;
                np2k_init_h2_frame(0x713u, 1u, 0u);
                np2k_h2_boxes_arg(bb, 2u, h2_va);
            }
            CHECK(live->upin.up_inject_total == k[i].inj &&
                  np2k_get32(bkt + 2u * 0x148u + 0x140u) == k[i].inj &&
                  live->up_native_seen_cv == 0ull,
                  "0529 cold case=%u inj=%u streak=%u", i,
                  live->upin.up_inject_total, live->up_cold_streak);
            if (k[i].c0 == 3u) {
                CHECK(np2k_get32(bkt + 4u * 0x148u + 0x140u) == 0u &&
                      np2k_get32(bkt + 5u * 0x148u + 0x140u) == 0u,
                      "0529 cold Tier2 case=%u wrote an eye", i);
            }
        }
    }

    /* 5b. Behind a pillar for > 1.5 s: warm tracking continues, then expires
     * once injections stop. */
    {
        uint32_t f, tot;
        uint64_t t0, last;
        live = np2k_0529_setup(c);
        memset(bb, 0, sizeof(bb));
        bb[0].x = 200u; bb[0].y = 100u; bb[0].w = 32u; bb[0].h = 32u;
        bb[0].score = 350u; bb[0].cls = 3u;
        bb[1].x = 200u; bb[1].y = 100u; bb[1].w = 8u; bb[1].h = 8u;
        bb[1].score = 280u; bb[1].cls = 1u;
        np2k_init_h2_frame(0x713u, 1u, 0u);
        put32le(bkt + 0x00u, 1000u);   /* native IPU-700 face at (200,100)*5 */
        put32le(bkt + 0x04u, 500u);
        put32le(bkt + 0x08u, 120u);
        put32le(bkt + 0x140u, 1u);
        np2k_h2_boxes_arg(bb, 2u, h2_va);
        t0 = z8p_test_cv;
        CHECK(live->up_native_seen_cv == t0 && live->up_lock_valid == 1u,
              "0529 pillar native lock=%u", live->up_lock_valid);
        for (f = 0u; f < 8u; f++) {    /* 8 x 300 ms @ 62.5 MHz */
            tot = live->upin.up_inject_total;
            z8p_test_cv += 18750000ull;
            np2k_init_h2_frame(0x713u, 1u, 0u);
            np2k_h2_boxes_arg(bb, 2u, h2_va);
            CHECK(live->upin.up_inject_total == tot + 1u &&
                  live->up_native_seen_cv == z8p_test_cv &&
                  np2k_get32(bkt + 2u * 0x148u + 0x140u) == 1u,
                  "0529 pillar warm frame=%u inj=%u", f,
                  live->upin.up_inject_total);
        }
        last = live->up_native_seen_cv;
        tot = live->upin.up_inject_total;
        CHECK(last - t0 > 125000000ull, "0529 pillar held past 2000 ms");
        z8p_test_cv += 100000000ull;   /* 1.6 s with no detections */
        for (f = 0u; f < 3u; f++) {
            np2k_init_h2_frame(0x713u, 1u, 0u);
            np2k_h2_boxes_arg(bb, 2u, h2_va);
            z8p_test_cv += 1050000ull;
        }
        CHECK(live->upin.up_inject_total == tot &&
              live->up_native_seen_cv == last &&
              np2k_get32(bkt + 2u * 0x148u + 0x140u) == 0u,
              "0529 pillar expired to cold inj=%u", live->upin.up_inject_total);
    }

    /* 6. C30 60 Hz overlap: H1(B) runs before H2(A) returns. */
    {
        uint64_t ctx_a = Z8P_NP2K_CTX_STATE_VA;
        uint64_t ctx_b = Z8P_NP2K_CTX_STATE_VA + 0x100ull;
        z8p_np2k_ipu_probe_t *ip;
        live = np2k_0529_setup(c);
        z8p_h1_safe_launch(ctx_a, Z8P_NP2K_FRAME_LO_VA);
        z8p_h1_safe_launch(ctx_b, Z8P_NP2K_FRAME_LO_VA);
        c->np2k_dual.mode_2c94 = 2u;
        g_np2k_ctx[Z8P_NP2K_IS_NP2K_1F_OFF] = 1u;
        ip = z8p_np2k_ipu_probe();
        np2k_0529_warm_lock(live, 200u, 100u);
        np2k_init_h2_frame(0x713u, 1u, 0u);
        memset(bb, 0, sizeof(bb));
        bb[0].x = 200u; bb[0].y = 100u; bb[0].w = 8u; bb[0].h = 8u;
        bb[0].score = 520u; bb[0].cls = 0u;
        bb[1].x = 200u; bb[1].y = 100u; bb[1].w = 32u; bb[1].h = 32u;
        bb[1].score = 450u; bb[1].cls = 3u;
        np2k_h2_boxes_arg(bb, 2u, h2_va);
        CHECK(c->np2k_dual.h1_last_ctx == ctx_b &&
              g_np2k_ctx2[0x2732u] == 1u && ip->h2_np2k_skip == 1u &&
              live->upin.up_inject_total == 1u &&
              np2k_get32(bkt + 2u * 0x148u + 0x140u) == 1u,
              "0529 C30 overlap skip2=%u skip=%u inj=%u",
              g_np2k_ctx2[0x2732u], ip->h2_np2k_skip,
              live->upin.up_inject_total);
    }

    /* 7. 05.29 eye-lock stickiness restore (warm thresholds). */
    {
        int got;
        /* (a) warm Tier 1 eye 260 + shoulder/elbow 225 (dist 100): upstream
         * Bucket 4 and downstream P4 both lock. */
        for (i = 0u; i < 2u; i++) {
            uint32_t pcls = (i == 0u) ? 7u : 8u;
            live = np2k_0529_setup(c);
            np2k_0529_warm_lock(live, 200u, 100u);
            memset(bb, 0, sizeof(bb));
            bb[0].x = 200u; bb[0].y = 100u; bb[0].w = 8u; bb[0].h = 8u;
            bb[0].score = 260u; bb[0].cls = 0u;
            bb[1].x = 200u; bb[1].y = 200u; bb[1].w = 24u; bb[1].h = 24u;
            bb[1].score = 225u; bb[1].cls = (uint16_t)pcls;
            np2k_init_h2_frame(0x713u, 1u, 1u);
            put32le(bkt + 0x00u, 1000u);
            put32le(bkt + 0x04u, 500u);
            put32le(bkt + 0x08u, 120u);
            put32le(bkt + 0x140u, 1u);
            np2k_h2_boxes_arg(bb, 2u, h2_va);
            CHECK(np2k_get32(bkt + 4u * 0x148u + 0x140u) == 1u,
                  "0529 warm T1 260+225 pcls=%u upstream B4=%u", pcls,
                  np2k_get32(bkt + 4u * 0x148u + 0x140u));
            (void)np2k_0529_setup(c);
            np2k_h2_boxes(bb, 2u);
            r = np2k_new_result(0x100000u, 2u, 20u + i);
            rec = r + 0x10u;
            np2k_people_rec(r, 900u);
            np2k_part(rec, 0u, (uint32_t)z8p_np2k_map_x(200u),
                      (uint32_t)z8p_np2k_map_y(100u), 600u, 600u, 900u, 0u);
            got = z8p_np2k_people_fuse(c, r);
            CHECK(got == 1 && np2k_get16(rec + 0x74u) == z8p_np2k_map_x(200u),
                  "0529 warm T1 260+225 pcls=%u downstream P4=%u ret=%d", pcls,
                  np2k_get16(rec + 0x74u), got);
        }

        /* (b) State 0 Face-confirmed Tier 1b single eye (290) promotes into
         * Bucket 4; Tier 2 head+nose still writes zero eye buckets. */
        for (i = 0u; i < 2u; i++) {
            live = np2k_0529_setup(c);
            np2k_0529_warm_lock(live, 200u, 100u);
            memset(bb, 0, sizeof(bb));
            if (i == 0u) {
                bb[0].x = 200u; bb[0].y = 100u; bb[0].w = 8u; bb[0].h = 8u;
                bb[0].score = 290u; bb[0].cls = 0u;
            } else {
                bb[0].x = 200u; bb[0].y = 100u; bb[0].w = 24u; bb[0].h = 24u;
                bb[0].score = 300u; bb[0].cls = 3u;
                bb[1].x = 200u; bb[1].y = 100u; bb[1].w = 8u; bb[1].h = 8u;
                bb[1].score = 240u; bb[1].cls = 1u;
            }
            np2k_init_h2_frame(0x713u, 1u, 1u);
            put32le(bkt + 0x00u, 1000u);
            put32le(bkt + 0x04u, 500u);
            put32le(bkt + 0x08u, 120u);
            put32le(bkt + 0x140u, 1u);
            np2k_h2_boxes_arg(bb, (i == 0u) ? 1u : 2u, h2_va);
            CHECK(np2k_get32(bkt + 4u * 0x148u + 0x140u) == ((i == 0u) ? 1u : 0u) &&
                  np2k_get32(bkt + 5u * 0x148u + 0x140u) == 0u,
                  "0529 State0 case=%u B4=%u B5=%u", i,
                  np2k_get32(bkt + 4u * 0x148u + 0x140u),
                  np2k_get32(bkt + 5u * 0x148u + 0x140u));
        }

        /* (c) Case 2 warm bridge holds at frame 45 / 800 ms; cold noise and
         * expired bridges are rejected. */
        for (i = 0u; i < 4u; i++) {
            live = np2k_0529_setup(c);
            if (i != 1u) {
                live->saved_ppl_valid = 1u;
                live->saved_ppl_cv = z8p_test_cv;
                live->saved_ppl_cx = (uint16_t)z8p_np2k_map_x(192u);
                live->saved_ppl_cy = (uint16_t)z8p_np2k_map_y(128u);
                live->saved_ppl_bridge_run = (i == 2u) ? 60u : 45u;
            }
            z8p_test_cv += (i == 3u) ? 68750000ull : 50000000ull;
            memset(bb, 0, sizeof(bb));
            bb[0].x = 192u; bb[0].y = 128u; bb[0].w = 10u; bb[0].h = 8u;
            bb[0].score = 260u; bb[0].cls = 0u;
            bb[1].x = 192u; bb[1].y = 150u; bb[1].w = 24u; bb[1].h = 24u;
            bb[1].score = 225u; bb[1].cls = 7u;
            np2k_h2_boxes(bb, 2u);
            r = np2k_new_result(0x100000u, 0u, 30u + i);
            rec = r + 0x10u;
            put32le(rec + 0x14u, 6u);
            got = z8p_np2k_people_fuse(c, r);
            CHECK(got == ((i == 0u) ? 1 : 0) &&
                  ((i != 0u) || np2k_get16(rec + 0x74u) != 0u),
                  "0529 Case2 bridge case=%u ret=%d", i, got);
        }
    }

    printf("R0529 anti-FP PASS Case2-noise, Tier2-no-eye, Tier2b-ROI, "
           "near-lock-rescue/clutter-reject, cold-2f, pillar-warm>1.5s, C30-ctx-ring\n");
}

/* ------------------------------------------------------------------ */
/* 04.81.00 h20-fast-reacq: exact same-frame d0_0 0x1F relay in Hook   */
/* #13, 350 ms up_lock release, Tier 3 Face unlock + tier scores,     */
/* Tier 4 48 px whip-pan confirm, H20D up_d0_relays at [200..203].    */
/* ------------------------------------------------------------------ */
static void test_rel0481_h20_fast_reacq(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    z8p_np2k_live_t *live;
    uint8_t *fc = g_np2k_ctx2;
    uint8_t *bkt = fc + 0x60u;
    np2k_tbox_t bb[6];
    uint8_t fbuf[Z8P_NP2K_FILE_BYTES];
    uint64_t h2_va = Z8P_NP2K_CTX_STATE_VA + 0x29A8ull;
    const uint32_t ms = 24000u; /* np2k_0480_setup uses 24 MHz CNTPCT */
    uint32_t tot0, d0_0;

    /* ---- 0. Live layout: new fields appended, old offsets intact ---- */
    CHECK(sizeof(z8p_np2k_live_t) <= Z8P_NP2K_LIVE_BYTES &&
          __builtin_offsetof(z8p_np2k_live_t, fuse) == 0x2C4u,
          "0481 NP2K live layout size=%zu fuse=0x%zx",
          sizeof(z8p_np2k_live_t),
          (size_t)__builtin_offsetof(z8p_np2k_live_t, fuse));

    /* ---- 1. Same-frame d0_0 deferral -> Hook #13 exact relay ------ */
    np2k_0480_setup(c, 0x80000000ull);
    live = z8p_np2k_live();
    live->magic = Z8P_NP2K_LIVE_MAGIC;
    memset(bb, 0, sizeof(bb));
    bb[0].x = 200u; bb[0].y = 100u; bb[0].w = 24u; bb[0].h = 24u;
    bb[0].score = 520u; bb[0].cls = 3u;
    bb[1].x = 200u; bb[1].y = 96u;  bb[1].w = 8u;  bb[1].h = 8u;
    bb[1].score = 380u; bb[1].cls = 0u;
    z8p_test_cv += 1050000ull;
    live->up_native_seen_cv = z8p_test_cv;
    np2k_init_h2_frame(0x713u, 0u, 0u); /* Stage 1 still pending */
    np2k_h2_boxes_arg(bb, 2u, h2_va);
    CHECK(live->up_pend_fctx == Z8P_NP2K_CTX_STATE_VA &&
          live->up_pend_n == 2u &&
          live->up_d0_relays == 0u &&
          live->upin.up_inject_total == 0u &&
          ((live->upin.up_skip_pack >> 8) & 0xFFu) == 1u &&
          np2k_get32(bkt + 0u * 0x148u + 0x140u) == 0u &&
          np2k_get32(bkt + 2u * 0x148u + 0x140u) == 0u,
          "0481 H2 d0_0 defers exact frame ctx=0x%llx n=%u inj=%u",
          (unsigned long long)live->up_pend_fctx, live->up_pend_n,
          live->upin.up_inject_total);
    fc[0x26D0u] = 1u;                    /* Stage 1 finished empty */
    CHECK(z8p_s2_should_skip(Z8P_NP2K_CTX_STATE_VA) == 0u &&
          live->up_pend_fctx == 0ull && live->up_pend_n == 0u &&
          live->up_d0_relays == 1u &&
          live->upin.up_inject_total == 1u &&
          np2k_get32(bkt + 0u * 0x148u + 0x140u) == 1u &&
          np2k_get32(bkt + 1u * 0x148u + 0x140u) == 1u &&
          np2k_get32(bkt + 2u * 0x148u + 0x140u) == 1u,
          "0481 H13 same-frame relay e0=%u e1=%u e2=%u relays=%u tot=%u",
          np2k_get32(bkt + 0u * 0x148u + 0x140u),
          np2k_get32(bkt + 1u * 0x148u + 0x140u),
          np2k_get32(bkt + 2u * 0x148u + 0x140u),
          live->up_d0_relays, live->upin.up_inject_total);

    /* ---- 2. Same-frame yield when Stage 1 found Face/Head ---------- */
    np2k_0480_setup(c, 0x90000000ull);
    live = z8p_np2k_live();
    live->magic = Z8P_NP2K_LIVE_MAGIC;
    z8p_test_cv += 1050000ull;
    live->up_native_seen_cv = z8p_test_cv;
    np2k_init_h2_frame(0x713u, 0u, 0u);
    np2k_h2_boxes_arg(bb, 2u, h2_va);
    CHECK(live->up_pend_fctx == Z8P_NP2K_CTX_STATE_VA &&
          live->up_pend_n == 2u &&
          live->upin.up_inject_total == 0u,
          "0481 H2 d0_0 defer before yield setup");
    fc[0x26D0u] = 1u;
    put32le(bkt + 0u * 0x148u + 0x140u, 1u); /* Stage 1 found the face */
    tot0 = live->upin.up_inject_total;
    d0_0 = live->up_d0_relays;
    CHECK(z8p_s2_should_skip(Z8P_NP2K_CTX_STATE_VA) == 0u &&
          live->up_pend_fctx == 0ull && live->up_pend_n == 0u &&
          live->up_d0_relays == d0_0 &&
          live->upin.up_inject_total == tot0 &&
          np2k_get32(bkt + 2u * 0x148u + 0x140u) == 0u,
          "0481 H13 yields to Stage1 face cnt0=1 relays=%u tot=%u",
          live->up_d0_relays, live->upin.up_inject_total);

    /* ---- 3. Cross-frame isolation: H1 clears + mismatch no replay -- */
    np2k_0480_setup(c, 0xA0000000ull);
    live = z8p_np2k_live();
    live->magic = Z8P_NP2K_LIVE_MAGIC;
    z8p_test_cv += 1050000ull;
    live->up_native_seen_cv = z8p_test_cv;
    np2k_init_h2_frame(0x713u, 0u, 0u);
    np2k_h2_boxes_arg(bb, 2u, h2_va);
    CHECK(live->up_pend_fctx == Z8P_NP2K_CTX_STATE_VA &&
          live->up_pend_n == 2u,
          "0481 H2 d0_0 defer before mismatch setup");
    fc[0x26D0u] = 1u;
    tot0 = live->upin.up_inject_total;
    d0_0 = live->up_d0_relays;
    CHECK(z8p_s2_should_skip(Z8P_NP2K_CTX_STATE_VA + 0x100ull) == 0u &&
          live->upin.up_inject_total == tot0 &&
          live->up_d0_relays == d0_0 &&
          np2k_get32(bkt + 0u * 0x148u + 0x140u) == 0u &&
          np2k_get32(bkt + 2u * 0x148u + 0x140u) == 0u,
          "0481 H13 mismatched frame_ctx never replays prior skeleton");
    put32le(fc + 0x28u, 0x703u);
    z8p_h1_safe_launch(Z8P_NP2K_CTX_STATE_VA, Z8P_NP2K_FRAME_LO_VA);
    CHECK(live->up_pend_fctx == 0ull && live->up_pend_n == 0u,
          "0481 H1 clears pending relay fctx=0x%llx n=%u",
          (unsigned long long)live->up_pend_fctx, live->up_pend_n);
    CHECK(z8p_s2_should_skip(Z8P_NP2K_CTX_STATE_VA) == 0u &&
          live->upin.up_inject_total == tot0 &&
          live->up_d0_relays == d0_0 &&
          np2k_get32(bkt + 2u * 0x148u + 0x140u) == 0u,
          "0481 H13 cleared pending never replays at H13");

    /* ---- 4. up_lock expires cleanly after 350 ms ------------------- */
    memset(bb, 0, sizeof(bb));
    bb[0].x = 200u; bb[0].y = 100u; bb[0].w = 10u; bb[0].h = 8u;
    bb[0].score = 400u; bb[0].cls = 0u; /* lone tree-peek eye (Tier 1b) */
    np2k_0480_setup(c, 0x10000000ull);
    live = z8p_np2k_live();
    live->magic = Z8P_NP2K_LIVE_MAGIC;
    live->up_lock_valid = 1u;
    live->up_lock_x = 200u;
    live->up_lock_y = 100u;
    live->up_lock_cv = z8p_test_cv - (uint64_t)300u * (uint64_t)ms;
    live->up_lone_eye_cv = 0ull;
    live->up_lone_eye_streak = 0u;
    z8p_test_cv += 1050000ull;
    /* Re-anchor the 300 ms stamp to the actual H2 read time. */
    live->up_lock_cv = z8p_test_cv - (uint64_t)300u * (uint64_t)ms;
    live->up_native_seen_cv = z8p_test_cv;
    np2k_init_h2_frame(0x713u, 1u, 0u);
    np2k_h2_boxes_arg(bb, 1u, h2_va);
    CHECK(live->upin.up_inject_total == 1u &&
          np2k_get32(bkt + 2u * 0x148u + 0x140u) == 1u &&
          live->up_lock_valid == 1u,
          "0481 up_lock fresh at 300ms inj=%u e2=%u",
          live->upin.up_inject_total,
          np2k_get32(bkt + 2u * 0x148u + 0x140u));

    np2k_0480_setup(c, 0x11000000ull);
    live = z8p_np2k_live();
    live->magic = Z8P_NP2K_LIVE_MAGIC;
    live->up_lock_valid = 1u;
    live->up_lock_x = 200u;
    live->up_lock_y = 100u;
    live->up_lock_cv = z8p_test_cv - (uint64_t)750u * (uint64_t)ms;
    live->up_lone_eye_cv = 0ull;
    live->up_lone_eye_streak = 0u;
    z8p_test_cv += 1050000ull;
    live->up_lock_cv = z8p_test_cv - (uint64_t)750u * (uint64_t)ms;
    live->up_native_seen_cv = z8p_test_cv;
    np2k_init_h2_frame(0x713u, 1u, 0u);
    np2k_h2_boxes_arg(bb, 1u, h2_va);
    CHECK(live->upin.up_inject_total == 0u &&
          np2k_get32(bkt + 0u * 0x148u + 0x140u) == 0u &&
          np2k_get32(bkt + 2u * 0x148u + 0x140u) == 0u &&
          live->up_lone_eye_streak == 0u,
          "0481 up_lock expired at 750ms inj=%u streak=%u",
          live->upin.up_inject_total, live->up_lone_eye_streak);

    /* ---- 5. Tier 3a/3b without ear populates Face 880 + Head + Body - */
    memset(bb, 0, sizeof(bb));
    /* Tier 3a: dual shoulders + elbow (NO ear cls 2). */
    bb[0].x = 100u; bb[0].y = 100u; bb[0].w = 20u; bb[0].h = 20u;
    bb[0].score = 310u; bb[0].cls = 7u;
    bb[1].x = 120u; bb[1].y = 100u; bb[1].w = 20u; bb[1].h = 20u;
    bb[1].score = 312u; bb[1].cls = 7u;
    bb[2].x = 110u; bb[2].y = 140u; bb[2].w = 16u; bb[2].h = 16u;
    bb[2].score = 260u; bb[2].cls = 8u;
    np2k_0480_setup(c, 0x12000000ull);
    live = z8p_np2k_live();
    live->magic = Z8P_NP2K_LIVE_MAGIC;
    z8p_test_cv += 1050000ull;
    live->up_lock_valid = 1u; live->up_lock_x = 110u; live->up_lock_y = 110u;
    live->up_lock_cv = z8p_test_cv;
    live->up_native_seen_cv = z8p_test_cv;
    np2k_init_h2_frame(0x713u, 1u, 0u);
    np2k_h2_boxes_arg(bb, 3u, h2_va);
    CHECK(np2k_get32(bkt + 0u * 0x148u + 0x140u) == 1u &&
          np2k_get32(bkt + 1u * 0x148u + 0x140u) == 1u &&
          np2k_get32(bkt + 2u * 0x148u + 0x140u) == 1u &&
          np2k_get32(bkt + 0u * 0x148u + 0x14u) == 880u &&
          np2k_get32(bkt + 2u * 0x148u + 0x14u) == 900u &&
          ((live->upin.up_tier_pack >> 16) & 0xFFu) >= 1u,
          "0481 Tier3a no-ear Face score=%u Head score=%u Body=%u",
          np2k_get32(bkt + 0u * 0x148u + 0x14u),
          np2k_get32(bkt + 2u * 0x148u + 0x14u),
          np2k_get32(bkt + 1u * 0x148u + 0x140u));

    memset(bb, 0, sizeof(bb));
    /* Tier 3b: single shoulder + elbow (NO ear cls 2). */
    bb[0].x = 100u; bb[0].y = 100u; bb[0].w = 20u; bb[0].h = 20u;
    bb[0].score = 330u; bb[0].cls = 7u;
    bb[1].x = 102u; bb[1].y = 140u; bb[1].w = 16u; bb[1].h = 16u;
    bb[1].score = 300u; bb[1].cls = 8u;
    np2k_0480_setup(c, 0x13000000ull);
    live = z8p_np2k_live();
    live->magic = Z8P_NP2K_LIVE_MAGIC;
    z8p_test_cv += 1050000ull;
    live->up_lock_valid = 1u; live->up_lock_x = 100u; live->up_lock_y = 110u;
    live->up_lock_cv = z8p_test_cv;
    live->up_native_seen_cv = z8p_test_cv;
    np2k_init_h2_frame(0x713u, 1u, 0u);
    np2k_h2_boxes_arg(bb, 2u, h2_va);
    CHECK(np2k_get32(bkt + 0u * 0x148u + 0x140u) == 1u &&
          np2k_get32(bkt + 1u * 0x148u + 0x140u) == 1u &&
          np2k_get32(bkt + 2u * 0x148u + 0x140u) == 1u &&
          np2k_get32(bkt + 0u * 0x148u + 0x14u) == 880u &&
          np2k_get32(bkt + 2u * 0x148u + 0x14u) == 900u &&
          ((live->upin.up_tier_pack >> 16) & 0xFFu) >= 1u,
          "0481 Tier3b no-ear Face score=%u Head score=%u Body=%u",
          np2k_get32(bkt + 0u * 0x148u + 0x14u),
          np2k_get32(bkt + 2u * 0x148u + 0x14u),
          np2k_get32(bkt + 1u * 0x148u + 0x140u));

    /* ---- 6. Tier 4 2-frame lone head: 28 px confirms, 40/60 reject -- */
    memset(bb, 0, sizeof(bb));
    bb[0].x = 100u; bb[0].y = 100u; bb[0].w = 14u; bb[0].h = 14u;
    bb[0].score = 365u; bb[0].cls = 3u;
    np2k_0480_setup(c, 0x14000000ull);
    live = z8p_np2k_live();
    live->magic = Z8P_NP2K_LIVE_MAGIC;
    z8p_test_cv += 1050000ull;
    live->up_lock_valid = 1u; live->up_lock_x = 100u; live->up_lock_y = 100u;
    live->up_lock_cv = z8p_test_cv;
    live->up_native_seen_cv = z8p_test_cv;
    np2k_init_h2_frame(0x713u, 1u, 0u);
    np2k_h2_boxes_arg(bb, 1u, h2_va);
    CHECK(live->up_lone_streak == 1u &&
          np2k_get32(bkt + 2u * 0x148u + 0x140u) == 0u,
          "0481 Tier4 frame1 lone head rejected streak=%u",
          live->up_lone_streak);
    z8p_test_cv += 1050000ull;
    bb[0].x = 140u; /* +40 px jump, > 32 px: restarts the streak */
    np2k_init_h2_frame(0x713u, 1u, 0u);
    np2k_h2_boxes_arg(bb, 1u, h2_va);
    CHECK(live->up_lone_streak == 1u && live->upin.up_inject_total == 0u,
          "0529 Tier4 40px jump rejected streak=%u", live->up_lone_streak);
    z8p_test_cv += 1050000ull;
    bb[0].x = 112u; /* 28 px from the previous head */
    np2k_init_h2_frame(0x713u, 1u, 0u);
    np2k_h2_boxes_arg(bb, 1u, h2_va);
    CHECK(live->up_lone_streak == 2u &&
          np2k_get32(bkt + 0u * 0x148u + 0x140u) == 1u &&
          np2k_get32(bkt + 1u * 0x148u + 0x140u) == 1u &&
          np2k_get32(bkt + 2u * 0x148u + 0x140u) == 1u,
          "0481 Tier4 28px step confirmed streak=%u e2=%u",
          live->up_lone_streak,
          np2k_get32(bkt + 2u * 0x148u + 0x140u));

    memset(bb, 0, sizeof(bb));
    bb[0].x = 100u; bb[0].y = 100u; bb[0].w = 14u; bb[0].h = 14u;
    bb[0].score = 365u; bb[0].cls = 3u;
    np2k_0480_setup(c, 0x15000000ull);
    live = z8p_np2k_live();
    live->magic = Z8P_NP2K_LIVE_MAGIC;
    z8p_test_cv += 1050000ull;
    live->up_lock_valid = 1u; live->up_lock_x = 100u; live->up_lock_y = 100u;
    live->up_lock_cv = z8p_test_cv;
    live->up_native_seen_cv = z8p_test_cv;
    np2k_init_h2_frame(0x713u, 1u, 0u);
    np2k_h2_boxes_arg(bb, 1u, h2_va);
    z8p_test_cv += 1050000ull;
    bb[0].x = 160u; /* +60 px jump, > 32 px */
    np2k_init_h2_frame(0x713u, 1u, 0u);
    np2k_h2_boxes_arg(bb, 1u, h2_va);
    CHECK(live->up_lone_streak == 1u &&
          live->upin.up_inject_total == 0u &&
          np2k_get32(bkt + 0u * 0x148u + 0x140u) == 0u &&
          np2k_get32(bkt + 2u * 0x148u + 0x140u) == 0u,
          "0481 Tier4 60px jump rejected streak=%u inj=%u",
          live->up_lone_streak, live->upin.up_inject_total);

    /* ---- 7. H20D serializes up_d0_relays at [200..203] -------------- */
    np2k_0480_setup(c, 0x16000000ull);
    live = z8p_np2k_live();
    live->magic = Z8P_NP2K_LIVE_MAGIC;
    live->up_d0_relays = 0x5A6B7C8Du;
    for (tot0 = 0u; tot0 < 208u; tot0++) {
        live->sp74_buf2[tot0] = (uint8_t)(tot0 ^ 0x3Cu);
    }
    memset(g_np2k_d, 0, sizeof(g_np2k_d));
    put32le(g_np2k_d + 0x244u, 0xD2440044u); /* old D[2]+0x44 displaced */
    put32le(g_np2k_d + 0x24Cu, 0xD24C004Cull);
    memset(fbuf, 0xA5, sizeof(fbuf));
    memset(z8p_test_dma + Z8P_NP2K_STATE_OFF, 0, Z8P_NP2K_STATE_BYTES);
    CHECK(z8p_np2k_build(fbuf, z8p_test_dma + Z8P_NP2K_STATE_OFF) ==
          Z8P_NP2K_FILE_BYTES, "0481 H20D build");
    {
        const uint32_t b2o = 0x460u + 0x30u;
        CHECK(np2k_get32(fbuf + b2o + 144u) == Z8P_NP2K_H20D_MAGIC &&
              np2k_get32(fbuf + b2o + 200u) == 0x5A6B7C8Du &&
              np2k_get32(fbuf + b2o + 204u) == 0xD24C004Cull &&
              memcmp(fbuf + b2o, live->sp74_buf2, 144u) == 0 &&
              np2k_get32(fbuf + 0x7FCu) == z8p_crc32(fbuf, 0x7FCu),
              "0481 H20D relays[200..203]=0x%08x D[2]+0x4C=0x%08x",
              np2k_get32(fbuf + b2o + 200u),
              np2k_get32(fbuf + b2o + 204u));
    }

    printf("R0481 h20-fast-reacq PASS d0_0-same-frame-relay/yield, "
           "cross-frame-isolation, up_lock-350ms, Tier3-Face880, "
           "Tier4-28px-confirm/40px+60px-reject, H20D-up_d0_relays[200]\n");

    test_rel0529_anti_fp();
}

/* ------------------------------------------------------------------ */
/* 04.82.00 bird-clean-merge: H3 skip[3]=1 Vehicle-merger protection.  */
/* ------------------------------------------------------------------ */
static void test_rel0482_bird_clean_merge(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    z8p_np2k_dual_t *d;
    uint8_t *fc = g_np2k_ctx2;
    uint8_t *a = g_np2k_arena;
    uint64_t h3_va = Z8P_NP2K_CTX_STATE_VA + 0x29F8ull;
    uint32_t i;

    memset(z8p_test_control, 0, 16384u);
    memset(z8p_test_dma, 0, sizeof(z8p_test_dma));
    b2_setup();
    np2k_setup_v2();
    c->cntfrq = 62500000ull;
    c->r16.lv_on = 1u;
    z8p_test_cv = 0x18000000ull;
    z8p_np2k_reset(c);
    c->np2k_dual.mode_2c94 = 5u;
    c->np2k_dual.h1_last_ctx = Z8P_NP2K_CTX_STATE_VA;
    d = &c->np2k_dual;

    /* (a) Non-zero Bird boxes: H3 still sets skip[3]=1, leaves skip[2]/[4]. */
    np2k_put16(a + 0xC00u, 3u);
    for (i = 0u; i < 3u; i++) np2k_fill_box12(a + 0xD00u + 12u * i, i, 7u);
    fc[0x2732u] = 0xA5u;
    fc[0x2733u] = 0u;
    fc[0x2734u] = 0x5Au;
    z8p_h3_bird_capture(h3_va);
    CHECK(fc[0x2733u] == 1u && fc[0x2732u] == 0xA5u &&
          fc[0x2734u] == 0x5Au && np2k_get16(a + 0xC00u) == 0u &&
          d->h3_hits == 1u && d->last_20_count == 3u,
          "0482 H3 nonzero boxes skip3=%u skip2=0x%02x skip4=0x%02x cnt=%u",
          fc[0x2733u], fc[0x2732u], fc[0x2734u],
          np2k_get16(a + 0xC00u));

    /* (b) Zero Bird boxes (lpub == 0): skip[3]=1 is still unconditional. */
    np2k_put16(a + 0xC00u, 0u);
    fc[0x2732u] = 0x3Cu;
    fc[0x2733u] = 0u;
    z8p_h3_bird_capture(h3_va);
    CHECK(fc[0x2733u] == 1u && fc[0x2732u] == 0x3Cu &&
          d->h3_hits == 2u,
          "0482 H3 zero boxes skip3=%u skip2=0x%02x hits=%u",
          fc[0x2733u], fc[0x2732u], d->h3_hits);

    /* (c) h3_arg == 0 must never write skip[3]. */
    fc[0x2732u] = 0x11u;
    fc[0x2733u] = 0u;
    z8p_h3_bird_capture(0ull);
    CHECK(fc[0x2733u] == 0u && fc[0x2732u] == 0x11u,
          "0482 H3 arg0 wrote skip3=%u", fc[0x2733u]);

    /* (d) frame_ctx != h1_last_ctx must never write skip[3]. */
    c->np2k_dual.h1_last_ctx = Z8P_NP2K_CTX_STATE_VA + 0x100ull;
    fc[0x2732u] = 0x22u;
    fc[0x2733u] = 0u;
    z8p_h3_bird_capture(h3_va);
    CHECK(fc[0x2733u] == 0u && fc[0x2732u] == 0x22u,
          "0482 H3 wrong ctx wrote skip3=%u", fc[0x2733u]);

    printf("R0482 bird-clean-merge PASS H3 skip[3]=1 unconditional "
           "(nonzero+zero boxes), skip[2] untouched, wrong-ctx/arg0 rejected\n");
}

/* ------------------------------------------------------------------ */
/* 04.83.00 clean-daily: host toggle stays active for every host suite */
/* ------------------------------------------------------------------ */
static void test_rel0483_clean_daily(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    z8p_np2k_state_t *st;
    uint32_t calls0;

    memset(z8p_test_control, 0, 16384u);
    memset(z8p_test_dma, 0, sizeof(z8p_test_dma));
    b2_setup();
    np2k_setup_v2();
    c->cntfrq = 1000000000ull;
    c->r16.lv_on = 1u;
    z8p_test_cv = 1000000000ull;
    st = (z8p_np2k_state_t *)(void *)(z8p_test_dma + Z8P_NP2K_STATE_OFF);

    /* 04.83 host builds keep Z8P_NP2K_CARD_LOG_ENABLED == 1 so every
     * existing NP2K serializer/parser test keeps its full contract; only
     * the release firmware build compiles the card writer out. */
    CHECK(Z8P_NP2K_CARD_LOG_ENABLED == 1,
          "host NP2K card-log toggle=%d", (int)Z8P_NP2K_CARD_LOG_ENABLED);
    z8p_np2k_reset(c);
    c->np2k_dual.mode_2c94 = 2u;
    c->np2k_dual.last_1f_count = 1u;
    c->np2k_dual.h1_hits = 1u;
    calls0 = g_card_fs_calls;
    z8p_np2k_poll(c);
    CHECK(st->writes == 1u && c->np2k_dual.writes == 1u &&
          g_card_fs_calls > calls0,
          "0483 host poll writes=%u dual=%u calls=%u/%u",
          st->writes, c->np2k_dual.writes, calls0, g_card_fs_calls);
    g_card_fs_calls = 0u;
    printf("R0483 clean-daily PASS host-toggle=1 NP2K-card-log-active; "
           "firmware build Z8P_NP2K_CARD_LOG_ENABLED=0 silent card\n");
}

/* ------------------------------------------------------------------ */
/* 05.14 IPU guard probe: stock IPU passes through, NeuPro-S skips.    */
/* ------------------------------------------------------------------ */
static void test_rel0514_ipu_guard_probe(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    z8p_np2k_dual_t *d;
    z8p_np2k_live_t *live;
    z8p_np2k_ipu_probe_t *ip;
    uint8_t *fc = g_np2k_ctx2;
    uint8_t *a = g_np2k_arena;
    uint64_t h2_va = Z8P_NP2K_CTX_STATE_VA + 0x29A8ull;
    uint64_t h3_va = Z8P_NP2K_CTX_STATE_VA + 0x29F8ull;
    np2k_tbox_t bb[1];
    uint32_t i;

    memset(z8p_test_control, 0, 16384u);
    memset(z8p_test_dma, 0, sizeof(z8p_test_dma));
    b2_setup();
    np2k_setup_v2();
    c->cntfrq = 62500000ull;
    c->r16.lv_on = 1u;
    z8p_test_cv = 0x19000000ull;
    z8p_np2k_reset(c);
    d = &c->np2k_dual;
    d->h1_last_ctx = Z8P_NP2K_CTX_STATE_VA;
    live = z8p_np2k_live();
    live->magic = Z8P_NP2K_LIVE_MAGIC;
    ip = z8p_np2k_ipu_probe();

    memset(bb, 0, sizeof(bb));
    bb[0].x = 200u; bb[0].y = 100u; bb[0].w = 10u; bb[0].h = 8u;
    bb[0].score = 500u; bb[0].cls = 0u;

    /* (a) H2 stock IPU (Animal): no skip write, desc count untouched. */
    d->mode_2c94 = 3u;
    g_np2k_ctx[Z8P_NP2K_IS_NP2K_1F_OFF] = 0u;
    np2k_init_h2_frame(0x713u, 1u, 0u);
    fc[0x2732u] = 0u;
    np2k_h2_boxes_arg(bb, 1u, h2_va);
    CHECK(fc[0x2732u] == 0u && np2k_get16(a + 0xA00u) == 1u &&
          ip->h2_ipu_pass == 1u && ip->h2_np2k_skip == 0u &&
          (ip->h2_ipu_mode_mask & (1u << 3u)) != 0u,
          "0514 H2 stock IPU skip2=%u cnt=%u pass=%u skip=%u modes=0x%x",
          fc[0x2732u], np2k_get16(a + 0xA00u), ip->h2_ipu_pass,
          ip->h2_np2k_skip, ip->h2_ipu_mode_mask);

    /* (b) H3 stock IPU (Vehicle): no skip write, desc count untouched. */
    d->mode_2c94 = 4u;
    g_np2k_ctx[Z8P_NP2K_IS_NP2K_20_OFF] = 0u;
    np2k_put16(a + 0xC00u, 3u);
    for (i = 0u; i < 3u; i++) np2k_fill_box12(a + 0xD00u + 12u * i, i, 7u);
    fc[0x2733u] = 0u;
    z8p_h3_bird_capture(h3_va);
    CHECK(fc[0x2733u] == 0u && np2k_get16(a + 0xC00u) == 3u &&
          ip->h3_ipu_pass == 1u && ip->h3_np2k_skip == 0u &&
          (ip->h3_ipu_mode_mask & (1u << 4u)) != 0u,
          "0514 H3 stock IPU skip3=%u cnt=%u pass=%u skip=%u modes=0x%x",
          fc[0x2733u], np2k_get16(a + 0xC00u), ip->h3_ipu_pass,
          ip->h3_np2k_skip, ip->h3_ipu_mode_mask);

    /* (c) NeuPro-S 0x1F / 0x20: skip written, desc count cleared. */
    d->mode_2c94 = 2u;
    g_np2k_ctx[Z8P_NP2K_IS_NP2K_1F_OFF] = 1u;
    np2k_init_h2_frame(0x713u, 1u, 0u);
    fc[0x2732u] = 0u;
    np2k_h2_boxes_arg(bb, 1u, h2_va);
    CHECK(fc[0x2732u] == 1u && np2k_get16(a + 0xA00u) == 0u &&
          ip->h2_np2k_skip == 1u && ip->h2_ipu_pass == 1u,
          "0514 H2 NP2K skip2=%u cnt=%u skip=%u pass=%u",
          fc[0x2732u], np2k_get16(a + 0xA00u), ip->h2_np2k_skip,
          ip->h2_ipu_pass);

    d->mode_2c94 = 5u;
    g_np2k_ctx[Z8P_NP2K_IS_NP2K_20_OFF] = 1u;
    np2k_put16(a + 0xC00u, 3u);
    fc[0x2733u] = 0u;
    z8p_h3_bird_capture(h3_va);
    CHECK(fc[0x2733u] == 1u && np2k_get16(a + 0xC00u) == 0u &&
          ip->h3_np2k_skip == 1u && ip->h3_ipu_pass == 1u,
          "0514 H3 NP2K skip3=%u cnt=%u skip=%u pass=%u",
          fc[0x2733u], np2k_get16(a + 0xC00u), ip->h3_np2k_skip,
          ip->h3_ipu_pass);

    /* (d) H1 observes stock mask bits 0x10 (mode 3) and 0x04 (mode 4). */
    memset(z8p_test_control, 0, 16384u);
    memset(z8p_test_dma, 0, sizeof(z8p_test_dma));
    b2_setup();
    np2k_setup_v2();
    c->cntfrq = 62500000ull;
    c->r16.lv_on = 1u;
    z8p_test_cv = 0x1A000000ull;
    z8p_np2k_reset(c);
    d->h1_last_ctx = Z8P_NP2K_CTX_STATE_VA;
    live = z8p_np2k_live();
    live->magic = Z8P_NP2K_LIVE_MAGIC;
    ip = z8p_np2k_ipu_probe();
    np2k_put64(g_np2k_ctx + 0x000u, 0x0E19421800ull);
    np2k_put64(fc + 0x10u, NP2K_ARENA_VA_T + 0xE00ull);
    put32le(a + 0xE04u, 0x20Du);
    put32le(g_np2k_frame + 0x218u, 1u);
    put32le(g_np2k_frame + 0x21Cu, 1u);
    put32le(g_np2k_frame + 0x220u, 0u);
    g_np2k_frame[0x224u] = 0u;

    d->mode_2c94 = 3u;
    put32le(a + 0x1000u + 0x2C94u, 3u);
    put32le(fc + 0x28u, 0x713u);
    z8p_h1_safe_launch(Z8P_NP2K_CTX_STATE_VA, Z8P_NP2K_FRAME_LO_VA);

    d->mode_2c94 = 4u;
    put32le(a + 0x1000u + 0x2C94u, 4u);
    put32le(fc + 0x28u, 0x707u);
    z8p_h1_safe_launch(Z8P_NP2K_CTX_STATE_VA, Z8P_NP2K_FRAME_LO_VA);

    CHECK(ip->h1_stock_1f_hits >= 1u && ip->h1_stock_20_hits >= 1u &&
          (ip->h1_stock_np2k_mask & ((1u << 3u) | (1u << 4u))) ==
              ((1u << 3u) | (1u << 4u)),
          "0514 H1 stock mask 1f=%u 20=%u modes=0x%x",
          ip->h1_stock_1f_hits, ip->h1_stock_20_hits,
          ip->h1_stock_np2k_mask);

    printf("R0514 IPU guard probe PASS\n");
}

/* ------------------------------------------------------------------ */
/* 05.29 Bird v4 + Spinal-Centerline People v4 solver behaviour.       */
/* ------------------------------------------------------------------ */
static void np2k_v4_box(np2k_tbox_t *b, uint32_t x, uint32_t y, uint32_t w,
                        uint32_t h, uint32_t score, uint32_t cls)
{
    b->x = (uint16_t)x; b->y = (uint16_t)y;
    b->w = (uint16_t)w; b->h = (uint16_t)h;
    b->score = (uint16_t)score; b->cls = (uint16_t)cls;
}

/* Mode-1 Animal record with only a Body P1: the solver must add the head. */
static uint8_t *np2k_v4_bird_result(void)
{
    uint8_t *r = np2k_new_result(0x100000u, 1u, 1u);
    uint8_t *rec = r + 0x10u;

    put32le(r + 0x08u, 0x00010101u);
    put32le(rec + 0x10u, 2u); put32le(rec + 0x14u, 2u);
    put32le(rec + 0x18u, 1u); put32le(rec + 0x1Cu, 880u);
    np2k_part(rec, 0u, 0u, 0u, 0u, 0u, 0u, 1u);
    np2k_part(rec, 1u, 4000u, 2600u, 900u, 700u, 880u, 0u);
    np2k_part(rec, 3u, 0u, 0u, 0u, 0u, 0u, 1u);
    np2k_part(rec, 4u, 0u, 0u, 0u, 0u, 0u, 1u);
    return r;
}

/* Mode-0 People record with only a Body P1. */
static uint8_t *np2k_v4_people_result(void)
{
    uint8_t *r = np2k_new_result(0x100000u, 0u, 1u);
    uint8_t *rec = r + 0x10u;

    np2k_people_rec(r, 900u);
    np2k_part(rec, 0u, 0u, 0u, 0u, 0u, 0u, 1u);
    np2k_part(rec, 1u, 4128u, 2752u, 3000u, 3000u, 900u, 0u);
    return r;
}

static void test_rel0529_v4_solvers(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    z8p_np2k_live_t *live;
    uint8_t *bkt = g_np2k_ctx2 + 0x60u;
    uint64_t h2_va = Z8P_NP2K_CTX_STATE_VA + 0x29A8ull;
    np2k_tbox_t bb[6];
    uint8_t *r, *rec;
    uint32_t i;
    int got;

    /* ---- Bird (a) stray head_box never vetoes eye+crown; (b) beakless
     * sleeping crane (eye+crown only) locks with a tight synthetic P0. -- */
    for (i = 0u; i < 2u; i++) {
        (void)np2k_0529_setup(c);
        c->np2k_dual.mode_2c94 = 5u;
        np2k_v4_box(&bb[0], 186u, 121u, 8u, 8u, 520u, 0u);    /* eye   */
        np2k_v4_box(&bb[1], 190u, 116u, 10u, 10u, 450u, 3u);  /* crown */
        np2k_v4_box(&bb[2], 320u, 200u, 40u, 40u, 700u, 1u);  /* stray */
        np2k_h3_boxes(bb, (i == 0u) ? 3u : 2u);
        r = np2k_v4_bird_result();
        rec = r + 0x10u;
        got = z8p_np2k_bird_fuse(c, r);
        CHECK(got == 1 &&
              np2k_get16(rec + 0x74u) == z8p_np2k_map_x(186u) &&
              np2k_get16(rec + 0x76u) == z8p_np2k_map_y(121u),
              "v4 Bird case=%u eye+crown lock ret=%d P4=%u,%u", i, got,
              np2k_get16(rec + 0x74u), np2k_get16(rec + 0x76u));
        CHECK(np2k_get16(rec + 0x24u) == z8p_np2k_map_x(188u) &&
              np2k_get16(rec + 0x26u) == z8p_np2k_map_y(118u) &&
              np2k_get16(rec + 0x28u) == z8p_np2k_map_x(34u),
              "v4 Bird case=%u tight P0=%u,%u w=%u", i,
              np2k_get16(rec + 0x24u), np2k_get16(rec + 0x26u),
              np2k_get16(rec + 0x28u));
    }

    /* (c) anti-wing-drift: a wing alone never corroborates an eye. */
    (void)np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    np2k_v4_box(&bb[0], 186u, 121u, 8u, 8u, 560u, 0u);
    np2k_v4_box(&bb[1], 190u, 121u, 30u, 20u, 420u, 4u);
    np2k_h3_boxes(bb, 2u);
    r = np2k_v4_bird_result();
    rec = r + 0x10u;
    got = z8p_np2k_bird_fuse(c, r);
    CHECK(got == 0 && np2k_get16(rec + 0x74u) == 0u &&
          np2k_get16(rec + 0x2Eu) == 1u,
          "v4 Bird lone wing eye rejected ret=%d", got);

    /* (d) legs/tail/body alone give nothing; with a crown the target stays
     * on the head and is never pulled toward them. */
    for (i = 0u; i < 2u; i++) {
        (void)np2k_0529_setup(c);
        c->np2k_dual.mode_2c94 = 5u;
        np2k_v4_box(&bb[0], 190u, 150u, 20u, 30u, 600u, 5u);  /* legs  */
        np2k_v4_box(&bb[1], 220u, 140u, 30u, 20u, 600u, 6u);  /* tail  */
        np2k_v4_box(&bb[2], 200u, 140u, 60u, 40u, 700u, 7u);  /* body  */
        np2k_v4_box(&bb[3], 188u, 112u, 10u, 10u, 520u, 3u);  /* crown */
        np2k_h3_boxes(bb, (i == 0u) ? 3u : 4u);
        r = np2k_v4_bird_result();
        rec = r + 0x10u;
        got = z8p_np2k_bird_fuse(c, r);
        CHECK(got == (int)i && np2k_get16(rec + 0x74u) == 0u &&
              np2k_get16(rec + 0x2Eu) == ((i == 0u) ? 1u : 0u),
              "v4 Bird body-parts case=%u ret=%d no P4", i, got);
        if (i != 0u) {
            CHECK(np2k_get16(rec + 0x24u) == z8p_np2k_map_x(188u) &&
                  np2k_get16(rec + 0x26u) == z8p_np2k_map_y(112u),
                  "v4 Bird buried head P0=%u,%u",
                  np2k_get16(rec + 0x24u), np2k_get16(rec + 0x26u));
        }
    }

    /* ---- People (a) two merged-class eyes split by x: le < re --------- */
    live = np2k_0529_setup(c);
    np2k_0529_warm_lock(live, 200u, 100u);
    np2k_init_h2_frame(0x713u, 1u, 1u);
    np2k_v4_box(&bb[0], 210u, 100u, 8u, 8u, 520u, 0u);
    np2k_v4_box(&bb[1], 194u, 101u, 8u, 8u, 480u, 0u);
    np2k_v4_box(&bb[2], 202u, 102u, 40u, 40u, 500u, 3u);
    np2k_h2_boxes_arg(bb, 3u, h2_va);
    CHECK(np2k_get32(bkt + 4u * 0x148u + 0x140u) == 1u &&
          np2k_get32(bkt + 5u * 0x148u + 0x140u) == 1u &&
          np2k_get32(bkt + 4u * 0x148u + 0x00u) == 970u &&   /* 194*5 */
          np2k_get32(bkt + 5u * 0x148u + 0x00u) == 1050u,    /* 210*5 */
          "v4 People dual eye le=%u re=%u",
          np2k_get32(bkt + 4u * 0x148u + 0x00u),
          np2k_get32(bkt + 5u * 0x148u + 0x00u));

    /* (b) 90-degree profile: nose+ear -> head only. */
    (void)np2k_0529_setup(c);
    np2k_v4_box(&bb[0], 190u, 100u, 8u, 8u, 420u, 1u);
    np2k_v4_box(&bb[1], 210u, 98u, 8u, 8u, 380u, 2u);
    np2k_h2_boxes(bb, 2u);
    r = np2k_v4_people_result();
    rec = r + 0x10u;
    got = z8p_np2k_people_fuse(c, r);
    CHECK(got == 1 && np2k_get16(rec + 0x74u) == 0u &&
          np2k_get16(rec + 0x24u) == z8p_np2k_map_x(190u) &&
          np2k_get16(rec + 0x26u) == z8p_np2k_map_y(100u),
          "v4 People profile ret=%d P0=%u,%u", got,
          np2k_get16(rec + 0x24u), np2k_get16(rec + 0x26u));

    /* (c) upright 3-point spine, (d) tilted/bent spine, (e) chest only. */
    {
        static const struct {
            uint16_t nx, ny, cx, cy, px, py, hx, hy;
        } s[3] = {
            {192u, 80u, 192u, 110u, 192u, 144u, 192u, 56u},
            {200u, 100u, 230u, 115u, 260u, 130u, 177u, 88u},
            {192u, 90u, 192u, 122u, 0u, 0u, 192u, 66u},
        };
        for (i = 0u; i < 3u; i++) {
            (void)np2k_0529_setup(c);
            np2k_v4_box(&bb[0], s[i].nx, s[i].ny, 10u, 10u, 500u, 4u);
            np2k_v4_box(&bb[1], s[i].cx, s[i].cy, 10u, 10u, 450u, 5u);
            np2k_v4_box(&bb[2], s[i].px, s[i].py, 10u, 10u, 450u, 6u);
            np2k_h2_boxes(bb, (s[i].px != 0u) ? 3u : 2u);
            r = np2k_v4_people_result();
            rec = r + 0x10u;
            got = z8p_np2k_people_fuse(c, r);
            CHECK(got == 1 && np2k_get16(rec + 0x74u) == 0u &&
                  np2k_get16(rec + 0x78u) == 0u &&
                  np2k_get16(rec + 0x24u) == z8p_np2k_map_x(s[i].hx) &&
                  np2k_get16(rec + 0x26u) == z8p_np2k_map_y(s[i].hy),
                  "v4 People spine case=%u ret=%d P0=%u,%u", i, got,
                  np2k_get16(rec + 0x24u), np2k_get16(rec + 0x26u));
        }
    }

    /* (c2) the same spine upstream: Head bucket, never Face or eyes. */
    live = np2k_0529_setup(c);
    np2k_0529_warm_lock(live, 192u, 56u);
    np2k_init_h2_frame(0x713u, 1u, 1u);
    np2k_v4_box(&bb[0], 192u, 80u, 10u, 10u, 500u, 4u);
    np2k_v4_box(&bb[1], 192u, 110u, 10u, 10u, 450u, 5u);
    np2k_v4_box(&bb[2], 192u, 144u, 10u, 10u, 450u, 6u);
    np2k_h2_boxes_arg(bb, 3u, h2_va);
    CHECK(np2k_get32(bkt + 2u * 0x148u + 0x140u) == 1u &&
          np2k_get32(bkt + 2u * 0x148u + 0x00u) == 960u &&   /* 192*5 */
          np2k_get32(bkt + 2u * 0x148u + 0x04u) == 280u &&   /*  56*5 */
          np2k_get32(bkt + 0u * 0x148u + 0x140u) == 0u &&
          np2k_get32(bkt + 4u * 0x148u + 0x140u) == 0u &&
          np2k_get32(bkt + 5u * 0x148u + 0x140u) == 0u,
          "v4 People UPIN spine head-only y=%u",
          np2k_get32(bkt + 2u * 0x148u + 0x04u));

    /* (f) tree-peek shoulder+elbow with body_box association: the pair is
     * accepted inside one body_box and rejected when a box splits it. */
    for (i = 0u; i < 2u; i++) {
        (void)np2k_0529_setup(c);
        np2k_v4_box(&bb[0], 150u, 120u, 24u, 24u, 400u, 7u);
        np2k_v4_box(&bb[1], 152u, 156u, 16u, 16u, 350u, 8u);
        if (i == 0u) {
            np2k_v4_box(&bb[2], 150u, 110u, 40u, 30u, 600u, 9u);
        } else {
            np2k_v4_box(&bb[2], 150u, 150u, 60u, 100u, 600u, 9u);
        }
        np2k_v4_box(&bb[3], 300u, 150u, 60u, 100u, 600u, 9u);
        np2k_h2_boxes(bb, 4u);
        r = np2k_v4_people_result();
        rec = r + 0x10u;
        got = z8p_np2k_people_fuse(c, r);
        CHECK(got == (int)i && np2k_get16(rec + 0x74u) == 0u,
              "v4 People body_box case=%u ret=%d", i, got);
        if (i != 0u) {
            CHECK(np2k_get16(rec + 0x24u) == z8p_np2k_map_x(151u) &&
                  np2k_get16(rec + 0x26u) == z8p_np2k_map_y(95u),
                  "v4 People tree-peek P0=%u,%u",
                  np2k_get16(rec + 0x24u), np2k_get16(rec + 0x26u));
        }
    }

    printf("R0529 v4 solvers PASS Bird stray-box/beakless/wing/body-parts, "
           "People dual-eye/profile/spine/body_box\n");
}

/* ------------------------------------------------------------------ */
/* 05.30 Rev6: Bird UPIN (People-style cooperative at H2) + clean fuse. */
/* ------------------------------------------------------------------ */
static void np2k_init_h3_frame(void)
{
    uint8_t *fc = g_np2k_ctx2;
    uint8_t *h3 = fc + 0x29F8u;
    memset(fc + 0x60u, 0, 0x2A00u - 0x60u);
    np2k_put16(h3 + 0x10u, 1920u);
    np2k_put16(h3 + 0x12u, 1280u);
    np2k_put64(h3 + 0x20u, 0ull);
    np2k_put64(h3 + 0x28u, 0ull);
    np2k_put64(h3 + 0x30u, 5120ull);
    np2k_put64(h3 + 0x40u, Z8P_NP2K_CTX_STATE_VA + 0x60ull);
}

static void np2k_h3_boxes_arg(const np2k_tbox_t *b, uint32_t n, uint64_t h3_arg)
{
    uint8_t *a = g_np2k_arena;
    uint32_t i;
    for (i = 0u; i < n; i++) np2k_put_box12(a + 0xD00u + 12u * i, &b[i]);
    np2k_put16(a + 0xC00u, (uint16_t)n);
    z8p_h3_bird_capture(h3_arg);
}

static uint32_t np2k_0530_b32(uint32_t bkt_idx, uint32_t off)
{
    return np2k_get32(g_np2k_ctx2 + 0x60u + bkt_idx * 0x148u + off);
}

static uint32_t np2k_0530_cnt(void)
{
    return np2k_0530_b32(6u, 0x140u) + np2k_0530_b32(7u, 0x140u) +
           np2k_0530_b32(10u, 0x140u) + np2k_0530_b32(11u, 0x140u);
}

/* body + head_box + crown + eye, all around (200 + dx, 100). */
static void np2k_0530_strong(np2k_tbox_t *bb, uint32_t dx)
{
    np2k_v4_box(&bb[0], 200u + dx, 100u, 8u, 8u, 520u, 0u);   /* eye   */
    np2k_v4_box(&bb[1], 203u + dx, 96u, 10u, 10u, 420u, 3u);  /* crown */
    np2k_v4_box(&bb[2], 200u + dx, 98u, 30u, 30u, 450u, 1u);  /* head  */
    np2k_v4_box(&bb[3], 200u + dx, 150u, 80u, 60u, 500u, 7u); /* body  */
}

static uint8_t *np2k_0530_bird_rec(uint32_t mode, uint32_t seq, uint32_t px,
                                   uint32_t py, uint32_t ew)
{
    uint8_t *r = np2k_new_result(0x100000u, mode, seq);
    uint8_t *rec = r + 0x10u;

    put32le(r + 0x08u, 0x00010101u);
    put32le(rec + 0x10u, 2u);
    put32le(rec + 0x14u, (mode == 1u) ? 2u : 1u);
    put32le(rec + 0x18u, 1u);
    put32le(rec + 0x1Cu, 900u);
    if (mode == 1u) {
        np2k_part(rec, 0u, 4000u, 2600u, 500u, 400u, 900u, 0u);
        np2k_part(rec, 4u, px, py, ew, ew, 900u, 0u);
    } else {
        np2k_part(rec, 3u, px, py, 200u, 160u, 800u, 0u);
    }
    return r;
}

/* Rev6: populate the H2 (0x1F) frame header + the read-only IPU-744 raw
 * boxes, then run the H2 Bird UPIN entry with is_np2k_1f == 0. */
static void np2k_0530_h2_raw(const np2k_tbox_t *raw, uint32_t n,
                             uint64_t h2_arg)
{
    uint8_t *x = g_np2k_ctx;
    uint8_t *h2 = g_np2k_ctx2 + 0x29A8u;
    uint32_t i;

    memset(x + Z8P_NP2K_BOX_1F_OFF, 0, 16u * 16u);
    for (i = 0u; i < n; i++) {
        uint8_t *p = x + Z8P_NP2K_BOX_1F_OFF + 16u * i;
        np2k_put16(p + 0u, raw[i].x);
        np2k_put16(p + 2u, raw[i].y);
        np2k_put16(p + 4u, raw[i].w);
        np2k_put16(p + 6u, raw[i].h);
        put32le(p + 8u, raw[i].cls);
        put32le(p + 12u, raw[i].score);
    }
    np2k_put64(x + Z8P_NP2K_DESC_1F_OFF, NP2K_ARENA_VA_T);
    put32le(x + Z8P_NP2K_IS_NP2K_1F_OFF, 0u);
    put32le(g_np2k_arena + 0x40u, n);
    np2k_put16(h2 + 0x10u, 1920u);
    np2k_put16(h2 + 0x12u, 1280u);
    np2k_put64(h2 + 0x20u, 0ull);
    np2k_put64(h2 + 0x28u, 0ull);
    np2k_put64(h2 + 0x30u, 5120ull);
    np2k_put64(h2 + 0x40u, Z8P_NP2K_CTX_STATE_VA + 0x60ull);
    z8p_h2_people_capture(h2_arg);
}

/* Rev13 Order 2: H2 (Bird UPIN entry) first marks the exact frame, then H3
 * (0x20 Bird) injects on the same frame.  done[2] is set and the H3 header
 * matches the H2 header. */
static void np2k_0530_frame(const np2k_tbox_t *bb, uint32_t n,
                            const np2k_tbox_t *raw, uint32_t nr)
{
    uint8_t *fc = g_np2k_ctx2;

    np2k_init_h3_frame();
    fc[0x26D2u] = 1u;
    np2k_0530_h2_raw(raw, nr, Z8P_NP2K_CTX_STATE_VA + 0x29A8ull);
    np2k_h3_boxes_arg(bb, n, Z8P_NP2K_CTX_STATE_VA + 0x29F8ull);
}

static void test_rel0530_bird_upin(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    z8p_np2k_live_t *live;
    uint8_t *fc = g_np2k_ctx2;
    uint64_t h3_va = Z8P_NP2K_CTX_STATE_VA + 0x29F8ull;
    uint64_t h2_va = Z8P_NP2K_CTX_STATE_VA + 0x29A8ull;
    np2k_tbox_t bb[5], raw[4];
    uint8_t *r, *rec;
    uint32_t i, ex, ey, f, seq = 600u;
    int got;

    /* (a) weak / single-part frames never inject nor arm the streak. */
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    memset(bb, 0, sizeof(bb));
    memset(raw, 0, sizeof(raw));
    np2k_v4_box(&bb[0], 200u, 100u, 8u, 8u, 520u, 0u);       /* lone eye */
    np2k_0530_frame(bb, 1u, raw, 0u);
    CHECK(np2k_0530_cnt() == 0u && live->h1_pad75[0] == 0u &&
          fc[0x2733u] == 1u,
          "0530 weak lone eye cnt=%u streak=%u skip3=%u", np2k_0530_cnt(),
          live->h1_pad75[0], fc[0x2733u]);
    np2k_v4_box(&bb[0], 200u, 100u, 30u, 30u, 400u, 1u);     /* lone head */
    np2k_0530_frame(bb, 1u, raw, 0u);
    CHECK(np2k_0530_cnt() == 0u && live->h1_pad75[0] == 0u,
          "0530 weak lone head streak=%u", live->h1_pad75[0]);
    np2k_v4_box(&bb[0], 200u, 100u, 10u, 10u, 420u, 3u);     /* crown + weak body */
    np2k_v4_box(&bb[1], 200u, 150u, 80u, 60u, 300u, 7u);
    np2k_0530_frame(bb, 2u, raw, 0u);
    CHECK(np2k_0530_cnt() == 0u && live->h1_pad75[0] == 0u,
          "0530 weak crown+body300 streak=%u", live->h1_pad75[0]);

    /* (b) strong body+head+eye: frame 1 holds, frame 2 injects. */
    np2k_0530_strong(bb, 0u);
    np2k_0530_frame(bb, 4u, raw, 0u);
    CHECK(np2k_0530_cnt() == 0u && live->h1_pad75[0] == 1u &&
          live->h1_pad78 == (200u | (150u << 16)) && fc[0x2733u] == 1u,
          "0530 frame1 hold cnt=%u streak=%u xy=0x%x", np2k_0530_cnt(),
          live->h1_pad75[0], live->h1_pad78);
    np2k_0530_frame(bb, 4u, raw, 0u);
    CHECK(np2k_0530_cnt() == 0u && live->h1_pad75[0] == 2u &&
          live->h1_pad78 == (200u | (150u << 16)) &&
          z8p_np2k_rev14()->bird_cold_hold == 0u,
          "Rev14 0530 Auto-Area frame2 VERIFY cnt=%u streak=%u",
          np2k_0530_cnt(), live->h1_pad75[0]);
    np2k_0530_frame(bb, 4u, raw, 0u);
    CHECK(live->h1_pad75[0] == 3u && fc[0x2733u] == 1u &&
          np2k_0530_b32(7u, 0x140u) == 1u &&
          np2k_0530_b32(7u, 0x00u) == 1000u &&
          np2k_0530_b32(7u, 0x04u) == 750u &&
          np2k_0530_b32(7u, 0x14u) == 840u &&
          np2k_0530_b32(7u, 0x18u) == 7u &&
          np2k_0530_b32(7u, 0x1Cu) == 6u &&
          (np2k_0530_b32(7u, 0x144u) & 0xFFFFu) == 500u,
          "0530 frame2 body cnt=%u x=%u sc=%u raw=%u max=%u",
          np2k_0530_b32(7u, 0x140u), np2k_0530_b32(7u, 0x00u),
          np2k_0530_b32(7u, 0x14u), np2k_0530_b32(7u, 0x1Cu),
          np2k_0530_b32(7u, 0x144u) & 0xFFFFu);
    CHECK(np2k_0530_b32(6u, 0x140u) == 1u &&
          np2k_0530_b32(6u, 0x00u) == 1000u &&
          np2k_0530_b32(6u, 0x04u) == 490u &&
          np2k_0530_b32(6u, 0x14u) == 850u &&
          np2k_0530_b32(6u, 0x18u) == 6u &&
          np2k_0530_b32(6u, 0x1Cu) == 7u &&
          (np2k_0530_b32(6u, 0x144u) & 0xFFFFu) == 500u,
          "0530 frame2 head cnt=%u y=%u sc=%u raw=%u",
          np2k_0530_b32(6u, 0x140u), np2k_0530_b32(6u, 0x04u),
          np2k_0530_b32(6u, 0x14u), np2k_0530_b32(6u, 0x1Cu));
    CHECK(np2k_0530_b32(11u, 0x140u) == 1u &&
          np2k_0530_b32(11u, 0x00u) == 1000u &&
          np2k_0530_b32(11u, 0x04u) == 500u &&
          np2k_0530_b32(11u, 0x08u) == 40u &&
          np2k_0530_b32(11u, 0x0Cu) == 40u &&
          np2k_0530_b32(11u, 0x14u) == 860u &&
          np2k_0530_b32(11u, 0x18u) == 11u &&
          np2k_0530_b32(11u, 0x1Cu) == 8u &&
          (np2k_0530_b32(11u, 0x144u) & 0xFFFFu) == 500u &&
          np2k_0530_b32(10u, 0x140u) == 0u,
          "0530 frame2 LEye cnt=%u sc=%u raw=%u REye=%u",
          np2k_0530_b32(11u, 0x140u), np2k_0530_b32(11u, 0x14u),
          np2k_0530_b32(11u, 0x1Cu), np2k_0530_b32(10u, 0x140u));
    CHECK(live->fuse.bird_last_eye_xy ==
              (z8p_np2k_map_x(200u) | (z8p_np2k_map_y(100u) << 16)) &&
          live->bird_last_eye_cv != 0u,
          "0530 stamped bird_last_eye_xy=0x%x cv=0x%x",
          live->fuse.bird_last_eye_xy, live->bird_last_eye_cv);

    /* (c) frame 2 farther than 40 px restarts the streak (no injection). */
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    np2k_0530_strong(bb, 0u);
    np2k_0530_frame(bb, 4u, raw, 0u);
    np2k_0530_strong(bb, 60u);
    np2k_0530_frame(bb, 4u, raw, 0u);
    CHECK(np2k_0530_cnt() == 0u && live->h1_pad75[0] == 1u,
          "0530 60px jump restarts cnt=%u streak=%u", np2k_0530_cnt(),
          live->h1_pad75[0]);
    np2k_0530_frame(bb, 4u, raw, 0u);
    CHECK(np2k_0530_cnt() == 0u && live->h1_pad75[0] == 2u,
          "Rev14 0530 60px restart frame2 hold cnt=%u streak=%u",
          np2k_0530_cnt(), live->h1_pad75[0]);
    np2k_0530_frame(bb, 4u, raw, 0u);
    CHECK(np2k_0530_b32(7u, 0x140u) == 1u && np2k_0530_b32(6u, 0x140u) == 1u &&
          np2k_0530_b32(11u, 0x140u) == 1u,
          "0530 confirmed after restart body=%u head=%u leye=%u",
          np2k_0530_b32(7u, 0x140u), np2k_0530_b32(6u, 0x140u),
          np2k_0530_b32(11u, 0x140u));

    /* (c2) an empty 0x20 frame breaks the cold streak. */
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    np2k_0530_strong(bb, 0u);
    np2k_0530_frame(bb, 4u, raw, 0u);
    CHECK(live->h1_pad75[0] == 1u, "0530 pre-empty streak=%u",
          live->h1_pad75[0]);
    memset(bb, 0, sizeof(bb));
    np2k_0530_frame(bb, 0u, raw, 0u);
    CHECK(live->h1_pad75[0] == 0u && fc[0x2733u] == 1u,
          "0530 empty frame streak=%u skip3=%u", live->h1_pad75[0],
          fc[0x2733u]);
    np2k_0530_strong(bb, 0u);
    np2k_0530_frame(bb, 4u, raw, 0u);
    CHECK(np2k_0530_cnt() == 0u && live->h1_pad75[0] == 1u,
          "0530 post-empty hold cnt=%u streak=%u", np2k_0530_cnt(),
          live->h1_pad75[0]);

    /* (d) buried / occluded eye (upside-down white-eye in flowers):
     * body + head_box + legs, no eye -> body + head only, zero fake eye. */
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    memset(bb, 0, sizeof(bb));
    np2k_v4_box(&bb[0], 200u, 150u, 80u, 60u, 500u, 7u);     /* body */
    np2k_v4_box(&bb[1], 200u, 110u, 36u, 36u, 460u, 1u);     /* head_box */
    np2k_v4_box(&bb[2], 205u, 175u, 20u, 30u, 350u, 5u);     /* legs */
    np2k_0530_frame(bb, 3u, raw, 0u);
    CHECK(np2k_0530_cnt() == 0u && live->h1_pad75[0] == 1u,
          "0530 buried frame1 hold cnt=%u", np2k_0530_cnt());
    np2k_0530_frame(bb, 3u, raw, 0u);
    CHECK(np2k_0530_cnt() == 0u && live->h1_pad75[0] == 2u,
          "Rev14 0530 buried frame2 hold cnt=%u streak=%u",
          np2k_0530_cnt(), live->h1_pad75[0]);
    np2k_0530_frame(bb, 3u, raw, 0u);
    CHECK(np2k_0530_b32(7u, 0x140u) == 1u && np2k_0530_b32(7u, 0x1Cu) == 6u &&
          np2k_0530_b32(6u, 0x140u) == 1u && np2k_0530_b32(6u, 0x1Cu) == 7u &&
          np2k_0530_b32(6u, 0x00u) == 1000u &&
          np2k_0530_b32(6u, 0x04u) == 550u &&
          np2k_0530_b32(10u, 0x140u) == 0u &&
          np2k_0530_b32(11u, 0x140u) == 0u &&
          live->fuse.bird_last_eye_xy == 0u && fc[0x2733u] == 1u,
          "0530 buried body=%u head=%u REye=%u LEye=%u eye_xy=0x%x",
          np2k_0530_b32(7u, 0x140u), np2k_0530_b32(6u, 0x140u),
          np2k_0530_b32(10u, 0x140u), np2k_0530_b32(11u, 0x140u),
          live->fuse.bird_last_eye_xy);

    /* (d2) crown+beak pair and body+legs-only multi-part also confirm,
     * still never with an eye. */
    for (i = 0u; i < 2u; i++) {
        live = np2k_0529_setup(c);
        c->np2k_dual.mode_2c94 = 5u;
        memset(bb, 0, sizeof(bb));
        if (i == 0u) {
            np2k_v4_box(&bb[0], 200u, 100u, 10u, 10u, 420u, 3u);  /* crown */
            np2k_v4_box(&bb[1], 215u, 100u, 10u, 10u, 420u, 2u);  /* beak  */
        } else {
            np2k_v4_box(&bb[0], 200u, 150u, 80u, 60u, 500u, 7u);  /* body  */
            np2k_v4_box(&bb[1], 205u, 175u, 20u, 30u, 350u, 5u);  /* legs  */
        }
        for (f = 0u; f < 3u; f++) np2k_0530_frame(bb, 2u, raw, 0u);
        if (i == 0u) {
            CHECK(np2k_0530_b32(7u, 0x140u) == 1u &&
                  np2k_0530_b32(6u, 0x140u) == 1u &&
                  np2k_0530_b32(10u, 0x140u) == 0u &&
                  np2k_0530_b32(11u, 0x140u) == 0u,
                  "0530 multipart crown+beak body=%u head=%u eyes=%u/%u",
                  np2k_0530_b32(7u, 0x140u), np2k_0530_b32(6u, 0x140u),
                  np2k_0530_b32(10u, 0x140u), np2k_0530_b32(11u, 0x140u));
        } else {
            /* Rev13: cold body+legs (no eye/head/crown+beak) must NOT
             * fabricate a Tier 2c head. */
            CHECK(np2k_0530_cnt() == 0u && live->h1_pad75[0] == 0u,
                  "0530 cold body+legs rejected cnt=%u streak=%u",
                  np2k_0530_cnt(), live->h1_pad75[0]);
        }
    }

    /* (e) mode isolation: People (mode 2) and Vehicle (mode 4) never run it,
     * yet skip[3] stays unconditional on the NeuPro-S 0x20 completion. */
    for (i = 0u; i < 2u; i++) {
        live = np2k_0529_setup(c);
        c->np2k_dual.mode_2c94 = (i == 0u) ? 2u : 4u;
        np2k_0530_strong(bb, 0u);
        for (f = 0u; f < 3u; f++) np2k_0530_frame(bb, 4u, raw, 0u);
        CHECK(np2k_0530_cnt() == 0u && live->h1_pad75[0] == 0u &&
              live->h1_pad78 == 0u && fc[0x2733u] == 1u &&
              live->fuse.bird_last_eye_xy == 0u,
              "0530 mode isolation mode=%u cnt=%u streak=%u skip3=%u",
              c->np2k_dual.mode_2c94, np2k_0530_cnt(), live->h1_pad75[0],
              fc[0x2733u]);
    }

    /* (p2) pause > 500 ms: the first H3+H2 pair starts cold, the second
     * confirms. */
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    memset(raw, 0, sizeof(raw));
    np2k_0530_strong(bb, 0u);
    np2k_0530_frame(bb, 4u, raw, 0u);
    CHECK(live->h1_pad75[0] == 1u && np2k_0530_cnt() == 0u,
          "0530 pre-pause streak=%u cnt=%u", live->h1_pad75[0],
          np2k_0530_cnt());
    z8p_test_cv += 40000000ull; /* +640 ms @ 62.5 MHz > 500 ms */
    np2k_0530_frame(bb, 4u, raw, 0u);
    CHECK(live->h1_pad75[0] == 1u && np2k_0530_cnt() == 0u,
          "0530 post-pause first pair streak=%u cnt=%u", live->h1_pad75[0],
          np2k_0530_cnt());
    np2k_0530_frame(bb, 4u, raw, 0u);
    CHECK(live->h1_pad75[0] == 2u && np2k_0530_cnt() == 0u,
          "Rev14 0530 post-pause frame2 VERIFY streak=%u",
          live->h1_pad75[0]);
    np2k_0530_frame(bb, 4u, raw, 0u);
    CHECK(live->h1_pad75[0] == 3u && np2k_0530_b32(7u, 0x140u) == 1u &&
          np2k_0530_b32(6u, 0x140u) == 1u && np2k_0530_b32(11u, 0x140u) == 1u,
          "0530 post-pause confirm streak=%u body=%u head=%u eye=%u",
          live->h1_pad75[0], np2k_0530_b32(7u, 0x140u),
          np2k_0530_b32(6u, 0x140u), np2k_0530_b32(11u, 0x140u));

    /* (p3) Rev13 same-frame handshake replaces the old 25 ms freshness gate:
     * H3 first (done2=0) defers the count, H2 second relays the exact same
     * frame even after 43 ms. */
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    live->h1_pad75[1] = 5u;
    memset(raw, 0, sizeof(raw));
    np2k_0530_strong(bb, 0u);
    np2k_init_h3_frame();
    np2k_h3_boxes_arg(bb, 4u, h3_va);
    z8p_test_cv += 2687500ull; /* +43 ms @ 62.5 MHz */
    np2k_0530_h2_raw(raw, 0u, h2_va);
    CHECK(np2k_0530_cnt() > 0u && live->h1_pad75[1] == 4u,
          "0530 Order1 same-frame relay after 43ms cnt=%u gate=%u",
          np2k_0530_cnt(), live->h1_pad75[1]);

    /* (f) State 0 native eye present (cls 8 or 9 >= 800): 100% yield,
     * raw boxes untouched, warm gate armed, bird_last_eye_xy updated. */
    for (i = 0u; i < 2u; i++) {
        uint32_t rcls = (i == 0u) ? 8u : 9u;
        uint8_t *rp = g_np2k_ctx + Z8P_NP2K_BOX_1F_OFF;
        live = np2k_0529_setup(c);
        c->np2k_dual.mode_2c94 = 5u;
        np2k_0530_strong(bb, 0u);
        memset(raw, 0, sizeof(raw));
        np2k_v4_box(&raw[0], 120u, 80u, 8u, 8u, 900u, rcls);
        np2k_0530_frame(bb, 4u, raw, 1u);
        CHECK(np2k_0530_cnt() == 0u &&
              np2k_get16(rp + 0u) == 120u && np2k_get16(rp + 2u) == 80u &&
              np2k_get16(rp + 4u) == 8u && np2k_get16(rp + 6u) == 8u &&
              np2k_get32(rp + 8u) == rcls && np2k_get32(rp + 12u) == 900u &&
              live->h1_pad75[1] == 32u && live->h1_pad75[0] == 0u &&
              live->fuse.bird_last_eye_xy ==
                  (z8p_np2k_map_x(120u) | (z8p_np2k_map_y(80u) << 16)) &&
              live->fuse.bird_last_eye_score == 900u,
              "0530 State0 native eye cls=%u yield cnt=%u gate=%u xy=0x%x",
              rcls, np2k_0530_cnt(), live->h1_pad75[1],
              live->fuse.bird_last_eye_xy);
    }

    /* (f2) zero-size native eye (cls 8, score 900, w=h=0): must NOT trigger
     * State 0 yield; arms warm gate 32 and rescues immediately via skeleton. */
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    np2k_0530_strong(bb, 0u);
    memset(raw, 0, sizeof(raw));
    np2k_v4_box(&raw[0], 120u, 80u, 0u, 0u, 900u, 8u);
    np2k_0530_frame(bb, 4u, raw, 1u);
    CHECK(live->h1_pad75[1] == 32u &&
          np2k_0530_b32(7u, 0x140u) == 1u &&
          np2k_0530_b32(6u, 0x140u) == 1u &&
          np2k_0530_b32(11u, 0x140u) == 1u &&
          np2k_0530_b32(11u, 0x14u) == 860u &&
          live->fuse.bird_last_eye_xy ==
              (z8p_np2k_map_x(200u) | (z8p_np2k_map_y(100u) << 16)),
          "0530 zero-size raw eye rescue gate=%u b7=%u b6=%u b11=%u sc=%u xy=0x%x",
          live->h1_pad75[1], np2k_0530_b32(7u, 0x140u),
          np2k_0530_b32(6u, 0x140u), np2k_0530_b32(11u, 0x140u),
          np2k_0530_b32(11u, 0x14u), live->fuse.bird_last_eye_xy);

    /* (g) State 0 promote: native body/head without an eye. */
    /* g1: strong eye matching the native body -> bkt 11 880 + missing head,
     * no bkt 7 body. */
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    np2k_0530_strong(bb, 0u);
    memset(raw, 0, sizeof(raw));
    np2k_v4_box(&raw[0], 200u, 150u, 80u, 80u, 900u, 6u);
    np2k_0530_frame(bb, 4u, raw, 1u);
    CHECK(np2k_0530_b32(11u, 0x140u) == 1u &&
          np2k_0530_b32(11u, 0x14u) == 880u &&
          np2k_0530_b32(11u, 0x08u) == 40u &&
          np2k_0530_b32(11u, 0x0Cu) == 40u &&
          np2k_0530_b32(6u, 0x140u) == 1u &&
          np2k_0530_b32(6u, 0x14u) == 850u &&
          np2k_0530_b32(7u, 0x140u) == 0u &&
          live->h1_pad75[1] == 32u &&
          live->fuse.bird_last_eye_xy ==
              (z8p_np2k_map_x(200u) | (z8p_np2k_map_y(100u) << 16)),
          "0530 State0 promote eye cnt=%u sc=%u head=%u body=%u",
          np2k_0530_b32(11u, 0x140u), np2k_0530_b32(11u, 0x14u),
          np2k_0530_b32(6u, 0x140u), np2k_0530_b32(7u, 0x140u));

    /* g2: Rev13 removed the uncorroborated warm body-only eye fallback, so a
     * native body + lone 0x20 eye (no head/beak/crown) is NOT promoted. */
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    memset(bb, 0, sizeof(bb));
    np2k_v4_box(&bb[0], 200u, 100u, 8u, 8u, 270u, 0u);
    np2k_v4_box(&bb[1], 200u, 100u, 80u, 80u, 420u, 7u);
    memset(raw, 0, sizeof(raw));
    np2k_v4_box(&raw[0], 200u, 100u, 80u, 80u, 900u, 6u);
    np2k_0530_frame(bb, 2u, raw, 1u);
    CHECK(np2k_0530_cnt() == 0u && live->h1_pad75[1] == 32u &&
          live->fuse.bird_last_eye_xy == 0u,
          "0530 State0 uncorroborated eye rejected cnt=%u gate=%u",
          np2k_0530_cnt(), live->h1_pad75[1]);

    /* g3: eye outside the native bird's body/head -> not promoted. */
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    np2k_0530_strong(bb, 0u);
    memset(raw, 0, sizeof(raw));
    np2k_v4_box(&raw[0], 100u, 100u, 80u, 60u, 900u, 6u);
    np2k_0530_frame(bb, 4u, raw, 1u);
    CHECK(np2k_0530_cnt() == 0u && live->h1_pad75[1] == 32u &&
          live->fuse.bird_last_eye_xy == 0u,
          "0530 State0 eye outside native bird rejected cnt=%u",
          np2k_0530_cnt());

    /* g4: two native birds; the eye matches ONLY the second one -> still
     * promoted (bkt 11 cnt == 1). */
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    np2k_0530_strong(bb, 0u);
    memset(raw, 0, sizeof(raw));
    np2k_v4_box(&raw[0], 60u, 60u, 60u, 50u, 900u, 6u);
    np2k_v4_box(&raw[1], 200u, 150u, 80u, 80u, 900u, 6u);
    np2k_0530_frame(bb, 4u, raw, 2u);
    CHECK(np2k_0530_b32(11u, 0x140u) == 1u &&
          np2k_0530_b32(11u, 0x14u) == 880u &&
          np2k_0530_b32(7u, 0x140u) == 0u,
          "0530 State0 two-bird second match eye=%u sc=%u body=%u",
          np2k_0530_b32(11u, 0x140u), np2k_0530_b32(11u, 0x14u),
          np2k_0530_b32(7u, 0x140u));

    /* g5: native body + real skeleton head, no eye -> bkt 6 head only,
     * zero fake eye. */
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    memset(bb, 0, sizeof(bb));
    np2k_v4_box(&bb[0], 200u, 150u, 80u, 60u, 500u, 7u);
    np2k_v4_box(&bb[1], 200u, 110u, 36u, 36u, 460u, 1u);
    memset(raw, 0, sizeof(raw));
    np2k_v4_box(&raw[0], 200u, 150u, 80u, 60u, 900u, 6u);
    np2k_0530_frame(bb, 2u, raw, 1u);
    CHECK(np2k_0530_b32(6u, 0x140u) == 1u &&
          np2k_0530_b32(6u, 0x14u) == 850u &&
          np2k_0530_b32(11u, 0x140u) == 0u &&
          np2k_0530_b32(10u, 0x140u) == 0u &&
          np2k_0530_b32(7u, 0x140u) == 0u,
          "0530 State0 real head no eye head=%u eye=%u/%u body=%u",
          np2k_0530_b32(6u, 0x140u), np2k_0530_b32(10u, 0x140u),
          np2k_0530_b32(11u, 0x140u), np2k_0530_b32(7u, 0x140u));

    /* (h) warm miss (empty IPU-744 while h1_pad75[1] > 0): frame 1 rescue
     * bkt 7 + 6 + 11, plus the +0x144 cutoff clamp (0->500, 800->800,
     * 900->800). */
    for (i = 0u; i < 3u; i++) {
        uint16_t old = (i == 0u) ? 0u : ((i == 1u) ? 800u : 900u);
        uint16_t want = (i == 0u) ? 500u : 800u;
        live = np2k_0529_setup(c);
        c->np2k_dual.mode_2c94 = 5u;
        live->h1_pad75[1] = 45u;
        memset(raw, 0, sizeof(raw));
        np2k_0530_strong(bb, 0u);
        np2k_init_h3_frame();
        np2k_h3_boxes_arg(bb, 4u, h3_va);
        np2k_put16(fc + 0x60u + 6u * 0x148u + 0x144u, old);
        np2k_put16(fc + 0x60u + 7u * 0x148u + 0x144u, old);
        np2k_put16(fc + 0x60u + 11u * 0x148u + 0x144u, old);
        np2k_0530_h2_raw(raw, 0u, h2_va);
        CHECK(np2k_0530_b32(7u, 0x140u) == 1u &&
              np2k_0530_b32(6u, 0x140u) == 1u &&
              np2k_0530_b32(11u, 0x140u) == 1u &&
              np2k_0530_b32(7u, 0x14u) == 840u &&
              np2k_0530_b32(6u, 0x14u) == 850u &&
              np2k_0530_b32(11u, 0x14u) == 860u &&
              np2k_0530_b32(11u, 0x08u) == 40u &&
              np2k_0530_b32(11u, 0x0Cu) == 40u &&
              (np2k_0530_b32(7u, 0x144u) & 0xFFFFu) == want &&
              (np2k_0530_b32(6u, 0x144u) & 0xFFFFu) == want &&
              (np2k_0530_b32(11u, 0x144u) & 0xFFFFu) == want &&
              live->h1_pad75[0] == 0u,
              "0530 warm miss old=%u cutoff=%u/%u/%u", (unsigned)old,
              np2k_0530_b32(7u, 0x144u) & 0xFFFFu,
              np2k_0530_b32(6u, 0x144u) & 0xFFFFu,
              np2k_0530_b32(11u, 0x144u) & 0xFFFFu);
    }

    /* (i) native IPU-744 raw Bird warm gate at H2 with h2_arg == 0. */
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    put32le(g_np2k_ctx + Z8P_NP2K_IS_NP2K_1F_OFF, 0u);
    np2k_put64(g_np2k_ctx + Z8P_NP2K_DESC_1F_OFF, NP2K_ARENA_VA_T);
    put32le(g_np2k_arena + 0x40u, 5u);
    put32le(g_np2k_ctx + Z8P_NP2K_BOX_1F_OFF + 8u, 5u);
    put32le(g_np2k_ctx + Z8P_NP2K_BOX_1F_OFF + 12u, 999u);
    for (i = 0u; i < 4u; i++) {
        uint32_t base = Z8P_NP2K_BOX_1F_OFF + 16u * (i + 1u);
        put32le(g_np2k_ctx + base + 8u, i + 6u);
        put32le(g_np2k_ctx + base + 12u, 799u);
    }
    z8p_h2_people_capture(0ull);
    CHECK(live->h1_pad75[1] == 0u,
          "0530 IPU-744 raw all<800 gate=%u", live->h1_pad75[1]);
    put32le(g_np2k_ctx + Z8P_NP2K_BOX_1F_OFF + 16u + 12u, 900u);
    z8p_h2_people_capture(0ull);
    CHECK(live->h1_pad75[1] == 32u,
          "0530 IPU-744 raw bird>=800 gate=%u", live->h1_pad75[1]);
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    put32le(g_np2k_ctx + Z8P_NP2K_IS_NP2K_1F_OFF, 0u);
    np2k_put64(g_np2k_ctx + Z8P_NP2K_DESC_1F_OFF, NP2K_ARENA_VA_T);
    put32le(g_np2k_arena + 0x40u, 1u);
    put32le(g_np2k_ctx + Z8P_NP2K_BOX_1F_OFF + 8u, 7u);
    put32le(g_np2k_ctx + Z8P_NP2K_BOX_1F_OFF + 12u, 800u);
    np2k_put16(g_np2k_ctx + Z8P_NP2K_THR_1F_OFF + 7u * 2u, 0u);
    z8p_h2_people_capture(0ull);
    CHECK(live->h1_pad75[1] == 32u,
          "0530 IPU-744 zero-thr fallback gate=%u", live->h1_pad75[1]);

    /* (i2) warm gate expiry: H1 mode!=5, stale cv_20. */
    live = np2k_0529_setup(c);
    live->h1_pad75[0] = 7u;
    live->h1_pad75[1] = 45u;
    put32le(g_np2k_arena + 0x1000u + 0x2C94u, 2u);
    z8p_h1_safe_launch(Z8P_NP2K_CTX_STATE_VA, Z8P_NP2K_FRAME_LO_VA);
    CHECK(live->h1_pad75[0] == 0u && live->h1_pad75[1] == 0u,
          "0530 H1 mode!=5 pads=%u/%u", live->h1_pad75[0],
          live->h1_pad75[1]);
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    memset(bb, 0, sizeof(bb));
    np2k_init_h3_frame();
    np2k_h3_boxes_arg(bb, 0u, h3_va);
    live->h1_pad75[0] = 9u;
    live->h1_pad75[1] = 45u;
    z8p_test_cv += 40000000ull;
    np2k_init_h3_frame();
    np2k_h3_boxes_arg(bb, 0u, h3_va);
    CHECK(live->h1_pad75[0] == 0u && live->h1_pad75[1] == 0u,
          "0530 stale cv_20 pads=%u/%u", live->h1_pad75[0],
          live->h1_pad75[1]);

    /* (i3) H3 empty frame keeps the warm gate; the H2 entry decrements it
     * one Bird frame at a time. */
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    memset(bb, 0, sizeof(bb));
    memset(raw, 0, sizeof(raw));
    live->h1_pad75[1] = 5u;
    np2k_init_h3_frame();
    np2k_h3_boxes_arg(bb, 0u, h3_va);
    CHECK(live->h1_pad75[1] == 5u && live->h1_pad75[0] == 0u,
          "0530 H3 empty keeps gate=%u", live->h1_pad75[1]);
    np2k_0530_h2_raw(raw, 0u, h2_va);
    CHECK(live->h1_pad75[1] == 4u, "0530 H2 empty fade1=%u",
          live->h1_pad75[1]);
    np2k_0530_h2_raw(raw, 0u, h2_va);
    CHECK(live->h1_pad75[1] == 3u && live->h1_pad75[0] == 0u,
          "0530 H2 empty fade2=%u", live->h1_pad75[1]);

    /* (j) cold FP never arms the warm gate nor unlocks 250/220 floors. */
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    memset(bb, 0, sizeof(bb));
    memset(raw, 0, sizeof(raw));
    np2k_v4_box(&bb[0], 200u, 100u, 8u, 8u, 270u, 0u);
    np2k_v4_box(&bb[1], 203u, 96u, 10u, 10u, 230u, 3u);
    for (f = 0u; f < 3u; f++) np2k_0530_frame(bb, 2u, raw, 0u);
    CHECK(np2k_0530_cnt() == 0u && live->h1_pad75[1] == 0u &&
          live->h1_pad75[0] == 0u,
          "0530 cold 270/230 cnt=%u gate=%u streak=%u",
          np2k_0530_cnt(), live->h1_pad75[1], live->h1_pad75[0]);

    /* (k) cold Tier 2c support floors reject. */
    {
        static const struct {
            uint16_t bsc, pcls, psc, py;
        } rc[4] = {
            {425u, 6u, 360u, 146u},
            {440u, 5u, 325u, 175u},
            {440u, 6u, 340u, 146u},
            {440u, 1u, 230u, 110u},
        };
        for (i = 0u; i < 4u; i++) {
            live = np2k_0529_setup(c);
            c->np2k_dual.mode_2c94 = 5u;
            memset(bb, 0, sizeof(bb));
            memset(raw, 0, sizeof(raw));
            np2k_v4_box(&bb[0], 200u, 150u, 80u, 60u, rc[i].bsc, 7u);
            np2k_v4_box(&bb[1], 200u, rc[i].py, 20u, 10u, rc[i].psc,
                        rc[i].pcls);
            for (f = 0u; f < 2u; f++) np2k_0530_frame(bb, 2u, raw, 0u);
            CHECK(np2k_0530_cnt() == 0u,
                  "0530 cold T2c reject case=%u cnt=%u", i, np2k_0530_cnt());
        }
    }

    /* (l) only a clearly inverted tail flips the head below body center.
     * Rev13 keeps Tier 2c warm-only, so this path needs warm_bird != 0. */
    for (i = 0u; i < 2u; i++) {
        uint32_t ty = (i == 0u) ? 146u : 135u;
        uint32_t wy = (i == 0u) ? 135u : 165u;
        live = np2k_0529_setup(c);
        c->np2k_dual.mode_2c94 = 5u;
        live->h1_pad75[1] = 45u;
        memset(bb, 0, sizeof(bb));
        memset(raw, 0, sizeof(raw));
        np2k_v4_box(&bb[0], 200u, 150u, 80u, 60u, 440u, 7u);
        np2k_v4_box(&bb[1], 200u, ty, 20u, 10u, 360u, 6u);
        for (f = 0u; f < 2u; f++) np2k_0530_frame(bb, 2u, raw, 0u);
        CHECK(np2k_0530_b32(7u, 0x140u) == 1u &&
              np2k_0530_b32(6u, 0x140u) == 1u &&
              np2k_0530_b32(6u, 0x04u) == wy * 5u &&
              np2k_0530_b32(6u, 0x14u) == 810u &&
              np2k_0530_b32(7u, 0x14u) == 840u,
              "0530 tail case=%u head_y=%u head_sc=%u body_sc=%u", i,
              np2k_0530_b32(6u, 0x04u), np2k_0530_b32(6u, 0x14u),
              np2k_0530_b32(7u, 0x14u));
    }

    /* (m) Rev13 removed the uncorroborated warm body-only eye fallback: it
     * must reject; a Tier 2 head still yields; a wing never corroborates. */
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    live->h1_pad75[1] = 45u;
    memset(bb, 0, sizeof(bb));
    memset(raw, 0, sizeof(raw));
    np2k_v4_box(&bb[0], 200u, 100u, 8u, 8u, 270u, 0u);
    np2k_v4_box(&bb[1], 200u, 100u, 80u, 80u, 420u, 7u);
    np2k_0530_frame(bb, 2u, raw, 0u);
    CHECK(np2k_0530_cnt() == 0u,
          "0530 warm body-only eye rejected cnt=%u",
          np2k_0530_cnt());
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    live->h1_pad75[1] = 45u;
    memset(bb, 0, sizeof(bb));
    np2k_v4_box(&bb[0], 200u, 100u, 8u, 8u, 270u, 0u);
    np2k_v4_box(&bb[1], 200u, 100u, 80u, 80u, 420u, 7u);
    np2k_v4_box(&bb[2], 240u, 140u, 20u, 20u, 400u, 1u);
    np2k_0530_frame(bb, 3u, raw, 0u);
    CHECK(np2k_0530_b32(7u, 0x140u) == 1u &&
          np2k_0530_b32(6u, 0x140u) == 1u &&
          np2k_0530_b32(6u, 0x14u) == 850u &&
          np2k_0530_b32(10u, 0x140u) == 0u &&
          np2k_0530_b32(11u, 0x140u) == 0u,
          "0530 warm eye yields to T2a head=%u eye=%u/%u",
          np2k_0530_b32(6u, 0x14u), np2k_0530_b32(10u, 0x140u),
          np2k_0530_b32(11u, 0x140u));
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    live->h1_pad75[1] = 45u;
    memset(bb, 0, sizeof(bb));
    np2k_v4_box(&bb[0], 200u, 100u, 8u, 8u, 270u, 0u);
    np2k_v4_box(&bb[1], 200u, 100u, 80u, 80u, 420u, 7u);
    np2k_v4_box(&bb[2], 240u, 140u, 10u, 10u, 300u, 3u);
    for (f = 0u; f < 2u; f++) np2k_0530_frame(bb, 3u, raw, 0u);
    CHECK(np2k_0530_b32(7u, 0x140u) == 1u &&
          np2k_0530_b32(6u, 0x140u) == 1u &&
          np2k_0530_b32(6u, 0x14u) == 810u &&
          np2k_0530_b32(10u, 0x140u) == 0u &&
          np2k_0530_b32(11u, 0x140u) == 0u,
          "0530 warm eye yields to T2c head=%u eye=%u/%u",
          np2k_0530_b32(6u, 0x14u), np2k_0530_b32(10u, 0x140u),
          np2k_0530_b32(11u, 0x140u));
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    live->h1_pad75[1] = 45u;
    memset(bb, 0, sizeof(bb));
    np2k_v4_box(&bb[0], 200u, 100u, 8u, 8u, 270u, 0u);
    np2k_v4_box(&bb[1], 200u, 100u, 80u, 80u, 420u, 7u);
    np2k_v4_box(&bb[2], 200u, 100u, 30u, 20u, 360u, 4u);
    for (f = 0u; f < 2u; f++) np2k_0530_frame(bb, 3u, raw, 0u);
    CHECK(np2k_0530_cnt() == 0u, "0530 warm wing eye reject cnt=%u",
          np2k_0530_cnt());

    /* (n) cold streak anchor stays on body center across tier flicker. */
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    memset(bb, 0, sizeof(bb));
    memset(raw, 0, sizeof(raw));
    np2k_0530_strong(bb, 0u);
    np2k_0530_frame(bb, 4u, raw, 0u);
    CHECK(live->h1_pad75[0] == 1u &&
          live->h1_pad78 == (200u | (150u << 16)) && np2k_0530_cnt() == 0u,
          "0530 cold tier1 anchor streak=%u xy=0x%x", live->h1_pad75[0],
          live->h1_pad78);
    memset(bb, 0, sizeof(bb));
    np2k_v4_box(&bb[0], 200u, 110u, 36u, 36u, 460u, 1u);
    np2k_v4_box(&bb[1], 200u, 150u, 80u, 60u, 500u, 7u);
    np2k_v4_box(&bb[2], 200u, 180u, 20u, 10u, 360u, 6u);
    np2k_0530_frame(bb, 3u, raw, 0u);
    CHECK(live->h1_pad75[0] == 2u &&
          live->h1_pad78 == (200u | (150u << 16)) &&
          np2k_0530_cnt() == 0u,
          "Rev14 0530 cold tier2 anchor frame2 hold streak=%u xy=0x%x",
          live->h1_pad75[0], live->h1_pad78);
    np2k_0530_frame(bb, 3u, raw, 0u);
    CHECK(live->h1_pad75[0] == 3u &&
          live->h1_pad78 == (200u | (150u << 16)) &&
          np2k_0530_b32(7u, 0x140u) == 1u,
          "0530 cold tier2 anchor streak=%u xy=0x%x body=%u",
          live->h1_pad75[0], live->h1_pad78, np2k_0530_b32(7u, 0x140u));

    /* (o) warm eye=360 + part=230 scores 810, never 920. */
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    live->h1_pad75[1] = 45u;
    memset(bb, 0, sizeof(bb));
    memset(raw, 0, sizeof(raw));
    np2k_v4_box(&bb[0], 200u, 100u, 8u, 8u, 360u, 0u);
    np2k_v4_box(&bb[1], 203u, 96u, 10u, 10u, 230u, 3u);
    np2k_0530_frame(bb, 2u, raw, 0u);
    CHECK(np2k_0530_b32(7u, 0x140u) == 1u &&
          np2k_0530_b32(6u, 0x140u) == 1u &&
          np2k_0530_b32(11u, 0x140u) == 1u &&
          np2k_0530_b32(7u, 0x14u) == 810u &&
          np2k_0530_b32(6u, 0x14u) == 810u &&
          np2k_0530_b32(11u, 0x14u) == 810u &&
          live->h1_pad75[0] == 0u,
          "0530 warm 360/230 body=%u head=%u eye=%u",
          np2k_0530_b32(7u, 0x14u), np2k_0530_b32(6u, 0x14u),
          np2k_0530_b32(11u, 0x14u));

    /* (q1) downstream: Mode 1 native P4 eye -> 100% yield, coordinates
     * untouched, bird_last_eye_xy refreshed to the native eye. */
    ex = z8p_np2k_map_x(186u);
    ey = z8p_np2k_map_y(121u);
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    memset(bb, 0, sizeof(bb));
    np2k_v4_box(&bb[0], 186u, 121u, 8u, 8u, 520u, 0u);
    np2k_v4_box(&bb[1], 190u, 116u, 10u, 10u, 450u, 3u);
    np2k_h3_boxes(bb, 2u);
    r = np2k_0530_bird_rec(1u, ++seq, ex + 200u, ey, 80u);
    rec = r + 0x10u;
    got = z8p_np2k_bird_fuse(c, r);
    CHECK(got == 0 && np2k_get16(rec + 0x74u) == ex + 200u &&
          np2k_get16(rec + 0x76u) == ey &&
          live->fuse.bird_last_eye_xy == ((ex + 200u) | (ey << 16)) &&
          live->bird_last_eye_cv != 0u,
          "0530 mode1 P4 native yield ret=%d xy=%u,%u eye=0x%x", got,
          np2k_get16(rec + 0x74u), np2k_get16(rec + 0x76u),
          live->fuse.bird_last_eye_xy);

    /* (q2) downstream: Mode 2 tight P3 eye (<= 220) -> 100% yield, box
     * untouched, bird_last_eye_xy refreshed to the native P3 centre. */
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    memset(bb, 0, sizeof(bb));
    np2k_v4_box(&bb[0], 186u, 121u, 8u, 8u, 520u, 0u);
    np2k_v4_box(&bb[1], 190u, 116u, 10u, 10u, 450u, 3u);
    np2k_h3_boxes(bb, 2u);
    r = np2k_0530_bird_rec(2u, ++seq, ex + 200u, ey, 80u);
    rec = r + 0x10u;
    got = z8p_np2k_bird_fuse(c, r);
    CHECK(got == 0 && np2k_get16(rec + 0x60u) == ex + 200u &&
          np2k_get16(rec + 0x62u) == ey &&
          live->fuse.bird_last_eye_xy == ((ex + 200u) | (ey << 16)) &&
          live->bird_last_eye_cv != 0u,
          "0530 mode2 tight P3 native yield ret=%d xy=%u,%u eye=0x%x", got,
          np2k_get16(rec + 0x60u), np2k_get16(rec + 0x62u),
          live->fuse.bird_last_eye_xy);

    /* (q3) Rev7: a live P3 yields regardless of width.  Even with a fresh
     * ipu760_last_cv nothing is refined; the P3 keeps steering AF. */
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    memset(bb, 0, sizeof(bb));
    np2k_v4_box(&bb[0], 186u, 121u, 8u, 8u, 520u, 0u);
    np2k_v4_box(&bb[1], 190u, 116u, 10u, 10u, 450u, 3u);
    np2k_h3_boxes(bb, 2u);
    r = np2k_new_result(0x100000u, 2u, ++seq);
    rec = r + 0x10u;
    put32le(r + 0x08u, 0x00010101u);
    put32le(rec + 0x10u, 2u);
    put32le(rec + 0x14u, 1u);
    put32le(rec + 0x18u, 1u);
    put32le(rec + 0x1Cu, 900u);
    np2k_part(rec, 3u, ex + 200u, ey, 260u, 160u, 800u, 0u);
    got = z8p_np2k_bird_fuse(c, r);
    CHECK(got == 0 && np2k_get16(rec + 0x60u) == ex + 200u &&
          np2k_get16(rec + 0x62u) == ey &&
          live->fuse.bird_last_eye_xy == ((ex + 200u) | (ey << 16)),
          "0530 large live P3 yields ret=%d xy=%u,%u", got,
          np2k_get16(rec + 0x60u), np2k_get16(rec + 0x62u));
    live->ipu760_last_cv = z8p_test_cv;
    r = np2k_new_result(0x100000u, 2u, ++seq);
    rec = r + 0x10u;
    put32le(r + 0x08u, 0x00010101u);
    put32le(rec + 0x10u, 2u);
    put32le(rec + 0x14u, 1u);
    put32le(rec + 0x18u, 1u);
    put32le(rec + 0x1Cu, 900u);
    np2k_part(rec, 3u, ex + 200u, ey, 260u, 160u, 800u, 0u);
    got = z8p_np2k_bird_fuse(c, r);
    CHECK(got == 0 && live->fuse.bird_reject_gate == 0u &&
          np2k_get16(rec + 0x60u) == ex + 200u,
          "0530 large live P3 ignores ipu760 gate ret=%d rejects=%u", got,
          live->fuse.bird_reject_gate);

    /* Body-only P0 (mode 2) with fresh ipu760 still refines to the eye. */
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    memset(bb, 0, sizeof(bb));
    np2k_v4_box(&bb[0], 192u, 110u, 10u, 10u, 500u, 3u); /* crown */
    np2k_v4_box(&bb[1], 192u, 140u, 80u, 60u, 500u, 7u); /* body  */
    np2k_h3_boxes(bb, 2u);
    live->ipu760_last_cv = z8p_test_cv;
    r = np2k_new_result(0x100000u, 2u, ++seq);
    rec = r + 0x10u;
    put32le(r + 0x08u, 0x00010101u);
    put32le(rec + 0x10u, 2u);
    put32le(rec + 0x14u, 1u);
    put32le(rec + 0x18u, 1u);
    put32le(rec + 0x1Cu, 900u);
    np2k_part(rec, 0u, 4128u, 2752u, 400u, 300u, 900u, 0u);
    got = z8p_np2k_bird_fuse(c, r);
    CHECK(got == 1 && np2k_get16(rec + 0x60u) == z8p_np2k_map_x(192u) &&
          np2k_get16(rec + 0x62u) == z8p_np2k_map_y(110u),
          "0530 body-only P0 fresh ipu760 refines ret=%d xy=%u,%u",
          got, np2k_get16(rec + 0x60u), np2k_get16(rec + 0x62u));

    /* Body-only P1_ANIMAL (mode 1) with fresh ipu760 still refines. */
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    memset(bb, 0, sizeof(bb));
    np2k_v4_box(&bb[0], 192u, 110u, 10u, 10u, 500u, 3u);
    np2k_v4_box(&bb[1], 192u, 140u, 80u, 60u, 500u, 7u);
    np2k_h3_boxes(bb, 2u);
    live->ipu760_last_cv = z8p_test_cv;
    r = np2k_v4_bird_result();
    rec = r + 0x10u;
    got = z8p_np2k_bird_fuse(c, r);
    CHECK(got == 1, "0530 body-only P1_ANIMAL fresh ipu760 refines ret=%d",
          got);

    /* (q4) Rev7: a small live P3 (21x22, below the 32 px P3 activation
     * floor) with a live P0 body still yields; the P3 is never overwritten
     * and bird_last_eye_xy follows the P3 centre. */
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    memset(bb, 0, sizeof(bb));
    np2k_v4_box(&bb[0], 186u, 121u, 8u, 8u, 520u, 0u);
    np2k_v4_box(&bb[1], 190u, 116u, 10u, 10u, 450u, 3u);
    np2k_h3_boxes(bb, 2u);
    r = np2k_new_result(0x100000u, 2u, ++seq);
    rec = r + 0x10u;
    put32le(r + 0x08u, 0x00010101u);
    put32le(rec + 0x10u, 2u);
    put32le(rec + 0x14u, 1u);
    put32le(rec + 0x18u, 1u);
    put32le(rec + 0x1Cu, 900u);
    np2k_part(rec, 0u, 4128u, 2752u, 400u, 300u, 900u, 0u); /* live P0 */
    np2k_part(rec, 3u, 2000u, 1500u, 21u, 22u, 800u, 0u);   /* small P3 */
    got = z8p_np2k_bird_fuse(c, r);
    CHECK(got == 0 && np2k_get16(rec + 0x60u) == 2000u &&
          np2k_get16(rec + 0x62u) == 1500u &&
          np2k_get16(rec + 0x64u) == 21u &&
          np2k_get16(rec + 0x66u) == 22u &&
          np2k_get16(rec + 0x6Au) == 0u &&
          live->fuse.bird_last_eye_xy == (2000u | (1500u << 16)) &&
          live->bird_last_eye_cv != 0u &&
          live->fuse.bird_reject_gate == 0u,
          "0530 small live P3 yields ret=%d P3=%ux%u eye=0x%x", got,
          np2k_get16(rec + 0x64u), np2k_get16(rec + 0x66u),
          live->fuse.bird_last_eye_xy);

    /* (q5a) Rev7: flagged stale P3 (400x300, flag==1) with a live P0 and a
     * fresh 0x20 Tier-1 eye reloads the anchor from P0 and promotes the eye
     * into P3 with flag cleared. */
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    memset(bb, 0, sizeof(bb));
    np2k_v4_box(&bb[0], 186u, 121u, 8u, 8u, 520u, 0u);   /* eye   */
    np2k_v4_box(&bb[1], 190u, 116u, 10u, 10u, 450u, 3u); /* crown */
    np2k_h3_boxes(bb, 2u);
    r = np2k_new_result(0x100000u, 2u, ++seq);
    rec = r + 0x10u;
    put32le(r + 0x08u, 0x00010101u);
    put32le(rec + 0x10u, 2u);
    put32le(rec + 0x14u, 1u);
    put32le(rec + 0x18u, 1u);
    put32le(rec + 0x1Cu, 900u);
    np2k_part(rec, 0u, 4128u, 2752u, 400u, 300u, 900u, 0u); /* live P0 */
    np2k_part(rec, 3u, 2000u, 1500u, 400u, 300u, 800u, 1u); /* stale P3 */
    got = z8p_np2k_bird_fuse(c, r);
    CHECK(got == 1 && live->fuse.bird_promote_p3 == 1u,
          "0530 flagged P3 promotes from live P0 ret=%d promote=%u", got,
          live->fuse.bird_promote_p3);
    CHECK(np2k_get16(rec + 0x60u) == z8p_np2k_map_x(186u) &&
          np2k_get16(rec + 0x62u) == z8p_np2k_map_y(121u) &&
          np2k_get16(rec + 0x64u) == ((400u * 115u + 128u) >> 8) &&
          np2k_get16(rec + 0x66u) == ((300u * 128u + 128u) >> 8) &&
          np2k_get16(rec + 0x68u) == 900u &&
          np2k_get16(rec + 0x6Au) == 0u,
          "0530 promoted P3 %u,%u %ux%u sc=%u flag=%u",
          np2k_get16(rec + 0x60u), np2k_get16(rec + 0x62u),
          np2k_get16(rec + 0x64u), np2k_get16(rec + 0x66u),
          np2k_get16(rec + 0x68u), np2k_get16(rec + 0x6Au));

    /* (q5b) Rev7: a flagged stale P3 with NO live P0 (zero size) is rejected
     * and the record is left untouched. */
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    memset(bb, 0, sizeof(bb));
    np2k_v4_box(&bb[0], 186u, 121u, 8u, 8u, 520u, 0u);
    np2k_v4_box(&bb[1], 190u, 116u, 10u, 10u, 450u, 3u);
    np2k_h3_boxes(bb, 2u);
    r = np2k_new_result(0x100000u, 2u, ++seq);
    rec = r + 0x10u;
    put32le(r + 0x08u, 0x00010101u);
    put32le(rec + 0x10u, 2u);
    put32le(rec + 0x14u, 1u);
    put32le(rec + 0x18u, 1u);
    put32le(rec + 0x1Cu, 900u);
    np2k_part(rec, 0u, 0u, 0u, 0u, 0u, 0u, 0u);             /* no live P0 */
    np2k_part(rec, 3u, 2000u, 1500u, 400u, 300u, 800u, 1u); /* stale P3 */
    got = z8p_np2k_bird_fuse(c, r);
    CHECK(got == 0 && live->fuse.bird_promote_p3 == 0u &&
          np2k_get16(rec + 0x60u) == 2000u &&
          np2k_get16(rec + 0x62u) == 1500u &&
          np2k_get16(rec + 0x64u) == 400u &&
          np2k_get16(rec + 0x66u) == 300u &&
          np2k_get16(rec + 0x6Au) == 1u,
          "0530 flagged P3 no live P0 leaves record untouched ret=%d", got);

    /* (q5c) Rev7: flagged P0 (flag==1) is not a live anchor either. */
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    memset(bb, 0, sizeof(bb));
    np2k_v4_box(&bb[0], 186u, 121u, 8u, 8u, 520u, 0u);
    np2k_v4_box(&bb[1], 190u, 116u, 10u, 10u, 450u, 3u);
    np2k_h3_boxes(bb, 2u);
    r = np2k_new_result(0x100000u, 2u, ++seq);
    rec = r + 0x10u;
    put32le(r + 0x08u, 0x00010101u);
    put32le(rec + 0x10u, 2u);
    put32le(rec + 0x14u, 1u);
    put32le(rec + 0x18u, 1u);
    put32le(rec + 0x1Cu, 900u);
    np2k_part(rec, 0u, 4000u, 2600u, 400u, 300u, 900u, 1u); /* flagged P0 */
    np2k_part(rec, 3u, 2000u, 1500u, 400u, 300u, 800u, 1u); /* stale P3 */
    got = z8p_np2k_bird_fuse(c, r);
    CHECK(got == 0 && live->fuse.bird_promote_p3 == 0u &&
          np2k_get16(rec + 0x60u) == 2000u &&
          np2k_get16(rec + 0x62u) == 1500u &&
          np2k_get16(rec + 0x6Au) == 1u,
          "0530 flagged P3 + flagged P0 rejected ret=%d", got);

    /* Rev7: the active mode==1 frame latches the prototype; inactive mode==1
     * placeholders (type 7 / cls 6 / valid 0) are rejected with NO Case 2
     * synthetic bridge. */
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    memset(bb, 0, sizeof(bb));
    np2k_v4_box(&bb[0], 212u, 121u, 8u, 8u, 520u, 0u);
    np2k_v4_box(&bb[1], 218u, 121u, 8u, 8u, 600u, 2u);
    np2k_h3_boxes(bb, 2u);
    r = np2k_new_result(0x100000u, 1u, ++seq);
    put32le(r + 0x08u, 0x00010101u);
    rec = r + 0x10u;
    put32le(rec + 0x10u, 2u);
    put32le(rec + 0x14u, 2u);
    put32le(rec + 0x18u, 1u);
    put32le(rec + 0x1Cu, 880u);
    np2k_part(rec, 0u, 4000u, 2600u, 500u, 400u, 880u, 0u);
    np2k_part(rec, 4u, 0u, 0u, 0u, 0u, 0u, 1u);
    got = z8p_np2k_bird_fuse(c, r);
    CHECK(got == 1 && live->saved_bird_valid == 1u &&
          live->saved_bird_mode == 1u,
          "0530 mode1 prototype latch ret=%d valid=%u mode=%u", got,
          live->saved_bird_valid, live->saved_bird_mode);
    np2k_h3_boxes(bb, 2u);
    live->ipu760_last_cv = z8p_test_cv;
    r = np2k_new_result(0x100000u, 1u, ++seq);
    put32le(r + 0x10u + 0x10u, 7u);
    put32le(r + 0x10u + 0x14u, 6u);
    put32le(r + 0x10u + 0x18u, 0u);
    got = z8p_np2k_bird_fuse(c, r);
    CHECK(got == 0 && live->saved_bird_bridge_run == 0u &&
          np2k_get32(r + 0x10u + 0x10u) == 7u &&
          np2k_get32(r + 0x10u + 0x14u) == 6u,
          "0530 inactive mode1 placeholder rejected ret=%d run=%u", got,
          live->saved_bird_bridge_run);
    np2k_h3_boxes(bb, 2u);
    z8p_test_cv += 4375000ull; /* +70 ms @ 62.5 MHz > 65 ms */
    r = np2k_new_result(0x100000u, 1u, ++seq);
    put32le(r + 0x10u + 0x10u, 7u);
    put32le(r + 0x10u + 0x14u, 6u);
    put32le(r + 0x10u + 0x18u, 0u);
    got = z8p_np2k_bird_fuse(c, r);
    CHECK(got == 0 && live->saved_bird_bridge_run == 0u,
          "0530 inactive mode1 placeholder still rejected ret=%d run=%u",
          got, live->saved_bird_bridge_run);

    /* ---- Rev10: warm spatial lock proximity gate + border filter -------- */
    /* Rev10-1: warm near target accepted on frame 1 and re-locks. */
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    memset(bb, 0, sizeof(bb));
    memset(raw, 0, sizeof(raw));
    np2k_v4_box(&raw[0], 200u, 150u, 80u, 60u, 900u, 6u);
    np2k_0530_frame(bb, 0u, raw, 1u);
    CHECK(live->h1_pad75[1] == 32u &&
          live->h1_pad78 == (200u | (150u << 16)),
          "Rev10-1 warm arm gate=%u xy=0x%x", live->h1_pad75[1],
          live->h1_pad78);
    memset(raw, 0, sizeof(raw));
    memset(bb, 0, sizeof(bb));
    np2k_v4_box(&bb[0], 220u, 90u, 8u, 8u, 520u, 0u);    /* eye   */
    np2k_v4_box(&bb[1], 223u, 86u, 10u, 10u, 420u, 3u);  /* crown */
    np2k_v4_box(&bb[2], 220u, 88u, 30u, 30u, 450u, 1u);  /* head  */
    np2k_v4_box(&bb[3], 220u, 140u, 80u, 80u, 500u, 7u); /* body  */
    np2k_0530_frame(bb, 4u, raw, 0u);
    /* Rev13: warm injection never overwrites h1_pad78; it stays pinned to
     * the last native position. */
    CHECK(np2k_0530_cnt() > 0u && live->h1_pad75[0] == 0u &&
          live->h1_pad78 == (200u | (150u << 16)),
          "Rev10-1 warm near frame1 cnt=%u streak=%u xy=0x%x",
          np2k_0530_cnt(), live->h1_pad75[0], live->h1_pad78);

    /* Rev10-2: warm far clutter rejected on frames 1, 2 and 3. */
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    memset(bb, 0, sizeof(bb));
    memset(raw, 0, sizeof(raw));
    np2k_v4_box(&raw[0], 100u, 120u, 80u, 60u, 900u, 6u);
    np2k_0530_frame(bb, 0u, raw, 1u);
    CHECK(live->h1_pad78 == (100u | (120u << 16)),
          "Rev10-2 warm arm xy=0x%x", live->h1_pad78);
    memset(raw, 0, sizeof(raw));
    np2k_v4_box(&bb[0], 320u, 70u, 8u, 8u, 520u, 0u);    /* far eye   */
    np2k_v4_box(&bb[1], 323u, 66u, 10u, 10u, 420u, 3u);  /* far crown */
    np2k_v4_box(&bb[2], 320u, 68u, 30u, 30u, 450u, 1u);  /* far head  */
    np2k_v4_box(&bb[3], 320u, 120u, 80u, 60u, 500u, 7u); /* far body  */
    for (f = 0u; f < 3u; f++) np2k_0530_frame(bb, 4u, raw, 0u);
    CHECK(np2k_0530_cnt() == 0u && live->h1_pad75[0] == 0u &&
          live->h1_pad78 == (100u | (120u << 16)),
          "Rev10-2 warm far reject cnt=%u streak=%u xy=0x%x",
          np2k_0530_cnt(), live->h1_pad75[0], live->h1_pad78);

    /* Rev10-3: clutter -> empty 0x20 frame -> clutter while warm. */
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    memset(bb, 0, sizeof(bb));
    memset(raw, 0, sizeof(raw));
    np2k_v4_box(&raw[0], 100u, 120u, 80u, 60u, 900u, 6u);
    np2k_0530_frame(bb, 0u, raw, 1u);
    memset(raw, 0, sizeof(raw));
    np2k_v4_box(&bb[0], 320u, 70u, 8u, 8u, 520u, 0u);
    np2k_v4_box(&bb[1], 323u, 66u, 10u, 10u, 420u, 3u);
    np2k_v4_box(&bb[2], 320u, 68u, 30u, 30u, 450u, 1u);
    np2k_v4_box(&bb[3], 320u, 120u, 80u, 60u, 500u, 7u);
    np2k_0530_frame(bb, 4u, raw, 0u);
    CHECK(np2k_0530_cnt() == 0u &&
          live->h1_pad78 == (100u | (120u << 16)),
          "Rev10-3 clutter1 cnt=%u xy=0x%x", np2k_0530_cnt(),
          live->h1_pad78);
    memset(bb, 0, sizeof(bb));
    np2k_0530_frame(bb, 0u, raw, 0u);
    CHECK(np2k_0530_cnt() == 0u &&
          live->h1_pad78 == (100u | (120u << 16)),
          "Rev10-3 empty cnt=%u xy=0x%x", np2k_0530_cnt(),
          live->h1_pad78);
    np2k_v4_box(&bb[0], 320u, 70u, 8u, 8u, 520u, 0u);
    np2k_v4_box(&bb[1], 323u, 66u, 10u, 10u, 420u, 3u);
    np2k_v4_box(&bb[2], 320u, 68u, 30u, 30u, 450u, 1u);
    np2k_v4_box(&bb[3], 320u, 120u, 80u, 60u, 500u, 7u);
    np2k_0530_frame(bb, 4u, raw, 0u);
    CHECK(np2k_0530_cnt() == 0u &&
          live->h1_pad78 == (100u | (120u << 16)),
          "Rev10-3 clutter2 cnt=%u xy=0x%x", np2k_0530_cnt(),
          live->h1_pad78);

    /* Rev10-4: near low-score bird beats far high-score clutter. */
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    memset(bb, 0, sizeof(bb));
    memset(raw, 0, sizeof(raw));
    np2k_v4_box(&raw[0], 100u, 120u, 80u, 60u, 900u, 6u);
    np2k_0530_frame(bb, 0u, raw, 1u);
    memset(raw, 0, sizeof(raw));
    memset(bb, 0, sizeof(bb));
    np2k_v4_box(&bb[0], 100u, 70u, 8u, 8u, 280u, 0u);    /* near eye   */
    np2k_v4_box(&bb[1], 103u, 66u, 10u, 10u, 240u, 3u);  /* near crown */
    np2k_v4_box(&bb[2], 100u, 120u, 120u, 120u, 500u, 7u); /* near body  */
    np2k_v4_box(&bb[3], 320u, 70u, 8u, 8u, 700u, 0u);    /* far eye    */
    np2k_v4_box(&bb[4], 323u, 66u, 10u, 10u, 600u, 3u);  /* far crown  */
    np2k_0530_frame(bb, 5u, raw, 0u);
    CHECK(np2k_0530_b32(7u, 0x140u) == 1u &&
          np2k_0530_b32(7u, 0x00u) == 500u &&
          np2k_0530_b32(7u, 0x04u) == 600u &&
          np2k_0530_b32(11u, 0x140u) == 1u &&
          np2k_0530_b32(11u, 0x00u) == 500u &&
          np2k_0530_b32(11u, 0x04u) == 350u,
          "Rev10-4 near wins body=%u/%u,%u eye=%u/%u,%u",
          np2k_0530_b32(7u, 0x140u), np2k_0530_b32(7u, 0x00u),
          np2k_0530_b32(7u, 0x04u), np2k_0530_b32(11u, 0x140u),
          np2k_0530_b32(11u, 0x00u), np2k_0530_b32(11u, 0x04u));

    /* Rev10-5: Rev13 tightened the lock radius to 44 px, so an eye 100 px
     * from the native anchor that is NOT inside the body + 16 px margin is
     * now rejected even when the body is large and centred on the anchor. */
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    memset(bb, 0, sizeof(bb));
    memset(raw, 0, sizeof(raw));
    np2k_v4_box(&raw[0], 200u, 150u, 80u, 60u, 900u, 6u);
    np2k_0530_frame(bb, 0u, raw, 1u);
    memset(raw, 0, sizeof(raw));
    memset(bb, 0, sizeof(bb));
    np2k_v4_box(&bb[0], 200u, 50u, 8u, 8u, 520u, 0u);      /* eye   */
    np2k_v4_box(&bb[1], 203u, 46u, 10u, 10u, 420u, 3u);    /* crown */
    np2k_v4_box(&bb[2], 200u, 150u, 120u, 120u, 500u, 7u); /* body  */
    np2k_0530_frame(bb, 3u, raw, 0u);
    CHECK(np2k_0530_cnt() == 0u &&
          live->h1_pad78 == (200u | (150u << 16)),
          "Rev10-5 distant eye rejected cnt=%u xy=0x%x",
          np2k_0530_cnt(), live->h1_pad78);

    /* Rev10-6: zero-size native eye clears a stale cold lock and rescues. */
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    live->h1_pad78 = (50u | (50u << 16));
    live->h1_pad75[1] = 0u;
    memset(bb, 0, sizeof(bb));
    memset(raw, 0, sizeof(raw));
    np2k_v4_box(&raw[0], 120u, 80u, 0u, 0u, 900u, 8u);
    np2k_v4_box(&bb[0], 200u, 50u, 8u, 8u, 520u, 0u);
    np2k_v4_box(&bb[1], 203u, 46u, 10u, 10u, 420u, 3u);
    np2k_v4_box(&bb[2], 200u, 48u, 30u, 30u, 450u, 1u);
    np2k_v4_box(&bb[3], 200u, 100u, 80u, 60u, 500u, 7u);
    np2k_0530_frame(bb, 4u, raw, 1u);
    /* A zero-size native eye arms the warm gate but clears the stale cold
     * anchor; warm injection then keeps that cleared anchor (no overwrite). */
    CHECK(live->h1_pad75[1] == 32u && np2k_0530_cnt() > 0u &&
          live->h1_pad78 == 0u,
          "Rev10-6 zero-size eye rescue gate=%u cnt=%u xy=0x%x",
          live->h1_pad75[1], np2k_0530_cnt(), live->h1_pad78);

    /* Rev10-7: h1_pad78 cleared on warm expiry, stale cv_20 and mode!=5. */
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    live->h1_pad75[1] = 1u;
    live->h1_pad78 = (123u | (45u << 16));
    memset(bb, 0, sizeof(bb));
    memset(raw, 0, sizeof(raw));
    np2k_0530_frame(bb, 0u, raw, 0u);
    CHECK(live->h1_pad75[1] == 0u && live->h1_pad78 == 0u,
          "Rev10-7a warm expiry gate=%u xy=0x%x", live->h1_pad75[1],
          live->h1_pad78);
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    memset(bb, 0, sizeof(bb));
    memset(raw, 0, sizeof(raw));
    np2k_init_h3_frame();
    np2k_h3_boxes_arg(bb, 0u, h3_va);
    live->h1_pad75[0] = 9u;
    live->h1_pad75[1] = 45u;
    live->h1_pad78 = (77u | (88u << 16));
    z8p_test_cv += 40000000ull;
    np2k_init_h3_frame();
    np2k_h3_boxes_arg(bb, 0u, h3_va);
    CHECK(live->h1_pad75[0] == 0u && live->h1_pad75[1] == 0u &&
          live->h1_pad78 == 0u,
          "Rev10-7b stale cv_20 pads=%u/%u xy=0x%x", live->h1_pad75[0],
          live->h1_pad75[1], live->h1_pad78);
    live = np2k_0529_setup(c);
    live->h1_pad78 = (66u | (77u << 16));
    put32le(g_np2k_arena + 0x1000u + 0x2C94u, 2u);
    z8p_h1_safe_launch(Z8P_NP2K_CTX_STATE_VA, Z8P_NP2K_FRAME_LO_VA);
    CHECK(live->h1_pad78 == 0u,
          "Rev10-7c H1 mode!=5 xy=0x%x", live->h1_pad78);

    /* Rev10-8: border padding filter at x=4 (score 379 vs 380). */
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    memset(bb, 0, sizeof(bb));
    memset(raw, 0, sizeof(raw));
    np2k_v4_box(&bb[0], 4u, 100u, 8u, 8u, 480u, 0u);   /* border eye   */
    np2k_v4_box(&bb[1], 4u, 100u, 10u, 10u, 379u, 3u); /* border crown */
    np2k_0530_frame(bb, 2u, raw, 0u);
    CHECK(np2k_0530_cnt() == 0u && live->h1_pad75[0] == 0u,
          "Rev10-8a border 379 dropped cnt=%u streak=%u",
          np2k_0530_cnt(), live->h1_pad75[0]);
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    memset(bb, 0, sizeof(bb));
    memset(raw, 0, sizeof(raw));
    np2k_v4_box(&bb[0], 4u, 100u, 8u, 8u, 480u, 0u);
    np2k_v4_box(&bb[1], 4u, 100u, 10u, 10u, 380u, 3u);
    np2k_0530_frame(bb, 2u, raw, 0u);
    CHECK(np2k_0530_cnt() == 0u && live->h1_pad75[0] == 1u,
          "Rev10-8b border 380 frame1 cnt=%u streak=%u",
          np2k_0530_cnt(), live->h1_pad75[0]);
    np2k_0530_frame(bb, 2u, raw, 0u);
    CHECK(np2k_0530_cnt() == 0u && live->h1_pad75[0] == 2u,
          "Rev10-8b border 380 frame2 cnt=%u streak=%u",
          np2k_0530_cnt(), live->h1_pad75[0]);
    np2k_0530_frame(bb, 2u, raw, 0u);
    CHECK(np2k_0530_cnt() > 0u,
          "Rev10-8b border 380 frame3 cnt=%u", np2k_0530_cnt());

    printf("R0530 Bird UPIN PASS (Rev13 same-frame H2<->H3) cold 2-frame "
           "confirm/restart/empty-reset, buried-eye zero-fake-eye, mode "
           "isolation, pause H2 gates, State0 native-eye 100%% yield, State0 "
           "promote strong/second-bird/head-only (uncorroborated weak eye "
           "rejected), warm miss rescue +0x144 clamp, IPU-744 warm gate "
           "32/expiry, Tier2c warm-only/tail flip, Rev7 live-P3 yield "
           "(small/large), flagged-P3 P0 reload/promote/reject, no Case2 "
           "bridge\n");
}

/* ------------------------------------------------------------------ */
/* Rev13: same-frame H2 <-> H3 Bird UPIN handshake + anti-flying-box.  */
/* ------------------------------------------------------------------ */
static void test_rel0513_bird_rev13(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    z8p_np2k_live_t *live;
    uint8_t *fc = g_np2k_ctx2;
    uint8_t *a = g_np2k_arena;
    uint64_t h2_va = Z8P_NP2K_CTX_STATE_VA + 0x29A8ull;
    uint64_t h3_va = Z8P_NP2K_CTX_STATE_VA + 0x29F8ull;
    np2k_tbox_t bb[6], raw[3];
    uint32_t f, off;
    /* Rev15: strong eyes (520 + crown 420) now re-enter up to 60 px, so the
     * strong clutter offsets start beyond 60 px. */
    static const uint32_t offs[4] = {62u, 80u, 100u, 172u};

    /* 1. Order 1: H3 first with done2 == 0 defers; H2 second relays. */
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    live->h1_pad75[1] = 10u;
    memset(bb, 0, sizeof(bb));
    memset(raw, 0, sizeof(raw));
    np2k_0530_strong(bb, 0u);
    np2k_init_h3_frame();
    np2k_h3_boxes_arg(bb, 4u, h3_va);
    CHECK(np2k_0530_cnt() == 0u &&
          live->up_pend_fctx == Z8P_NP2K_CTX_STATE_VA &&
          live->up_pend_n == 4u,
          "Rev13-1 Order1 H3-first defers fctx=0x%llx n=%u",
          (unsigned long long)live->up_pend_fctx, live->up_pend_n);
    np2k_0530_h2_raw(raw, 0u, h2_va);
    CHECK(np2k_0530_cnt() > 0u && live->up_pend_fctx == 0ull &&
          live->up_pend_n == 0u,
          "Rev13-1 Order1 same-frame relay succeeds cnt=%u",
          np2k_0530_cnt());

    /* 2. Order 2: H2 first marks + done2 == 1, H3 second injects. */
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    live->h1_pad75[1] = 10u;
    memset(bb, 0, sizeof(bb));
    memset(raw, 0, sizeof(raw));
    np2k_0530_strong(bb, 0u);
    np2k_init_h3_frame();
    fc[0x26D2u] = 1u;
    np2k_0530_h2_raw(raw, 0u, h2_va);
    CHECK(live->h1_pad75[1] == 9u && np2k_0530_cnt() == 0u &&
          live->up_pend_fctx == Z8P_NP2K_CTX_STATE_VA &&
          (live->up_pend_n & 0x80000000u) != 0u,
          "Rev13-2 Order2 H2 marks only gate=%u cnt=%u",
          live->h1_pad75[1], np2k_0530_cnt());
    np2k_h3_boxes_arg(bb, 4u, h3_va);
    CHECK(live->h1_pad75[1] == 9u && np2k_0530_cnt() > 0u &&
          live->up_pend_fctx == 0ull && live->up_pend_n == 0u &&
          np2k_get16(a + 0xC00u) == 0u,
          "Rev13-2 Order2 H3 injects gate=%u cnt=%u desc=%u",
          live->h1_pad75[1], np2k_0530_cnt(), np2k_get16(a + 0xC00u));

    /* 2b. Cold streak advances once per frame (H3 only, never H2). */
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    memset(bb, 0, sizeof(bb));
    memset(raw, 0, sizeof(raw));
    np2k_0530_strong(bb, 0u);
    np2k_init_h3_frame();
    fc[0x26D2u] = 1u;
    np2k_0530_h2_raw(raw, 0u, h2_va);
    CHECK(live->h1_pad75[0] == 0u && np2k_0530_cnt() == 0u,
          "Rev13-2b H2 alone advances no cold streak=%u",
          live->h1_pad75[0]);
    np2k_h3_boxes_arg(bb, 4u, h3_va);
    CHECK(live->h1_pad75[0] == 1u && np2k_0530_cnt() == 0u,
          "Rev13-2b H3 advances cold streak exactly once=%u cnt=%u",
          live->h1_pad75[0], np2k_0530_cnt());

    /* 3. Cross-frame rejection: stale frame N-1 boxes_20 must never be
     * replayed by H2(N) when H1 starts frame N first. */
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    live->h1_pad75[1] = 10u;
    memset(bb, 0, sizeof(bb));
    memset(raw, 0, sizeof(raw));
    np2k_0530_strong(bb, 0u);
    np2k_init_h3_frame();
    np2k_h3_boxes_arg(bb, 4u, h3_va);        /* frame N-1 publishes boxes_20 */
    CHECK(live->up_pend_fctx == Z8P_NP2K_CTX_STATE_VA &&
          live->up_pend_n == 4u && live->n_20 >= 4u,
          "Rev13-3 frame N-1 boxes_20 present n=%u", live->n_20);
    put32le(fc + 0x28u, 0x703u);
    put32le(a + 0x1000u + 0x2C94u, 5u);
    z8p_h1_safe_launch(Z8P_NP2K_CTX_STATE_VA, Z8P_NP2K_FRAME_LO_VA);
    CHECK(live->up_pend_fctx == 0ull && live->up_pend_n == 0u,
          "Rev13-3 H1 clears pending handshake");
    np2k_init_h3_frame();
    fc[0x26D2u] = 1u;
    np2k_0530_h2_raw(raw, 0u, h2_va);        /* H2(N) before H3(N) */
    CHECK(np2k_0530_cnt() == 0u &&
          live->up_pend_n == 0x80000000u,
          "Rev13-3 H2(N) never injects stale N-1 boxes cnt=%u pend=0x%x",
          np2k_0530_cnt(), live->up_pend_n);

    /* 4. Rev14: stale done2 == 1 without an H2 marker now defers cleanly;
     * the following H2 consumes the same-frame boxes and injects. */
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    live->h1_pad75[1] = 10u;
    live->up_pend_fctx = 0ull;
    live->up_pend_n = 0u;
    memset(bb, 0, sizeof(bb));
    memset(raw, 0, sizeof(raw));
    np2k_0530_strong(bb, 0u);
    np2k_init_h3_frame();
    fc[0x26D2u] = 1u;
    np2k_h3_boxes_arg(bb, 4u, h3_va);
    CHECK(np2k_0530_cnt() == 0u &&
          live->up_pend_fctx == Z8P_NP2K_CTX_STATE_VA &&
          live->up_pend_n == 4u && live->h1_pad75[1] == 10u,
          "Rev14-4 stale done2 defers cnt=%u pend=0x%x n=%u gate=%u",
          np2k_0530_cnt(), (unsigned)live->up_pend_n,
          live->up_pend_fctx == Z8P_NP2K_CTX_STATE_VA ? 4u : 0u,
          live->h1_pad75[1]);
    np2k_0530_h2_raw(raw, 0u, h2_va);
    CHECK(np2k_0530_cnt() > 0u && live->up_pend_fctx == 0ull &&
          live->up_pend_n == 0u,
          "Rev14-4 stale done2 completes at H2 cnt=%u",
          np2k_0530_cnt());

    /* 5. H3-second native bucket present (cnt_body == 1) but raw count == 0:
     * Blockers yields instead of falling into State 1/2. */
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    live->h1_pad75[1] = 10u;
    memset(bb, 0, sizeof(bb));
    memset(raw, 0, sizeof(raw));
    np2k_0530_strong(bb, 0u);
    np2k_init_h3_frame();
    fc[0x26D2u] = 1u;
    np2k_0530_h2_raw(raw, 0u, h2_va);
    put32le(fc + 0x60u + 7u * 0x148u + 0x140u, 1u);
    np2k_h3_boxes_arg(bb, 4u, h3_va);
    CHECK(np2k_0530_b32(7u, 0x140u) == 1u &&
          np2k_0530_b32(6u, 0x140u) == 0u &&
          np2k_0530_b32(10u, 0x140u) == 0u &&
          np2k_0530_b32(11u, 0x140u) == 0u &&
          live->h1_pad75[0] == 0u,
          "Rev13-5 native bucket + raw0 yields b7=%u b6=%u streak=%u",
          np2k_0530_b32(7u, 0x140u), np2k_0530_b32(6u, 0x140u),
          live->h1_pad75[0]);

    /* 6. Empty H3 (lpub == 0) resets the cold streak in BOTH orders. */
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    live->h1_pad75[0] = 1u;
    memset(bb, 0, sizeof(bb));
    memset(raw, 0, sizeof(raw));
    np2k_init_h3_frame();
    np2k_h3_boxes_arg(bb, 0u, h3_va);
    CHECK(live->h1_pad75[0] == 1u &&
          live->up_pend_fctx == Z8P_NP2K_CTX_STATE_VA &&
          live->up_pend_n == 0u,
          "Rev13-6 Order1 empty H3 defers n=0");
    np2k_0530_h2_raw(raw, 0u, h2_va);
    CHECK(live->h1_pad75[0] == 0u && np2k_0530_cnt() == 0u,
          "Rev13-6 Order1 empty H3 resets at H2 streak=%u",
          live->h1_pad75[0]);
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    live->h1_pad75[0] = 1u;
    memset(bb, 0, sizeof(bb));
    memset(raw, 0, sizeof(raw));
    np2k_init_h3_frame();
    fc[0x26D2u] = 1u;
    np2k_0530_h2_raw(raw, 0u, h2_va);
    CHECK(live->h1_pad75[0] == 1u,
          "Rev13-6 Order2 H2 keeps streak until H3");
    np2k_h3_boxes_arg(bb, 0u, h3_va);
    CHECK(live->h1_pad75[0] == 0u && np2k_0530_cnt() == 0u,
          "Rev13-6 Order2 empty H3 resets streak=%u",
          live->h1_pad75[0]);

    /* 7. Cold "nothing found" (warm_bird == 0, body + tail only) returns 0:
     * no Tier 2c cold box and no (0,0) fabricated box. */
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    memset(bb, 0, sizeof(bb));
    memset(raw, 0, sizeof(raw));
    np2k_v4_box(&bb[0], 200u, 150u, 80u, 60u, 500u, 7u);  /* body */
    np2k_v4_box(&bb[1], 200u, 146u, 20u, 10u, 360u, 6u);  /* tail */
    for (f = 0u; f < 2u; f++) np2k_0530_frame(bb, 2u, raw, 0u);
    CHECK(np2k_0530_cnt() == 0u && live->h1_pad75[0] == 0u,
          "Rev13-7 cold body+tail fabricates nothing cnt=%u streak=%u",
          np2k_0530_cnt(), live->h1_pad75[0]);

    /* 8. Clutter 45..172 px from the native lock is rejected, and the warm
     * anchor stays pinned to the last NATIVE position across 18 frames. */
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    memset(bb, 0, sizeof(bb));
    memset(raw, 0, sizeof(raw));
    np2k_v4_box(&raw[0], 100u, 120u, 80u, 60u, 900u, 6u);
    np2k_init_h3_frame();
    fc[0x26D2u] = 1u;
    np2k_0530_h2_raw(raw, 1u, h2_va);
    np2k_h3_boxes_arg(bb, 0u, h3_va);
    CHECK(live->h1_pad75[1] == 32u &&
          live->h1_pad78 == (100u | (120u << 16)),
          "Rev13-8 native anchor armed gate=%u xy=0x%x",
          live->h1_pad75[1], live->h1_pad78);
    live->h1_pad75[1] = 40u;
    for (f = 0u; f < 18u; f++) {
        off = offs[f & 3u];
        memset(bb, 0, sizeof(bb));
        memset(raw, 0, sizeof(raw));
        np2k_v4_box(&bb[0], 100u + off, 120u, 8u, 8u, 520u, 0u);
        np2k_v4_box(&bb[1], 103u + off, 116u, 10u, 10u, 420u, 3u);
        np2k_v4_box(&bb[2], 100u + off, 118u, 30u, 30u, 450u, 1u);
        np2k_v4_box(&bb[3], 100u + off, 150u, 80u, 60u, 500u, 7u);
        np2k_0530_frame(bb, 4u, raw, 0u);
        CHECK(np2k_0530_cnt() == 0u &&
              live->h1_pad78 == (100u | (120u << 16)),
              "Rev13-8 clutter off=%u frame=%u cnt=%u xy=0x%x",
              off, f, np2k_0530_cnt(), live->h1_pad78);
    }

    /* 8b. Rev15: a weak eye (320) + weak crown (240) stays rejected at 45 px
     * because only strong eye+crown (best_sup >= 260) unlocks the 60 px
     * radius; the default 44 px radius still applies. */
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    memset(bb, 0, sizeof(bb));
    memset(raw, 0, sizeof(raw));
    np2k_v4_box(&raw[0], 100u, 120u, 80u, 60u, 900u, 6u);
    np2k_init_h3_frame();
    fc[0x26D2u] = 1u;
    np2k_0530_h2_raw(raw, 1u, h2_va);
    np2k_h3_boxes_arg(bb, 0u, h3_va);
    CHECK(live->h1_pad75[1] == 32u &&
          live->h1_pad78 == (100u | (120u << 16)),
          "Rev15-8b weak arm gate=%u xy=0x%x",
          live->h1_pad75[1], live->h1_pad78);
    memset(bb, 0, sizeof(bb));
    np2k_v4_box(&bb[0], 145u, 120u, 8u, 8u, 320u, 0u);   /* weak eye   */
    np2k_v4_box(&bb[1], 148u, 116u, 10u, 10u, 240u, 3u); /* weak crown */
    np2k_0530_frame(bb, 2u, raw, 0u);
    CHECK(np2k_0530_cnt() == 0u &&
          live->h1_pad78 == (100u | (120u << 16)),
          "Rev15-8b weak eye 320+crown240 at 45px rejected cnt=%u",
          np2k_0530_cnt());

    /* 9a. Large native head (w=h=90) with the eye 38 px from its centre but
     * still inside the head box + 16 px margin is promoted in State 0. */
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    memset(bb, 0, sizeof(bb));
    memset(raw, 0, sizeof(raw));
    np2k_v4_box(&raw[0], 200u, 100u, 90u, 90u, 900u, 7u);
    np2k_v4_box(&bb[0], 238u, 100u, 8u, 8u, 520u, 0u);
    np2k_v4_box(&bb[1], 241u, 96u, 10u, 10u, 420u, 3u);
    np2k_v4_box(&bb[2], 238u, 120u, 80u, 60u, 500u, 7u);
    np2k_0530_frame(bb, 3u, raw, 1u);
    CHECK(np2k_0530_b32(11u, 0x140u) == 1u &&
          np2k_0530_b32(11u, 0x00u) == 238u * 5u &&
          np2k_0530_b32(11u, 0x04u) == 100u * 5u &&
          np2k_0530_b32(11u, 0x14u) == 880u &&
          np2k_0530_b32(6u, 0x140u) == 0u,
          "Rev13-9a large head eye promoted cnt=%u sc=%u",
          np2k_0530_b32(11u, 0x140u), np2k_0530_b32(11u, 0x14u));

    /* 9b. With a native head present, an eye only inside the native body
     * (outside the head) is rejected: no body fallback when n_nh != 0. */
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    memset(bb, 0, sizeof(bb));
    memset(raw, 0, sizeof(raw));
    np2k_v4_box(&raw[0], 200u, 200u, 100u, 100u, 900u, 6u);
    np2k_v4_box(&raw[1], 200u, 100u, 40u, 40u, 900u, 7u);
    np2k_v4_box(&bb[0], 200u, 200u, 8u, 8u, 520u, 0u);
    np2k_v4_box(&bb[1], 203u, 196u, 10u, 10u, 420u, 3u);
    np2k_v4_box(&bb[2], 200u, 200u, 80u, 60u, 500u, 7u);
    np2k_0530_frame(bb, 3u, raw, 2u);
    CHECK(np2k_0530_cnt() == 0u &&
          live->h1_pad78 == (200u | (200u << 16)),
          "Rev13-9b native-head body fallback rejected cnt=%u xy=0x%x",
          np2k_0530_cnt(), live->h1_pad78);

    /* 10. State 0 clutter eye masking: the higher-score background eye is
     * rejected by the native match, so the lower-score real eye wins. */
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    memset(bb, 0, sizeof(bb));
    memset(raw, 0, sizeof(raw));
    np2k_v4_box(&raw[0], 200u, 100u, 60u, 60u, 900u, 7u);
    np2k_v4_box(&bb[0], 60u, 60u, 8u, 8u, 700u, 0u);      /* clutter eye */
    np2k_v4_box(&bb[1], 63u, 56u, 10u, 10u, 500u, 3u);    /* clutter crown */
    np2k_v4_box(&bb[2], 200u, 100u, 8u, 8u, 520u, 0u);    /* real eye */
    np2k_v4_box(&bb[3], 203u, 96u, 10u, 10u, 420u, 3u);   /* real crown */
    np2k_0530_frame(bb, 4u, raw, 1u);
    CHECK(np2k_0530_b32(11u, 0x140u) == 1u &&
          np2k_0530_b32(11u, 0x00u) == 200u * 5u &&
          np2k_0530_b32(11u, 0x04u) == 100u * 5u &&
          np2k_0530_b32(11u, 0x14u) == 880u,
          "Rev13-10 real eye beats clutter eye cnt=%u xy=%u,%u",
          np2k_0530_b32(11u, 0x140u), np2k_0530_b32(11u, 0x00u),
          np2k_0530_b32(11u, 0x04u));

    /* 11. H2/H3 header coordinate mismatch on the H3-second path skips
     * injection cleanly. */
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    live->h1_pad75[1] = 10u;
    memset(bb, 0, sizeof(bb));
    memset(raw, 0, sizeof(raw));
    np2k_0530_strong(bb, 0u);
    np2k_init_h3_frame();
    fc[0x26D2u] = 1u;
    np2k_0530_h2_raw(raw, 0u, h2_va);
    np2k_put64(fc + 0x29A8u + 0x20u, 1234ull);
    np2k_h3_boxes_arg(bb, 4u, h3_va);
    CHECK(np2k_0530_cnt() == 0u && live->h1_pad75[1] == 9u &&
          live->up_pend_fctx == 0ull,
          "Rev13-11 header mismatch skipped cnt=%u gate=%u",
          np2k_0530_cnt(), live->h1_pad75[1]);

    printf("R0513 Bird Rev13 PASS same-frame H2<->H3 both orders, "
           "once-per-frame gate/streak, cross-frame anti-stickiness, "
           "stale-done2 drop, blocker native bucket, empty-H3 both orders, "
           "cold body+tail reject, 44px clutter reject + pinned 18-frame "
           "anchor, large-native-head promote/no-body-fallback, clutter-eye "
           "masking, H2/H3 header mismatch\n");
}

/* ------------------------------------------------------------------ */
/* Rev14: Sony FoundStatus ROI, downstream seqlock, cold VERIFY/hold.  */
/* ------------------------------------------------------------------ */
static uint64_t np2k_rev14_pack_ts(uint32_t mode, uint32_t x1, uint32_t y1,
                                   uint32_t x2, uint32_t y2, uint32_t ts28)
{
    return ((uint64_t)(x1 & 0x1FFu)) |
           ((uint64_t)(y1 & 0xFFu) << 9) |
           ((uint64_t)(x2 & 0x1FFu) << 17) |
           ((uint64_t)(y2 & 0xFFu) << 26) |
           ((uint64_t)(mode & 3u) << 34) |
           (((uint64_t)(ts28 & 0x0FFFFFFFu)) << 36);
}

static uint64_t np2k_rev14_pack_cv(uint32_t mode, uint32_t x1, uint32_t y1,
                                   uint32_t x2, uint32_t y2, uint64_t cv)
{
    return np2k_rev14_pack_ts(mode, x1, y1, x2, y2,
                              (uint32_t)((cv >> 16) & 0x0FFFFFFFull));
}

/* Drive the real H1/td3 path so the atomic ROI pack is produced from the
 * mock D[0]/D[2]/cfg fields, then return the H1 ctx mode to normal. */
static void np2k_rev14_h1_roi(uint32_t subj_mode, uint32_t d0_mode,
                              uint32_t cfg_mode, uint32_t d2_act,
                              uint32_t d0_w, uint32_t d0_h,
                              uint32_t d0_cx, uint32_t d0_cy,
                              uint32_t cx1, uint32_t cy1,
                              uint32_t cx2, uint32_t cy2)
{
    uint8_t *cfg = g_np2k_arena + 0x1000u;

    memset(g_np2k_d, 0, sizeof(g_np2k_d));
    put32le(g_np2k_d + 0x04u, d0_mode);
    np2k_put16(g_np2k_d + 0x26u, (uint16_t)d0_w);
    np2k_put16(g_np2k_d + 0x28u, (uint16_t)d0_h);
    np2k_put16(g_np2k_d + 0x2Au, (uint16_t)d0_cx);
    np2k_put16(g_np2k_d + 0x2Cu, (uint16_t)d0_cy);
    g_np2k_d[0x244u] = (d2_act != 0u) ? 1u : 0u;
    put32le(cfg + 0x58u, cfg_mode);
    put32le(cfg + 0x2C94u, subj_mode);
    np2k_put16(cfg + 0x248u, (uint16_t)cx1);
    np2k_put16(cfg + 0x24Au, (uint16_t)cy1);
    np2k_put16(cfg + 0x24Cu, (uint16_t)cx2);
    np2k_put16(cfg + 0x24Eu, (uint16_t)cy2);
    z8p_h1_safe_launch(Z8P_NP2K_CTX_STATE_VA, Z8P_NP2K_FRAME_LO_VA);
}

static z8p_np2k_live_t *np2k_rev14_people_prep(z8p_control_t *c)
{
    z8p_np2k_live_t *live = np2k_0529_setup(c);

    c->np2k_dual.mode_2c94 = 2u;
    live->saved_ppl_valid = 1u;
    live->saved_ppl_cv = z8p_test_cv;
    live->saved_ppl_cx = (uint16_t)z8p_np2k_map_x(192u);
    live->saved_ppl_cy = (uint16_t)z8p_np2k_map_y(128u);
    live->saved_ppl_bridge_run = 0u;
    return live;
}

static void np2k_rev14_eye_part(np2k_tbox_t *bb, uint32_t x, uint32_t y)
{
    np2k_v4_box(&bb[0], x, y, 8u, 8u, 520u, 0u);
    np2k_v4_box(&bb[1], x + 4u, y - 5u, 10u, 10u, 450u, 3u);
}

static uint8_t *np2k_rev14_bird_p0(uint32_t seq, uint32_t px, uint32_t py,
                                   uint32_t w, uint32_t h)
{
    uint8_t *r = np2k_new_result(0x100000u, 2u, seq);
    uint8_t *rec = r + 0x10u;

    put32le(r + 0x08u, 0x00010101u);
    put32le(rec + 0x10u, 2u);
    put32le(rec + 0x14u, 1u);
    put32le(rec + 0x18u, 1u);
    put32le(rec + 0x1Cu, 900u);
    np2k_part(rec, 0u, px, py, w, h, 900u, 0u);
    return r;
}

static void test_rel0514_rev14(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    z8p_np2k_live_t *live;
    z8p_np2k_rev14_t *rv;
    uint8_t *fc = g_np2k_ctx2;
    uint8_t *bkt = g_np2k_ctx2 + 0x60u;
    uint64_t h2_va = Z8P_NP2K_CTX_STATE_VA + 0x29A8ull;
    uint64_t h3_va = Z8P_NP2K_CTX_STATE_VA + 0x29F8ull;
    np2k_tbox_t bb[12], raw[4];
    uint8_t *r, *rec;
    z8p_np2k_vel_t vel0;
    uint32_t i, f, seq = 900u, rg0, st0;
    uint32_t saved_cx, saved_cy, eye_xy, eye_cv;
    uint32_t saved_npd_magic = 0u;

    /* ---- 1. Downstream same-frame freshness + seqlock --------------- */
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    np2k_rev14_eye_part(bb, 186u, 121u);
    np2k_h3_boxes(bb, 2u);
    z8p_test_cv += 2187500ull; /* +35 ms @ 62.5 MHz */
    r = np2k_rev14_bird_p0(++seq, 4128u, 2752u, 400u, 300u);
    CHECK(z8p_np2k_bird_fuse(c, r) == 1,
          "Rev14-1 Bird 35ms normal freshness passes");
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    np2k_rev14_eye_part(bb, 186u, 121u);
    np2k_h3_boxes(bb, 2u);
    z8p_test_cv += 2812500ull; /* +45 ms > 40 ms normal */
    r = np2k_rev14_bird_p0(++seq, 4128u, 2752u, 400u, 300u);
    rg0 = live->fuse.bird_reject_gate;
    CHECK(z8p_np2k_bird_fuse(c, r) == 0 &&
          live->fuse.bird_reject_gate == rg0 + 1u,
          "Rev14-1 Bird 45ms normal freshness rejects");
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 1u; /* relaxed Auto */
    np2k_rev14_eye_part(bb, 186u, 121u);
    np2k_h3_boxes(bb, 2u);
    z8p_test_cv += 3750000ull; /* +60 ms <= 65 ms relaxed */
    r = np2k_rev14_bird_p0(++seq, 4128u, 2752u, 400u, 300u);
    CHECK(z8p_np2k_bird_fuse(c, r) == 1,
          "Rev14-1 Bird 60ms relaxed Auto passes");
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    np2k_rev14_eye_part(bb, 186u, 121u);
    np2k_h3_boxes(bb, 2u);
    z8p_test_cv += 3750000ull;
    live->ipu760_last_cv = z8p_test_cv; /* fresh 0x80 IPU-760 */
    r = np2k_rev14_bird_p0(++seq, 4128u, 2752u, 400u, 300u);
    CHECK(z8p_np2k_bird_fuse(c, r) == 1,
          "Rev14-1 Bird 60ms relaxed ipu760 passes");

    /* Bird sequence reuse: same rseq idempotent, new rseq + stale seq
     * rejects with zero velocity/saved/eye mutation. */
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    np2k_rev14_eye_part(bb, 186u, 121u);
    np2k_h3_boxes(bb, 2u);
    /* P0 centred on the eye keeps the pre-check prototype anchor equal to
     * the solved eye, so the stale-rseq reject must change zero saved/eye
     * and zero velocity state. */
    r = np2k_rev14_bird_p0(700u, z8p_np2k_map_x(186u),
                           z8p_np2k_map_y(121u), 300u, 200u);
    CHECK(z8p_np2k_bird_fuse(c, r) == 1, "Rev14-1 Bird seq first frame");
    r = np2k_rev14_bird_p0(700u, z8p_np2k_map_x(186u),
                           z8p_np2k_map_y(121u), 300u, 200u);
    CHECK(z8p_np2k_bird_fuse(c, r) == 1,
          "Rev14-1 Bird same rseq idempotent");
    memcpy(&vel0, &live->vel_bird, sizeof(vel0));
    saved_cx = live->saved_bird_cx;
    saved_cy = live->saved_bird_cy;
    eye_xy = live->fuse.bird_last_eye_xy;
    eye_cv = live->bird_last_eye_cv;
    r = np2k_rev14_bird_p0(701u, z8p_np2k_map_x(186u),
                           z8p_np2k_map_y(121u), 300u, 200u);
    rg0 = live->fuse.bird_reject_gate;
    CHECK(z8p_np2k_bird_fuse(c, r) == 0 &&
          live->fuse.bird_reject_gate == rg0 + 1u &&
          memcmp(&vel0, &live->vel_bird, sizeof(vel0)) == 0 &&
          live->saved_bird_cx == saved_cx &&
          live->saved_bird_cy == saved_cy &&
          live->fuse.bird_last_eye_xy == eye_xy &&
          live->bird_last_eye_cv == eye_cv,
          "Rev14-1 Bird new rseq/stale seq rejects with zero mutation");

    /* People Case 2 normal 35/45, H20 relief 60, and seqlock reject. */
    live = np2k_rev14_people_prep(c);
    np2k_rev14_eye_part(bb, 192u, 128u);
    np2k_h2_boxes(bb, 2u);
    z8p_test_cv += 2187500ull;
    r = np2k_new_result(0x100000u, 0u, ++seq);
    put32le(r + 0x10u + 0x10u, 7u);
    put32le(r + 0x10u + 0x14u, 6u);
    CHECK(z8p_np2k_people_fuse(c, r) == 1,
          "Rev14-1 People 35ms normal freshness passes");
    live = np2k_rev14_people_prep(c);
    np2k_rev14_eye_part(bb, 192u, 128u);
    np2k_h2_boxes(bb, 2u);
    z8p_test_cv += 2812500ull;
    r = np2k_new_result(0x100000u, 0u, ++seq);
    put32le(r + 0x10u + 0x10u, 7u);
    put32le(r + 0x10u + 0x14u, 6u);
    st0 = live->skm.ppl_rej_stale;
    rg0 = live->fuse.ppl_reject_gate;
    CHECK(z8p_np2k_people_fuse(c, r) == 0 &&
          live->skm.ppl_rej_stale == st0 + 1u &&
          live->fuse.ppl_reject_gate == rg0 + 1u,
          "Rev14-1 People 45ms normal freshness rejects");
    live = np2k_rev14_people_prep(c);
    np2k_rev14_eye_part(bb, 192u, 128u);
    np2k_h2_boxes(bb, 2u);
    z8p_test_cv += 3750000ull;
    live->h1_start_cv_lo = 1u; /* H20 pure-stock relief */
    live->h1_start_was_1f = 0u;
    r = np2k_new_result(0x100000u, 0u, ++seq);
    put32le(r + 0x10u + 0x10u, 7u);
    put32le(r + 0x10u + 0x14u, 6u);
    CHECK(z8p_np2k_people_fuse(c, r) == 1,
          "Rev14-1 People 60ms H20 relief passes");
    live = np2k_rev14_people_prep(c);
    np2k_rev14_eye_part(bb, 192u, 128u);
    np2k_h2_boxes(bb, 2u);
    r = np2k_new_result(0x100000u, 0u, 720u);
    put32le(r + 0x10u + 0x10u, 7u);
    put32le(r + 0x10u + 0x14u, 6u);
    CHECK(z8p_np2k_people_fuse(c, r) == 1,
          "Rev14-1 People seq first frame");
    memcpy(&vel0, &live->vel_ppl, sizeof(vel0));
    saved_cx = live->saved_ppl_cx;
    saved_cy = live->saved_ppl_cy;
    eye_xy = live->fuse.ppl_last_eye_xy;
    eye_cv = live->ppl_last_eye_cv;
    r = np2k_new_result(0x100000u, 0u, 721u);
    put32le(r + 0x10u + 0x10u, 7u);
    put32le(r + 0x10u + 0x14u, 6u);
    st0 = live->skm.ppl_rej_stale;
    rg0 = live->fuse.ppl_reject_gate;
    CHECK(z8p_np2k_people_fuse(c, r) == 0 &&
          live->skm.ppl_rej_stale == st0 + 1u &&
          live->fuse.ppl_reject_gate == rg0 + 1u &&
          memcmp(&vel0, &live->vel_ppl, sizeof(vel0)) == 0 &&
          live->saved_ppl_cx == saved_cx &&
          live->saved_ppl_cy == saved_cy &&
          live->fuse.ppl_last_eye_xy == eye_xy &&
          live->ppl_last_eye_cv == eye_cv,
          "Rev14-1 People new rseq/stale seq rejects with zero mutation");

    /* Relaxed reuse: one reuse allowed, second reuse rejected. */
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 1u;
    np2k_rev14_eye_part(bb, 186u, 121u);
    np2k_h3_boxes(bb, 2u);
    r = np2k_rev14_bird_p0(740u, 4128u, 2752u, 400u, 300u);
    CHECK(z8p_np2k_bird_fuse(c, r) == 1, "Rev14-1 relaxed reuse first");
    r = np2k_rev14_bird_p0(741u, 4128u, 2752u, 400u, 300u);
    CHECK(z8p_np2k_bird_fuse(c, r) == 1 &&
          z8p_np2k_rev14()->bird_s20_reuse == 1u,
          "Rev14-1 relaxed first reuse allowed reuse=%u",
          z8p_np2k_rev14()->bird_s20_reuse);
    r = np2k_rev14_bird_p0(742u, 4128u, 2752u, 400u, 300u);
    rg0 = live->fuse.bird_reject_gate;
    CHECK(z8p_np2k_bird_fuse(c, r) == 0 &&
          live->fuse.bird_reject_gate == rg0 + 1u,
          "Rev14-1 relaxed second reuse rejected");

    /* ---- 2. Tier 1 near_sup leak closed ---------------------------- */
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    memset(bb, 0, sizeof(bb));
    memset(raw, 0, sizeof(raw));
    live->h1_pad75[1] = 45u;
    live->h1_pad78 = (200u | (100u << 16));
    /* Rev15: the strong eye+crown/beak occlusion radius is 60 px, so the
     * near_sup leak is tested just beyond it (65 px). */
    np2k_v4_box(&bb[0], 265u, 100u, 8u, 8u, 520u, 0u);   /* eye 65 px away */
    np2k_v4_box(&bb[1], 235u, 100u, 10u, 10u, 420u, 2u); /* beak 30 px away */
    np2k_0530_frame(bb, 2u, raw, 0u);
    CHECK(np2k_0530_cnt() == 0u,
          "Rev14-2 near_sup eye 65px from lock rejected cnt=%u",
          np2k_0530_cnt());

    /* ---- 3. H3-first stale done2 defer + H2 completion ------------- */
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    live->h1_pad75[1] = 10u;
    live->up_pend_fctx = 0ull;
    live->up_pend_n = 0u;
    memset(bb, 0, sizeof(bb));
    memset(raw, 0, sizeof(raw));
    np2k_0530_strong(bb, 0u);
    np2k_init_h3_frame();
    fc[0x26D2u] = 1u;
    np2k_h3_boxes_arg(bb, 4u, h3_va);
    CHECK(np2k_0530_cnt() == 0u &&
          live->up_pend_fctx == Z8P_NP2K_CTX_STATE_VA &&
          live->up_pend_n == 4u,
          "Rev14-3 stale done2 H3-first defers");
    np2k_0530_h2_raw(raw, 0u, h2_va);
    CHECK(np2k_0530_cnt() > 0u && live->up_pend_fctx == 0ull,
          "Rev14-3 H2 completes deferred frame cnt=%u",
          np2k_0530_cnt());

    /* ---- 4. Sony FoundStatus cold High + 3-frame Auto VERIFY -------- */
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    memset(bb, 0, sizeof(bb));
    memset(raw, 0, sizeof(raw));
    np2k_0530_strong(bb, 0u);
    for (f = 0u; f < 2u; f++) {
        np2k_0530_frame(bb, 4u, raw, 0u);
        CHECK(np2k_0530_cnt() == 0u && live->h1_pad75[0] == f + 1u &&
              z8p_np2k_rev14()->bird_cold_hold == 0u,
              "Rev14-4 Auto cold VERIFY frame=%u streak=%u",
              f, live->h1_pad75[0]);
    }
    np2k_0530_frame(bb, 4u, raw, 0u);
    CHECK(np2k_0530_cnt() > 0u && live->h1_pad75[0] == 3u &&
          z8p_np2k_rev14()->bird_cold_hold == 1u &&
          z8p_np2k_rev14()->bird_status == 5u,
          "Rev14-4 Auto cold frame3 injects streak=%u",
          live->h1_pad75[0]);
    /* Post-VERIFY cold hold tracks a 35 px/frame move (<= 44 px). */
    np2k_0530_strong(bb, 35u);
    np2k_0530_frame(bb, 4u, raw, 0u);
    CHECK(z8p_np2k_rev14()->bird_cold_hold == 1u &&
          z8p_np2k_rev14()->bird_cold_miss == 0u &&
          z8p_np2k_rev14()->bird_status == 5u &&
          live->h1_pad78 == (235u | (150u << 16)) &&
          live->h1_pad75[0] == 3u,
          "Rev14-4 cold hold tracks 35px move xy=0x%x",
          live->h1_pad78);
    /* Up to 3 missed frames tolerated, 4th miss drops the hold. */
    np2k_0530_frame(bb, 0u, raw, 0u);
    CHECK(z8p_np2k_rev14()->bird_cold_hold == 1u &&
          z8p_np2k_rev14()->bird_cold_miss == 1u &&
          live->h1_pad75[0] == 3u,
          "Rev15 cold hold tolerates miss1");
    np2k_0530_frame(bb, 0u, raw, 0u);
    CHECK(z8p_np2k_rev14()->bird_cold_hold == 1u &&
          z8p_np2k_rev14()->bird_cold_miss == 2u &&
          live->h1_pad75[0] == 3u,
          "Rev15 cold hold tolerates miss2");
    np2k_0530_frame(bb, 0u, raw, 0u);
    CHECK(z8p_np2k_rev14()->bird_cold_hold == 1u &&
          z8p_np2k_rev14()->bird_cold_miss == 3u &&
          live->h1_pad75[0] == 3u,
          "Rev15 cold hold tolerates miss3");
    np2k_0530_frame(bb, 0u, raw, 0u);
    CHECK(z8p_np2k_rev14()->bird_cold_hold == 0u &&
          z8p_np2k_rev14()->bird_cold_miss == 0u &&
          live->h1_pad75[0] == 0u,
          "Rev15 cold hold drops on fourth miss");
    /* > 44 px move breaks the cold hold without injecting. */
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    memset(raw, 0, sizeof(raw));
    np2k_0530_strong(bb, 0u);
    for (f = 0u; f < 3u; f++) np2k_0530_frame(bb, 4u, raw, 0u);
    np2k_0530_strong(bb, 50u);
    np2k_0530_frame(bb, 4u, raw, 0u);
    CHECK(z8p_np2k_rev14()->bird_cold_hold == 0u &&
          z8p_np2k_rev14()->bird_status == 4u &&
          live->h1_pad75[0] == 1u,
          "Rev14-4 cold hold drops on >44px move");
    /* Cold High floor: 300/240 rejected. */
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    memset(bb, 0, sizeof(bb));
    memset(raw, 0, sizeof(raw));
    np2k_v4_box(&bb[0], 200u, 100u, 8u, 8u, 300u, 0u);
    np2k_v4_box(&bb[1], 203u, 96u, 10u, 10u, 240u, 3u);
    for (f = 0u; f < 3u; f++) np2k_0530_frame(bb, 2u, raw, 0u);
    CHECK(np2k_0530_cnt() == 0u && live->h1_pad75[0] == 0u,
          "Rev14-4 cold High floor rejects 300/240");

    /* State-0 body-only moderate eye needs 2 frames (bird_s0_ver_cnt). */
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    memset(bb, 0, sizeof(bb));
    memset(raw, 0, sizeof(raw));
    np2k_v4_box(&raw[0], 200u, 150u, 80u, 80u, 900u, 6u); /* native body */
    np2k_v4_box(&bb[0], 200u, 100u, 8u, 8u, 350u, 0u);    /* moderate eye */
    np2k_v4_box(&bb[1], 203u, 96u, 10u, 10u, 300u, 3u);   /* moderate crown */
    np2k_0530_frame(bb, 2u, raw, 1u);
    CHECK(np2k_0530_cnt() == 0u &&
          z8p_np2k_rev14()->bird_s0_ver_cnt == 1u &&
          z8p_np2k_rev14()->bird_s0_ver_x == 200u &&
          z8p_np2k_rev14()->bird_s0_ver_y == 100u,
          "Rev14-4 State0 moderate frame1 ver=%u",
          z8p_np2k_rev14()->bird_s0_ver_cnt);
    /* same frame_ctx does not advance the verifier twice */
    np2k_0530_frame(bb, 2u, raw, 1u);
    CHECK(np2k_0530_cnt() == 0u &&
          z8p_np2k_rev14()->bird_s0_ver_cnt == 1u,
          "Rev14-4 State0 single advance per frame");
    z8p_np2k_rev14()->bird_s0_fctx = 0ull;
    np2k_0530_frame(bb, 2u, raw, 1u);
    CHECK(np2k_0530_cnt() > 0u,
          "Rev14-4 State0 moderate frame2 promotes cnt=%u",
          np2k_0530_cnt());
    /* >24 px move resets the State-0 verifier to 1. */
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    memset(bb, 0, sizeof(bb));
    memset(raw, 0, sizeof(raw));
    np2k_v4_box(&raw[0], 200u, 150u, 80u, 80u, 900u, 6u);
    np2k_v4_box(&bb[0], 200u, 100u, 8u, 8u, 350u, 0u);
    np2k_v4_box(&bb[1], 203u, 96u, 10u, 10u, 300u, 3u);
    np2k_0530_frame(bb, 2u, raw, 1u);
    z8p_np2k_rev14()->bird_s0_fctx = 0ull;
    np2k_v4_box(&bb[0], 230u, 125u, 8u, 8u, 350u, 0u);
    np2k_v4_box(&bb[1], 233u, 121u, 10u, 10u, 300u, 3u);
    np2k_0530_frame(bb, 2u, raw, 1u);
    CHECK(np2k_0530_cnt() == 0u &&
          z8p_np2k_rev14()->bird_s0_ver_cnt == 1u &&
          z8p_np2k_rev14()->bird_s0_ver_x == 230u,
          "Rev14-4 State0 >24px resets ver=%u",
          z8p_np2k_rev14()->bird_s0_ver_cnt);
    /* >500 ms resets the State-0 verifier to 1. */
    z8p_np2k_rev14()->bird_s0_fctx = 0ull;
    z8p_test_cv += 40000000ull; /* +640 ms > 500 ms */
    np2k_0530_frame(bb, 2u, raw, 1u);
    CHECK(np2k_0530_cnt() == 0u &&
          z8p_np2k_rev14()->bird_s0_ver_cnt == 1u,
          "Rev14-4 State0 >500ms resets ver=%u",
          z8p_np2k_rev14()->bird_s0_ver_cnt);
    /* body loss clears the State-0 verifier (warm State 1 path). */
    memset(raw, 0, sizeof(raw));
    np2k_0530_frame(bb, 2u, raw, 0u);
    CHECK(z8p_np2k_rev14()->bird_s0_ver_cnt == 0u,
          "Rev14-4 State0 body loss clears verifier");
    /* High eye promotes on frame 1. */
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    memset(bb, 0, sizeof(bb));
    memset(raw, 0, sizeof(raw));
    np2k_v4_box(&raw[0], 200u, 150u, 80u, 80u, 900u, 6u);
    np2k_rev14_eye_part(bb, 200u, 100u);
    np2k_0530_frame(bb, 2u, raw, 1u);
    CHECK(np2k_0530_cnt() > 0u,
          "Rev14-4 State0 High eye promotes frame1 cnt=%u",
          np2k_0530_cnt());
    /* n_nh != 0 promotes a moderate eye on frame 1. */
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    memset(bb, 0, sizeof(bb));
    memset(raw, 0, sizeof(raw));
    np2k_v4_box(&raw[0], 200u, 100u, 60u, 60u, 900u, 7u); /* native head */
    np2k_v4_box(&bb[0], 200u, 100u, 8u, 8u, 350u, 0u);
    np2k_v4_box(&bb[1], 203u, 96u, 10u, 10u, 300u, 3u);
    np2k_0530_frame(bb, 2u, raw, 1u);
    CHECK(np2k_0530_cnt() > 0u,
          "Rev14-4 State0 n_nh!=0 promotes frame1 cnt=%u",
          np2k_0530_cnt());
    /* Mode switch (H1 mode != 5) clears the State-0 verifier and Bird pad. */
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    memset(bb, 0, sizeof(bb));
    memset(raw, 0, sizeof(raw));
    np2k_v4_box(&raw[0], 200u, 150u, 80u, 80u, 900u, 6u);
    np2k_v4_box(&bb[0], 200u, 100u, 8u, 8u, 350u, 0u);
    np2k_v4_box(&bb[1], 203u, 96u, 10u, 10u, 300u, 3u);
    np2k_0530_frame(bb, 2u, raw, 1u);
    CHECK(z8p_np2k_rev14()->bird_s0_ver_cnt == 1u,
          "Rev14-4 pre-mode-switch ver=%u",
          z8p_np2k_rev14()->bird_s0_ver_cnt);
    put32le(g_np2k_arena + 0x1000u + 0x2C94u, 2u);
    z8p_h1_safe_launch(Z8P_NP2K_CTX_STATE_VA, Z8P_NP2K_FRAME_LO_VA);
    CHECK(z8p_np2k_rev14()->bird_s0_ver_cnt == 0u &&
          z8p_np2k_rev14()->bird_s0_fctx == 0ull,
          "Rev14-4 mode switch clears State0 verifier");

    /* ---- 5. Atomic af_roi_pack ownership/expiry -------------------- */
    live = np2k_0529_setup(c);
    if (z8p_npd_state() != 0) {
        saved_npd_magic = z8p_npd_state()->magic;
        z8p_npd_state()->magic = 0u;
    }
    np2k_rev14_h1_roi(2u, 2u, 2u, 0u, 0u, 0u, 0u, 0u,
                      1000u, 800u, 1600u, 1200u);
    rv = z8p_np2k_rev14();
    CHECK(rv != 0 && rv->magic == Z8P_NP2K_REV14_MAGIC &&
          rv->af_roi_pack != 0ull &&
          ((rv->af_roi_pack >> 34) & 3u) == 1u,
          "Rev14-5 AF_ALIGN pack works with uninitialized NPD state");
    if (z8p_npd_state() != 0) z8p_npd_state()->magic = saved_npd_magic;
    /* Invalid Active-3D (d0_w == 0) must clear, never fall through to the
     * stale AF_ALIGN cfg coordinates. */
    np2k_rev14_h1_roi(2u, 5u, 5u, 1u, 0u, 60u, 100u, 100u,
                      1000u, 800u, 1600u, 1200u);
    CHECK(z8p_np2k_rev14()->af_roi_pack == 0ull,
          "Rev14-5 invalid 3D d0_w=0 clears pack (no cfg fallthrough)");
    /* H1 early fail exit also clears the pack. */
    np2k_rev14_h1_roi(2u, 2u, 2u, 0u, 0u, 0u, 0u, 0u,
                      1000u, 800u, 1600u, 1200u);
    CHECK(z8p_np2k_rev14()->af_roi_pack != 0ull,
          "Rev14-5 pre-fail pack is nonzero");
    c->r16.lv_on = 0u;
    z8p_h1_safe_launch(Z8P_NP2K_CTX_STATE_VA, Z8P_NP2K_FRAME_LO_VA);
    CHECK(z8p_np2k_rev14()->af_roi_pack == 0ull,
          "Rev14-5 H1 early fail clears ROI pack");
    c->r16.lv_on = 1u;
    /* Fresh SLAVE ROI blocks an outside eye; expired > 60 ms allows it. */
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    rv = z8p_np2k_rev14();
    rv->af_roi_pack = np2k_rev14_pack_ts(
        2u, 300u, 200u, 350u, 250u,
        (uint32_t)(((z8p_test_cv >> 16) & 0x0FFFFFFFull) - 500u));
    np2k_rev14_eye_part(bb, 186u, 121u);
    np2k_h3_boxes(bb, 2u);
    r = np2k_rev14_bird_p0(++seq, 4128u, 2752u, 400u, 300u);
    CHECK(z8p_np2k_bird_fuse(c, r) == 1,
          "Rev14-5 expired af_roi_pack >60ms ignored");
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    rv = z8p_np2k_rev14();
    rv->af_roi_pack = np2k_rev14_pack_cv(
        2u, 300u, 200u, 350u, 250u, z8p_test_cv);
    np2k_rev14_eye_part(bb, 186u, 121u);
    np2k_h3_boxes(bb, 2u);
    r = np2k_rev14_bird_p0(++seq, 4128u, 2752u, 400u, 300u);
    rg0 = live->fuse.bird_reject_gate;
    CHECK(z8p_np2k_bird_fuse(c, r) == 0 &&
          live->fuse.bird_reject_gate == rg0 + 1u,
          "Rev14-5 fresh af_roi_pack SLAVE blocks outside eye");

    /* ---- 6. People AF_ALIGN AABB + pre-add filter + lock clear ----- */
    /* head outside ROI, enclosing body overlaps ROI => passes. */
    live = np2k_0529_setup(c);
    np2k_rev14_h1_roi(2u, 2u, 2u, 0u, 0u, 0u, 0u, 0u,
                      1000u, 800u, 1600u, 1200u);
    live->up_native_seen_cv = z8p_test_cv;
    np2k_init_h2_frame(0x713u, 1u, 1u);
    memset(bb, 0, sizeof(bb));
    np2k_v4_box(&bb[0], 300u, 128u, 24u, 24u, 400u, 3u);  /* head outside */
    np2k_v4_box(&bb[1], 300u, 140u, 8u, 8u, 350u, 1u);    /* nose */
    np2k_v4_box(&bb[2], 250u, 130u, 200u, 80u, 600u, 9u); /* body spans ROI */
    np2k_h2_boxes_arg(bb, 3u, h2_va);
    CHECK(np2k_get32(bkt + 2u * 0x148u + 0x140u) == 1u,
          "Rev14-6 head outside ROI + enclosing body overlaps passes");
    live = np2k_0529_setup(c);
    np2k_rev14_h1_roi(2u, 2u, 2u, 0u, 0u, 0u, 0u, 0u,
                      1000u, 800u, 1600u, 1200u);
    live->up_native_seen_cv = z8p_test_cv;
    np2k_init_h2_frame(0x713u, 1u, 1u);
    np2k_h2_boxes_arg(bb, 2u, h2_va); /* head+nose only, no body */
    CHECK(np2k_get32(bkt + 2u * 0x148u + 0x140u) == 0u,
          "Rev14-6 head outside ROI without body is filtered");
    /* 4 outside high-score bystanders cannot crowd out the 5th in-ROI. */
    live = np2k_0529_setup(c);
    np2k_rev14_h1_roi(2u, 2u, 2u, 0u, 0u, 0u, 0u, 0u,
                      1000u, 800u, 1600u, 1200u);
    live->up_native_seen_cv = z8p_test_cv;
    np2k_init_h2_frame(0x713u, 1u, 1u);
    memset(bb, 0, sizeof(bb));
    for (i = 0u; i < 4u; i++) {
        uint32_t bx = (i & 1u) ? 360u : 320u;
        uint32_t by = (i & 2u) ? 190u : 70u;
        np2k_v4_box(&bb[i * 2u], bx, by, 24u, 24u, 520u, 3u);
        np2k_v4_box(&bb[i * 2u + 1u], bx, by + 10u, 8u, 8u, 450u, 1u);
    }
    np2k_v4_box(&bb[8], 200u, 128u, 24u, 24u, 400u, 3u);
    np2k_v4_box(&bb[9], 200u, 140u, 8u, 8u, 350u, 1u);
    np2k_h2_boxes_arg(bb, 10u, h2_va);
    CHECK(np2k_get32(bkt + 2u * 0x148u + 0x140u) == 1u &&
          np2k_get32(bkt + 2u * 0x148u + 0x00u) == 1000u &&
          np2k_get32(bkt + 2u * 0x148u + 0x04u) == 640u,
          "Rev14-6 in-ROI 5th person not crowded out head=%u,%u",
          np2k_get32(bkt + 2u * 0x148u + 0x00u),
          np2k_get32(bkt + 2u * 0x148u + 0x04u));
    /* stale up_lock_valid outside ROI is cleared. */
    live = np2k_0529_setup(c);
    np2k_rev14_h1_roi(2u, 2u, 2u, 0u, 0u, 0u, 0u, 0u,
                      1000u, 800u, 1600u, 1200u);
    live->up_lock_valid = 1u;
    live->up_lock_cv = z8p_test_cv;
    live->up_lock_x = 350u;
    live->up_lock_y = 220u;
    live->up_lock_w = 20u;
    live->up_lock_h = 20u;
    np2k_init_h2_frame(0x713u, 1u, 1u);
    memset(bb, 0, sizeof(bb));
    np2k_v4_box(&bb[0], 200u, 128u, 24u, 24u, 100u, 3u); /* weak, no cand */
    np2k_h2_boxes_arg(bb, 1u, h2_va);
    CHECK(live->up_lock_valid == 0u,
          "Rev14-6 stale up_lock_valid outside ROI cleared");
    /* State-0 native Face exemption keeps the outside-ROI eye promotion. */
    live = np2k_0529_setup(c);
    np2k_rev14_h1_roi(2u, 2u, 2u, 0u, 0u, 0u, 0u, 0u,
                      1000u, 800u, 1600u, 1200u);
    live->up_native_seen_cv = z8p_test_cv;
    np2k_init_h2_frame(0x713u, 1u, 1u);
    put32le(bkt + 0x00u, 1500u);
    put32le(bkt + 0x04u, 620u);
    put32le(bkt + 0x08u, 100u);
    put32le(bkt + 0x140u, 1u);
    memset(bb, 0, sizeof(bb));
    np2k_v4_box(&bb[0], 300u, 128u, 8u, 8u, 520u, 0u);
    np2k_v4_box(&bb[1], 300u, 124u, 20u, 20u, 420u, 3u);
    np2k_h2_boxes_arg(bb, 2u, h2_va);
    CHECK(np2k_get32(bkt + 4u * 0x148u + 0x140u) == 1u &&
          np2k_get32(bkt + 4u * 0x148u + 0x00u) == 1500u &&
          np2k_get32(bkt + 4u * 0x148u + 0x04u) == 640u,
          "Rev14-6 State0 native Face exempts outside-ROI eye promotion");

    /* ---- 7. 3D-Tracking SLAVE Bird/People + escape hatch ----------- */
    /* SLAVE Bird cold needs 2 frames (ROI active => spec_max == 2). */
    live = np2k_0529_setup(c);
    np2k_rev14_h1_roi(5u, 5u, 5u, 1u, 300u, 200u, 1378u, 918u,
                      0u, 0u, 0u, 0u);
    CHECK(c->np2k_dual.mode_2c94 == 5u &&
          z8p_np2k_rev14()->af_roi_pack != 0ull,
          "Rev14-7 SLAVE Bird ROI armed");
    memset(bb, 0, sizeof(bb));
    memset(raw, 0, sizeof(raw));
    np2k_0530_strong(bb, 0u);
    np2k_0530_frame(bb, 4u, raw, 0u);
    CHECK(np2k_0530_cnt() == 0u && live->h1_pad75[0] == 1u,
          "Rev14-7 SLAVE Bird cold frame1 holds");
    np2k_0530_frame(bb, 4u, raw, 0u);
    CHECK(np2k_0530_cnt() > 0u && live->h1_pad75[0] == 2u,
          "Rev14-7 SLAVE Bird 2-frame cold VERIFY injects");
    /* SLAVE moving box downstream (Bird). */
    live = np2k_0529_setup(c);
    np2k_rev14_h1_roi(5u, 5u, 5u, 1u, 300u, 200u, 1378u, 918u,
                      0u, 0u, 0u, 0u);
    c->np2k_dual.mode_2c94 = 5u;
    np2k_rev14_eye_part(bb, 186u, 121u);
    np2k_h3_boxes(bb, 2u);
    r = np2k_rev14_bird_p0(++seq, 4128u, 2752u, 300u, 200u);
    CHECK(z8p_np2k_bird_fuse(c, r) == 1,
          "Rev14-7 SLAVE moving Bird frame1");
    np2k_rev14_eye_part(bb, 200u, 130u);
    np2k_h3_boxes(bb, 2u);
    r = np2k_rev14_bird_p0(++seq, 4300u, 2795u, 300u, 200u);
    CHECK(z8p_np2k_bird_fuse(c, r) == 1,
          "Rev14-7 SLAVE moving Bird frame2 tracks");
    /* SLAVE moving box downstream (People Case 1). */
    live = np2k_0529_setup(c);
    np2k_rev14_h1_roi(2u, 5u, 5u, 1u, 300u, 200u, 1378u, 918u,
                      0u, 0u, 0u, 0u);
    np2k_rev14_eye_part(bb, 186u, 121u);
    np2k_h2_boxes(bb, 2u);
    r = np2k_new_result(0x100000u, 2u, ++seq);
    rec = r + 0x10u;
    np2k_people_rec(r, 900u);
    np2k_part(rec, 0u, 4128u, 2752u, 400u, 400u, 900u, 0u);
    CHECK(z8p_np2k_people_fuse(c, r) == 1,
          "Rev14-7 SLAVE moving People frame1");
    np2k_rev14_eye_part(bb, 200u, 130u);
    np2k_h2_boxes(bb, 2u);
    r = np2k_new_result(0x100000u, 2u, ++seq);
    rec = r + 0x10u;
    np2k_people_rec(r, 900u);
    np2k_part(rec, 0u, 4300u, 2795u, 400u, 400u, 900u, 0u);
    CHECK(z8p_np2k_people_fuse(c, r) == 1,
          "Rev14-7 SLAVE moving People frame2 tracks");
    /* State-0 n_nh != 0 ROI exemption under SLAVE. */
    live = np2k_0529_setup(c);
    np2k_rev14_h1_roi(5u, 5u, 5u, 1u, 300u, 200u, 1378u, 918u,
                      0u, 0u, 0u, 0u);
    memset(bb, 0, sizeof(bb));
    memset(raw, 0, sizeof(raw));
    np2k_v4_box(&raw[0], 100u, 100u, 60u, 60u, 900u, 7u); /* native head */
    np2k_v4_box(&bb[0], 100u, 100u, 8u, 8u, 350u, 0u);    /* outside ROI */
    np2k_v4_box(&bb[1], 103u, 96u, 10u, 10u, 300u, 3u);
    np2k_0530_frame(bb, 2u, raw, 1u);
    CHECK(np2k_0530_b32(11u, 0x140u) == 1u,
          "Rev14-7 State0 n_nh!=0 ROI exemption cnt=%u",
          np2k_0530_b32(11u, 0x140u));
    /* 3-frame slave_out_nat_cnt escape hatch then 3-frame cold inject. */
    live = np2k_0529_setup(c);
    np2k_rev14_h1_roi(5u, 5u, 5u, 1u, 300u, 200u, 1378u, 918u,
                      0u, 0u, 0u, 0u);
    memset(bb, 0, sizeof(bb));
    memset(raw, 0, sizeof(raw));
    np2k_v4_box(&raw[0], 300u, 200u, 80u, 60u, 900u, 6u); /* outside ROI */
    for (i = 0u; i < 3u; i++) np2k_0530_h2_raw(raw, 1u, h2_va);
    CHECK(z8p_np2k_rev14()->slave_out_nat_cnt == 3u,
          "Rev14-7 3-frame slave_out_nat_cnt escape cnt=%u",
          z8p_np2k_rev14()->slave_out_nat_cnt);
    live->h1_pad75[1] = 0u; /* cold again */
    memset(raw, 0, sizeof(raw));
    np2k_0530_strong(bb, 100u); /* boxes outside ROI */
    np2k_0530_frame(bb, 4u, raw, 0u);
    CHECK(np2k_0530_cnt() == 0u,
          "Rev14-7 escaped frame1 still VERIFY");
    np2k_0530_frame(bb, 4u, raw, 0u);
    CHECK(np2k_0530_cnt() == 0u,
          "Rev14-7 escaped frame2 still VERIFY");
    np2k_0530_frame(bb, 4u, raw, 0u);
    CHECK(np2k_0530_cnt() > 0u,
          "Rev14-7 escaped 3-frame cold outside ROI injects");
    /* Auto-Area (d0_mode == 6) has no ROI pack and 3-frame full-frame. */
    live = np2k_0529_setup(c);
    np2k_rev14_h1_roi(5u, 6u, 5u, 1u, 300u, 200u, 1378u, 918u,
                      1000u, 800u, 1600u, 1200u);
    CHECK(z8p_np2k_rev14()->af_roi_pack == 0ull,
          "Rev14-7 Auto-Area d0_mode=6 clears ROI pack");
    memset(bb, 0, sizeof(bb));
    memset(raw, 0, sizeof(raw));
    np2k_0530_strong(bb, 100u);
    np2k_0530_frame(bb, 4u, raw, 0u);
    CHECK(np2k_0530_cnt() == 0u && live->h1_pad75[0] == 1u,
          "Rev14-7 Auto-Area frame1 VERIFY");
    np2k_0530_frame(bb, 4u, raw, 0u);
    CHECK(np2k_0530_cnt() == 0u && live->h1_pad75[0] == 2u,
          "Rev14-7 Auto-Area frame2 VERIFY");
    np2k_0530_frame(bb, 4u, raw, 0u);
    CHECK(np2k_0530_cnt() > 0u && live->h1_pad75[0] == 3u,
          "Rev14-7 Auto-Area 3-frame full-frame injects");

    printf("R0514 Rev14 PASS downstream 40/65ms + seqlock/reuse, "
           "near_sup leak closed, stale-done2 defer, cold High + 3-frame "
           "Auto VERIFY + hold/miss, State0 2-frame verify, atomic ROI "
           "pack/expiry/no-fallthrough, AF_ALIGN AABB + pre-add + lock "
           "clear, SLAVE moving Bird/People + 2-frame + escape + Auto\n");
}

/* ------------------------------------------------------------------ */
/* Rev15: 3D-Tracking anti-hijack, d2_act==0 live D[0] tracking, and    */
/* People/Bird brief-occlusion LH hold.                                */
/* ------------------------------------------------------------------ */
static void test_rel0515_rev15(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    z8p_np2k_live_t *live;
    z8p_np2k_rev14_t *rv;
    uint8_t *fc = g_np2k_ctx2;
    uint8_t *bkt = g_np2k_ctx2 + 0x60u;
    uint64_t h2_va = Z8P_NP2K_CTX_STATE_VA + 0x29A8ull;
    uint64_t h3_va = Z8P_NP2K_CTX_STATE_VA + 0x29F8ull;
    np2k_tbox_t bb[6], raw[2];
    uint64_t p;
    uint32_t i, f, ms;

    /* ---- 1. 3D d2_act==0 live D[0] tracking (never snap to cfg) ------ */
    live = np2k_0529_setup(c);
    np2k_rev14_h1_roi(2u, 5u, 5u, 0u, 300u, 200u, 2000u, 500u,
                      1000u, 800u, 1600u, 1200u);
    p = z8p_np2k_rev14()->af_roi_pack;
    CHECK(p != 0ull && ((p >> 34) & 3u) == 1u &&
          (p & 0x1FFu) == 240u && ((p >> 9) & 0xFFu) == 38u &&
          ((p >> 17) & 0x1FFu) == 318u && ((p >> 26) & 0xFFu) == 102u,
          "Rev15-1 d0=5 d2_act=0 tracks moved D[0] AF_ALIGN x=%u..%u y=%u..%u",
          (unsigned)(p & 0x1FFu), (unsigned)((p >> 17) & 0x1FFu),
          (unsigned)((p >> 9) & 0xFFu), (unsigned)((p >> 26) & 0xFFu));
    /* Invalid/zero D[0] (w=0) with d2_act==0 falls back to the cfg box. */
    live = np2k_0529_setup(c);
    np2k_rev14_h1_roi(2u, 5u, 5u, 0u, 0u, 0u, 2000u, 500u,
                      1000u, 800u, 1600u, 1200u);
    p = z8p_np2k_rev14()->af_roi_pack;
    CHECK(p != 0ull && ((p >> 34) & 3u) == 1u &&
          (p & 0x1FFu) == 123u && ((p >> 9) & 0xFFu) == 96u &&
          ((p >> 17) & 0x1FFu) == 239u && ((p >> 26) & 0xFFu) == 183u,
          "Rev15-1 invalid D[0] d2_act=0 falls back to cfg x=%u..%u y=%u..%u",
          (unsigned)(p & 0x1FFu), (unsigned)((p >> 17) & 0x1FFu),
          (unsigned)((p >> 9) & 0xFFu), (unsigned)((p >> 26) & 0xFFu));
    /* Active 3D SLAVE tightened radius (26..52 / 26..48). */
    live = np2k_0529_setup(c);
    np2k_rev14_h1_roi(2u, 5u, 5u, 1u, 300u, 200u, 2000u, 500u,
                      1000u, 800u, 1600u, 1200u);
    p = z8p_np2k_rev14()->af_roi_pack;
    CHECK(p != 0ull && ((p >> 34) & 3u) == 2u &&
          (p & 0x1FFu) == 242u && ((p >> 9) & 0xFFu) == 40u &&
          ((p >> 17) & 0x1FFu) == 316u && ((p >> 26) & 0xFFu) == 100u,
          "Rev15-1 SLAVE tightened ROI x=%u..%u y=%u..%u",
          (unsigned)(p & 0x1FFu), (unsigned)((p >> 17) & 0x1FFu),
          (unsigned)((p >> 9) & 0xFFu), (unsigned)((p >> 26) & 0xFFu));
    /* Active 3D with invalid D[0] still clears to 0ull (no cfg fallthrough). */
    live = np2k_0529_setup(c);
    np2k_rev14_h1_roi(2u, 5u, 5u, 1u, 0u, 0u, 2000u, 500u,
                      1000u, 800u, 1600u, 1200u);
    CHECK(z8p_np2k_rev14()->af_roi_pack == 0ull,
          "Rev15-1 d2_act=1 invalid D[0] clears pack");

    /* ---- 2. People 700 ms lock_fresh + SLAVE occlusion +16 px -------- */
    for (i = 0u; i < 2u; i++) {
        ms = (i == 0u) ? 550u : 750u;
        live = np2k_0529_setup(c);
        c->np2k_dual.mode_2c94 = 2u;
        rv = z8p_np2k_rev14();
        rv->af_roi_pack = np2k_rev14_pack_cv(1u, 50u, 50u, 350u, 200u,
                                             z8p_test_cv);
        live->up_native_seen_cv = z8p_test_cv;
        live->up_lock_valid = 1u;
        live->up_lock_x = 100u; live->up_lock_y = 100u;
        live->up_lock_w = 20u; live->up_lock_h = 20u;
        live->up_lock_cv = z8p_test_cv - (uint64_t)ms * 62500ull;
        np2k_init_h2_frame(0x713u, 1u, 1u);
        memset(bb, 0, sizeof(bb));
        np2k_v4_box(&bb[0], 300u, 128u, 8u, 8u, 300u, 0u);
        np2k_v4_box(&bb[1], 300u, 124u, 20u, 20u, 450u, 3u);
        np2k_h2_boxes_arg(bb, 2u, h2_va);
        if (i == 0u) {
            CHECK(np2k_0530_b32(2u, 0x140u) == 0u &&
                  live->up_lock_valid == 1u,
                  "Rev15-2 lock_fresh holds at 550ms cnt=%u",
                  np2k_0530_b32(2u, 0x140u));
        } else {
            CHECK(np2k_0530_b32(2u, 0x140u) == 1u,
                  "Rev15-2 lock_fresh drops at 750ms cnt=%u",
                  np2k_0530_b32(2u, 0x140u));
        }
    }
    /* SLAVE brief-occlusion +16 px expansion during 80..600 ms recovers an
     * emerging target just outside the original ROI. */
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 2u;
    rv = z8p_np2k_rev14();
    rv->af_roi_pack = np2k_rev14_pack_cv(2u, 150u, 100u, 250u, 180u,
                                         z8p_test_cv);
    live->up_native_seen_cv = z8p_test_cv;
    live->up_last_ok_cv = z8p_test_cv - 300ull * 62500ull;
    np2k_init_h2_frame(0x713u, 1u, 1u);
    memset(bb, 0, sizeof(bb));
    np2k_v4_box(&bb[0], 140u, 140u, 8u, 8u, 520u, 0u);
    np2k_v4_box(&bb[1], 140u, 136u, 8u, 8u, 450u, 3u);
    np2k_h2_boxes_arg(bb, 2u, h2_va);
    CHECK(np2k_0530_b32(2u, 0x140u) == 1u &&
          np2k_0530_b32(4u, 0x140u) == 1u,
          "Rev15-2 SLAVE +16px occlusion expansion recovers target b2=%u",
          np2k_0530_b32(2u, 0x140u));
    /* Same boxes without the occlusion window: outside ROI -> rejected. */
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 2u;
    rv = z8p_np2k_rev14();
    rv->af_roi_pack = np2k_rev14_pack_cv(2u, 150u, 100u, 250u, 180u,
                                         z8p_test_cv);
    live->up_native_seen_cv = z8p_test_cv;
    live->up_last_ok_cv = 0ull;
    np2k_init_h2_frame(0x713u, 1u, 1u);
    memset(bb, 0, sizeof(bb));
    np2k_v4_box(&bb[0], 140u, 140u, 8u, 8u, 520u, 0u);
    np2k_v4_box(&bb[1], 140u, 136u, 8u, 8u, 450u, 3u);
    np2k_h2_boxes_arg(bb, 2u, h2_va);
    CHECK(np2k_0530_b32(2u, 0x140u) == 0u,
          "Rev15-2 no occlusion window rejects outside-ROI candidate");

    /* ---- 3. People State 0 multi-slot ROI weld ----------------------- */
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 2u;
    rv = z8p_np2k_rev14();
    rv->af_roi_pack = np2k_rev14_pack_cv(2u, 150u, 100u, 250u, 180u,
                                         z8p_test_cv);
    live->up_native_seen_cv = z8p_test_cv;
    np2k_init_h2_frame(0x713u, 1u, 1u);
    /* bkt0[0] outside ROI (but inside the +20 px protection box), 384-space
     * centre (135,140); bkt0[1] inside ROI centre (200,140). */
    put32le(bkt + 0x00u, 675u);
    put32le(bkt + 0x04u, 700u);
    put32le(bkt + 0x08u, 100u);
    put32le(bkt + 0x0Cu, 100u);
    put32le(bkt + 0x20u, 1000u);
    put32le(bkt + 0x24u, 700u);
    put32le(bkt + 0x28u, 100u);
    put32le(bkt + 0x2Cu, 100u);
    put32le(bkt + 0x140u, 2u);
    memset(bb, 0, sizeof(bb));
    np2k_v4_box(&bb[0], 200u, 140u, 8u, 8u, 520u, 0u);
    np2k_v4_box(&bb[1], 200u, 136u, 20u, 20u, 450u, 3u);
    np2k_h2_boxes_arg(bb, 2u, h2_va);
    CHECK(live->up_lock_valid == 1u && live->up_lock_x == 200u &&
          live->up_lock_y == 136u &&
          np2k_0530_b32(4u, 0x140u) == 1u &&
          np2k_0530_b32(4u, 0x00u) == 1000u &&
          np2k_0530_b32(4u, 0x04u) == 700u &&
          np2k_0530_b32(0u, 0x140u) == 2u,
          "Rev15-3 State0 multi-slot welds in-ROI bkt0[1] lock=%u,%u eye=%u,%u",
          live->up_lock_x, live->up_lock_y,
          np2k_0530_b32(4u, 0x00u), np2k_0530_b32(4u, 0x04u));

    /* ---- 4. People 3D active-tracking reversible bystander prune ----- */
    live = np2k_0529_setup(c);
    np2k_rev14_h1_roi(2u, 5u, 5u, 1u, 300u, 200u, 1378u, 918u,
                      0u, 0u, 0u, 0u);
    live->up_native_seen_cv = z8p_test_cv;
    np2k_init_h2_frame(0x713u, 1u, 1u);
    for (i = 0u; i < 3u; i++) {
        uint32_t bo = i * 0x148u;
        put32le(bkt + bo + 0x00u, 1600u);
        put32le(bkt + bo + 0x04u, 250u);
        put32le(bkt + bo + 0x08u, 100u);
        put32le(bkt + bo + 0x0Cu, 100u);
        put32le(bkt + bo + 0x140u, 1u);
    }
    memset(bb, 0, sizeof(bb));
    np2k_v4_box(&bb[0], 192u, 128u, 8u, 8u, 520u, 0u);
    np2k_v4_box(&bb[1], 192u, 124u, 20u, 20u, 450u, 3u);
    np2k_h2_boxes_arg(bb, 2u, h2_va);
    CHECK(np2k_0530_b32(0u, 0x140u) == 1u &&
          np2k_0530_b32(0u, 0x00u) == 960u &&
          np2k_0530_b32(2u, 0x140u) == 1u &&
          np2k_0530_b32(4u, 0x140u) == 1u &&
          np2k_0530_b32(4u, 0x00u) == 960u &&
          np2k_0530_b32(4u, 0x04u) == 640u &&
          z8p_np2k_rev14()->ppl_slave_out_cnt == 0u,
          "Rev15-4 outside bystander pruned, inside 0x1F injects b0=%u b4=%u",
          np2k_0530_b32(0u, 0x140u), np2k_0530_b32(4u, 0x140u));
    /* Release d2_act=0: pruning stops and the outside native box survives. */
    np2k_rev14_h1_roi(2u, 5u, 5u, 0u, 300u, 200u, 1378u, 918u,
                      0u, 0u, 0u, 0u);
    live->up_native_seen_cv = z8p_test_cv;
    np2k_init_h2_frame(0x713u, 1u, 1u);
    put32le(bkt + 0x00u, 1600u);
    put32le(bkt + 0x04u, 250u);
    put32le(bkt + 0x08u, 100u);
    put32le(bkt + 0x0Cu, 100u);
    put32le(bkt + 0x140u, 1u);
    memset(bb, 0, sizeof(bb));
    np2k_v4_box(&bb[0], 50u, 50u, 8u, 8u, 100u, 0u);
    np2k_h2_boxes_arg(bb, 1u, h2_va);
    CHECK(np2k_0530_b32(0u, 0x140u) == 1u &&
          np2k_0530_b32(0u, 0x00u) == 1600u &&
          z8p_np2k_rev14()->ppl_slave_out_cnt == 0u,
          "Rev15-4 d2_act=0 stops pruning b0=%u x=%u",
          np2k_0530_b32(0u, 0x140u), np2k_0530_b32(0u, 0x00u));
    /* 4 consecutive empty-box frames with outside native: escape hatch keeps
     * the native buckets on the 4th frame. */
    np2k_rev14_h1_roi(2u, 5u, 5u, 1u, 300u, 200u, 1378u, 918u,
                      0u, 0u, 0u, 0u);
    for (f = 1u; f <= 4u; f++) {
        live->up_native_seen_cv = z8p_test_cv;
        np2k_init_h2_frame(0x713u, 1u, 1u);
        for (i = 0u; i < 3u; i++) {
            uint32_t bo = i * 0x148u;
            put32le(bkt + bo + 0x00u, 1600u);
            put32le(bkt + bo + 0x04u, 250u);
            put32le(bkt + bo + 0x08u, 100u);
            put32le(bkt + bo + 0x0Cu, 100u);
            put32le(bkt + bo + 0x140u, 1u);
        }
        memset(bb, 0, sizeof(bb));
        np2k_v4_box(&bb[0], 50u, 50u, 8u, 8u, 100u, 0u);
        np2k_h2_boxes_arg(bb, 1u, h2_va);
        if (f < 4u) {
            CHECK(z8p_np2k_rev14()->ppl_slave_out_cnt == f &&
                  np2k_0530_b32(0u, 0x140u) == 0u,
                  "Rev15-4 prune frame=%u out_cnt=%u b0=%u", f,
                  z8p_np2k_rev14()->ppl_slave_out_cnt,
                  np2k_0530_b32(0u, 0x140u));
        } else {
            CHECK(z8p_np2k_rev14()->ppl_slave_out_cnt == 4u &&
                  np2k_0530_b32(0u, 0x140u) == 1u &&
                  np2k_0530_b32(0u, 0x00u) == 1600u,
                  "Rev15-4 escape hatch preserves native b0=%u x=%u",
                  np2k_0530_b32(0u, 0x140u), np2k_0530_b32(0u, 0x00u));
        }
    }

    /* ---- 5. Bird brief-occlusion LH hold ----------------------------- */
    /* Strong eye 520 + crown 420 re-enters at 55 px (<= 60); weak eye 320 +
     * crown 240 at 48 px and strong at 65 px are rejected. */
    {
        static const struct {
            uint32_t off, esc, csc, want;
        } rc[3] = {
            {55u, 520u, 420u, 1u},
            {48u, 320u, 240u, 0u},
            {65u, 520u, 420u, 0u},
        };
        for (i = 0u; i < 3u; i++) {
            live = np2k_0529_setup(c);
            c->np2k_dual.mode_2c94 = 5u;
            memset(bb, 0, sizeof(bb));
            memset(raw, 0, sizeof(raw));
            np2k_v4_box(&raw[0], 100u, 120u, 80u, 60u, 900u, 6u);
            np2k_init_h3_frame();
            fc[0x26D2u] = 1u;
            np2k_0530_h2_raw(raw, 1u, h2_va);
            np2k_h3_boxes_arg(bb, 0u, h3_va);
            CHECK(live->h1_pad75[1] == 32u &&
                  live->h1_pad78 == (100u | (120u << 16)),
                  "Rev15-5 arm gate=%u xy=0x%x", live->h1_pad75[1],
                  live->h1_pad78);
            memset(bb, 0, sizeof(bb));
            memset(raw, 0, sizeof(raw));
            np2k_v4_box(&bb[0], 100u + rc[i].off, 120u, 8u, 8u,
                        rc[i].esc, 0u);
            np2k_v4_box(&bb[1], 103u + rc[i].off, 116u, 10u, 10u,
                        rc[i].csc, 3u);
            np2k_0530_frame(bb, 2u, raw, 0u);
            CHECK((np2k_0530_cnt() > 0u) == (rc[i].want != 0u),
                  "Rev15-5 occlusion re-entry off=%u eye=%u crown=%u cnt=%u",
                  rc[i].off, rc[i].esc, rc[i].csc, np2k_0530_cnt());
        }
    }
    /* Post-VERIFY cold hold survives 3 missed frames, drops on 4th. */
    live = np2k_0529_setup(c);
    c->np2k_dual.mode_2c94 = 5u;
    memset(bb, 0, sizeof(bb));
    memset(raw, 0, sizeof(raw));
    np2k_0530_strong(bb, 0u);
    for (f = 0u; f < 3u; f++) np2k_0530_frame(bb, 4u, raw, 0u);
    CHECK(z8p_np2k_rev14()->bird_cold_hold == 1u &&
          live->h1_pad75[0] == 3u,
          "Rev15-5 cold hold armed hold=%u",
          z8p_np2k_rev14()->bird_cold_hold);
    for (f = 0u; f < 3u; f++) {
        np2k_0530_frame(bb, 0u, raw, 0u);
        CHECK(z8p_np2k_rev14()->bird_cold_hold == 1u &&
              z8p_np2k_rev14()->bird_cold_miss == f + 1u,
              "Rev15-5 cold hold tolerates miss=%u", f + 1u);
    }
    np2k_0530_frame(bb, 0u, raw, 0u);
    CHECK(z8p_np2k_rev14()->bird_cold_hold == 0u &&
          z8p_np2k_rev14()->bird_cold_miss == 0u &&
          live->h1_pad75[0] == 0u,
          "Rev15-5 cold hold drops on 4th miss");
    /* Bird SLAVE +16 px expansion only while warm gate < 30. */
    for (i = 0u; i < 2u; i++) {
        uint32_t gs = (i == 0u) ? 25u : 31u;
        uint32_t want = (i == 0u) ? 1u : 0u;
        live = np2k_0529_setup(c);
        np2k_rev14_h1_roi(5u, 5u, 5u, 1u, 300u, 200u, 1378u, 918u,
                          0u, 0u, 0u, 0u);
        memset(bb, 0, sizeof(bb));
        memset(raw, 0, sizeof(raw));
        np2k_v4_box(&raw[0], 192u, 128u, 80u, 60u, 900u, 6u);
        np2k_init_h3_frame();
        fc[0x26D2u] = 1u;
        np2k_0530_h2_raw(raw, 1u, h2_va);
        np2k_h3_boxes_arg(bb, 0u, h3_va);
        live->h1_pad75[1] = gs;
        memset(bb, 0, sizeof(bb));
        memset(raw, 0, sizeof(raw));
        np2k_v4_box(&bb[0], 145u, 128u, 8u, 8u, 520u, 0u);
        np2k_v4_box(&bb[1], 148u, 124u, 10u, 10u, 420u, 3u);
        np2k_0530_frame(bb, 2u, raw, 0u);
        CHECK((np2k_0530_cnt() > 0u) == (want != 0u),
              "Rev15-5 Bird SLAVE expand gate=%u cnt=%u", gs,
              np2k_0530_cnt());
    }

    printf("R0515 Rev15 PASS 3D d2_act=0 live D[0] AF_ALIGN + cfg fallback, "
           "tight SLAVE 26..52/26..48, People 700ms lock_fresh + SLAVE "
           "+16px occlusion, State0 multi-slot ROI weld, reversible "
           "bystander prune + 4-frame escape, Bird 32-frame gate + 60px "
           "strong re-entry + 3-miss cold hold + SLAVE +16px expansion\n");
}

/* ------------------------------------------------------------------ */
/* Release 04.53.00: zero card FS emission, RAM logic unchanged        */
/* ------------------------------------------------------------------ */
#if !Z8P_CARD_LOGS_ENABLED
extern int z8p_boot_file_try(z8p_control_t *c);

static void test_rel0453_no_card_logs(void)
{
    z8p_control_t *c = (z8p_control_t *)z8p_test_control;
    uint32_t calls0 = g_card_fs_calls;

    CHECK(Z8P_CARD_LOGS_ENABLED == 0, "release flag is not active");
    CHECK(z8p_card_write("A:\\Z8BR_B2P.BIN", z8p_test_dma, 32u) == 0,
          "z8p_card_write wrote in release mode");

    c->b2p.ready = 1u;
    c->b2p.people_count = 3u;
    c->b2p.cand_count = 2u;
    CHECK(z8p_b2_write(c) == 0, "z8p_b2_write did not no-op");
    CHECK(c->b2p.writes == 0u, "b2p write counter advanced");

    c->l2.ready = 1u;
    c->l2.count = 7u;
    CHECK(z8p_l2_write(c) == 0, "z8p_l2_write did not no-op");
    CHECK(c->l2.writes == 0u, "l2 write counter advanced");

    c->af.veto_worker_alive = 1u;
    c->af.af_file_writes = 0u;
    CHECK(z8p_af_file_try(c) == 0, "z8p_af_file_try did not no-op");
    CHECK(c->af.af_file_writes == 0u, "AF file write counter advanced");

    c->boot_ok = 0u;
    c->files_ok = 0u;
    c->files_fail = 0u;
    CHECK(z8p_boot_file_try(c) == 0, "BOOT writer did not no-op");
    CHECK(c->boot_ok == 0u && c->files_ok == 0u && c->files_fail == 0u,
          "BOOT status changed in release mode");

    CHECK(g_card_fs_calls == calls0,
          "release emitted %u card FS calls",
          (unsigned)(g_card_fs_calls - calls0));
}
#endif

int main(int argc, char **argv)
{
    if (argc < 5) {
        fprintf(stderr, "usage: %s <outdir> <parser.py> <python> <testdir> "
                        "[crop_parser.py] [b2p_parser.py] [artifacts_dir]\n",
                argv[0]);
        return 2;
    }
    g_outdir = argv[1];
    if (argc >= 7) g_b2p_parser = argv[6];

    printf("stage5a2_host start outdir=%s\n", g_outdir);
#if Z8P_DUAL_STATE
    /* Dual-state host proof: the legacy union window is now np2k_dual, so
     * the inherited DUMP/IPU tests are intentionally N/A.  Exercise every
     * state machine that remains live in firmware, then the full 04.68
     * NP2K capture/fusion suite. */
    test_blobs_and_parity();
    test_r19_grid_vote();
    test_r19_err_coast();
    test_r19_animal_apply();
    test_rel0468_cal_apertures();
    test_rel0468_cal_hooks();
    test_rel0468_np2k_fusion();
    test_rel0471_skelmaster_60hz();
    test_rel0472_tree_upstream();
    test_rel0473_a7r6_clean_tree();
    test_rel0477_h20_fast_lock();
    test_rel0477_h20_fixes();
    test_rel0478_people_clean_af();
    test_rel0479_clean_merge_af();
    test_rel0480_h20_pressure_guard();
    test_rel0481_h20_fast_reacq();
    test_rel0482_bird_clean_merge();
    test_rel0483_clean_daily();
    test_rel0514_ipu_guard_probe();
    test_rel0529_v4_solvers();
    test_rel0530_bird_upin();
    test_rel0513_bird_rev13();
    test_rel0514_rev14();
    test_rel0515_rev15();
    printf("r20_clean_dual_host checks=%d failures=%d %s\n",
           g_checks, g_failures, (g_failures == 0) ? "PASS" : "FAIL");
    return (g_failures == 0) ? 0 : 1;
#endif
#if !Z8P_CARD_LOGS_ENABLED
    /* Release 04.53.00 subset: every live RAM path that the release touches
     * must produce identical results with the card emitter compiled out. */
    test_blobs_and_parity();
    test_r19_grid_vote();
    test_rel0464_hook7_people_center();
    test_rel0464_people_eye();
    test_rel0464_people_cadence();
    test_rel0464_fixes();
    test_rel0464_mode1_people_land5();
    test_rel0464_type_agnostic_people();
    test_rel0464_real_land5_e2e();
    test_rel0464_ppl_probe();
    test_rel0468_cal_apertures();
    test_rel0468_cal_hooks();
    test_rel0468_np2k_fusion();
    test_rel0471_skelmaster_60hz();
    test_rel0472_tree_upstream();
    test_rel0473_a7r6_clean_tree();
    test_rel0477_h20_fast_lock();
    test_rel0477_h20_fixes();
    test_rel0478_people_clean_af();
    test_rel0479_clean_merge_af();
    test_rel0480_h20_pressure_guard();
    test_rel0481_h20_fast_reacq();
    test_rel0482_bird_clean_merge();
    test_rel0483_clean_daily();
    test_rel0514_ipu_guard_probe();
    test_rel0529_v4_solvers();
    test_rel0530_bird_upin();
    test_rel0513_bird_rev13();
    test_rel0514_rev14();
    test_rel0515_rev15();
    test_r19_ascending_vote();
    test_r19_err_coast();
    test_r19_animal_apply();
    test_rel0453_no_card_logs();
    CHECK(g_card_fs_calls == 0u, "release host run made %u card FS calls",
          (unsigned)g_card_fs_calls);
    printf("r20_clean_release_host checks=%d failures=%d %s\n",
           g_checks, g_failures, (g_failures == 0) ? "PASS" : "FAIL");
    return (g_failures == 0) ? 0 : 1;
#else
    test_blobs_and_parity();
    test_tile_sweep();
    test_alignment_guard();
    test_live_capture();
    test_box_latch_nooverwrite();
    test_ipu();
    test_files_and_parser(argv[2], argv[3], argv[1]);
    test_parser_v2(argv[2], argv[3], argv[1]);
    if (argc >= 6) {
        test_crop(argv[5], argv[3], argv[1]);
    }
    test_warm_boot();
    test_cross_core_age_and_warm_boot_guard();
    test_b2p_people();
    test_b2p_cand();
    test_b2p_serialize((argc >= 7) ? argv[6] : "stage_s2b/parse_b2p.py",
                       argv[3], argv[1]);
    test_b2p_r3_hist24();
    test_b2p_r3_reid_lock_prediction();
    test_b2p_r3_swap_alias_repair();
    test_b2p_r3_eye_promote();
    test_b2p_r3_lock_contention();
    /* Phase R4: the four Real Z8 Run #15 root-cause fixes. */
    test_b2p_r4_af_drop_hysteresis();
    test_b2p_r4_active_coast();
    test_b2p_r4_proto_hist();
    test_b2p_r4_hist_task_edge();
    test_b2p_r4_cand26();
    test_b2p_r5_cand26_telemetry();
    test_b2p_r6_ptr_windows();
    test_b2p_r8_rescue();
    test_b2p_r9_fixes((argc >= 7) ? argv[6] : "stage_s2b/parse_b2p.py",
                      argv[3]);
    test_b2p_rev7_partflip_velocity();
    test_r8_zero_legacy_window(argv[4]);
    test_b2p_r3_land5((argc >= 8) ? argv[7] : "../artifacts",
                       (argc >= 7) ? argv[6] : "stage_s2b/parse_b2p.py",
                       argv[3], argv[1]);
    test_b2p_r10_land5_full_sensor();
    test_rel0464_p0_peek_scan();
    test_b2p_r11_gear2_people();
    test_r14_upgrade2_eye();
    test_r14_roi_geom();
    test_b2p_r3_warm_boot();
    test_r19_grid_vote();
    test_rel0464_hook7_people_center();
    test_rel0464_people_eye();
    test_rel0464_people_cadence();
    test_rel0464_fixes();
    test_rel0464_mode1_people_land5();
    test_rel0464_type_agnostic_people();
    test_rel0464_real_land5_e2e();
    test_rel0464_ppl_probe();
    test_rel0468_cal_apertures();
    test_rel0468_cal_hooks();
    test_rel0468_np2k_fusion();
    test_rel0471_skelmaster_60hz();
    test_rel0472_tree_upstream();
    test_rel0473_a7r6_clean_tree();
    test_rel0477_h20_fast_lock();
    test_rel0477_h20_fixes();
    test_rel0478_people_clean_af();
    test_rel0479_clean_merge_af();
    test_rel0480_h20_pressure_guard();
    test_rel0481_h20_fast_reacq();
    test_rel0482_bird_clean_merge();
    test_rel0483_clean_daily();
    test_rel0514_ipu_guard_probe();
    test_rel0529_v4_solvers();
    test_rel0530_bird_upin();
    test_rel0513_bird_rev13();
    test_rel0514_rev14();
    test_rel0515_rev15();
    test_r19_ascending_vote();
    test_r19_err_coast();
    test_r19_animal_apply();

    printf("stage5a2_host checks=%d failures=%d %s\n", g_checks, g_failures,
           (g_failures == 0) ? "PASS" : "FAIL");
    return (g_failures == 0) ? 0 : 1;
#endif
}


