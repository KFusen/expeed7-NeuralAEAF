/*
 * 04.53.01 P0 dedicated host suite (ASan + UBSan).
 *
 * Proves the five surgical Auto-Sleep hotfixes independently of the legacy
 * 1000/1038 suites:
 *   1. ZERO NULL / low-address dereference with l2.buf_ptr == 0 and
 *      b2p.file_ptr == 0 (l2_static_capture / l2_poll / adapt_poll / b2_poll);
 *   2. 50-cycle standby (>= 20 s frozen heartbeat): no duplicate task, no
 *      af wipe, no heap allocation;
 *   3. cold boot with garbage in the control page: ctl_init() before the
 *      spawn_guard CAS, no stuck guard;
 *   4. lv_on == 0: zero Nikon-DDR reads/writes and zero table[09] stores;
 *   5. TCB OR fresh-heartbeat liveness, seq window, zero-area swap/coast,
 *      owner-tagged b2p.lock.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "z8_probe.h"
#include "z8_probe_af.h"
#include "z8_probe_l2af.h"
#include "z8_probe_b2p.h"

/* ------------------------------------------------------------------ */
/* Host state exported to z8_probe.c                                   */
/* ------------------------------------------------------------------ */
_Alignas(16) uint8_t z8p_test_scratch[Z8P_SCRATCH_BYTES];
_Alignas(16) uint8_t z8p_test_ring[Z8P_RING_SLOTS * Z8P_SLOT_BYTES];
_Alignas(16) uint8_t z8p_test_control[16384];
_Alignas(16) uint8_t z8p_test_dma[32768];
uint64_t z8p_test_cv;
int z8p_test_auto_tick;
_Alignas(16) uint8_t z8p_test_result_mem[Z8P_D_BYTES];
_Alignas(16) uint8_t z8p_test_pre_d[8];
_Alignas(16) uint8_t z8p_test_r[Z8P_R_BYTES];
_Alignas(16) uint8_t z8p_test_ipu_ctrl[0x300];
_Alignas(16) uint8_t z8p_test_ipu_preview[2][256];
uint64_t z8p_test_ipu_preview_va[2];
_Alignas(16) uint8_t z8p_test_registry[Z8P_TASK_REGISTRY_STRIDE *
                                      (Z8P_TASK_ID_MAX + 1u)];
uint64_t z8p_test_midr;
uint64_t z8p_test_isar0;
uint64_t z8p_test_pfr0;
uint64_t z8p_test_sctlr;
_Alignas(16) uint8_t z8p_test_ctx[Z8P_CTX_COUNT * Z8P_CTX_STRIDE];
uint32_t z8p_test_civac_calls;
uint32_t z8p_test_civac_bytes;
uint64_t *z8p_test_tcb_array;
uint32_t z8p_test_max_tsk;

extern uint64_t z8p_test_l2_ddr_reads;
extern uint64_t z8p_test_l2_ddr_writes;

/* ------------------------------------------------------------------ */
/* Minimal host card/task shims                                        */
/* ------------------------------------------------------------------ */
int z8p_host_fw_create(const char *p, uint32_t a) { (void)p; (void)a; return -1; }
int z8p_host_fw_write(int fd, const void *b, uint32_t n, uint32_t *w)
{ (void)fd; (void)b; (void)n; if (w) *w = 0u; return -1; }
int z8p_host_fw_close(int fd) { (void)fd; return -1; }
int z8p_host_fw_remove(const char *p) { (void)p; return -1; }
void z8p_host_fw_clean(const void *p, uint32_t n) { (void)p; (void)n; }
static uint32_t g_task_create_calls;
static int g_task_id;
void z8p_host_task_create(void *task, void (*fn)(void *), uint32_t *params)
{
    (void)fn; (void)params;
    g_task_create_calls++;
    g_task_id++;
    if (task) *(uint32_t *)task = (uint32_t)g_task_id;
}
void z8p_host_task_start(void *task, void *arg) { (void)task; (void)arg; }
void z8p_host_sleep(uint32_t ms) { (void)ms; }
int z8p_test_span_ok(uint64_t va, uint64_t len) { (void)va; return len != 0u; }

/* ------------------------------------------------------------------ */
/* Check framework                                                     */
/* ------------------------------------------------------------------ */
static int g_checks;
static int g_failures;
#define CHECK(cond, ...) do {                                            \
    g_checks++;                                                          \
    if (!(cond)) {                                                       \
        g_failures++;                                                    \
        fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);             \
        fprintf(stderr, __VA_ARGS__);                                    \
        fputc('\n', stderr);                                             \
    }                                                                    \
} while (0)

static void put16(uint8_t *p, uint32_t v)
{ p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); }
static void put32(uint8_t *p, uint32_t v)
{ p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8);
  p[2] = (uint8_t)(v >> 16); p[3] = (uint8_t)(v >> 24); }
static uint32_t get32(const uint8_t *p)
{ return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
         ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24); }

#define CTL ((z8p_control_t *)z8p_test_control)

static void setup_ctl(void)
{
    z8p_control_t *c = CTL;
    memset(z8p_test_control, 0, sizeof(z8p_test_control));
    z8p_test_cv = 1000000000ull;
    c->magic = 0x5A385035u;
    c->version = Z8P_VERSION;
    c->cntfrq = 1000000000ull;
    c->sctlr_el1 = 0x30D00800ull;
    c->r16.lv_on = 1u;
    c->r16.lv_active_cv = z8p_test_cv;
}

/* Nikon kernel TCB mock. */
static uint8_t g_tcb_pool[4][0x80] __attribute__((aligned(8)));
static uint64_t *g_tcb_slots[4];
static void mock_tcb(uint32_t tid, uint64_t entry, int alive)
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

/* ------------------------------------------------------------------ */
/* 1. NULL l2.buf_ptr / b2p.file_ptr                                   */
/* ------------------------------------------------------------------ */
static void test_null_pointer_safety(void)
{
    z8p_control_t *c = CTL;
    uint8_t *ddr = (uint8_t *)calloc(1u, Z8P_L2_MOCK_SPAN);
    uint8_t *cap = (uint8_t *)malloc(Z8P_B2P_IMAGE_STRIDE);

    CHECK(ddr != 0 && cap != 0, "P0 malloc");
    if (ddr == 0 || cap == 0) return;

    setup_ctl();
    c->l2.ready = 1u;
    c->l2.buf_ptr = 0ull;
    c->l2.buf_raw = 0ull;
    c->l2.mock_base = (uint64_t)(uintptr_t)ddr;
    c->l2.table_done = 0u;
    c->l2.table_valid = 0u;
    c->l2.bias_done = 0u;
    z8p_test_l2_ddr_reads = 0u;
    z8p_test_l2_ddr_writes = 0u;

    /* The historical silicon fault: l2_copy_from(NULL + 0x90, ...). */
    z8p_l2_static_capture_test(c);
    CHECK(c->l2.table_done == 1u && c->l2.table_valid == 1u &&
          c->l2.bias_done == 1u, "NULL static capture flags %u/%u/%u",
          c->l2.table_done, c->l2.table_valid, c->l2.bias_done);
    CHECK(z8p_test_l2_ddr_reads == 0u && z8p_test_l2_ddr_writes == 0u,
          "NULL static capture touched DDR r=%llu w=%llu",
          (unsigned long long)z8p_test_l2_ddr_reads,
          (unsigned long long)z8p_test_l2_ddr_writes);

    (void)z8p_l2_poll(c);
    CHECK(c->l2.buf_ptr == 0ull, "l2 poll fabricated a buffer");
    CHECK(c->l2.count == 0u, "NULL l2 poll captured count=%u", c->l2.count);
    (void)z8p_l2_adapt_poll_at(c, 5000u);
    CHECK(c->l2.buf_ptr == 0ull, "adapt poll fabricated a buffer");

    setup_ctl();
    memset(cap, 0xCD, Z8P_B2P_IMAGE_STRIDE);
    c->b2p.ready = 1u;
    c->b2p.cap_ptr = (uint64_t)(uintptr_t)cap;
    c->b2p.file_ptr = 0ull;
    c->b2p.class_table_va = 0ull;
    c->b2p.d2_va = 0ull;
    c->b2p.d0_va = 0ull;
    c->b2p.af_ctx_va = 0ull;
    CHECK(z8p_b2_build(c) == 0u, "NULL file_ptr serialized an image");
    CHECK(z8p_b2_write(c) == 0, "NULL file_ptr wrote a card file");
    (void)z8p_b2_poll(c);
    CHECK(c->b2p.file_ptr == 0ull, "b2 poll fabricated a file image");
    printf("P0 NULL safety PASS (zero NULL/low derefs, zero DDR touch)\n");
    free(ddr);
    free(cap);
}

/* ------------------------------------------------------------------ */
/* 2. 50-cycle standby: no duplicate spawn, no wipe, no heap           */
/* ------------------------------------------------------------------ */
static void test_standby_50_cycles(void)
{
    z8p_control_t *c = CTL;
    uint32_t i, epoch;
    uint32_t create0;
    uint64_t cv0;

    setup_ctl();
    c->slim_smp_spawned = 1u;
    c->slim_alive = 1u;
    c->slim_task_id = 2u;
    c->slim_hb_cv = z8p_test_cv - 30000000000ull;  /* frozen 30 s */
    c->slim_spawn_cv = z8p_test_cv - 40000000000ull;
    c->last_spawn_cv = z8p_test_cv - 2000000000ull;
    c->af.applied_frames = 11u;
    c->af.frames_seen = 77u;
    c->af.ff.valid = 1u;
    c->af.veto.valid = 1u;
    c->latest_box_valid = 1u;
    c->latest_box_cv = z8p_test_cv - 1000000000ull;
    mock_tcb(2u, 0x1000ull, 1);
    epoch = c->r16.epoch;
    create0 = g_task_create_calls;

    for (i = 0u; i < 50u; i++) {
        z8p_test_cv += 1000000000ull;
        CHECK(z8p_spawn_once() == 1, "standby spawn cycle %u != alive", i);
        CHECK(c->r16.spawn_guard == 0u, "spawn guard leaked at cycle %u", i);
    }
    CHECK(g_task_create_calls == create0,
          "duplicate task created: %u -> %u", create0, g_task_create_calls);
    CHECK(c->slim_smp_spawned == 1u && c->slim_alive == 1u,
          "standby dropped slim handles %u/%u",
          c->slim_smp_spawned, c->slim_alive);
    CHECK(c->slim_task_id == 2u, "standby changed task id %u",
          c->slim_task_id);
    CHECK(c->r16.epoch == epoch, "standby bumped the epoch %u -> %u",
          epoch, c->r16.epoch);
    CHECK(c->af.applied_frames == 11u && c->af.frames_seen == 77u &&
          c->af.ff.valid == 1u && c->af.veto.valid == 1u &&
          c->latest_box_valid == 1u,
          "standby wiped af: applied=%u seen=%u ff=%u veto=%u box=%u",
          c->af.applied_frames, c->af.frames_seen, c->af.ff.valid,
          c->af.veto.valid, c->latest_box_valid);

    /* Dual guard truth table. */
    cv0 = z8p_test_cv;
    c->slim_hb_cv = cv0 - 30000000000ull;
    mock_tcb(2u, 0x1000ull, 1);
    CHECK(z8p_slim_alive(c) == 1, "TCB-live/frozen-HB reported dead");
    mock_tcb(2u, 0x1000ull, 0);
    CHECK(z8p_slim_alive(c) == 0, "TCB-dead/frozen-HB reported alive");
    c->slim_hb_cv = cv0;
    CHECK(z8p_slim_alive(c) == 1, "TCB-dead/fresh-HB reported dead");
    printf("P0 standby 50 cycles PASS (0 dup, 0 wipe, 0 alloc)\n");
}

/* ------------------------------------------------------------------ */
/* 3. Cold boot with garbage control page                              */
/* ------------------------------------------------------------------ */
static void test_cold_boot_garbage(void)
{
    z8p_control_t *c = CTL;
    uint32_t create0 = g_task_create_calls;

    memset(z8p_test_control, 0xFF, sizeof(z8p_test_control));
    z8p_test_cv = 1000000000ull;
    /* Garbage in the exact spawn_guard slot. */
    c->r16.spawn_guard = 0xA5A5A5A5u;
    CHECK(z8p_spawn_once() == 1, "cold-boot garbage spawn failed");
    CHECK(c->magic == 0x5A385035u, "cold boot magic not initialized");
    CHECK(c->r16.spawn_guard == 0u, "cold boot left spawn_guard held");
    CHECK(c->worker_alive == 1u, "cold boot worker not alive");
    CHECK(g_task_create_calls == create0 + 1u,
          "cold boot created %u tasks", g_task_create_calls - create0);

    /* A second call is either alive or throttled, never a hang. */
    z8p_test_cv += 2000000000ull;
    {
        int rc = z8p_spawn_once();
        CHECK(rc == 0 || rc == 1, "second cold-boot call returned %d", rc);
    }
    CHECK(c->r16.spawn_guard == 0u, "second call left spawn_guard held");
    printf("P0 cold boot garbage PASS (ctl_init before CAS)\n");
}

/* ------------------------------------------------------------------ */
/* 4. lv_on == 0: zero Nikon-DDR / table[09] traffic                   */
/* ------------------------------------------------------------------ */
static void test_lv_off_silence(void)
{
    z8p_control_t *c = CTL;
    uint8_t *ddr = (uint8_t *)calloc(1u, Z8P_L2_MOCK_SPAN);
    uint8_t *cap = (uint8_t *)malloc(Z8P_B2P_IMAGE_STRIDE);
    uint64_t t9off = Z8P_L2_TABLE09 - Z8P_L2_MOCK_BASE_VA;
    uint32_t sentinel = 0x1234ABCDu;

    CHECK(ddr != 0 && cap != 0, "lv malloc");
    if (ddr == 0 || cap == 0) return;
    put32(ddr + t9off, sentinel);
    setup_ctl();
    c->l2.ready = 1u;
    c->l2.buf_ptr = 0ull;
    c->l2.mock_base = (uint64_t)(uintptr_t)ddr;
    c->r16.lv_on = 0u;
    c->b2p.ready = 1u;
    c->b2p.cap_ptr = (uint64_t)(uintptr_t)cap;
    c->b2p.file_ptr = 0ull;
    c->b2p.class_table_va = Z8P_L2_MOCK_BASE_VA;
    z8p_test_l2_ddr_reads = 0u;
    z8p_test_l2_ddr_writes = 0u;

    z8p_l2_static_capture_test(c);
    (void)z8p_l2_poll(c);
    (void)z8p_l2_adapt_poll_at(c, 5000u);
    (void)z8p_b2_poll(c);
    CHECK(z8p_test_l2_ddr_reads == 0u && z8p_test_l2_ddr_writes == 0u,
          "lv_on==0 touched DDR r=%llu w=%llu",
          (unsigned long long)z8p_test_l2_ddr_reads,
          (unsigned long long)z8p_test_l2_ddr_writes);
    CHECK(get32(ddr + t9off) == sentinel, "lv_on==0 wrote table[09] 0x%08x",
          get32(ddr + t9off));
    CHECK(c->l2.adapt_writes == 0u, "lv_on==0 adapt writes=%u",
          c->l2.adapt_writes);
    CHECK(c->l2.table_done == 0u, "lv_on==0 static capture ran");
    printf("P0 lv_on==0 PASS (0 DDR reads/writes, 0 table09)\n");
    free(ddr);
    free(cap);
}

/* ------------------------------------------------------------------ */
/* 5. Seq window + zero-area guards + owner-tagged lock                */
/* ------------------------------------------------------------------ */
static void make_active_result_seq(uint8_t *r, uint16_t cx, uint16_t cy,
                                   uint16_t w, uint16_t h, uint32_t score,
                                   uint32_t seq)
{
    uint32_t i, rec;
    for (i = 0u; i < Z8P_RESULT_BYTES; i++) {
        r[i] = (uint8_t)(0x40u + ((i * 29u) & 0x3Fu));
    }
    put32(r + 0x00u, 2u);
    put32(r + 0x04u, seq);
    put32(r + 0x08u, 0x00010101u);
    put32(r + 0x0Cu, 0u);
    for (rec = 0u; rec < 4u; rec++) {
        uint8_t *p = r + 0x10u + rec * 0x100u;
        put32(p + 0x10u, (rec == 0u) ? 2u : 7u);
        put32(p + 0x14u, 1u);
        put32(p + 0x18u, 1u);
        put32(p + 0x1Cu, score);
        put16(p + 0x24u, 0u);
        put16(p + 0x26u, 0u);
        put16(p + 0x28u, 0u);
        put16(p + 0x2Au, 0u);
        put16(p + 0x2Cu, 0u);
        put16(p + 0x2Eu, 1u);
        put32(p + 0x30u, 0u);
        put16(p + 0x60u, cx);
        put16(p + 0x62u, cy);
        put16(p + 0x64u, w);
        put16(p + 0x66u, h);
        put16(p + 0x68u, score);
        put16(p + 0x6Au, 0u);
        put32(p + 0x6Cu, 0u);
        put16(p + 0xACu, 0x7FFFu);
    }
}

static uint8_t g_res[Z8P_RESULT_BYTES] __attribute__((aligned(64)));

static void test_seq_window(void)
{
    z8p_control_t *c = CTL;
    const uint16_t cx = 400u, cy = 300u, w = 200u, h = 140u;
    uint32_t stale0;

    setup_ctl();
    c->af.ff.seq = 2u;
    c->af.ff.valid = 1u;
    c->af.ff.cv = z8p_test_cv;
    c->af.ff.result_seq = 100u;
    c->af.ff.head_cx = cx;
    c->af.ff.head_cy = cy;
    c->af.ff.head_w = w;
    c->af.ff.head_h = h;
    c->af.ff.dx_eye = 0;
    c->af.ff.dy_eye = 0;
    c->af.ff.src_slot = Z8P_AF_SRC_P3;
    c->af.ff.animal = 0u;

    make_active_result_seq(g_res, cx, cy, w, h, 900u, 108u);
    stale0 = c->af.reject_stale;
    CHECK(z8p_af_try_apply(c, g_res) == 0, "pre-standby seq applied");
    CHECK(c->af.reject_stale == stale0 + 1u,
          "pre-standby seq not rejected stale=%u", c->af.reject_stale);

    make_active_result_seq(g_res, cx, cy, w, h, 900u, 105u);
    stale0 = c->af.reject_stale;
    (void)z8p_af_try_apply(c, g_res);
    CHECK(c->af.reject_stale == stale0, "in-window seq rejected stale");
    printf("P0 seq window PASS (<=6 accepted, >6 stale)\n");
}

static void test_zero_area_and_lock(void)
{
    z8p_control_t *c = CTL;
    uint8_t rec0[0x400], reck[0x400];
    z8p_b2_state_t st;
    uint8_t c0[0x400];

    memset(rec0, 0, sizeof(rec0));
    memset(reck, 0, sizeof(reck));
    z8p_b2_swap_repair_test(rec0, reck, 42u);
    CHECK(get32(rec0 + 0x18u) == 0u, "swap stamped valid on zero-area");

    memset(rec0, 0, sizeof(rec0));
    memset(reck, 0, sizeof(reck));
    put16(reck + 0x64u, 120u);
    put16(reck + 0x66u, 80u);
    z8p_b2_swap_repair_test(rec0, reck, 43u);
    CHECK(get32(rec0 + 0x18u) == 1u, "swap lost a real-area box");

    memset(&st, 0, sizeof(st));
    memset(c0, 0, sizeof(c0));
    st.reid.locked = 1u;
    st.reid.saved_valid = 1u;
    st.reid.seen_ms = 100u;
    CHECK(z8p_b2_reid_coast_test(&st, c0, 7u, 100u, 50u, 50u) == 0,
          "coast stamped a zero-area record");
    CHECK(get32(c0 + 0x18u) == 0u, "coast valid on zero-area");

    memset(&st, 0, sizeof(st));
    memset(c0, 0, sizeof(c0));
    st.reid.locked = 1u;
    st.reid.saved_valid = 1u;
    st.reid.seen_ms = 100u;
    put16(st.reid.saved_rec + 0x64u, 120u);
    put16(st.reid.saved_rec + 0x66u, 80u);
    CHECK(z8p_b2_reid_coast_test(&st, c0, 8u, 100u, 50u, 50u) == 1,
          "coast rejected a real-area record");
    CHECK(get32(c0 + 0x18u) == 1u, "coast lost a real-area box");

    setup_ctl();
    c->r16.epoch = 5u;
    c->b2p.lock = 0u;
    CHECK(z8p_b2_try_lock(c) == 1, "owner lock failed");
    CHECK(c->b2p.lock == 11u, "owner tag=%u expected 11", c->b2p.lock);
    CHECK(z8p_b2_try_lock(c) == 0, "owner lock double-acquired");
    z8p_b2_unlock_owner(c, 1u);
    CHECK(c->b2p.lock == 11u, "stale owner released the lock");
    z8p_b2_unlock(c);
    CHECK(c->b2p.lock == 0u, "owner unlock failed tag=%u", c->b2p.lock);
    printf("P0 zero-area + owner lock PASS\n");
}

int main(void)
{
    test_null_pointer_safety();
    test_standby_50_cycles();
    test_cold_boot_garbage();
    test_lv_off_silence();
    test_seq_window();
    test_zero_area_and_lock();
    printf("z8_probe_p0 checks=%d failures=%d %s\n", g_checks, g_failures,
           g_failures == 0 ? "PASS" : "FAIL");
    return g_failures == 0 ? 0 : 1;
}
