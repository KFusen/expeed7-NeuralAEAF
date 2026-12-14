/*
 * Stage 5A-1 read-only Z8 probe: hooks, snapshots, worker, card dumps (v3).
 *
 * Slim (2.52M) runs on the ARMv8.0 integer NEON kernel
 * (z8ai_infer_neon.c).  The 5.70M record is kept as an all-zero disabled
 * record for Z8BR_BOOT.BIN schema compatibility.
 *
 * The probe never mutates AF/UI state.  Hook handlers only read the pinned
 * observation addresses (D, pre_D, R, IPU globals) and write this module's
 * private RW alias.  File output is limited to A:\/B:\Z8BR_BOOT.BIN and
 * A:\/B:\Z8BR_DUMP.BIN through the stock file API.
 *
 * Stage 5A-1 live-capture fix
 * ---------------------------
 * The real camera run (real_z8_capture_01) showed ui_det_hits=118 with
 * bird_slot_hits=0, and the 6 ring slots were overwritten by empty R_cnt==0
 * frames after the camera moved off the bird.  The publish hook therefore
 * only pushes a ring slot when R.count > 0, and the payload it stores is the
 * newest *live* result frame latched by the result hook instead of a
 * synthesised/zeroed buffer.  Every Z8BR_DUMP.BIN is now guaranteed to hold
 * at least one real non-empty R box list plus the paired result image.
 *
 * Stage 5A-2 defensive fixes
 * --------------------------
 * 1. Alignment guard: the NEON kernel is entered through
 *    z8ai_infer_guarded(..., flags) with flags bit 0 set whenever the
 *    boot-time SCTLR_EL1.A bit is 1, so the exact scalar path runs and no
 *    unaligned LDR Q can fault on real Z8 EL1 silicon.
 * 2. Never miss an active R list: the publish hook no longer drops a
 *    R.count > 0 frame just because the result hook has not latched a live
 *    result yet.  It captures D, pre_D, R and mode unconditionally (throttled
 *    to 150 ms) and stores an all-zero result payload in that case, plus
 *    last_result_ptr / last_state_ptr in the Z8BR_DUMP.BIN header.
 */
#include "z8_probe.h"
#include "z8_probe_crop.h"
#include "z8_probe_np2k.h"
#include "z8_probe_npd.h"
#include "z8ai_infer.h"

/* Stage 5A-2: the NEON translation unit exports this alongside the c_engine
 * ABI.  flags bit 0 forces the exact scalar path when SCTLR_EL1.A == 1. */
#if Z8P_CPU_AI_ENABLED || defined(Z8_PROBE_HOST_TEST)
extern int z8ai_infer_guarded(const uint8_t *model, size_t model_len,
                              const uint8_t *rgb_u8, int32_t *out_int32_q12,
                              uint8_t *scratch, size_t scratch_len,
                              z8ai_trace_t *trace, uint32_t flags);
#endif

/* ------------------------------------------------------------------ */
/* Host-test shims vs. firmware absolute addresses                     */
/* ------------------------------------------------------------------ */
#ifdef Z8_PROBE_HOST_TEST
extern uint8_t z8p_test_scratch[Z8P_SCRATCH_BYTES];
extern uint8_t z8p_test_ring[Z8P_RING_SLOTS * Z8P_SLOT_BYTES];
extern uint8_t z8p_test_control[16384];
extern uint8_t z8p_test_dma[32768];
extern uint64_t z8p_test_cv;
extern int z8p_test_auto_tick;
extern uint8_t z8p_test_result_mem[Z8P_D_BYTES];
extern uint8_t z8p_test_pre_d[8];
extern uint8_t z8p_test_r[Z8P_R_BYTES];
extern uint8_t z8p_test_ipu_ctrl[0x300];
extern uint8_t z8p_test_ipu_preview[2][256];
extern uint64_t z8p_test_ipu_preview_va[2];
extern uint8_t z8p_test_registry[Z8P_TASK_REGISTRY_STRIDE * (Z8P_TASK_ID_MAX + 1u)];
extern uint64_t z8p_test_midr;
extern uint64_t z8p_test_isar0;
extern uint64_t z8p_test_pfr0;
extern uint64_t z8p_test_sctlr;
extern uint64_t *z8p_test_tcb_array;
extern uint32_t z8p_test_max_tsk;

#define Z8P_SCRATCH ((uint8_t *)z8p_test_scratch)
#define Z8P_RING    ((uint8_t *)z8p_test_ring)
#define Z8P_CONTROL ((z8p_control_t *)z8p_test_control)
#define Z8P_DMA     ((uint8_t *)z8p_test_dma)
#define Z8P_REGISTRY ((const uint8_t *)z8p_test_registry)
#define Z8P_D_SRC   ((const void *)z8p_test_result_mem)
#define Z8P_PRE_D_SRC ((const void *)z8p_test_pre_d)
#define Z8P_R_SRC   ((const void *)z8p_test_r)

extern int z8p_host_fw_create(const char *, uint32_t);
extern int z8p_host_fw_close(int);
extern int z8p_host_fw_write(int, const void *, uint32_t, uint32_t *);
extern int z8p_host_fw_remove(const char *);
extern void z8p_host_fw_clean(const void *, uint32_t);
extern void z8p_host_task_create(void *, void (*)(void *), uint32_t *);
extern void z8p_host_task_start(void *, void *);
extern void z8p_host_sleep(uint32_t);
extern void (*z8p_test_wait_hook)(uint32_t us);

#define Z8P_CREATE      z8p_host_fw_create
#define Z8P_CLOSE       z8p_host_fw_close
#define Z8P_WRITE       z8p_host_fw_write
#define Z8P_REMOVE      z8p_host_fw_remove
#define Z8P_CLEAN       z8p_host_fw_clean
#define Z8P_TASK_CREATE z8p_host_task_create
#define Z8P_TASK_START  z8p_host_task_start
#define Z8P_SLEEP       z8p_host_sleep
#else
/* Exact ABI verified against repos/NikonFirmwarePatch/z8pixelshift/src/
 * firmware.c lines 7-48 and the stock prologues (stage4b_api_disasm.txt):
 *   FW_OPEN   int (const char *path, uint32_t mode, uint32_t attr)
 *   FW_CLOSE  int (int fd)
 *   FW_WRITE  int (int fd, const void *buf, uint32_t len, uint32_t *written)
 *   FW_CREATE int (const char *path, uint32_t attr)
 *   FW_REMOVE int (const char *path)
 *   FW_CLEAN  void (const void *buf, uint32_t len)
 *   TASK_CREATE void (void *task, void (*fn)(void *), uint32_t *params)
 *   TASK_START  void (void *task, void *arg)
 *   SLEEP       void (uint32_t ms)
 * FW_WRITE keeps x3: 0x402DABE0 "mov x19, x3" and 0x402DAC08
 * "str x19, [sp, #0x58]" (the completion-count out pointer).  The 3-argument
 * form would leave x3 undefined and let the kernel write through it.
 */
typedef int (*z8p_open_fn)(const char *, uint32_t, uint32_t);
typedef int (*z8p_close_fn)(int);
typedef int (*z8p_write_fn)(int, const void *, uint32_t, uint32_t *);
typedef int (*z8p_create_fn)(const char *, uint32_t);
typedef int (*z8p_remove_fn)(const char *);
typedef void (*z8p_clean_fn)(const void *, uint32_t);
typedef void (*z8p_task_create_fn)(void *, void (*)(void *), uint32_t *);
typedef void (*z8p_task_start_fn)(void *, void *);
typedef void (*z8p_sleep_fn)(uint32_t);

#define Z8P_OPEN   ((z8p_open_fn)(uintptr_t)0x402DAA4Cull)
#define Z8P_CLOSE  ((z8p_close_fn)(uintptr_t)0x402DAAACull)
#define Z8P_WRITE  ((z8p_write_fn)(uintptr_t)0x402DABB8ull)
#define Z8P_CREATE ((z8p_create_fn)(uintptr_t)0x402DAD04ull)
#define Z8P_REMOVE ((z8p_remove_fn)(uintptr_t)0x402DADA8ull)
#define Z8P_CLEAN  ((z8p_clean_fn)(uintptr_t)0x40D2B8B8ull)
#define Z8P_TASK_CREATE ((z8p_task_create_fn)(uintptr_t)0x40D2D498ull)
#define Z8P_TASK_START  ((z8p_task_start_fn)(uintptr_t)0x40D2D5CCull)
#define Z8P_SLEEP       ((z8p_sleep_fn)(uintptr_t)0x40D2D654ull)

#define Z8P_SCRATCH ((uint8_t *)(uintptr_t)Z8P_SCRATCH_VA)
#define Z8P_RING    ((uint8_t *)(uintptr_t)Z8P_RING_VA)
#define Z8P_CONTROL ((z8p_control_t *)(uintptr_t)Z8P_CONTROL_VA)
#define Z8P_DMA     ((uint8_t *)(uintptr_t)Z8P_DMA_VA)
#define Z8P_REGISTRY ((const uint8_t *)(uintptr_t)Z8P_TASK_REGISTRY)
#define Z8P_D_SRC   ((const void *)(uintptr_t)Z8P_D_VA)
#define Z8P_PRE_D_SRC ((const void *)(uintptr_t)Z8P_PRE_D_VA)
#define Z8P_R_SRC   ((const void *)(uintptr_t)Z8P_R_VA)
#endif

#if Z8P_CPU_AI_ENABLED || defined(Z8_PROBE_HOST_TEST)
extern const unsigned char z8_probe_slim_blob[];
#endif

#define Z8P_MAGIC 0x5A385035u

/* ------------------------------------------------------------------ */
/* Small freestanding helpers                                          */
/* ------------------------------------------------------------------ */
static uint32_t load32(const volatile void *p)
{
    const volatile uint8_t *b = (const volatile uint8_t *)p;
    return (uint32_t)b[0] | ((uint32_t)b[1] << 8) |
           ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
}
static uint64_t load64(const volatile void *p)
{
    const volatile uint8_t *b = (const volatile uint8_t *)p;
    return (uint64_t)load32(b) | ((uint64_t)load32(b + 4) << 32);
}
static void put32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8);
    p[2] = (uint8_t)(v >> 16); p[3] = (uint8_t)(v >> 24);
}
static void put64(uint8_t *p, uint64_t v)
{
    put32(p, (uint32_t)v); put32(p + 4, (uint32_t)(v >> 32));
}
static void z8p_zero(void *d, uint32_t n)
{
    uint8_t *p = (uint8_t *)d;
    while (n-- != 0u) *p++ = 0u;
}
static void copyb(void *d, const void *s, uint32_t n)
{
    uint8_t *a = (uint8_t *)d;
    const uint8_t *b = (const uint8_t *)s;
    while (n-- != 0u) *a++ = *b++;
}

/* Stage 6G-b5 seqlock barrier.  dmb ish orders the 0x710-byte payload copy
 * against the odd/even sequence counter on all three Cortex-A53 cores. */
static void z8p_dmb(void)
{
#ifdef Z8_PROBE_HOST_TEST
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
#else
    __asm__ volatile("dmb ish" ::: "memory");
#endif
}

uint32_t z8p_crc32(const void *data, uint32_t len)
{
    const uint8_t *p = (const uint8_t *)data;
    uint32_t c = 0xFFFFFFFFu, i, k;
    for (i = 0u; i < len; i++) {
        c ^= p[i];
        for (k = 0u; k < 8u; k++) c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
    }
    return ~c;
}

int z8p_af_ptr_ok(uint64_t ptr)
{
    return ptr >= 0xA00000000ull && ptr < 0xA40000000ull;
}

#ifdef Z8_PROBE_HOST_TEST
/* Stage 6G-b6 host clock-jitter model.  Each simulated core can expose a
 * small signed offset around the shared monotonic counter, exactly like three
 * real Cortex-A53 cores reading cntvct_el0 through different update paths.
 * The firmware build has none of this. */
int32_t z8p_test_cv_skew_ns[4];
/* 04.85.00 host-only: programmable synthetic cntvct advance per read.
 * Defaults to the historical 3,000,000 ticks so every pre-4.85 host suite
 * sees identical timing; the NPD shadow suite sets it to calibrate its
 * inference / hook / AF-period latency histograms. */
uint64_t z8p_test_auto_step = 3000000ull;
static __thread int z8p_test_cv_skew_slot = -1;
void z8p_test_set_cv_skew_slot(int slot)
{
    z8p_test_cv_skew_slot = slot;
}
#endif

uint64_t z8p_read_cv(void)
{
#ifdef Z8_PROBE_HOST_TEST
    /* Stage 6G-b5 host 3-thread stress: the synthetic counter is shared by the
     * result-hook writer and both pinned-worker readers, so the load/add pair
     * is atomic.  Single-threaded host tests see identical values. */
    uint64_t v = __atomic_load_n(&z8p_test_cv, __ATOMIC_RELAXED);
    int slot = z8p_test_cv_skew_slot;
    if (__atomic_load_n(&z8p_test_auto_tick, __ATOMIC_RELAXED)) {
        uint64_t step = __atomic_load_n(&z8p_test_auto_step, __ATOMIC_RELAXED);
        __atomic_fetch_add(&z8p_test_cv, step ? step : 3000000ull,
                           __ATOMIC_RELAXED);
    }
    if (slot >= 0 && slot < 4) {
        int64_t s = __atomic_load_n(&z8p_test_cv_skew_ns[slot],
                                    __ATOMIC_RELAXED);
        if (s > 0) {
            v += (uint64_t)s;
        } else if (s < 0) {
            uint64_t d = (uint64_t)(-s);
            v = (v >= d) ? (v - d) : 0ull;
        }
    }
    return v;
#else
    uint64_t v;
    __asm__ volatile("mrs %0, cntvct_el0" : "=r"(v));
    return v;
#endif
}

/* Stage 6C-1: yield-based 1 ms tear gap.  The old z8p_wait_us(1000) spun on
 * cntvct_el0 at 100% CPU for the whole window; on the single-core Z8 that
 * starved the UI/AF tasks and produced the visible focus-box stutter. */
void z8p_sleep_ms(uint32_t ms)
{
    if (ms == 0u) return;
#ifdef Z8_PROBE_HOST_TEST
    if (z8p_test_wait_hook != 0) z8p_test_wait_hook(ms * 1000u);
#else
    Z8P_SLEEP(ms);
#endif
}
static uint64_t read_cntfrq(void)
{
#ifdef Z8_PROBE_HOST_TEST
    return 1000000000ull;
#else
    uint64_t v;
    __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(v));
    return v;
#endif
}
static uint64_t read_cpacr(void)
{
#ifdef Z8_PROBE_HOST_TEST
    return 0x300000ull;
#else
    uint64_t v;
    __asm__ volatile("mrs %0, cpacr_el1" : "=r"(v));
    return v;
#endif
}
static uint64_t read_mpidr(void)
{
#ifdef Z8_PROBE_HOST_TEST
    return 0x80000000ull;
#else
    uint64_t v;
    __asm__ volatile("mrs %0, mpidr_el1" : "=r"(v));
    return v;
#endif
}
static uint32_t read_el(void)
{
#ifdef Z8_PROBE_HOST_TEST
    uint64_t v = 4ull;
#else
    uint64_t v;
    __asm__ volatile("mrs %0, CurrentEL" : "=r"(v));
#endif
    return (uint32_t)((v >> 2) & 3u);
}
static uint64_t read_midr(void)
{
#ifdef Z8_PROBE_HOST_TEST
    return z8p_test_midr;
#else
    uint64_t v;
    __asm__ volatile("mrs %0, midr_el1" : "=r"(v));
    return v;
#endif
}
static uint64_t read_isar0(void)
{
#ifdef Z8_PROBE_HOST_TEST
    return z8p_test_isar0;
#else
    uint64_t v;
    __asm__ volatile("mrs %0, id_aa64isar0_el1" : "=r"(v));
    return v;
#endif
}
static uint64_t read_pfr0(void)
{
#ifdef Z8_PROBE_HOST_TEST
    return z8p_test_pfr0;
#else
    uint64_t v;
    __asm__ volatile("mrs %0, id_aa64pfr0_el1" : "=r"(v));
    return v;
#endif
}
static uint64_t read_sctlr(void)
{
#ifdef Z8_PROBE_HOST_TEST
    return z8p_test_sctlr;
#else
    uint64_t v;
    __asm__ volatile("mrs %0, sctlr_el1" : "=r"(v));
    return v;
#endif
}

/* Stage 6G-b5: make sure the pinned secondary core has FP/AdvSIMD enabled at
 * EL1 before the first NEON model call.  On CPU0 the stock firmware already
 * sets CPACR_EL1.FPEN=3; doing it again on CPU1/CPU2 is idempotent and removes
 * any dependence on per-core RTOS boot order.  Task-init only. */
void z8p_enable_fp(void)
{
#ifndef Z8_PROBE_HOST_TEST
    uint64_t v;
    __asm__ volatile("mrs %0, cpacr_el1" : "=r"(v));
    if ((v & 0x300000ull) != 0x300000ull) {
        v |= 0x300000ull;
        __asm__ volatile("msr cpacr_el1, %0; isb" :: "r"(v) : "memory");
    }
#endif
}

/* Stage 6G-b5: exact task-context predicate used by the reference Z8 SMP
 * implementation.  cre_tsk/heap_alloc are only legal when DAIF.I is clear,
 * TPIDR_EL1 points at a live PCB, the preemption-disable word is zero and
 * the "task exists" word is non-zero. */
int z8p_smp_can_schedule(void)
{
#ifdef Z8_PROBE_HOST_TEST
    return 1;
#else
    uint64_t daif = 0ull, pcb = 0ull;

    __asm__ volatile("mrs %0, daif; mrs %1, tpidr_el1"
                     : "=r"(daif), "=r"(pcb));
    if ((daif & 0x80ull) != 0ull || pcb == 0ull) return 0;
    if (load32((const volatile void *)(uintptr_t)(pcb + 0x50ull)) != 0u)
        return 0;
    if (load32((const volatile void *)(uintptr_t)(pcb + 0x14ull)) == 0u)
        return 0;
    return 1;
#endif
}

/* ID_AA64ISAR0_EL1 bits [47:44] = DP (FEAT_DotProd). */
static uint32_t isa_dp(uint64_t isar0)
{
    return (uint32_t)((isar0 >> 44) & 0xFull);
}
/* ID_AA64PFR0_EL1 bits [3:0] = EL0 FP/AdvSIMD support (0 = not present). */
static uint32_t isa_fp(uint64_t pfr0)
{
    return (uint32_t)(pfr0 & 0xFull);
}
/* ID_AA64PFR0_EL1 bits [19:16] = EL0 SVE. */
static uint32_t isa_sve(uint64_t pfr0)
{
    return (uint32_t)((pfr0 >> 16) & 0xFull);
}

/* ------------------------------------------------------------------ */
/* Control page and warm-boot state                                    */
/* ------------------------------------------------------------------ */
static void ctl_init(void)
{
    z8p_control_t *c = Z8P_CONTROL;
    if (c->magic == Z8P_MAGIC && c->version == Z8P_VERSION) return;
    z8p_zero(c, (uint32_t)sizeof(*c));
    c->magic = Z8P_MAGIC;
    c->version = Z8P_VERSION;
    c->af.veto_cpu = 0xFu;   /* no CPU2 worker yet: smp_diag shows 0xF */
    c->cntfrq = read_cntfrq();
    c->cpacr_el1 = read_cpacr();
    c->current_el = read_el();
    c->mpidr_el1 = read_mpidr();
    c->midr_el1 = read_midr();
    c->id_aa64isar0_el1 = read_isar0();
    c->id_aa64pfr0_el1 = read_pfr0();
    c->sctlr_el1 = read_sctlr();
#ifdef Z8_PROBE_HOST_TEST
    /* Host suites exercise the live path by default; the dedicated standby
     * tests clear lv_on explicitly. */
    c->r16.lv_on = 1u;
    c->r16.lv_active_cv = z8p_read_cv();
#endif
}

/* Counter-reset safe: a warm boot may restart cntvct below the saved value. */
static int throttle(uint64_t *last, uint64_t cv, uint64_t ms)
{
    uint64_t f = Z8P_CONTROL->cntfrq ? Z8P_CONTROL->cntfrq : read_cntfrq();
    uint64_t d = (f / 1000ull) * ms;
    if (*last == 0ull || cv < *last || cv - *last >= d) {
        *last = cv;
        return 1;
    }
    return 0;
}

static uint32_t registry_u32(uint64_t off)
{
    return load32(Z8P_REGISTRY + off);
}
static uint64_t registry_u64(uint64_t off)
{
    return load64(Z8P_REGISTRY + off);
}

int z8p_task_alive(void)
{
    z8p_control_t *c = Z8P_CONTROL;
    uint64_t id = c->worker_id;
    uint64_t expect = (uint64_t)(uintptr_t)((uint8_t *)Z8P_CONTROL + 0x2000);
    uint64_t off;

    if (id == 0ull || id > Z8P_TASK_ID_MAX) return 0;
    if (c->worker_task != expect) return 0;
    off = id * Z8P_TASK_REGISTRY_STRIDE;
    if (registry_u32(off) != (uint32_t)id) return 0;
    if (registry_u64(off + 8ull) != c->worker_task) return 0;
    /* Registry validation makes this control-page read safe.  The stock task
     * block stores its entry function at +8 (FW_TASK_CREATE 0x40D2D538). */
    return load64((const void *)(uintptr_t)(c->worker_task + 8ull)) ==
           (uint64_t)(uintptr_t)z8p_worker;
}

/* 04.53.01 P0: freestanding CAS/claim helpers.  No libatomic is linked into
 * the bare-metal firmware, and every guard is a single 32-bit word. */
int z8p_atomic_claim(volatile uint32_t *p)
{
#if defined(__aarch64__) && !defined(Z8_PROBE_HOST_TEST)
    uint32_t old, fail;
    __asm__ volatile("ldaxr %w0, [%1]"
                     : "=&r"(old) : "r"(p) : "memory");
    if (old != 0u) {
        __asm__ volatile("clrex" ::: "memory");
        return 0;
    }
    __asm__ volatile("stxr %w0, %w1, [%2]"
                     : "=&r"(fail) : "r"(1u), "r"(p) : "memory");
    return (fail == 0u) ? 1 : 0;
#else
    uint32_t expect = 0u;
    return __atomic_compare_exchange_n(p, &expect, 1u, 0,
                                       __ATOMIC_ACQ_REL,
                                       __ATOMIC_ACQUIRE) ? 1 : 0;
#endif
}

void z8p_atomic_release(volatile uint32_t *p)
{
#if defined(__aarch64__) && !defined(Z8_PROBE_HOST_TEST)
    __asm__ volatile("stlr wzr, [%0]" :: "r"(p) : "memory");
#else
    __atomic_store_n(p, 0u, __ATOMIC_RELEASE);
#endif
}

/* CPU0 LiveView stamp.  Called by the result hook, the publish hook and the
 * Hook #5 People/Animal tap on EVERY frame, including cold boot. */
void z8p_lv_touch(z8p_control_t *c)
{
    if (c == 0) return;
    c->r16.lv_active_cv = z8p_read_cv();
    c->r16.lv_on = 1u;
}

/* Stop touching Nikon DDR after > 1000 ms with no publish/result/mode tap. */
int z8p_lv_on(const z8p_control_t *c)
{
    if (c == 0 || c->r16.lv_on == 0u || c->r16.lv_active_cv == 0ull) {
        return 0;
    }
#ifdef Z8_PROBE_HOST_TEST
    /* Host suites freeze time for long logical runs; the explicit flag is
     * authoritative there (the standby tests clear it). */
    return 1;
#else
    uint64_t cv, f, fresh, skew;

    cv = z8p_read_cv();
    f = c->cntfrq ? c->cntfrq : 62500000ull;
    fresh = (f / 1000ull) * (uint64_t)Z8P_LV_FRESH_MS;
    skew = z8p_skew_ticks(f);
    return z8p_age_ok(cv, c->r16.lv_active_cv, fresh, skew);
#endif
}

/* Authoritative Nikon kernel TCB liveness.  Real globals:
 *   0xA02AAAAB8  u32 max_tsk
 *   0xA0499E430  TCB pointer array [tid - 1]
 * A deleted slot is marked by attr[0] == -1; a live task has
 * attr + 0x10 == entry and TCB + 0x18 != 0.
 *
 * PROVEN DDR APERTURE ONLY.  No AT S1E1R, no PAR_EL1: every dereference is
 * range/alignment checked first. */
int z8p_task_registered(uint32_t tid, uint64_t entry)
{
    uint64_t tcb, attr;
    uint32_t max;

    if (tid == 0u) return 0;
#ifdef Z8_PROBE_HOST_TEST
    if (z8p_test_tcb_array == 0) return 0;
    max = z8p_test_max_tsk ? z8p_test_max_tsk : 64u;
    if (tid > max) return 0;
    tcb = z8p_test_tcb_array[tid - 1u];
#else
    max = *(const volatile uint32_t *)(uintptr_t)Z8P_MAX_TSK;
    if (max == 0u || tid > max) return 0;
    tcb = *(const volatile uint64_t *)(uintptr_t)
        (Z8P_TCB_ARRAY + 8ull * (uint64_t)(tid - 1u));
#endif
#ifndef Z8_PROBE_HOST_TEST
    if (tcb < 0xA00000000ull || tcb >= 0xA40000000ull || (tcb & 7ull)) {
        return 0;
    }
#endif
    if (tcb == 0ull || (tcb & 7ull)) return 0;
    attr = *(const volatile uint64_t *)(uintptr_t)(tcb + Z8P_TSK_ATTR);
#ifndef Z8_PROBE_HOST_TEST
    if (attr < 0xA00000000ull || attr >= 0xA40000000ull || (attr & 7ull)) {
        return 0;
    }
#endif
    if (attr == 0ull || (attr & 7ull)) return 0;
    if (*(const volatile uint32_t *)(uintptr_t)attr == 0xFFFFFFFFu) {
        return 0;
    }
    if (*(const volatile uint64_t *)(uintptr_t)(attr + Z8P_TSK_ENTRY) !=
        entry) {
        return 0;
    }
    if (*(const volatile uint8_t *)(uintptr_t)(tcb + Z8P_TCB_STATE) == 0u) {
        return 0;
    }
    return 1;
}

/* CPU0-side liveness of the pinned CPU1 worker.  Dual guard: the real kernel
 * TCB OR a fresh heartbeat.  During >= 15 s standby the TCB keeps the worker
 * alive (zero duplicate spawns / zero af wipes); if the kernel state is ever
 * unexpected, a live heartbeat still prevents a false respawn.  Stage 6G-b6
 * causal read order is preserved for the heartbeat arm. */
#ifndef Z8_PROBE_HOST_TEST
static void z8p_slim_task(void *arg);
#define Z8P_SLIM_ENTRY ((uint64_t)(uintptr_t)z8p_slim_task)
#else
#define Z8P_SLIM_ENTRY 0x1000ull
#endif
int z8p_slim_alive(z8p_control_t *c)
{
    uint64_t f, alive, hb, cv, skew;

    if (c == 0) return 0;
    if (c->slim_smp_spawned == 0u || c->slim_alive == 0u) return 0;
    if (z8p_task_registered(c->slim_task_id, Z8P_SLIM_ENTRY) != 0) return 1;
    hb = c->slim_hb_cv;
    if (hb == 0ull) return 0;
    z8p_dmb();                       /* payload -> counter: causal order */
    cv = z8p_read_cv();
    f = c->cntfrq ? c->cntfrq : read_cntfrq();
    alive = (f / 1000ull) * (uint64_t)Z8P_SMP_ALIVE_MS;
    skew = z8p_skew_ticks(f);
    if (z8p_age_ok(cv, hb, alive, skew)) return 1;
    c->r16.warm_false++;
    return 0;
}

#ifndef Z8_PROBE_HOST_TEST
typedef int32_t (*z8p_cre_tsk_fn)(const z8p_rtos_task_t *);
typedef int32_t (*z8p_sta_tsk_fn)(int32_t);
typedef int32_t (*z8p_del_tsk_fn)(int32_t);
typedef void *(*z8p_heap_alloc_fn)(uint32_t, uint32_t);
typedef void (*z8p_heap_free_fn)(void *);

#define Z8P_CRE_TSK    ((z8p_cre_tsk_fn)(uintptr_t)0x40185064ull)
#define Z8P_STA_TSK    ((z8p_sta_tsk_fn)(uintptr_t)0x401855E0ull)
#define Z8P_DEL_TSK    ((z8p_del_tsk_fn)(uintptr_t)0x4018543Cull)
#define Z8P_HEAP_ALLOC ((z8p_heap_alloc_fn)(uintptr_t)0x40D2C408ull)
#define Z8P_HEAP_FREE  ((z8p_heap_free_fn)(uintptr_t)0x40D2C448ull)

static void z8p_slim_task(void *arg);

/* True 3-core spawn: heap_alloc(16,384 + 16, pool 0), 16-byte-aligned stack,
 * cre_tsk(processor=2, affinity=2, priority=30) then sta_tsk(tid).  The task
 * never touches CPU0's run queue. */
static int z8p_smp_spawn_slim(z8p_control_t *c, uint64_t cv)
{
    void *raw;
    uintptr_t sp;
    z8p_rtos_task_t d;
    int32_t tid, sres;

    if (!z8p_smp_can_schedule()) return 0;
    raw = Z8P_HEAP_ALLOC(Z8P_SMP_STACK_ALLOC, 0u);
    if (raw == 0) {
        c->spawn_fail++;
        return 0;
    }
    sp = ((uintptr_t)raw + 15u) & ~(uintptr_t)15u;
    z8p_zero(&d, (uint32_t)sizeof(d));
    d.context = (uint64_t)(uintptr_t)c;
    d.entry = (uint64_t)(uintptr_t)z8p_slim_task;
    d.priority = Z8P_SMP_SLIM_PRIORITY;
    d.stack_bytes = Z8P_SMP_STACK_BYTES;
    d.stack = (uint64_t)sp;
    d.processor = Z8P_SMP_SLIM_PROCESSOR;   /* 2 -> CPU1 */
    d.affinity = Z8P_SMP_SLIM_AFFINITY;     /* 2 -> MPIDR aff0 == 1 */
    tid = Z8P_CRE_TSK(&d);
    if (tid <= 0) {
        Z8P_HEAP_FREE(raw);
        c->spawn_fail++;
        return 0;
    }
    /* BUG #2 (real-silicon SMP): CPU1 can wake the instant sta_tsk() posts
     * it.  Publish every handle and liveness field BEFORE the start, or CPU0
     * would clobber the task's own slim_alive=1 / heartbeat back to zero. */
    c->slim_stack_raw = (uint64_t)(uintptr_t)raw;
    c->slim_stack_ptr = (uint64_t)sp;
    c->slim_task_id = (uint32_t)tid;
    c->slim_alive = 0u;
    c->slim_heartbeat = 0u;
    c->slim_hb_cv = 0ull;
    c->slim_spawn_cv = cv;
    z8p_dmb();
    c->slim_smp_spawned = 1u;
    z8p_dmb();
    c->worker_task = 0;
    c->worker_id = 0;
    c->worker_alive = 1;
    sres = Z8P_STA_TSK(tid);
    if (sres != 0) {
        (void)Z8P_DEL_TSK(tid);
        c->slim_smp_spawned = 0u;
        c->slim_alive = 0u;
        c->slim_task_id = 0u;
        c->slim_stack_raw = 0ull;
        c->slim_stack_ptr = 0ull;
        c->slim_spawn_cv = 0ull;
        c->slim_hb_cv = 0ull;
        c->slim_heartbeat = 0u;
        c->worker_alive = 0;
        z8p_dmb();
        Z8P_HEAP_FREE(raw);
        c->spawn_fail++;
        return 0;
    }
    return 1;
}
#endif /* Z8_PROBE_HOST_TEST */

/* Stage L2-P1: one 20.5 KiB file image for the read-only L2 dumper.  This is
 * task-init allocation on CPU1 (the same legal context as the existing worker
 * stack / VetoNet buffers), never a hot-hook allocation. */
void *z8p_l2_heap_alloc(uint32_t bytes)
{
#ifdef Z8_PROBE_HOST_TEST
    (void)bytes;
    return 0;
#else
    return Z8P_HEAP_ALLOC(bytes, 0u);
#endif
}

static int z8p_spawn_once_impl(void)
{
    z8p_control_t *c = Z8P_CONTROL;
    uint64_t cv, f, spawn, skew, grace;
    uint8_t *task;
    uint32_t params[7];
    uint32_t id;

    ctl_init();
    c->spawn_calls++;
    f = c->cntfrq ? c->cntfrq : read_cntfrq();
    /* Stage 6G-b6: liveness BEFORE any destructive action, and with the
     * foreign heartbeat read before the local counter.  A CPU1 update that
     * lands one tick after CPU0 sampled `now` is NOT a warm boot. */
    if (c->slim_smp_spawned != 0u) {
        if (z8p_slim_alive(c)) {
            c->worker_alive = 1;
            return 1;
        }
        /* cre_tsk succeeded but the CPU1 task has not reached its entry yet.
         * Same causal order + 500 ms skew tolerance for the spawn instant. */
        spawn = c->slim_spawn_cv;
        z8p_dmb();
        cv = z8p_read_cv();
        grace = (f / 1000ull) * (uint64_t)Z8P_SMP_START_GRACE_MS;
        skew = z8p_skew_ticks(f);
        if (c->slim_alive == 0u && spawn != 0ull &&
            z8p_age_ok(cv, spawn, grace, skew)) {
            c->worker_alive = 1;
            return 1;
        }
    } else if (z8p_task_alive()) {
        c->worker_alive = 1;
        return 1;
    }

    /* Sample `now` only after every foreign timestamp, then enforce the
     * one-attempt-per-second throttle BEFORE wiping any live state.  A
     * transient timestamp glitch can therefore never zero af twice a second,
     * and can never destroy a running CPU1 worker's evidence. */
    z8p_dmb();
    cv = z8p_read_cv();
    if (c->last_spawn_cv != 0ull && cv >= c->last_spawn_cv &&
        cv - c->last_spawn_cv < f) {
        return 0;
    }

    /* Warm boot: the OS task table no longer owns our worker.  Every dump
     * belongs to the previous power-on, so force fresh benchmarks, a fresh
     * BOOT card file and fresh capture throttles before spawning again. */
    c->worker_alive = 0;
    c->dumps = 0;
    c->boot_ok = 0;
    /* 04.53.01 P0: a genuine TCB-gone reset starts a new generation.  Any
     * accidentally surviving old worker sees epoch != my_epoch and quiesces
     * with zero Nikon-DDR access. */
    c->r16.epoch++;
    c->r16.warm_real++;
    c->latest_box_valid = 0u;
    c->latest_box_cv = 0ull;
    c->last_result_cv = 0;
    c->last_publish_cv = 0;
    c->last_dump_cv = 0;
#if !Z8P_DUAL_STATE
    c->last_live_cv = 0;
    c->last_ring_cv = 0;
    c->live_result_valid = 0;
#endif
    c->ring_count = 0;
    c->ring_head = 0;
    c->ring_seq = 0;
    /* A warm boot restarts the AF evidence file and its first-hook context;
     * no observation from the previous power-on may survive. */
    z8p_zero(&c->af, (uint32_t)sizeof(c->af));
    c->af.veto_cpu = 0xFu;
    /* Phase R19: the error-coast visual seqlock, the shadow-vote histogram
     * and the Animal state belong to the previous power-on and must never
     * survive a warm boot. */
    z8p_r19_reset(c);
    /* Stage L2-P1: the previous power-on's L2 image (and its heap allocation)
     * must never be reused across a warm boot.  Drop the pointer only; the old
     * heap belongs to the previous power-on and is never freed. */
    z8p_l2_reset(c);
    /* Run #14 audit fix: discard the previous power-on's B2 lock/seqlock and
     * ReID/land5 generation state on a warm boot. */
    z8p_b2_reset(c);
    /* 04.68: power-switch OFF->ON must restart the live fusion buffer and
     * the Z8BRNP2K.BIN `writes` counter without a battery pull.  The legacy
     * host build (Z8P_DUAL_STATE == 0) shares this union window, so only the
     * firmware dual-state build may clear it during spawn. */
#if Z8P_DUAL_STATE
    z8p_np2k_reset(c);
#endif
    /* Drop every stale pinned-task handle.  The old heap/stack belongs to the
     * previous power-on and must never be freed into the new heap.  This is
     * intentionally compiled in host mode too, so the ASan tests exercise the
     * exact same recovery path. */
    c->slim_smp_spawned = 0u;
    c->slim_alive = 0u;
    c->slim_task_id = 0u;
    c->slim_stack_raw = 0ull;
    c->slim_stack_ptr = 0ull;
    c->slim_hb_cv = 0ull;
    c->slim_heartbeat = 0u;
    c->slim_spawn_cv = 0ull;
    c->veto_smp_spawned = 0u;
    c->veto_task_id = 0u;
    c->veto_stack_raw = 0ull;
    c->veto_scratch_raw = 0ull;
    c->veto_rgb_raw = 0ull;
    c->veto_stack_ptr = 0ull;
    c->veto_scratch_ptr = 0ull;
    c->veto_rgb_ptr = 0ull;
    c->veto_spawn_cv = 0ull;
    c->veto_hb_cv = 0ull;
    c->veto_heartbeat = 0u;
    c->latest_box_seqlock = 0u;
    z8p_dmb();

    c->last_spawn_cv = cv;
    c->worker_task = 0;
    c->worker_id = 0;

#ifndef Z8_PROBE_HOST_TEST
    /* Preferred path: true pinned CPU1 worker.  Any heap_alloc / cre_tsk /
     * sta_tsk failure falls through to the proven stock Z8P_TASK_CREATE path
     * below (class 2 -> processor 2, kernel-allocated 16 KiB stack). */
    if (z8p_smp_spawn_slim(c, cv)) return 1;
#endif

    /* 64-byte stock task block, private control page, not the FW heap. */
    task = (uint8_t *)Z8P_CONTROL + 0x2000;
    params[0] = 2u; params[1] = 40u; params[2] = 16384u;
    params[3] = 0u; params[4] = 0u; params[5] = 0u; params[6] = 0u;
    copyb((uint8_t *)params + 12, "Z8BRprob", 8);
    z8p_zero(task, 64u);
    Z8P_TASK_CREATE(task, z8p_worker, params);
    id = load32(task);
    if ((int32_t)id <= 0 || id > Z8P_TASK_ID_MAX) {
        c->spawn_fail++;
        return 0;
    }
    c->worker_task = (uint64_t)(uintptr_t)task;
    c->worker_id = id;
    c->worker_alive = 1;
    Z8P_TASK_START(task, c);
    return 1;
}

/* 04.53.01 P0: ctl_init() MUST run before the CAS.  On a cold boot SDRAM may
 * hold non-zero garbage where spawn_guard lives; a claim before ctl_init()
 * could observe it as "held" forever. */
int z8p_spawn_once(void)
{
    z8p_control_t *c = Z8P_CONTROL;
    int rc;

    ctl_init();
    if (z8p_atomic_claim(&c->r16.spawn_guard) == 0) {
        c->r16.dup_spawn_blocked++;
        return 1;
    }
    rc = z8p_spawn_once_impl();
    z8p_atomic_release(&c->r16.spawn_guard);
    return rc;
}

void z8p_spawn_hook(void)
{
    (void)z8p_spawn_once();
}

/* Called from the publish trampoline before the C observer, with the exact
 * entry SP, DAIF and LR.  This is the evidence that the publish hook runs in
 * a normal RTOS task context (interrupts enabled, caller stack, LR into
 * 0x40DADE1C) and not in an exception handler. */
void z8p_publish_ctx(uint64_t sp, uint64_t daif, uint64_t lr)
{
    z8p_control_t *c = Z8P_CONTROL;

    ctl_init();
#if !Z8P_DUAL_STATE
    if (c->publish_ctx_calls == 0u) {
        c->pub_sp = sp;
        c->pub_daif = daif;
        c->pub_lr = lr;
        c->first_publish_cv = z8p_read_cv();
    }
    c->publish_ctx_calls++;
#else
    (void)sp; (void)daif; (void)lr;
#endif
}

/* ------------------------------------------------------------------ */
/* Ring snapshots                                                      */
/* ------------------------------------------------------------------ */
/* Stage L2-P1: Z8BR_DUMP.BIN is compiled out of the firmware, so the 6-slot
 * ring producer is too.  The host suite keeps it for the DUMP regression
 * tests.  This is a clean byte-budget reduction, not a behaviour change: the
 * live firmware previously captured ring data that no firmware consumer
 * ever wrote to the card (Z8P_ENABLE_DUMP_WRITES == 0). */
#if Z8P_ENABLE_DUMP_WRITES || defined(Z8_PROBE_HOST_TEST)
static uint32_t ring_next_slot(const z8p_control_t *c)
{
    return c->ring_count ? ((c->ring_head + 1u) % Z8P_RING_SLOTS) : 0u;
}
static z8p_snapshot_t *ring_slot(uint32_t slot)
{
    return (z8p_snapshot_t *)(Z8P_RING + (uint64_t)slot * Z8P_SLOT_BYTES);
}

static void capture(z8p_snapshot_t *s, const uint8_t *result,
                    uint32_t mode, uint64_t cv)
{
    z8p_control_t *c = Z8P_CONTROL;
    uint8_t *raw = (uint8_t *)s;
    uint32_t i;

    /* Deterministic slot tail; the struct itself is fully written below. */
    for (i = Z8P_SNAP_BYTES; i < Z8P_SLOT_BYTES; i++) raw[i] = 0u;
    s->seq = ++c->ring_seq;
    s->mode = mode;
    s->cv = cv;
    /* Stage 5A-2: a NULL result means "R list active but no fresh result
     * latched this frame".  The slot still carries the real D/pre_D/R/mode,
     * with an explicitly zeroed result image. */
    if (result != NULL) {
        copyb(s->result, result, Z8P_RESULT_BYTES);
    } else {
        z8p_zero(s->result, Z8P_RESULT_BYTES);
#if !Z8P_DUAL_STATE
        c->ring_zero_result++;
#endif
    }
    copyb(s->d, Z8P_D_SRC, Z8P_D_BYTES);
    copyb(s->pre_d, Z8P_PRE_D_SRC, 8u);
    copyb(s->r, Z8P_R_SRC, Z8P_R_BYTES);
    if (c->ring_count < Z8P_RING_SLOTS) c->ring_count++;
}

/* Number of bytes in result[0x100..0x710) that are nonzero, capped at 1 so the
 * check stays O(1) to consume. */
static uint32_t result_has_data(const uint8_t *r)
{
    uint32_t i;
    for (i = Z8P_RESULT_SCAN_OFF; i < Z8P_RESULT_BYTES; i++) {
        if (r[i] != 0u) return 1u;
    }
    return 0u;
}
#endif /* Z8P_ENABLE_DUMP_WRITES || Z8_PROBE_HOST_TEST */

/* Called by the result trampoline immediately before z8p_result_hook(), with
 * the exact entry SP/DAIF/LR.  Stage 6B-1 records this in the AF telemetry. */
void z8p_result_ctx(uint64_t sp, uint64_t daif, uint64_t lr)
{
    z8p_control_t *c = Z8P_CONTROL;

    ctl_init();
    if (c->af.result_hook_sp == 0ull) {
        c->af.result_hook_sp = sp;
        c->af.result_hook_daif = daif;
    }
    (void)lr;
}

/* Phase R19: the only writer of latest_box_* on the CPU0 side.  Hook #1
 * passes the Bird mode (2); the Hook #5 Animal path passes mode 1.  The mode
 * word lives INSIDE the seqlock so a CPU1 snapshot always pairs it with the
 * exact 0x710-byte result image it belongs to. */
int z8p_publish_latest_box(z8p_control_t *c, const uint8_t *r,
                           uint32_t mode, uint64_t cv)
{
    if (c == 0 || r == 0) return 0;
    c->latest_box_seqlock++;
    z8p_dmb();
    copyb(c->latest_box_result, r, Z8P_RESULT_BYTES);
    c->latest_box_cv = cv;
    c->latest_box_seq++;
    c->r19.latest_box_mode = mode;
    c->latest_box_valid = 1u;
    z8p_dmb();
    c->latest_box_seqlock++;
    z8p_dmb();
    return 1;
}

void z8p_result_hook(void *result, void *state)
{
    z8p_control_t *c = Z8P_CONTROL;
    const uint8_t *r = (const uint8_t *)result;
    uint64_t cv;
    uint32_t slot, hit = 0u, rcount, mode = 0u;

    ctl_init();
    z8p_lv_touch(c);          /* every result frame, including cold boot */
    c->result_calls++;
#if !Z8P_DUAL_STATE
    c->last_result_ptr = (uint64_t)(uintptr_t)result;
    c->last_state_ptr = (uint64_t)(uintptr_t)state;
#endif
    if (result == 0) return;
#ifndef Z8_PROBE_HOST_TEST
    if (!z8p_af_ptr_ok((uint64_t)(uintptr_t)result)) return;
#endif
#if !Z8P_DUAL_STATE
    if ((uint64_t)(uintptr_t)result == Z8P_RESULT_BUF_VA) c->result_buf_hits++;
#endif
    mode = load32(r);
    /* Phase R20 Feature 1: Bird mode-2 never reaches the Hook #5 mode tap
     * (its stock 4-instruction path is preserved), so publish its live
     * all-subject visual box here. */
    if (mode == 2u) z8p_b2_vis_any(r);
    /* R19 Run #29 evidence: accumulate the exact reason a mode-2 Bird frame
     * would fail activation (bits 0..5 documented in z8_probe_r19.c). */
    z8p_r19_bird_note(c, r);

    /* Phase R20 Feature 4: update the bounded highres_prev track from a real
     * NPU Bird/Animal frame, or publish a guarded 1:1 96x64 rescue request on
     * a cold miss.  People (mode 0) can never enter this block. */
    z8p_b2_r20_frame(c, r);
    /* Apply a CPU1-confirmed synthetic rescue before any Nikon-facing
     * publisher or the Bird/Animal eye writer sees the frame.  Zero
     * inference and zero SIMD/FP on CPU0. */
    (void)z8p_b2_r20_apply(c, (uint8_t *)r);

    /* R19 Fix #1 (Real Z8 Run #29).  Hook #1 used to publish every mode==2
     * result carrying any decodable box, including the 94 rejected frames
     * whose reject_mask was 0x26.  Each of those refreshes stamped
     * latest_box_mode = 2 and, under Z8P_R19_BIRD_PRIORITY_MS, starved the
     * 1,425 valid mode==1/class==2 frames out of latest_box_result.
     *
     * Now only a genuinely ACTIVE mode==2 Bird frame (z8p_af_is_active: exact
     * mode/header/class-1/type-2/valid gate plus a live P3 or P0 box) may
     * publish the Bird image.  Rejected/inactive mode==2 frames and every
     * mode==0 frame never touch latest_box_result.  Mode==1 Animal frames
     * are published by Hook #5 (z8p_r19_animal_cpu0) with its own fresh-Bird
     * priority guard, so they are not published twice here. */
    if (mode == 2u) {
        /* Only the boolean activation verdict is needed here. */
        if (z8p_af_is_active(r, 0, 0, 0, 0, 0, 0, 0, 0) != 0) {
            cv = z8p_read_cv();
            if (throttle(&c->last_box_cv, cv, Z8P_BOX_THROTTLE_MS)) {
                (void)z8p_publish_latest_box(c, r, 2u, cv);
            }
        }
    }

    /* Stage 6B-1 ordering is load-bearing:
     *   1. latest_box_result was latched immediately above from V3's TRUE
     *      pre-writeback P3, so the worker can never chase its own output;
     *   2. only now may the hot path apply the one-frame feed-forward eye;
     *   3. latest_live_result is latched below, after the writeback, so the
     *      DUMP/ring capture shows post_P3 together with D[2] and R. */
    {
        int af_applied = z8p_af_try_apply(c, (uint8_t *)r);
        if (mode == 2u) {
#if Z8P_CPU_AI_ENABLED || defined(Z8_PROBE_HOST_TEST)
            if (c->np2k_dual.mode_2c94 == 2u) {
                (void)af_applied;
                if (z8p_np2k_people_fuse(c, (uint8_t *)r) == 1) {
                    z8p_b2_vis_any(r);
                }
            } else {
                z8p_np2k_live_t *live = z8p_np2k_live();
                uint32_t fast_pan = 0u;
                if (af_applied != 0 && live != 0 &&
                    live->magic == Z8P_NP2K_LIVE_MAGIC) {
                    int32_t vx = live->vel_bird.vx;
                    int32_t vy = live->vel_bird.vy;
                    if (vx < 0) vx = -vx;
                    if (vy < 0) vy = -vy;
                    if ((uint32_t)(vx + vy) >= 90u) fast_pan = 1u;
                }
                if (af_applied != 0 && fast_pan == 0u) {
                    if (live != 0 && live->magic == Z8P_NP2K_LIVE_MAGIC) {
                        live->fuse.bird_yield_slim++;
                    }
                } else if (z8p_np2k_bird_fuse(c, (uint8_t *)r) == 1) {
                    /* Hook #7 must lock onto the refined Bird eye on THIS frame. */
                    z8p_b2_vis_any(r);
                } else if (af_applied != 0 && live != 0 &&
                           live->magic == Z8P_NP2K_LIVE_MAGIC) {
                    live->fuse.bird_yield_slim++;
                }
            }
#else
            /* 04.72 Pure Hardware NPU+IPU: route mode==2 (Wide/3D/Auto) by
             * live camera subject mode so People mode never starves into Bird! */
            (void)af_applied;
            if (c->np2k_dual.mode_2c94 == 2u) {
                if (z8p_np2k_people_fuse(c, (uint8_t *)r) == 1) {
                    z8p_b2_vis_any(r);
                }
            } else if (z8p_np2k_bird_fuse(c, (uint8_t *)r) == 1) {
                z8p_b2_vis_any(r);
            }
#endif
        }
    }

    for (slot = 1u; slot <= 6u; slot++) {
        uint32_t base = 0x110u + 0x100u * (slot - 1u);
        uint8_t active = r[base + 8u];
        uint32_t cls = (uint32_t)r[base + 0x14u] |
                       ((uint32_t)r[base + 0x15u] << 8) |
                       ((uint32_t)r[base + 0x16u] << 16) |
                       ((uint32_t)r[base + 0x17u] << 24);
        if (active != 0u && cls == 6u) hit = 1u;
    }
    if (hit != 0u) c->bird_slot_hits++;

    /* Live UI detection state: the camera's active box list lives in R. */
    rcount = load32((const uint8_t *)Z8P_R_SRC + Z8P_R_COUNT_OFF);
#if !Z8P_DUAL_STATE
    if (rcount != 0u) c->result_box_hits++;
#endif
#if (Z8P_ENABLE_DUMP_WRITES || defined(Z8_PROBE_HOST_TEST)) && !Z8P_DUAL_STATE
    {
        uint32_t nz = result_has_data(r);
        if (nz != 0u) c->result_nonzero_hits++;
        if (rcount == 0u && nz == 0u) return;

        cv = z8p_read_cv();
        if (!throttle(&c->last_live_cv, cv, Z8P_LIVE_MS)) return;
        copyb(c->latest_live_result, r, Z8P_RESULT_BYTES);
        c->live_result_valid = 1u;
        c->live_result_seq++;
        c->live_result_rcount = rcount;
        c->live_result_nonzero = nz;
        c->result_live_hits++;
    }
#endif
}

void z8p_publish_hook(void *context)
{
    z8p_control_t *c = Z8P_CONTROL;
    uint32_t rcount;
#if Z8P_ENABLE_DUMP_WRITES || defined(Z8_PROBE_HOST_TEST)
    const uint8_t *ctx = (const uint8_t *)context;
    uint32_t mode = 0u, next;
    uint64_t cv;
#endif

    ctl_init();
    z8p_lv_touch(c);          /* every publish frame, including cold boot */
    c->publish_calls++;
#if Z8P_ENABLE_DUMP_WRITES || defined(Z8_PROBE_HOST_TEST)
#ifdef Z8_PROBE_HOST_TEST
    if (context != 0) mode = load32(ctx + 0x58);
#else
    if (context != 0 && z8p_af_ptr_ok((uint64_t)(uintptr_t)context)) {
        mode = load32(ctx + 0x58);
    }
#endif
#else
    (void)context;
#endif
    rcount = load32((const uint8_t *)Z8P_R_SRC + Z8P_R_COUNT_OFF);
    if (rcount != 0u) c->ui_det_hits++;
    /* Boot-guaranteed spawn: the stock 0x403805BC box-list builder only fires
     * when a subject is detected, but this publish path runs during every
     * cold boot.  Request the worker once the UI has published five times;
     * z8p_spawn_once() keeps the one-attempt-per-second throttle and the
     * registry liveness check, and 0x403805BC remains a fallback. */
    if (c->publish_calls >= (uint64_t)Z8P_PUBLISH_SPAWN_MIN &&
        c->worker_alive == 0u) {
#if !Z8P_DUAL_STATE
        if (c->spawn_trigger_publish == 0u) {
            c->spawn_trigger_publish = (uint32_t)c->publish_calls;
        }
#endif
        (void)z8p_spawn_once();
    }

#if (Z8P_ENABLE_DUMP_WRITES || defined(Z8_PROBE_HOST_TEST)) && !Z8P_DUAL_STATE
    /* Never overwrite the ring with empty R_cnt == 0 frames. */
    if (rcount == 0u) {
        c->ring_skipped_empty++;
        return;
    }
    /* Stage 5A-2: an active R list is never dropped just because the result
     * hook has not latched a live result yet.  Store the newest live result
     * when it exists, otherwise a defined all-zero result image. */
    cv = z8p_read_cv();
    if (!throttle(&c->last_ring_cv, cv, Z8P_RING_MS)) return;

    next = ring_next_slot(c);
    capture(ring_slot(next),
            (c->live_result_valid != 0u) ? c->latest_live_result : NULL,
            mode, cv);
    c->ring_head = next;
#endif /* Z8P_ENABLE_DUMP_WRITES || Z8_PROBE_HOST_TEST */
}

/* ------------------------------------------------------------------ */
/* Benchmarks                                                          */
/* ------------------------------------------------------------------ */
/* Phase R19: both boot benchmark records are permanently zero.  The storage
 * they used in the control page is now the 240-byte R19 state block, so the
 * boot container writes two explicit all-zero 120-byte records instead of
 * copying a control-page field.  The 0x378-byte boot schema is unchanged. */
static void bench_write_zero(uint8_t *p)
{
    z8p_zero(p, Z8P_BOOT_BENCH_BYTES);
}

/* ------------------------------------------------------------------ */
/* IPU globals: raw pointers + bounded previews                        */
/* ------------------------------------------------------------------ */
#if Z8P_CARD_LOGS_ENABLED
#ifdef Z8_PROBE_HOST_TEST
static uint64_t ipu_ctrl64(uint32_t off)
{
    return load64(z8p_test_ipu_ctrl + off);
}
static const uint8_t *ipu_preview_src(uint64_t va)
{
    uint32_t i;
    for (i = 0u; i < 2u; i++) {
        if (va == z8p_test_ipu_preview_va[i]) return z8p_test_ipu_preview[i];
    }
    return (const uint8_t *)(uintptr_t)va;
}
#else
static uint64_t ipu_ctrl64(uint32_t off)
{
    return load64((const void *)(uintptr_t)(Z8P_IPU_120 + (uint64_t)off));
}
static const uint8_t *ipu_preview_src(uint64_t va)
{
    return (const uint8_t *)(uintptr_t)va;
}
#endif

static void read_ipu(z8p_control_t *c)
{
#if Z8P_DUAL_STATE
    (void)c;   /* 04.66: the boot preview window is the dual-skeleton state */
#else
    uint64_t p120 = ipu_ctrl64(0x00u);
    uint64_t p1a0 = ipu_ctrl64(0x80u);

    c->ipu_120_ptr = p120;
    c->ipu_1a0_ptr = p1a0;
    c->ipu_1a8 = ipu_ctrl64(0x88u);   /* 0xA02E901A8 */
    c->ipu_2c8 = ipu_ctrl64(0x1A8u);  /* 0xA02E902C8 */
    c->ipu_preview_valid[0] = (uint32_t)z8p_af_ptr_ok(p120);
    c->ipu_preview_valid[1] = (uint32_t)z8p_af_ptr_ok(p1a0);
    if (c->ipu_preview_valid[0] != 0u) {
        copyb(c->ipu_120, ipu_preview_src(p120), 256u);
    } else {
        z8p_zero(c->ipu_120, 256u);
    }
    if (c->ipu_preview_valid[1] != 0u) {
        copyb(c->ipu_1a0, ipu_preview_src(p1a0), 256u);
    } else {
        z8p_zero(c->ipu_1a0, 256u);
    }
#endif
}
#endif /* Z8P_CARD_LOGS_ENABLED */

/* ------------------------------------------------------------------ */
/* Card files                                                          */
/* ------------------------------------------------------------------ */
static int write_file(const char *path, const uint8_t *buf, uint32_t len)
{
#if !Z8P_CARD_LOGS_ENABLED
    /* Release: the single file-I/O emission choke point.  No stock FAT32
     * API (remove/create/write/close) is ever entered. */
    (void)path;
    (void)buf;
    (void)len;
    return 0;
#else
    uint32_t written = 0u;
    int fd, wrc, crc;

    (void)Z8P_REMOVE(path);
    fd = Z8P_CREATE(path, 0x20u);
    if (fd < 0) return 0;
    Z8P_CLEAN(buf, len);
    wrc = Z8P_WRITE(fd, buf, len, &written);
    crc = Z8P_CLOSE(fd);
    return (wrc == 0 && written == len && crc == 0) ? 1 : 0;
#endif
}

/* Stage 5B-2a shared helpers.  The crop module reuses the exact stock file
 * API and the firmware's DC CIVAC range helper; nothing here is on a hot
 * hook path. */
int z8p_card_write(const char *path, const uint8_t *buf, uint32_t len)
{
    return write_file(path, buf, len);
}

/* 04.64.00 Feature #5: dedicated 4 KiB portrait probe writer.
 *
 * write_file() above stays compiled out for every legacy card log
 * (Z8P_CARD_LOGS_ENABLED == 0).  This tiny helper is the ONLY FAT32 emission
 * in the release build and it is gated by Z8P_PPL_PROBE_ENABLED, the CPU1
 * write policy in z8p_ppl_poll() and the 4 s / 8 write caps. */
#if Z8P_PPL_PROBE_ENABLED
static void ppl_put32le(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8);
    p[2] = (uint8_t)(v >> 16);
    p[3] = (uint8_t)(v >> 24);
}
#endif

/* 04.64.00 shared dedicated-probe FAT32 emission.  In 04.66 firmware only the
 * NP2K v2 writer uses it; the legacy Z8BRPPL.BIN serializer is compiled out.
 * The legacy write_file() above stays compiled out. */
#if Z8P_PPL_PROBE_ENABLED || Z8P_NP2K_ENABLED || Z8P_NPD_CAP_ENABLED
int z8p_card_emit(const char *pa, const char *pb, uint8_t *buf,
                  uint32_t len)
{
    uint32_t written;
    int p, fd, wrc, crcrc, ok = 0;

    for (p = 0; p < 2 && ok == 0; p++) {
        const char *path = (p == 0) ? pa : pb;
        (void)Z8P_REMOVE(path);
        fd = Z8P_CREATE(path, 0x20u);
        if (fd < 0) continue;
        Z8P_CLEAN(buf, len);
        written = 0u;
        wrc = Z8P_WRITE(fd, buf, len, &written);
        crcrc = Z8P_CLOSE(fd);
        ok = (wrc == 0 && written == len && crcrc == 0) ? 1 : 0;
    }
    return ok;
}
#endif

#if Z8P_PPL_PROBE_ENABLED
/* 04.64.00 Feature #5: dedicated 4 KiB portrait probe writer.
 *
 * write_file() above stays compiled out for every legacy card log
 * (Z8P_CARD_LOGS_ENABLED == 0).  This is the ONLY FAT32 emission in the
 * 04.64 release build; it runs only after the CPU1 policy in
 * z8p_ppl_poll() has proven >= 500 ms of People silence, the 4 s gap and
 * the 8-write cap. */
int z8p_ppl_write_file(struct z8p_control *c)
{
    uint8_t *ws = z8p_ppl_ws();
    uint8_t *dst = Z8P_DMA;
    uint32_t i, writes, now_ms, proof;
    uint64_t now_cv, f;

    if (c == 0 || ws == 0 || dst == 0 || dst == ws) return 0;
    for (i = 0u; i < Z8P_PPL_FILE_BYTES; i++) dst[i] = ws[i];

    now_cv = z8p_read_cv();
    f = c->cntfrq ? c->cntfrq : 62500000ull;
    now_ms = (uint32_t)((now_cv * 1000ull) / f);
    writes = *(const volatile uint32_t *)(const void *)
        (ws + Z8P_PPL_H_WRITES) + 1u;
    proof = *(const volatile uint32_t *)(const void *)(ws + Z8P_PPL_H_PROOF);
    if (writes == 1u) proof = 1u;
    *(volatile uint32_t *)(void *)(ws + Z8P_PPL_H_WRITES) = writes;
    *(volatile uint32_t *)(void *)(ws + Z8P_PPL_H_LAST_WRITE) = now_ms;
    *(volatile uint32_t *)(void *)(ws + Z8P_PPL_H_PROOF) = proof;
    ppl_put32le(dst + Z8P_PPL_H_CNTFRQ, c->cntfrq);
    ppl_put32le(dst + Z8P_PPL_H_WRITES, writes);
    ppl_put32le(dst + Z8P_PPL_H_PROOF, proof);
    ppl_put32le(dst + Z8P_PPL_H_BOOT_CV, (uint32_t)c->b2p.boot_cv);
    ppl_put32le(dst + Z8P_PPL_H_BOOT_CV + 4u,
                (uint32_t)(c->b2p.boot_cv >> 32));
    ppl_put32le(dst + Z8P_PPL_H_WRITE_CV, (uint32_t)now_cv);
    ppl_put32le(dst + Z8P_PPL_H_WRITE_CV + 4u, (uint32_t)(now_cv >> 32));
    ppl_put32le(dst + Z8P_PPL_FOOTER_OFF, z8p_crc32(dst, Z8P_PPL_FOOTER_OFF));

    return z8p_card_emit(Z8P_PPL_PATH_A, Z8P_PPL_PATH_B, dst,
                         Z8P_PPL_FILE_BYTES);
}
#endif /* Z8P_PPL_PROBE_ENABLED */

void z8p_clean_invalidate(const void *buf, uint32_t len)
{
#ifdef Z8_PROBE_HOST_TEST
    extern uint32_t z8p_test_civac_calls;
    extern uint32_t z8p_test_civac_bytes;
    (void)buf;
    /* Stage 6G-b5: both pinned workers invalidate on their own core. */
    __atomic_fetch_add(&z8p_test_civac_calls, 1u, __ATOMIC_RELAXED);
    __atomic_fetch_add(&z8p_test_civac_bytes, len, __ATOMIC_RELAXED);
#else
    /* Stock 0x40D2B9C8: DC CIVAC over [buf&~0x3F, buf+len), DSB SY.
     * Max span 0x88000; the crop calls stay well below that (64 KiB / 32 KiB). */
    ((z8p_clean_fn)(uintptr_t)0x40D2B9C8ull)(buf, len);
#endif
}

z8p_control_t *z8p_get_control(void)
{
    return Z8P_CONTROL;
}

uint8_t *z8p_get_dma(void)
{
    return Z8P_DMA;
}

uint8_t *z8p_get_scratch(void)
{
    return Z8P_SCRATCH;
}

static uint32_t boot_flags(const z8p_control_t *c)
{
    uint32_t flags = 1u; /* bit0: integer NEON kernel is the active engine */
#if Z8P_DUAL_STATE
    (void)c;             /* 04.66: the legacy ISA window is dual state */
#else
    if (isa_dp(c->id_aa64isar0_el1) >= 1u) flags |= 2u;  /* FEAT_DotProd  */
    if (isa_fp(c->id_aa64pfr0_el1) >= 1u) flags |= 4u;   /* EL0 FP/AdvSIMD */
    if (isa_sve(c->id_aa64pfr0_el1) >= 1u) flags |= 8u;  /* EL0 SVE       */
    if ((c->sctlr_el1 & (1ull << 1)) == 0ull) flags |= 16u; /* A bit clear */
    if ((c->sctlr_el1 & (1ull << 1)) != 0ull) flags |= 32u; /* scalar fallback */
#endif
    return flags;
}

static uint32_t build_boot(uint8_t *p)
{
    z8p_control_t *c = Z8P_CONTROL;
    uint8_t *q;
    uint32_t crc;

    z8p_zero(p, Z8P_BOOT_HEADER);
    copyb(p, Z8P_BOOT_MAGIC, 8u);
    put32(p + 0x08u, Z8P_VERSION);
    put32(p + 0x0Cu, Z8P_BOOT_HEADER);
    put32(p + 0x10u, 0u);              /* total, fixed below */
    put32(p + 0x14u, boot_flags(c));
    put64(p + 0x18u, z8p_read_cv());
    put32(p + 0x20u, (uint32_t)c->cntfrq);
    put32(p + 0x24u, c->current_el);
    put64(p + 0x28u, c->cpacr_el1);
    put64(p + 0x30u, c->mpidr_el1);
    put64(p + 0x38u, (uint64_t)Z8P_TASK_REGISTRY);
#if Z8P_DUAL_STATE
    put64(p + 0x40u, 0ull);
    put64(p + 0x48u, 0ull);
    put64(p + 0x50u, 0ull);
    put64(p + 0x58u, 0ull);
    put32(p + 0x60u, 0u);
    put32(p + 0x64u, 0u);
    put64(p + Z8P_BOOT_CPU_OFF + 0x00u, c->midr_el1);
    put64(p + Z8P_BOOT_CPU_OFF + 0x08u, 0ull);
    put64(p + Z8P_BOOT_CPU_OFF + 0x10u, 0ull);
    put64(p + Z8P_BOOT_CPU_OFF + 0x18u, 0ull);
#else
    put64(p + 0x40u, c->ipu_1a8);
    put64(p + 0x48u, c->ipu_2c8);
    put64(p + 0x50u, c->ipu_120_ptr);
    put64(p + 0x58u, c->ipu_1a0_ptr);
    put32(p + 0x60u, c->ipu_preview_valid[0]);
    put32(p + 0x64u, c->ipu_preview_valid[1]);
    put64(p + Z8P_BOOT_CPU_OFF + 0x00u, c->midr_el1);
    put64(p + Z8P_BOOT_CPU_OFF + 0x08u, c->id_aa64isar0_el1);
    put64(p + Z8P_BOOT_CPU_OFF + 0x10u, c->id_aa64pfr0_el1);
    put64(p + Z8P_BOOT_CPU_OFF + 0x18u, c->sctlr_el1);
#endif

    q = p + Z8P_BOOT_BENCH_OFF;
    bench_write_zero(q);
    q += Z8P_BOOT_BENCH_BYTES;
    bench_write_zero(q);
    q += Z8P_BOOT_BENCH_BYTES;
#if Z8P_DUAL_STATE
    z8p_zero(q, 2u * Z8P_BOOT_PREVIEW_BYTES);
    q += 2u * Z8P_BOOT_PREVIEW_BYTES;
#else
    copyb(q, c->ipu_120, Z8P_BOOT_PREVIEW_BYTES);
    q += Z8P_BOOT_PREVIEW_BYTES;
    copyb(q, c->ipu_1a0, Z8P_BOOT_PREVIEW_BYTES);
    q += Z8P_BOOT_PREVIEW_BYTES;
#endif
    put32(p + 0x10u, (uint32_t)(q - p));
    crc = z8p_crc32(p, (uint32_t)(q - p));
    put32(q, crc);
    return (uint32_t)(q - p) + 4u;
}

#if Z8P_ENABLE_DUMP_WRITES || defined(Z8_PROBE_HOST_TEST)
static uint32_t build_dump(uint8_t *p, uint32_t dump_no, uint64_t cv)
{
    z8p_control_t *c = Z8P_CONTROL;
    uint8_t *q;
    uint32_t i, count, total, crc;

    z8p_zero(p, Z8P_DUMP_HEADER);
    copyb(p, Z8P_DUMP_MAGIC, 8u);
    put32(p + 0x08u, Z8P_VERSION);
    put32(p + 0x0Cu, Z8P_DUMP_HEADER);
    put32(p + 0x10u, 0u);
    put32(p + 0x14u, dump_no);
    put32(p + 0x18u, c->ring_count);
    put32(p + 0x1Cu, c->ring_head);
    put64(p + 0x20u, cv);
    put64(p + 0x28u, c->bird_slot_hits);
    put64(p + 0x30u, c->ui_det_hits);
    put64(p + 0x38u, c->result_calls);
    put64(p + 0x40u, c->publish_calls);
    put64(p + 0x48u, c->ipu_120_ptr);
    put64(p + 0x50u, c->ipu_1a0_ptr);
    put64(p + 0x58u, c->ipu_1a8);
    put64(p + 0x60u, c->ipu_2c8);
    put32(p + 0x68u, c->ipu_preview_valid[0]);
    put32(p + 0x6Cu, c->ipu_preview_valid[1]);
    put64(p + 0x70u, c->result_live_hits);
    put64(p + 0x78u, c->last_result_ptr);
    put64(p + Z8P_DUMP_STATE_PTR_OFF, c->last_state_ptr);

    q = p + Z8P_DUMP_PREVIEW_OFF;
    copyb(q, c->ipu_120, 256u); q += 256u;
    copyb(q, c->ipu_1a0, 256u); q += 256u;

    count = c->ring_count;
    if (count > Z8P_RING_SLOTS) count = Z8P_RING_SLOTS;
    for (i = 0u; i < count; i++) {
        uint32_t slot = (c->ring_head + Z8P_RING_SLOTS - i) % Z8P_RING_SLOTS;
        copyb(q, ring_slot(slot), Z8P_SLOT_BYTES);
        q += Z8P_SLOT_BYTES;
    }
    total = (uint32_t)(q - p);
    put32(p + 0x10u, total);
    crc = z8p_crc32(p, total);
    put32(q, crc);
    return total + 4u;
}
#endif /* Z8P_ENABLE_DUMP_WRITES || Z8_PROBE_HOST_TEST */

static int write_boot_attempt(z8p_control_t *c)
{
#if !Z8P_CARD_LOGS_ENABLED
    /* Release: do not build the BOOT container into the DMA scratch, do
     * not touch the card API, and keep the worker heartbeat advance (the
     * live liveness state machine) exactly as in the proven build. */
    c->slim_heartbeat++;
    c->slim_hb_cv = z8p_read_cv();
    z8p_dmb();
    return 0;
#else
    uint32_t len = build_boot(Z8P_DMA);
    int ok;

    c->slim_heartbeat++;
    c->slim_hb_cv = z8p_read_cv();
    z8p_dmb();
    ok = write_file(Z8P_BOOT_PATH_A, Z8P_DMA, len);
    if (ok == 0) ok = write_file(Z8P_BOOT_PATH_B, Z8P_DMA, len);
    return ok;
#endif
}

static int write_boot_file(z8p_control_t *c)
{
#if !Z8P_CARD_LOGS_ENABLED
    /* Release: no BOOT dump.  Advance the worker heartbeat exactly like one
     * attempt of the proven BOOT path, then return before any retry sleep
     * or FAT32 call.  boot_ok stays 0 (no file was written);
     * files_ok/files_fail are untouched so the control page never reports
     * a phantom card error. */
    (void)write_boot_attempt(c);
    return 0;
#else
    int ok = 0, r;
    for (r = 0; (uint32_t)r < Z8P_BOOT_TRIES && ok == 0; r++) {
        /* BUG #3: card mount can take up to 8 x 2 s.  Refresh the CPU1
         * heartbeat before and after each retry sleep so CPU0 never mistakes
         * a slow/no-card boot for a dead worker and double-spawns it. */
        if (r != 0) {
            Z8P_SLEEP(Z8P_BOOT_GAP_MS);
            c->slim_heartbeat++;
            c->slim_hb_cv = z8p_read_cv();
            z8p_dmb();
        }
        ok = write_boot_attempt(c);
    }
    c->slim_heartbeat++;
    c->slim_hb_cv = z8p_read_cv();
    c->boot_ok = (ok != 0) ? 1u : 0u;
    if (ok != 0) c->files_ok++; else c->files_fail++;
    return ok;
#endif
}

#ifdef Z8_PROBE_HOST_TEST
/* Release-mode host proof entry point: runs the real BOOT writer (including
 * its retry burst) so the test can prove it is a clean no-op with zero card
 * FS calls and zero sleeps.  Never linked into the firmware image. */
int z8p_boot_file_try(z8p_control_t *c)
{
    return write_boot_file(c);
}
#endif

#ifndef Z8_PROBE_HOST_TEST
/* Stage B2-2: the 8 x 2 s burst above is still allowed to finish first, so the
 * proven early-boot path and its timing are unchanged.  If the FAT32 volume is
 * simply not ready yet, the real worker retries the same stock file API from
 * its main loop every Z8P_BOOT_RETRY_MS until the BOOT file exists.  The
 * per-task last-try counter lives on the worker stack (no .bss section, which
 * the checked cave linker rejects). */
static int write_boot_retry(z8p_control_t *c, uint64_t *last_cv)
{
#if !Z8P_CARD_LOGS_ENABLED
    /* Release: no BOOT file exists by design, so never re-run the writer
     * or burn a 2 s retry slot from the worker loop. */
    (void)c;
    (void)last_cv;
    return 0;
#else
    uint64_t cv, f, gap;
    int ok;

    if (c->boot_ok != 0u) return 1;
    cv = z8p_read_cv();
    f = c->cntfrq ? c->cntfrq : 62500000ull;
    gap = (f / 1000ull) * (uint64_t)Z8P_BOOT_RETRY_MS;
    if (*last_cv != 0ull && cv >= *last_cv && cv - *last_cv < gap) {
        return 0;
    }
    ok = write_boot_attempt(c);
    *last_cv = z8p_read_cv();
    if (ok == 0) return 0;
    /* The burst may already have counted one failure; a later success is the
     * only BOOT outcome that matters for files_ok/files_fail. */
    c->boot_ok = 1u;
    c->files_ok++;
    c->files_fail = 0u;
    return 1;
#endif
}
#endif /* Z8_PROBE_HOST_TEST */

#if Z8P_ENABLE_DUMP_WRITES || defined(Z8_PROBE_HOST_TEST)
static int write_dump_file(z8p_control_t *c, uint32_t dump_no, uint64_t cv)
{
#if !Z8P_CARD_LOGS_ENABLED
    (void)c;
    (void)dump_no;
    (void)cv;
    return 0;
#else
    uint32_t len = build_dump(Z8P_DMA, dump_no, cv);
    int ok = 0, r;
    for (r = 0; r < 3 && ok == 0; r++) {
        ok = write_file("A:\\Z8BR_DUMP.BIN", Z8P_DMA, len);
        if (ok == 0) ok = write_file("B:\\Z8BR_DUMP.BIN", Z8P_DMA, len);
        if (ok == 0) Z8P_SLEEP(3000u);
    }
    if (ok != 0) {
        c->dumps++;
        c->files_ok++;
        c->last_dump_cv = cv;
    } else {
        c->files_fail++;
    }
    return ok;
#endif
}
#endif /* Z8P_ENABLE_DUMP_WRITES || Z8_PROBE_HOST_TEST */

/* ------------------------------------------------------------------ */
/* Worker                                                              */
/* ------------------------------------------------------------------ */
/* Stage 5B-2a worker-side live crop scheduling.  Stage 5B-3a makes it
 * box-driven: at most three 96x64 crops, only from a non-empty box no older
 * than Z8P_BOX_FRESH_MS, and at least 1.5 s apart.  Deliberately NOT in a hot
 * hook.
 *
 * Stage 6C-1: compiled out of the firmware worker.  Three 28.5 KiB SD writes
 * during active tracking were the last visible source of focus-box stutter;
 * z8p_crop_capture() itself is untouched and remains the Part B / host test
 * entry point. */
#if Z8P_ENABLE_CROP_DUMPS
static void crop_try(z8p_control_t *c)
{
    uint64_t cv, f, fresh, gap, skew, box_cv;

    if (c->crops_done >= Z8P_CROP_MAX) return;
    if (c->latest_box_valid == 0u) {
        c->crop_nobox_skips++;
        return;
    }
    box_cv = c->latest_box_cv;
    z8p_dmb();
    cv = z8p_read_cv();
    f = c->cntfrq ? c->cntfrq : read_cntfrq();
    fresh = (f / 1000ull) * (uint64_t)Z8P_BOX_FRESH_MS;
    skew = z8p_skew_ticks(f);
    if (!z8p_age_ok(cv, box_cv, fresh, skew)) {
        c->crop_nobox_skips++;
        return;
    }
    if (z8p_crop_box(c->latest_box_result, Z8P_RESULT_BYTES,
                     0, 0, 0, 0, 0, 0) == 0) {
        c->crop_nobox_skips++;
        return;
    }
    gap = (f / 1000ull) * (uint64_t)Z8P_CROP_GAP_MS;
    if (c->last_crop_cv != 0ull && cv >= c->last_crop_cv &&
        cv - c->last_crop_cv < gap) {
        return;
    }
    if (z8p_crop_capture(c->crops_done + 1u)) {
        c->last_crop_cv = cv;
    }
}
#endif /* Z8P_ENABLE_CROP_DUMPS */

#ifndef Z8_PROBE_HOST_TEST
/* ------------------------------------------------------------------ */
/* Stage 6G-b5 CPU1 Z8BRslim worker                                    */
/* ------------------------------------------------------------------ */
/* Pinned to CPU1 (MPIDR aff0 == 1).  Sole owner of Z8P_SCRATCH_VA,
 * Z8P_DMA_VA, af.ff and every card write.  It records its own MPIDR into the
 * control page before the BOOT container is built, so Z8BR_BOOT.BIN proves
 * 0x80000001 on real hardware.  After the 3 s RTOS settle, the 10-run Slim
 * benchmark, the IPU readback and the BOOT write, it spawns Z8BRveto on CPU2
 * from normal task context (heap_alloc + cre_tsk are legal here). */
static void z8p_slim_task(void *arg)
{
    z8p_control_t *c = Z8P_CONTROL;
    uint64_t m;
    uint64_t boot_try_cv = 0ull;
    uint32_t settle;
    uint32_t my_epoch;

    (void)arg;
    ctl_init();
    z8p_ppl_init();
    z8p_npd_init(c);
    my_epoch = c->r16.epoch;
#if Z8P_CPU_AI_ENABLED
    z8p_enable_fp();
#endif
    m = read_mpidr();
    c->slim_mpidr = m;
    c->mpidr_el1 = m;                 /* Z8BR_BOOT.BIN CPU proof */
    c->af.slim_cpu = (uint8_t)(m & 0xFu);
    c->slim_hb_cv = z8p_read_cv();
    z8p_dmb();
    c->slim_alive = 1u;
    z8p_dmb();

    /* BUG #3: 6 x 500 ms settle with a heartbeat refresh every chunk.  A
     * single 3 s sleep + 16 s of BOOT retries used to exceed the 5 s CPU0
     * liveness window and could spawn a duplicate CPU1 task (16 KiB leak). */
    for (settle = 0u; settle < 6u; settle++) {
        z8p_sleep_ms(500u);
        c->slim_heartbeat++;
        c->slim_hb_cv = z8p_read_cv();
        z8p_dmb();
    }
#if Z8P_CARD_LOGS_ENABLED
    /* Release: no Z8BR_BOOT.BIN consumer exists, so never touch the IPU
     * globals (0xA02E90120) at boot. */
    read_ipu(c);
#endif
    c->slim_heartbeat++;
    c->slim_hb_cv = z8p_read_cv();
    (void)write_boot_file(c);
    c->slim_heartbeat++;
    c->slim_hb_cv = z8p_read_cv();
#if Z8P_CPU_AI_ENABLED
    (void)z8p_af_spawn_veto(c);
#endif

    for (;;) {
        uint64_t cv, f, fresh, skew, box_cv, hb;
        uint32_t box_valid;
        uint32_t sleep_ms;
        int active;

        (void)write_boot_retry(c, &boot_try_cv);
        c->slim_heartbeat++;
        hb = z8p_read_cv();
        c->slim_hb_cv = hb;
        /* 04.53.01 P0: a stale-generation duplicate quiesces with zero
         * Nikon-DDR access; a standby (no fresh result/publish/tap) worker
         * only advances its heartbeat and sleeps 250 ms. */
        if (c->r16.epoch != my_epoch) {
            z8p_sleep_ms(1000u);
            continue;
        }
        if (!z8p_lv_on(c)) {
            c->r16.standby++;
            c->r16.standby_entries++;
            c->r16.lv_gate_skips++;
            z8p_sleep_ms(250u);
            continue;
        }
        f = c->cntfrq ? c->cntfrq : read_cntfrq();
        fresh = (f / 1000ull) * (uint64_t)Z8P_AF_BOX_FRESH_MS;
        skew = z8p_skew_ticks(f);
        /* Stage 6G-b6: foreign latest_box_cv FIRST, dmb ish, then cntvct. */
        box_cv = c->latest_box_cv;
        box_valid = c->latest_box_valid;
        z8p_dmb();
        cv = z8p_read_cv();
        active = (box_valid != 0u && box_cv != 0ull &&
                  z8p_age_ok(cv, box_cv, fresh, skew) != 0) ? 1 : 0;

        /* R4 FIX #3: the histogram worker must run on EVERY CPU1 iteration,
         * not only when a fresh AF box exists.  Run #15 measured active == 0
         * on almost every early frame (6/817 for the whole run) while the
         * Hook #6 cand_calls counter reached 2,032, so the request was never
         * consumed and hist_valid stayed 0.  It is an O(1) early return when
         * hist_req.ready == 0 and remains single-owner on CPU1. */
        (void)z8p_b2_hist_task(c);

#if !Z8P_CPU_AI_ENABLED
        /* 04.71 Pure Hardware NPU+IPU: zero CPU neural network inference!
         * CPU1 only runs lightweight pure-GPR 56x72 Gear-2 luminance sampling
         * + L2 / B2 / NP2K polling at a quiet 25 ms LiveView cadence. */
        (void)active;
        {
            uint32_t vs1 = c->r19.vis.seq;
            if (vs1 != 0u && (vs1 & 1u) == 0u) {
                uint16_t vx = c->r19.vis.cx, vy = c->r19.vis.cy;
                z8p_dmb();
                if (c->r19.vis.seq == vs1 && vx < 1024u && vy < 680u) {
                    (void)z8p_af_sample_eye_56x72(c, vx, vy);
                }
            }
        }
        (void)z8p_b2_people_task(c, 0u);
        sleep_ms = 25u;
#else
        if (z8p_af_r20_step(c) != 0) {
            /* Phase R20 Feature 4 owned this iteration's CPU1 scratch/DMA. */
            sleep_ms = (c->af.last_infer_us > Z8P_ACTIVE_SLOW_INFER_US)
                           ? Z8P_ACTIVE_SLOW_SLEEP_MS
                           : Z8P_ACTIVE_SLEEP_MS;
        } else if (active != 0) {
            /* CPU0 is untouched, so Slim runs at the full model cadence.
             * Real Z8 Run #9 measured 9.1..12.7 ms (median 9.86 ms), so the
             * 18 ms threshold leaves normal 10..13 ms frames at ~80..90 Hz;
             * only genuine >18 ms shutter/burst pressure backs off to 25 ms. */
            uint32_t wr0 = c->af.worker_runs;

            (void)z8p_af_slim_step(c);
            /* R14 (Real Z8 Run #25): an Animal/People result (class != 1)
             * latches latest_box_valid too, so `active` stayed 1 and the
             * idle-only People task never ran (land5_runs == 0, Gear 2 never
             * entered, tightens == 0).  When this Slim step did no Bird work
             * (worker_runs unchanged: non-Bird class or tight-P3 yield) the
             * CPU1 scratch is free, so give the People/Animal EYE publisher
             * its turn.  It is an O(1) no-op without a fresh mode 0/1 frame. */
            if (c->af.worker_runs == wr0) (void)z8p_b2_people_task(c, 0u);
            sleep_ms = (c->af.last_infer_us > Z8P_ACTIVE_SLOW_INFER_US)
                           ? Z8P_ACTIVE_SLOW_SLEEP_MS
                           : Z8P_ACTIVE_SLEEP_MS;
        } else {
            /* Never wipe an un-consumed synthetic R20 rescue. */
            if (c->af.ff.valid == 0u || c->af.ff.synthetic == 0u) {
                z8p_af_clear_ff(c);
            }
            /* Shadow People/Animal land5: no active Bird frame, so this is
             * the only owner of the CPU1 scratch on this iteration.
             *
             * 04.64.00 Native-Eye Yield #3: rc == 1 means land5 ACTUALLY ran
             * (SYNTH_P4 rescue) -> 2 ms fast cadence, with the same >18 ms ->
             * 25 ms RAW-burst backoff as Bird.  rc == 2 means only
             * b2_g2_publish() updated the EYE sample (Nikon already has a
             * native eye / Gear-2 only) -> quiet 12 ms warm poll.  A fresh
             * no-work People snapshot also uses the 12 ms warm poll; the
             * 100 ms idle sleep is reserved for a stream silent > 250 ms. */
            {
                int ppl_rc = z8p_b2_people_task(c, 0u);

                if (ppl_rc == 1) {
                    sleep_ms = (c->af.last_infer_us > Z8P_ACTIVE_SLOW_INFER_US)
                                   ? Z8P_ACTIVE_SLOW_SLEEP_MS
                                   : Z8P_PEOPLE_ACTIVE_SLEEP_MS;
                    z8p_ppl_count(Z8P_PPLC_FAST);
                } else {
                    int warm = (ppl_rc == 2) ? 1 : 0;

                    if (warm == 0) {
                        uint64_t sn_cv = c->b2p.people_snap[0].cv;
                        uint64_t now_cv, win, skew2;
                        /* BUG #2: take the newer of mode 0 and mode 1/class 1.
                         * If either snapshot is inside the 250 ms window the
                         * newer one is too, so one age test covers both. */
                        if (c->b2p.people_snap[1].result[0x24] == 1u &&
                            c->b2p.people_snap[1].cv > sn_cv) {
                            sn_cv = c->b2p.people_snap[1].cv;
                        }
                        z8p_dmb();
                        now_cv = z8p_read_cv();
                        win = (f / 1000ull) *
                              (uint64_t)Z8P_PEOPLE_WARM_WINDOW_MS;
                        skew2 = z8p_skew_ticks(f);
                        if (sn_cv != 0ull &&
                            z8p_age_ok(now_cv, sn_cv, win, skew2) != 0) {
                            warm = 1;
                        }
                    }
                    if (warm != 0) {
                        sleep_ms = Z8P_PEOPLE_WARM_SLEEP_MS;
                        z8p_ppl_count(Z8P_PPLC_WARM);
                    } else {
                        sleep_ms = Z8P_IDLE_SLEEP_MS;
                        z8p_ppl_count(Z8P_PPLC_IDLE);
                    }
                }
            }
        }
#endif /* !Z8P_CPU_AI_ENABLED */
#if Z8P_CARD_LOGS_ENABLED || defined(Z8_PROBE_HOST_TEST) || \
    defined(Z8_PROBE_PARTB_TEST)
        /* AF6B (576 B, <=2 writes) is the only periodic card traffic. */
        (void)z8p_af_file_try(c);
#endif
        /* Stage L2-P1: <=250 ms read-only Layer-2 snapshot opportunity.  All
         * reads are direct/validated DDR loads; the hot AF hooks are untouched. */
        (void)z8p_l2_poll(c);
        (void)z8p_b2_poll(c);
        /* R2-Adapt: 25 ms-gated coarse-to-fine gear feedback.  The Slim loop
         * runs every ~18 ms while a bird is active, so this is the required
         * ~25 ms cadence; it is zero-blocking and never touches the AF hooks. */
        (void)z8p_l2_adapt_poll(c);
        /* 04.64.00 Feature #5: CPU1-only, burst-safe 4 KiB probe writer. */
        z8p_ppl_poll(c);
        /* 04.64.00 NP2K: pure read-only DDR snapshot + Z8BRNP2K.BIN. */
        z8p_np2k_poll(c);
        /* 04.84.00 NPD capture: CPU1 flush of A:\/B:\Z8NPD00..19.BIN. */
        z8p_npd_poll(c);
        z8p_sleep_ms(sleep_ms);
    }
}
#endif /* Z8_PROBE_HOST_TEST */

void z8p_worker(void *arg)
{
    z8p_control_t *c = Z8P_CONTROL;
#ifndef Z8_PROBE_HOST_TEST
    uint64_t boot_try_cv = 0ull;
#endif

    (void)arg;
    ctl_init();
    z8p_npd_init(c);
    Z8P_SLEEP(Z8P_SLEEP_MS);
#if Z8P_CARD_LOGS_ENABLED
    read_ipu(c);
#endif
    (void)write_boot_file(c);

    for (;;) {
        uint64_t cv, f, fresh, skew, box_cv;
        uint32_t box_valid;
        uint32_t sleep_ms;
        int active;

#ifndef Z8_PROBE_HOST_TEST
        (void)write_boot_retry(c, &boot_try_cv);
#endif
        f = c->cntfrq ? c->cntfrq : read_cntfrq();
        fresh = (f / 1000ull) * (uint64_t)Z8P_AF_BOX_FRESH_MS;
        skew = z8p_skew_ticks(f);
        /* Stage 6G-b6: foreign latest_box_cv FIRST, dmb ish, then cntvct. */
        box_cv = c->latest_box_cv;
        box_valid = c->latest_box_valid;
        z8p_dmb();
        cv = z8p_read_cv();
        active = (box_valid != 0u && box_cv != 0ull &&
                  z8p_age_ok(cv, box_cv, fresh, skew) != 0) ? 1 : 0;

        /* R4 FIX #3: unconditional CPU1 histogram opportunity in the legacy
         * fallback worker too (O(1) when no request is pending). */
        (void)z8p_b2_hist_task(c);

#if !Z8P_CPU_AI_ENABLED
        /* 04.71 Pure Hardware NPU+IPU: zero CPU neural network inference!
         * CPU1 only runs lightweight pure-GPR 56x72 Gear-2 luminance sampling
         * + L2 / B2 / NP2K polling at a quiet 25 ms LiveView cadence. */
        (void)active;
        {
            uint32_t vs1 = c->r19.vis.seq;
            if (vs1 != 0u && (vs1 & 1u) == 0u) {
                uint16_t vx = c->r19.vis.cx, vy = c->r19.vis.cy;
                z8p_dmb();
                if (c->r19.vis.seq == vs1 && vx < 1024u && vy < 680u) {
                    (void)z8p_af_sample_eye_56x72(c, vx, vy);
                }
            }
        }
        (void)z8p_b2_people_task(c, 0u);
        sleep_ms = 25u;
#else
        if (z8p_af_r20_step(c) != 0) {
            /* Phase R20 Feature 4 owned this legacy-fallback iteration. */
            sleep_ms = (c->af.last_infer_us >
                        Z8P_LEGACY_ACTIVE_SLOW_INFER_US)
                           ? Z8P_LEGACY_ACTIVE_SLOW_SLEEP_MS
                           : Z8P_LEGACY_ACTIVE_SLEEP_MS;
        } else if (active != 0) {
            /* Legacy fallback keeps the proven 6F-b4 55/110 ms cadence and
             * the inline VetoNet-64 path.  It is only used when cre_tsk or
             * heap_alloc failed. */
            {
                uint32_t wr0 = c->af.worker_runs;

                (void)z8p_af_worker_step(c);
                if (c->af.worker_runs == wr0) {
                    (void)z8p_b2_people_task(c, 0u);   /* R14 symmetry */
                }
            }
            sleep_ms = (c->af.last_infer_us > Z8P_LEGACY_ACTIVE_SLOW_INFER_US)
                           ? Z8P_LEGACY_ACTIVE_SLOW_SLEEP_MS
                           : Z8P_LEGACY_ACTIVE_SLEEP_MS;
        } else {
            /* No fresh box: invalidate the feed-forward cache and sleep at
             * ~5 Hz.  Never wipe an un-consumed synthetic R20 rescue. */
            if (c->af.ff.valid == 0u || c->af.ff.synthetic == 0u) {
                z8p_af_clear_ff(c);
            }
            (void)z8p_b2_people_task(c, 0u);
            sleep_ms = Z8P_LEGACY_IDLE_SLEEP_MS;
        }
#endif /* !Z8P_CPU_AI_ENABLED */

        /* Stage 6C-1: no 28.5 KiB x 3 crop dumps during live tracking. */
#if Z8P_ENABLE_CROP_DUMPS
        crop_try(c);
#endif
#if Z8P_CARD_LOGS_ENABLED || defined(Z8_PROBE_HOST_TEST) || \
    defined(Z8_PROBE_PARTB_TEST)
        /* AF6B is the only periodic telemetry file: 576 B, at most twice,
         * at least 10 s apart, after >= 15 applied frames. */
        (void)z8p_af_file_try(c);
#endif
        /* Stage L2-P1: read-only L2 snapshot opportunity in the legacy worker
         * too, so a CPU1 spawn failure never disables the telemetry. */
        (void)z8p_l2_poll(c);
        (void)z8p_b2_poll(c);
        (void)z8p_l2_adapt_poll(c);
        z8p_np2k_poll(c);
        z8p_npd_poll(c);
        /* Stage 6D-a3: Z8BR_DUMP.BIN (22 KiB) is compiled out of the live
         * worker; only BOOT and AF6B touch the card while tracking. */
#if Z8P_ENABLE_DUMP_WRITES
        /* One steady post-writeback DUMP, never before the eye writeback
         * has been running for real. */
        if (c->dumps < Z8P_DUMP_MAX_AFTER_APPLIED &&
            c->af.applied_frames >= Z8P_DUMP_MIN_APPLIED &&
            c->ring_count > 0u && c->ui_det_hits > 0ull) {
            uint64_t gap = (f / 1000ull) * (uint64_t)Z8P_DUMP_GAP_MS;
            if (c->last_dump_cv == 0ull || cv < c->last_dump_cv ||
                cv - c->last_dump_cv >= gap) {
                (void)write_dump_file(c, c->dumps + 1u, cv);
            }
        }
#endif
        Z8P_SLEEP(sleep_ms);
    }
}

/* Host-test one-shot: benchmarks + IPU read + one BOOT and one DUMP file,
 * without the firmware's 3 s settle or the infinite dump loop. */
void z8p_worker_once(void)
{
    z8p_control_t *c = Z8P_CONTROL;

    ctl_init();
#if Z8P_CARD_LOGS_ENABLED
    read_ipu(c);
#endif
    (void)write_boot_file(c);
#if Z8P_ENABLE_DUMP_WRITES || defined(Z8_PROBE_HOST_TEST)
    (void)write_dump_file(c, c->dumps + 1u, z8p_read_cv());
#endif
}
