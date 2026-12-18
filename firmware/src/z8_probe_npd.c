/* 04.85.00 Live 16-Window (4x4) Batch-8 NEON Neural PDAF Shadow Mode.
 *
 * Hook #14 read-only observer.  Runs once per 120 Hz AF frame on CPU0 after
 * the 0x40DF2E18 row loop completes.  The trampoline preserves x0..x7/x30,
 * all 32 full 128-bit NEON registers q0..q31 and fpsr/fpcr, calls
 * z8p_npd_on_grid_done(x19 = ctx 0xA03870C80), restores everything and
 * tail-branches the displaced stock `bl 0x40d2d664`.
 *
 * On EVERY AF frame:
 *   1. aperture-checked read of ctx metadata + identical C 4.84 4x4 window
 *      selection;
 *   2. normalize each window's live L[65]/R[65] curves into ws->q7[16][4][65]
 *      (unused windows are zeroed so the empty-curve gate excludes them);
 *   3. time z8_npd_infer_q7_neon() with 24 MHz z8p_read_cv() (pure NEON
 *      inference ticks AND total Hook #14 ticks);
 *   4. convert Neural disp_fused_q8 through the exact Phase-1 0x40DF9538
 *      Nikon-unit formula using live K_lens/K_ch/scale_0c/mode6_shift/
 *      offset_10 and field_curv_4c/g_off70;
 *   5. update the live cumulative scorecard (seqlock, lock-free for CPU1);
 *   6. append a compact 192 B frame record to the 320-slot ring (>=100 ms
 *      pacing or immediate on bimodal / red-box / H20 frames).
 *
 * CPU1 z8p_npd_poll() snapshots the live scorecard into the 1,024 B NSH1
 * header, writes END5 + CRC32 and emits A:\/B:\Z8NPDSHD.BIN via
 * z8p_card_emit() every 4 s (once >=8 frames, max 30 refreshes).  While
 * flushing, CPU0 keeps running inference + scorecard accounting without
 * blocking and simply skips ring appends.
 *
 * Safety contract:
 *   - every Nikon DDR dereference is aperture/alignment-checked;
 *   - no Nikon function calls from Hook #14;
 *   - zero SIMD/FP in this object, zero integer division;
 *   - zero writes to Nikon AF/UI state; all mutable memory is the private
 *     80 KiB RW window at Z8P_SCRATCH_VA.
 */
#include "z8_probe.h"
#include "z8_probe_np2k.h"
#include "z8_probe_npd.h"
#include "z8_probe_rev.h"

#if Z8P_NPD_CAP_ENABLED

#ifdef Z8_PROBE_HOST_TEST
const uint8_t *z8p_test_np2k_map(uint64_t va);
_Alignas(64) static uint8_t g_npd_host_window[Z8P_NPD_WINDOW_BYTES];
#define NPD_WINDOW_BASE (g_npd_host_window)
#else
#define NPD_WINDOW_BASE ((uint8_t *)(uintptr_t)Z8P_SCRATCH_VA)
#endif
#define NPD_WS_PTR ((z8_npd_workspace_t *)(void *)(NPD_WINDOW_BASE + \
                                                    Z8P_NPD_WS_OFF))
#define NPD_IMG_PTR (NPD_WINDOW_BASE + Z8P_NPD_SHADOW_OFF)
#define NPD_STATE_PTR ((z8p_npd_shadow_state_t *)(void *)(NPD_WINDOW_BASE + \
                                                          Z8P_NPD_STATE_OFF))

#if Z8P_NPD_CARD_LOG_ENABLED
static const char npd_path_a[16] = "A:\\Z8NPDSHD.BIN";
static const char npd_path_b[16] = "B:\\Z8NPDSHD.BIN";
#endif

/* 4x4 probe order: (dr, dc) row-major relative to (r_base, c_base). */
static const int8_t npd_offs[16][2] = {
    {0, 0}, {0, 1}, {0, 2}, {0, 3},
    {1, 0}, {1, 1}, {1, 2}, {1, 3},
    {2, 0}, {2, 1}, {2, 2}, {2, 3},
    {3, 0}, {3, 1}, {3, 2}, {3, 3}
};

/* ------------------------------------------------------------------ */
/* Hook-local probe scratch inside ws->aux (1,024 B, ZERO large stack) */
/* ------------------------------------------------------------------ */
typedef struct npd_win_meta {
    uint8_t mode;
    uint8_t state_d;
    uint8_t valid_disp;
    uint8_t gate;
    int32_t k_lr;
    int32_t k_ch;
    int32_t disp_q8;
    int32_t offset_10;
    int32_t raw_c0;
    int32_t field_curv;
    int32_t final_a;
    uint16_t e_flags;
    uint16_t pad0;
} npd_win_meta_t;

typedef struct npd_probe_aux {
    npd_win_meta_t win[16];      /* 576 B */
    uint16_t sel_k[16];          /*  32 B */
    uint16_t sel_g[16];          /*  32 B */
    int32_t nvals[16];           /*  64 B */
    int32_t nnvals[16];          /*  64 B */
    uint8_t rec[Z8P_NPD_SHADOW_FRAME_BYTES]; /* 192 B */
    uint8_t sel_r[16];           /*  16 B grid row of each window */
    uint8_t sel_c[16];           /*  16 B grid col of each window */
    uint8_t pad[32];             /*  32 B -> 1,024 B */
} npd_probe_aux_t;

_Static_assert(sizeof(npd_win_meta_t) == 36u, "npd win meta size");
_Static_assert(sizeof(npd_probe_aux_t) == 1024u, "npd probe aux size");

typedef struct npd_fs {
    uint32_t n_win;
    uint32_t n_valid_nikon;
    uint32_t n_highconf_nn;
    uint32_t n_gated_empty;
    int32_t nikon_med;
    int32_t nn_med;
    int32_t nikon_spread;
    int32_t nn_spread;
    uint32_t clean_cnt;
    uint32_t fused_lt_0p5;
    uint32_t fused_lt_1p0;
    uint32_t fused_lt_2p0;
    uint32_t single_sign_ok;
    uint32_t fused_sign_ok;
    uint64_t single_err_sum;
    uint64_t fused_err_sum;
    uint64_t raw_c0_err_sum;
    uint64_t final_err_sum;
    uint32_t raw_c0_cnt;
    uint32_t final_cnt;
    uint32_t d3_total;
    uint32_t d3_empty_gated;
    uint32_t d3_nonempty;
    uint32_t d3_nn_highconf;
    uint32_t d3_nn_agree_lt2px;
    uint32_t d3_nn_checked_with_ref;
    uint32_t bimodal_frames;
    uint32_t bimodal_windows;
    uint32_t bimodal_nn_tighter_spread;
    uint32_t redbox_frames;
    uint32_t redbox_frames_nonempty;
    uint32_t redbox_frames_nn_rescued;
    uint32_t active_frames_written;
    uint32_t active_clean_wins;
    uint32_t active_d3_rescued_wins;
    uint32_t active_redbox_frames;
    uint32_t active_redbox_wins;
    uint32_t active_deadband_kept;
    uint32_t active_clamped_skip;
    uint32_t active_sparse_redbox_frames;
    uint32_t active_tierbc_redbox_frames;
    uint32_t ll_lead_frames;
    uint32_t ll_brake_frames;
    uint32_t ll_damp_frames;
    uint32_t redbox_tier; /* 0=none, 1=A_std, 2=B_soft_bokeh, 3=C_cluster3, 4=D_sparse */
    uint32_t ll_valid;
    int32_t  ll_curr_med_q8;
    int32_t  ll_scale16;
    int32_t  ll_lead_q8;
    uint32_t flags;
    uint32_t af_period_us;
} npd_fs_t;

typedef struct npd_lens_profile {
    uint32_t profile_id;
    int32_t  disp_bias_q8;
    uint8_t  sparse_enabled;
    uint8_t  sparse_min_gated;
    uint8_t  sparse_min_wins;
    uint8_t  sparse_min_q;
    int32_t  sparse_max_spread_q8;
    uint8_t  leadlag_enabled;
    uint8_t  tierbc_enabled;
    uint8_t  pad0;
    uint8_t  pad1;
} npd_lens_profile_t;

typedef struct npd_lens_obs {
    uint32_t profile_id;
    uint32_t f_num_q8;
    uint32_t f_open_q8;
    uint32_t mount_prop;
    int32_t  disp_bias_q8;
    uint32_t detect_flags;
    uint32_t root_sig[4];
    uint8_t  make[8];
    uint8_t  model[48];
    const npd_lens_profile_t *prof;
} npd_lens_obs_t;

static const npd_lens_profile_t npd_lens_profiles[3] = {
    /* 0: NIKKOR Z / Default (-0.125 px center, stock servo, standard 4-win redbox) */
    { Z8P_NPD_LENS_PROF_NIKKOR,        -32, 0u, 16u, 4u, 180u, 512, 0u, 0u, 0u, 0u },
    /* 1: Viltrox AF 135/1.8 LAB Z (-0.188 px + Lead-Lag + Tier B/C/D rescue) */
    { Z8P_NPD_LENS_PROF_VILTROX_135,   -48, 1u, 10u, 2u, 190u, 512, 1u, 1u, 0u, 0u },
    /* 2: Third-Party Fast Prime (-0.188 px + Lead-Lag + Tier B/C/D rescue) */
    { Z8P_NPD_LENS_PROF_3RDPARTY_FAST, -48, 1u, 10u, 2u, 195u, 384, 1u, 1u, 0u, 0u },
};

static inline void npd_dmb(void)
{
#ifdef Z8_PROBE_HOST_TEST
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
#else
    __asm__ volatile("dmb ish" ::: "memory");
#endif
}

__attribute__((noinline, optimize("no-tree-loop-distribute-patterns")))
static void npd_memzero(void *dst, uint32_t n)
{
    uint8_t *p = (uint8_t *)dst;
    if ((((uintptr_t)p & 7u) == 0u) && (n >= 8u)) {
        uint64_t *p64 = (uint64_t *)(void *)p;
        uint32_t nw = n >> 3;
        while (nw-- != 0u) *p64++ = 0ull;
        p = (uint8_t *)p64;
        n &= 7u;
    }
    while (n-- != 0u) *p++ = 0u;
}

__attribute__((noinline, optimize("no-tree-loop-distribute-patterns")))
static void npd_memcpy(void *dst, const void *src, uint32_t n)
{
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    if (((((uintptr_t)d | (uintptr_t)s) & 7u) == 0u) && (n >= 8u)) {
        uint64_t *d64 = (uint64_t *)(void *)d;
        const uint64_t *s64 = (const uint64_t *)(const void *)s;
        uint32_t nw = n >> 3;
        while (nw-- != 0u) *d64++ = *s64++;
        d = (uint8_t *)d64;
        s = (const uint8_t *)s64;
        n &= 7u;
    } else if (((((uintptr_t)d | (uintptr_t)s) & 3u) == 0u) && (n >= 4u)) {
        uint32_t *d32 = (uint32_t *)(void *)d;
        const uint32_t *s32 = (const uint32_t *)(const void *)s;
        uint32_t nw = n >> 2;
        while (nw-- != 0u) *d32++ = *s32++;
        d = (uint8_t *)d32;
        s = (const uint8_t *)s32;
        n &= 3u;
    }
    while (n-- != 0u) *d++ = *s++;
}

static inline void npd_put16(uint8_t *p, uint16_t v)
{
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8);
}

static inline void npd_put32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8);
    p[2] = (uint8_t)(v >> 16);
    p[3] = (uint8_t)(v >> 24);
}

static inline void npd_put64(uint8_t *p, uint64_t v)
{
    npd_put32(p, (uint32_t)v);
    npd_put32(p + 4u, (uint32_t)(v >> 32));
}

#if Z8P_NPD_CARD_LOG_ENABLED
/* Standard IEEE CRC32 table (byte-at-a-time) so the CPU1 snapshot + CRC
 * critical section stays well below 0.5 ms while CPU0 ring appends pause. */
static const uint32_t npd_crc_tab[256] = {
    0x00000000u, 0x77073096u, 0xEE0E612Cu, 0x990951BAu, 0x076DC419u, 0x706AF48Fu, 0xE963A535u, 0x9E6495A3u,
    0x0EDB8832u, 0x79DCB8A4u, 0xE0D5E91Eu, 0x97D2D988u, 0x09B64C2Bu, 0x7EB17CBDu, 0xE7B82D07u, 0x90BF1D91u,
    0x1DB71064u, 0x6AB020F2u, 0xF3B97148u, 0x84BE41DEu, 0x1ADAD47Du, 0x6DDDE4EBu, 0xF4D4B551u, 0x83D385C7u,
    0x136C9856u, 0x646BA8C0u, 0xFD62F97Au, 0x8A65C9ECu, 0x14015C4Fu, 0x63066CD9u, 0xFA0F3D63u, 0x8D080DF5u,
    0x3B6E20C8u, 0x4C69105Eu, 0xD56041E4u, 0xA2677172u, 0x3C03E4D1u, 0x4B04D447u, 0xD20D85FDu, 0xA50AB56Bu,
    0x35B5A8FAu, 0x42B2986Cu, 0xDBBBC9D6u, 0xACBCF940u, 0x32D86CE3u, 0x45DF5C75u, 0xDCD60DCFu, 0xABD13D59u,
    0x26D930ACu, 0x51DE003Au, 0xC8D75180u, 0xBFD06116u, 0x21B4F4B5u, 0x56B3C423u, 0xCFBA9599u, 0xB8BDA50Fu,
    0x2802B89Eu, 0x5F058808u, 0xC60CD9B2u, 0xB10BE924u, 0x2F6F7C87u, 0x58684C11u, 0xC1611DABu, 0xB6662D3Du,
    0x76DC4190u, 0x01DB7106u, 0x98D220BCu, 0xEFD5102Au, 0x71B18589u, 0x06B6B51Fu, 0x9FBFE4A5u, 0xE8B8D433u,
    0x7807C9A2u, 0x0F00F934u, 0x9609A88Eu, 0xE10E9818u, 0x7F6A0DBBu, 0x086D3D2Du, 0x91646C97u, 0xE6635C01u,
    0x6B6B51F4u, 0x1C6C6162u, 0x856530D8u, 0xF262004Eu, 0x6C0695EDu, 0x1B01A57Bu, 0x8208F4C1u, 0xF50FC457u,
    0x65B0D9C6u, 0x12B7E950u, 0x8BBEB8EAu, 0xFCB9887Cu, 0x62DD1DDFu, 0x15DA2D49u, 0x8CD37CF3u, 0xFBD44C65u,
    0x4DB26158u, 0x3AB551CEu, 0xA3BC0074u, 0xD4BB30E2u, 0x4ADFA541u, 0x3DD895D7u, 0xA4D1C46Du, 0xD3D6F4FBu,
    0x4369E96Au, 0x346ED9FCu, 0xAD678846u, 0xDA60B8D0u, 0x44042D73u, 0x33031DE5u, 0xAA0A4C5Fu, 0xDD0D7CC9u,
    0x5005713Cu, 0x270241AAu, 0xBE0B1010u, 0xC90C2086u, 0x5768B525u, 0x206F85B3u, 0xB966D409u, 0xCE61E49Fu,
    0x5EDEF90Eu, 0x29D9C998u, 0xB0D09822u, 0xC7D7A8B4u, 0x59B33D17u, 0x2EB40D81u, 0xB7BD5C3Bu, 0xC0BA6CADu,
    0xEDB88320u, 0x9ABFB3B6u, 0x03B6E20Cu, 0x74B1D29Au, 0xEAD54739u, 0x9DD277AFu, 0x04DB2615u, 0x73DC1683u,
    0xE3630B12u, 0x94643B84u, 0x0D6D6A3Eu, 0x7A6A5AA8u, 0xE40ECF0Bu, 0x9309FF9Du, 0x0A00AE27u, 0x7D079EB1u,
    0xF00F9344u, 0x8708A3D2u, 0x1E01F268u, 0x6906C2FEu, 0xF762575Du, 0x806567CBu, 0x196C3671u, 0x6E6B06E7u,
    0xFED41B76u, 0x89D32BE0u, 0x10DA7A5Au, 0x67DD4ACCu, 0xF9B9DF6Fu, 0x8EBEEFF9u, 0x17B7BE43u, 0x60B08ED5u,
    0xD6D6A3E8u, 0xA1D1937Eu, 0x38D8C2C4u, 0x4FDFF252u, 0xD1BB67F1u, 0xA6BC5767u, 0x3FB506DDu, 0x48B2364Bu,
    0xD80D2BDAu, 0xAF0A1B4Cu, 0x36034AF6u, 0x41047A60u, 0xDF60EFC3u, 0xA867DF55u, 0x316E8EEFu, 0x4669BE79u,
    0xCB61B38Cu, 0xBC66831Au, 0x256FD2A0u, 0x5268E236u, 0xCC0C7795u, 0xBB0B4703u, 0x220216B9u, 0x5505262Fu,
    0xC5BA3BBEu, 0xB2BD0B28u, 0x2BB45A92u, 0x5CB36A04u, 0xC2D7FFA7u, 0xB5D0CF31u, 0x2CD99E8Bu, 0x5BDEAE1Du,
    0x9B64C2B0u, 0xEC63F226u, 0x756AA39Cu, 0x026D930Au, 0x9C0906A9u, 0xEB0E363Fu, 0x72076785u, 0x05005713u,
    0x95BF4A82u, 0xE2B87A14u, 0x7BB12BAEu, 0x0CB61B38u, 0x92D28E9Bu, 0xE5D5BE0Du, 0x7CDCEFB7u, 0x0BDBDF21u,
    0x86D3D2D4u, 0xF1D4E242u, 0x68DDB3F8u, 0x1FDA836Eu, 0x81BE16CDu, 0xF6B9265Bu, 0x6FB077E1u, 0x18B74777u,
    0x88085AE6u, 0xFF0F6A70u, 0x66063BCAu, 0x11010B5Cu, 0x8F659EFFu, 0xF862AE69u, 0x616BFFD3u, 0x166CCF45u,
    0xA00AE278u, 0xD70DD2EEu, 0x4E048354u, 0x3903B3C2u, 0xA7672661u, 0xD06016F7u, 0x4969474Du, 0x3E6E77DBu,
    0xAED16A4Au, 0xD9D65ADCu, 0x40DF0B66u, 0x37D83BF0u, 0xA9BCAE53u, 0xDEBB9EC5u, 0x47B2CF7Fu, 0x30B5FFE9u,
    0xBDBDF21Cu, 0xCABAC28Au, 0x53B39330u, 0x24B4A3A6u, 0xBAD03605u, 0xCDD70693u, 0x54DE5729u, 0x23D967BFu,
    0xB3667A2Eu, 0xC4614AB8u, 0x5D681B02u, 0x2A6F2B94u, 0xB40BBE37u, 0xC30C8EA1u, 0x5A05DF1Bu, 0x2D02EF8Du,
};

static uint32_t npd_crc32(const uint8_t *p, uint32_t n)
{
    uint32_t c = 0xFFFFFFFFu;
    uint32_t i;
    for (i = 0u; i < n; i++) {
        c = (c >> 8) ^ npd_crc_tab[(c ^ (uint32_t)p[i]) & 0xFFu];
    }
    return ~c;
}
#endif /* Z8P_NPD_CARD_LOG_ENABLED */

/* ------------------------------------------------------------------ */
/* DDR aperture + safe loaders (byte-wise, LE)                        */
/* ------------------------------------------------------------------ */
#define NPD_RAM_LOW_LO    0x40000000ull
#define NPD_RAM_LOW_HI    0x80000000ull
#define NPD_RAM_PRI_LO    0x840000000ull
#define NPD_RAM_PRI_HI    0xB00000000ull
#define NPD_RAM_CACHE_LO  0xC40000000ull
#define NPD_RAM_CACHE_HI  0xF00000000ull

__attribute__((noinline))
static int npd_ram_ok_m(uint64_t p, uint32_t n, uint64_t mask)
{
    uint64_t hi;

    if ((p & mask) != 0ull) return 0;
    if (p >= NPD_RAM_LOW_LO && p < NPD_RAM_LOW_HI) {
        hi = NPD_RAM_LOW_HI;
    } else if (p >= NPD_RAM_PRI_LO && p < NPD_RAM_PRI_HI) {
        hi = NPD_RAM_PRI_HI;
    } else if (p >= NPD_RAM_CACHE_LO && p < NPD_RAM_CACHE_HI) {
        hi = NPD_RAM_CACHE_HI;
    } else {
        return 0;
    }
    return (uint64_t)n <= (hi - p);
}

static int npd_ram_ok(uint64_t p, uint32_t n)
{
    return npd_ram_ok_m(p, n, 3ull);
}

static int npd_ram_ok2(uint64_t p, uint32_t n)
{
    return npd_ram_ok_m(p, n, 1ull);
}

__attribute__((noinline, optimize("no-tree-loop-distribute-patterns")))
static int npd_cp_m(uint8_t *d, uint64_t va, uint32_t n, uint64_t mask)
{
    const uint8_t *s;
    uint32_t i;

    if (npd_ram_ok_m(va, n, mask) == 0) return 0;
    if (n == 0u) return 1;
#ifdef Z8_PROBE_HOST_TEST
    s = z8p_test_np2k_map(va);
    if (s == 0) return 0;
    if (n > 1u && z8p_test_np2k_map(va + (uint64_t)n - 1ull) == 0) return 0;
#else
    s = (const uint8_t *)(uintptr_t)va;
#endif
    if (((((uintptr_t)d | (uintptr_t)s) & 7u) == 0u) && (n >= 8u)) {
        uint64_t *d64 = (uint64_t *)(void *)d;
        const uint64_t *s64 = (const uint64_t *)(const void *)s;
        uint32_t nw = n >> 3;
        for (i = 0u; i < nw; i++) d64[i] = s64[i];
        d = (uint8_t *)(d64 + nw);
        s = (const uint8_t *)(s64 + nw);
        n &= 7u;
    } else if (((((uintptr_t)d | (uintptr_t)s) & 3u) == 0u) && (n >= 4u)) {
        uint32_t *d32 = (uint32_t *)(void *)d;
        const uint32_t *s32 = (const uint32_t *)(const void *)s;
        uint32_t nw = n >> 2;
        for (i = 0u; i < nw; i++) d32[i] = s32[i];
        d = (uint8_t *)(d32 + nw);
        s = (const uint8_t *)(s32 + nw);
        n &= 3u;
    }
    for (i = 0u; i < n; i++) d[i] = s[i];
    return 1;
}

static int npd_cp(uint8_t *d, uint64_t va, uint32_t n)
{
    return npd_cp_m(d, va, n, 3ull);
}

static int npd_ld64(uint64_t va, uint64_t *out)
{
    uint8_t b[8];
    if (npd_cp_m(b, va, 8u, 7ull) == 0) return 0;
    *out = (uint64_t)b[0] | ((uint64_t)b[1] << 8) |
           ((uint64_t)b[2] << 16) | ((uint64_t)b[3] << 24) |
           ((uint64_t)b[4] << 32) | ((uint64_t)b[5] << 40) |
           ((uint64_t)b[6] << 48) | ((uint64_t)b[7] << 56);
    return 1;
}

static int npd_ld16(uint64_t va, uint16_t *out)
{
    uint8_t b[2];
    if (npd_ram_ok2(va, 2u) == 0) return 0;
    if (npd_cp_m(b, va, 2u, 1ull) == 0) return 0;
    *out = (uint16_t)((uint16_t)b[0] | ((uint16_t)b[1] << 8));
    return 1;
}

static int npd_ld32(uint64_t va, uint32_t *out)
{
    uint8_t b[4];
    if (npd_cp(b, va, 4u) == 0) return 0;
    *out = (uint32_t)b[0] | ((uint32_t)b[1] << 8) |
           ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
    return 1;
}

__attribute__((noinline))
static int npd_st_m(uint64_t va, const uint8_t *src, uint32_t n, uint64_t mask)
{
    volatile uint8_t *d;
    uint32_t i;

    if (npd_ram_ok_m(va, n, mask) == 0) return 0;
    if (n == 0u) return 1;
#ifdef Z8_PROBE_HOST_TEST
    {
        const uint8_t *p0 = z8p_test_np2k_map(va);
        if (p0 == 0) return 0;
        if (n > 1u && z8p_test_np2k_map(va + (uint64_t)n - 1ull) == 0) return 0;
        d = (volatile uint8_t *)(uintptr_t)p0;
    }
#else
    d = (volatile uint8_t *)(uintptr_t)va;
#endif
    for (i = 0u; i < n; i++) d[i] = src[i];
    return 1;
}

static int npd_st16(uint64_t va, uint16_t v)
{
    uint8_t b[2];
    b[0] = (uint8_t)v;
    b[1] = (uint8_t)(v >> 8);
    return npd_st_m(va, b, 2u, 1ull);
}

static int npd_st32(uint64_t va, uint32_t v)
{
    uint8_t b[4];
    b[0] = (uint8_t)v;
    b[1] = (uint8_t)(v >> 8);
    b[2] = (uint8_t)(v >> 16);
    b[3] = (uint8_t)(v >> 24);
    return npd_st_m(va, b, 4u, 3ull);
}

/* ------------------------------------------------------------------ */
/* Context header + 4x4 window selection (identical to C 4.84)        */
/* ------------------------------------------------------------------ */
typedef struct npd_ctx_info {
    uint16_t count;
    uint16_t row_off;
    uint32_t roi_flag;
    int16_t  roi[4];
    uint32_t K_lens;
    int32_t  g_off70;
    uint16_t scale_0c;
    uint16_t mode6_shift;
    uint16_t w2_4e;
} npd_ctx_info_t;

static int npd_ctx_read(uint64_t ctx, npd_ctx_info_t *ci)
{
    uint16_t u16v;
    uint32_t u32v;
    uint64_t roiva;
    uint32_t i;

    if (npd_ram_ok(ctx, Z8P_NPD_CTX_SPAN) == 0) return 0;
    if (npd_ld16(ctx + Z8P_NPD_CTX_COUNT, &u16v) == 0) return 0;
    if (u16v == 0u || u16v > 493u) return 0;
    ci->count = u16v;
    if (npd_ld16(ctx + Z8P_NPD_CTX_ROW_OFF, &ci->row_off) == 0) return 0;
    if (npd_ld32(ctx + Z8P_NPD_CTX_ROI_FLAG, &ci->roi_flag) == 0) return 0;
    roiva = ctx + ((ci->roi_flag != 0u) ? Z8P_NPD_CTX_ROI1 : Z8P_NPD_CTX_ROI0);
    for (i = 0u; i < 4u; i++) {
        uint16_t rb;
        if (npd_ld16(roiva + 2ull * (uint64_t)i, &rb) == 0) return 0;
        ci->roi[i] = (int16_t)rb;
    }
    if (npd_ld32(ctx + Z8P_NPD_CTX_K_LENS, &u32v) == 0) return 0;
    ci->K_lens = u32v;
    if (npd_ld32(ctx + Z8P_NPD_CTX_G_OFF70, &u32v) == 0) return 0;
    ci->g_off70 = (int32_t)u32v;
    if (npd_ld16(ctx + Z8P_NPD_CTX_SCALE_0C, &ci->scale_0c) == 0) return 0;
    if (npd_ld16(ctx + Z8P_NPD_CTX_MODE6_SHIFT, &ci->mode6_shift) == 0)
        return 0;
    if (npd_ld16(ctx + Z8P_NPD_CTX_W2_4E, &ci->w2_4e) == 0) return 0;
    return 1;
}

static int npd_sel_has(const uint16_t *sel, uint32_t n, uint16_t k)
{
    uint32_t i;
    for (i = 0u; i < n; i++) {
        if (sel[i] == k) return 1;
    }
    return 0;
}

static int npd_select_windows(uint64_t ctx, const npd_ctx_info_t *ci,
                              uint16_t sel_k[16], uint16_t sel_g[16],
                              uint8_t sel_r[16], uint8_t sel_c[16],
                              uint32_t *out_n_win, uint32_t *out_n_valid)
{
    int32_t c_mid = ((int32_t)ci->roi[0] + (int32_t)ci->roi[2] - 1) >> 1;
    int32_t r_mid = ((int32_t)ci->roi[1] + (int32_t)ci->roi[3] - 1) >> 1;
    int32_t r_base = r_mid - 1;
    int32_t c_base = c_mid - 1;
    uint32_t n = 0u;
    uint32_t nmax;
    uint32_t nvalid = 0u;
    uint32_t i;

    if (r_base < 0) r_base = 0;
    else if (r_base > 13) r_base = 13;
    if (c_base < 0) c_base = 0;
    else if (c_base > 25) c_base = 25;

    for (i = 0u; i < 16u; i++) {
        int32_t c = c_base + (int32_t)npd_offs[i][1];
        int32_t r = r_base + (int32_t)npd_offs[i][0];
        uint32_t gr, gidx;
        uint16_t k, rc, rr;
        uint64_t rec;

        if (c < 0 || c > 28 || r < 0 || r > 16) continue;
        gr = (uint32_t)r + (uint32_t)ci->row_off;
        if (gr > 16u) continue;
        gidx = gr * 29u + (uint32_t)c;
        if (gidx >= 493u) continue;
        if (npd_ld16(ctx + Z8P_NPD_CTX_GRID_C + 2ull * (uint64_t)gidx,
                     &k) == 0) return 0;
        if ((uint32_t)k >= (uint32_t)ci->count) continue;
        if (npd_sel_has(sel_k, n, k) != 0) continue;
        rec = ctx + Z8P_NPD_CTX_REC_BASE +
              (uint64_t)k * Z8P_NPD_REC_STRIDE;
        if (npd_ld16(rec, &rc) == 0 || npd_ld16(rec + 2ull, &rr) == 0)
            return 0;
        if (rc != (uint16_t)c || rr != (uint16_t)r) continue;
        sel_k[n] = k;
        sel_g[n] = (uint16_t)gidx;
        sel_r[n] = (uint8_t)gr;
        sel_c[n] = (uint8_t)c;
        n++;
    }

    nmax = (ci->count < Z8P_NPD_WINDOWS) ? (uint32_t)ci->count
                                         : Z8P_NPD_WINDOWS;
    while (n < nmax) {
        uint32_t best_dist = 0xFFFFFFFFu;
        uint16_t best_k = 0u, best_g = 0u;
        uint8_t best_r = 0u, best_c = 0u;
        int found = 0;
        uint32_t kk;

        for (kk = 0u; kk < (uint32_t)ci->count; kk++) {
            uint64_t rec;
            uint16_t rc, rr;
            uint32_t gr, gidx;
            int32_t dc, dr;
            uint32_t dist;

            if (npd_sel_has(sel_k, n, (uint16_t)kk) != 0) continue;
            rec = ctx + Z8P_NPD_CTX_REC_BASE +
                  (uint64_t)kk * Z8P_NPD_REC_STRIDE;
            if (npd_ld16(rec, &rc) == 0 || npd_ld16(rec + 2ull, &rr) == 0)
                return 0;
            if (rc > 28u) continue;
            gr = (uint32_t)rr + (uint32_t)ci->row_off;
            if (gr > 16u) continue;
            gidx = gr * 29u + (uint32_t)rc;
            if (gidx >= 493u) continue;
            dc = (int32_t)rc - c_mid;
            if (dc < 0) dc = -dc;
            dr = (int32_t)rr - r_mid;
            if (dr < 0) dr = -dr;
            dist = (uint32_t)(dc + dr);
            if (found == 0 || dist < best_dist) {
                found = 1;
                best_dist = dist;
                best_k = (uint16_t)kk;
                best_g = (uint16_t)gidx;
                best_r = (uint8_t)gr;
                best_c = (uint8_t)rc;
            }
        }
        if (found == 0) break;
        sel_k[n] = best_k;
        sel_g[n] = best_g;
        sel_r[n] = best_r;
        sel_c[n] = best_c;
        n++;
    }

    for (i = 0u; i < n; i++) {
        uint32_t sd;
        uint64_t rec = ctx + Z8P_NPD_CTX_REC_BASE +
                       (uint64_t)sel_k[i] * Z8P_NPD_REC_STRIDE;
        if (npd_ld32(rec + 0x18ull, &sd) == 0) return 0;
        if ((uint8_t)sd < 3u) nvalid++;
    }
    *out_n_win = n;
    *out_n_valid = nvalid;
    return 1;
}

/* ------------------------------------------------------------------ */
/* Exact Nikon conversion + small integer helpers                     */
/* ------------------------------------------------------------------ */
static inline int64_t npd_floor_shr(int64_t v, unsigned s)
{
    if (s == 0u) return v;
    if (v >= 0) return v >> s;
    return -(((-v) + (((int64_t)1 << s) - 1)) >> s);
}

/* 24 MHz generic counter -> integral microseconds, division-free using the
 * exact reciprocal multiply (M = ceil(2^64/24)); GCC emits UMULH, no
 * udiv/sdiv in this object.  Exact for all practical CNTVCT spans; huge
 * values clamp to UINT32_MAX microseconds. */
static inline uint32_t npd_ticks_to_us(uint64_t ticks)
{
    uint64_t us;
    if (ticks > (1ull << 50)) return 0xFFFFFFFFu;
    us = (uint64_t)(((__uint128_t)ticks * 0x0AAAAAAAAAAAAAABull) >> 64);
    if (us > 0xFFFFFFFFull) us = 0xFFFFFFFFull;
    return (uint32_t)us;
}

static uint64_t npd_ms_ticks(uint64_t f, uint32_t ms)
{
    uint64_t per_s;

    if (f == 0ull || f > 0xFFFFFFFFull) f = 24000000ull;
    per_s = (f * 4294967ull + 2147483648ull) >> 32;
    return per_s * (uint64_t)ms;
}

/* Exact Phase-1 0x40DF9538 raw_defocus conversion for modes 0/2/4/6.
 * Mode 0 (all-red-box fallback) uses dual-channel K_LR with mode 2 math. */
static int32_t npd_nikon_raw_c0(uint32_t mode, int32_t disp_q8,
                                uint32_t K_lens, uint32_t K_ch,
                                uint32_t scale_0c, uint32_t mode6_shift,
                                int32_t offset_10, int *ok)
{
    uint32_t K_eff;
    int64_t x12, num, a, w24;

    if (mode != 0u && mode != 2u && mode != 4u && mode != 6u) {
        *ok = 0;
        return 0;
    }
    if (K_lens == 0u || K_ch == 0u || scale_0c == 0u) {
        *ok = 0;
        return 0;
    }
    K_eff = (uint32_t)(((uint64_t)K_lens * (uint32_t)K_ch) >> 8);
    if (K_eff == 0u) {
        *ok = 0;
        return 0;
    }
    if (mode != 6u) {
        x12 = (int64_t)disp_q8 * (int64_t)scale_0c + (int64_t)offset_10;
    } else {
        x12 = (int64_t)disp_q8 * (int64_t)scale_0c *
              (int64_t)(4u * mode6_shift + 4u) + (int64_t)offset_10;
    }
    num = -(x12 * (int64_t)K_eff);
    a = (num < 0) ? (num + 255) : num;
    w24 = npd_floor_shr(a, 8u);
    *ok = 1;
    return (int32_t)(uint32_t)w24;
}

/* Aperture-checked read of Nikon 0xA037D2FD0 linearization constant c_lin
 * matching 0x40DF9948..0x40DF9A14.  Returns 0 if table is unmapped/zero. */
static int32_t npd_read_c_lin(uint32_t mode, uint32_t scale_0c)
{
    uint32_t raw9 = 0u, c_lin = 0u;
    uint16_t lim10 = 0u, lim8 = 0u;
    uint32_t abs9, off;

    if (npd_ld32(Z8P_NPD_LIN_TBL_VA + 0x004ull, &raw9) == 0 ||
        npd_ld16(Z8P_NPD_LIN_TBL_VA + 0x402ull, &lim10) == 0 ||
        npd_ld16(Z8P_NPD_LIN_TBL_VA + 0x404ull, &lim8) == 0) {
        return 0;
    }
    abs9 = ((int32_t)raw9 < 0) ? (uint32_t)(-(int64_t)(int32_t)raw9) : raw9;
    if (mode == 6u) {
        if (abs9 <= (uint32_t)lim10) off = 0x5E4u;
        else if (abs9 <= (uint32_t)lim8) off = 0x5E8u;
        else off = 0x5ECu;
    } else if ((scale_0c & 0xFFFFu) == 3u) {
        if (abs9 <= (uint32_t)lim10) off = 0x6A8u;
        else if (abs9 <= (uint32_t)lim8) off = 0x6ACu;
        else off = 0x6B0u;
    } else {
        if (abs9 <= (uint32_t)lim10) off = 0x5D8u;
        else if (abs9 <= (uint32_t)lim8) off = 0x5DCu;
        else off = 0x5E0u;
    }
    if (npd_ld32(Z8P_NPD_LIN_TBL_VA + (uint64_t)off, &c_lin) == 0) return 0;
    return (int32_t)c_lin;
}

static int32_t npd_clamp_s32(int64_t v)
{
    if (v > 2147483647ll) return 2147483647;
    if (v < -2147483648ll) return (int32_t)(-2147483647 - 1);
    return (int32_t)v;
}

#if Z8P_NPD_CARD_LOG_ENABLED
static int16_t npd_q8_to_q4(int32_t v)
{
    int64_t q;
    if (v >= 0) q = (int64_t)v >> 4;
    else q = -(((-(int64_t)v) + 15ll) >> 4);
    if (q > 32767ll) q = 32767ll;
    if (q < -32768ll) q = -32768ll;
    return (int16_t)q;
}
#endif

static int npd_sign_match(int32_t a, int32_t b)
{
    if (a == 0 && b == 0) return 1;
    if (a > 0 && b > 0) return 1;
    if (a < 0 && b < 0) return 1;
    return 0;
}

static int32_t npd_median(int32_t *a, uint32_t n)
{
    uint32_t i, j;
    if (n == 0u) return 0;
    for (i = 1u; i < n; i++) {
        int32_t key = a[i];
        j = i;
        while (j > 0u && a[j - 1u] > key) {
            a[j] = a[j - 1u];
            j--;
        }
        a[j] = key;
    }
    return a[n >> 1]; /* upper median for even counts */
}

static uint32_t npd_infer_hist_bin(uint32_t us)
{
    if (us < 100u) return 0u;
    if (us < 200u) return 1u;
    if (us < 300u) return 2u;
    if (us < 400u) return 3u;
    if (us < 500u) return 4u;
    if (us < 600u) return 5u;
    if (us < 700u) return 6u;
    if (us < 800u) return 7u;
    if (us < 900u) return 8u;
    if (us < 1000u) return 9u;
    if (us < 1100u) return 10u;
    if (us < 1200u) return 11u;
    if (us < 1300u) return 12u;
    if (us < 1400u) return 13u;
    if (us < 1500u) return 14u;
    return 15u;
}

static uint32_t npd_af_hist_bin(uint32_t us)
{
    if (us < 4000u) return 0u;
    if (us < 6000u) return 1u;
    if (us < 9000u) return 2u;
    if (us < 12000u) return 3u;
    if (us < 18000u) return 4u;
    if (us < 25000u) return 5u;
    if (us < 35000u) return 6u;
    if (us < 50000u) return 7u;
    return 8u;
}

static uint32_t npd_mode_class(uint32_t sm)
{
    if (sm < 0x208u) return Z8P_NPD_H_MODE_IDLE;
    if (sm <= 0x20Cu) return Z8P_NPD_H_MODE_HALF;
    return Z8P_NPD_H_MODE_H20;
}

/* ------------------------------------------------------------------ */
/* 05.10.00 Live multi-lens identification & profile routing          */
/* ------------------------------------------------------------------ */
static uint8_t npd_ascii_lower(uint8_t c)
{
    if (c >= (uint8_t)'A' && c <= (uint8_t)'Z') return (uint8_t)(c + 32u);
    return c;
}

static int npd_str_has_ci(const uint8_t *hay, uint32_t hay_max,
                          const char *needle)
{
    uint32_t i, j;
    if (needle[0] == '\0') return 0;
    for (i = 0u; i < hay_max && hay[i] != 0u; i++) {
        for (j = 0u; needle[j] != '\0'; j++) {
            if (i + j >= hay_max || hay[i + j] == 0u) return 0;
            if (npd_ascii_lower(hay[i + j]) !=
                npd_ascii_lower((uint8_t)needle[j])) break;
        }
        if (needle[j] == '\0') return 1;
    }
    return 0;
}

static void npd_sanitize_ascii(uint8_t *buf, uint32_t cap)
{
    uint32_t i;
    int nul_seen = 0;
    if (cap == 0u) return;
    for (i = 0u; i < cap - 1u; i++) {
        if (nul_seen != 0 || buf[i] == 0u) {
            nul_seen = 1;
            buf[i] = 0u;
        } else if (buf[i] < 0x20u || buf[i] > 0x7Eu) {
            nul_seen = 1;
            buf[i] = 0u;
        }
    }
    buf[cap - 1u] = 0u;
}

/* 1 only if the model string itself names a fast aperture / fast line. */
static int npd_model_is_fast_prime(const uint8_t *m)
{
    return npd_str_has_ci(m, 48u, "f/1.2") != 0 ||
           npd_str_has_ci(m, 48u, "f/1.4") != 0 ||
           npd_str_has_ci(m, 48u, "f/1.7") != 0 ||
           npd_str_has_ci(m, 48u, "f/1.8") != 0 ||
           npd_str_has_ci(m, 48u, "/1.2") != 0 ||
           npd_str_has_ci(m, 48u, "/1.4") != 0 ||
           npd_str_has_ci(m, 48u, "/1.7") != 0 ||
           npd_str_has_ci(m, 48u, "/1.8") != 0 ||
           npd_str_has_ci(m, 48u, "1.2 ") != 0 ||
           npd_str_has_ci(m, 48u, "1.4 ") != 0 ||
           npd_str_has_ci(m, 48u, "1.8 ") != 0 ||
           npd_str_has_ci(m, 48u, "f1.2") != 0 ||
           npd_str_has_ci(m, 48u, "f1.4") != 0 ||
           npd_str_has_ci(m, 48u, "f1.7") != 0 ||
           npd_str_has_ci(m, 48u, "f1.8") != 0 ||
           npd_str_has_ci(m, 48u, " lab") != 0 ||
           npd_str_has_ci(m, 48u, "vcm") != 0;
}

/* 1 if the model names a focal range: "NN-N..." or "N-N[.N]mm".  Aperture
 * ranges such as f/2-2.8 or f/4.5-6.3 match neither form. */
static int npd_model_is_zoom(const uint8_t *m, uint32_t cap)
{
    uint32_t i, j;
    for (i = 1u; i + 1u < cap && m[i] != 0u; i++) {
        if (m[i] != '-' || m[i - 1u] < '0' || m[i - 1u] > '9' ||
            m[i + 1u] < '0' || m[i + 1u] > '9') continue;
        if (i >= 2u && m[i - 2u] >= '0' && m[i - 2u] <= '9') return 1;
        for (j = i + 1u; j < cap && ((m[j] >= '0' && m[j] <= '9') ||
                                     m[j] == '.'); j++) {
        }
        if (j + 1u < cap && npd_ascii_lower(m[j]) == 'm' &&
            npd_ascii_lower(m[j + 1u]) == 'm') return 1;
    }
    return 0;
}

/* LensModel/LensMake from the committed Z-mount handshake bank.  Valid from
 * lens attach, so no exposure is needed and a lens swap updates it. */
static void npd_read_zmount_name(npd_lens_obs_t *obs)
{
    uint32_t gen = 0u, idx = 0u;
    uint64_t bank, model_va, make_va;

    if (npd_ld32(Z8P_NPD_ZMOUNT_GEN_VA, &gen) == 0 ||
        npd_ld32(Z8P_NPD_ZMOUNT_IDX_VA, &idx) == 0) return;
    idx &= 1u;
    if (gen == 2u) {
        bank = Z8P_NPD_ZMOUNT_BANK_BASE_VA +
               (uint64_t)idx * Z8P_NPD_ZMOUNT_GEN2_STRIDE;
        model_va = bank + Z8P_NPD_ZMOUNT_GEN2_MODEL;
        make_va = bank + Z8P_NPD_ZMOUNT_GEN2_MAKE;
    } else if (gen == 1u) {
        bank = Z8P_NPD_ZMOUNT_BANK_BASE_VA +
               (uint64_t)idx * Z8P_NPD_ZMOUNT_GEN1_STRIDE;
        model_va = bank + Z8P_NPD_ZMOUNT_GEN1_MODEL;
        make_va = bank + Z8P_NPD_ZMOUNT_GEN1_MAKE;
    } else {
        return;
    }
    if (npd_cp_m(obs->make, make_va, 5u, 0ull) != 0) {
        npd_sanitize_ascii(obs->make, 8u);
        if (obs->make[0] != 0u)
            obs->detect_flags |= Z8P_NPD_LDET_EXIF_MAKE |
                                 Z8P_NPD_LDET_ZMOUNT_STR;
    }
    if (npd_cp_m(obs->model, model_va, 47u, 0ull) != 0) {
        npd_sanitize_ascii(obs->model, 48u);
        if (obs->model[0] != 0u)
            obs->detect_flags |= Z8P_NPD_LDET_EXIF_MODEL |
                                 Z8P_NPD_LDET_ZMOUNT_STR;
    }
}

/* Read live Z-mount (EXIF fallback) LensMake/LensModel + AF aperture F_Q8 +
 * Z-mount lens root (strictly aperture-checked). */
static void npd_detect_lens(npd_lens_obs_t *obs)
{
    uint64_t p_x10 = 0ull, p_x9 = 0ull, p_root = 0ull;
    uint32_t pid = Z8P_NPD_LENS_PROF_NIKKOR;
    int is_fast_fnum;
    int is_nikkor = 0;

    npd_memzero(obs, (uint32_t)sizeof(*obs));

    npd_read_zmount_name(obs);

    /* EXIF scratch is only filled by a JPEG/NEF write: fallback only when the
     * live bank has no model (else a stale make could describe another lens). */
    if (obs->model[0] == 0u) {
        if (obs->make[0] == 0u &&
            npd_cp_m(obs->make, Z8P_NPD_EXIF_LENS_MAKE_VA, 6u, 0ull) != 0) {
            npd_sanitize_ascii(obs->make, 8u);
            if (obs->make[0] != 0u)
                obs->detect_flags |= Z8P_NPD_LDET_EXIF_MAKE;
        }
        if (npd_cp_m(obs->model, Z8P_NPD_EXIF_LENS_MODEL_VA, 47u, 0ull) != 0) {
            npd_sanitize_ascii(obs->model, 48u);
            if (obs->model[0] != 0u)
                obs->detect_flags |= Z8P_NPD_LDET_EXIF_MODEL;
        }
    }

    if (npd_ld64(Z8P_NPD_AF_LENS_INFO_VA + 0x28ull, &p_x10) != 0 &&
        p_x10 != 0ull) {
        uint32_t m2c = 0u;
        uint16_t p44 = 0u;
        if (npd_ld32(p_x10 + 0x2Cull, &m2c) != 0 &&
            npd_ld16(p_x10 + 0x44ull, &p44) != 0) {
            obs->mount_prop = (m2c & 0xFFFFu) | ((uint32_t)p44 << 16);
            obs->detect_flags |= Z8P_NPD_LDET_AF_X10;
        }
    }
    if (npd_ld64(Z8P_NPD_AF_LENS_INFO_VA + 0x30ull, &p_x9) != 0 &&
        p_x9 != 0ull) {
        uint16_t fq8 = 0u;
        uint16_t fq_open = 0u;
        if (npd_ld16(p_x9 + 0x02ull, &fq8) != 0) {
            obs->f_num_q8 = (uint32_t)fq8;
            obs->detect_flags |= Z8P_NPD_LDET_AF_FNUM;
        }
        /* Full-open aperture (unaffected by stop-down).  The range rejects
         * the 0x80 (invalid) and 0x100 (f/1.00) sentinels. */
        if (npd_ld16(p_x9 + 0x04ull, &fq_open) != 0 &&
            fq_open >= 0x120u && fq_open <= 0x1000u) {
            obs->f_open_q8 = (uint32_t)fq_open;
            obs->detect_flags |= Z8P_NPD_LDET_OPEN_FNUM;
        }
    }
    if (npd_ld64(Z8P_NPD_AF_LENS_ROOT_VA, &p_root) != 0 && p_root != 0ull) {
        uint32_t w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
        if (npd_ld32(p_root + 0x00ull, &w0) != 0 &&
            npd_ld32(p_root + 0x04ull, &w1) != 0 &&
            npd_ld32(p_root + 0x08ull, &w2) != 0 &&
            npd_ld32(p_root + 0x0Cull, &w3) != 0) {
            obs->root_sig[0] = w0;
            obs->root_sig[1] = w1;
            obs->root_sig[2] = w2;
            obs->root_sig[3] = w3;
            obs->detect_flags |= Z8P_NPD_LDET_Z_ROOT;
        }
    }

    is_nikkor = (npd_str_has_ci(obs->model, 48u, "nikkor") != 0 ||
                 npd_str_has_ci(obs->make, 8u, "nikon") != 0 ||
                 npd_str_has_ci(obs->model, 48u, "nikon") != 0) ? 1 : 0;
    /* Either aperture may qualify; f_open never overrides a fast f_num. */
    is_fast_fnum =
        ((obs->f_num_q8 >= 0x120u && obs->f_num_q8 <= 0x210u) ||
         (obs->f_open_q8 >= 0x120u && obs->f_open_q8 <= 0x210u));

    if (obs->model[0] != 0u) {
        if (is_nikkor != 0) {
            pid = Z8P_NPD_LENS_PROF_NIKKOR;
        } else if ((npd_str_has_ci(obs->model, 48u, "viltrox") != 0 &&
                    npd_str_has_ci(obs->model, 48u, "135") != 0) ||
                   npd_str_has_ci(obs->model, 48u, "135/1.8") != 0 ||
                   npd_str_has_ci(obs->model, 48u, "135mm f/1.8") != 0) {
            pid = Z8P_NPD_LENS_PROF_VILTROX_135;
        } else if (npd_model_is_fast_prime(obs->model) != 0 ||
                   (is_fast_fnum != 0 &&
                    npd_model_is_zoom(obs->model, 48u) == 0)) {
            pid = Z8P_NPD_LENS_PROF_3RDPARTY_FAST;
        }
    } else if (is_nikkor == 0 &&
               ((obs->f_num_q8 >= 0x160u && obs->f_num_q8 <= 0x210u) ||
                (obs->f_open_q8 >= 0x160u && obs->f_open_q8 <= 0x210u))) {
        /* No LensModel from either source: f/1.38..f/2.06 fallback. */
        pid = Z8P_NPD_LENS_PROF_3RDPARTY_FAST;
    }

    obs->profile_id = pid;
    obs->prof = &npd_lens_profiles[pid];
    obs->disp_bias_q8 = obs->prof->disp_bias_q8;
}

/* ------------------------------------------------------------------ */
/* Frame scoring                                                      */
/* ------------------------------------------------------------------ */
static void npd_score_frame(const z8_npd_workspace_t *ws, npd_probe_aux_t *aux,
                            const npd_ctx_info_t *ci,
                            const npd_lens_profile_t *prof, uint32_t n_win,
                            npd_fs_t *fs)
{
    const z8_npd_frame_out_t *out = &ws->out;
    uint8_t gate[16];
    uint32_t i, nv, nh;

    npd_memzero(fs, (uint32_t)sizeof(*fs));
    fs->n_win = n_win;
    z8_npd_compute_gate(ws->q7, gate);
    for (i = 0u; i < 16u; i++) aux->win[i].gate = gate[i];

    for (i = 0u; i < 16u; i++) {
        if (gate[i] != 0u) fs->n_gated_empty++;
    }

    /* Valid Nikon reference set: active window with D < 3 and disp != 0x3E700. */
    nv = 0u;
    for (i = 0u; i < n_win; i++) {
        if (aux->win[i].valid_disp != 0u) {
            aux->nvals[nv++] = aux->win[i].disp_q8;
        }
    }
    fs->n_valid_nikon = nv;
    if (nv > 0u) {
        fs->nikon_med = npd_median(aux->nvals, nv);
        fs->nikon_spread = npd_clamp_s32(
            (int64_t)aux->nvals[nv - 1u] - (int64_t)aux->nvals[0]);
    }

    /* High-confidence Neural window set: valid >= 128 && quality >= 128. */
    nh = 0u;
    for (i = 0u; i < n_win; i++) {
        if (aux->win[i].gate == 0u &&
            out->valid[i] >= 128u && out->quality[i] >= 128u) {
            aux->nnvals[nh++] = out->disp_fused_q8[i];
        }
    }
    fs->n_highconf_nn = nh;
    if (nh > 0u) {
        fs->nn_med = npd_median(aux->nnvals, nh);
        fs->nn_spread = npd_clamp_s32(
            (int64_t)aux->nnvals[nh - 1u] - (int64_t)aux->nnvals[0]);
    }

    /* Clean-window comparison vs Nikon. */
    for (i = 0u; i < n_win; i++) {
        npd_win_meta_t *wm = &aux->win[i];
        int64_t es, ef;
        int okraw;
        int32_t nn_raw = 0, nn_final;

        if (wm->valid_disp == 0u) continue;
        fs->clean_cnt++;
        es = (int64_t)out->disp_single_q8[i] - (int64_t)wm->disp_q8;
        if (es < 0) es = -es;
        ef = (int64_t)out->disp_fused_q8[i] - (int64_t)wm->disp_q8;
        if (ef < 0) ef = -ef;
        fs->single_err_sum += (uint64_t)es;
        fs->fused_err_sum += (uint64_t)ef;
        if (ef < 128) fs->fused_lt_0p5++;
        if (ef < 256) fs->fused_lt_1p0++;
        if (ef < 512) fs->fused_lt_2p0++;
        if (npd_sign_match(out->disp_single_q8[i], wm->disp_q8) != 0)
            fs->single_sign_ok++;
        if (npd_sign_match(out->disp_fused_q8[i], wm->disp_q8) != 0)
            fs->fused_sign_ok++;

        okraw = 0;
        if (wm->mode == 2u || wm->mode == 4u || wm->mode == 6u) {
            nn_raw = npd_nikon_raw_c0(wm->mode,
                                      out->disp_fused_q8[i],
                                      ci->K_lens,
                                      (wm->k_ch > 0) ? (uint32_t)wm->k_ch
                                                     : (uint32_t)wm->k_lr,
                                      ci->scale_0c, ci->mode6_shift,
                                      wm->offset_10, &okraw);
        }
        if (okraw != 0) {
            int64_t er = (int64_t)nn_raw - (int64_t)wm->raw_c0;
            if (er < 0) er = -er;
            fs->raw_c0_err_sum += (uint64_t)er;
            fs->raw_c0_cnt++;
            nn_final = (int32_t)((uint32_t)nn_raw +
                                 (uint32_t)wm->field_curv +
                                 (uint32_t)ci->g_off70);
            er = (int64_t)nn_final - (int64_t)wm->final_a;
            if (er < 0) er = -er;
            fs->final_err_sum += (uint64_t)er;
            fs->final_cnt++;
        }
    }

    /* Nikon-rejected D == 3 rescue accounting. */
    for (i = 0u; i < n_win; i++) {
        npd_win_meta_t *wm = &aux->win[i];
        int hc;
        if (wm->state_d != 3u) continue;
        fs->d3_total++;
        if (wm->gate != 0u) fs->d3_empty_gated++;
        else fs->d3_nonempty++;
        hc = (wm->gate == 0u && out->valid[i] >= 128u &&
              out->quality[i] >= 128u) ? 1 : 0;
        if (hc != 0) {
            fs->d3_nn_highconf++;
            if (nv > 0u) {
                int64_t d = (int64_t)out->disp_fused_q8[i] -
                            (int64_t)fs->nikon_med;
                if (d < 0) d = -d;
                fs->d3_nn_checked_with_ref++;
                if (d < 512) fs->d3_nn_agree_lt2px++;
            }
        }
    }

    /* Bimodal / branch-conflict frames. */
    if (nv >= 4u && fs->nikon_spread >= (4 * 256)) {
        fs->bimodal_frames = 1u;
        fs->bimodal_windows = n_win;
        fs->flags |= Z8P_NPD_FR_FLAG_BIMODAL;
        if (nh >= 2u && fs->nn_spread < fs->nikon_spread)
            fs->bimodal_nn_tighter_spread = 1u;
    }

    /* All-red-box frames (no valid Nikon window). */
    if (nv == 0u) {
        uint32_t nonempty = 0u, consistent = 0u;
        fs->redbox_frames = 1u;
        fs->flags |= Z8P_NPD_FR_FLAG_REDBOX;
        for (i = 0u; i < n_win; i++) {
            if (aux->win[i].gate == 0u) nonempty++;
        }
        if (nonempty >= 1u) fs->redbox_frames_nonempty = 1u;
        if (nh >= 4u) {
            for (i = 0u; i < n_win; i++) {
                npd_win_meta_t *wm = &aux->win[i];
                int64_t d;
                if (!(wm->gate == 0u && out->valid[i] >= 128u &&
                      out->quality[i] >= 128u)) continue;
                d = (int64_t)out->disp_fused_q8[i] - (int64_t)fs->nn_med;
                if (d < 0) d = -d;
                if (d <= 512) consistent++;
            }
            if (consistent >= 4u) {
                fs->redbox_frames_nn_rescued = 1u;
                fs->redbox_tier = 1u;
            }
        }
        /* 05.11.00 Tier C: depth-gradient 3-window high-conf cluster rescue
         * (>=3 wins v>=128, q>=128 within <=2.0 px of cluster anchor). */
        if (fs->redbox_frames_nn_rescued == 0u &&
            prof != 0 && prof->tierbc_enabled != 0u && nh >= 3u) {
            uint32_t best_cnt = 0u, j;
            int32_t best_anchor = 0;
            for (i = 0u; i < n_win; i++) {
                uint32_t cnt = 0u;
                int32_t d0;
                if (!(aux->win[i].gate == 0u && out->valid[i] >= 128u &&
                      out->quality[i] >= 128u)) continue;
                d0 = out->disp_fused_q8[i];
                for (j = 0u; j < n_win; j++) {
                    int64_t dd;
                    if (!(aux->win[j].gate == 0u && out->valid[j] >= 128u &&
                          out->quality[j] >= 128u)) continue;
                    dd = (int64_t)out->disp_fused_q8[j] - (int64_t)d0;
                    if (dd < 0) dd = -dd;
                    if (dd <= 512) cnt++;
                }
                if (cnt > best_cnt) {
                    best_cnt = cnt;
                    best_anchor = d0;
                }
            }
            if (best_cnt >= 3u) {
                uint32_t nc = 0u;
                for (i = 0u; i < n_win; i++) {
                    int64_t dd;
                    if (!(aux->win[i].gate == 0u && out->valid[i] >= 128u &&
                          out->quality[i] >= 128u)) continue;
                    dd = (int64_t)out->disp_fused_q8[i] - (int64_t)best_anchor;
                    if (dd < 0) dd = -dd;
                    if (dd <= 512) aux->nnvals[nc++] = out->disp_fused_q8[i];
                }
                if (nc >= 3u) {
                    fs->nn_med = npd_median(aux->nnvals, nc);
                    fs->nn_spread = npd_clamp_s32(
                        (int64_t)aux->nnvals[nc - 1u] - (int64_t)aux->nnvals[0]);
                    fs->redbox_frames_nn_rescued = 1u;
                    fs->active_tierbc_redbox_frames = 1u;
                    fs->redbox_tier = 3u;
                    fs->flags |= Z8P_NPD_FR_FLAG_TIERBC_REDBOX;
                }
            }
        }
        /* 05.12.00 Tier B: large-defocus soft-bokeh consensus rescue
         * (>=4 wins v>=88, q>=88 within <=2.0 px of cluster anchor, max q>=112). */
        if (fs->redbox_frames_nn_rescued == 0u &&
            prof != 0 && prof->tierbc_enabled != 0u) {
            uint32_t best_cnt = 0u, j;
            int32_t best_anchor = 0;
            uint8_t best_maxq = 0u;
            for (i = 0u; i < n_win; i++) {
                uint32_t cnt = 0u;
                uint8_t maxq = 0u;
                int32_t d0;
                if (!(aux->win[i].gate == 0u && out->valid[i] >= 88u &&
                      out->quality[i] >= 88u)) continue;
                d0 = out->disp_fused_q8[i];
                for (j = 0u; j < n_win; j++) {
                    int64_t dd;
                    if (!(aux->win[j].gate == 0u && out->valid[j] >= 88u &&
                          out->quality[j] >= 88u)) continue;
                    dd = (int64_t)out->disp_fused_q8[j] - (int64_t)d0;
                    if (dd < 0) dd = -dd;
                    if (dd <= 512) {
                        cnt++;
                        if (out->quality[j] > maxq) maxq = out->quality[j];
                    }
                }
                if (maxq >= 112u && (cnt > best_cnt ||
                    (cnt == best_cnt && maxq > best_maxq))) {
                    best_cnt = cnt;
                    best_anchor = d0;
                    best_maxq = maxq;
                }
            }
            if (best_cnt >= 4u && best_maxq >= 112u) {
                uint32_t nc = 0u;
                for (i = 0u; i < n_win; i++) {
                    int64_t dd;
                    if (!(aux->win[i].gate == 0u && out->valid[i] >= 88u &&
                          out->quality[i] >= 88u)) continue;
                    dd = (int64_t)out->disp_fused_q8[i] - (int64_t)best_anchor;
                    if (dd < 0) dd = -dd;
                    if (dd <= 512) aux->nnvals[nc++] = out->disp_fused_q8[i];
                }
                if (nc >= 4u) {
                    fs->nn_med = npd_median(aux->nnvals, nc);
                    fs->nn_spread = npd_clamp_s32(
                        (int64_t)aux->nnvals[nc - 1u] - (int64_t)aux->nnvals[0]);
                    fs->redbox_frames_nn_rescued = 1u;
                    fs->active_tierbc_redbox_frames = 1u;
                    fs->redbox_tier = 2u;
                    fs->flags |= Z8P_NPD_FR_FLAG_TIERBC_REDBOX;
                }
            }
        }
        /* 05.10.00 Tier D: Shallow-DOF sparse red-box rescue (fast f/1.8 primes):
         * when >=10/16 windows are empty-gated (shallow bokeh), rescue if
         * >=2 very high-confidence windows tightly agree within spread limit. */
        if (fs->redbox_frames_nn_rescued == 0u &&
            prof != 0 && prof->sparse_enabled != 0u &&
            fs->n_gated_empty >= (uint32_t)prof->sparse_min_gated) {
            uint32_t ns = 0u;
            for (i = 0u; i < n_win; i++) {
                npd_win_meta_t *wm = &aux->win[i];
                if (wm->gate == 0u && out->valid[i] >= 128u &&
                    out->quality[i] >= prof->sparse_min_q) {
                    aux->nnvals[ns++] = out->disp_fused_q8[i];
                }
            }
            if (ns >= (uint32_t)prof->sparse_min_wins) {
                int32_t sp_med = npd_median(aux->nnvals, ns);
                int32_t sp_spread = npd_clamp_s32(
                    (int64_t)aux->nnvals[ns - 1u] - (int64_t)aux->nnvals[0]);
                if (sp_spread <= prof->sparse_max_spread_q8) {
                    fs->nn_med = sp_med;
                    fs->nn_spread = sp_spread;
                    fs->redbox_frames_nn_rescued = 1u;
                    fs->active_sparse_redbox_frames = 1u;
                    fs->redbox_tier = 4u;
                    fs->flags |= Z8P_NPD_FR_FLAG_SPARSE_REDBOX;
                }
            }
        }
        /* 05.15.00 Spatial anti-bokeh consensus gate. */
        if (fs->redbox_frames_nn_rescued != 0u) {
            uint32_t tot = 0u, in_clust = 0u, opp = 0u, same = 0u;
            int32_t min_d = 0, max_d = 0, sgn = 0;
            int64_t full_spread;
            int veto = 0;
            for (i = 0u; i < n_win; i++) {
                const npd_win_meta_t *wm = &aux->win[i];
                int32_t d;
                int64_t dm;
                if (wm->gate != 0u || out->valid[i] < 88u ||
                    out->quality[i] < 88u) continue;
                d = out->disp_fused_q8[i];
                if (tot == 0u) { min_d = d; max_d = d; }
                if (d < min_d) min_d = d;
                if (d > max_d) max_d = d;
                tot++;
                dm = (int64_t)d - (int64_t)fs->nn_med;
                if (dm < 0) dm = -dm;
                if (dm <= 512) in_clust++;
                if (fs->nn_med > 64) {
                    if (d > 0) same++;
                    else if (d < -512) opp++;
                } else if (fs->nn_med < -64) {
                    if (d < 0) same++;
                    else if (d > 512) opp++;
                }
            }
            full_spread = (int64_t)max_d - (int64_t)min_d;
            if (fs->nn_med > 64) sgn = 1;
            else if (fs->nn_med < -64) sgn = -1;
            if (sgn == 0) {
                if (!(tot >= 2u && full_spread <= 1536)) veto = 1;
            } else {
                if (!(tot >= 2u && opp <= 1u && same * 4u >= tot * 3u &&
                      (in_clust * 2u >= tot || full_spread <= 3072)))
                    veto = 1;
            }
            if (veto != 0) {
                fs->redbox_frames_nn_rescued = 0u;
                fs->active_tierbc_redbox_frames = 0u;
                fs->active_sparse_redbox_frames = 0u;
                fs->redbox_tier = 0u;
                fs->flags &= ~(Z8P_NPD_FR_FLAG_TIERBC_REDBOX |
                               Z8P_NPD_FR_FLAG_SPARSE_REDBOX);
            }
        }
    }
}

/* 05.12.00 Clean 1.0x optical truth telemetry tracker.
 * Real-Z8 C 5.11 logs proved that modifying Hook #14 disparity per-frame via
 * BRAKE (0.75x) / LEAD (+0.25*delta) poisons Nikon's internal 0x40E0E530
 * predictive AF-C velocity estimator (stalling convergence -3.07 -> -0.03
 * px/frame).  Hook #14 now always feeds 100% undistorted 1.0x optical defocus
 * while preserving the NSH1 v4 header/ring ABI cleanly. */
static void npd_leadlag_compute(const z8p_npd_shadow_state_t *st,
                                const npd_lens_profile_t *prof,
                                uint64_t now, uint64_t f, npd_fs_t *fs)
{
    int32_t curr = 0;
    int have_curr = 0;

    (void)prof;

    fs->ll_scale16 = 16;
    fs->ll_lead_q8 = 0;
    fs->ll_valid = 0u;

    if (fs->n_valid_nikon > 0u && fs->n_highconf_nn > 0u) {
        curr = fs->nn_med;
        have_curr = 1;
    } else if (fs->n_valid_nikon == 0u && fs->redbox_frames_nn_rescued != 0u) {
        uint64_t dt_max = npd_ms_ticks(f, 80u);
        curr = fs->nn_med;
        have_curr = 1;
        if (st != 0 && st->ll_have_prev != 0u && now >= st->ll_prev_ts &&
            (now - st->ll_prev_ts) <= dt_max) {
            if ((st->ll_prev_med_q8 > 256 && curr < -256) ||
                (st->ll_prev_med_q8 < -256 && curr > 256)) {
                fs->redbox_frames_nn_rescued = 0u;
                fs->active_tierbc_redbox_frames = 0u;
                fs->active_sparse_redbox_frames = 0u;
                fs->redbox_tier = 0u;
                fs->flags &= ~(Z8P_NPD_FR_FLAG_TIERBC_REDBOX |
                               Z8P_NPD_FR_FLAG_SPARSE_REDBOX);
            }
        }
    }
    if (have_curr == 0) return;

    fs->ll_valid = 1u;
    fs->ll_curr_med_q8 = curr;
}

#if Z8P_NPD_ACTIVE_ENABLED
static int npd_write_rescued_win(uint64_t ctx_va, uint64_t rec,
                                 uint16_t gidx, const npd_win_meta_t *wm,
                                 int32_t nn_disp, int32_t raw_c0,
                                 int32_t lin_14, int32_t final_a,
                                 uint32_t new_d)
{
    uint32_t sub = (new_d == 2u) ? 2u : 0u;
    uint16_t e_new = (uint16_t)((wm->e_flags & 0xFFF0u) |
                                ((new_d & 3u) << 2) | (sub & 3u));

    if (wm->mode == 0u) {
        if (npd_st32(rec + 0x004ull, 2u) == 0) return 0;
    }
    if (npd_st32(rec + 0x014ull, (uint32_t)lin_14) == 0 ||
        npd_st32(rec + 0x018ull, new_d) == 0 ||
        npd_st32(rec + 0x088ull, (uint32_t)final_a) == 0 ||
        npd_st32(rec + 0x08Cull, sub) == 0 ||
        npd_st32(rec + 0x0C0ull, (uint32_t)raw_c0) == 0 ||
        npd_st32(rec + 0x340ull, 0u) == 0 ||
        npd_st16(rec + 0x3AAull, 1u) == 0 ||
        npd_st32(rec + 0x3B4ull, (uint32_t)nn_disp) == 0) {
        return 0;
    }
    if (npd_st32(ctx_va + Z8P_NPD_CTX_GRID_A + 4ull * (uint64_t)gidx,
                 (uint32_t)final_a) == 0 ||
        npd_st32(ctx_va + Z8P_NPD_CTX_GRID_B + 4ull * (uint64_t)gidx,
                 0u) == 0 ||
        npd_st16(ctx_va + Z8P_NPD_CTX_GRID_D + 2ull * (uint64_t)gidx,
                 (uint16_t)new_d) == 0 ||
        npd_st16(ctx_va + Z8P_NPD_CTX_GRID_E + 2ull * (uint64_t)gidx,
                 e_new) == 0) {
        return 0;
    }
    return 1;
}

/* 05.10.00 Full Active Neural PDAF (Scheme B) writeback into live Nikon ctx. */
static void npd_active_writeback(uint64_t ctx_va, const z8_npd_workspace_t *ws,
                                 const npd_probe_aux_t *aux,
                                 const npd_ctx_info_t *ci,
                                 const npd_lens_profile_t *prof,
                                 uint32_t n_win, npd_fs_t *fs)
{
    const z8_npd_frame_out_t *out = &ws->out;
    uint32_t i;

    if (ci->K_lens == 0u || ci->scale_0c == 0u) return;

    /* Case 1: All-red-box frame (Nikon 0/16 valid).
     * 05.12.00: Disassembly of Nikon's main AF voter (0x40E1F300 & 0x40E1F4DC:
     * `cmp #2, D[idx]; b.ls SKIP`) proved D==2 is silently discarded by the
     * voter and only D < 2 (D==0 or D==1) actually drives the lens.  All
     * rescued red-box tiers therefore write pure 1.0x optical disparity with
     * new_d = 1u (sub = 0u) so Nikon immediately pulls the lens back at full
     * speed. */
    if (fs->n_valid_nikon == 0u) {
        uint8_t min_v = 128u;
        uint8_t min_q = 128u;
        int32_t max_d = 512;
        if (fs->redbox_frames_nn_rescued == 0u) return;
        if (fs->redbox_tier == 2u) {
            min_v = 88u;
            min_q = 88u;
            max_d = 512;
        } else if (fs->redbox_tier == 4u && prof != 0) {
            min_q = prof->sparse_min_q;
            max_d = prof->sparse_max_spread_q8;
        }
        for (i = 0u; i < n_win; i++) {
            const npd_win_meta_t *wm = &aux->win[i];
            int32_t nn_disp, k_eff_ch, raw_c0, c_lin, lin_14, final_a;
            int64_t d;
            int okraw = 0;
            uint64_t rec;

            if (wm->gate != 0u || out->valid[i] < min_v ||
                out->quality[i] < min_q) continue;
            nn_disp = out->disp_fused_q8[i];
            d = (int64_t)nn_disp - (int64_t)fs->nn_med;
            if (d < 0) d = -d;
            if (d > max_d) continue;
            k_eff_ch = (wm->k_ch > 0) ? wm->k_ch : wm->k_lr;
            if (k_eff_ch <= 0) continue;
            raw_c0 = npd_nikon_raw_c0(wm->mode, nn_disp, ci->K_lens,
                                      (uint32_t)k_eff_ch, ci->scale_0c,
                                      ci->mode6_shift, wm->offset_10, &okraw);
            if (okraw == 0) continue;
            c_lin = npd_read_c_lin(wm->mode, ci->scale_0c);
            lin_14 = z8_npd_nikon_linearize(raw_c0, ci->w2_4e, c_lin);
            final_a = (int32_t)((uint32_t)lin_14 + (uint32_t)wm->field_curv +
                                (uint32_t)ci->g_off70);
            rec = ctx_va + Z8P_NPD_CTX_REC_BASE +
                  (uint64_t)aux->sel_k[i] * Z8P_NPD_REC_STRIDE;
            if (npd_write_rescued_win(ctx_va, rec, aux->sel_g[i], wm,
                                      nn_disp, raw_c0, lin_14, final_a,
                                      1u) != 0) {
                fs->active_redbox_wins++;
                fs->active_redbox_frames = 1u;
                fs->active_frames_written = 1u;
            }
        }
        return;
    }

    /* Case 2: Full Active across all high-confidence windows (pure 1.0x clean
     * optical override + micro-deadband guard + isolated branch suppression +
     * D==3 -> D==1 active rescue). */
    for (i = 0u; i < n_win; i++) {
        const npd_win_meta_t *wm = &aux->win[i];
        int32_t nn_disp, k_eff_ch, raw_c0, c_lin, lin_14, final_a;
        int okraw = 0;
        uint64_t rec;

        if (wm->gate != 0u || out->valid[i] < 128u ||
            out->quality[i] < 128u) continue;
        k_eff_ch = (wm->k_ch > 0) ? wm->k_ch : wm->k_lr;
        if (k_eff_ch <= 0) continue;
        nn_disp = out->disp_fused_q8[i];
        rec = ctx_va + Z8P_NPD_CTX_REC_BASE +
              (uint64_t)aux->sel_k[i] * Z8P_NPD_REC_STRIDE;

        if (wm->state_d < 3u) {
            int64_t an = (wm->disp_q8 < 0) ? -(int64_t)wm->disp_q8
                                           : (int64_t)wm->disp_q8;
            int64_t ann = (nn_disp < 0) ? -(int64_t)nn_disp
                                        : (int64_t)nn_disp;
            int64_t diff = (int64_t)nn_disp - (int64_t)wm->disp_q8;
            if (diff < 0) diff = -diff;

            /* In-focus micro-deadband guard: keep stock D==0 zero untouched. */
            int64_t db_an = 64, db_ann = 96, db_diff = 96;
            if (prof != 0 && prof->profile_id != Z8P_NPD_LENS_PROF_NIKKOR) {
                db_an = 96;
                db_ann = 128;
                db_diff = 128;
            }
            if (wm->state_d == 0u && an <= db_an && ann <= db_ann &&
                diff <= db_diff) {
                fs->active_deadband_kept++;
                continue;
            }
            /* Large-jump sanity guard (>24 px jump on clean D==0 requires
             * strong >=6-win Neural consensus matching nn_med within 2 px). */
            if (wm->state_d == 0u && diff > 6144) {
                int64_t dm = (int64_t)nn_disp - (int64_t)fs->nn_med;
                if (dm < 0) dm = -dm;
                if (!(fs->n_highconf_nn >= 6u && dm <= 512)) {
                    fs->active_clamped_skip++;
                    continue;
                }
            }
            raw_c0 = npd_nikon_raw_c0(wm->mode, nn_disp, ci->K_lens,
                                      (uint32_t)k_eff_ch, ci->scale_0c,
                                      ci->mode6_shift, wm->offset_10, &okraw);
            if (okraw == 0) continue;
            c_lin = npd_read_c_lin(wm->mode, ci->scale_0c);
            lin_14 = z8_npd_nikon_linearize(raw_c0, ci->w2_4e, c_lin);
            final_a = (int32_t)((uint32_t)lin_14 + (uint32_t)wm->field_curv +
                                (uint32_t)ci->g_off70);
            if (npd_st32(rec + 0x014ull, (uint32_t)lin_14) != 0 &&
                npd_st32(rec + 0x088ull, (uint32_t)final_a) != 0 &&
                npd_st32(rec + 0x0C0ull, (uint32_t)raw_c0) != 0 &&
                npd_st32(rec + 0x3B4ull, (uint32_t)nn_disp) != 0 &&
                npd_st32(ctx_va + Z8P_NPD_CTX_GRID_A +
                         4ull * (uint64_t)aux->sel_g[i],
                         (uint32_t)final_a) != 0) {
                fs->active_clean_wins++;
                fs->active_frames_written = 1u;
            }
        } else {
            int64_t dm = (int64_t)nn_disp - (int64_t)fs->nn_med;
            if (dm < 0) dm = -dm;
            if (dm > 512) continue;
            raw_c0 = npd_nikon_raw_c0(wm->mode, nn_disp, ci->K_lens,
                                      (uint32_t)k_eff_ch, ci->scale_0c,
                                      ci->mode6_shift, wm->offset_10, &okraw);
            if (okraw == 0) continue;
            c_lin = npd_read_c_lin(wm->mode, ci->scale_0c);
            lin_14 = z8_npd_nikon_linearize(raw_c0, ci->w2_4e, c_lin);
            final_a = (int32_t)((uint32_t)lin_14 + (uint32_t)wm->field_curv +
                                (uint32_t)ci->g_off70);
            if (npd_write_rescued_win(ctx_va, rec, aux->sel_g[i], wm,
                                      nn_disp, raw_c0, lin_14, final_a,
                                      1u) != 0) {
                fs->active_d3_rescued_wins++;
                fs->active_frames_written = 1u;
            }
        }
    }
}

#endif

/* ------------------------------------------------------------------ */
/* Live scorecard update (seqlock; CPU0 never blocks)                 */
/* ------------------------------------------------------------------ */
static void npd_score_apply(z8p_npd_shadow_state_t *st, const npd_fs_t *fs,
                            const npd_lens_obs_t *lobs,
                            uint64_t now, uint64_t f,
                            int did_infer, uint32_t n_win,
                            uint64_t infer_ticks, uint64_t norm_ticks,
                            uint64_t hook_ticks,
                            uint32_t infer_us, uint32_t hook_us,
                            uint32_t shoot_mode, int period_valid,
                            uint32_t af_period_us)
{
    uint32_t b, mi;
    z8p_npd_mode_stat_t *ms;

    st->score_seq++;
    npd_dmb();
    if (st->total_h14_frames == 0ull) st->first_ts = now;
    st->last_ts = now;
    st->total_h14_frames++;
    st->cntfrq = f;
    if (period_valid != 0) {
        b = npd_af_hist_bin(af_period_us);
        st->af_period_us_hist[b]++;
    }
    st->total_hook_ticks_sum += hook_ticks;
    if (hook_us < st->hook_min_us) st->hook_min_us = hook_us;
    if (hook_us > st->hook_max_us) st->hook_max_us = hook_us;
    st->have_last_h14 = 1u;
    st->last_h14_ts = now;

    if (did_infer != 0) {
        st->total_windows_eval += (uint64_t)n_win;
        st->infer_ticks_sum += infer_ticks;
        st->norm_ticks_sum += norm_ticks;
        b = npd_infer_hist_bin(infer_us);
        st->infer_us_hist[b]++;
        if (infer_us < st->infer_min_us) st->infer_min_us = infer_us;
        if (infer_us > st->infer_max_us) st->infer_max_us = infer_us;

        mi = npd_mode_class(shoot_mode);
        ms = &st->mode[mi];
        ms->count++;
        ms->infer_ticks_sum += infer_ticks;
        ms->hook_ticks_sum += hook_ticks;
        ms->infer_us_sum += (uint64_t)infer_us;
        ms->hook_us_sum += (uint64_t)hook_us;
        if (infer_us < ms->infer_min_us) ms->infer_min_us = infer_us;
        if (infer_us > ms->infer_max_us) ms->infer_max_us = infer_us;
        if (hook_us < ms->hook_min_us) ms->hook_min_us = hook_us;
        if (hook_us > ms->hook_max_us) ms->hook_max_us = hook_us;

        st->clean_cnt += (uint64_t)fs->clean_cnt;
        st->single_err_sum += fs->single_err_sum;
        st->fused_err_sum += fs->fused_err_sum;
        st->raw_c0_err_sum += fs->raw_c0_err_sum;
        st->final_err_sum += fs->final_err_sum;
        st->raw_c0_cnt += fs->raw_c0_cnt;
        st->final_cnt += fs->final_cnt;
        st->fused_lt_0p5 += fs->fused_lt_0p5;
        st->fused_lt_1p0 += fs->fused_lt_1p0;
        st->fused_lt_2p0 += fs->fused_lt_2p0;
        st->single_sign_ok += fs->single_sign_ok;
        st->fused_sign_ok += fs->fused_sign_ok;
        st->d3_total += fs->d3_total;
        st->d3_empty_gated += fs->d3_empty_gated;
        st->d3_nonempty += fs->d3_nonempty;
        st->d3_nn_highconf += fs->d3_nn_highconf;
        st->d3_nn_agree_lt2px += fs->d3_nn_agree_lt2px;
        st->d3_nn_checked_with_ref += fs->d3_nn_checked_with_ref;
        st->bimodal_frames += fs->bimodal_frames;
        st->bimodal_windows += fs->bimodal_windows;
        st->bimodal_nn_tighter_spread += fs->bimodal_nn_tighter_spread;
        st->redbox_frames += fs->redbox_frames;
        st->redbox_frames_nonempty += fs->redbox_frames_nonempty;
        st->redbox_frames_nn_rescued += fs->redbox_frames_nn_rescued;
        st->active_frames_written += fs->active_frames_written;
        st->active_clean_wins += fs->active_clean_wins;
        st->active_d3_rescued_wins += fs->active_d3_rescued_wins;
        st->active_redbox_frames += fs->active_redbox_frames;
        st->active_redbox_wins += fs->active_redbox_wins;
        st->active_deadband_kept += fs->active_deadband_kept;
        st->active_clamped_skip += fs->active_clamped_skip;
        st->active_sparse_redbox_frames += fs->active_sparse_redbox_frames;
        st->active_tierbc_redbox_frames += fs->active_tierbc_redbox_frames;
        st->ll_lead_frames += fs->ll_lead_frames;
        st->ll_brake_frames += fs->ll_brake_frames;
        st->ll_damp_frames += fs->ll_damp_frames;
        if (fs->ll_valid != 0u) {
            st->ll_prev_med_q8 = fs->ll_curr_med_q8;
            st->ll_prev_ts = now;
            st->ll_have_prev = 1u;
        }
        if (lobs != 0) {
            uint32_t li;
            st->lens_profile_id = lobs->profile_id;
            st->lens_f_num_q8 = lobs->f_num_q8;
            st->s1_f_open_q8 = lobs->f_open_q8;
            st->lens_mount_prop = lobs->mount_prop;
            st->lens_disp_bias_q8 = lobs->disp_bias_q8;
            st->lens_detect_flags = lobs->detect_flags;
            for (li = 0u; li < 4u; li++) st->lens_root_sig[li] = lobs->root_sig[li];
            npd_memcpy(st->lens_make, lobs->make, 8u);
            npd_memcpy(st->lens_model, lobs->model, 48u);
        }
    }
    npd_dmb();
    st->score_seq++;
    npd_dmb();
}

/* ------------------------------------------------------------------ */
/* Ring frame record + append handshake                               */
/* ------------------------------------------------------------------ */
#if Z8P_NPD_CARD_LOG_ENABLED
static void npd_build_record(uint8_t *rec, const z8p_npd_shadow_state_t *st,
                             const z8_npd_workspace_t *ws,
                             const npd_probe_aux_t *aux,
                             const npd_ctx_info_t *ci,
                             const npd_fs_t *fs, uint32_t n_win,
                             uint32_t seq, uint64_t ts,
                             uint32_t infer_us, uint32_t hook_us,
                             uint32_t af_period_us,
                             uint32_t shoot_mode, uint32_t af_mode,
                             int32_t lens_pos, int32_t lens_tgt,
                             uint16_t servo_vel_lo)
{
    const z8_npd_frame_out_t *out = &ws->out;
    uint32_t i;

    npd_memzero(rec, Z8P_NPD_SHADOW_FRAME_BYTES);
    npd_put32(rec + Z8P_NPD_FR_MAGIC, Z8P_NPD_SHADOW_FRAME_MAGIC);
    npd_put32(rec + Z8P_NPD_FR_SEQ, seq);
    npd_put64(rec + Z8P_NPD_FR_TS, ts);
    npd_put16(rec + Z8P_NPD_FR_INFER_US,
              (infer_us > 65535u) ? 65535u : (uint16_t)infer_us);
    npd_put16(rec + Z8P_NPD_FR_HOOK_US,
              (hook_us > 65535u) ? 65535u : (uint16_t)hook_us);
    npd_put32(rec + Z8P_NPD_FR_LENS_POS, (uint32_t)lens_pos);
    npd_put32(rec + Z8P_NPD_FR_AF_PERIOD_US, af_period_us);
    npd_put16(rec + Z8P_NPD_FR_SHOOT_MODE, (uint16_t)shoot_mode);
    npd_put16(rec + Z8P_NPD_FR_AF_SUBJ_MODE, (uint16_t)af_mode);
    npd_put32(rec + Z8P_NPD_FR_K_LENS, ci->K_lens);
    npd_put16(rec + Z8P_NPD_FR_COUNT, ci->count);
    rec[Z8P_NPD_FR_N_WIN] = (uint8_t)n_win;
    rec[Z8P_NPD_FR_N_VALID_NIKON] = (uint8_t)fs->n_valid_nikon;
    rec[Z8P_NPD_FR_N_HIGHCONF_NN] = (uint8_t)fs->n_highconf_nn;
    rec[Z8P_NPD_FR_N_GATED_EMPTY] = (uint8_t)fs->n_gated_empty;
    npd_put16(rec + Z8P_NPD_FR_SERVO_VEL_LO, servo_vel_lo);
    npd_put32(rec + Z8P_NPD_FR_NIKON_MED, (uint32_t)fs->nikon_med);
    npd_put32(rec + Z8P_NPD_FR_NN_MED, (uint32_t)fs->nn_med);
    npd_put16(rec + Z8P_NPD_FR_NIKON_SPREAD,
              (fs->nikon_spread <= 0) ? 0u :
              ((fs->nikon_spread > 65535) ? 65535u :
               (uint16_t)fs->nikon_spread));
    npd_put16(rec + Z8P_NPD_FR_NN_SPREAD,
              (fs->nn_spread <= 0) ? 0u :
              ((fs->nn_spread > 65535) ? 65535u :
               (uint16_t)fs->nn_spread));
    npd_put32(rec + Z8P_NPD_FR_LENS_TGT, (uint32_t)lens_tgt);
    npd_put32(rec + Z8P_NPD_FR_FLAGS, fs->flags);

    for (i = 0u; i < 16u; i++) {
        uint8_t *t = rec + Z8P_NPD_SHADOW_FRAME_SUMMARY +
                     i * Z8P_NPD_SHADOW_WIN_TUPLE_BYTES;
        if (i < n_win) {
            const npd_win_meta_t *wm = &aux->win[i];
            uint8_t mode_d = (uint8_t)(((wm->mode & 0x0Fu) << 4) |
                                       (wm->state_d & 0x0Fu));
            int16_t nk_q4 = (int16_t)Z8P_NPD_WT_INVALID_DISP_S16;
            int16_t nn_q4 = 0;
            if (wm->valid_disp != 0u) nk_q4 = npd_q8_to_q4(wm->disp_q8);
            if (wm->gate == 0u) nn_q4 = npd_q8_to_q4(out->disp_fused_q8[i]);
            t[Z8P_NPD_WT_MODE_D] = mode_d;
            t[Z8P_NPD_WT_NN_QUAL] = out->quality[i];
            t[Z8P_NPD_WT_NN_VALID] = out->valid[i];
            t[Z8P_NPD_WT_FLAGS] = (wm->gate != 0u) ?
                                  Z8P_NPD_WT_FLAG_GATED : 0u;
            npd_put16(t + Z8P_NPD_WT_NIKON_DISP_Q4, (uint16_t)nk_q4);
            npd_put16(t + Z8P_NPD_WT_NN_FUSED_Q4, (uint16_t)nn_q4);
        } else {
            t[Z8P_NPD_WT_MODE_D] = 0u;
            t[Z8P_NPD_WT_NN_QUAL] = 0u;
            t[Z8P_NPD_WT_NN_VALID] = 0u;
            t[Z8P_NPD_WT_FLAGS] = Z8P_NPD_WT_FLAG_GATED;
            npd_put16(t + Z8P_NPD_WT_NIKON_DISP_Q4,
                      (uint16_t)Z8P_NPD_WT_INVALID_DISP_S16);
            npd_put16(t + Z8P_NPD_WT_NN_FUSED_Q4, 0u);
        }
    }
    (void)st;
}

static void npd_ring_try_append(z8p_npd_shadow_state_t *st, uint8_t *img,
                                const uint8_t *rec, uint64_t now)
{
    uint32_t slot;

    if (st->flushing != 0u) {
        st->dropped_flushing++;
        return;
    }
    st->append_busy = 1u;
    npd_dmb();
    if (st->flushing != 0u) {
        st->append_busy = 0u;
        npd_dmb();
        st->dropped_flushing++;
        return;
    }
    slot = st->ring_head;
    if (slot >= Z8P_NPD_SHADOW_RING_SLOTS) slot = 0u;
    npd_memcpy(img + Z8P_NPD_SHADOW_RING_OFF +
               (uint64_t)slot * Z8P_NPD_SHADOW_FRAME_BYTES,
               rec, Z8P_NPD_SHADOW_FRAME_BYTES);
    npd_dmb();
    slot++;
    if (slot >= Z8P_NPD_SHADOW_RING_SLOTS) slot = 0u;
    st->ring_head = slot;
    if (st->ring_count < Z8P_NPD_SHADOW_RING_SLOTS) st->ring_count++;
    st->ring_seq++;
    st->last_append_ts = now;
    st->have_last_append = 1u;
    npd_dmb();
    st->append_busy = 0u;
    npd_dmb();
}
#endif /* Z8P_NPD_CARD_LOG_ENABLED */

/* ------------------------------------------------------------------ */
/* v4.1: eye-guided window weights (#2) + temporal soft prior (#3)    */
/* ------------------------------------------------------------------ */
__attribute__((noinline, optimize("no-tree-loop-distribute-patterns")))
static void npd_build_prior(z8p_npd_shadow_state_t *st,
                            const npd_probe_aux_t *aux, uint32_t n_win,
                            uint64_t now, uint64_t f, uint32_t shoot_mode,
                            int lens_ok, int32_t lens_pos,
                            z8_npd_prior_t *pr, int *out_eye_fresh,
                            int *out_reset_counted)
{
    int eye_fresh;
    uint32_t i;
    uint32_t eye_r = 0u, eye_c = 0u, eye_src = 0u;

    npd_memzero(pr, (uint32_t)sizeof(*pr));
    *out_reset_counted = 0;

    eye_fresh = (st->s1_eye_src != 0u && now >= st->s1_eye_ts &&
                 (now - st->s1_eye_ts) <= npd_ms_ticks(f, 120u)) ? 1 : 0;
    *out_eye_fresh = eye_fresh;

    if (eye_fresh != 0) {
        eye_r = st->s1_eye_r;
        eye_c = st->s1_eye_c;
        eye_src = st->s1_eye_src;
    } else {
        /* No fresh S1-W cell: take the v4 skeleton eye/head directly.  It
         * only drives window weights; out_eye_fresh and the temporal eye
         * history stay S1-only. */
        const z8p_control_t *c = z8p_get_control();
        const z8p_np2k_live_t *live = z8p_np2k_live();
        if (c != 0 && live != 0 && live->magic == Z8P_NP2K_LIVE_MAGIC) {
            uint32_t mode = c->np2k_dual.mode_2c94;
            uint32_t xy = 0u, stamp = 0u;
            if (mode == 5u) {
                xy = live->fuse.bird_last_eye_xy;
                stamp = live->bird_last_eye_cv;
            } else if (mode == 2u) {
                xy = live->fuse.ppl_last_eye_xy;
                stamp = live->ppl_last_eye_cv;
            }
            if (xy != 0u && (uint32_t)(now >> 8) - stamp <=
                            (uint32_t)(npd_ms_ticks(f, 120u) >> 8)) {
                eye_c = ((xy & 0xFFFFu) * 230u) >> 16;
                eye_r = ((xy >> 16) * 202u) >> 16;
                if (eye_c > 28u) eye_c = 28u;
                if (eye_r > 16u) eye_r = 16u;
                eye_src = 2u;       /* may be a head: use the softer weights */
            }
        }
    }

    if (eye_src != 0u) {
        int32_t min_d2 = 0x7FFFFFFF;
        for (i = 0u; i < n_win; i++) {
            int32_t dr = (int32_t)aux->sel_r[i] - (int32_t)eye_r;
            int32_t dc = (int32_t)aux->sel_c[i] - (int32_t)eye_c;
            int32_t d2 = dr * dr + dc * dc;
            if (d2 < min_d2) min_d2 = d2;
        }
        /* Only when the eye actually lies on/next to the probed patch. */
        if (min_d2 <= 4) {
            const int head = (eye_src == 2u);
            pr->use_win_weight = 1u;
            for (i = 0u; i < 16u; i++) {
                uint8_t wt = 128u;
                if (i < n_win) {
                    int32_t dr = (int32_t)aux->sel_r[i] - (int32_t)eye_r;
                    int32_t dc = (int32_t)aux->sel_c[i] - (int32_t)eye_c;
                    int32_t d2 = dr * dr + dc * dc;
                    if (d2 == 0) wt = head ? 192u : 224u;
                    else if (d2 == 1) wt = head ? 168u : 192u;
                    else if (d2 == 2) wt = head ? 144u : 160u;
                    else if (d2 <= 5) wt = 112u;
                    else wt = head ? 88u : 80u;
                }
                pr->win_weight_q7[i] = wt;
            }
        }
    }

    if (st->tp_valid != 0u) {
        int reset = 0;

        /* (1) stale, (2) idle */
        if (now < st->tp_prev_ts ||
            (now - st->tp_prev_ts) > npd_ms_ticks(f, 80u)) reset = 1;
        if (shoot_mode == 0x200u) reset = 1;
        /* (3) eye jump */
        if (eye_fresh != 0 && st->tp_have_eye != 0u) {
            int32_t dr = (int32_t)st->s1_eye_r - (int32_t)st->tp_prev_eye_r;
            int32_t dc = (int32_t)st->s1_eye_c - (int32_t)st->tp_prev_eye_c;
            if (dr < 0) dr = -dr;
            if (dc < 0) dc = -dc;
            if (dr + dc >= 3) reset = 1;
        }
        /* (4) sharp lens step */
        if (lens_ok != 0 && st->tp_have_lens != 0u) {
            int64_t dl = (int64_t)lens_pos - (int64_t)st->tp_prev_lens_pos;
            if (dl < 0) dl = -dl;
            if (dl > 250) reset = 1;
        }

        if (reset != 0) {
            st->tp_valid = 0u;
            st->tp_vel_q8 = 0;
            *out_reset_counted = 1;
        } else {
            int32_t pred_q8 = st->tp_prev_disp_q8 + (st->tp_vel_q8 >> 1);
            /* rounded inverse of disp_q8 = 512 * (lag - 32) */
            int32_t lag = (pred_q8 + 16384 + 256) >> 9;
            if (lag < 0) lag = 0;
            if (lag > 64) lag = 64;
            pr->use_temp_prior = 1u;
            pr->temp_lag_idx = (uint8_t)lag;
            pr->temp_strength = 24u;
            pr->temp_halfwidth = 6u;
        }
    }

    if (pr->use_win_weight != 0u || pr->use_temp_prior != 0u)
        pr->magic = Z8_NPD_PRIOR_MAGIC;
}

/* Call on raw sensor-lag disparities (before the lens bias is applied). */
__attribute__((noinline))
static void npd_update_temporal(z8p_npd_shadow_state_t *st,
                                const z8_npd_workspace_t *ws, uint32_t n_win,
                                uint64_t now, uint64_t f, int lens_ok,
                                int32_t lens_pos, int eye_fresh)
{
    int32_t vals[16];
    int32_t med_q8;
    uint32_t i, cnt = 0u;

    for (i = 0u; i < n_win && i < 16u; i++) {
        if (ws->out.valid[i] >= 128u && ws->out.quality[i] > 0u)
            vals[cnt++] = ws->out.disp_fused_q8[i];
    }
    if (!(cnt >= 3u || (cnt >= 2u && n_win <= 4u))) return;
    med_q8 = npd_median(vals, cnt);

    if (st->tp_valid != 0u && now >= st->tp_prev_ts &&
        (now - st->tp_prev_ts) <= npd_ms_ticks(f, 80u) &&
        ws->prior.temp_bypassed == 0u) {
        int32_t dv = med_q8 - st->tp_prev_disp_q8;
        if (dv < -2048) dv = -2048;
        if (dv > 2048) dv = 2048;
        st->tp_vel_q8 = (st->tp_vel_q8 + dv) >> 1;
    } else {
        st->tp_vel_q8 = 0;
    }

    st->tp_prev_disp_q8 = med_q8;
    st->tp_prev_ts = now;
    st->tp_valid = 1u;
    if (lens_ok != 0) {
        st->tp_have_lens = 1u;
        st->tp_prev_lens_pos = lens_pos;
    }
    if (eye_fresh != 0) {
        st->tp_have_eye = 1u;
        st->tp_prev_eye_r = (int16_t)st->s1_eye_r;
        st->tp_prev_eye_c = (int16_t)st->s1_eye_c;
    }
}

/* ------------------------------------------------------------------ */
/* Public Hook #14 handler                                            */
/* ------------------------------------------------------------------ */
void z8p_npd_on_grid_done(uint64_t ctx_va)
{
    z8p_npd_shadow_state_t *st = z8p_npd_state();
    z8_npd_workspace_t *ws = z8p_npd_workspace();
    npd_probe_aux_t *aux;
    npd_fs_t fs;
    npd_ctx_info_t ci;
    npd_lens_obs_t lobs;
    z8p_control_t *c;
    uint64_t t_hook0, t_infer0, t_infer1, t_hook1;
    uint64_t now, f, infer_ticks = 0ull, hook_ticks, norm_ticks = 0ull;
    uint32_t infer_us = 0u, hook_us, shoot_mode = 0u, af_mode = 0u;
    uint32_t n_win = 0u, n_valid_raw = 0u;
    uint32_t af_period_us = 0u;
    int period_valid = 0, have_win = 0, did_infer = 0, ok;
    int32_t lens_pos = Z8P_NPD_FR_INVALID_LENS;
    int32_t lens_tgt = Z8P_NPD_FR_INVALID_LENS;
    int lens_ok = 0;
    uint32_t h9_seq_now = 0u, h9_op_now = 0u;
    uint32_t servo_vel_u = 0u, servo_op_now = 0u;

    if (st == 0 || ws == 0) return;
    if (st->magic != Z8P_NPD_STATE_MAGIC) return;
    aux = (npd_probe_aux_t *)(void *)ws->aux;
    npd_memzero(&fs, (uint32_t)sizeof(fs));
    npd_memzero(&ci, (uint32_t)sizeof(ci));
    npd_detect_lens(&lobs);

    t_hook0 = z8p_read_cv();
    now = t_hook0;
    c = z8p_get_control();
    f = (c != 0 && c->cntfrq != 0ull) ? c->cntfrq : 24000000ull;
    if (c != 0) af_mode = c->np2k_dual.mode_2c94;
    {
        z8p_np2k_live_t *live = z8p_np2k_live();
        if (live != 0 && live->magic == Z8P_NP2K_LIVE_MAGIC) {
            shoot_mode = live->hz60.shoot_mode_last;
        }
    }

    if (st->have_last_h14 != 0u && now >= st->last_h14_ts) {
        af_period_us = npd_ticks_to_us(now - st->last_h14_ts);
        period_valid = 1;
    }

    if (npd_ctx_read(ctx_va, &ci) != 0 &&
        npd_select_windows(ctx_va, &ci, aux->sel_k, aux->sel_g,
                           aux->sel_r, aux->sel_c,
                           &n_win, &n_valid_raw) != 0) {
        uint32_t i;
        ok = 1;
        for (i = 0u; i < 16u; i++) {
            npd_win_meta_t *wm = &aux->win[i];
            npd_memzero(wm, (uint32_t)sizeof(*wm));
            if (i < n_win) {
                uint64_t rec = ctx_va + Z8P_NPD_CTX_REC_BASE +
                               (uint64_t)aux->sel_k[i] * Z8P_NPD_REC_STRIDE;
                uint32_t v_mode, v_d, v_klr, v_kch, v_disp, v_off, v_raw;
                uint32_t v_fc, v_final;
                uint16_t v_eflags = 0u;
                if (npd_ld32(rec + 0x004ull, &v_mode) == 0 ||
                    npd_ld32(rec + 0x018ull, &v_d) == 0 ||
                    npd_ld32(rec + 0x01Cull, &v_klr) == 0 ||
                    npd_ld32(rec + 0x028ull, &v_kch) == 0 ||
                    npd_ld32(rec + 0x3B4ull, &v_disp) == 0 ||
                    npd_ld32(rec + 0x3ACull, &v_off) == 0 ||
                    npd_ld32(rec + 0x0C0ull, &v_raw) == 0 ||
                    npd_ld32(rec + 0x04Cull, &v_fc) == 0 ||
                    npd_ld32(rec + 0x088ull, &v_final) == 0 ||
                    npd_ld16(ctx_va + Z8P_NPD_CTX_GRID_E +
                             2ull * (uint64_t)aux->sel_g[i], &v_eflags) == 0) {
                    ok = 0;
                    break;
                }
                wm->mode = (uint8_t)(v_mode & 0xFFu);
                wm->state_d = (uint8_t)(v_d & 0xFFu);
                wm->k_lr = (int32_t)v_klr;
                wm->k_ch = (int32_t)v_kch;
                wm->disp_q8 = (int32_t)v_disp;
                wm->offset_10 = (int32_t)v_off;
                wm->raw_c0 = (int32_t)v_raw;
                wm->field_curv = (int32_t)v_fc;
                wm->final_a = (int32_t)v_final;
                wm->e_flags = v_eflags;
                wm->valid_disp = (wm->state_d < 3u &&
                                  wm->disp_q8 != Z8P_NPD_INVALID_DISPARITY)
                                     ? 1u : 0u;
                if (npd_cp((uint8_t *)ws->scratch.norm.L,
                           rec + 0x138ull, 65u * 4u) == 0 ||
                    npd_cp((uint8_t *)ws->scratch.norm.R,
                           rec + 0x23Cull, 65u * 4u) == 0) {
                    ok = 0;
                    break;
                }
                z8_npd_normalize_window_into(ws->scratch.norm.L,
                                             ws->scratch.norm.R,
                                             ws->q7[i]);
            } else {
                npd_memzero(ws->q7[i], 4u * 65u);
            }
        }
        if (ok != 0) have_win = 1;
    }

    {
        uint32_t lp_u = 0u, lt_u = 0u;
        uint64_t tptr = 0ull;
        const z8p_np2k_ipu_probe_t *ip = z8p_np2k_ipu_probe();
        if (ip != 0 && ip->h9_seq != 0u) {
            lens_pos = ip->h9_cur_pos;
            lens_tgt = ip->h9_tgt_pos;
            lens_ok = 1;
            h9_seq_now = ip->h9_seq;
            h9_op_now = ip->h9_drive_op & 0x0Fu;
#ifndef Z8_PROBE_HOST_TEST
            {
                uint32_t live_p = 0u;
                if (npd_ld32(Z8P_NPD_LIVE_POS_VA, &live_p) != 0)
                    lens_pos = (int32_t)live_p;
            }
#endif
        } else if (npd_ld32(Z8P_NPD_LIVE_POS_VA, &lp_u) != 0) {
            lens_pos = (int32_t)lp_u;
            if (npd_ld64(Z8P_NPD_AF_LENS_INFO_VA + Z8P_NPD_AF_TGT_PTR_OFF,
                         &tptr) != 0 &&
                npd_ld32(tptr + 0x44ull, &lt_u) != 0)
                lens_tgt = (int32_t)lt_u;
            else
                lens_tgt = lens_pos;
            lens_ok = 1;
        } else if (npd_ld32(Z8P_NPD_LENS_POS_VA, &lp_u) != 0 &&
            npd_ld32(Z8P_NPD_LENS_TGT_VA, &lt_u) != 0) {
            lens_pos = (int32_t)lp_u;
            lens_tgt = (int32_t)lt_u;
            lens_ok = 1;
        } else {
            lens_pos = Z8P_NPD_FR_INVALID_LENS;
            lens_tgt = Z8P_NPD_FR_INVALID_LENS;
            lens_ok = 0;
        }
    }

    /* Read-only main AF-C servo command probe (0x40E0F660/F258/E530 -> 0xA037DB940). */
    {
        uint32_t sv_u = 0u, st_u = 0u, so_u = 0u;
        if (npd_ld32(Z8P_NPD_SERVO_TGT_VA, &st_u) != 0) {
            if (h9_seq_now == 0u) {
                lens_tgt = (int32_t)st_u;
                if (npd_ld32(Z8P_NPD_SERVO_OP_VA, &so_u) != 0)
                    servo_op_now = so_u & 0x0Fu;
            }
            if (npd_ld32(Z8P_NPD_SERVO_VEL_VA, &sv_u) != 0)
                servo_vel_u = sv_u;
        }
    }
    /* Prefer the drive_op recorded by the servo guards: 0x40E0E530/F258 never
     * publish it to 0xA037DB94C. */
    if (h9_seq_now == 0u && st->last_servo_ts != 0ull &&
        now >= st->last_servo_ts &&
        (now - st->last_servo_ts) <= npd_ms_ticks(f, 60u)) {
        servo_op_now = st->last_servo_op & 0x0Fu;
    }

    if (have_win != 0) {
        uint32_t wi;
        int eye_fresh = 0, reset_counted = 0;
        uint8_t used_eye, used_temp;
        npd_build_prior(st, aux, n_win, now, f, shoot_mode, lens_ok, lens_pos,
                        &ws->prior, &eye_fresh, &reset_counted);
        used_eye = ws->prior.use_win_weight;
        used_temp = ws->prior.use_temp_prior;
        t_infer0 = z8p_read_cv();
        norm_ticks = (t_infer0 >= t_hook0) ? (t_infer0 - t_hook0) : 0ull;
        z8_npd_infer_q7_neon(ws->q7, &ws->out, ws);
        z8_npd_apply_support_mask(ws->q7, &ws->out);
        if (used_eye != 0u) st->npd_eye_guided_frames++;
        if (used_temp != 0u) st->npd_temp_prior_frames++;
        if (reset_counted != 0 || ws->prior.temp_bypassed != 0u)
            st->npd_temp_reset_frames++;
        npd_update_temporal(st, ws, n_win, now, f, lens_ok, lens_pos,
                            eye_fresh);
        if (lobs.disp_bias_q8 != 0) {
            for (wi = 0u; wi < n_win; wi++) {
                if (ws->out.valid[wi] != 0u) {
                    ws->out.disp_single_q8[wi] = npd_clamp_s32(
                        (int64_t)ws->out.disp_single_q8[wi] +
                        (int64_t)lobs.disp_bias_q8);
                    ws->out.disp_fused_q8[wi] = npd_clamp_s32(
                        (int64_t)ws->out.disp_fused_q8[wi] +
                        (int64_t)lobs.disp_bias_q8);
                }
            }
        }
        t_infer1 = z8p_read_cv();
        infer_ticks = (t_infer1 >= t_infer0) ? (t_infer1 - t_infer0) : 0ull;
        did_infer = 1;
        infer_us = npd_ticks_to_us(infer_ticks);
        npd_score_frame(ws, aux, &ci, lobs.prof, n_win, &fs);
        npd_leadlag_compute(st, lobs.prof, now, f, &fs);
#if Z8P_NPD_ACTIVE_ENABLED
        npd_active_writeback(ctx_va, ws, aux, &ci, lobs.prof, n_win, &fs);
#endif
        if (shoot_mode >= 0x20Du) fs.flags |= Z8P_NPD_FR_FLAG_H20_BURST;
        if (h9_seq_now != 0u) {
            fs.flags |= (h9_op_now << Z8P_NPD_FR_FLAG_OP_SHIFT);
            if (shoot_mode != 0x200u &&
                (h9_seq_now != st->last_h9_seq ||
                 (st->have_last_lens_pos != 0u &&
                  (lens_pos != st->last_lens_pos ||
                   lens_tgt != st->last_lens_tgt)))) {
                fs.flags |= Z8P_NPD_FR_FLAG_STEP_MOVE;
            }
        } else if (lens_ok != 0 && shoot_mode != 0x200u &&
            st->have_last_lens_pos != 0u &&
            (lens_pos != st->last_lens_pos ||
             lens_tgt != st->last_lens_tgt)) {
            fs.flags |= Z8P_NPD_FR_FLAG_STEP_MOVE;
        }
        if (h9_seq_now == 0u)
            fs.flags |= (servo_op_now << Z8P_NPD_FR_FLAG_OP_SHIFT);
        fs.flags |= (servo_vel_u & 0xFFFF0000u);
        t_hook1 = z8p_read_cv();
    } else {
        t_hook1 = z8p_read_cv();
    }

    hook_ticks = (t_hook1 >= t_hook0) ? (t_hook1 - t_hook0) : 0ull;
    hook_us = npd_ticks_to_us(hook_ticks);

    /* Update the cumulative live scorecard on EVERY AF frame. */
    npd_score_apply(st, &fs, &lobs, now, f, did_infer, n_win,
                    infer_ticks, norm_ticks, hook_ticks,
                    infer_us, hook_us, shoot_mode,
                    period_valid, af_period_us);
    if (lens_ok != 0) {
        st->last_lens_pos = lens_pos;
        st->last_lens_tgt = lens_tgt;
        st->have_last_lens_pos = 1u;
    }
    if (h9_seq_now != 0u) st->last_h9_seq = h9_seq_now;

#if !Z8P_NPD_CARD_LOG_ENABLED
    /* Silent build: no ring append; keep locals referenced. */
    (void)af_mode;
    (void)infer_us;
    (void)servo_vel_u;
    (void)ci;
#else
    /* Ring append: >=100 ms pacing or immediately on bimodal/red-box/H20. */
    if (did_infer != 0) {
        uint64_t gap = npd_ms_ticks(f, 100u);
        int want = (st->have_last_append == 0u) ||
                   (now >= st->last_append_ts + gap) ||
                   ((fs.flags & 0x0FFFu) != 0u);
        if (want != 0) {
            if (st->flushing != 0u) {
                st->dropped_flushing++;
            } else {
                npd_build_record(aux->rec, st, ws, aux, &ci, &fs, n_win,
                                 st->ring_seq, now, infer_us, hook_us,
                                 af_period_us, shoot_mode, af_mode,
                                 lens_pos, lens_tgt,
                                 (uint16_t)(servo_vel_u & 0xFFFFu));
                npd_ring_try_append(st, NPD_IMG_PTR, aux->rec, now);
            }
        }
    }
#endif /* Z8P_NPD_CARD_LOG_ENABLED */
    (void)n_valid_raw;
}

/* ------------------------------------------------------------------ */
/* Hook #15: main AF-C servo op==3 guard (third-party fast primes only) */
/* is_f660 == 0 (0x40E0E530 / 0x40E0F258 exits): arg->cmd is only 24   */
/* bytes (cmd[0..5]) on the caller stack; never touch cmd[3]/cmd[10].  */
/* ------------------------------------------------------------------ */
static void npd_servo_op3_guard_common(z8p_servo_out_arg_t *arg, int is_f660)
{
    z8p_npd_shadow_state_t *st;
    z8p_control_t *c;
    uint64_t now, f;
    int32_t vel, def_q8, abs_def_q8;
    int fresh;
    int in_rev_cooldown;
    int brake, damp;

    if (arg == 0 || arg->drive_op == 0 || arg->cmd == 0) return;
    st = z8p_npd_state();
    if (st == 0 || st->magic != Z8P_NPD_STATE_MAGIC) return;

    now = z8p_read_cv();
    st->last_servo_op = (*arg->drive_op) & 0x0Fu;
    st->last_servo_ts = now;
    if (st->lens_profile_id != Z8P_NPD_LENS_PROF_VILTROX_135 &&
        st->lens_profile_id != Z8P_NPD_LENS_PROF_3RDPARTY_FAST) return;

    c = z8p_get_control();
    f = (c != 0 && c->cntfrq != 0ull) ? c->cntfrq : 24000000ull;
    fresh = (st->ll_have_prev != 0u && now >= st->ll_prev_ts &&
             (now - st->ll_prev_ts) <= npd_ms_ticks(f, 60u));
    def_q8 = fresh ? st->ll_prev_med_q8 : 0;
    abs_def_q8 = (def_q8 < 0) ? -def_q8 : def_q8;

    if (fresh != 0 && abs_def_q8 >= 128) {
        int32_t cur_dir = (def_q8 > 0) ? 1 : -1;
        if (st->op3_last_dir != 0 && cur_dir != st->op3_last_dir &&
            now >= st->op3_last_dir_ts &&
            (now - st->op3_last_dir_ts) <= npd_ms_ticks(f, 500u)) {
            st->op3_rev_ts = now;
        }
        st->op3_last_dir = cur_dir;
        st->op3_last_dir_ts = now;
    }
    if (*arg->drive_op != 3u) return;

    vel = arg->cmd[0];
    in_rev_cooldown = (st->op3_rev_ts != 0ull && now >= st->op3_rev_ts &&
                       (now - st->op3_rev_ts) <= npd_ms_ticks(f, 350u));

    brake = (fresh != 0 && abs_def_q8 >= 128 &&
             ((vel > 0 && def_q8 < 0) || (vel < 0 && def_q8 > 0)));
    damp = (brake == 0 && fresh != 0 &&
            (abs_def_q8 < (4 * 256) ||
             (in_rev_cooldown != 0 && abs_def_q8 < (12 * 256))));

    if (brake != 0 || damp != 0) {
        uint32_t step_op = 4u;
        if (is_f660 == 0) {
            uint64_t mnt = 0ull;
            uint32_t mount = 0u;
            if (npd_ld64(Z8P_NPD_AF_LENS_INFO_VA + 0x28ull, &mnt) != 0 &&
                mnt != 0ull && npd_ld32(mnt + 0x2Cull, &mount) != 0 &&
                mount == 3u) {
                step_op = 2u; /* FTZ */
            }
        }
        arg->cmd[0] = 0;
        *arg->drive_op = step_op;
        npd_st32(Z8P_NPD_SERVO_VEL_VA, 0u);
        if (is_f660 != 0) {
            arg->cmd[3] = (int32_t)step_op;
            arg->cmd[10] = 0;
            npd_st32(Z8P_NPD_SERVO_OP_VA, step_op);
        }
        st->last_servo_op = step_op & 0x0Fu;
        if (brake != 0) st->ll_brake_frames++;
        else st->ll_damp_frames++;
    } else {
        int32_t v_scaled;
        if (fresh != 0 && abs_def_q8 < (12 * 256))
            v_scaled = (int32_t)(((int64_t)vel * 3) >> 3);
        else
            v_scaled = (int32_t)((int64_t)vel >> 1);
        arg->cmd[0] = v_scaled;
        npd_st32(Z8P_NPD_SERVO_VEL_VA, (uint32_t)v_scaled);
        if (is_f660 != 0) {
            arg->cmd[10] = v_scaled;
        }
        st->ll_lead_frames++;
    }
}

void z8p_servo_op3_guard_hook(z8p_servo_out_arg_t *arg)
{
    npd_servo_op3_guard_common(arg, 1);
}

void z8p_servo_op3_guard_e530_hook(z8p_servo_out_arg_t *arg)
{
    npd_servo_op3_guard_common(arg, 0);
}

/* ------------------------------------------------------------------ */
/* CPU1 snapshot -> NSH1 header + END5 + CRC32 + card emit            */
/* ------------------------------------------------------------------ */
#if Z8P_NPD_CARD_LOG_ENABLED
static void npd_hdr_write(uint8_t *img, const z8p_npd_shadow_state_t *st,
                          uint32_t writes_next, uint32_t cntfrq,
                          const struct z8p_control *c)
{
    const z8p_np2k_ipu_probe_t *ip;
    uint32_t i, base;
    uint64_t total = st->total_h14_frames;

    npd_put32(img + Z8P_NPD_H_MAGIC, Z8P_NPD_SHADOW_MAGIC);
    npd_put32(img + Z8P_NPD_H_VERSION, Z8P_NPD_SHADOW_VERSION);
    npd_put32(img + Z8P_NPD_H_WRITES, writes_next);
    npd_put32(img + Z8P_NPD_H_CNTFRQ, cntfrq);
    npd_put64(img + Z8P_NPD_H_FIRST_TS, st->first_ts);
    npd_put64(img + Z8P_NPD_H_LAST_TS, st->last_ts);
    npd_put64(img + Z8P_NPD_H_TOTAL_H14, total);
    npd_put64(img + Z8P_NPD_H_TOTAL_WINDOWS, st->total_windows_eval);
    npd_put64(img + Z8P_NPD_H_INFER_TICKS_SUM, st->infer_ticks_sum);
    npd_put64(img + Z8P_NPD_H_HOOK_TICKS_SUM, st->total_hook_ticks_sum);
    npd_put32(img + Z8P_NPD_H_INFER_MIN_US,
              (total != 0ull && st->infer_min_us != 0xFFFFFFFFu)
                  ? st->infer_min_us : 0u);
    npd_put32(img + Z8P_NPD_H_INFER_MAX_US,
              (total != 0ull) ? st->infer_max_us : 0u);
    npd_put32(img + Z8P_NPD_H_HOOK_MIN_US,
              (total != 0ull && st->hook_min_us != 0xFFFFFFFFu)
                  ? st->hook_min_us : 0u);
    npd_put32(img + Z8P_NPD_H_HOOK_MAX_US,
              (total != 0ull) ? st->hook_max_us : 0u);
    for (i = 0u; i < 16u; i++) {
        npd_put32(img + Z8P_NPD_H_INFER_HIST + 4u * i,
                  st->infer_us_hist[i]);
        npd_put32(img + Z8P_NPD_H_AF_HIST + 4u * i,
                  st->af_period_us_hist[i]);
    }
    for (i = 0u; i < 3u; i++) {
        const z8p_npd_mode_stat_t *ms = &st->mode[i];
        base = Z8P_NPD_H_MODE_BASE + i * Z8P_NPD_H_MODE_STRIDE;
        npd_put64(img + base + Z8P_NPD_H_M_COUNT, ms->count);
        npd_put64(img + base + Z8P_NPD_H_M_INFER_TICKS,
                  ms->infer_ticks_sum);
        npd_put64(img + base + Z8P_NPD_H_M_HOOK_TICKS,
                  ms->hook_ticks_sum);
        npd_put64(img + base + Z8P_NPD_H_M_INFER_US_SUM, ms->infer_us_sum);
        npd_put64(img + base + Z8P_NPD_H_M_HOOK_US_SUM, ms->hook_us_sum);
        npd_put32(img + base + Z8P_NPD_H_M_INFER_MIN_US,
                  (ms->count != 0ull && ms->infer_min_us != 0xFFFFFFFFu)
                      ? ms->infer_min_us : 0u);
        npd_put32(img + base + Z8P_NPD_H_M_INFER_MAX_US,
                  (ms->count != 0ull) ? ms->infer_max_us : 0u);
        npd_put32(img + base + Z8P_NPD_H_M_HOOK_MIN_US,
                  (ms->count != 0ull && ms->hook_min_us != 0xFFFFFFFFu)
                      ? ms->hook_min_us : 0u);
        npd_put32(img + base + Z8P_NPD_H_M_HOOK_MAX_US,
                  (ms->count != 0ull) ? ms->hook_max_us : 0u);
        npd_put64(img + base + 0x38u, 0ull);
    }
    npd_put64(img + Z8P_NPD_H_CLEAN_CNT, st->clean_cnt);
    npd_put64(img + Z8P_NPD_H_SINGLE_ERR_SUM, st->single_err_sum);
    npd_put64(img + Z8P_NPD_H_FUSED_ERR_SUM, st->fused_err_sum);
    npd_put64(img + Z8P_NPD_H_RAW_C0_ERR_SUM, st->raw_c0_err_sum);
    npd_put32(img + Z8P_NPD_H_FUSED_LT_0P5, st->fused_lt_0p5);
    npd_put32(img + Z8P_NPD_H_FUSED_LT_1P0, st->fused_lt_1p0);
    npd_put32(img + Z8P_NPD_H_FUSED_LT_2P0, st->fused_lt_2p0);
    npd_put32(img + Z8P_NPD_H_SINGLE_SIGN_OK, st->single_sign_ok);
    npd_put32(img + Z8P_NPD_H_FUSED_SIGN_OK, st->fused_sign_ok);
    npd_put32(img + Z8P_NPD_H_RAW_C0_CNT, st->raw_c0_cnt);
    npd_put64(img + Z8P_NPD_H_FINAL_ERR_SUM, st->final_err_sum);
    npd_put32(img + Z8P_NPD_H_FINAL_CNT, st->final_cnt);
    npd_put32(img + Z8P_NPD_H_D3_TOTAL, st->d3_total);
    npd_put32(img + Z8P_NPD_H_D3_EMPTY_GATED, st->d3_empty_gated);
    npd_put32(img + Z8P_NPD_H_D3_NONEMPTY, st->d3_nonempty);
    npd_put32(img + Z8P_NPD_H_D3_NN_HIGHCONF, st->d3_nn_highconf);
    npd_put32(img + Z8P_NPD_H_D3_NN_AGREE_LT2PX, st->d3_nn_agree_lt2px);
    npd_put32(img + Z8P_NPD_H_D3_CHECKED_WITH_REF, st->d3_nn_checked_with_ref);
    npd_put32(img + Z8P_NPD_H_BIMODAL_FRAMES, st->bimodal_frames);
    npd_put32(img + Z8P_NPD_H_BIMODAL_WINDOWS, st->bimodal_windows);
    npd_put32(img + Z8P_NPD_H_BIMODAL_TIGHTER, st->bimodal_nn_tighter_spread);
    npd_put32(img + Z8P_NPD_H_REDBOX_FRAMES, st->redbox_frames);
    npd_put32(img + Z8P_NPD_H_REDBOX_NONEMPTY, st->redbox_frames_nonempty);
    npd_put32(img + Z8P_NPD_H_REDBOX_RESCUED, st->redbox_frames_nn_rescued);
    npd_put32(img + Z8P_NPD_H_RING_HEAD, st->ring_head);
    npd_put32(img + Z8P_NPD_H_RING_COUNT, st->ring_count);
    npd_put32(img + Z8P_NPD_H_RING_SEQ, st->ring_seq);
    npd_put32(img + Z8P_NPD_H_DROPPED_FLUSH, st->dropped_flushing);
    npd_put64(img + Z8P_NPD_H_NORM_TICKS_SUM, st->norm_ticks_sum);
    npd_put32(img + Z8P_NPD_H_ACTIVE_ENABLED,
              (uint32_t)Z8P_NPD_ACTIVE_ENABLED);
    npd_put32(img + Z8P_NPD_H_ACTIVE_FRAMES, st->active_frames_written);
    npd_put32(img + Z8P_NPD_H_ACTIVE_CLEAN_WINS, st->active_clean_wins);
    npd_put32(img + Z8P_NPD_H_ACTIVE_D3_WINS, st->active_d3_rescued_wins);
    npd_put32(img + Z8P_NPD_H_ACTIVE_REDBOX_FRAMES, st->active_redbox_frames);
    npd_put32(img + Z8P_NPD_H_ACTIVE_REDBOX_WINS, st->active_redbox_wins);
    npd_put32(img + Z8P_NPD_H_ACTIVE_DEADBAND_KEPT, st->active_deadband_kept);
    npd_put32(img + Z8P_NPD_H_ACTIVE_CLAMPED_SKIP, st->active_clamped_skip);
    npd_put32(img + Z8P_NPD_H_LENS_PROFILE_ID, st->lens_profile_id);
    npd_put32(img + Z8P_NPD_H_LENS_F_NUM_Q8, st->lens_f_num_q8);
    npd_put32(img + Z8P_NPD_H_LENS_MOUNT_PROP, st->lens_mount_prop);
    npd_put32(img + Z8P_NPD_H_LENS_DISP_BIAS_Q8, (uint32_t)st->lens_disp_bias_q8);
    for (i = 0u; i < 4u; i++) {
        npd_put32(img + Z8P_NPD_H_LENS_ROOT_SIG + 4u * i, st->lens_root_sig[i]);
    }
    npd_put32(img + Z8P_NPD_H_ACTIVE_SPARSE_REDBOX,
              st->active_sparse_redbox_frames);
    npd_put32(img + Z8P_NPD_H_LENS_DETECT_FLAGS, st->lens_detect_flags);
    npd_memcpy(img + Z8P_NPD_H_LENS_MAKE, st->lens_make, 8u);
    npd_memcpy(img + Z8P_NPD_H_LENS_MODEL, st->lens_model, 48u);
    npd_put32(img + Z8P_NPD_H_LL_LEAD_FRAMES, st->ll_lead_frames);
    npd_put32(img + Z8P_NPD_H_LL_BRAKE_FRAMES, st->ll_brake_frames);
    npd_put32(img + Z8P_NPD_H_LL_DAMP_FRAMES, st->ll_damp_frames);
    npd_put32(img + Z8P_NPD_H_ACTIVE_TIERBC_REDBOX,
              st->active_tierbc_redbox_frames);

    /* 05.29.00 S1 Eye-Center Single-Cell telemetry, 0x300..0x32F. */
    npd_put32(img + Z8P_NPD_H_S1_MAGIC, Z8P_NPD_S1EY_MAGIC);
    npd_put32(img + Z8P_NPD_H_S1_CALLS, st->s1_calls);
    npd_put32(img + Z8P_NPD_H_S1_APPLIED_EYE, st->s1_applied_eye);
    npd_put32(img + Z8P_NPD_H_S1_APPLIED_HEAD, st->s1_applied_head);
    npd_put32(img + Z8P_NPD_H_S1_BYP_SP, st->s1_byp_sp);
    npd_put32(img + Z8P_NPD_H_S1_BYP_NOBOX, st->s1_byp_nobox);
    npd_put32(img + Z8P_NPD_H_S1_FB_ST, st->s1_fb_st);
    npd_put32(img + Z8P_NPD_H_S1_FB_INV, st->s1_fb_inv);
    npd_put32(img + Z8P_NPD_H_S1_DELTA_ABS_SUM, st->s1_delta_abs_sum);
    npd_put32(img + Z8P_NPD_H_S1_FUSED_MULTI, st->s1_fused_multi);
    npd_put32(img + Z8P_NPD_H_S1_ROW_SHIFT_MASK, st->s1_row_shift_mask);
    npd_put32(img + Z8P_NPD_H_S1_F_OPEN_Q8, st->s1_f_open_q8);

    /* v4.1 eye-guided / temporal-prior telemetry, 0x330..0x33F. */
    npd_put32(img + Z8P_NPD_H_P23_MAGIC, Z8_NPD_PRIOR_MAGIC);
    npd_put32(img + Z8P_NPD_H_P23_EYE_GUIDED, st->npd_eye_guided_frames);
    npd_put32(img + Z8P_NPD_H_P23_TEMP_PRIOR, st->npd_temp_prior_frames);
    npd_put32(img + Z8P_NPD_H_P23_TEMP_RESET, st->npd_temp_reset_frames);

    /* Rev8 3D-Tracking read-only probe, 0x368..0x3B4. */
    npd_put32(img + Z8P_NPD_H_TD3_MAGIC, Z8P_NPD_TD3_MAGIC);
    npd_put32(img + Z8P_NPD_H_TD3_SAMPLES, st->td3_samples);
    npd_put32(img + Z8P_NPD_H_TD3_D0_MODE_MASK, st->td3_d0_mode_mask);
    npd_put32(img + Z8P_NPD_H_TD3_CFG_MODE_MASK, st->td3_cfg_mode_mask);
    npd_put32(img + Z8P_NPD_H_TD3_AREA_SEL_MASK, st->td3_area_sel_mask);
    npd_put32(img + Z8P_NPD_H_TD3_IDLE_ACT_HITS, st->td3_idle_act_hits);
    npd_put32(img + Z8P_NPD_H_TD3_IDLE_MODES, st->td3_idle_modes);
    npd_put32(img + Z8P_NPD_H_TD3_IDLE_D0_WH, st->td3_idle_d0_wh);
    npd_put32(img + Z8P_NPD_H_TD3_IDLE_D0_CXY, st->td3_idle_d0_cxy);
    npd_put32(img + Z8P_NPD_H_TD3_IDLE_CFG_XY1, st->td3_idle_cfg_xy1);
    npd_put32(img + Z8P_NPD_H_TD3_IDLE_CFG_XY2, st->td3_idle_cfg_xy2);
    npd_put32(img + Z8P_NPD_H_TD3_ACT_MODES, st->td3_act_modes);
    npd_put32(img + Z8P_NPD_H_TD3_ACT_D0_WH, st->td3_act_d0_wh);
    npd_put32(img + Z8P_NPD_H_TD3_ACT_D0_CXY, st->td3_act_d0_cxy);
    npd_put32(img + Z8P_NPD_H_TD3_ACT_CFG_XY1, st->td3_act_cfg_xy1);
    npd_put32(img + Z8P_NPD_H_TD3_ACT_CFG_XY2, st->td3_act_cfg_xy2);
    npd_put32(img + Z8P_NPD_H_TD3_ACT_CX_MM, st->td3_act_cx_mm);
    npd_put32(img + Z8P_NPD_H_TD3_ACT_CY_MM, st->td3_act_cy_mm);
    npd_put32(img + Z8P_NPD_H_TD3_IDLE_CX_MM, st->td3_idle_cx_mm);
    npd_put32(img + Z8P_NPD_H_TD3_IDLE_CY_MM, st->td3_idle_cy_mm);

    /* 05.14.00 IPU1 routing probe, 0x2B0..0x2E7. */
    npd_put32(img + Z8P_NPD_H_NP2K_MAGIC, Z8P_NPD_IPU1_MAGIC);
    npd_put32(img + Z8P_NPD_H_NP2K_MODE_SEEN,
              (c != 0) ? (uint32_t)c->np2k_dual.mode_seen_mask : 0u);
    npd_put32(img + Z8P_NPD_H_NP2K_LAST_MODE,
              (c != 0) ? (uint32_t)c->np2k_dual.mode_2c94 : 0u);
    npd_put32(img + Z8P_NPD_H_NP2K_OUR_1F,
              (c != 0) ? (uint32_t)c->np2k_dual.h1_launch_1f : 0u);
    npd_put32(img + Z8P_NPD_H_NP2K_OUR_20,
              (c != 0) ? (uint32_t)c->np2k_dual.h1_launch_20 : 0u);
    ip = z8p_np2k_ipu_probe();
    npd_put32(img + Z8P_NPD_H_NP2K_H2_IPU_PASS,
              (ip != 0) ? ip->h2_ipu_pass : 0u);
    npd_put32(img + Z8P_NPD_H_NP2K_H2_NP2K_SKIP,
              (ip != 0) ? ip->h2_np2k_skip : 0u);
    npd_put32(img + Z8P_NPD_H_NP2K_H3_IPU_PASS,
              (ip != 0) ? ip->h3_ipu_pass : 0u);
    npd_put32(img + Z8P_NPD_H_NP2K_H3_NP2K_SKIP,
              (ip != 0) ? ip->h3_np2k_skip : 0u);
    npd_put32(img + Z8P_NPD_H_NP2K_H2_IPU_MODES,
              (ip != 0) ? ip->h2_ipu_mode_mask : 0u);
    npd_put32(img + Z8P_NPD_H_NP2K_H3_IPU_MODES,
              (ip != 0) ? ip->h3_ipu_mode_mask : 0u);
    npd_put32(img + Z8P_NPD_H_NP2K_STK_1F_HITS,
              (ip != 0) ? ip->h1_stock_1f_hits : 0u);
    npd_put32(img + Z8P_NPD_H_NP2K_STK_20_HITS,
              (ip != 0) ? ip->h1_stock_20_hits : 0u);
    npd_put32(img + Z8P_NPD_H_NP2K_STK_MODES,
              (ip != 0) ? ip->h1_stock_np2k_mask : 0u);
}
#endif /* Z8P_NPD_CARD_LOG_ENABLED */

/* ------------------------------------------------------------------ */
/* Public API                                                         */
/* ------------------------------------------------------------------ */
uint8_t *z8p_npd_staging(void)
{
    return NPD_IMG_PTR;
}

z8p_npd_shadow_state_t *z8p_npd_state(void)
{
    return NPD_STATE_PTR;
}

z8_npd_workspace_t *z8p_npd_workspace(void)
{
    return NPD_WS_PTR;
}

void z8p_npd_init(struct z8p_control *c)
{
    z8p_npd_shadow_state_t *st = z8p_npd_state();
    z8_npd_workspace_t *ws = z8p_npd_workspace();
    uint8_t *img = z8p_npd_staging();
    uint32_t i;

    if (st == 0 || ws == 0 || img == 0) return;
    npd_memzero(ws, (uint32_t)sizeof(*ws));
    npd_memzero(img, Z8P_NPD_SHADOW_FILE_BYTES);
    npd_memzero(st, (uint32_t)sizeof(*st));
    st->infer_min_us = 0xFFFFFFFFu;
    st->hook_min_us = 0xFFFFFFFFu;
    for (i = 0u; i < 3u; i++) {
        st->mode[i].infer_min_us = 0xFFFFFFFFu;
        st->mode[i].hook_min_us = 0xFFFFFFFFu;
    }
    st->cntfrq = (c != 0 && c->cntfrq != 0ull) ? c->cntfrq : 24000000ull;
    npd_dmb();
    st->magic = Z8P_NPD_STATE_MAGIC;
    npd_dmb();
}

#if Z8P_NPD_CARD_LOG_ENABLED
void z8p_npd_poll(struct z8p_control *c)
{
    z8p_npd_shadow_state_t *st = z8p_npd_state();
    uint8_t *img = z8p_npd_staging();
    uint64_t now, f, period, base;
    uint32_t writes_next, spins, tries, s0, s1;
    uint32_t cntfrq_u32;

    if (st == 0 || img == 0) return;
    if (st->magic != Z8P_NPD_STATE_MAGIC) {
        z8p_npd_init(c);
        return;
    }
    if (st->flushing != 0u) return;
    if (st->writes >= Z8P_NPD_SHADOW_MAX_WRITES) return;
    if (st->total_h14_frames < (uint64_t)Z8P_NPD_SHADOW_MIN_FRAMES_FLUSH)
        return;
    f = (c != 0 && c->cntfrq != 0ull) ? c->cntfrq : 24000000ull;
    now = z8p_read_cv();
    period = npd_ms_ticks(f, Z8P_NPD_SHADOW_FLUSH_PERIOD_MS);
    if (st->last_flush_ts != 0ull) base = st->last_flush_ts;
    else base = st->first_ts;
    if (base == 0ull) return;
    if (now < base + period) return;

    writes_next = st->writes + 1u;
    st->flushing = 1u;
    npd_dmb();
    spins = 0u;
    while (st->append_busy != 0u && spins < 1000000u) spins++;
    npd_dmb();

    /* Snapshot live scorecard into the 1,024 B NSH1 header under seqlock. */
    cntfrq_u32 = (f > 0xFFFFFFFFull) ? 0u : (uint32_t)f;
    for (tries = 0u; tries < 256u; tries++) {
        s0 = st->score_seq;
        if ((s0 & 1u) != 0u) continue;
        npd_dmb();
        npd_hdr_write(img, st, writes_next, cntfrq_u32, c);
        npd_dmb();
        s1 = st->score_seq;
        if (s0 == s1 && (s1 & 1u) == 0u) break;
    }

    npd_put32(img + Z8P_NPD_SHADOW_FOOTER_OFF, Z8P_NPD_SHADOW_END_MAGIC);
    npd_put32(img + Z8P_NPD_SHADOW_CRC_OFF,
              npd_crc32(img, Z8P_NPD_SHADOW_CRC_LEN));

    if (z8p_card_emit(npd_path_a, npd_path_b, img,
                      Z8P_NPD_SHADOW_FILE_BYTES) != 0) {
        st->writes = writes_next;
        st->last_flush_ts = now;
        npd_dmb();
    }
    st->flushing = 0u;
    npd_dmb();
}
#else /* !Z8P_NPD_CARD_LOG_ENABLED: silent daily-driver build (0 card writes) */
void z8p_npd_poll(struct z8p_control *c)
{
    z8p_npd_shadow_state_t *st = z8p_npd_state();
    if (st != 0 && st->magic != Z8P_NPD_STATE_MAGIC) {
        z8p_npd_init(c);
    }
}
#endif /* Z8P_NPD_CARD_LOG_ENABLED */

#endif /* Z8P_NPD_CAP_ENABLED */
