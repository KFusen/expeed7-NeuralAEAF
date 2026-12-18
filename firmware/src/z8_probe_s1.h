/* C 5.29 / C 5.30 Active Eye-Center Single-Cell Selection (S1).
 *
 * Hook site 0x40E15FBC (stock `mov w0, #1`, 0x320003E0) inside the T_raw
 * finalizer.  z8_probe_s1_trampoline (GPR-only) calls z8p_s1_on_traw_done()
 * and resumes at 0x40E15FC0.  Strict C11 freestanding, zero FP / SIMD,
 * -mgeneral-regs-only -march=armv8-a -mstrict-align.
 */
#ifndef Z8_PROBE_S1_H
#define Z8_PROBE_S1_H

#include <stdint.h>

#define Z8P_S1_SITE_VA            0x40E15FBCull
#define Z8P_S1_RESUME_VA          0x40E15FC0ull
#define Z8P_S1_CONV_FW_VA         0x40DB76B0ull
#define Z8P_S1_SPATIAL_CTX_VA     0xA037D9650ULL
#define Z8P_S1_U_CAND_A_VA        0xA037DBF50ULL
#define Z8P_S1_CAND_B_PKT_VA      0xA038FBE60ULL
#define Z8P_S1_GRID_CELLS         493u

/* Called from z8_probe_s1_trampoline:
 *   pkt_va       = x19 (T_raw packet; +0x08 ch_best_focus, +0x0C H_cap)
 *   lens_desc_va = x21
 *   ctx24_va     = x24 (0xA037DF350; +0x50 -> u pointer)
 *   lead_q8      = caller [sp + 0x0C]
 */
void z8p_s1_on_traw_done(uint64_t pkt_va, uint64_t lens_desc_va,
                         uint64_t ctx24_va, int32_t lead_q8);

#ifdef Z8_PROBE_HOST_TEST
typedef int32_t (*z8p_s1_conv_fn_t)(uint64_t lens_desc, int32_t d_ku,
                                    int32_t *out_q8);
typedef void *(*z8p_s1_map_fn_t)(uint64_t va);

/* Mock for fw_conv_defocus_q8 (NULL => conversion reports failure). */
extern z8p_s1_conv_fn_t z8p_s1_conv_defocus_q8;

typedef struct z8p_s1_host_env {
    uint64_t spatial_ctx_va;   /* 0 => default 0xA037D9650 */
    uint64_t u_cand_a_va;      /* 0 => default 0xA037DBF50 */
    uint64_t cand_b_pkt_va;    /* 0 => default 0xA038FBE60 */
    z8p_s1_conv_fn_t conv;     /* mock z8p_s1_conv_defocus_q8 */
    z8p_s1_map_fn_t map;       /* VA -> host pointer (NULL => unmapped) */
    int bounds_bypass;         /* 1: skip 3-window DDR check (alignment kept) */
} z8p_s1_host_env_t;

/* env == NULL restores defaults (no map, conv NULL, bounds enforced). */
void z8p_s1_set_host_env(const z8p_s1_host_env_t *env);
#else
/* ABS symbol 0x40DB76B0: returns 0 on failure, non-zero on success. */
extern int32_t fw_conv_defocus_q8(uint64_t lens_desc, int32_t d_ku,
                                  int32_t *out_q8);
#endif

#endif /* Z8_PROBE_S1_H */
