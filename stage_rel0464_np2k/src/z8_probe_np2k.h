/* 04.64.00 NP2K read-only diagnostic probe (`Z8BRNP2K.BIN`).
 *
 * PURE DDR-ONLY: every dereference is a direct validated load from Nikon DDR
 * in 0xA00000000..0xA80000000.  There is no MMIO access, no `at s1e1r`, no
 * `par_el1`, no write to any Nikon NP2K/DSP structure and no store to any
 * address outside our own Z8P_DMA staging page.
 *
 * The file is exactly 1,024 B and naturally aligned, so every field is a
 * single ldr/str:
 *   0x000  header / timing / flags
 *   0x030  NP2K_CTX base, 0x1D init flag, header pointer + 0x48 header copy
 *   0x090  summary descriptor 0x780, u16[4] at +0x7D0, desc+0x00..0x27,
 *          +0x80 pointer and 32 B of *p80
 *   0x0F0  0x1F Animal: d0/d1, raw 32 B windows at ctx+0x488/+0x590,
 *          change counters + min delta, 192 B of *d0, 32 B of *d1
 *   0x230  0x20 Vehicle: the same shape at ctx+0x650/+0x758
 *   0x370  first active input stream slot: W/H, plane0/1/2, deltas, 16 B each
 *   0x3D8  DSPS2 0xA02E7FA00[0..15] and 0xA02C925A0[0..15]
 *   0x3FC  CRC32 trailer over 0x000..0x3FB
 */
#ifndef Z8_PROBE_NP2K_H
#define Z8_PROBE_NP2K_H

#include <stdint.h>

#ifndef Z8P_NP2K_ENABLED
#define Z8P_NP2K_ENABLED 1
#endif

#define Z8P_NP2K_FILE_BYTES   1024u
#define Z8P_NP2K_IMAGE_OFF    0x0400u  /* inside the 32 KiB Z8P_DMA alias */
#define Z8P_NP2K_STATE_OFF    0x6F80u  /* free hole: crop ends at 0x6F44  */
#define Z8P_NP2K_STATE_BYTES  0x0080u
#define Z8P_NP2K_MAGIC        "NP2K"
#define Z8P_NP2K_VERSION      1u
#define Z8P_NP2K_HDR_BYTES    0x30u

#define Z8P_NP2K_PATH_A       "A:\\Z8BRNP2K.BIN"
#define Z8P_NP2K_PATH_B       "B:\\Z8BRNP2K.BIN"

/* Nikon Z8 C 3.11 verified 40-bit DDR addresses (read-only). */
#define Z8P_NP2K_CTX_VA       0xA03BD1DE8ull
#define Z8P_NP2K_STREAM_VA    0xA03BD4340ull
#define Z8P_NP2K_STREAM_STRIDE 0x1A0ull
#define Z8P_NP2K_STREAM_OFF   0x120ull
#define Z8P_NP2K_DSPS2_A_VA   0xA02E7FA00ull
#define Z8P_NP2K_DSPS2_B_VA   0xA02C925A0ull

#define Z8P_NP2K_WRITE_MAX    6u
#define Z8P_NP2K_WRITE_GAP_S  3u

#define Z8P_NP2K_S_RAW0       0x010u
#define Z8P_NP2K_S_RAW1       0x030u
#define Z8P_NP2K_S_BYTES      0x140u

/* Header flags. */
#define Z8P_NP2K_FL_LIVE      0x0001u
#define Z8P_NP2K_FL_INIT      0x0002u
#define Z8P_NP2K_FL_HDR       0x0004u
#define Z8P_NP2K_FL_ANI       0x0008u
#define Z8P_NP2K_FL_VEH       0x0010u
#define Z8P_NP2K_FL_STREAM    0x0020u
#define Z8P_NP2K_FL_DESC      0x0040u
#define Z8P_NP2K_FL_P80       0x0080u
#define Z8P_NP2K_FL_ANI_CHG   0x0100u
#define Z8P_NP2K_FL_VEH_CHG   0x0200u

/* Stream plane flags. */
#define Z8P_NP2K_TP0          0x01u
#define Z8P_NP2K_TP1          0x02u
#define Z8P_NP2K_TP2          0x04u

/* ---- the 1,024-byte file image (naturally aligned) ----------------- */
typedef struct z8p_np2k_subject {
    uint64_t d0;
    uint64_t d1;
    uint8_t  raw0[32];
    uint8_t  raw1[32];
    uint32_t chg;
    uint32_t min_ticks;
    uint32_t d0_len;
    uint32_t d1_len;
    uint8_t  b0[192];
    uint8_t  b1[32];
} z8p_np2k_subject_t;

typedef struct z8p_np2k_stream {
    uint32_t slot;
    uint32_t flags;
    uint32_t w;
    uint32_t h;
    uint64_t p0;
    uint64_t p1;
    uint64_t p2;
    uint64_t d01;
    uint64_t d12;
    uint8_t  b0[16];
    uint8_t  b1[16];
    uint8_t  b2[16];
} z8p_np2k_stream_t;

typedef struct z8p_np2k_file {
    uint8_t  magic[4];
    uint16_t version;
    uint16_t hdr_bytes;
    uint32_t total_bytes;
    uint32_t flags;
    uint64_t sample_ticks;
    uint64_t first_cv;
    uint64_t last_cv;
    uint32_t cntfrq;
    uint32_t reserved0;
    uint64_t ctx;
    uint64_t init_flag;
    uint64_t hdr_ptr;
    uint8_t  hdr[0x48];
    uint64_t desc780;
    uint16_t u16_7d0[4];
    uint8_t  desc780_buf[0x28];
    uint64_t p80;
    uint8_t  p80_buf[32];
    z8p_np2k_subject_t ani;
    z8p_np2k_subject_t veh;
    z8p_np2k_stream_t stream;
    uint8_t  dsps2_a[16];
    uint8_t  dsps2_b[16];
    uint32_t reserved1;
    uint32_t crc32;
} z8p_np2k_file_t;

/* ---- persistent state in the DMA hole ----------------------------- */
typedef struct z8p_np2k_state {
    uint8_t  ani_shadow[16];
    uint8_t  veh_shadow[16];
    uint32_t ani_chg;
    uint32_t veh_chg;
    uint32_t ani_min;
    uint32_t veh_min;
    uint64_t ani_last;
    uint64_t veh_last;
    uint32_t writes;
    uint32_t magic;
    uint64_t last_write;
    uint64_t first_live;
} z8p_np2k_state_t;

#define Z8P_NP2K_STATE_MAGIC  0x4B324E50u   /* "PN2K" */

_Static_assert(sizeof(z8p_np2k_subject_t) == Z8P_NP2K_S_BYTES,
               "NP2K subject block");
_Static_assert(sizeof(z8p_np2k_stream_t) == 0x68u, "NP2K stream block");
_Static_assert(sizeof(z8p_np2k_file_t) == Z8P_NP2K_FILE_BYTES,
               "NP2K file block");
_Static_assert(sizeof(z8p_np2k_state_t) == 0x58u, "NP2K state block");_Static_assert(sizeof(z8p_np2k_state_t) <= Z8P_NP2K_STATE_BYTES,
               "NP2K state fits the DMA hole");
_Static_assert(__builtin_offsetof(z8p_np2k_file_t, ani) == 0x0F0u,
               "NP2K ANI offset");
_Static_assert(__builtin_offsetof(z8p_np2k_file_t, veh) == 0x230u,
               "NP2K VEH offset");
_Static_assert(__builtin_offsetof(z8p_np2k_file_t, stream) == 0x370u,
               "NP2K stream offset");
_Static_assert(__builtin_offsetof(z8p_np2k_file_t, dsps2_a) == 0x3D8u,
               "NP2K DSPS2 offset");
_Static_assert(__builtin_offsetof(z8p_np2k_file_t, crc32) == 0x3FCu,
               "NP2K CRC offset");

struct z8p_control;

#if Z8P_NP2K_ENABLED
uint64_t z8p_np2k_ticks(void);
uint32_t z8p_np2k_build(uint8_t *dst, uint8_t *state);
void z8p_np2k_poll(struct z8p_control *c);
#else
static inline uint64_t z8p_np2k_ticks(void) { return 0ull; }
static inline uint32_t z8p_np2k_build(uint8_t *d, uint8_t *s)
{ (void)d; (void)s; return 0u; }
static inline void z8p_np2k_poll(struct z8p_control *c) { (void)c; }
#endif

#endif /* Z8_PROBE_NP2K_H */
