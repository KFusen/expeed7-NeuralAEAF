/*
 * Phase R19 (04.52.rJ) -- ascending Nikon grid voting, raw-error occlusion
 * coasting, the CPU1 Animal Bird-Slim path, the P1 highres_body eye recovery
 * and the Hook #1 rejected-mode-2 publish gate.
 *
 * Hot hooks:
 *
 *   #7  0x40E1F854  stock 0x97FFB8E5 "bl 0x40E0DBE8"   (unchanged site)
 *       w0 = N, x1 = sp+0x390 {u8 count,u8 med,u16 pad,{u32 id,s32 key}[N]},
 *       w0 = M after the replayed Nikon sort, x19 = live AF context.
 *       Stock 0x40E0DC5C (`cmp w17,w18; b.le`) proves the sort is ASCENDING.
 *       The live rank stays Nikon's exact T split; every N >= 2 call also
 *       runs the T_split = clamp(T>>3,0x200,0x3200) shadow vote and records
 *       the 8-bin spread histogram.  The shadow path never changes w0.
 *       R19: before either vote, the live visual box (c->r19.vis) is mapped
 *       onto the 17x29 / 493-point grid with zero division, and the up to
 *       nine live ctx+0x73930 defocus values around (row0,col0) (state
 *       ctx+0x74C72 < 3) form a real 3x3 spatial depth-consensus support
 *       count.  The same one-shot grid snapshot feeds shadow and live.
 *
 *   #8  0x40DFFC78  stock 0xB9000F40 "str w0, [x26, #0x0C]"
 *       w0 = raw per-frame error returned by 0x40E175A8, x26 = live AF state
 *       G (G+0x5C raw band width).  The trampoline saves every GPR + NZCV,
 *       calls z8p_r19_err_coast(w0, x26), writes the returned error into the
 *       saved x0 slot, restores everything, replays the store and resumes at
 *       0x40DFFC7C.  The retired R16 site 0x40E06CA8 is 100% stock again.
 *
 * The Hook #7/#8 translation unit (z8_probe_r19.c) is pure GPR integer with
 * zero SIMD/FP, zero integer division and zero writable .bss.  The Animal
 * runtime-divisor scaling lives in z8_probe_r19_animal.c so the vote object
 * stays division-free.  All state lives in z8p_control_t.r19.
 */
#ifndef Z8_PROBE_R19_H
#define Z8_PROBE_R19_H

#include <stdint.h>

struct z8p_control;
typedef struct z8p_control z8p_control_t;

/* Control-page disable bit (c->flags).  Set -> live paths pass through;
 * shadow telemetry still runs because it is read-only. */
#define Z8P_R19_DISABLE 0x80000000u

/* R19 Animal eye source slots.  P4 is the Part descriptor at rec+0x74; P1
 * is the body descriptor at rec+0x38 used only by the highres_body path.
 * P3 is deliberately absent from this enum: the Animal path never uses it. */
#define Z8P_AF_SRC_P4        2u
#define Z8P_AF_SRC_P1_ANIMAL 3u
/* Table 3 `highres_body`: the coarse P1 body must be confidently localised
 * before the 1024x680 high-resolution crop is spent on it. */
#define Z8P_AF_P1_SCORE_MIN  500u

/* A published Bird mode-2 box keeps latest_box priority for this long. */
#define Z8P_R19_BIRD_PRIORITY_MS 100u

/* Hook #7 body.  Returns the rank 0..N-1 to hand back to Nikon. */
int32_t z8p_r19_grid_vote(uint32_t n, const uint8_t *buf, int32_t m,
                          uint64_t ctx, uint64_t outer_sp);

/* Hook #8 body.  Returns the error to store at G+0x0C. */
int32_t z8p_r19_err_coast(int32_t raw_err, uint64_t g);

/* Visual seqlock publication helpers (single writer: CPU0/CPU1 callers of
 * the People/Animal selector). */
void z8p_r19_vis_box(z8p_control_t *c, uint32_t cx, uint32_t cy);
void z8p_r19_vis_gear_db(z8p_control_t *c, uint32_t table_x, uint32_t db);
/* Phase R20: all-subject publication + live class readback.  vis_class is
 * 0 for the legacy/untagged eye path and 1..5 for People/Animal/Bird/
 * Vehicle/Airplane. */
void z8p_r20_vis_box(z8p_control_t *c, uint32_t cx, uint32_t cy,
                     uint32_t cls);
uint32_t z8p_r20_vis_class(const z8p_control_t *c);

/* Warm-boot reset of the whole R19 state block. */
void z8p_r19_reset(z8p_control_t *c);

/* Bird mode-2 rejection-reason accumulation (Hook #1 / 0x40DFF680). */
void z8p_r19_bird_note(z8p_control_t *c, const uint8_t *r);

/* Animal activation gate.  Requires mode==1, header 0x00010101,
 * rec0.type==2, rec0.class==2, rec0.valid!=0.
 *   Priority 1: P4 eye at rec+0x74 (flag==0, score>=200) with the active P0
 *               head (rec+0x24, flag==0, score>=200) as crop anchor
 *               -> *src = Z8P_AF_SRC_P4.
 *   Priority 2: P0 head active only -> *src = Z8P_AF_SRC_P0.
 *   Priority 3: P0 and P4 both inactive, P1 body at rec+0x38 active
 *               (flag==0, score>=500, 48..5500 x 48..4500, in-frame)
 *               -> *src = Z8P_AF_SRC_P1_ANIMAL, anchor = P1.
 * Never reports P3. */
int z8p_r19_animal_is_active(const uint8_t *r,
                             uint16_t *p0cx, uint16_t *p0cy,
                             uint16_t *p0w, uint16_t *p0h,
                             uint32_t *p0_score, uint32_t *src,
                             uint32_t *result_seq);

/* CPU0 Hook #5 Animal entry: publish a mode==1 latest_box (unless a fresh
 * Bird mode==2 box owns it) and then apply the pending CPU1 eye offset.
 * Contains zero inference and zero SIMD/FP. */
int z8p_r19_animal_cpu0(z8p_control_t *c, uint8_t *r);

/* Apply the pending Animal eye offset to P4.cx/cy (src==P4), P0.cx/cy
 * (src==P0) or P1.cx/cy (src==P1_ANIMAL).  The P1 path also re-verifies the
 * P1 geometry and that P0/P4 are still inactive.  Never writes P3,
 * w/h/score/flag/aux, nor any mode!=1 or class!=2 record.  Returns 1 when at
 * least one record was written. */
int z8p_r19_animal_try_apply(z8p_control_t *c, uint8_t *r, uint64_t now);

/* CPU1 worker publication is the shared z8p_af_ff_t seqlock; the worker
 * tags an Animal record with ff.animal = 1 and src_slot = P4/P0/P1. */

#ifdef Z8_PROBE_HOST_TEST
int z8p_r19_test_vis_read(const struct z8p_control *c, uint32_t *cx,
                          uint32_t *cy, uint32_t *gear, uint32_t *db);
int z8p_r19_test_vis_box_read(const struct z8p_control *c, uint32_t *cx,
                              uint32_t *cy);
#endif

#endif /* Z8_PROBE_R19_H */
