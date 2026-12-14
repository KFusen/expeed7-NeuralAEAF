/*
 * BIRD_REFINE Stage 3B guarded AF hook shim.
 *
 * Firmware layout:
 *   0x40BB9000..0x40BC0000  RO+X trampoline + C handler (28 KiB budget)
 *   0xA101C0000..0xA101D5000 RW RAM alias (84 KiB)
 *     +0x0000 telemetry header (16 KiB)
 *     +0x4000 z8ai scratch (48 KiB)
 *     +0x10000 96x64x3 ROI (18,432 B)
 *
 * Default is telemetry-only, pass-through, no mutation of result or AF state.
 */
#ifndef Z8_BIRD_REFINE_HOOK_H
#define Z8_BIRD_REFINE_HOOK_H

#include <stdint.h>
#include <stddef.h>

#include "../z8_fw_module/z8_bird_refine_runtime.h"

#define Z8_BR_TELEMETRY_VA 0xA101C0000ull
#define Z8_BR_SCRATCH_VA   0xA101C4000ull
#define Z8_BR_ROI_VA       0xA101D0000ull
#define Z8_BR_RESULT_BYTES 0x710u
#define Z8_BR_SNAPSHOT_SLOTS 4u
#define Z8_BR_MAGIC 0x5A384252u
#define Z8_BR_VERSION 1u
#define Z8_BR_FLAG_INFER 1u

typedef struct z8_br_telemetry {
    uint32_t magic;
    uint32_t version;
    uint32_t flags;
    uint32_t reentry_guard;
    uint64_t total_calls;
    uint64_t bird_slot_hits;
    uint64_t infer_calls;
    uint64_t infer_ok;
    int32_t last_status;
    int32_t last_bird_logit_q12;
    int32_t last_x_q12;
    int32_t last_y_q12;
    uint32_t last_output_crc32;
    uint64_t last_cpacr_el1;
    uint64_t last_current_el;
    uint64_t last_result_ptr;
    uint64_t last_af_state_ptr;
    uint64_t last_ipu_shared_base;
    uint64_t last_ipu_ctrl_block;
    uint64_t ipu_subbufs[8];
    uint32_t last_snapshot_index;
    uint32_t last_snapshot_crc32;
    uint32_t slot_active[7];
    uint32_t slot_class[7];
    uint32_t snapshot_count;
    uint32_t snapshot_index;
    uint32_t reserved0;
    uint32_t reserved1;
    z8_bird_refine_result_t infer_result;
    uint64_t roi_input_ptr;
    uint8_t snapshots[Z8_BR_SNAPSHOT_SLOTS][Z8_BR_RESULT_BYTES];
} z8_br_telemetry_t;

#ifdef Z8_BR_HOST_TEST
extern z8_br_telemetry_t g_z8_br_test_telemetry;
extern uint8_t g_z8_br_test_scratch[Z8_BIRD_REFINE_SCRATCH_BYTES];
extern uint8_t g_z8_br_test_roi[Z8_BIRD_REFINE_IN_W * Z8_BIRD_REFINE_IN_H * 3];
#define Z8_BR_TELEMETRY (&g_z8_br_test_telemetry)
#define Z8_BR_SCRATCH   (g_z8_br_test_scratch)
#define Z8_BR_ROI       (g_z8_br_test_roi)
#else
#define Z8_BR_TELEMETRY ((z8_br_telemetry_t *)(uintptr_t)Z8_BR_TELEMETRY_VA)
#define Z8_BR_SCRATCH   ((uint8_t *)(uintptr_t)Z8_BR_SCRATCH_VA)
#define Z8_BR_ROI       ((uint8_t *)(uintptr_t)Z8_BR_ROI_VA)
#endif

#ifdef Z8_BR_HOST_TEST
#define Z8_BR_ENTRY z8_bird_refine_selftest_entry
#else
typedef int32_t (*z8_br_entry_fn)(const uint8_t *, uint8_t *, size_t, z8_bird_refine_result_t *);
#define Z8_BR_ENTRY ((z8_br_entry_fn)(uintptr_t)0x40BA0000ull)
#endif

void z8_br_hook_handler(void *result_x20, void *af_state_x19);
void z8_br_hook_trampoline(void) __attribute__((section(".text.entry"), used, noinline));

/* Pure-integer bilinear planar CHW [3][h][w] u8 -> 96x64x3 interleaved RGB. */
int32_t z8_br_crop_planar_chw(const uint8_t *planar, uint32_t w, uint32_t h,
                              const z8_roi_box_t *box, uint8_t *dst_rgb);

#endif
