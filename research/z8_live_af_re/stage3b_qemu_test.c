/* Stage 3B freestanding qemu-aarch64 smoke test: trampoline + telemetry. */
#include "z8_bird_refine_hook.h"

z8_br_telemetry_t g_z8_br_test_telemetry;
uint8_t g_z8_br_test_scratch[Z8_BIRD_REFINE_SCRATCH_BYTES];
uint8_t g_z8_br_test_roi[Z8_BIRD_REFINE_IN_W * Z8_BIRD_REFINE_IN_H * 3];

int32_t z8_bird_refine_selftest_entry(const uint8_t *in, uint8_t *scratch,
                                      size_t n, z8_bird_refine_result_t *out)
{
    (void)in; (void)scratch; (void)n; (void)out;
    return -99;
}

extern int z8_test_trampoline_call(void *result, void *state);
extern int qemu_main(void);

int qemu_main(void)
{
    uint8_t result[Z8_BR_RESULT_BYTES];
    uint8_t state[0x80];
    uint8_t before[Z8_BR_RESULT_BYTES];
    uint32_t i;
    for (i = 0; i < sizeof(result); ++i) result[i] = 0;
    for (i = 0; i < sizeof(state); ++i) state[i] = 0xA5;
    result[0x110 + 0x08] = 1;
    result[0x110 + 0x14] = 6;
    for (i = 0; i < sizeof(result); ++i) before[i] = result[i];
    for (i = 0; i < sizeof(g_z8_br_test_telemetry); ++i) ((uint8_t *)&g_z8_br_test_telemetry)[i] = 0;
    if (z8_test_trampoline_call(result, state) != 0) return 1;
    if (g_z8_br_test_telemetry.total_calls != 1) return 2;
    if (g_z8_br_test_telemetry.bird_slot_hits != 1) return 3;
    if (g_z8_br_test_telemetry.snapshot_count != 1) return 4;
    if (g_z8_br_test_telemetry.reentry_guard != 0) return 5;
    for (i = 0; i < sizeof(result); ++i) if (result[i] != before[i]) return 6;
    return 0;
}
