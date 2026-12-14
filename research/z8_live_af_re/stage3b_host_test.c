/* Stage 3B host ASan/UBSan unit test. */
#include "z8_bird_refine_hook.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

z8_br_telemetry_t g_z8_br_test_telemetry;
uint8_t g_z8_br_test_scratch[Z8_BIRD_REFINE_SCRATCH_BYTES];
uint8_t g_z8_br_test_roi[Z8_BIRD_REFINE_IN_W * Z8_BIRD_REFINE_IN_H * 3];

static int read_file(const char *path, void *dst, size_t n)
{
    FILE *f = fopen(path, "rb");
    size_t got;
    if (!f) return -1;
    got = fread(dst, 1, n, f);
    fclose(f);
    return got == n ? 0 : -1;
}

static int failures;
#define CHECK(cond, msg) do { if (!(cond)) { printf("FAIL: %s\n", msg); failures++; } } while (0)

int main(void)
{
    uint8_t result[Z8_BR_RESULT_BYTES];
    uint8_t state[0x800];
    uint8_t before[Z8_BR_RESULT_BYTES];
    uint8_t state_before[sizeof(state)];
    uint8_t *samples;
    uint8_t *expected;
    uint32_t *crcs;
    uint8_t *planar;
    uint8_t *planar_expected;
    uint8_t cropped[96 * 64 * 3];
    z8_roi_box_t box;
    uint32_t i;
    int32_t max_abs = 0;
    int32_t rc;

    samples = malloc(294912);
    expected = malloc(328);
    crcs = malloc(64);
    planar = malloc(294912);
    planar_expected = malloc(18432);
    if (!samples || !expected || !crcs || !planar || !planar_expected) return 2;
    CHECK(read_file("../z8_fw_module/vectors/samples.bin", samples, 294912) == 0, "samples.bin");
    CHECK(read_file("../z8_fw_module/vectors/expected.bin", expected, 328) == 0, "expected.bin");
    CHECK(read_file("../z8_fw_module/vectors/expected_crc.bin", crcs, 64) == 0, "expected_crc.bin");
    CHECK(read_file("stage3b_planar.bin", planar, 294912) == 0, "planar.bin");
    CHECK(read_file("stage3b_planar_expected.bin", planar_expected, 18432) == 0, "planar_expected.bin");

    memset(result, 0, sizeof(result));
    memset(state, 0xA5, sizeof(state));
    result[0x110 + 0x08] = 1;                 /* slot 1 active */
    result[0x110 + 0x14] = 6;                 /* slot 1 class = bird */
    result[0x110 + 0x15] = 0;
    result[0x110 + 0x16] = 0;
    result[0x110 + 0x17] = 0;
    memcpy(before, result, sizeof(result));
    memcpy(state_before, state, sizeof(state));

    memset(&g_z8_br_test_telemetry, 0, sizeof(g_z8_br_test_telemetry));
    g_z8_br_test_telemetry.flags = 0;
    z8_br_hook_handler(result, state);

    CHECK(g_z8_br_test_telemetry.magic == Z8_BR_MAGIC, "magic");
    CHECK(g_z8_br_test_telemetry.version == 1, "version");
    CHECK(g_z8_br_test_telemetry.total_calls == 1, "total_calls");
    CHECK(g_z8_br_test_telemetry.bird_slot_hits == 1, "bird_slot_hits");
    CHECK(g_z8_br_test_telemetry.snapshot_count == 1, "snapshot_count");
    CHECK(g_z8_br_test_telemetry.last_snapshot_crc32 == g_z8_br_test_telemetry.last_snapshot_crc32, "snapshot crc");
    CHECK(g_z8_br_test_telemetry.last_cpacr_el1 == 0x300000, "cpacr host stub");
    CHECK(g_z8_br_test_telemetry.last_current_el == 1, "current EL host stub");
    CHECK(g_z8_br_test_telemetry.reentry_guard == 0, "reentry guard cleared");
    CHECK(memcmp(before, result, sizeof(result)) == 0, "telemetry must not mutate result");
    CHECK(memcmp(state_before, state, sizeof(state)) == 0, "telemetry must not mutate af_state");
    CHECK(memcmp(g_z8_br_test_telemetry.snapshots[0], result, sizeof(result)) == 0, "snapshot content");

    g_z8_br_test_telemetry.flags = Z8_BR_FLAG_INFER;
    g_z8_br_test_telemetry.roi_input_ptr = (uint64_t)(uintptr_t)samples;
    z8_br_hook_handler(result, state);
    CHECK(g_z8_br_test_telemetry.infer_calls == 1, "infer_calls");
    CHECK(g_z8_br_test_telemetry.infer_ok == 1, "infer_ok");
    CHECK(g_z8_br_test_telemetry.last_status == 0, "infer status");
    CHECK(g_z8_br_test_telemetry.last_output_crc32 == crcs[0], "infer CRC");
    for (i = 0; i < 82; ++i) {
        int32_t d = g_z8_br_test_telemetry.infer_result.outputs[i] - ((int32_t *)expected)[i];
        if (d < 0) d = -d;
        if (d > max_abs) max_abs = d;
    }
    CHECK(max_abs == 0, "inference outputs bit-exact");

    box.x0_q16 = 0;
    box.y0_q16 = 0;
    box.x1_q16 = 384 << 16;
    box.y1_q16 = 256 << 16;
    rc = z8_br_crop_planar_chw(planar, 384, 256, &box, cropped);
    CHECK(rc == 0, "planar crop return");
    CHECK(memcmp(cropped, planar_expected, sizeof(cropped)) == 0, "planar crop 0 LSB");

    printf("stage3b host: failures=%d infer_crc=0x%08x max_abs=%d crop_match=%s\n",
           failures, g_z8_br_test_telemetry.last_output_crc32, max_abs,
           memcmp(cropped, planar_expected, sizeof(cropped)) == 0 ? "yes" : "no");
    free(samples); free(expected); free(crcs); free(planar); free(planar_expected);
    return failures ? 1 : 0;
}
