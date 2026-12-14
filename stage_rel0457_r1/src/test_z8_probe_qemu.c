/*
 * qemu-aarch64 user-mode parity test for the Stage 5A-1 read-only probe.
 *
 * The probe object is built exactly like the firmware image (-O2
 * -mgeneral-regs-only) and is linked against the real NEON kernel object, so
 * this run proves the on-camera code path produces the expected Slim CRC.
 */
#include <stdio.h>
#include <string.h>
#include <stdint.h>

#include "z8_probe.h"
#include "z8ai_infer.h"

extern const unsigned char z8_probe_slim_blob[];
extern const unsigned char z8_probe_tile[];

static uint8_t g_scratch[Z8P_SCRATCH_BYTES];
static int32_t g_out[82];

int main(void)
{
    uint32_t crcslim, tile_crc;
    int rcslim;

    memset(g_scratch, 0, sizeof(g_scratch));
    memset(g_out, 0, sizeof(g_out));
    rcslim = z8ai_infer(z8_probe_slim_blob, Z8P_SLIM_BYTES, z8_probe_tile,
                        g_out, g_scratch, sizeof(g_scratch), NULL);
    crcslim = z8p_crc32(g_out, (uint32_t)sizeof(g_out));
    tile_crc = z8p_crc32(z8_probe_tile, Z8P_TILE_BYTES);

    printf("stage5a1_qemu rcslim=%d crcslim=0x%08X expectedslim=0x%08X "
           "tile_crc=0x%08X logit=%d\n",
           rcslim, crcslim, Z8P_EXPECTED_SLIM_CRC, tile_crc, g_out[0]);
    if (rcslim != 0 || crcslim != Z8P_EXPECTED_SLIM_CRC) return 2;
    if (tile_crc != 0x303A5DD0u) return 3;
    return 0;
}
