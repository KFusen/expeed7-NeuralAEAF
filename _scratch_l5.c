#include <stdint.h>
#include <stdio.h>
#include <string.h>

extern const unsigned char z8_probe_land5_blob[];
#define L5_BYTES 5936u
int z8ai_infer(const uint8_t *model, size_t model_bytes,
               const uint8_t *in, int32_t *out, void *scratch,
               size_t scratch_bytes, void *log);
int z8ai_infer_guarded(const uint8_t *model, size_t model_bytes,
                       const uint8_t *in, int32_t *out, void *scratch,
                       size_t scratch_bytes, void *log, unsigned flags);

static uint8_t rgb[48u * 48u * 3u];
static uint8_t scratch[65536];

static void print_pts(const char *name, const int32_t *p)
{
    int i;
    printf("%-24s", name);
    for (i = 0; i < 10; i++) printf(" %5d", p[i]);
    printf("\n");
}

static void pat_hband(int period)
{
    unsigned x, y;
    for (y = 0; y < 48; y++)
        for (x = 0; x < 48; x++) {
            unsigned v = ((y / period) & 1u) ? 225u : 25u;
            uint8_t *p = rgb + (y * 48u + x) * 3u;
            p[0] = p[1] = p[2] = (uint8_t)v;
        }
}

static void pat_vband(int period)
{
    unsigned x, y;
    for (y = 0; y < 48; y++)
        for (x = 0; x < 48; x++) {
            unsigned v = ((x / period) & 1u) ? 225u : 25u;
            uint8_t *p = rgb + (y * 48u + x) * 3u;
            p[0] = p[1] = p[2] = (uint8_t)v;
        }
}

int main(int argc, char **argv)
{
    int32_t p[10];
    int rc;
    unsigned i, x, y;

    if (argc > 1) {
        FILE *f = fopen(argv[1], "rb");
        if (!f) { perror("open"); return 1; }
        if (fread(rgb, 1, sizeof(rgb), f) != sizeof(rgb)) { return 2; }
        fclose(f);
        rc = z8ai_infer_guarded(z8_probe_land5_blob, L5_BYTES, rgb, p,
                                scratch, sizeof(scratch), 0, 0u);
        printf("rc=%d\n", rc);
        print_pts(argv[1], p);
        return 0;
    }

    /* flat gray */
    memset(rgb, 128, sizeof(rgb));
    z8ai_infer_guarded(z8_probe_land5_blob, L5_BYTES, rgb, p, scratch,
                       sizeof(scratch), 0, 0u);
    print_pts("flat128", p);

    for (i = 1; i <= 8; i *= 2) {
        pat_hband((int)i);
        z8ai_infer_guarded(z8_probe_land5_blob, L5_BYTES, rgb, p, scratch,
                           sizeof(scratch), 0, 0u);
        char n[32]; snprintf(n, sizeof(n), "hband p=%u", i);
        print_pts(n, p);
        pat_vband((int)i);
        z8ai_infer_guarded(z8_probe_land5_blob, L5_BYTES, rgb, p, scratch,
                           sizeof(scratch), 0, 0u);
        snprintf(n, sizeof(n), "vband p=%u", i);
        print_pts(n, p);
    }

    /* face-ish: bright oval with two dark eye holes */
    memset(rgb, 70, sizeof(rgb));
    for (y = 0; y < 48; y++)
        for (x = 0; x < 48; x++) {
            long dx = (long)x - 24, dy = (long)y - 24;
            uint8_t *p3 = rgb + (y * 48u + x) * 3u;
            if (dx * dx * 3 + dy * dy * 2 < 400) {
                p3[0] = 220; p3[1] = 190; p3[2] = 160;
            }
            /* eyes: two dark horizontal bars around y=20 */
            if (y >= 18 && y <= 22 && ((x >= 10 && x <= 18) ||
                                       (x >= 28 && x <= 36))) {
                p3[0] = 30; p3[1] = 30; p3[2] = 30;
            }
            if (y >= 19 && y <= 20 && ((x >= 9 && x <= 19) ||
                                       (x >= 27 && x <= 37))) {
                p3[0] = 20; p3[1] = 20; p3[2] = 20;
            }
        }
    z8ai_infer_guarded(z8_probe_land5_blob, L5_BYTES, rgb, p, scratch,
                       sizeof(scratch), 0, 0u);
    print_pts("face_oval_eyes", p);

    /* gradient + eye bars */
    for (y = 0; y < 48; y++)
        for (x = 0; x < 48; x++) {
            uint8_t *p3 = rgb + (y * 48u + x) * 3u;
            uint8_t v = (uint8_t)(60 + (x * 3 + y) % 140);
            p3[0] = v; p3[1] = v; p3[2] = v;
            if (y >= 18 && y <= 22 && ((x >= 10 && x <= 18) ||
                                       (x >= 28 && x <= 36))) {
                p3[0] = (uint8_t)(v / 4); p3[1] = (uint8_t)(v / 4);
                p3[2] = (uint8_t)(v / 4);
            }
        }
    z8ai_infer_guarded(z8_probe_land5_blob, L5_BYTES, rgb, p, scratch,
                       sizeof(scratch), 0, 0u);
    print_pts("grad_eye_bars", p);
    return 0;
}
