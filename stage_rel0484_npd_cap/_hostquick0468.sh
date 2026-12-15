#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.." || exit 1
SRC=stage_rel0468_np2k_fuse/src
OUT=${1:-/tmp/z8host0468}
EXTRA=${EXTRA:-}
mkdir -p "$OUT" "$OUT/out"
gcc -O1 -g -std=c11 -D_POSIX_C_SOURCE=199309L -Wall -Wextra \
  -DZ8_PROBE_HOST_TEST -DZ8P_L2_MOCK_DDR $EXTRA \
  -fsanitize=address,undefined -fno-sanitize-recover=all \
  -fno-omit-frame-pointer -I../z8_fw_module -I../c_engine -I"$SRC" -pthread \
  -o "$OUT/test_z8_probe_host" \
  "$SRC/test_z8_probe_host.c" \
  "$SRC/z8_probe.c" "$SRC/z8_probe_crop.c" "$SRC/z8_probe_af.c" \
  "$SRC/z8_probe_l2af.c" "$SRC/z8_probe_b2p.c" "$SRC/z8_probe_r19.c" \
  "$SRC/z8_probe_ppl.c" "$SRC/z8_probe_np2k.c" \
  "$SRC/z8_probe_r19_animal.c" "$SRC/z8_probe_r20.c" \
  "$SRC/z8_probe_static_af.c" "$SRC/z8_probe_blobs.c" \
  "$SRC/z8_probe_host_tile.c" \
  ../c_engine/z8ai_infer.c \
  -DZ8AI_NEON_NAMESPACE "$SRC/z8ai_infer_neon.c" \
  > "$OUT/host_build.log" 2>&1 || { tail -100 "$OUT/host_build.log"; exit 1; }
tail -20 "$OUT/host_build.log"
ASAN_OPTIONS=detect_leaks=0 "$OUT/test_z8_probe_host" \
  "$OUT/out" "$SRC/parse_z8br_dump.py" python3 "$SRC" \
  "$SRC/parse_z8br_crop.py" "stage_rel0468_np2k_fuse/parse_b2p.py" \
  > "$OUT/host_test.log" 2>&1
rc=$?
tail -40 "$OUT/host_test.log"
exit $rc
