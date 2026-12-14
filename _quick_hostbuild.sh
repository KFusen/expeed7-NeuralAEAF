#!/usr/bin/env bash
set -u
cd "$(dirname "$0")" || exit 1
SRC=stage_rel0464_np2k/src
OUT=/tmp/rel0464_quick
mkdir -p "$OUT"
HOST_CF=(
  -O1 -g -std=c11 -D_POSIX_C_SOURCE=199309L -Wall -Wextra
  -DZ8_PROBE_HOST_TEST -DZ8P_L2_MOCK_DDR
  -fsanitize=address,undefined -fno-sanitize-recover=all
  -fno-omit-frame-pointer -I../z8_fw_module -I../c_engine -I"$SRC" -pthread
)
HOST_SRCS=(
  "$SRC/z8_probe.c" "$SRC/z8_probe_crop.c" "$SRC/z8_probe_af.c"
  "$SRC/z8_probe_l2af.c" "$SRC/z8_probe_b2p.c" "$SRC/z8_probe_r19.c"
  "$SRC/z8_probe_ppl.c"
  "$SRC/z8_probe_r19_animal.c" "$SRC/z8_probe_r20.c"
  "$SRC/z8_probe_static_af.c"
  "$SRC/z8_probe_blobs.c" "$SRC/z8_probe_host_tile.c"
)
gcc "${HOST_CF[@]}" -o "$OUT/test_host" \
  "$SRC/test_z8_probe_host.c" "${HOST_SRCS[@]}" \
  ../c_engine/z8ai_infer.c \
  -DZ8AI_NEON_NAMESPACE "$SRC/z8ai_infer_neon.c" \
  > "$OUT/host_build.log" 2>&1 || { tail -40 "$OUT/host_build.log"; exit 1; }
echo "host build ok"
gcc "${HOST_CF[@]}" -o "$OUT/test_r20" \
  "$SRC/test_z8_probe_r20.c" "${HOST_SRCS[@]}" \
  ../c_engine/z8ai_infer.c \
  -DZ8AI_NEON_NAMESPACE "$SRC/z8ai_infer_neon.c" \
  > "$OUT/r20_build.log" 2>&1 || { tail -40 "$OUT/r20_build.log"; exit 1; }
echo "r20 build ok"
gcc "${HOST_CF[@]}" -DZ8P_RELEASE_NO_CARD_LOGS=1 -o "$OUT/test_rel_host" \
  "$SRC/test_z8_probe_host.c" "${HOST_SRCS[@]}" \
  ../c_engine/z8ai_infer.c \
  -DZ8AI_NEON_NAMESPACE "$SRC/z8ai_infer_neon.c" \
  > "$OUT/rel_host_build.log" 2>&1 || { tail -40 "$OUT/rel_host_build.log"; exit 1; }
echo "rel host build ok"
wc -l "$OUT"/*.log
