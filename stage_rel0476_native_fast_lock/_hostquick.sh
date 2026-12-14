#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
ROOT=../..
OUT=../build_rel0476_native_fast_lock
mkdir -p "$OUT/host_out"
HOST_CF=(
  -O1 -g -std=c11 -D_POSIX_C_SOURCE=199309L -Wall -Wextra
  -DZ8_PROBE_HOST_TEST -DZ8P_L2_MOCK_DDR
  -fsanitize=address,undefined -fno-sanitize-recover=all
  -fno-omit-frame-pointer -I"$ROOT/z8_fw_module" -I"$ROOT/c_engine" -Isrc
  -pthread
)
HOST_SRCS=(
  src/z8_probe.c src/z8_probe_crop.c src/z8_probe_af.c
  src/z8_probe_l2af.c src/z8_probe_b2p.c src/z8_probe_r19.c
  src/z8_probe_ppl.c src/z8_probe_np2k.c
  src/z8_probe_r19_animal.c src/z8_probe_r20.c
  src/z8_probe_static_af.c
  src/z8_probe_blobs.c src/z8_probe_host_tile.c
)
case "${1:-host}" in
  host)
    gcc "${HOST_CF[@]}" -o "$OUT/test_z8_probe_host" \
      src/test_z8_probe_host.c "${HOST_SRCS[@]}" \
      "$ROOT/c_engine/z8ai_infer.c" \
      -DZ8AI_NEON_NAMESPACE src/z8ai_infer_neon.c
    cd ..
    ASAN_OPTIONS=detect_leaks=0 build_rel0476_native_fast_lock/test_z8_probe_host \
      build_rel0476_native_fast_lock/host_out stage_rel0476_native_fast_lock/src/parse_z8br_dump.py \
      python3 stage_rel0476_native_fast_lock/src \
      stage_rel0476_native_fast_lock/src/parse_z8br_crop.py \
      stage_rel0476_native_fast_lock/parse_b2p.py
    ;;
  r20)
    gcc "${HOST_CF[@]}" -o "$OUT/test_z8_probe_r20" \
      src/test_z8_probe_r20.c "${HOST_SRCS[@]}" \
      "$ROOT/c_engine/z8ai_infer.c" \
      -DZ8AI_NEON_NAMESPACE src/z8ai_infer_neon.c
    cd ..
    ASAN_OPTIONS=detect_leaks=1 build_rel0476_native_fast_lock/test_z8_probe_r20
    ;;
esac
