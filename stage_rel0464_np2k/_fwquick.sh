#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
ROOT=../..
OUT=${1:-/tmp/fw0464}
rm -rf "$OUT"
mkdir -p "$OUT"
CF=(
  -Os -std=c11 -ffreestanding -fno-builtin -fno-stack-protector
  -fno-asynchronous-unwind-tables -fno-unwind-tables
  -fno-tree-loop-distribute-patterns -fno-pie -fno-pic
  -fomit-frame-pointer
  -mgeneral-regs-only -march=armv8-a -mstrict-align -Wall -Wextra
  -ffunction-sections -fdata-sections
  -DZ8P_CARD_SHORT_NAMES=1 -DZ8P_RELEASE_NO_CARD_LOGS=1
  -I"$ROOT/z8_fw_module" -I"$ROOT/c_engine" -Isrc
)
for f in z8_probe.c z8_probe_crop.c z8_probe_af.c z8_probe_l2af.c \
         z8_probe_b2p.c z8_probe_blobs.c z8_probe_r19.c \
         z8_probe_r19_animal.c z8_probe_r20.c z8_probe_static_af.c \
         z8_probe_rev.c z8_probe_ppl.c; do
  extra=()
  if [ "$f" = z8_probe_b2p.c ]; then
    extra=(-fno-tree-forwprop -fno-ipa-modref)
  fi
  aarch64-linux-gnu-gcc "${CF[@]}" "${extra[@]}" -c "src/$f" \
    -o "$OUT/${f%.c}.o"
done
echo "COMPILED $(ls "$OUT" | wc -l) objects"
