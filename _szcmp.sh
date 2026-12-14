#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
rm -rf /tmp/szcmp
mkdir -p /tmp/szcmp/Os /tmp/szcmp/Oz
for opt in Os Oz; do
  d=/tmp/szcmp/$opt
  for f in z8_probe.c z8_probe_crop.c z8_probe_af.c z8_probe_l2af.c \
           z8_probe_b2p.c z8_probe_blobs.c z8_probe_r19.c \
           z8_probe_r19_animal.c z8_probe_r20.c z8_probe_static_af.c \
           z8_probe_rev.c; do
    extra=""
    case "$f" in z8_probe_b2p.c) extra="-fno-tree-forwprop" ;; esac
    aarch64-linux-gnu-gcc "-$opt" -std=c11 -ffreestanding -fno-builtin \
      -fno-stack-protector -fno-asynchronous-unwind-tables -fno-unwind-tables \
      -fno-tree-loop-distribute-patterns -fno-pie -fno-pic \
      -fomit-frame-pointer -mgeneral-regs-only -march=armv8-a -mstrict-align \
      -Wall -Wextra -ffunction-sections -fdata-sections \
      -DZ8P_CARD_SHORT_NAMES=1 -DZ8P_RELEASE_NO_CARD_LOGS=1 \
      -I../z8_fw_module -I../c_engine -Istage_rel0457_r1/src $extra \
      -c "stage_rel0457_r1/src/$f" -o "$d/${f%.c}.o"
  done
done
echo "file Os Oz"
for f in /tmp/szcmp/Os/*.o; do
  b=$(basename "$f")
  os=$(aarch64-linux-gnu-size "$f" | tail -1 | awk '{print $1}')
  oz=$(aarch64-linux-gnu-size "/tmp/szcmp/Oz/$b" | tail -1 | awk '{print $1}')
  printf "%-32s %6s %6s\n" "$b" "$os" "$oz"
done
