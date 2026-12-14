#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
SRC=stage_rel0456_r1/src
CF=(-std=c11 -ffreestanding -fno-builtin -fno-stack-protector
  -fno-asynchronous-unwind-tables -fno-unwind-tables
  -fno-tree-loop-distribute-patterns -fno-pie -fno-pic
  -mgeneral-regs-only -march=armv8-a -mstrict-align -Wall -Wextra
  -ffunction-sections -fdata-sections
  -DZ8P_CARD_SHORT_NAMES=1 -DZ8P_RELEASE_NO_CARD_LOGS=1
  -I../z8_fw_module -I../c_engine -I"$SRC")
for f in z8_probe.c z8_probe_crop.c z8_probe_af.c z8_probe_l2af.c \
         z8_probe_b2p.c z8_probe_blobs.c z8_probe_r19.c \
         z8_probe_r19_animal.c z8_probe_r20.c z8_probe_static_af.c \
         z8_probe_rev.c; do
  aarch64-linux-gnu-gcc -Os "${CF[@]}" -c "$SRC/$f" -o "/tmp/a_$f.o" 2>/dev/null
  aarch64-linux-gnu-gcc -Oz "${CF[@]}" -c "$SRC/$f" -o "/tmp/b_$f.o" 2>/dev/null
  a=$(aarch64-linux-gnu-size "/tmp/a_$f.o" | awk 'NR==2{print $1}')
  b=$(aarch64-linux-gnu-size "/tmp/b_$f.o" | awk 'NR==2{print $1}')
  echo "$f Os=$a Oz=$b diff=$((b-a))"
done
