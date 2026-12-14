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
for opt in Os Oz O2 O3; do
  aarch64-linux-gnu-gcc "-$opt" "${CF[@]}" -c "$SRC/z8_probe_rev.c" \
    -o "/tmp/rev_$opt.o"
  aarch64-linux-gnu-gcc "-$opt" "${CF[@]}" -c "$SRC/z8_probe_static_af.c" \
    -o "/tmp/sa_$opt.o"
  echo "== $opt =="
  size "/tmp/rev_$opt.o" "/tmp/sa_$opt.o"
done
