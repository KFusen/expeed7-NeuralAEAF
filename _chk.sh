#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
SRC=stage_rel0458_r1/src
OUT=build_rel0458_r1/chk
mkdir -p "$OUT"
CF=(
  -Os -std=c11 -ffreestanding -fno-builtin -fno-stack-protector
  -fno-asynchronous-unwind-tables -fno-unwind-tables
  -fno-tree-loop-distribute-patterns -fno-pie -fno-pic
  -fomit-frame-pointer
  -mgeneral-regs-only -march=armv8-a -mstrict-align -Wall -Wextra
  -ffunction-sections -fdata-sections
  -DZ8P_CARD_SHORT_NAMES=1 -DZ8P_RELEASE_NO_CARD_LOGS=1
  -I../z8_fw_module -I../c_engine -I"$SRC"
)
aarch64-linux-gnu-gcc "${CF[@]}" -fno-tree-forwprop -c "$SRC/z8_probe_b2p.c" -o "$OUT/b2p.o"
aarch64-linux-gnu-gcc "${CF[@]}" -c "$SRC/z8_probe_r19.c" -o "$OUT/r19.o"
echo COMPILE_OK
