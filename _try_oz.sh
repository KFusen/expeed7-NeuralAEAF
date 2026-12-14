#!/usr/bin/env bash
set -u
cd "$(dirname "$0")" || exit 1
SRC=stage_rel0464_np2k/src
OUT=/tmp/rel0464_oz
mkdir -p "$OUT"
CF=(
  -Oz -std=c11 -ffreestanding -fno-builtin -fno-stack-protector
  -fno-asynchronous-unwind-tables -fno-unwind-tables
  -fno-tree-loop-distribute-patterns -fno-pie -fno-pic
  -fomit-frame-pointer -mgeneral-regs-only -march=armv8-a -mstrict-align
  -Wall -Wextra -ffunction-sections -fdata-sections
  -DZ8P_CARD_SHORT_NAMES=1 -DZ8P_RELEASE_NO_CARD_LOGS=1
  -I../z8_fw_module -I../c_engine -I"$SRC"
)
aarch64-linux-gnu-gcc "${CF[@]}" -fno-tree-forwprop -c "$SRC/z8_probe_b2p.c" \
  -o "$OUT/z8_probe_b2p.o" || exit 1
aarch64-linux-gnu-size -A "$OUT/z8_probe_b2p.o" | awk '/^\.text/ {s+=$2} END {print "oz b2p text", s}'
