#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
SRC=stage_rel0456_r1/src
OUT=build_rel0456_r1
mkdir -p "$OUT"
CF=(
  -Os -std=c11 -ffreestanding -fno-builtin -fno-stack-protector
  -fno-asynchronous-unwind-tables -fno-unwind-tables
  -fno-tree-loop-distribute-patterns -fno-pie -fno-pic
  -mgeneral-regs-only -march=armv8-a -mstrict-align -Wall -Wextra
  -ffunction-sections -fdata-sections
  -DZ8P_CARD_SHORT_NAMES=1 -DZ8P_RELEASE_NO_CARD_LOGS=1
  -I../z8_fw_module -I../c_engine -I"$SRC"
)
for f in z8_probe_static_af.c z8_probe_rev.c; do
  aarch64-linux-gnu-gcc "${CF[@]}" -c "$SRC/$f" -o "$OUT/${f%.c}.o"
done
aarch64-linux-gnu-gcc -I"$OUT" -I"$SRC" -c "$SRC/z8_probe_hooks.S" \
  -o "$OUT/z8_probe_hooks.o"
ls -l "$OUT/z8_probe_static_af.o" "$OUT/z8_probe_rev.o" \
  "$OUT/z8_probe_hooks.o"
aarch64-linux-gnu-objdump -d "$OUT/z8_probe_rev.o" | head -120
echo ---
aarch64-linux-gnu-objdump -d --disassemble=z8_probe_rev_brake_trampoline \
  "$OUT/z8_probe_hooks.o"
