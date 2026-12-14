#!/usr/bin/env bash
set -eu
cd /mnt/c/Users/chyfa/.gemini/antigravity/scratch/z8-311-expeed7-models/selftrain/z8_probe
SRC=stage_r19/src
OUT=/tmp/r19_cc
mkdir -p "$OUT"
CF=(
  -Os -std=c11 -ffreestanding -fno-builtin -fno-stack-protector
  -fno-asynchronous-unwind-tables -fno-unwind-tables
  -fno-tree-loop-distribute-patterns -fno-pie -fno-pic
  -mgeneral-regs-only -march=armv8-a -mstrict-align -Wall -Wextra
  -ffunction-sections -fdata-sections -DZ8P_CARD_SHORT_NAMES=1
  -I../z8_fw_module -I../c_engine -I"$SRC"
)
for f in z8_probe.c z8_probe_crop.c z8_probe_af.c z8_probe_l2af.c \
         z8_probe_b2p.c z8_probe_blobs.c z8_probe_r19.c; do
  echo "== $f"
  aarch64-linux-gnu-gcc "${CF[@]}" -c "$SRC/$f" -o "$OUT/${f%.c}.o"
done
gcc -I"$SRC" -I../z8_fw_module -I../c_engine stage_r19/offsets_r19.c \
  -o "$OUT/offsets_r19"
"$OUT/offsets_r19" --header > "$OUT/z8p_r5_offsets.h"
"$OUT/offsets_r19" | head -40
aarch64-linux-gnu-gcc -I"$OUT" -I"$SRC" -c "$SRC/z8_probe_hooks.S" \
  -o "$OUT/z8_probe_hooks.o"
echo OK
