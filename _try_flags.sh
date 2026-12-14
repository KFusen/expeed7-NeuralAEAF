#!/usr/bin/env bash
set -u
cd "$(dirname "$0")" || exit 1
SRC=stage_rel0464_np2k/src
OUT=/tmp/rel0464_flags
mkdir -p "$OUT"
BASE=(
  -Os -std=c11 -ffreestanding -fno-builtin -fno-stack-protector
  -fno-asynchronous-unwind-tables -fno-unwind-tables
  -fno-tree-loop-distribute-patterns -fno-pie -fno-pic
  -fomit-frame-pointer -mgeneral-regs-only -march=armv8-a -mstrict-align
  -ffunction-sections -fdata-sections
  -DZ8P_CARD_SHORT_NAMES=1 -DZ8P_RELEASE_NO_CARD_LOGS=1
  -I../z8_fw_module -I../c_engine -I"$SRC"
)
try() {
  name=$1; shift
  aarch64-linux-gnu-gcc "${BASE[@]}" -fno-tree-forwprop "$@" \
    -c "$SRC/z8_probe_b2p.c" -o "$OUT/$name.o" 2>/dev/null || { echo "$name FAIL"; return; }
  aarch64-linux-gnu-size -A "$OUT/$name.o" | \
    awk -v n="$name" '/^\.text/ {s+=$2} END {print n, s}'
}
try base
try nosra -fno-ipa-sra
try noinline_small -fno-inline-small-functions
try nogcse -fno-gcse
try notreevrp -fno-tree-vrp
try nodce -fno-tree-dce
try noreassoc -fno-tree-reassoc
try nosink -fno-tree-sink
try nodse -fno-tree-dse
