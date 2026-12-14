#!/usr/bin/env bash
set -u
cd "$(dirname "$0")" || exit 1
SRC=stage_rel0464_np2k/src
CF=(
  -Os -std=c11 -ffreestanding -fno-builtin -fno-stack-protector
  -fno-asynchronous-unwind-tables -fno-unwind-tables
  -fno-tree-loop-distribute-patterns -fno-pie -fno-pic
  -fomit-frame-pointer -mgeneral-regs-only -march=armv8-a -mstrict-align
  -Wall -Wextra -ffunction-sections -fdata-sections
  -DZ8P_CARD_SHORT_NAMES=1 -DZ8P_RELEASE_NO_CARD_LOGS=1
  -I../z8_fw_module -I../c_engine -I"$SRC"
)
rc=0
for f in z8_probe_r20.c z8_probe_b2p.c z8_probe.c z8_probe_ppl.c; do
  aarch64-linux-gnu-gcc "${CF[@]}" -c "$SRC/$f" -o "/tmp/t_${f%.c}.o" || rc=1
done
echo "syntax_rc=$rc"
exit $rc
