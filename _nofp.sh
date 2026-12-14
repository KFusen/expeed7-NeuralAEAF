#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
SRC=stage_rel0456_r1/src
CF=(-Os -std=c11 -ffreestanding -fno-builtin -fno-stack-protector
  -fno-asynchronous-unwind-tables -fno-unwind-tables
  -fno-tree-loop-distribute-patterns -fno-pie -fno-pic
  -mgeneral-regs-only -march=armv8-a -mstrict-align -Wall -Wextra
  -ffunction-sections -fdata-sections
  -DZ8P_CARD_SHORT_NAMES=1 -DZ8P_RELEASE_NO_CARD_LOGS=1
  -I../z8_fw_module -I../c_engine -I"$SRC")
aarch64-linux-gnu-gcc "${CF[@]}" -fomit-frame-pointer \
  -c "$SRC/z8_probe_rev.c" -o /tmp/rev_nofp.o
aarch64-linux-gnu-gcc "${CF[@]}" -fomit-frame-pointer \
  -c "$SRC/z8_probe_static_af.c" -o /tmp/sa_nofp.o
size /tmp/rev_nofp.o /tmp/sa_nofp.o
aarch64-linux-gnu-objdump -d /tmp/rev_nofp.o | head -30
