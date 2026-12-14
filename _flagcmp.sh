#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
BASE="-Os -std=c11 -ffreestanding -fno-builtin -fno-stack-protector -fno-asynchronous-unwind-tables -fno-unwind-tables -fno-tree-loop-distribute-patterns -fno-pie -fno-pic -fomit-frame-pointer -mgeneral-regs-only -march=armv8-a -mstrict-align -Wall -Wextra -ffunction-sections -fdata-sections -DZ8P_CARD_SHORT_NAMES=1 -DZ8P_RELEASE_NO_CARD_LOGS=1 -I../z8_fw_module -I../c_engine -Istage_rel0457_r1/src"
for extra in \
  "" \
  "-fno-inline" \
  "-fno-ipa-sra" \
  "-fno-tree-dominator-opts" \
  "-fno-if-conversion" \
  "-fno-if-conversion2" \
  "-fno-gcse" \
  "-fno-schedule-insns" \
  "-fno-schedule-insns2" \
  "-fno-tree-ter" \
  "-fno-tree-ccp" \
  "-fno-tree-dse" \
  "-fno-tree-fre" \
  "-fno-reorder-blocks" \
  "-fno-reorder-blocks-and-partition" \
  "-fno-guess-branch-probability" \
  "-fno-ipa-cp" \
  "-fno-ipa-icf" \
  "-fno-strict-aliasing" \
  "-fno-delete-null-pointer-checks" \
  "-fno-tree-vrp" \
  "-fno-tree-scev-cprop" \
  "-fno-loop-optimize" \
  "-fno-move-loop-invariants" \
  "-fno-caller-saves" \
  "-fno-optimize-sibling-calls" \
  "-mno-outline-atomics" \
  "-fno-inline-small-functions" ; do
  aarch64-linux-gnu-gcc $BASE $extra -c stage_rel0457_r1/src/z8_probe_rev.c -o /tmp/rev_flag.o
  sz=$(aarch64-linux-gnu-size /tmp/rev_flag.o | tail -1 | awk '{print $1}')
  printf "%5s  %s\n" "$sz" "${extra:-<none>}"
done
