#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
BASE="-Os -std=c11 -ffreestanding -fno-builtin -fno-stack-protector -fno-asynchronous-unwind-tables -fno-unwind-tables -fno-tree-loop-distribute-patterns -fno-pie -fno-pic -fomit-frame-pointer -mgeneral-regs-only -march=armv8-a -mstrict-align -Wno-unused-function -ffunction-sections -fdata-sections -DZ8P_CARD_SHORT_NAMES=1 -DZ8P_RELEASE_NO_CARD_LOGS=1 -I../z8_fw_module -I../c_engine -Istage_rel0457_r1/src -fno-guess-branch-probability"
for f in z8_probe.c z8_probe_af.c z8_probe_l2af.c z8_probe_b2p.c \
         z8_probe_r19.c z8_probe_static_af.c z8_probe_rev.c; do
  ex=""
  case "$f" in z8_probe_b2p.c) ex="-fno-tree-forwprop" ;; esac
  aarch64-linux-gnu-gcc $BASE $ex -c "stage_rel0457_r1/src/$f" -o /tmp/f0.o
  s0=$(aarch64-linux-gnu-size /tmp/f0.o | tail -1 | awk '{print $1}')
  line="$f base=$s0"
  for extra in "-fno-tree-dominator-opts" "-fno-tree-fre" "-fno-tree-vrp" \
               "-fno-tree-ter" "-fno-tree-dse" "-fno-tree-ccp" "-fno-ipa-sra" \
               "-fno-optimize-sibling-calls"; do
    aarch64-linux-gnu-gcc $BASE $ex $extra -c "stage_rel0457_r1/src/$f" -o /tmp/f1.o
    s1=$(aarch64-linux-gnu-size /tmp/f1.o | tail -1 | awk '{print $1}')
    line="$line ${extra#-fno-}=$s1"
  done
  echo "$line"
done
