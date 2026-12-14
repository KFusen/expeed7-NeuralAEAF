#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
aarch64-linux-gnu-size build_rel0457_r1/z8_probe_rev.o \
  build_rel0457_r1/z8_probe_static_af.o
grep -E '^(sizeof|r16_brake|r16_rev_)' build_rel0457_r1/offsets.txt
aarch64-linux-gnu-objdump -d \
  --disassemble=z8_probe_rev_brake_trampoline \
  build_rel0457_r1/z8_probe_hooks.o
