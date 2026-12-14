#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
OUT=build_rel0455_r1
SRC=stage_rel0455_r1/src
CF=(
  -Os -std=c11 -ffreestanding -fno-builtin -fno-stack-protector
  -fno-asynchronous-unwind-tables -fno-unwind-tables
  -fno-tree-loop-distribute-patterns -fno-pie -fno-pic
  -mgeneral-regs-only -march=armv8-a -mstrict-align -Wall -Wextra
  -ffunction-sections -fdata-sections
  -DZ8P_CARD_SHORT_NAMES=1 -DZ8P_RELEASE_NO_CARD_LOGS=1
  -I../z8_fw_module -I../c_engine -I"$SRC"
)
aarch64-linux-gnu-gcc "${CF[@]}" -c "$SRC/z8_probe_static_af.c" \
  -o "$OUT/z8_probe_static_af.o"
aarch64-linux-gnu-gcc -I"$OUT" -I"$SRC" -c "$SRC/z8_probe_hooks.S" \
  -o "$OUT/z8_probe_hooks.o"
aarch64-linux-gnu-ld -r --gc-sections -u z8_probe_entry \
  -u z8_probe_result_trampoline -u z8_probe_publish_trampoline \
  -u z8_probe_spawn_trampoline -u z8_probe_static_servo_trampoline \
  -u z8_probe_mode_tap_trampoline -u z8_probe_cand_tap_trampoline \
  -u z8_probe_r19_vote_trampoline -u z8_probe_r19_err_trampoline \
  -o "$OUT/z8_probe_combined.o" \
  "$OUT/z8_probe.o" "$OUT/z8_probe_crop.o" "$OUT/z8_probe_af.o" \
  "$OUT/z8_probe_l2af.o" "$OUT/z8_probe_b2p.o" "$OUT/z8_probe_r19.o" \
  "$OUT/z8_probe_r19_animal.o" "$OUT/z8_probe_r20.o" \
  "$OUT/z8_probe_static_af.o" \
  "$OUT/z8ai_infer_neon.o" \
  "$OUT/z8_probe_blobs.o" "$OUT/z8_probe_hooks.o"
python3 "$SRC/stage4b_link.py" "$OUT/z8_probe_combined.o" \
  --bin "$OUT/z8_probe_linked.bin" --json "$OUT/z8_probe_link.json" \
  --limit 0x40BC0000
ls -l "$OUT/z8_probe_linked.bin"
