#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
SRC=stage_rel0457_r1/src
OUT=build_rel0457_r1
mkdir -p "$OUT"
CF=(
  -Os -std=c11 -ffreestanding -fno-builtin -fno-stack-protector
  -fno-asynchronous-unwind-tables -fno-unwind-tables
  -fno-tree-loop-distribute-patterns -fno-pie -fno-pic
  -fomit-frame-pointer -fno-guess-branch-probability
  -mgeneral-regs-only -march=armv8-a -mstrict-align -Wall -Wextra
  -ffunction-sections -fdata-sections
  -DZ8P_CARD_SHORT_NAMES=1 -DZ8P_RELEASE_NO_CARD_LOGS=1
  -I../z8_fw_module -I../c_engine -I"$SRC"
)
NCF=(
  -Os -std=c11 -ffreestanding -fno-builtin -fno-stack-protector
  -fno-asynchronous-unwind-tables -fno-unwind-tables
  -fno-tree-loop-distribute-patterns -fno-pie -fno-pic
  -march=armv8-a+simd -fomit-frame-pointer -Wall -Wextra
  -ffunction-sections -fdata-sections
  -DZ8AI_NO_TRACE -DZ8AI_VECTORISED_ONLY
  -I../z8_fw_module -I../c_engine -I"$SRC"
)
for f in z8_probe.c z8_probe_crop.c z8_probe_af.c z8_probe_l2af.c \
         z8_probe_b2p.c z8_probe_blobs.c z8_probe_r19.c \
         z8_probe_r19_animal.c z8_probe_r20.c z8_probe_static_af.c \
         z8_probe_rev.c; do
  case "$f" in
    z8_probe_b2p.c) fc=("${CF[@]}" -fno-tree-forwprop -fno-tree-vrp) ;;
    z8_probe_crop.c) fc=("${CF[@]}" -fno-tree-dominator-opts) ;;
    z8_probe_l2af.c) fc=("${CF[@]}" -fno-tree-vrp) ;;
    z8_probe_r20.c) fc=("${CF[@]}" -fno-tree-vrp) ;;
    z8_probe_r19.c) fc=("${CF[@]}" -fno-tree-dominator-opts) ;;
    z8_probe_r19_animal.c) fc=("${CF[@]}" -fno-tree-dominator-opts) ;;
    z8_probe_static_af.c) fc=("${CF[@]}" -fno-tree-vrp) ;;
    z8_probe_rev.c) fc=("${CF[@]}" -fno-tree-dominator-opts) ;;
    *)              fc=("${CF[@]}") ;;
  esac
  aarch64-linux-gnu-gcc "${fc[@]}" -c "$SRC/$f" -o "$OUT/${f%.c}.o"
done
aarch64-linux-gnu-gcc "${NCF[@]}" -c "$SRC/z8ai_infer_neon.c" \
  -o "$OUT/z8ai_infer_neon.o"
aarch64-linux-gnu-gcc -I"$OUT" -I"$SRC" -c "$SRC/z8_probe_hooks.S" \
  -o "$OUT/z8_probe_hooks.o"
aarch64-linux-gnu-ld -r --gc-sections -u z8_probe_entry \
  -u z8_probe_result_trampoline -u z8_probe_publish_trampoline \
  -u z8_probe_spawn_trampoline -u z8_probe_static_servo_trampoline \
  -u z8_probe_rev_brake_trampoline \
  -u z8_probe_mode_tap_trampoline -u z8_probe_cand_tap_trampoline \
  -u z8_probe_r19_vote_trampoline -u z8_probe_r19_err_trampoline \
  -o "$OUT/z8_probe_combined.o" \
  "$OUT/z8_probe.o" "$OUT/z8_probe_crop.o" "$OUT/z8_probe_af.o" \
  "$OUT/z8_probe_l2af.o" "$OUT/z8_probe_b2p.o" "$OUT/z8_probe_r19.o" \
  "$OUT/z8_probe_r19_animal.o" "$OUT/z8_probe_r20.o" \
  "$OUT/z8_probe_static_af.o" "$OUT/z8_probe_rev.o" \
  "$OUT/z8ai_infer_neon.o" \
  "$OUT/z8_probe_blobs.o" "$OUT/z8_probe_hooks.o"
python3 "$SRC/stage4b_link.py" "$OUT/z8_probe_combined.o" \
  --bin "$OUT/z8_probe_linked.bin" --json "$OUT/z8_probe_link.json" \
  --limit 0x40BC0000
python3 - "$OUT/z8_probe_link.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
print(f"probe_bytes={d['size']} spare_128k={0x20000 - d['size']}")
PY
