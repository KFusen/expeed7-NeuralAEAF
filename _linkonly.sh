#!/usr/bin/env bash
# Fast firmware object build + link (no host tests, no pack) for cave-budget
# iteration inside rel_0458_r1 only.
set -eu
cd "$(dirname "$0")"
SRC=stage_rel0458_r1/src
OUT=build_rel0458_r1
STAGE=stage_rel0458_r1
CARD_DEF=-DZ8P_CARD_SHORT_NAMES=1
REL_DEF=-DZ8P_RELEASE_NO_CARD_LOGS=1
CF=(
  -Os -std=c11 -ffreestanding -fno-builtin -fno-stack-protector
  -fno-asynchronous-unwind-tables -fno-unwind-tables
  -fno-tree-loop-distribute-patterns -fno-pie -fno-pic
  -fomit-frame-pointer
  -mgeneral-regs-only -march=armv8-a -mstrict-align -Wall -Wextra
  -ffunction-sections -fdata-sections
  "$CARD_DEF" "$REL_DEF"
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
mkdir -p "$OUT"
gcc -I"$SRC" -I../z8_fw_module -I../c_engine "$STAGE/offsets_r20_clean.c" \
  -o "$OUT/offsets_r20_clean" || exit 1
"$OUT/offsets_r20_clean" --header > "$OUT/z8p_r5_offsets.h" || exit 1
"$OUT/offsets_r20_clean" > "$OUT/offsets.txt" || exit 1
head -1 "$OUT/offsets.txt"
for f in z8_probe.c z8_probe_crop.c z8_probe_af.c z8_probe_l2af.c \
         z8_probe_b2p.c z8_probe_blobs.c z8_probe_r19.c \
         z8_probe_r19_animal.c z8_probe_r20.c z8_probe_static_af.c \
         z8_probe_rev.c; do
  case "$f" in
    z8_probe_b2p.c) fc=("${CF[@]}" -fno-tree-forwprop) ;;
    *)              fc=("${CF[@]}") ;;
  esac
  aarch64-linux-gnu-gcc "${fc[@]}" -c "$SRC/$f" \
    -o "$OUT/${f%.c}.o" || exit 1
done
aarch64-linux-gnu-gcc "${NCF[@]}" -c "$SRC/z8ai_infer_neon.c" \
  -o "$OUT/z8ai_infer_neon.o" || exit 1
aarch64-linux-gnu-gcc -I"$OUT" -I"$SRC" -c "$SRC/z8_probe_hooks.S" \
  -o "$OUT/z8_probe_hooks.o" || exit 1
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
  "$OUT/z8_probe_blobs.o" "$OUT/z8_probe_hooks.o" || exit 1
python3 "$SRC/stage4b_link.py" "$OUT/z8_probe_combined.o" \
  --bin "$OUT/z8_probe_linked.bin" --json "$OUT/z8_probe_link.json" \
  --limit 0x40BC0000
python3 - "$OUT/z8_probe_link.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
print(f"probe_bytes={d['size']} spare_128k={0x20000 - d['size']} insns={d.get('instructions','?')}")
PY
aarch64-linux-gnu-nm --print-size --size-sort "$OUT/z8_probe_b2p.o" | tail -8
