#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
SRC=stage_rel0464_np2k/src
OUT=build_rel0464_np2k
STAGE=stage_rel0464_np2k
NCF=(
  -Os -std=c11 -ffreestanding -fno-builtin -fno-stack-protector
  -fno-asynchronous-unwind-tables -fno-unwind-tables
  -fno-tree-loop-distribute-patterns -fno-pie -fno-pic
  -march=armv8-a+simd -fomit-frame-pointer -Wall -Wextra
  -ffunction-sections -fdata-sections
  -DZ8AI_NO_TRACE -DZ8AI_VECTORISED_ONLY
  -I../z8_fw_module -I../c_engine -I"$SRC"
)
aarch64-linux-gnu-gcc "${NCF[@]}" -c "$SRC/z8ai_infer_neon.c" \
  -o "$OUT/z8ai_infer_neon.o"
gcc -I"$SRC" -I../z8_fw_module -I../c_engine "$STAGE/offsets_r20_clean.c" \
  -o "$OUT/offsets_r20_clean"
"$OUT/offsets_r20_clean" --header > "$OUT/z8p_r5_offsets.h"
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
  "$OUT/z8_probe_ppl.o" "$OUT/z8ai_infer_neon.o" \
  "$OUT/z8_probe_blobs.o" "$OUT/z8_probe_hooks.o"
python3 "$SRC/stage4b_link.py" "$OUT/z8_probe_combined.o" \
  --bin "$OUT/z8_probe_linked.bin" --json "$OUT/z8_probe_link.json" \
  --limit 0x40C00000
python3 - "$OUT/z8_probe_link.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
print(f"probe_bytes={d['size']} spare_128k={0x20000 - d['size']}")
PY
