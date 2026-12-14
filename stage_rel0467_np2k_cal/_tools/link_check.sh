#!/usr/bin/env bash
set -eu
cd /mnt/c/Users/chyfa/.gemini/antigravity/scratch/z8-311-expeed7-models/selftrain/z8_probe
SRC=stage_r19/src
OUT=/tmp/r19_cc
aarch64-linux-gnu-ld -r --gc-sections -u z8_probe_entry \
  -u z8_probe_result_trampoline -u z8_probe_publish_trampoline \
  -u z8_probe_spawn_trampoline -u z8_probe_deadband_trampoline \
  -u z8_probe_mode_tap_trampoline -u z8_probe_cand_tap_trampoline \
  -u z8_probe_r19_vote_trampoline -u z8_probe_r19_err_trampoline \
  -o "$OUT/z8_probe_combined.o" \
  "$OUT/z8_probe.o" "$OUT/z8_probe_crop.o" "$OUT/z8_probe_af.o" \
  "$OUT/z8_probe_l2af.o" "$OUT/z8_probe_b2p.o" "$OUT/z8_probe_r19.o" \
  "$OUT/z8ai_infer_neon.o" "$OUT/z8_probe_blobs.o" \
  "$OUT/z8_probe_hooks.o" 2>/dev/null || {
    aarch64-linux-gnu-gcc -Os -std=c11 -ffreestanding -fno-builtin \
      -fno-stack-protector -fno-asynchronous-unwind-tables -fno-unwind-tables \
      -fno-tree-loop-distribute-patterns -fno-pie -fno-pic \
      -march=armv8-a+simd -fomit-frame-pointer -ffunction-sections \
      -fdata-sections -DZ8AI_NO_TRACE -DZ8AI_VECTORISED_ONLY \
      -I../z8_fw_module -I../c_engine -I"$SRC" \
      -c "$SRC/z8ai_infer_neon.c" -o "$OUT/z8ai_infer_neon.o"
    aarch64-linux-gnu-ld -r --gc-sections -u z8_probe_entry \
      -u z8_probe_result_trampoline -u z8_probe_publish_trampoline \
      -u z8_probe_spawn_trampoline -u z8_probe_deadband_trampoline \
      -u z8_probe_mode_tap_trampoline -u z8_probe_cand_tap_trampoline \
      -u z8_probe_r19_vote_trampoline -u z8_probe_r19_err_trampoline \
      -o "$OUT/z8_probe_combined.o" \
      "$OUT/z8_probe.o" "$OUT/z8_probe_crop.o" "$OUT/z8_probe_af.o" \
      "$OUT/z8_probe_l2af.o" "$OUT/z8_probe_b2p.o" "$OUT/z8_probe_r19.o" \
      "$OUT/z8ai_infer_neon.o" "$OUT/z8_probe_blobs.o" \
      "$OUT/z8_probe_hooks.o"
  }
python3 "$SRC/stage4b_link.py" "$OUT/z8_probe_combined.o" \
  --bin "$OUT/z8_probe_linked.bin" --json "$OUT/z8_probe_link.json" \
  --limit 0x40BC0000
ls -l "$OUT/z8_probe_linked.bin"
python3 - "$OUT/z8_probe_link.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
print("size", d["size"], "spare", 0x20000 - d["size"])
for s in ("z8_probe_r19_vote_trampoline", "z8_probe_r19_err_trampoline",
          "z8p_r19_grid_vote", "z8p_r19_err_coast",
          "z8p_r19_animal_cpu0", "z8p_r19_animal_try_apply"):
    print(s, d["symbols"].get(s))
PY
