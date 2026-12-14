#!/usr/bin/env bash
# Quick exact release-object compile+link (same flags as r20_clean_build.sh)
# used only to discover the 04.64.00 probe size before the clean full build.
set -eu
cd "$(dirname "$0")"
SRC=stage_rel0464_np2k/src
OUT=build_rel0464_np2k
STAGE=stage_rel0464_np2k
mkdir -p "$OUT"
gcc -I"$SRC" -I../z8_fw_module -I../c_engine "$STAGE/offsets_r20_clean.c" \
  -o "$OUT/offsets_r20_clean"
"$OUT/offsets_r20_clean" --header > "$OUT/z8p_r5_offsets.h"
"$OUT/offsets_r20_clean" > "$OUT/offsets.txt"
CF=(
  -Os -std=c11 -ffreestanding -fno-builtin -fno-stack-protector
  -fno-asynchronous-unwind-tables -fno-unwind-tables
  -fno-tree-loop-distribute-patterns -fno-pie -fno-pic
  -fomit-frame-pointer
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
         z8_probe_rev.c z8_probe_ppl.c; do
  case "$f" in
    z8_probe_b2p.c) fc=("${CF[@]}" -fno-tree-forwprop -fno-ipa-modref) ;;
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
  "$OUT/z8_probe_ppl.o" "$OUT/z8ai_infer_neon.o" \
  "$OUT/z8_probe_blobs.o" "$OUT/z8_probe_hooks.o"
python3 "$SRC/stage4b_link.py" "$OUT/z8_probe_combined.o" \
  --bin "$OUT/z8_probe_linked.bin" --json "$OUT/z8_probe_link.json" \
  --limit 0x40BC0000
aarch64-linux-gnu-ld -T "$SRC/z8_probe_elf.ld" -o "$OUT/z8_probe.elf" \
  "$OUT/z8_probe_combined.o"
aarch64-linux-gnu-objdump -d "$OUT/z8_probe_combined.o" \
  > "$OUT/z8_probe_full.disasm.txt"
aarch64-linux-gnu-objdump -d "$OUT/z8_probe.elf" \
  > "$OUT/z8_probe_elf.disasm.txt"
aarch64-linux-gnu-objdump -d "$OUT/z8_probe_hooks.o" \
  > "$OUT/z8_probe_hooks.disasm.txt"
python3 "$STAGE/r20_clean_asm_audit.py" --objdir "$OUT" \
  --bin "$OUT/z8_probe_linked.bin" --elf "$OUT/z8_probe.elf" \
  --json "$OUT/stage_rel0464_np2k_asm_audit.json" > "$OUT/asm_audit.log"
python3 "$STAGE/r20_clean_link_audit.py" \
  --bin "$OUT/z8_probe_linked.bin" --link "$OUT/z8_probe_link.json" \
  --json "$OUT/stage_rel0464_np2k_link_audit.json" > "$OUT/link_audit.log"
python3 - "$OUT/z8_probe_link.json" "$OUT/stage_rel0464_np2k_asm_audit.json" <<'PY'
import hashlib, json, sys
link = json.load(open(sys.argv[1]))
asm = json.load(open(sys.argv[2]))
b = open('build_rel0464_np2k/z8_probe_linked.bin','rb').read()
print("PROBE_BYTES=%d" % len(b))
print("PROBE_SPARE=%d" % (0x20000 - len(b)))
print("PROBE_SHA=%s" % hashlib.sha256(b).hexdigest())
print("PROBE_INSNS=%d" % asm["elf"]["instructions"])
print("LINK_SIZE=%d" % link["size"])
PY
