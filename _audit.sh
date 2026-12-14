#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
SRC=stage_rel0458_r1/src
OUT=build_rel0458_r1
STAGE=stage_rel0458_r1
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
  --json "$OUT/stage_rel0458_r1_asm_audit.json"
python3 "$STAGE/r20_clean_link_audit.py" \
  --bin "$OUT/z8_probe_linked.bin" --link "$OUT/z8_probe_link.json" \
  --json "$OUT/stage_rel0458_r1_link_audit.json"
python3 - "$OUT/stage_rel0458_r1_asm_audit.json" <<'PY'
import json,sys
d=json.load(open(sys.argv[1]))
print('insns',d.get('full_instructions'),'status',d.get('status'))
PY
