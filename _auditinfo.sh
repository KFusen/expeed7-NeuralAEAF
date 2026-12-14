#!/usr/bin/env bash
cd /mnt/c/Users/chyfa/.gemini/antigravity/scratch/z8-311-expeed7-models/selftrain/rel_0464_np2k/build_rel0464_np2k || exit 1
sha256sum z8_probe_linked.bin
python3 - <<'PY'
import json
a = json.load(open('stage_rel0464_np2k_asm_audit.json'))
print('asm keys', sorted(a.keys()))
print('full_instructions', a.get('full_instructions'))
l = json.load(open('stage_rel0464_np2k_link_audit.json'))
print('link keys', sorted(l.keys()))
print(json.dumps(l, indent=1)[:1500])
PY
