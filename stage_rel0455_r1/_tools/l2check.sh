#!/usr/bin/env bash
set -eu
cd /mnt/c/Users/chyfa/.gemini/antigravity/scratch/z8-311-expeed7-models/selftrain/z8_probe
python3 stage_r19/src/parse_l2af.py stage_r19/stage_r19_partC_Z8BR_L2AF.BIN --json /tmp/l2b.json --allow-unresolved > /tmp/l2b.log 2>&1 || true
grep -a verdict /tmp/l2b.log | head -2
python3 - <<'PY'
import json
d = json.load(open('/tmp/l2b.json'))
print('check=', d['checks'].get('table09_snapshot_patched'))
print('mismatch0=', (d.get('table09_snapshot_mismatches') or [])[:1])
print('cntvct0=', d['snapshots'][0]['cntvct'])
PY
