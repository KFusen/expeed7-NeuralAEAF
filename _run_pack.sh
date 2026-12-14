#!/usr/bin/env bash
set -u
cd "$(dirname "$0")" || exit 1
STAGE=stage_rel0461_p1
OUT=build_rel0461_p1
rm -rf ../../dist-probe-0461-p1
python3 "$STAGE/pack_r20_clean.py" --out-dir ../../dist-probe-0461-p1 \
  > "$OUT/pack.log" 2>&1
rc=$?
echo "pack_rc=$rc"
tail -25 "$OUT/pack.log"
if [ "$rc" != 0 ]; then exit "$rc"; fi
python3 "$STAGE/verify_r20_clean_fw.py" \
  --json "$STAGE/stage_rel0461_p1_verify.json" > "$OUT/verify.log" 2>&1
rc2=$?
echo "verify_rc=$rc2"
tail -30 "$OUT/verify.log"
exit "$rc2"
