#!/usr/bin/env bash
set -u
cd "$(dirname "$0")" || exit 1
OUT=/tmp/rel0464_quick
SRC=stage_rel0464_np2k/src
mkdir -p "$OUT"
rm -rf "$OUT/host_out" "$OUT/rel_host_out"
mkdir -p "$OUT/host_out" "$OUT/rel_host_out"
ASAN_OPTIONS=detect_leaks=0 "$OUT/test_host" "$OUT/host_out" \
  "$SRC/parse_z8br_dump.py" python3 "$SRC" \
  "$SRC/parse_z8br_crop.py" stage_rel0464_np2k/parse_b2p.py \
  > "$OUT/host_test.log" 2>&1
rc=$?
echo "host_rc=$rc"
tail -12 "$OUT/host_test.log"
ASAN_OPTIONS=detect_leaks=0 "$OUT/test_rel_host" "$OUT/rel_host_out" \
  "$SRC/parse_z8br_dump.py" python3 "$SRC" \
  "$SRC/parse_z8br_crop.py" stage_rel0464_np2k/parse_b2p.py \
  > "$OUT/rel_host_test.log" 2>&1
rc2=$?
echo "rel_host_rc=$rc2"
tail -12 "$OUT/rel_host_test.log"
exit $(( rc != 0 || rc2 != 0 ))
