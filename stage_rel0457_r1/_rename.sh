#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
rm -f stage_r20_clean_verify.json stage_r20_clean_final_checks.json
files=$(grep -RIl -E '0457|04\.55|045700' --exclude-dir='__pycache__' . || true)
for f in $files; do
  sed -i \
    -e 's/rel0457_r1/rel0457_r1/g' \
    -e 's/build_rel0457_r1/build_rel0457_r1/g' \
    -e 's/stage_rel0457_r1/stage_rel0457_r1/g' \
    -e 's/dist-release-0457-r1/dist-release-0457-r1/g' \
    -e 's/Z_8_0457/Z_8_0457/g' \
    -e 's/eg2070_045700/eg2070_045700/g' \
    -e 's/0457r1/0457r1/g' \
    -e 's/04\.55/04.57/g' \
    -e 's/0457/0457/g' \
    "$f"
done
grep -RIn -E '0457|04\.55|045700' --exclude-dir='__pycache__' . | head -40 || true
