#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
rm -f stage_r20_clean_verify.json stage_r20_clean_final_checks.json
files=$(grep -RIl -E '0456|04\.55|045600' --exclude-dir='__pycache__' . || true)
for f in $files; do
  sed -i \
    -e 's/rel0456_r1/rel0456_r1/g' \
    -e 's/build_rel0456_r1/build_rel0456_r1/g' \
    -e 's/stage_rel0456_r1/stage_rel0456_r1/g' \
    -e 's/dist-release-0456-r1/dist-release-0456-r1/g' \
    -e 's/Z_8_0456/Z_8_0456/g' \
    -e 's/eg2070_045600/eg2070_045600/g' \
    -e 's/0456r1/0456r1/g' \
    -e 's/04\.55/04.56/g' \
    -e 's/0456/0456/g' \
    "$f"
done
grep -RIn -E '0456|04\.55|045600' --exclude-dir='__pycache__' . | head -40 || true
