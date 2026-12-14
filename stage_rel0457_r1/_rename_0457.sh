#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
# 04.56.00 -> 04.57.00 textual rename inside the isolated clone only.
files=$(find . -type f \( -name '*.py' -o -name '*.sh' -o -name '*.c' \
  -o -name '*.h' -o -name '*.S' -o -name '*.md' \) \
  -not -name '_rename_0457.sh' -not -path './__pycache__/*')
for f in $files; do
  sed -i \
    -e 's/rel0456_r1/rel0457_r1/g' \
    -e 's/build_rel0456_r1/build_rel0457_r1/g' \
    -e 's/stage_rel0456_r1/stage_rel0457_r1/g' \
    -e 's/dist-release-0456-r1/dist-release-0457-r1/g' \
    -e 's/Z_8_0456/Z_8_0457/g' \
    -e 's/eg2070_045600/eg2070_045700/g' \
    -e 's/eg2070_0456r1/eg2070_0457r1/g' \
    -e 's/0456r1/0457r1/g' \
    -e 's/REL0456_R1/REL0457_R1/g' \
    -e 's/REL0456-R1/REL0457-R1/g' \
    -e 's/04\.56\.00/04.57.00/g' \
    -e 's/C 4\.56/C 4.57/g' \
    -e 's/04\.56/04.57/g' \
    -e 's/0456/0457/g' \
    "$f"
done
echo "remaining 0456/04.56 refs:"
grep -RIn -E '0456|04\.56' --include='*.py' --include='*.sh' \
  --include='*.c' --include='*.h' --include='*.S' --include='*.md' . \
  --exclude='_rename_0457.sh' | head -20 || true
