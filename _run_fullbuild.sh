#!/usr/bin/env bash
set -u
cd "$(dirname "$0")" || exit 1
bash stage_rel0461_p1/r20_clean_build.sh > /tmp/rel0461_fullbuild.log 2>&1
rc=$?
echo "full_build_rc=$rc"
tail -40 /tmp/rel0461_fullbuild.log
exit $rc
