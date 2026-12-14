#!/usr/bin/env bash
set -u
cd "$(dirname "$0")" || exit 1
bash stage_rel0464_np2k/r20_clean_build.sh > /tmp/rel0464_fullbuild.log 2>&1
rc=$?
echo "full_build_rc=$rc"
tail -40 /tmp/rel0464_fullbuild.log
exit $rc
