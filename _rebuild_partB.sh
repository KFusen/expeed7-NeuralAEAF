#!/usr/bin/env bash
set -u
cd "$(dirname "$0")" || exit 1
bash stage_rel0464_np2k/r20_clean_partB_build_mock.sh > /tmp/rel0464_mockbuild.log 2>&1
rc=$?
echo "mock_build_rc=$rc"
tail -4 /tmp/rel0464_mockbuild.log
if [ "$rc" != 0 ]; then exit "$rc"; fi
bash _run_partB.sh
exit $?
