#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/stage_rel0464_np2k" || exit 1
python3 r20_clean_partB_el1_wsl_direct.py \
  --out /tmp/rel0464_p1_partB_out \
  --json r20_clean_partB_el1.json \
  --l2-bin r20_clean_partB_Z8BR_L2AF.BIN \
  --af6b-bin r20_clean_partB_AF6B.BIN \
  --b2-bin r20_clean_partB_Z8BR_B2P.BIN \
  > /tmp/rel0464_partB.log 2>&1
rc=$?
echo "partB_rc=$rc"
tail -30 /tmp/rel0464_partB.log
exit $rc
