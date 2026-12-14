#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/stage_rel0464_np2k" || exit 1
rm -rf /tmp/rel0464_p1_partC_out
rm -f /tmp/rel0464_p1_partC_card.raw /tmp/rel0464_p1_partC_card-initial-volume.raw /tmp/rel0464_p1_partC_card-after-volume.raw
python3 r20_clean_partC_release_wsl.py \
  --out /tmp/rel0464_p1_partC_out \
  --card /tmp/rel0464_p1_partC_card.raw \
  --fresh-card --seconds 35 \
  --json r20_clean_partC_card.json \
  > /tmp/rel0464_partC.log 2>&1
rc=$?
echo "partC_rc=$rc"
tail -40 /tmp/rel0464_partC.log
exit $rc
