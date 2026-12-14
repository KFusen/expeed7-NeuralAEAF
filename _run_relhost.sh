#!/usr/bin/env bash
cd "$(dirname "$0")"
export ASAN_OPTIONS=detect_leaks=0
rm -rf build_rel0463_p1/rel_host_out
mkdir -p build_rel0463_p1/rel_host_out
./build_rel0463_p1/test_z8_probe_rel_host build_rel0463_p1/rel_host_out \
  stage_rel0463_p1/src/parse_z8br_dump.py python3 stage_rel0463_p1/src \
  stage_rel0463_p1/src/parse_z8br_crop.py stage_rel0463_p1/parse_b2p.py \
  ../artifacts > build_rel0463_p1/rel_host_test_quick.log 2>&1
echo "relhost rc=$?"
tail -14 build_rel0463_p1/rel_host_test_quick.log
