#!/usr/bin/env bash
cd "$(dirname "$0")"
export ASAN_OPTIONS=detect_leaks=0
rm -rf build_rel0464_np2k/host_out
mkdir -p build_rel0464_np2k/host_out
./build_rel0464_np2k/test_z8_probe_host build_rel0464_np2k/host_out \
  stage_rel0464_np2k/src/parse_z8br_dump.py python3 stage_rel0464_np2k/src \
  stage_rel0464_np2k/src/parse_z8br_crop.py stage_rel0464_np2k/parse_b2p.py \
  ../artifacts > build_rel0464_np2k/host_test_quick.log 2>&1
echo "rc=$?"
tail -20 build_rel0464_np2k/host_test_quick.log
