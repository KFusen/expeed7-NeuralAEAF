#!/usr/bin/env bash
cd "$(dirname "$0")"
export ASAN_OPTIONS=detect_leaks=0
./build_rel0464_np2k/test_z8_probe_af build_rel0464_np2k/af_out \
  stage_rel0464_np2k/src/parse_z8br_af6b.py python3 \
  stage_rel0464_np2k/src/parse_l2af.py
echo "rc=$?"
