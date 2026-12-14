#!/usr/bin/env bash
cd "$(dirname "$0")"
export ASAN_OPTIONS=detect_leaks=0
./build_rel0459_p1/test_z8_probe_af build_rel0459_p1/af_out \
  stage_rel0459_p1/src/parse_z8br_af6b.py python3 \
  stage_rel0459_p1/src/parse_l2af.py
echo "rc=$?"
