#!/usr/bin/env bash
cd /mnt/c/Users/chyfa/.gemini/antigravity/scratch/z8-311-expeed7-models/selftrain/z8_probe
bash stage_r19/stage_r19_build.sh > /tmp/final_build.log 2>&1
echo "build_rc=$?"
tail -4 /tmp/final_build.log
python3 stage_r19/stage_r19_final_checks.py > /tmp/final_checks.log 2>&1
echo "final_rc=$?"
tail -10 /tmp/final_checks.log
