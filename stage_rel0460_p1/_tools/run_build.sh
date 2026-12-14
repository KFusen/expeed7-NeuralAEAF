#!/usr/bin/env bash
cd /mnt/c/Users/chyfa/.gemini/antigravity/scratch/z8-311-expeed7-models/selftrain/z8_probe
bash stage_r19/stage_r19_build.sh > /tmp/build_full.log 2>&1
echo "rc=$?"
tail -4 /tmp/build_full.log
