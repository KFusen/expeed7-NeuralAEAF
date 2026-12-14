#!/usr/bin/env bash
set -eu
cd /mnt/c/Users/chyfa/.gemini/antigravity/scratch/z8-311-expeed7-models/selftrain/z8_probe
gcc -Istage_r19/src -I../z8_fw_module -I../c_engine stage_r19/_tools/off.c -o /tmp/off
/tmp/off
