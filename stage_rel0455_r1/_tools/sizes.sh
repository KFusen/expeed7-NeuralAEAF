#!/usr/bin/env bash
set -eu
cd /mnt/c/Users/chyfa/.gemini/antigravity/scratch/z8-311-expeed7-models/selftrain/z8_probe
aarch64-linux-gnu-nm --print-size --size-sort --radix=d /tmp/r19_cc/z8_probe_combined.o \
  | tail -45
