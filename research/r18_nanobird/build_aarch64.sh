#!/usr/bin/env bash
# Build the aarch64 scalar + ARMv8.0 NEON twins under WSL (z8build) and run
# them with qemu-aarch64.  All outputs land in stage_r18_nanobird/build.
set -euo pipefail
STAGE=/mnt/c/Users/chyfa/.gemini/antigravity/scratch/z8-311-expeed7-models/selftrain/stage_r18_nanobird
ENG=/mnt/c/Users/chyfa/.gemini/antigravity/scratch/z8-311-expeed7-models/selftrain/c_engine
NEON=/mnt/c/Users/chyfa/.gemini/antigravity/scratch/z8-311-expeed7-models/selftrain/z8_probe/stage_r16/src/z8ai_infer_neon.c
cd "$STAGE"
mkdir -p build/aarch64

CFLAGS="-O2 -std=c11 -D_GNU_SOURCE -Wall -Wextra -I$ENG -I$STAGE/c_src"
aarch64-linux-gnu-gcc $CFLAGS -c "$ENG/z8ai_infer.c" -o build/aarch64/scalar.o
aarch64-linux-gnu-gcc $CFLAGS -DZ8AI_NEON_NAMESPACE -c "$NEON" -o build/aarch64/neon.o
aarch64-linux-gnu-gcc $CFLAGS -DHAVE_NEON_TWIN -c c_src/nb_parity.c -o build/aarch64/parity.o
aarch64-linux-gnu-gcc $CFLAGS -DHAVE_NEON_TWIN -c c_src/nb_bench.c -o build/aarch64/bench.o
aarch64-linux-gnu-gcc -static build/aarch64/scalar.o build/aarch64/neon.o build/aarch64/parity.o \
    -o build/nb_parity_aarch64
aarch64-linux-gnu-gcc -static build/aarch64/scalar.o build/aarch64/neon.o build/aarch64/bench.o \
    -o build/nb_bench_aarch64
echo BUILD_AARCH64_OK
