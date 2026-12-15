#!/usr/bin/env bash
# Build the aarch64 scalar + ARMv8.0 NEON twins under WSL (z8build) and run
# them with qemu-aarch64.  All outputs land in stage_r18_nanobird/build.
set -euo pipefail
STAGE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$STAGE/../.." && pwd)"
ENG="${Z8_C_ENGINE_DIR:-$REPO_ROOT/training/c_engine_legacy}"
NEON="${Z8_NEON_INFER_C:-$REPO_ROOT/training/c_engine_legacy/z8ai_infer_neon.c}"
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
