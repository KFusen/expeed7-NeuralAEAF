#!/usr/bin/env bash
# 05.29.00 NPD-Shadow: C 4.83 clean-daily + live 4x4 16-window Batch-8 NEON
# Neural PDAF Shadow Mode (read-only Hook #14, Z8NPDSHD.BIN).
#
# Built cleanly on top of C 4.83 / C 4.84:
#   * ALL 13 C 4.83 hooks and ALL C 4.83 People/Bird AF & tracking behavior
#     stay 100% intact; Hook #14 (0x40E2C1A4 -> z8_probe_npd_trampoline) is
#     a 100% read-only observer with full q0..q31 + fpsr/fpcr save/restore;
#   * legacy Z8BRPPL.BIN / Z8BR_BOOT / Z8BR_AF6B / Z8BRL2 / Z8BR_B2P writers
#     stay compiled out (Z8P_CARD_LOGS_ENABLED=0, Z8P_ENABLE_DUMP_WRITES=0);
#   * Z8P_NP2K_CARD_LOG_ENABLED=0: Z8BRNP2K.BIN stays compiled out;
#   * z8p_card_emit is retained ONLY for the CPU1 A:\/B:\Z8NPDSHD.BIN
#     62,472 B atomic NSH1 shadow scorecard + 320-slot ring writer;
#   * Z8-NPDNet-v1 runs LIVE on every AF frame with bit-exact workspace
#     inference (uint8 packed [6,65,8] Batch-8 ping-pong; integer NEON only
#     in z8_npd_infer_neon.o; zero FP anywhere; stack frames < 1 KiB).
#
# Only the first 128 KiB cave 0x40BA0000..0x40BC0000 is ever written; the
# second 128 KiB 0x40BC0000..0x40BE0000 stays 0 B.
set -u
cd "$(dirname "$0")/.." || exit 1

SRC=stage_rel0512_npd_clean_rescue/src
OUT=build_rel0512_npd_clean_rescue
STAGE=stage_rel0512_npd_clean_rescue
DIST=../../dist-probe-0529-s1-eye
CARD_DEF=-DZ8P_CARD_SHORT_NAMES=1
REL_DEF=-DZ8P_RELEASE_NO_CARD_LOGS=1
CF=(
  -Os -std=c11 -ffreestanding -fno-builtin -fno-stack-protector
  -fno-asynchronous-unwind-tables -fno-unwind-tables
  -fno-tree-loop-distribute-patterns -fno-pie -fno-pic
  -fomit-frame-pointer
  -mgeneral-regs-only -march=armv8-a -mstrict-align -Wall -Wextra
  -ffunction-sections -fdata-sections
  "$CARD_DEF" "$REL_DEF"
  -I../z8_fw_module -I../c_engine -I"$SRC"
)
# Firmware-only: 04.72 Pure Hardware NPU+IPU plus 05.12 NPD shadow enabled.
FW_DEF=(-DZ8P_DUAL_STATE=1 -DZ8P_PPL_PROBE_ENABLED=0 -DZ8P_LAND5_ENABLED=0 -DZ8P_CPU_AI_ENABLED=0 -DZ8P_CARD_LOGS_ENABLED=0 -DZ8P_ENABLE_DUMP_WRITES=0u -DZ8P_NP2K_CARD_LOG_ENABLED=0 -DZ8P_NPD_CAP_ENABLED=1 -DZ8P_NPD_ACTIVE_ENABLED=1 -DZ8P_PARTB_NO_REID=1)
NCF=(
  -Os -std=c11 -ffreestanding -fno-builtin -fno-stack-protector
  -fno-asynchronous-unwind-tables -fno-unwind-tables
  -fno-tree-loop-distribute-patterns -fno-pie -fno-pic
  -march=armv8-a+simd -fomit-frame-pointer -Wall -Wextra
  -ffunction-sections -fdata-sections
  -DZ8AI_NO_TRACE -DZ8AI_VECTORISED_ONLY
  -I../z8_fw_module -I../c_engine -I"$SRC"
)
HOST_CF=(
  -O1 -g -std=c11 -D_POSIX_C_SOURCE=199309L -Wall -Wextra
  -DZ8_PROBE_HOST_TEST -DZ8P_L2_MOCK_DDR
  -fsanitize=address,undefined -fno-sanitize-recover=all
  -fno-omit-frame-pointer -I../z8_fw_module -I../c_engine -I"$SRC" -pthread
)
RELHOST_CF=("${HOST_CF[@]}" "$REL_DEF")

mkdir -p "$OUT"
rm -rf "$OUT/host_out" "$OUT/af_out" "$OUT/rel_host_out" "$OUT/rel_af_out" \
  "$OUT/dual_host_out"
mkdir -p "$OUT/host_out" "$OUT/af_out" "$OUT/rel_host_out" "$OUT/rel_af_out" \
  "$OUT/dual_host_out"

HOST_SRCS=(
  "$SRC/z8_probe.c" "$SRC/z8_probe_crop.c" "$SRC/z8_probe_af.c"
  "$SRC/z8_probe_l2af.c" "$SRC/z8_probe_b2p.c" "$SRC/z8_probe_r19.c"
  "$SRC/z8_probe_ppl.c"
  "$SRC/z8_probe_np2k.c" "$SRC/z8_probe_npd.c"
  "$SRC/z8_probe_r19_animal.c" "$SRC/z8_probe_r20.c"
  "$SRC/z8_probe_static_af.c"
  "$SRC/z8_probe_blobs.c" "$SRC/z8_probe_host_tile.c"
  "$SRC/z8_npd_infer_scalar.c" "$SRC/z8_npd_infer_neon.c"
)

echo "== host ASan+UBSan builds (proven full logic, no release flag) =="
gcc "${HOST_CF[@]}" -o "$OUT/test_z8_probe_host" \
  "$SRC/test_z8_probe_host.c" "${HOST_SRCS[@]}" "$SRC/z8_probe_rev.c" \
  ../c_engine/z8ai_infer.c \
  -DZ8AI_NEON_NAMESPACE "$SRC/z8ai_infer_neon.c" \
  > "$OUT/host_build.log" 2>&1 || { cat "$OUT/host_build.log"; exit 1; }
gcc "${HOST_CF[@]}" -o "$OUT/test_z8_probe_af" \
  "$SRC/test_z8_probe_af.c" "${HOST_SRCS[@]}" \
  ../c_engine/z8ai_infer.c \
  -DZ8AI_NEON_NAMESPACE "$SRC/z8ai_infer_neon.c" \
  > "$OUT/af_host_build.log" 2>&1 || { cat "$OUT/af_host_build.log"; exit 1; }
gcc "${HOST_CF[@]}" -o "$OUT/test_z8_probe_p0" \
  "$SRC/test_z8_probe_p0.c" "${HOST_SRCS[@]}" \
  ../c_engine/z8ai_infer.c \
  -DZ8AI_NEON_NAMESPACE "$SRC/z8ai_infer_neon.c" \
  > "$OUT/p0_host_build.log" 2>&1 || { cat "$OUT/p0_host_build.log"; exit 1; }
gcc "${HOST_CF[@]}" -o "$OUT/test_z8_probe_r20" \
  "$SRC/test_z8_probe_r20.c" "${HOST_SRCS[@]}" \
  ../c_engine/z8ai_infer.c \
  -DZ8AI_NEON_NAMESPACE "$SRC/z8ai_infer_neon.c" \
  > "$OUT/r20_host_build.log" 2>&1 || { cat "$OUT/r20_host_build.log"; exit 1; }
gcc "${HOST_CF[@]}" -o "$OUT/test_z8_probe_npd" \
  "$SRC/test_z8_probe_npd.c" "${HOST_SRCS[@]}" "$SRC/z8_probe_s1.c" \
  ../c_engine/z8ai_infer.c \
  -DZ8AI_NEON_NAMESPACE "$SRC/z8ai_infer_neon.c" \
  > "$OUT/npd_host_build.log" 2>&1 || { cat "$OUT/npd_host_build.log"; exit 1; }
gcc "${HOST_CF[@]}" -o "$OUT/test_z8ai_neon" \
  "$SRC/test_z8ai_neon.c" "$SRC/z8_probe_blobs.c" \
  "$SRC/z8_probe_host_tile.c" \
  ../c_engine/z8ai_infer.c \
  -DZ8AI_NEON_NAMESPACE "$SRC/z8ai_infer_neon.c" \
  > "$OUT/neon_host_build.log" 2>&1 || { cat "$OUT/neon_host_build.log"; exit 1; }
gcc "${HOST_CF[@]}" -DZ8P_PPL_NO_MODULE=1 -DZ8P_REV_STANDALONE_TEST=1 \
  -o "$OUT/test_z8_probe_rev" \
  "$SRC/test_z8_probe_rev.c" "$SRC/z8_probe_static_af.c" \
  "$SRC/z8_probe_rev.c" \
  > "$OUT/rev_host_build.log" 2>&1 || { cat "$OUT/rev_host_build.log"; exit 1; }

echo "== host ASan+UBSan release-mode builds (Z8P_RELEASE_NO_CARD_LOGS=1) =="
gcc "${RELHOST_CF[@]}" -o "$OUT/test_z8_probe_rel_host" \
  "$SRC/test_z8_probe_host.c" "${HOST_SRCS[@]}" "$SRC/z8_probe_rev.c" \
  ../c_engine/z8ai_infer.c \
  -DZ8AI_NEON_NAMESPACE "$SRC/z8ai_infer_neon.c" \
  > "$OUT/rel_host_build.log" 2>&1 || { cat "$OUT/rel_host_build.log"; exit 1; }
gcc "${RELHOST_CF[@]}" -o "$OUT/test_z8_probe_rel_af" \
  "$SRC/test_z8_probe_af.c" "${HOST_SRCS[@]}" \
  ../c_engine/z8ai_infer.c \
  -DZ8AI_NEON_NAMESPACE "$SRC/z8ai_infer_neon.c" \
  > "$OUT/rel_af_build.log" 2>&1 || { cat "$OUT/rel_af_build.log"; exit 1; }

echo "== dual-state host proof (Z8P_DUAL_STATE=1, ASan+UBSan) =="
gcc "${RELHOST_CF[@]}" -DZ8P_DUAL_STATE=1 -o "$OUT/test_z8_probe_dual_host" \
  "$SRC/test_z8_probe_host.c" "${HOST_SRCS[@]}" "$SRC/z8_probe_rev.c" \
  ../c_engine/z8ai_infer.c \
  -DZ8AI_NEON_NAMESPACE "$SRC/z8ai_infer_neon.c" \
  > "$OUT/dual_host_build.log" 2>&1 || { cat "$OUT/dual_host_build.log"; exit 1; }

echo "== aarch64 NEON-vs-scalar parity binary (qemu-aarch64 user mode) =="
aarch64-linux-gnu-gcc -O1 -static -std=c11 -D_POSIX_C_SOURCE=199309L \
  -Wall -Wextra \
  -I../z8_fw_module -I../c_engine -I"$SRC" \
  -DZ8AI_NEON_NAMESPACE -DZ8AI_VECTORISED_ONLY -DZ8AI_NO_TRACE \
  -o "$OUT/test_z8ai_neon_a64" \
  "$SRC/test_z8ai_neon.c" "$SRC/z8_probe_blobs.c" \
  "$SRC/z8_probe_host_tile.c" \
  ../c_engine/z8ai_infer.c "$SRC/z8ai_infer_neon.c" \
  > "$OUT/neon_a64_build.log" 2>&1 || { cat "$OUT/neon_a64_build.log"; exit 1; }

echo "== aarch64 Z8-NPDNet-v1 workspace parity binary =="
aarch64-linux-gnu-gcc -O1 -static -std=c11 -Wall -Wextra \
  -march=armv8-a+simd \
  -I../z8_fw_module -I../c_engine -I"$SRC" \
  -o "$OUT/test_z8_npd_parity_a64" \
  "$SRC/test_z8_npd_parity.c" "$SRC/z8_npd_infer_scalar.c" \
  "$SRC/z8_npd_infer_neon.c" \
  > "$OUT/npd_parity_a64_build.log" 2>&1 || {
    cat "$OUT/npd_parity_a64_build.log"; exit 1; }

echo "== control layout + generated hook offsets =="
gcc -I"$SRC" -I../z8_fw_module -I../c_engine "$STAGE/offsets_r20_clean.c" \
  -o "$OUT/offsets_r20_clean" || exit 1
"$OUT/offsets_r20_clean" --header > "$OUT/z8p_r5_offsets.h" || exit 1
"$OUT/offsets_r20_clean" > "$OUT/offsets.txt" || exit 1
head -1 "$OUT/offsets.txt"
grep -E '^(r16_|sizeof|b2p_file_bytes|b2p_reid_bytes|r19_|r20hr_|af_r20|dual_)' \
  "$OUT/offsets.txt" || true

echo "== release firmware objects (-Os -mgeneral-regs-only, function sections) =="
echo "FW_DEF=${FW_DEF[*]}"
for f in z8_probe.c z8_probe_crop.c z8_probe_af.c z8_probe_l2af.c \
         z8_probe_b2p.c z8_probe_r19.c \
         z8_probe_r19_animal.c z8_probe_r20.c z8_probe_static_af.c \
         z8_probe_rev.c z8_probe_np2k.c z8_probe_npd.c z8_probe_s1.c; do
  case "$f" in
    z8_probe_b2p.c) fc=("${CF[@]}" "${FW_DEF[@]}" -fno-tree-forwprop -fno-ipa-modref) ;;
    *)              fc=("${CF[@]}" "${FW_DEF[@]}") ;;
  esac
  aarch64-linux-gnu-gcc "${fc[@]}" -c "$SRC/$f" \
    -o "$OUT/${f%.c}.o" || exit 1
done
rm -f "$OUT/z8ai_infer_neon.o" "$OUT/z8_probe_blobs.o" \
  "$OUT/z8_npd_infer_scalar.o"
echo "== release NEON worker object (integer-only, zero FP) =="
aarch64-linux-gnu-gcc "${NCF[@]}" -c "$SRC/z8_npd_infer_neon.c" \
  -o "$OUT/z8_npd_infer_neon.o" || exit 1
aarch64-linux-gnu-gcc -I"$OUT" -I"$SRC" -c "$SRC/z8_probe_hooks.S" \
  -o "$OUT/z8_probe_hooks.o" || exit 1
aarch64-linux-gnu-ld -r --gc-sections -u z8_probe_entry \
  -u z8_probe_result_trampoline -u z8_probe_publish_trampoline \
  -u z8_probe_spawn_trampoline -u z8_probe_s1_trampoline \
  -u z8_probe_mode_tap_trampoline -u z8_probe_cand_tap_trampoline \
  -u z8_probe_r19_vote_trampoline -u z8_probe_r19_err_trampoline \
  -u z8_probe_h1_trampoline -u z8_probe_h2_trampoline \
  -u z8_probe_h3_trampoline -u z8_probe_s2_trampoline \
  -u z8_probe_npd_trampoline -u z8_probe_servo_op3_trampoline \
  -u z8_probe_servo_op3_e530_trampoline \
  -u z8_npd_infer_q7_neon -u z8_npd_normalize_window_into -u z8_npd_nikon_linearize \
  -o "$OUT/z8_probe_combined.o" \
  "$OUT/z8_probe.o" "$OUT/z8_probe_crop.o" "$OUT/z8_probe_af.o" \
  "$OUT/z8_probe_l2af.o" "$OUT/z8_probe_b2p.o" "$OUT/z8_probe_r19.o" \
  "$OUT/z8_probe_r19_animal.o" "$OUT/z8_probe_r20.o" \
  "$OUT/z8_probe_static_af.o" "$OUT/z8_probe_rev.o" \
  "$OUT/z8_probe_np2k.o" "$OUT/z8_probe_npd.o" "$OUT/z8_probe_s1.o" \
  "$OUT/z8_npd_infer_neon.o" \
  "$OUT/z8_probe_hooks.o" || exit 1

echo "== checked link at 0x40BA0000 (limit 0x40BC0000 = 128 KiB) =="
python3 "$SRC/stage4b_link.py" "$OUT/z8_probe_combined.o" \
  --bin "$OUT/z8_probe_linked.bin" --json "$OUT/z8_probe_link.json" \
  --limit 0x40BC0000 > "$OUT/link.log" 2>&1 || { cat "$OUT/link.log"; exit 1; }
cat "$OUT/link.log"

echo "== audit ELF at 0x40BA0000 (same object, normal ELF view) =="
aarch64-linux-gnu-ld -T "$SRC/z8_probe_elf.ld" -o "$OUT/z8_probe.elf" \
  "$OUT/z8_probe_combined.o" || exit 1

echo "== objdump + strict audit (0 FP anywhere, integer NEON only in worker) =="
aarch64-linux-gnu-objdump -d "$OUT/z8_probe_combined.o" \
  > "$OUT/z8_probe_full.disasm.txt" || exit 1
aarch64-linux-gnu-objdump -d "$OUT/z8_probe.elf" \
  > "$OUT/z8_probe_elf.disasm.txt" || exit 1
aarch64-linux-gnu-objdump -d "$OUT/z8_probe_hooks.o" \
  > "$OUT/z8_probe_hooks.disasm.txt" || exit 1
python3 "$STAGE/r20_clean_asm_audit.py" --objdir "$OUT" \
  --bin "$OUT/z8_probe_linked.bin" --elf "$OUT/z8_probe.elf" \
  --json "$OUT/stage_rel0512_npd_clean_rescue_asm_audit.json" \
  > "$OUT/asm_audit.log" 2>&1 || { cat "$OUT/asm_audit.log"; exit 1; }
tail -5 "$OUT/asm_audit.log"

echo "== dmb ish only check =="
dmb_total=$(grep -cE '\bdmb[[:space:]]+[a-z]' "$OUT/z8_probe_full.disasm.txt" || true)
dmb_bad=$(grep -oE '\bdmb[[:space:]]+[a-z0-9]+' "$OUT/z8_probe_full.disasm.txt" | grep -vcE '^dmb[[:space:]]+ish$' || true)
echo "dmb_total=$dmb_total dmb_non_ish=$dmb_bad"
if [ "$dmb_bad" != "0" ]; then
  echo "FAILED: non-ish dmb barriers present"
  exit 1
fi

echo "== linked cave audit (size/target/spare/blobs/names/undef) =="
python3 "$STAGE/r20_clean_link_audit.py" \
  --bin "$OUT/z8_probe_linked.bin" --link "$OUT/z8_probe_link.json" \
  --json "$OUT/stage_rel0512_npd_clean_rescue_link_audit.json" \
  > "$OUT/link_audit.log" 2>&1 || { cat "$OUT/link_audit.log"; exit 1; }
cat "$OUT/link_audit.log"

echo "== 05.12 NPD-shadow-only card probe contract =="
if grep -aqE 'Z8BRNP2K\.BIN|Z8BRPPL\.BIN|Z8NPD00\.BIN' "$OUT/z8_probe_linked.bin"; then
  echo "FAILED: legacy card path string present in release probe"
  exit 1
fi
if ! grep -aq 'Z8NPDSHD\.BIN' "$OUT/z8_probe_linked.bin"; then
  echo "FAILED: Z8NPDSHD path string missing from release probe"
  exit 1
fi
if ! aarch64-linux-gnu-nm "$OUT/z8_probe.elf" | grep -qE '(^|[[:space:]])z8p_card_emit$'; then
  echo "FAILED: z8p_card_emit symbol absent from release probe"
  exit 1
fi
if ! aarch64-linux-gnu-nm "$OUT/z8_probe.elf" | grep -qE '(^|[[:space:]])z8p_npd_poll$'; then
  echo "FAILED: z8p_npd_poll symbol absent from release probe"
  exit 1
fi
if ! aarch64-linux-gnu-nm "$OUT/z8_probe.elf" | grep -qE '(^|[[:space:]])z8_npd_infer_q7_neon$'; then
  echo "FAILED: z8_npd_infer_q7_neon symbol absent from release probe"
  exit 1
fi
echo "NPD-shadow probe PASS: Z8NPDSHD.BIN path + z8p_card_emit + NEON present, no legacy residue"

echo "== host core test =="
ASAN_OPTIONS=detect_leaks=0 "$OUT/test_z8_probe_host" \
  "$OUT/host_out" "$SRC/parse_z8br_dump.py" python3 "$SRC" \
  "$SRC/parse_z8br_crop.py" "$STAGE/parse_b2p.py" \
  > "$OUT/host_test.log" 2>&1
rc=$?
echo "$rc" > "$OUT/host_test.exit"
tail -12 "$OUT/host_test.log"

echo "== NP2K v2 parser self-test + host dump decode =="
python3 ./parse_z8brnp2k_v2.py --selftest > "$OUT/np2k_selftest.log" 2>&1 || {
  cat "$OUT/np2k_selftest.log"; exit 1; }
python3 ./parse_z8brnp2k_v2.py "$OUT/host_out/Z8BRNP2K.BIN" \
  --json "$OUT/z8brnp2k_host.json" > "$OUT/np2k_parse.log" 2>&1 || {
  cat "$OUT/np2k_parse.log"; exit 1; }
tail -4 "$OUT/np2k_selftest.log"
tail -3 "$OUT/np2k_parse.log"

echo "== host NPD shadow suite (ASan+UBSan+LeakSanitizer) =="
ASAN_OPTIONS=detect_leaks=1 "$OUT/test_z8_probe_npd" "$OUT/host_out" \
  parity_vectors.bin > "$OUT/npd_test.log" 2>&1
rcnpd=$?
echo "$rcnpd" > "$OUT/npd_test.exit"
cat "$OUT/npd_test.log"

echo "== NPD shadow decoder on host-emitted Z8NPDSHD.BIN =="
python3 ./parse_z8npdshd.py "$OUT/host_out/Z8NPDSHD.BIN" \
  --json "$OUT/z8npdshd_host.json" > "$OUT/npd_parse.log" 2>&1 || {
  cat "$OUT/npd_parse.log"; exit 1; }
cat "$OUT/npd_parse.log"

echo "== host AF + L2 test (ASan+UBSan) =="
ASAN_OPTIONS=detect_leaks=0 "$OUT/test_z8_probe_af" "$OUT/af_out" \
  "$SRC/parse_z8br_af6b.py" python3 "$SRC/parse_l2af.py" \
  > "$OUT/af_test.log" 2>&1
rc2=$?
echo "$rc2" > "$OUT/af_test.exit"
tail -12 "$OUT/af_test.log"

echo "== dedicated P0 Auto-Sleep suite (ASan+UBSan+LeakSanitizer) =="
ASAN_OPTIONS=detect_leaks=1 "$OUT/test_z8_probe_p0" \
  > "$OUT/p0_test.log" 2>&1
rcp0=$?
echo "$rcp0" > "$OUT/p0_test.exit"
cat "$OUT/p0_test.log"

echo "== dedicated R20 suite (ASan+UBSan+LeakSanitizer) =="
ASAN_OPTIONS=detect_leaks=1 "$OUT/test_z8_probe_r20" \
  > "$OUT/r20_test.log" 2>&1
rcr20=$?
echo "$rcr20" > "$OUT/r20_test.exit"
cat "$OUT/r20_test.log"

echo "== dedicated R22 reversal-brake suite (ASan+UBSan+LeakSanitizer) =="
ASAN_OPTIONS=detect_leaks=1 "$OUT/test_z8_probe_rev" \
  > "$OUT/rev_test.log" 2>&1
rcrev=$?
echo "$rcrev" > "$OUT/rev_test.exit"
cat "$OUT/rev_test.log"

echo "== static CPU1/CPU2 buffer-isolation check =="
python3 "$STAGE/r20_clean_static_isolation.py" \
  --json "$OUT/r20_static_isolation.json" \
  > "$OUT/r20_static_isolation.log" 2>&1 || {
    cat "$OUT/r20_static_isolation.log"; exit 1; }
cat "$OUT/r20_static_isolation.log"

echo "== host NEON parity (scalar twin vs c_engine reference) =="
ASAN_OPTIONS=detect_leaks=0 "$OUT/test_z8ai_neon" 2 \
  > "$OUT/neon_host_test.log" 2>&1
rc3=$?
echo "$rc3" > "$OUT/neon_host_test.exit"
tail -12 "$OUT/neon_host_test.log"

echo "== aarch64 real-NEON parity (qemu-aarch64 -cpu max) =="
qemu-aarch64 -cpu max "$OUT/test_z8ai_neon_a64" 8 \
  > "$OUT/neon_a64_test.log" 2>&1
rc4=$?
echo "$rc4" > "$OUT/neon_a64_test.exit"
tail -12 "$OUT/neon_a64_test.log"

echo "== aarch64 Z8-NPDNet-v1 workspace NEON parity (qemu-aarch64) =="
qemu-aarch64 -cpu max "$OUT/test_z8_npd_parity_a64" parity_vectors.bin \
  > "$OUT/npd_parity_a64.log" 2>&1
rc_npda=$?
echo "$rc_npda" > "$OUT/npd_parity_a64.exit"
cat "$OUT/npd_parity_a64.log"

echo "== release no-card-log host proof (ASan+UBSan) =="
ASAN_OPTIONS=detect_leaks=0 "$OUT/test_z8_probe_rel_host" \
  "$OUT/rel_host_out" "$SRC/parse_z8br_dump.py" python3 "$SRC" \
  "$SRC/parse_z8br_crop.py" "$STAGE/parse_b2p.py" \
  > "$OUT/rel_host_test.log" 2>&1
rc5=$?
echo "$rc5" > "$OUT/rel_host_test.exit"
tail -8 "$OUT/rel_host_test.log"
ASAN_OPTIONS=detect_leaks=0 "$OUT/test_z8_probe_rel_af" "$OUT/rel_af_out" \
  "$SRC/parse_z8br_af6b.py" python3 "$SRC/parse_l2af.py" \
  > "$OUT/rel_af_test.log" 2>&1
rc6=$?
echo "$rc6" > "$OUT/rel_af_test.exit"
tail -8 "$OUT/rel_af_test.log"
ASAN_OPTIONS=detect_leaks=0 "$OUT/test_z8_probe_dual_host" \
  "$OUT/dual_host_out" "$SRC/parse_z8br_dump.py" python3 "$SRC" \
  "$SRC/parse_z8br_crop.py" "$STAGE/parse_b2p.py" \
  > "$OUT/dual_host_test.log" 2>&1
rc7=$?
echo "$rc7" > "$OUT/dual_host_test.exit"
tail -8 "$OUT/dual_host_test.log"

for hlog in host_test.log rel_host_test.log dual_host_test.log; do
  if ! grep -q "R0483 clean-daily PASS" "$OUT/$hlog"; then
    echo "FAILED: missing 'R0483 clean-daily PASS' marker in $OUT/$hlog"
    exit 1
  fi
done
if ! grep -q "R0512 NPD clean rescue PASS" "$OUT/npd_test.log" || \
   ! grep -q "failures=0" "$OUT/npd_test.log" || \
   ! grep -q "max_abs_diff=0 PASS" "$OUT/npd_test.log"; then
  echo "FAILED: missing 'R0512 NPD clean rescue PASS' / parity marker in npd_test.log"
  exit 1
fi
if ! grep -q "RESULT: PASS  max_abs_diff = 0" "$OUT/npd_parity_a64.log" || \
   ! grep -q "NEON Batch-8 vs scalar: .*overall=0" "$OUT/npd_parity_a64.log"; then
  echo "FAILED: aarch64 NPD NEON workspace parity missing"
  exit 1
fi
if ! grep -q "CRC32 OK" "$OUT/npd_parse.log" || \
   ! grep -q "Z8NPDSHD Z8NPDSHD.BIN PASS" "$OUT/npd_parse.log"; then
  echo "FAILED: NPD shadow parser CRC32/PASS missing"
  exit 1
fi
echo "05.12 host markers PASS: R0483 clean-daily PASS + R0512 NPD clean rescue PASS + NEON parity"

if [ "$(cat "$OUT/host_test.exit")" != "0" ] || \
   [ "$(cat "$OUT/af_test.exit")" != "0" ] || \
   [ "$(cat "$OUT/p0_test.exit")" != "0" ] || \
   [ "$(cat "$OUT/r20_test.exit")" != "0" ] || \
   [ "$(cat "$OUT/rev_test.exit")" != "0" ] || \
   [ "$(cat "$OUT/neon_host_test.exit")" != "0" ] || \
   [ "$(cat "$OUT/neon_a64_test.exit")" != "0" ] || \
   [ "$(cat "$OUT/rel_host_test.exit")" != "0" ] || \
   [ "$(cat "$OUT/rel_af_test.exit")" != "0" ] || \
   [ "$(cat "$OUT/dual_host_test.exit")" != "0" ] || \
   [ "$(cat "$OUT/npd_test.exit")" != "0" ] || \
   [ "$(cat "$OUT/npd_parity_a64.exit")" != "0" ]; then
  echo "FAILED: host=$rc af=$rc2 p0=$rcp0 r20=$rcr20 rev=$rcrev neon_host=$rc3 neon_a64=$rc4 rel_host=$rc5 rel_af=$rc6 dual=$rc7 npd=$rcnpd npd_a64=$rc_npda"
  exit 1
fi

echo "== build complete =="
python3 - "$OUT/z8_probe_link.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
print(f"probe_bytes={d['size']} spare_128k={0x20000 - d['size']}")
PY

echo "== pack 05.29.00 NPD-Shadow firmware (dist-probe-0529-s1-eye) =="
mkdir -p "$DIST"
python3 "$STAGE/pack_0512_npd_clean_rescue.py" --out-dir "$DIST" \
  > "$OUT/pack.log" 2>&1 || { cat "$OUT/pack.log"; exit 1; }
tail -30 "$OUT/pack.log"

echo "== independent firmware verification =="
python3 "$STAGE/verify_r20_clean_fw.py" \
  --json "$STAGE/stage_rel0512_npd_clean_rescue_verify.json" \
  > "$OUT/verify.log" 2>&1 || { cat "$OUT/verify.log"; exit 1; }
tail -30 "$OUT/verify.log"
exit 0
