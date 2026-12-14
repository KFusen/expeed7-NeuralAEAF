#!/usr/bin/env bash
# Phase R19 Part B: compile the real R19 probe sources with -DZ8P_L2_MOCK_DDR
# and link at 0x40BA0000 for the single-core bare-metal EL1 harness.
#
# The R19 tree keeps Hooks #1..#6, retires the R15 paint/error hooks, and adds
# Hook #7 (493-point depth vote at 0x40E1F854) and Hook #8 (focus-position
# coasting at 0x40E06CA8).  The Bird-Slim worker is the REAL integer-NEON
# build (-march=armv8-a+simd, vectorised-only); the scalar reference used for
# the bit-exact CRC comparison is linked into the PART B STUB separately.
#
# Writes only under r20_clean_clean/build_mock/.
set -eu
cd "$(dirname "$0")"
SRC=src
OUT=../build_rel0464_np2k/mock
mkdir -p "$OUT"

CF=(
  -Oz -std=c11 -ffreestanding -fno-builtin -fno-stack-protector
  -fno-asynchronous-unwind-tables -fno-unwind-tables
  -fno-tree-loop-distribute-patterns -fno-pie -fno-pic
  -fomit-frame-pointer
  -mgeneral-regs-only -march=armv8-a -mstrict-align -Wall -Wextra
  -ffunction-sections -fdata-sections
  -DZ8P_L2_MOCK_DDR -DZ8P_L2_FULL_TELEMETRY -DZ8P_CARD_SHORT_NAMES=1 -DZ8P_PARTB_NO_REID=1
  -DZ8P_RELEASE_NO_CARD_LOGS=1 -DZ8_PROBE_PARTB_TEST=1
  -I../../z8_fw_module -I../../c_engine -I"$SRC"
)
NCF=(
  -Oz -std=c11 -ffreestanding -fno-builtin -fno-stack-protector
  -fno-asynchronous-unwind-tables -fno-unwind-tables
  -fno-tree-loop-distribute-patterns -fno-pie -fno-pic
  -march=armv8-a+simd -fomit-frame-pointer -Wall -Wextra
  -ffunction-sections -fdata-sections
  -DZ8AI_NO_TRACE -DZ8AI_VECTORISED_ONLY
  -I../../z8_fw_module -I../../c_engine -I"$SRC"
)

echo "== R19 control-page offsets -> $OUT/z8p_r5_offsets.h =="
gcc -I"$SRC" -I../../z8_fw_module -I../../c_engine offsets_r20_clean.c \
  -o "$OUT/offsets_r20_clean"
"$OUT/offsets_r20_clean" --header > "$OUT/z8p_r5_offsets.h"
"$OUT/offsets_r20_clean" > "$OUT/offsets.txt"
grep -E '^(sizeof|b2p_file_bytes|b2p_reid_bytes|b2p_version|r19_)' \
  "$OUT/offsets.txt"

echo "== R19 firmware objects =="
cat "$SRC/z8_probe_b2p.c" > "$OUT/z8_probe_b2p_partb.c"
cat >> "$OUT/z8_probe_b2p_partb.c" <<'EOF'

/* Part B-only exact part-mask probe (same body as the host test). */
uint32_t z8p_b2_test_part_mask(const uint8_t *result)
{
    return b2_part_mask(result);
}

/* Part B-only land5 record accessor (same body as the host test). */
int z8p_b2_test_land5_rec(const struct z8p_control *c, uint32_t idx,
                          const uint8_t **rec)
{
    const z8p_control_t *cc = (const z8p_control_t *)c;
    if (cc == 0 || rec == 0 || idx >= Z8P_R3_LAND5_MAX) return 0;
    if (cc->b2p.cap_ptr == 0ull) return 0;
    *rec = (const uint8_t *)(uintptr_t)(cc->b2p.cap_ptr + Z8P_B2P_REID_OFF +
        Z8P_R3_LAND5_REC + (uint64_t)idx * Z8P_R3_LAND5_REC_BYTES);
    return 1;
}

/* Phase R19: the production firmware retires the L2AF snapshot serializer,
 * but Part B still exercises the full telemetry path (-DZ8P_L2_FULL_TELEMETRY)
 * so the proven L2 tests keep running on real EL1. */
int z8p_l2_capture_at(void *c, uint32_t reason, uint32_t now_ms)
{
    if (c == 0) return 0;
    if (((z8p_control_t *)c)->l2.ready == 0u &&
        !z8p_l2_init((z8p_control_t *)c)) return 0;
    return z8p_l2_capture_test((z8p_control_t *)c, reason, now_ms);
}
EOF
for f in z8_probe.c z8_probe_crop.c z8_probe_af.c z8_probe_l2af.c \
         z8_probe_b2p.c z8_probe_blobs.c z8_probe_r19.c \
         z8_probe_r19_animal.c z8_probe_r20.c z8_probe_static_af.c \
         z8_probe_rev.c z8_probe_ppl.c z8_probe_np2k.c; do
  echo "== $f =="
  case "$f" in
    z8_probe_b2p.c)  tu="$OUT/z8_probe_b2p_partb.c"
                     fc=("${CF[@]}" -fno-tree-forwprop -fno-ipa-modref) ;;
    *)               tu="$SRC/$f"; fc=("${CF[@]}") ;;
  esac
  aarch64-linux-gnu-gcc "${fc[@]}" -c "$tu" -o "$OUT/${f%.c}.o"
done
aarch64-linux-gnu-gcc "${NCF[@]}" -c "$SRC/z8ai_infer_neon.c" \
  -o "$OUT/z8ai_infer_neon.o" 2>"$OUT/neon_cc.log" || {
    cat "$OUT/neon_cc.log"; exit 1; }
aarch64-linux-gnu-gcc -I"$OUT" -I"$SRC" -c "r20_clean_partB_hooks.S" \
  -o "$OUT/z8_probe_hooks.o"
ROOTS=(
  z8_probe_entry
  z8_probe_static_servo_trampoline
  z8_probe_rev_brake_trampoline
  z8_probe_mode_tap_trampoline z8_probe_cand_tap_trampoline
  z8_probe_r19_vote_trampoline z8_probe_r19_err_trampoline
  z8p_result_hook z8p_af_slim_step z8p_af_veto_step z8p_af_file_try
  z8p_af_smp_diag z8p_af_publish_liveview_quality
  z8p_l2_attach z8p_l2_ptr_ok
  z8p_b2_write z8p_af_build_file z8p_card_write
  z8p_l2_ff_publish z8p_l2_adapt_poll_at
  z8p_l2_table09_apply z8p_l2_poll
  z8p_crop_roi_geom z8p_crop_roi_eye_to_full
  z8p_af_try_apply z8p_crc32
  z8p_b2_attach z8p_b2_ptr_ok z8p_b2_people_tap z8p_b2_cand_tap
  z8p_b2_test_part_mask
  z8p_b2_people_task z8p_b2_test_land5_rec
  z8p_af_worker_step z8p_af_is_active z8p_af_activate_box z8p_b2_try_lock z8p_b2_unlock
  z8p_r19_grid_vote z8p_r19_err_coast z8p_r19_vis_box
  z8p_r19_vis_gear_db z8p_r19_reset z8p_task_registered z8p_lv_on z8p_lv_touch z8p_atomic_claim z8p_atomic_release z8p_slim_alive z8p_spawn_once z8p_af_spawn_veto z8p_r19_animal_is_active z8p_r19_animal_try_apply z8p_r19_animal_cpu0 z8p_publish_latest_box z8p_b2_vis_any z8p_r20_vis_box z8p_r20_vis_class z8p_r20_map_preview z8p_r20_l5_eye z8p_l2_r20_max_gear z8p_b2_land5_apply z8p_b2_test_land5_target z8p_b2_r20_frame z8p_b2_r20_apply z8p_af_r20_step z8p_af_r20_geom z8p_af_r20_gate
  z8p_static_af_decide z8p_static_af_damp
  z8p_af_damp_gain z8p_rev_brake_hook
  z8p_b2_test_l5_eye_vis z8p_b2_test_land5_publish
  z8ai_infer z8ai_infer_guarded z8ai_validate
  z8p_ppl_init z8p_ppl_write_file z8p_ppl_ws z8p_ppl_count z8p_ppl_people z8p_ppl_infer z8p_ppl_poll z8p_ppl_trace
)
ROOTARGS=()
for r in "${ROOTS[@]}"; do ROOTARGS+=(-u "$r"); done
aarch64-linux-gnu-ld -r --gc-sections "${ROOTARGS[@]}" \
  -o "$OUT/z8_probe_combined.o" \
  "$OUT/z8_probe_hooks.o" "$OUT/z8_probe_blobs.o" \
  "$OUT/z8_probe.o" "$OUT/z8_probe_crop.o" "$OUT/z8_probe_af.o" \
  "$OUT/z8_probe_l2af.o" "$OUT/z8_probe_b2p.o" "$OUT/z8_probe_r19.o" \
  "$OUT/z8_probe_r19_animal.o" "$OUT/z8_probe_r20.o" \
  "$OUT/z8_probe_static_af.o" "$OUT/z8_probe_rev.o" "$OUT/z8_probe_ppl.o" \
  "$OUT/z8_probe_np2k.o" \
  "$OUT/z8ai_infer_neon.o"
python3 "$SRC/stage4b_link.py" "$OUT/z8_probe_combined.o" \
  --bin "$OUT/z8_probe_linked.bin" --json "$OUT/z8_probe_link.json" \
  --limit 0x40BE0000
ls -l "$OUT/z8_probe_linked.bin"

echo "== R19 symbol proof =="
python3 - "$OUT/z8_probe_link.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
want = ("z8_probe_cand_tap_trampoline",
        "z8_probe_r19_vote_trampoline",
        "z8_probe_r19_err_trampoline",
        "z8p_b2_cand_tap",
        "z8p_r19_grid_vote", "z8p_r19_err_coast",
        "z8p_r19_vis_box", "z8p_r19_vis_gear_db", "z8p_r19_reset",
        "z8ai_infer", "z8ai_infer_guarded", "z8ai_validate",
        "z8p_crop_roi_geom",
        "z8p_crop_roi_eye_to_full",
        "z8p_af_try_apply",
        "z8p_af_publish_liveview_quality",
        "z8p_b2_ptr_ok",
        "z8p_b2_test_part_mask",
        "z8p_b2_test_land5_rec",
        "z8p_af_activate_box",
        "z8p_r19_animal_is_active",
        "z8p_r19_animal_try_apply",
        "z8p_r19_animal_cpu0",
        "z8p_publish_latest_box",
        "z8p_b2_vis_any", "z8p_r20_vis_box", "z8p_r20_vis_class",
        "z8p_r20_map_preview", "z8p_r20_l5_eye",
        "z8p_l2_r20_max_gear", "z8p_b2_land5_apply",
        "z8p_b2_test_land5_target", "z8p_b2_r20_frame",
        "z8p_b2_r20_apply", "z8p_af_r20_step",
        "z8p_af_r20_geom", "z8p_af_r20_gate",
        "z8_probe_static_servo_trampoline",
        "z8_probe_rev_brake_trampoline",
        "z8p_static_af_decide", "z8p_static_af_damp",
        "z8p_af_damp_gain", "z8p_rev_brake_hook")
for w in want:
    if w not in d["symbols"]:
        raise SystemExit(f"missing R19 symbol: {w}")
    print(f"{w} = {d['symbols'][w]['va']}")
for dead in ("z8_probe_gui_theme_trampoline",
             "z8p_r7_palette_sync", "z8p_r7_palette_tick",
             "z8_probe_theme_color_trampoline",
             "z8_probe_theme_color_alpha_trampoline",
             "z8_probe_result_trampoline",
             "z8_probe_publish_trampoline",
             "z8_probe_spawn_trampoline",
             "z8_probe_afbox_trampoline",
             "z8_probe_r15_err_trampoline",
             "z8_probe_r15_grid_trampoline",
             "z8p_r14_gv_recolor", "z8p_r15_err_filter",
             "z8p_r15_grid_tap", "z8_probe_deadband_trampoline"):
    if dead in d["symbols"]:
        raise SystemExit(f"dead symbol still linked: {dead}")
print(f"mock_probe_bytes={d['size']} room_to_0x40be0000={0x40000 - d['size']}")
if d["size"] > 0x40000:
    raise SystemExit("mock probe exceeds the 256 KiB mapped test window")
PY

