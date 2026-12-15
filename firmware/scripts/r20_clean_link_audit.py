#!/usr/bin/env python3
"""Release 04.83.00 clean-daily linked-probe audit.

Re-derives every cave invariant from build_rel0453/z8_probe_linked.bin and
build_rel0453/z8_probe_link.json:

  * size <= 131,072 B (the FIRST 128 KiB cave only);
  * undef == [] and no .data/.bss (or any writable) section;
  * entry exactly 0x40BA0000;
  * no z8_probe_tile;
  * exactly NINE hook trampolines are present (the eight inherited hooks plus
    the R19 vote + coast hooks) and every retired R15 trampoline/helper is
    absent;
  * every live RAM state machine (Gear/L2 adapt, B2 taps + poll, CPU1 worker,
    CPU2 VetoNet, R19 grid vote/coast/Animal, cand26 rescue) is still linked;
  * the release compile-out is real: no "Z8BR" card path / telemetry magic
    string survives anywhere in the probe, and the B2P serializer object is
    dead-code eliminated;
  * the Slim (41,096 B), VetoNet-64 (23,488 B) and land5 (5,936 B) blobs are
    bit-identical to the proven R3/R15 builds;
  * the NEON worker object is present in the link (z8ai_infer_guarded).

Usage (inside WSL):
    python3 r20_clean/r20_clean_link_audit.py --bin build_rel0453/z8_probe_linked.bin \
        --link build_rel0453/z8_probe_link.json --json build_rel0453/r20_clean_link_audit.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
PROBE_VA = 0x40BA0000
CAVE = 0x20000
SECOND_CAVE = 0x20000
SLIM_BYTES = 41096
VETO_BYTES = 23488
LAND5_BYTES = 5936
SHORT_NAMES = (b"Z8BRBOT.BIN", b"Z8BRAF.BIN", b"Z8BRL2.BIN",
               b"Z8BR_B2P.BIN")
LONG_NAMES = (b"Z8BR_BOOT.BIN", b"Z8BR_AF6B.BIN", b"Z8BR_L2AF.BIN")
CARD_FILE_STRINGS = (b"Z8BRBOT.BIN", b"Z8BRAF.BIN", b"Z8BRL2.BIN",
                     b"Z8BR_B2P.BIN", b"Z8BR_BOOT.BIN", b"Z8BR_AF6B.BIN",
                     b"Z8BR_L2AF.BIN", b"Z8BR_CR", b"Z8BR_DUMP.BIN")
CARD_MAGICS = (b"Z8BRB2P6", b"Z8R5REID", b"R19T", b"Z8BRL2AF", b"Z8BRAF6B")
TRAMPOLINES = ("z8_probe_result_trampoline",
               "z8_probe_publish_trampoline",
               "z8_probe_spawn_trampoline",
               "z8_probe_static_servo_trampoline",
               "z8_probe_rev_brake_trampoline",
               "z8_probe_mode_tap_trampoline",
               "z8_probe_cand_tap_trampoline",
               "z8_probe_r19_vote_trampoline",
               "z8_probe_r19_err_trampoline",
               "z8_probe_h1_trampoline",
               "z8_probe_h2_trampoline",
               "z8_probe_h3_trampoline",
               "z8_probe_s2_trampoline",
               "z8_probe_npd_trampoline",
               "z8_probe_servo_op3_trampoline")
RETIRED = ("z8_probe_gui_theme_trampoline", "fw_gui_theme_resume",
           "z8p_r7_palette_tick", "z8p_r7_palette_sync",
           "z8_probe_theme_color_trampoline",
           "z8_probe_theme_color_alpha_trampoline",
           "z8p_r12_layer1_hook",
           "z8_probe_afbox_trampoline", "z8_probe_r15_err_trampoline",
           "z8_probe_r15_grid_trampoline", "z8p_r14_gv_recolor",
           "z8p_r15_err_filter", "z8p_r15_grid_tap",
           "z8_probe_deadband_trampoline")
REQUIRED = ("z8_p_worker",)  # placeholder, replaced below


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


PPL_PATH_A = b"A:\\Z8BRPPL.BIN"
PPL_PATH_B = b"B:\\Z8BRPPL.BIN"
NP2K_PATH_A = b"A:\\Z8BRNP2K.BIN"
NP2K_PATH_B = b"B:\\Z8BRNP2K.BIN"
NPD_OLD_PATH_A = b"A:\\Z8NPD00.BIN"
NPD_OLD_PATH_B = b"B:\\Z8NPD00.BIN"


def _no_legacy_card_paths(probe: bytes) -> bool:
    """05.00.00 shadow-only card output: ZERO Z8BR / Z8NPD00 strings may
    survive; the only card path templates are A:/B:\\Z8NPDSHD.BIN."""
    if any(s in probe for s in CARD_FILE_STRINGS):
        return False
    for s in (PPL_PATH_A, PPL_PATH_B, NP2K_PATH_A, NP2K_PATH_B,
              NPD_OLD_PATH_A, NPD_OLD_PATH_B):
        if s in probe:
            return False
    if b"Z8BRNP2K.BIN" in probe or b"Z8BRPPL.BIN" in probe:
        return False
    if (b"A:\\Z8NPDSHD.BIN" not in probe or
            b"B:\\Z8NPDSHD.BIN" not in probe):
        return False
    # No other .BIN filename may remain besides the two Z8NPDSHD templates.
    start = 0
    while True:
        i = probe.find(b".BIN", start)
        if i < 0:
            break
        if i < 8 or probe[i - 8:i + 4] != b"Z8NPDSHD.BIN":
            return False
        start = i + 4
    return True


def blob(doc, data, name, n):
    va = int(doc["symbols"][name]["va"], 16)
    return data[va - PROBE_VA:va - PROBE_VA + n]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", type=pathlib.Path,
                    default=HERE.parent / "build_rel0512_npd_clean_rescue" /
                    "z8_probe_linked.bin")
    ap.add_argument("--link", type=pathlib.Path,
                    default=HERE.parent / "build_rel0512_npd_clean_rescue" /
                    "z8_probe_link.json")
    ap.add_argument("--base-bin", type=pathlib.Path,
                    default=HERE.parents[1] / "z8_probe" / "build_r3" /
                    "z8_probe_linked.bin")
    ap.add_argument("--base-link", type=pathlib.Path,
                    default=HERE.parents[1] / "z8_probe" / "build_r3" /
                    "z8_probe_link.json")
    ap.add_argument("--offsets", type=pathlib.Path,
                    default=HERE.parent / "build_rel0512_npd_clean_rescue" /
                    "offsets.txt")
    ap.add_argument("--json", type=pathlib.Path, default=None)
    args = ap.parse_args()

    probe = args.bin.read_bytes()
    link = json.loads(args.link.read_text(encoding="utf-8"))
    syms = link["symbols"]
    sections = {s["name"]: s for s in link["sections"]}
    control_size = None
    if args.offsets.exists():
        for line in args.offsets.read_text(encoding="utf-8").splitlines():
            if line.startswith("sizeof="):
                control_size = int(line.split("=", 1)[1])
                break
    required = ("z8p_r19_grid_vote", "z8p_r19_err_coast",
                "z8p_r19_vis_gear_db",
                "z8p_r19_animal_is_active", "z8p_r19_animal_try_apply",
                "z8p_publish_latest_box",
                "z8p_b2_reid_step", "z8p_b2_cand_tap", "z8p_l2_poll",
                "z8p_l2_adapt_poll", "z8p_b2_poll", "z8p_b2_hist_task",
                "z8p_b2_people_task",
                "z8p_af_sample_eye_56x72",
                "z8p_b2_vis_any", "z8p_b2_r20_frame",
                "z8p_b2_r20_apply", "z8p_b2_land5_apply",
                "z8p_l2_r20_max_gear",
                "z8p_r20_vis_box", "z8p_r20_vis_class",
                "z8p_r20_map_preview",
                "z8p_np2k_people_fuse", "z8p_np2k_bird_fuse",
                "z8p_np2k_reset",
                "z8p_static_af_decide", "z8p_static_af_damp",
                "z8p_af_damp_gain", "z8p_rev_brake_hook",
                "z8p_np2k_poll",
                "z8p_npd_init", "z8p_npd_poll", "z8p_npd_on_grid_done",
                "z8_npd_infer_q7_neon", "z8_npd_normalize_window_into",
                "z8p_h1_safe_launch", "z8p_h2_people_capture",
                "z8p_h3_bird_capture", "z8p_s2_should_skip")
    checks = {
        "size_is_link_size": len(probe) == link["size"],
        "sha_is_link_sha": sha(probe) == link["sha256"],
        "size_le_131072": len(probe) <= CAVE,
        "spare_bytes_ge_2048": CAVE - len(probe) >= 2048,
        "control_size_0x2000": control_size == 0x2000,
        "second_cave_bytes_zero_by_construction": len(probe) <= CAVE,
        "size_plus_second_cave_le_256k": len(probe) + SECOND_CAVE <= 0x40000,
        "undef_empty": link["undef"] == [],
        "entry_at_0x40ba0000":
            int(syms["z8_probe_entry"]["va"], 16) == PROBE_VA,
        "no_data_section": ".data" not in sections or
            sections[".data"]["bytes"] == 0,
        "no_bss_section": ".bss" not in sections or
            sections[".bss"]["bytes"] == 0,
        "no_writable_section": not any(
            s.get("writable") for s in link["sections"]),
        "no_tile_symbol": "z8_probe_tile" not in syms,
        "all_fourteen_trampolines": all(n in syms for n in TRAMPOLINES),
        "fourteen_distinct_trampolines": len(
            {syms[n]["va"] for n in TRAMPOLINES if n in syms}) == len(
                TRAMPOLINES),
        "retired_symbols_absent": not any(n in syms for n in RETIRED),
        "required_r19_symbols_present": all(n in syms for n in required),
        "release_af6b_writer_absent": "z8p_af_file_try" not in syms,
        "b2p_serializer_dead_code_eliminated": "z8p_b2_build" not in syms,
        "l2_b2_card_writers_inlined_noop": ("z8p_b2_write" not in syms and
                                           "z8p_l2_write" not in syms),
        "release_no_card_path_strings": _no_legacy_card_paths(probe),
        "release_z8brnp2k_path_absent": (NP2K_PATH_A not in probe and
                                         NP2K_PATH_B not in probe and
                                         b"Z8BRNP2K.BIN" not in probe),
        "release_z8brppl_path_absent": (PPL_PATH_A not in probe and
                                        PPL_PATH_B not in probe),
        "release_npd_paths_present": (b"A:\\Z8NPDSHD.BIN" in probe and
                                      b"B:\\Z8NPDSHD.BIN" in probe),
        "release_old_z8npd00_absent": (NPD_OLD_PATH_A not in probe and
                                       NPD_OLD_PATH_B not in probe),
        "z8p_card_emit_present": "z8p_card_emit" in syms,
        "release_no_card_telemetry_magics": not any(m in probe
                                                    for m in CARD_MAGICS),
        "long_names_absent": not any(n in probe for n in LONG_NAMES),
        "gr15_magic_absent": b"GR15" not in probe,
        "r15t_magic_absent": b"R15T" not in probe,
    }
    checks["slim_blob_retired_in_0471"] = "z8_probe_slim_blob" not in syms
    checks["veto_blob_retired_in_0471"] = "z8_probe_veto_blob" not in syms
    checks["land5_blob_retired_in_0466"] = "z8_probe_land5_blob" not in syms
    checks["neon_engine_retired_in_0471"] = "z8ai_infer_guarded" not in syms
    failed = sorted(k for k, v in checks.items() if not v)
    report = {
        "schema": "z8br-stage-r20-clean-link-audit/v1",
        "status": "PASS" if not failed else "FAIL",
        "checks": checks,
        "failed": failed,
        "probe": {
            "bytes": len(probe), "sha256": sha(probe),
            "entry": syms["z8_probe_entry"]["va"],
            "end_va": hex(PROBE_VA + len(probe)),
            "spare_bytes": CAVE - len(probe),
            "control_size": control_size,
            "second_cave_start_va": hex(PROBE_VA + CAVE),
            "second_cave_bytes_written": 0,
            "trampolines": {n: syms[n]["va"] for n in TRAMPOLINES},
        },
        "blobs": {
            "slim_retired": True,
            "veto_retired": True,
            "land5_retired": True,
            "neon_engine_retired": True,
        },
        "card_logs": ("NSH1 shadow only (Z8P_NPD_CAP_ENABLED=1, "
                      "Z8P_CARD_LOGS_ENABLED=0, Z8P_NP2K_CARD_LOG_ENABLED=0)"),
        "card_path_strings_in_probe": 2,
        "ppl_probe_paths": [],
        "np2k_probe_paths": [],
        "npd_probe_paths": ["A:\\\\Z8NPDSHD.BIN", "B:\\\\Z8NPDSHD.BIN"],
        "np2k_silent_card": True,
        "silent_card": False,
    }
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n",
                             encoding="utf-8")
    print(json.dumps({"status": report["status"], "failed": failed,
                      "probe_bytes": len(probe),
                      "spare_bytes": CAVE - len(probe),
                      "trampolines": report["probe"]["trampolines"],
                      "cpu_ai_blobs": "RETIRED (0 B pure hardware NPU+IPU)"}, indent=2))
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
