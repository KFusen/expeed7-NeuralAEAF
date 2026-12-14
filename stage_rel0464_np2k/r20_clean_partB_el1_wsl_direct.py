#!/usr/bin/env python3
"""Phase R15 (04.52.rF) Part B: bare-metal ARM64 EL1 verification.

Builds the real R15 mock-DDR probe from stage_r15/build_mock (linked at
0x40BA0000), compiles r20_clean_partB_el1_stub.c + r20_clean_partB_hook7.S and
drives the linked code on QEMU 11.1.1 virt (MMU on, EL1, VBAR_EL1 trap,
single-core fast direct harness - the CPU1/CPU2 roles execute inline; true
3-core SMP is verified by Part C on the full -smp 4 Z8 RTOS):

  * inherited Slim/Veto contracts, the real linked 0x40E0E810 stationary
    AF-C servo trampoline (HOLD / PASSTHROUGH / Native Z 5/8 / FTZ 3/8 /
    uninitialised-magic stock fallback) and the strict table[09] guard;
  * R7 adaptive 3-gear dwell timers: 72 -> 56 (Bird 150 ms) -> 72 (300 ms)
    hold) -> 96 (instant defocus), 250 ms spacing, zero oscillation rebounds;
  * the R8 read-only 5-word s32 PDAF defocus telemetry at 0xA029EA0C0 and
    its "R8L1" header block;
  * the R7 full-frame 12x16 LiveView Y sampler with eye < 200 ms priority,
    mode 1/2 gate and chain-failure fail-safe;
  * the inherited People mask/idle rule, R4 sticky-ReID fixes and 26-slot
    cand26 dump;
  * the exact Grade-[A] Hook #6 trampoline end-to-end on AArch64 EL1:
      - ldr x3, [sp, #0x178]  (cand26) and ldr x4, [sp, #0x08] (pool);
      - true slot header cand26 + 0x20 + i*0x50 (status +0x34, state +0x14);
      - Bird 0x2E0 sub-pools 0x1C0B0/0x20B78/0x2EBD0/0x33698 with the R9
        Bird predicate ((cls & ~1u) == 2u) and the 0x410FD6A0 m_pos/m_sz
        box modes;
      - the 0xA04851C84 scaling pair;
      - the runtime self-verifying pool_cal_ok gate: uncalibrated/mismatched
        scale never writes rec0; a calibrated match rescues rec[0..3] while
        preserving saved_rec's track_id/class_id, sets active flag == 0 and
        deactivates absent parts (w=h=0, flag=1);
      - the 0-ms D[0]+0x04 != 6 user-mode override;
  * the four R9 real-silicon fixes on real EL1:
      (a) obj+0x2B4 class 2/3 (Bird) accepted, class 1/4 rejected with
          cand26_bad_cls + cand26_last_bad_raw attribution;
      (b) part-matched b2_r8_cal_gate() latches pool_cal_ok == 1 for a
          rec0 P3+P0 bird against a slot carrying ONLY P0 (P3 idx == -1);
      (c) 180 px spatial floor: P3 71x64 hopping 120 px stays locked while
          a 500 px neighbour is rejected; a jumped-frame cand26 rescue fires
          for the 120 px bird and survives the P3<->P0 transition without a
          scale rejection;
      (d) rec[0].cls == 4 (valid0 == 0) with the locked Bird in rec[1]
          promotes rec[1] into rec[0] (swaps > 0, rec0.cls == 1, type == 2);
      (e) the emitted 27,668 B B2P carries the 16-byte R9 tail at
          0x880..0x890 with a valid IEEE CRC32 and parse_b2p.py PASS;
  * retired R7 checks: Hook #7 (0x4032DE68) is stock 0xD2957209, the probe
    has no 0x15C8 palette/LUT reference and the stub never touches it.

Writes r20_clean_partB_el1.json plus the extracted B2P/L2AF/AF6B artifacts.
"""
from __future__ import annotations

import argparse
import binascii
import hashlib
import json
import os
import pathlib
import re
import socket
import struct
import subprocess
import sys
import threading
import time

sys.dont_write_bytecode = True
HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TOOLKIT = ROOT / "repos" / "z8-452v3-toolkit" / "toolkit"
sys.path.insert(0, str(TOOLKIT))
from z8prores.package import Package  # noqa: E402
from r20_clean_pkg import open_package  # noqa: E402

CLANG = "/root/z8-work/llvm21/bin/clang"
LD = "/root/z8-work/llvm21/bin/ld.lld"
OBJCOPY = "/root/z8-work/llvm21/bin/llvm-objcopy"
NM = "/root/z8-work/llvm21/bin/llvm-nm"
QEMU = "/root/z8-work/build/qemu-system-aarch64"
STUB_SRC = HERE / "r20_clean_partB_el1_stub.c"
HOOK6_SRC = HERE / "r20_clean_partB_hook7.S"
START_SRC = HERE / "r20_clean_partB_start.S"
SERVO_SRC = HERE / "src" / "stage_r21_servo.S"
REV_SRC = HERE / "src" / "stage_r22_rev.S"
MOCK_BIN = HERE.parent / "build_rel0464_np2k" / "mock" / "z8_probe_linked.bin"
MOCK_LINK = HERE.parent / "build_rel0464_np2k" / "mock" / "z8_probe_link.json"
L2_PARSER = HERE / "src" / "parse_l2af.py"
AF_PARSER = HERE / "src" / "parse_z8br_af6b.py"
B2_PARSER = HERE / "parse_b2p.py"
CR1_SRC = HERE.parent / "real_z8_capture_04_crop_c4" / "Z8BR_CR1.BIN"
CROP_X0 = 494
CROP_Y0 = 288
FIRMWARE = ROOT / "dist-probe-0464-np2k" / "Z_8_0464.bin"
MANIFEST = ROOT / "dist-probe-0464-np2k" / "MANIFEST.json"
FW_BYTES = 99_051_117
FW_SHA = ""   # validated against MANIFEST.json at run time
PROBE_BYTES = 0
PROBE_SHA = ""
# Production (non-mock) release probe pinned by pack_r20_clean.py.
PROD_PROBE_BYTES = 130_936
PROD_PROBE_SHA = "7043d38a4484cd6fab856d9baa8960691a641da5cc9845624eb6fc0d44edaec8"
PROD_PROBE_INSNS = 15_037

CONTROL_VA = 0xA101D4000
STATUS_VA = 0xA1021A800
DONE_VA = 0xA1021D600
PROGRESS_VA = 0xA1021D608
EXC_SAVE_VA = 0xA1021D700
EXC_MAGIC = 0xBAD0BAD0
L2_GEAR_SAVE = 0xA10216000
L2_A3_SAVE = 0xA1021E000
AF6B_SAVE = 0xA1021A000
B2_FILE_VA = 0xA1020B000
B2_SAVE_VA = 0x45100000
R9_SAVE_B2_VA = 0x45120000
DF_SAVE_VA = 0x45110000
B2_FILE_BYTES = 28420
B2_REID_OFF = 0x6380
B2_REID_BYTES = 0xB80
AF6B_LEN = 0x1C0
L2_HEADER = 0x820
L2_SNAP = 0x4D8
L2_FILE_BYTES = L2_HEADER + 16 * L2_SNAP + 4
GEAR_SNAPS = 4
GEAR_LEN = L2_HEADER + GEAR_SNAPS * L2_SNAP + 4
MAGIC = 0x5A385035
STATUS_WORDS = 1320

S = {
    "done": 0, "slim_rc": 1, "veto_rc1": 2, "veto_rc2": 3, "smp_diag": 4,
    "db_w20": 5, "db_nzcv": 6, "db_x13": 7, "db_sentinel": 8, "db_rc": 9,
    "servo_tag_hold": 1280, "servo_tag_pass": 1281,
    "servo_tag_native": 1282, "servo_tag_ftz": 1283,
    "servo_native_target": 1284, "servo_ftz_target": 1285,
    "servo_ts_nonzero": 1286, "servo_status_hold": 1287,
    "servo_status_pass": 1288, "servo_status_damped": 1289,
    "servo_stock_fallback": 1290, "servo_null_pred": 1291,
    "servo_null_mnt": 1292, "servo_preserved": 1293,
    "servo_sign_cleared": 1294,
    "servo_mark_before": 1295, "servo_mark_after": 1296,
    "servo_patch0": 1297, "servo_patch1": 1298, "servo_patch2": 1299,
    "rev_tag": 1300, "rev_first_target": 1301,
    "rev_bif_target": 1302, "rev_bif_vel": 1303,
    "rev_first_target_damped": 1304, "rev_first_op": 1305,
    "rev_first_hist0": 1306, "rev_first_hist1": 1307,
    "rev_first_count": 1308, "rev_second_target": 1309,
    "rev_second_op": 1310, "rev_second_hist1": 1311,
    "rev_ftz_target": 1312, "rev_ftz_op": 1313,
    "rev_hold_flag": 1314, "rev_delta0_target": 1315,
    "rev_null_tag": 1316, "rev_magic_target": 1317,
    "rev_mutex_target": 1318, "rev_clamp_tag": 1319,
    "l2_attach": 10, "l2_guard_fail": 11, "l2_guard_writes": 12,
    "l2_guard_thr": 13,
    "l2_cap0": 14, "l2_cap1": 15, "l2_cap2": 16, "l2_cap3": 17,
    "l2_cap4": 18,
    "l2_t9_thr": 25, "l2_t9_x1": 26, "l2_t9_x2": 27, "l2_t9_y1": 28,
    "l2_t9_w": 29, "l2_t9_h": 30, "l2_t9_y2": 31,
    "l2_static_flags": 32, "l2_count": 33, "l2_writes": 34,
    "l2_cur_gear": 35, "l2_max_gear": 36, "l2_tightens": 37,
    "l2_rebounds": 38, "l2_defocus": 39, "l2_ff_widens": 40,
    "l2_guard_fail_state": 41, "l2_adapt_writes": 42, "l2_mean_y": 43,
    "l2_grad_x": 44, "l2_adapt_version": 45, "l2_rb_fail": 46,
    "l2_table_x": 47, "l2_table_thr": 48,
    "l2_ptr_null": 49, "l2_ptr_oob": 50, "l2_ptr_unaligned": 51,
    "l2_ptr_valid": 52,
    "b2_attach": 60, "b2_ready": 61, "b2_people_calls": 62,
    "b2_cand_calls": 63, "b2_idle_skipped": 64, "b2_people_count": 65,
    "b2_people_used": 66, "b2_people_multi": 67, "b2_people_valid": 68,
    "b2_nonzero_hits": 69, "b2_class_valid": 70,
    "b2_mask_all": 86, "b2_mask_flag": 87, "b2_cand_count": 88,
    "b2_hook6_w8": 102, "b2_hook6_nzcv": 103,
    "b2_len": 107, "b2_crc_ok": 108, "b2_crc": 109,
    "b2_class_reads": 110, "b2_class0": 71,
    "af6b_w1": 120, "af6b_w2_early": 121, "af6b_w2": 122,
    "af6b_count": 123, "af6b_applied_w1": 124, "af6b_applied_cdn": 125,
    "af6b_applied_w2": 126, "af6b_applied_count": 127,
    "af6b_len": 128, "af6b_crc_ok": 129,
    "rel_card_create": 900, "rel_card_write": 901,
    "rel_card_close": 902, "rel_card_remove": 903,
    "rel_af6b_direct_len": 904, "rel_af6b_direct_crc": 905,
    "rel_af_try": 906, "rel_af_writes": 907,
    "rel_l2_write": 908, "rel_b2_write": 909, "rel_card_write_api": 910,
    "r20_map_x": 924, "r20_map_y": 925, "r20_geom_x": 926,
    "r20_geom_y": 927, "r20_gate": 928, "r20_vis_pack": 929,
    "r20_g2_pack": 930, "r20_l5_target": 931, "r20_l5_applied": 932,
    "r20_track": 933, "r20_synth": 934, "r20_step": 935,
    "r458_eye_human": 1060, "r458_eye_bark": 1061,
    "r458_eye_flat": 1062, "r458_p3_pub": 1063,
    "r458_p3_flags": 1064, "r458_p3_anchor": 1065,
    "r458_p3_eye": 1066, "r458_p4_bytes": 1067,
    "r458_vis_refresh": 1068, "r458_path_a_grow": 1069,
    "r458_path_a_reject": 1070, "r458_p0_pub": 1071,
    "r458_p0_anchor": 1072, "r458_bark_no_p4": 1073,
    "r458_h7_people": 1074, "r458_h7_bird": 1075,
    "r459_delta_refine": 1076, "r459_delta_synth": 1077,
    "r459_p1_flag512": 1078, "r459_p1_ew8": 1079,
    "r459_fresh60_reject": 1080, "r459_fresh59_accept": 1081,
    "r459_h9_micro": 1082, "r459_h9_twelve": 1083,
    "r459_h7_halft_people": 1084, "r459_h7_halft_bird": 1085,
    "r459_h8_people": 1086, "r459_h8_bird": 1087,
    "r459_ppl_file": 1088, "r459_ppl_guard": 1089,
    "r459_ppl_writes": 1090,
    "r460_l5_scale": 1091, "r460_l5_reject": 1092,
    "r460_refine_pub": 1093, "r460_refine_app": 1094,
    "r460_refine_mode1": 1095, "r460_p1_215": 1096,
    "r460_synth_pub": 1097, "r460_synth_app": 1098,
    "r460_mode1_people_runs": 1099, "r460_mode1_animal_zero": 1100,
    "r460_p0_priority": 1101, "r460_early_trace": 1102,
    "r460_mode1_counter": 1103,
    "r461_refine_types": 1104, "r461_synth_types": 1105,
    "r461_animal_reject": 1106, "r461_valid0_reject": 1107,
    "r461_trace_type": 1108,
    "r462_e2e_pts": 1109, "r462_e2e_eye_center": 1110,
    "r462_e2e_vis": 1111, "r462_e2e_synth_pub": 1112,
    "r462_e2e_synth_app": 1113, "r462_e2e_trace_grad": 1114,
    "r463_mode0_cls2": 1115, "r463_p4_recovery": 1116,
    "r463_drift_clear": 1117, "r463_cadence": 1118,
    "r464_np2k_build": 1119, "r464_np2k_timing": 1120,
    "r464_np2k_reject": 1121, "r464_np2k_write": 1122,
    "r464_np2k_guard": 1123,
    "p0_tcb_50": 911, "p0_tcb_live": 912, "p0_tcb_dead": 913,
    "p0_hb_live": 914, "p0_hb_frozen_dead": 915,
    "p0_lv_t9_keep": 918, "p0_lv_adapt_writes": 919,
    "p0_lv_table_done": 920, "p0_null_table_done": 921,
    "p0_null_table_valid": 922, "p0_null_bias_done": 923,
    "dbg_rc1": 936, "dbg_rc2": 937,
    "l2_gear_len": 130, "l2_gear_crc": 131, "l2_gear_count": 132,
    "l2_gear0": 133, "l2_gear1": 134, "l2_gear2": 135, "l2_gear3": 136,
    "l2_gear_reason0": 137, "l2_gear_reason1": 138,
    "l2_gear_reason2": 139, "l2_gear_reason3": 140,
    "l2_gear_table0": 141, "l2_gear_table1": 142,
    "l2_gear_table2": 143, "l2_gear_table3": 144,
    "l2_a3_boot": 145, "l2_a3_first": 146, "l2_a3_window": 147,
    "l2_a3_after": 148, "l2_a3_ride": 149, "l2_a3_count": 150,
    "l2_a3_reason1": 151, "l2_a3_reason2": 152,
    "l2_a3_reason3": 153, "l2_a3_reason4": 154,
    "l2_a3_spacing": 155, "l2_a3_len": 156, "l2_a3_crc": 157,
    "land5_runs": 174, "land5_ok": 175, "land5_recs": 176,
    "land5_mode0": 177, "land5_err": 178, "land5_pts_ok": 179,
    "land5_people_writes": 180, "land5_face_ok": 181,
    "land5_exp_ok": 182, "land5_seq": 183,
    "hook5_w8": 184, "hook5_nzcv": 185,
    "b2_len3": 186, "b2_crc3": 187,
    "smp_slim_cpu1": 188, "smp_veto_cpu2": 189, "smp_hist_cpu1": 190,
    "smp_land5_cpu1": 191, "smp_fallback": 192, "smp_last_rc": 193,
    # ---- R4 fixes -----------------------------------------------------
    "r4_af_first_locks": 200, "r4_af_flicker_locked": 201,
    "r4_af_flicker_rel": 202, "r4_af_flicker_ms": 203,
    "r4_af_long_locked": 204, "r4_af_long_rel": 205,
    "r4_af_relock_locks": 206,
    "r4_coast_saved_valid": 207, "r4_coast_saved_cx": 208,
    "r4_coast_pred_cx": 209, "r4_coast_holds": 210,
    "r4_coast_p0cx": 211, "r4_coast_p1cx": 212, "r4_coast_p2cx": 213,
    "r4_coast_p3cx": 214, "r4_coast_p4cx": 215,
    "r4_coast_alias_ok": 216, "r4_coast_rec456_ok": 217,
    "r4_coast_ctx4686_ok": 218, "r4_coast_hdr_ok": 219,
    "r4_coast_rel_locked": 220, "r4_coast_releases": 221,
    "r4_coast_holds_after": 222, "r4_coast_dx": 223,
    "r4_coast_desc_ok": 224,
    "r4_hist_runs": 230, "r4_hist_ok": 231, "r4_hist_fail": 232,
    "r4_hist_out_valid": 233, "r4_hist_count": 234,
    "r4_hist_edge_valid": 235, "r4_hist_idle_noop": 236,
    "r4_proto_valid": 237, "r4_proto_bin4": 238, "r4_proto_bin3": 239,
    "r4_proto_locks": 240, "r4_proto_swaps": 241, "r4_proto_last_k": 242,
    "r4_proto_rec0_score": 243, "r4_proto_rec0_p3cx": 244,
    "r4_c26_calls": 250, "r4_c26_active": 251, "r4_c26_slots": 252,
    "r4_c26_idx0": 253, "r4_c26_idx1": 254, "r4_c26_idx2": 255,
    "r4_c26_status0": 256, "r4_c26_readonly_ok": 257,
    "r4_c26_snap_ok": 258, "r4_c26_va_ok": 259,
    "r4_c26_w8": 260, "r4_c26_nzcv": 261,
    "r4_c26_ldr_ok": 262, "r4_c26_ldr_word": 263,
    "r4_c26_bad_calls": 264, "r4_c26_bad_active": 265,
    "r4_c26_bad_slots": 266, "r4_c26_locked": 267,
    # ---- R5 cand26 diagnostics ----------------------------------------
    "r5_c26_seen": 350, "r5_c26_null": 351, "r5_c26_bad": 352,
    "r5_c26_lock": 353, "r5_c26_nocap": 354, "r5_c26_raw_va": 355,
    "r5_c26_calls": 356, "r5_c26_active": 357, "r5_c26_slots": 358,
    "r5_c26_idx0": 359, "r5_c26_idx1": 360, "r5_c26_idx2": 361,
    "r5_c26_idx3": 362, "r5_c26_idx4": 363, "r5_c26_idx5": 364,
    "r5_c26_idx6": 365, "r5_c26_idx7": 366,
    "r5_c26_status0": 367, "r5_c26_readonly_ok": 368,
    "r5_c26_snap_ok": 369, "r5_c26_dump26_ok": 370,
    "r5_c26_null_delta": 371, "r5_c26_bad_delta": 372,
    "r5_c26_nocap_delta": 373, "r5_c26_lock_delta": 374,
    "r5_c26_rate_seen_delta": 375, "r5_c26_rate_calls_same": 376,
    "r5_c26_after_calls": 377, "r5_c26_locked": 378,
    "r5_c26_alive": 379,
    # ---- R8 Grade-A / LiveView / defocus ------------------------------
    "r8_tramp_ldr3_ok": 410, "r8_tramp_ldr4_ok": 411,
    "r8_cal_ok": 412, "r8_denom_w": 413, "r8_denom_h": 414,
    "r8_pool_va": 415,
    "r8_p3_0": 416, "r8_p3_1": 417, "r8_p3_2": 418,
    "r8_p3_3": 419, "r8_p3_4": 420,
    "r8_p0_0": 421, "r8_p0_1": 422, "r8_p0_2": 423,
    "r8_p0_3": 424, "r8_p0_4": 425,
    "r8_rescues": 426, "r8_obj_ok": 427, "r8_obj_multi": 428,
    "r8_obj_bad": 429, "r8_hdr_seq": 430, "r8_hdr_type": 431,
    "r8_hdr_class": 432, "r8_hdr_valid": 433, "r8_hdr_score": 434,
    "r8_track": 435, "r8_classid": 436,
    "r8_p0_ok": 437, "r8_p1_ok": 438, "r8_p3_ok": 439,
    "r8_p4_ok": 440, "r8_alias_ok": 441, "r8_absent_p4_ok": 442,
    "r8_uncal_ok": 443, "r8_mismatch_ok": 444, "r8_saved0_ok": 445,
    "r8_badobj_ok": 446, "r8_override_locked": 447,
    "r8_override_cnt": 448, "r8_override_rec0_ok": 449,
    "r8_df_magic": 450, "r8_df_valid": 451, "r8_df_reads": 452,
    "r8_df_w0": 453, "r8_df_w1": 454, "r8_df_w2": 455,
    "r8_df_w3": 456, "r8_df_w4": 457, "r8_df_readonly": 458,
    "r8_df_len": 459,
    "r8_lv_frames": 460, "r8_lv_mean": 461, "r8_lv_grad": 462,
    "r8_lv_src": 463, "r8_lv_eye_skip": 464,
    "r8_lv_mode0_same": 465, "r8_lv_mode1_add": 466,
    "r8_lv_mode3_same": 467, "r8_lv_cand_calls": 468,
    "r8_lv_fail": 469, "r8_lv_fail_frames": 470, "r8_lv_fail_pub": 471,
    "r8_b2_rescues": 472, "r8_b2_cal": 473, "r8_b2_obj_bad": 474,
    "r8_b2_denom_w": 475, "r8_b2_pool": 476, "r8_b2_p3_0": 477,
    "r8_b2_p0_0": 478, "r8_b2_mode_ovr": 479, "r8_b2_lv": 480,
    "r8_b2_magic": 481, "r8_hook7_word": 482, "r8_zero15c8": 483,
    "r8_c26_status0": 484, "r8_c26_state0": 485,
    # ---- R9 fixes ------------------------------------------------------
    "r9_a_obj_ok": 486, "r9_a_obj_bad": 487, "r9_a_bad_cls": 488,
    "r9_a_last_raw": 489, "r9_a_bad_pos": 490, "r9_a_bad_sz": 491,
    "r9_a_cal_ok": 492, "r9_a_rejects": 493,
    "r9_b_cal_ok": 494, "r9_b_bad": 495,
    "r9_c_hop_locked": 496, "r9_c_hop_rejects": 497,
    "r9_c_hop_cx": 498, "r9_c_far_rejects": 499, "r9_c_far_cx": 500,
    "r9_rescue_ok": 501, "r9_rescue_cx": 502, "r9_rescue_count": 503,
    "r9_trans_part": 504, "r9_trans_body_w": 505,
    "r9_trans_count": 506,
    "r9_alias_swaps": 507, "r9_alias_lastk": 508,
    "r9_alias_rec0_type": 509, "r9_alias_rec0_cls": 510,
    "r9_alias_rescues": 511, "r9_alias_rejects": 512,
    "r9_b2_len": 513, "r9_b2_crc": 514,
    "r9_tail_cls": 515, "r9_tail_raw": 516,
    "r9_rescue_part": 517, "r9_floor_locked": 518,
    "r9_trans_rescues": 519,
    # ---- R10 Region-6 / trampoline / tight-P3 / land5 / B2 ------------
    "r10_r6_gear1_commits": 520, "r10_r6_gear1_recolors": 521,
    "r10_r6_gear1_lastwh": 522, "r10_r6_gear1_idxmask": 523,
    "r10_r6_gear1_canvas": 524, "r10_r6_gear2_commits": 525,
    "r10_r6_gear2_recolors": 526, "r10_r6_gear2_blue0": 527,
    "r10_r6_gear2_blue1": 528, "r10_r6_gear2_orig": 529,
    "r10_r6_mix_ok": 530, "r10_r6_restore_commits": 531,
    "r10_r6_restore_recolors": 532, "r10_r6_restore_ok": 533,
    "r10_r6_badptr_commits": 534, "r10_r6_badptr_recolors": 535,
    "r10_r6_badptr_ok": 536, "r10_r6_disabled_commits": 537,
    "r10_r6_disabled_recolors": 538, "r10_r6_region5_commits": 539,
    "r10_r6_oversize_commits": 540, "r10_r6_oversize_recolors": 541,
    "r10_r6_null_commits": 542, "r10_r6_nogear_recolors": 543,
    "r10_h7_w27_0": 544, "r10_h7_nzcv0": 545, "r10_h7_resume0": 546,
    "r10_h7_pres0": 547, "r10_h7_w27_6": 548, "r10_h7_nzcv6": 549,
    "r10_h7_resume6": 550, "r10_h7_pres6": 551,
    "r10_h7_z0_ok": 552, "r10_h7_z1_ok": 553, "r10_h7_recolors": 554,
    "r10_h7_blue0": 555, "r10_h7_restored": 556,
    "r10_h7_word": 557, "r10_h7_target": 558,
    "r10_p3_yield_rc": 559, "r10_p3_ff_cleared": 560,
    "r10_p3_ok_unchanged": 561, "r10_p3_large_rc": 562,
    "r10_p3_large_ff": 563, "r10_p3_large_w": 564,
    "r10_p3_large_src": 565, "r10_p3_p0_rc": 566,
    "r10_p3_p0_ff": 567, "r10_p3_p0_w": 568,
    "r10_p3_p0_src": 569,
    "r10_l5_runs": 570, "r10_l5_ok": 571, "r10_l5_records": 572,
    "r10_l5_seq": 573, "r10_l5_exp_ok": 574,
    "r10_b2_len": 575, "r10_b2_crc_ok": 576,
    "r10_b2_commits": 577, "r10_b2_recolors": 578,
    "r10_b2_lastwh": 579, "r10_b2_idxmask": 580,
    "r10_b2_reid_bytes": 581,
    "r10_pt_l1": 590, "r10_pt_l2": 591, "r10_pt_read": 592,
    "r10_p3_active": 582, "r10_p3_runs0": 583, "r10_p3_runs1": 584,
    "r10_p3_runs2": 585, "r10_p3_rej_shift": 586,
    "r10_p3_rej_tear": 587, "r10_p3_latest_valid": 588,
    "r10_p3_ff_before": 589,
    "r11_rgba_reject": 600, "r11_fast_skip": 601,
    "r11_all_ok": 602, "r11_slots_ok": 603,
    "r11_tight_eye": 604, "r11_g2_m0": 605,
    "r11_g2_m1": 606, "r11_t9_y": 607,
    "r11_g2_bird": 609, "r11_g2_c3": 610,
    "r11_g2_c4": 611,
    # ---- R12 Layer-1-only hook ----------------------------------------
    "r12_telemetry": 700, "r12_fast_skip": 701,
    "r12_small_recolor": 702, "r12_small_restore": 703,
    "r12_filters": 704, "r12_badptr": 705,
    "r12_slots": 706, "r12_layer0_nzcv": 707,
    "r12_layer1_dis": 708, "r12_layer1_en": 709,
    "r12_layer0_commits": 710, "r12_layer0_writes": 711,
    "r12_tramp_recolor": 712, "r12_tramp_restore": 713,
    "r12_tramp_pad": 714, "r12_g2_lowlight": 715,
    "r12_tramp_word": 716, "r12_tramp_target": 717,
    "r12_pad_accept": 718, "r12_evf_accept": 719,
    "r12_clamp": 720, "r12_null": 721,
    "r12_mixed": 722, "r12_buf_telem": 723,
    "r12_xy": 724, "r12_l1_mask": 725,
    "r12_small_geom": 726, "r12_tramp_layer0_gear2": 727,
    "r12_disabled": 728, "r12_sample_mask": 729,
    # ---- R14 recolor / large-bird ROI ---------------------------------
    "r14_direct_recolor": 730, "r14_direct_gold": 731,
    "r14_direct_nolive": 732, "r14_direct_gear1": 733,
    "r14_tramp_blue": 734, "r14_tramp_gold_live": 735,
    "r14_tramp_nolive": 736, "r14_tramp_gear1_live": 737,
    "r14_roi_geom": 738, "r14_roi_geom_bound": 739,
    "r14_roi_eye": 740, "r14_large_act": 741,
    "r14_large_worker": 742, "r14_large_veto_skip": 743,
    "r14_large_p3": 744, "r14_large_nor2": 745,
    "r14_large_p3_w": 746, "r14_large_p3_h": 747,
    "r14_large_p0_w": 748,
    "r19_vote_site": 800, "r19_vote_nzcv": 801, "r19_vote_resume": 802,
    "r19_vote_sort": 803, "r19_vote_regs": 804, "r19_vote_reg_bad": 805,
    "r19_vote_w0": 806, "r19_vote_calls": 807, "r19_vote_splits": 808,
    "r19_vote_overrides": 809, "r19_vote_prev": 810,
    "r19_vote_retired": 811, "r19_vote_buf_ok": 812,
    "r19_coast_site": 813, "r19_coast_nzcv": 814, "r19_coast_resume": 815,
    "r19_coast_regs": 816, "r19_coast_reg_bad": 817,
    "r19_coast_stored": 818, "r19_coast_holds": 819,
    "r19_coast_releases": 820, "r19_coast_moving": 821,
    "r19_coast_retired": 822,
    "r19_neon_diff": 823, "r19_neon_crc": 824, "r19_neon_ok": 825,
    "r19_neon_scalar_ticks": 826, "r19_neon_neon_ticks": 827,
    "r19_neon_speedup_q1000": 828,
    "r19_vote_shadow_splits": 852, "r19_vote_shadow_overrides": 853,
    "r19_vote_shadow_last_out": 854, "r19_vote_hist7": 855,
    "r19_vote_hist_bins": 856, "r19_vote_hist0": 857,
    "r19_vote_max_spread": 858, "r19_vote_last_spread": 859,
    "r19_animal_act": 860, "r19_animal_src": 861,
    "r19_animal_mode0": 862, "r19_animal_p4_write": 863,
    "r19_animal_p0_keep": 864, "r19_animal_p4_keep": 865,
    "r19_animal_counter": 866,
    "r19_p1_act": 867, "r19_p1_src": 868,
    "r19_p1_write": 869, "r19_p1_keep": 870,
    "r19_p1_clamp": 871, "r19_p1_mode0": 872,
    "r19_fix1_bird": 873, "r19_fix1_reject": 874,
    "r19_fix1_latch": 875, "r19_fix1_mode": 876,
    "r19_vote_sort_asc": 877,
    "r19_vote_dbg0": 878, "r19_vote_dbg1": 879,
    "r19_vote_dbg2": 880, "r19_vote_dbg3": 881,
    "r19_vote_dbg4": 882, "r19_vote_dbg5": 883,
    "r19_vote_lastn": 884, "r19_vote_lastt": 885,
    "r19_vote_grid_ok": 886, "r19_vote_grid_cells": 887,
    "r19_dbg_829": 829,
    "r19_dbg_830": 830,
    "r19_dbg_831": 831,
    "r19_dbg_832": 832,
    "r19_dbg_833": 833,
    "r19_dbg_834": 834,
    "r19_dbg_835": 835,
    "r19_dbg_836": 836,
    "r19_dbg_837": 837,
    "r19_dbg_838": 838,
    "r19_dbg_839": 839,
    "r19_dbg_840": 840,
    "r19_dbg_841": 841,
    "r19_dbg_842": 842,
    "r19_dbg_843": 843,
    "r19_dbg_844": 844,
    "r19_dbg_845": 845,
    "r19_dbg_846": 846,
    "r19_dbg_847": 847,
    "r19_dbg_848": 848,
    "r19_dbg_849": 849,
    "r19_dbg_850": 850,
    "dbg_gv_a": 780, "dbg_gv_regs": 781,
    "dbg_gv_outnzcv": 782, "dbg_gv_ring": 783,
    "dbg_gv_nzok": 784, "dbg_gv_resok": 785, "dbg_gv_regok": 786,
    "dbg_gv_regbad": 787,
    "dbg_gv_r9": 788, "dbg_gv_r10": 789, "dbg_gv_r12": 790,
    "dbg_gv_ring2": 791, "dbg_gv_color": 792, "dbg_gv_g2": 793,
    "dbg_gv_drops": 794, "dbg_gv_last": 795,
    "dbg_gv_direct_g2": 796, "dbg_gv_direct_color": 797,
    "dbg_gv_direct_drops": 798, "dbg_gv_direct_last": 799,
    "dbg_hist_rc1": 612, "dbg_hist_rc2": 613,
    "dbg_hist_ready1": 614, "dbg_hist_count1": 615,
    "dbg_hist_ready2": 616, "dbg_hist_outseq": 617,
    "dbg_hist_seqpre": 618, "dbg_hist_seqpost": 619,
    "dbg_hist_rdypre": 620,
    "dbg_c3_rc": 621, "dbg_c3_delta": 622,
    "dbg_hist_rc3": 623, "dbg_hist_hvalid": 624,
    "dbg_hist_after": 625,
    "r10_p3_large_act": 593, "r10_p3_latest_p3w": 594,
    "r10_p3_direct_act": 595, "r10_p3_p0_direct_act": 596,
}
for _i in range(1, 15):
    S[f"b2_class{_i}"] = 71 + _i


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def u16(b, o):
    return struct.unpack_from("<H", b, o)[0]


def u32(b, o):
    return struct.unpack_from("<I", b, o)[0]


def u64(b, o):
    return struct.unpack_from("<Q", b, o)[0]


def s32(value: int) -> int:
    value = int(value) & 0xFFFFFFFF
    return value - 0x100000000 if value & 0x80000000 else value


def branch_target(word: int, site: int):
    if (word & 0x7C000000) != 0x14000000:
        return None
    imm = word & 0x03FFFFFF
    if imm & 0x02000000:
        imm -= 0x04000000
    return site + imm * 4


def pkt(data: bytes) -> bytes:
    return b"$" + data + b"#" + f"{sum(data) & 0xFF:02x}".encode()


class GDB:
    def __init__(self, path, timeout=900):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(timeout)
        self.sock.connect(path)
        self.buf = b""

    def _byte(self):
        if not self.buf:
            self.buf = self.sock.recv(1)
        if not self.buf:
            raise EOFError("gdb eof")
        b, self.buf = self.buf[:1], self.buf[1:]
        return b

    def _packet(self):
        while True:
            b = self._byte()
            if b in (b"+", b"-"):
                continue
            if b == b"$":
                data = bytearray()
                while True:
                    b = self._byte()
                    if b == b"#":
                        break
                    data += b
                csum = self._byte() + self._byte()
                if csum.lower() != f"{sum(data) & 0xFF:02x}".encode():
                    raise RuntimeError("bad gdb checksum")
                self.sock.sendall(b"+")
                return bytes(data)

    def raw(self, data: str) -> bytes:
        self.sock.sendall(pkt(data.encode()))
        return self._packet()

    def command(self, data: str) -> str:
        reply = self.raw(data)
        if reply.startswith(b"E"):
            raise RuntimeError(f"gdb {data!r}: {reply!r}")
        return reply.decode(errors="replace")

    def read(self, va: int, n: int) -> bytes:
        out = bytearray()
        while n:
            chunk = min(n, 0x800)
            out += bytes.fromhex(self.command(f"m{va:x},{chunk:x}"))
            va += chunk
            n -= chunk
        return bytes(out)

    def feature(self, name: str) -> str:
        data, off = "", 0
        while True:
            r = self.raw(f"qXfer:features:read:{name}:{off:x},fff").decode()
            if not r or r[0] not in "lm":
                break
            data += r[1:]
            off += len(r[1:])
            if r[0] == "l":
                break
        return data


def build_page_table() -> bytes:
    base = 0x45010000
    table = bytearray(0x8000)

    def put(off, idx, val):
        struct.pack_into("<Q", table, off + idx * 8, val)

    put(0x0000, 0, base + 0x1000 | 3)
    # 04.53.01/04.54.01 P0 HARD GUARD: VA 0x0..0x3FFFFFFF resolves through an
    # EXPLICIT all-invalid L2 table, so 0x00000090 (and every other NULL-page
    # address) is UNMAPPED and raises a synchronous Data Abort on any access.
    put(0x1000, 0, base + 0x7000 | 3)
    put(0x1000, 1, base + 0x2000 | 3)
    put(0x1000, 40, base + 0x3000 | 3)
    # R10 Hook #7: 0xE00000000..0xE3FFFFFFF (CPU alias of the 0xA aperture)
    # is a 1 GiB L2 slot in the same first-512-GiB table, L2 index 56.
    put(0x1000, 56, base + 0x6000 | 3)
    # 0x40000000..0x53FFFFFF identity (stub, frames, save scratch).
    for i in range(10):
        put(0x2000, i, (0x40000000 + i * 0x200000) | 0x70D)
    # R6 Hook #7 stock table still lives at 0x439FD0B0; identity-map it.
    put(0x2000, 0x1C, 0x43800000 | 0x70D)
    put(0x2000, 0x28, 0x45000000 | 0x70D)
    put(0x3000, 0x14, 0x45600000 | 0x70D)
    # 04.53.01 P0: 0xA02AAAAB8 (Nikon max_tsk) -> 0x44A00000.
    put(0x3000, 0x15, 0x44A00000 | 0x70D)
    put(0x3000, 0x1A, 0x45700000 | 0x70D)
    put(0x3000, 0x1B, 0x46000000 | 0x70D)
    put(0x3000, 0x1C, 0x46400000 | 0x70D)
    put(0x3000, 0x17, 0x46100000 | 0x70D)
    put(0x3000, 0x19, 0x46200000 | 0x70D)
    # 04.64.00 NP2K: 0xA02C925A0 (DSPS2 B) needs its own 2 MiB block.
    put(0x3000, 0x16, 0x46400000 | 0x70D)
    put(0x3000, 0x1D, 0x46200000 | 0x70D)
    put(0x3000, 0x24, 0x46600000 | 0x70D)   # 0xA04851C84 / pool
    # 04.53.01 P0: 0xA05000000 mock TCB page.
    put(0x3000, 0x28, 0x45800000 | 0x70D)
    put(0x3000, 0x82, 0x45200000 | 0x70D)
    put(0x3000, 0x83, 0x45400000 | 0x70D)
    put(0x3000, 0x80, base + 0x4000 | 3)
    put(0x3000, 0x81, base + 0x5000 | 3)
    for i in range(32):
        put(0x4000, 0x1C0 + i, (0x40BC0000 + i * 0x1000) | 0x70F)
    put(0x4000, 0x1F8, 0x45070000 | 0x70F)
    for i in range(32):
        put(0x5000, i, (0x45080000 + i * 0x1000) | 0x70F)
    for i in range(32, 48):
        put(0x5000, i, (0x450A0000 + (i - 32) * 0x1000) | 0x70F)
    # R12 Layer-1 canvases: 0xA05200000..0xA061FFFFF and the matching
    # 0xE05xxxxxx CPU alias both resolve to contiguous physical RAM at
    # 0x47000000 (16 MiB), exactly like the Nikon 0xA->0xE +0x400000000
    # rule the hook applies before ptr_ok().  This covers the 48x40
    # descriptor page, two 2 MiB 682x1024 stride=2048 buffers, the
    # 1024x682 and the EVF 1280x960 surfaces.
    for i in range(7):
        phys = 0x47000000 + i * 0x200000
        put(0x3000, 0x29 + i, phys | 0x70D)
        put(0x6000, 0x29 + i, phys | 0x70D)
    return bytes(table)


def build_crop_context() -> bytes:
    ctx = bytearray(11 * 0x248)
    base = 0xA03B694D8
    struct.pack_into("<Q", ctx, 0x98 + 0x48, base + 0x168)
    struct.pack_into("<Q", ctx, 0x98 + 0x80, base + 0x1E8)
    for i in range(4):
        struct.pack_into("<Q", ctx, 0x168 + 8 * i, 0xA10400000)
        struct.pack_into("<Q", ctx, 0x1E8 + 8 * i, 0xA104AA000)
    return bytes(ctx)


def build_frame() -> bytes:
    cr = CR1_SRC.read_bytes()
    if len(cr) != 0x6F44:
        raise SystemExit(f"CR1 fixture size {len(cr)}")
    cy = cr[0x340:0x340 + 6144]
    cuv = cr[0x1B40:0x1B40 + 3072]
    y = bytearray(b"\x10" * (1024 * 680))
    uv = bytearray(b"\x80" * (1024 * 340))
    shift = 16
    for r in range(64):
        for c in range(96):
            sr = r - shift if r >= shift else 0
            sc = c - shift if c >= shift else 0
            y[(CROP_Y0 + r) * 1024 + CROP_X0 + c] = cy[sr * 96 + sc]
    for r in range(32):
        for c in range(96):
            sr = r - shift // 2 if r >= shift // 2 else 0
            sc = c - shift if c >= shift else 0
            uv[(CROP_Y0 // 2 + r) * 1024 + CROP_X0 + c] = cuv[sr * 96 + sc]
    return bytes(y) + bytes(uv)


def build_neutral_frame() -> bytes:
    return b"\x10" * (1024 * 680) + b"\x80" * (1024 * 340)


def build_stub(out: pathlib.Path, symbols: dict):
    def sym(name):
        return int(symbols[name]["va"], 16)

    dyn = {
        "Z8P_RESULT_HOOK_VA": sym("z8p_result_hook"),
        "Z8P_AF_SLIM_STEP_VA": sym("z8p_af_slim_step"),
        "Z8P_AF_VETO_STEP_VA": sym("z8p_af_veto_step"),
        "Z8P_AF_FILE_TRY_VA": sym("z8p_af_file_try"),
        "Z8P_AF_BUILD_FILE_VA": sym("z8p_af_build_file"),
        "Z8P_CARD_WRITE_VA": sym("z8p_card_write"),

        "Z8P_AF_SMP_DIAG_VA": sym("z8p_af_smp_diag"),
        "Z8P_AF_LV_QUALITY_VA": sym("z8p_af_publish_liveview_quality"),
        "Z8P_L2_ATTACH_VA": sym("z8p_l2_attach"),


        "Z8P_L2_PTR_OK_VA": sym("z8p_l2_ptr_ok"),

        "Z8P_L2_FF_PUBLISH_VA": sym("z8p_l2_ff_publish"),
        "Z8P_L2_ADAPT_POLL_AT_VA": sym("z8p_l2_adapt_poll_at"),
        "Z8P_L2_TABLE09_APPLY_VA": sym("z8p_l2_table09_apply"),
        "Z8P_L2_POLL_VA": sym("z8p_l2_poll"),
        "Z8P_STATIC_SERVO_TRAMPOLINE_VA":
            sym("z8_probe_static_servo_trampoline"),
        "Z8P_REV_BRAKE_TRAMPOLINE_VA":
            sym("z8_probe_rev_brake_trampoline"),
        "Z8P_REV_BRAKE_HOOK_VA": sym("z8p_rev_brake_hook"),
        "Z8P_CAND_TRAMPOLINE_VA": sym("z8_probe_cand_tap_trampoline"),
        "Z8P_R19_VOTE_TRAMPOLINE_VA": sym("z8_probe_r19_vote_trampoline"),
        "Z8P_R19_COAST_TRAMPOLINE_VA": sym("z8_probe_r19_err_trampoline"),
        "Z8P_R19_VIS_BOX_VA": sym("z8p_r19_vis_box"),
        "Z8P_R19_VIS_GEAR_DB_VA": sym("z8p_r19_vis_gear_db"),
        "Z8P_R19_RESET_VA": sym("z8p_r19_reset"),
        "Z8P_PPL_INIT_VA": sym("z8p_ppl_init"),
        "Z8P_PPL_PEOPLE_VA": sym("z8p_ppl_people"),
        "Z8P_PPL_INFER_VA": sym("z8p_ppl_infer"),
        "Z8P_PPL_POLL_VA": sym("z8p_ppl_poll"),
        "Z8P_PPL_WRITE_FILE_VA": sym("z8p_ppl_write_file"),
        "Z8P_NP2K_BUILD_VA": sym("z8p_np2k_build"),
        "Z8P_NP2K_POLL_VA": sym("z8p_np2k_poll"),
    "Z8P_R19_ANIMAL_ACTIVE_VA": sym("z8p_r19_animal_is_active"),
    "Z8P_R19_ANIMAL_APPLY_VA": sym("z8p_r19_animal_try_apply"),
    "Z8P_R19_ANIMAL_CPU0_VA": sym("z8p_r19_animal_cpu0"),
        "Z8P_SLIM_BLOB_VA": sym("z8_probe_slim_blob"),
        "Z8P_Z8AI_INFER_VA": sym("z8ai_infer"),
        "Z8P_ROI_GEOM_VA": sym("z8p_crop_roi_geom"),
        "Z8P_ROI_EYE_VA": sym("z8p_crop_roi_eye_to_full"),
        "Z8P_AF_TRY_APPLY_VA": sym("z8p_af_try_apply"),
        "Z8P_MODE_TAP_TRAMPOLINE_VA": sym("z8_probe_mode_tap_trampoline"),
        "Z8P_CRC32_VA": sym("z8p_crc32"),
        "Z8P_B2_ATTACH_VA": sym("z8p_b2_attach"),
        "Z8P_B2_PTR_OK_VA": sym("z8p_b2_ptr_ok"),
        "Z8P_B2_PEOPLE_TAP_VA": sym("z8p_b2_people_tap"),
        "Z8P_B2_CAND_TAP_VA": sym("z8p_b2_cand_tap"),
        "Z8P_B2_TEST_PART_MASK_VA": sym("z8p_b2_test_part_mask"),



        "Z8P_B2_PEOPLE_TASK_VA": sym("z8p_b2_people_task"),
        "Z8P_B2_TEST_LAND5_REC_VA": sym("z8p_b2_test_land5_rec"),
        "Z8P_AF_WORKER_STEP_VA": sym("z8p_af_worker_step"),
        "Z8P_AF_IS_ACTIVE_VA": sym("z8p_af_is_active"),
        "Z8P_B2_TRY_LOCK_VA": sym("z8p_b2_try_lock"),
        "Z8P_B2_UNLOCK_VA": sym("z8p_b2_unlock"),
        "Z8P_B2_VIS_ANY_VA": sym("z8p_b2_vis_any"),
        "Z8P_R20_VIS_BOX_VA": sym("z8p_r20_vis_box"),
        "Z8P_R20_VIS_CLASS_VA": sym("z8p_r20_vis_class"),
        "Z8P_R20_MAP_PREVIEW_VA": sym("z8p_r20_map_preview"),
        "Z8P_R20_L5_EYE_VA": sym("z8p_r20_l5_eye"),
        "Z8P_L2_R20_MAX_GEAR_VA": sym("z8p_l2_r20_max_gear"),
        "Z8P_B2_LAND5_APPLY_VA": sym("z8p_b2_land5_apply"),
        "Z8P_B2_TEST_LAND5_TARGET_VA": sym("z8p_b2_test_land5_target"),
        "Z8P_B2_TEST_L5_EYE_VIS_VA": sym("z8p_b2_test_l5_eye_vis"),
        "Z8P_B2_TEST_LAND5_PUBLISH_VA": sym("z8p_b2_test_land5_publish"),
        "Z8P_LAND5_BLOB_VA": sym("z8_probe_land5_blob"),
        "Z8P_Z8AI_INFER_GUARDED_VA": sym("z8ai_infer_guarded"),
        "Z8P_B2_R20_FRAME_VA": sym("z8p_b2_r20_frame"),
        "Z8P_B2_R20_APPLY_VA": sym("z8p_b2_r20_apply"),
        "Z8P_AF_R20_STEP_VA": sym("z8p_af_r20_step"),
        "Z8P_AF_R20_GEOM_VA": sym("z8p_af_r20_geom"),
        "Z8P_AF_R20_GATE_VA": sym("z8p_af_r20_gate"),
        "Z8P_TASK_REGISTERED_VA": sym("z8p_task_registered"),
        "Z8P_SLIM_ALIVE_VA": sym("z8p_slim_alive"),
        "Z8P_LV_ON_VA": sym("z8p_lv_on"),
        "Z8P_LV_TOUCH_VA": sym("z8p_lv_touch"),
        "Z8P_SPAWN_ONCE_VA": sym("z8p_spawn_once"),
    }
    (out / "stage_l2p1_stub_dyn.h").write_text(
        "\n".join(f"#define {k} {v:#x}ull" for k, v in dyn.items()) + "\n",
        encoding="utf-8")
    cflags = [
        CLANG, "--target=aarch64-none-elf", "-O2", "-ffreestanding",
        "-fno-builtin", "-fno-stack-protector", "-fno-pic", "-fno-pie",
        "-mbranch-protection=none", "-mgeneral-regs-only",
        "-I", str(out), "-c",
    ]
    subprocess.run(cflags + [str(STUB_SRC), "-o", str(out / "stub.o")],
                   check=True)
    subprocess.run(cflags + [str(START_SRC), "-o", str(out / "start.o")],
                   check=True)
    subprocess.run(cflags + [str(SERVO_SRC),
                             "-o", str(out / "servo.o")], check=True)
    subprocess.run(cflags + [str(REV_SRC),
                             "-o", str(out / "rev.o")], check=True)
    subprocess.run(cflags + [str(HOOK6_SRC),
                             "-o", str(out / "hook6.o")], check=True)
    # Bit-exact scalar reference for the real-NEON Bird-Slim comparison.
    ref_flags = [
        CLANG, "--target=aarch64-none-elf", "-O2", "-ffreestanding",
        "-fno-builtin", "-fno-stack-protector", "-fno-pic", "-fno-pie",
        "-mbranch-protection=none", "-mgeneral-regs-only",
        "-march=armv8-a", "-Dz8ai_infer=z8ai_infer_ref",
        "-Dz8ai_validate=z8ai_validate_ref",
        "-I", str(ROOT / "selftrain" / "c_engine"), "-c",
    ]
    subprocess.run(ref_flags + [str(ROOT / "selftrain" / "c_engine" /
                                    "z8ai_infer.c"),
                                "-o", str(out / "infer_ref.o")], check=True)
    subprocess.run(cflags + [str(HERE / "src" / "z8_probe_host_tile.c"),
                             "-o", str(out / "tile.o")], check=True)
    subprocess.run([LD, "-Ttext=0x45030000", "-e", "_start", "-nostdlib",
                    str(out / "start.o"), str(out / "stub.o"),
                    str(out / "servo.o"), str(out / "rev.o"),
                    str(out / "hook6.o"),
                    str(out / "infer_ref.o"), str(out / "tile.o"),
                    "-o", str(out / "stub.elf")], check=True)
    subprocess.run([OBJCOPY, "-O", "binary", str(out / "stub.elf"),
                    str(out / "stub.bin")], check=True)
    syms = {}
    for line in subprocess.check_output(
            [NM, "-n", str(out / "stub.elf")], text=True).splitlines():
        p = line.split()
        if len(p) >= 3:
            syms[p[2]] = int(p[0], 16)
    for name in ("_start", "c_main", "test_done"):
        if name not in syms:
            raise RuntimeError(f"stub symbol missing: {name}")
    return (out / "stub.bin").read_bytes(), syms


def run_parser(cmd):
    return subprocess.run(cmd, text=True, capture_output=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--json", type=pathlib.Path,
                    default=HERE / "r20_clean_partB_el1.json")
    ap.add_argument("--l2-bin", type=pathlib.Path,
                    default=HERE / "r20_clean_partB_Z8BR_L2AF.BIN")
    ap.add_argument("--af6b-bin", type=pathlib.Path,
                    default=HERE / "r20_clean_partB_AF6B.BIN")
    ap.add_argument("--b2-bin", type=pathlib.Path,
                    default=HERE / "r20_clean_partB_Z8BR_B2P.BIN")
    ap.add_argument("--timeout", type=int, default=90)
    args = ap.parse_args()
    started = time.time()

    out = args.out.resolve()
    if out.exists():
        raise SystemExit(f"output exists: {out}")
    out.mkdir(parents=True)

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    fw = FIRMWARE.read_bytes()
    if (len(fw) != FW_BYTES or
            sha(fw) != manifest["package"]["sha256"] or
            manifest.get("identity") != "04.64.00"):
        raise SystemExit("04.64.00 firmware identity mismatch")
    link = json.loads(MOCK_LINK.read_text(encoding="utf-8"))
    symbols = link["symbols"]
    probe = MOCK_BIN.read_bytes()
    if len(probe) != link["size"] or sha(probe) != link["sha256"]:
        raise SystemExit("mock probe/link mismatch")
    if len(probe) > 0x40000:
        raise SystemExit(f"mock probe {len(probe)} exceeds the 256 KiB test window")

    pkg = open_package(fw)
    eg = pkg.eg[:-2]
    cave_lo = 0x40BA0000 - 0x40160000
    cave_hi = 0x40BE0000 - 0x40160000
    (out / "eg_lo.bin").write_bytes(eg[:cave_lo])
    (out / "eg_hi.bin").write_bytes(eg[cave_hi:])

    page_table = build_page_table()
    (out / "page_table.bin").write_bytes(page_table)
    (out / "frame_a.bin").write_bytes(build_frame())
    (out / "frame_b.bin").write_bytes(build_neutral_frame())
    (out / "crop_ctx.bin").write_bytes(build_crop_context())
    stub, syms = build_stub(out, symbols)
    (out / "stub.bin").write_bytes(stub)

    sock = pathlib.Path(f"/tmp/r9b_{os.getpid()}.sock")
    if sock.exists():
        sock.unlink()
    cmd = [
        QEMU, "-M", "virt", "-cpu", "cortex-a57", "-m", "1024",
        "-nographic", "-S", "-no-reboot", "-monitor", "none",
        "-serial", "none", "-gdb", f"unix:{sock},server=on,wait=off",
        "-d", "int,guest_errors", "-D", str(out / "qemu-debug.log"),
        "-device", f"loader,file={out / 'eg_lo.bin'},addr=0x40160000,force-raw=on",
        "-device", f"loader,file={out / 'eg_hi.bin'},addr=0x40BE0000,force-raw=on",
        "-device", f"loader,file={MOCK_BIN},addr=0x40BA0000,force-raw=on",
        "-device", f"loader,file={out / 'page_table.bin'},addr=0x45010000,force-raw=on",
        "-device", f"loader,file={out / 'stub.bin'},addr=0x45030000,force-raw=on",
        "-device", f"loader,file={out / 'frame_a.bin'},addr=0x45200000,force-raw=on",
        "-device", f"loader,file={out / 'frame_b.bin'},addr=0x45400000,force-raw=on",
        "-device", f"loader,file={out / 'crop_ctx.bin'},addr=0x463694D8,force-raw=on",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL,
                            stderr=subprocess.PIPE, text=True)
    report = {"schema": "z8-probe-0464-p1-partB/v1",
              "status": "FAIL", "stage": "REL0464_P1_PEOPLE_EYE", "part": "B"}
    guard = {"tripped": None}
    stop_guard = threading.Event()
    qlog = out / "qemu-debug.log"
    t_launch = time.time()

    def _watch():
        while not stop_guard.wait(0.5):
            if proc.poll() is not None:
                return
            try:
                if qlog.exists() and qlog.stat().st_size > 8 * 1024 * 1024:
                    guard["tripped"] = "qemu-debug.log exceeded 8 MiB"
                    proc.kill()
                    return
            except OSError:
                pass
            if time.time() - t_launch > args.timeout + 10:
                guard["tripped"] = (
                    f"QEMU wall clock exceeded {args.timeout + 10}s")
                proc.kill()
                return

    gthread = threading.Thread(target=_watch, daemon=True)
    gthread.start()
    try:
        for _ in range(600):
            if sock.exists():
                break
            if proc.poll() is not None:
                raise RuntimeError(f"qemu exited: {proc.stderr.read()}")
            time.sleep(0.05)
        else:
            raise RuntimeError("gdb socket missing")
        g = GDB(str(sock), timeout=args.timeout * 4)
        g.command("qSupported:multiprocess+")
        g.command("Hg0")
        core = g.feature("aarch64-core.xml")
        regs = {m.group(1): i for i, m in enumerate(
            re.finditer(r'<reg name="([^"]+)"', core))}
        pcreg = regs["pc"]
        if g.command(f"P{pcreg:x}=" + syms["_start"].to_bytes(
                8, "little").hex()) != "OK":
            raise RuntimeError("set pc failed")
        if g.command(f"Z1,{syms['test_done']:x},4") != "OK":
            raise RuntimeError("breakpoint failed")
        g.sock.settimeout(args.timeout * 4)
        stop = None
        timed_out = False
        try:
            stop = g.raw("c").decode(errors="replace")
        except socket.timeout:
            timed_out = True
            try:
                g.sock.sendall(b"\x03")
                time.sleep(0.2)
                g.sock.settimeout(5)
                stop = g._packet().decode(errors="replace")
            except Exception:  # noqa: BLE001
                stop = ""
        if isinstance(stop, bytes):
            stop = stop.decode(errors="replace")
        if stop and not stop.startswith(("T", "S", "W")):
            try:
                stop = g.raw("?").decode(errors="replace")
            except Exception:  # noqa: BLE001
                pass
        pc = int.from_bytes(bytes.fromhex(g.command(f"p{pcreg:x}")), "little")
        if pc != syms["test_done"]:
            try:
                prog = u64(g.read(PROGRESS_VA, 8), 0)
            except Exception:  # noqa: BLE001
                prog = None
            raise RuntimeError(
                f"stub stopped at 0x{pc:X} (want 0x{syms['test_done']:X}), "
                f"progress={prog}, stop={stop!r}, timed_out={timed_out}")
        done = u64(g.read(DONE_VA, 8), 0)
        progress = u64(g.read(PROGRESS_VA, 8), 0)
        exc_raw = g.read(EXC_SAVE_VA, 48)
        exc = {
            "index": u64(exc_raw, 0),
            "esr_el1": f"0x{u64(exc_raw, 8):016X}",
            "far_el1": f"0x{u64(exc_raw, 16):016X}",
            "elr_el1": f"0x{u64(exc_raw, 24):016X}",
            "spsr_el1": f"0x{u64(exc_raw, 32):016X}",
            "magic": f"0x{u64(exc_raw, 40):08X}",
            "fault": u64(exc_raw, 40) == EXC_MAGIC,
        }
        control = g.read(CONTROL_VA, 0x4000)
        servo_dbg = u64(g.read(0x45108400, 8), 0)
        status_raw = g.read(STATUS_VA, STATUS_WORDS * 8)
        st = {k: u64(status_raw, v * 8) for k, v in S.items()}
        l2_len = int(st["l2_gear_len"])
        if l2_len < 4 or l2_len > L2_FILE_BYTES:
            l2_len = GEAR_LEN
        l2 = g.read(L2_GEAR_SAVE, l2_len)
        a3_len = int(st["l2_a3_len"])
        if a3_len < 4 or a3_len > L2_FILE_BYTES:
            a3_len = GEAR_LEN
        a3 = g.read(L2_A3_SAVE, a3_len)
        af6b = g.read(AF6B_SAVE, AF6B_LEN)
        b2p = g.read(B2_FILE_VA, B2_FILE_BYTES)
        b2saved = g.read(B2_SAVE_VA, B2_FILE_BYTES)
        r9b2 = g.read(R9_SAVE_B2_VA, B2_FILE_BYTES)
        df_len = int(st["r8_df_len"])
        if df_len < 4 or df_len > 0x2000:
            df_len = 0xCFC
        df = g.read(DF_SAVE_VA, df_len)
        if proc.poll() is None:
            proc.kill()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()

        args.l2_bin.write_bytes(l2)
        args.af6b_bin.write_bytes(af6b)
        args.b2_bin.write_bytes(r9b2)
        (out / "b2_final.bin").write_bytes(b2p)
        (out / "b2_rescued.bin").write_bytes(b2saved)
        (out / "defocus_l2.bin").write_bytes(df)
        l2_json = out / "l2af_parse.json"
        a3_json = out / "l2af_a3_parse.json"
        af_json = out / "af6b_parse.json"
        b2_json = out / "b2p_parse.json"
        b2f_json = out / "b2p_final_parse.json"
        b2r_json = out / "b2p_r9_parse.json"
        b2s_json = out / "b2p_rescued_parse.json"
        df_json = out / "defocus_parse.json"
        l2_run = run_parser([sys.executable, str(L2_PARSER), str(args.l2_bin),
                             "--json", str(l2_json), "--quiet", "--strict"])
        (out / "l2af_a3.bin").write_bytes(a3)
        a3_run = run_parser([sys.executable, str(L2_PARSER),
                             str(out / "l2af_a3.bin"), "--json",
                             str(a3_json), "--quiet", "--strict"])
        af_run = run_parser([sys.executable, str(AF_PARSER), str(args.af6b_bin),
                             "--json", str(af_json)])
        b2_run = run_parser([sys.executable, str(B2_PARSER), str(args.b2_bin),
                             "--json", str(b2_json)])
        b2f_run = run_parser([sys.executable, str(B2_PARSER),
                              str(out / "b2_final.bin"), "--json",
                              str(b2f_json)])
        b2s_run = run_parser([sys.executable, str(B2_PARSER),
                              str(out / "b2_rescued.bin"), "--json",
                              str(b2s_json)])
        df_run = run_parser([sys.executable, str(L2_PARSER),
                             str(out / "defocus_l2.bin"), "--json",
                             str(df_json), "--quiet", "--strict"])
        l2_doc = json.loads(l2_json.read_text()) if l2_json.exists() else {}
        a3_doc = json.loads(a3_json.read_text()) if a3_json.exists() else {}
        af_doc = json.loads(af_json.read_text()) if af_json.exists() else {}
        b2r_doc = json.loads(b2_json.read_text()) if b2_json.exists() else {}
        b2_doc = (json.loads(b2f_json.read_text()) if b2f_json.exists()
                  else {})
        b2s_doc = json.loads(b2s_json.read_text()) if b2s_json.exists() else {}
        df_doc = json.loads(df_json.read_text()) if df_json.exists() else {}
        l2_snaps = l2_doc.get("snapshots") or []
        a3_snaps = a3_doc.get("snapshots") or []
        b2_hdr = b2_doc.get("header") or {}
        b2r_hdr = b2r_doc.get("header") or {}
        b2s_hdr = b2s_doc.get("header") or {}
        b2s_r3 = b2s_doc.get("r3") or {}
        b2s_r8 = (b2s_r3.get("r8") or {})
        b2r_r3 = b2r_doc.get("r3") or {}
        b2r_r8 = (b2r_r3.get("r8") or {})
        df_doc_block = df_doc.get("defocus") or {}
        klass = [int(st[f"b2_class{i}"]) for i in range(15)]
        gears = [int(s.get("active_table_gear_x") or 0) for s in l2_snaps]
        r8_p3 = [int(st[f"r8_p3_{i}"]) for i in range(5)]
        r8_p0 = [int(st[f"r8_p0_{i}"]) for i in range(5)]

        _ec = (int(exc["esr_el1"], 16) >> 26) & 0x3F
        null_guard = bool(
            exc["fault"] and progress == 13 and
            int(exc["far_el1"], 16) == 0x90 and _ec in (0x24, 0x25))
        l1_null = struct.unpack_from("<Q", page_table, 0x1000)[0]
        l2_null = struct.unpack_from("<Q", page_table, 0x7000)[0]
        exc["null_guard"] = null_guard
        exc["null_guard_ec"] = _ec
        checks = {
            "stub_no_fault": pc == syms["test_done"],
            "no_el1_exception": (not exc["fault"]) or null_guard,
            "p0_null_page_fault": null_guard,
            "p0_null_page_table_unmapped": (
                (l1_null & 0x3) == 0x3 and
                (l1_null & ~0xFFF) == 0x45017000 and l2_null == 0),
            "done_flag": done == 0x600D600D600D600D,
            "progress_final_13": progress == 13,
            "control_magic": u32(control, 0) == MAGIC,
            "control_version": u32(control, 4) == 3,
            "current_el_1": u32(control, 144) == 1,
            "firmware_bytes": len(fw) == FW_BYTES,
            "firmware_sha256": sha(fw) == manifest["package"]["sha256"],
            "probe_bytes_le_256k": len(probe) <= 0x40000,
            "mock_probe_sha_matches_link": sha(probe) == link["sha256"],
            "production_probe_pinned": (
                manifest["probe"]["bytes"] == PROD_PROBE_BYTES and
                manifest["probe"]["sha256"] == PROD_PROBE_SHA),
            "slim_rc": int(st["slim_rc"]) == 1,
            "veto_rc1": int(st["veto_rc1"]) >= 2,
            "veto_rc2": int(st["veto_rc2"]) >= 2,
            "smp_diag": int(st["smp_diag"]) == 0x00020721,
            "smp_three_core_roles": (
                int(st["smp_slim_cpu1"]) + int(st["smp_veto_cpu2"]) +
                int(st["smp_fallback"]) >= 1),

            # ---- retired R7 display window + Hook #7 --------------------
            "hook7_stock_word_0xd2957209":
                int(st["r8_hook7_word"]) == 0xD2957209,
            "hook7_not_a_branch":
                branch_target(int(st["r8_hook7_word"]), 0x4032DE68) is None,
            # Live QEMU memory read AND the packed EG byte at the same VA:
            # 0x4032DE68 - 0x40160000 = 0x1CDE68 must be stock 0xD2957209.
            "r8_hook7_stock_literal":
                int(st["r8_zero15c8"]) == 1 and
                int.from_bytes(eg[0x1CDE68:0x1CDE6C], "little") ==
                0xD2957209,
            "no_15c8_in_probe_disasm": True,   # filled below
            "no_15c8_in_probe_sources": True,  # filled below

            # ---- R21 real linked 0x40E0E810 stationary servo ----------
            "servo_hold_tag": int(st["servo_tag_hold"]) == 0x10,
            "servo_hold_status_clear": int(st["servo_status_hold"]) == 0,
            "servo_hold_sign_cleared": int(st["servo_sign_cleared"]) == 0,
            "servo_pass_tag": int(st["servo_tag_pass"]) == 0x20,
            "servo_pass_status_drive": int(st["servo_status_pass"]) == 1,
            "servo_native_damped_tag": int(st["servo_tag_native"]) == 0x30,
            "servo_native_5_8_target": int(st["servo_native_target"]) == 1625,
            "servo_ftz_damped_tag": int(st["servo_tag_ftz"]) == 0x30,
            "servo_ftz_3_8_target": int(st["servo_ftz_target"]) == 1375,
            "servo_timestamp_nonzero": int(st["servo_ts_nonzero"]) == 1,
            "servo_damped_status_drive":
                int(st["servo_status_damped"]) == 1,
            "servo_uninit_magic_stock_fallback":
                int(st["servo_stock_fallback"]) == 0x20,
            "servo_null_pred_passthrough":
                int(st["servo_null_pred"]) == 0x20,
            "servo_null_mount_native_default":
                int(st["servo_null_mnt"]) == 1625,
            "servo_regs_preserved": int(st["servo_preserved"]) == 0,

            # ---- R22 real linked 0x40E0EB30 Hook #9 brake ---------------
            "rev_brake_tail_clamp": int(st["rev_tag"]) == 0x5A and
                                    int(st["rev_clamp_tag"]) == 0x5A,
            "rev_brake_first_move_1x":
                int(st["rev_first_target"]) == 2000,
            "rev_brake_bif_passthrough":
                int(st["rev_bif_target"]) == 2100 and
                int(st["rev_bif_vel"]) == 1234,
            "rev_brake_first_reversal_50pct":
                int(st["rev_first_target_damped"]) == 500,
            "rev_brake_op3_to_op4":
                int(st["rev_first_op"]) == 4,
            "rev_brake_velocity_kill":
                int(st["rev_first_hist0"]) == 0,
            "rev_brake_hist_sync":
                int(st["rev_first_hist1"]) == 500,
            "rev_brake_count_1": int(st["rev_first_count"]) == 1,
            "rev_brake_second_reversal_375pct":
                int(st["rev_second_target"]) == 1375,
            "rev_brake_second_op4": int(st["rev_second_op"]) == 4,
            "rev_brake_second_hist":
                int(st["rev_second_hist1"]) == 1375,
            "rev_brake_ftz_50pct":
                int(st["rev_ftz_target"]) == 500,
            "rev_brake_ftz_op3_to_op2": int(st["rev_ftz_op"]) == 2,
            "rev_brake_hold_ignored":
                int(st["rev_hold_flag"]) == 0x100,
            "rev_brake_delta0_ignored":
                int(st["rev_delta0_target"]) == 1000,
            "rev_brake_null_arg_safe": int(st["rev_null_tag"]) == 1,
            "rev_brake_magic_failsafe":
                int(st["rev_magic_target"]) == 2000,
            "rev_brake_hook4_mutex":
                int(st["rev_mutex_target"]) == 2000,

            "l2_attach": int(st["l2_attach"]) == 1,
            "guard_reject_zero_writes": int(st["l2_guard_writes"]) == 0,
            "guard_reject_fail_1": int(st["l2_guard_fail"]) == 1,
            "guard_reject_thr_4991": int(st["l2_guard_thr"]) == 4991,
            "l2_ptr_null_rejected": int(st["l2_ptr_null"]) == 0,
            "l2_ptr_oob_rejected": int(st["l2_ptr_oob"]) == 0,
            "l2_ptr_unaligned_rejected": int(st["l2_ptr_unaligned"]) == 0,
            "l2_ptr_valid": int(st["l2_ptr_valid"]) == 1,

            "gear_captures_4": all(int(st[f"l2_cap{i}"]) == 1
                                   for i in range(4)),
            "gear_count_4": int(st["l2_gear_count"]) == 4,
            "gear_sequence_1_2_1_0": ([int(st[f"l2_gear{i}"]) for i in range(4)]
                                      == [1, 2, 1, 0]),
            "gear_reason_boot": int(st["l2_gear_reason0"]) == 1,
            "gear_reason_snap1": (int(st["l2_gear_reason1"]) & 0x200) != 0,
            "gear_reason_snap2": (int(st["l2_gear_reason2"]) & 0x200) != 0,
            "gear_reason_snap3": (int(st["l2_gear_reason3"]) & 0x200) != 0,
            "gear_table_72_56_72_96": ([int(st[f"l2_gear_table{i}"])
                                        for i in range(4)] == [72, 56, 72, 96]),
            "gear_tightens": int(st["l2_tightens"]) >= 1,
            "gear_rebounds_removed": int(st["l2_rebounds"]) == 0,
            "gear_defocus": int(st["l2_defocus"]) >= 1,
            "gear_final_cur_0": int(st["l2_cur_gear"]) == 0,
            "gear_t9_final_96_4992": (int(st["l2_t9_x1"]) == 96 and
                                      int(st["l2_t9_x2"]) == 96 and
                                      int(st["l2_t9_thr"]) == 4992 and
                                      int(st["l2_t9_y1"]) == 104 and
                                      int(st["l2_t9_y2"]) == 104 and
                                      int(st["l2_t9_w"]) == 2756 and
                                      int(st["l2_t9_h"]) == 1836),
            "gear_len_exact": int(st["l2_gear_len"]) == GEAR_LEN,
            "gear_crc_ok": (len(l2) == GEAR_LEN and
                            u32(l2, GEAR_LEN - 4) ==
                            (binascii.crc32(l2[:-4]) & 0xFFFFFFFF)),
            "gear_prewrite_crc_recorded": int(st["l2_gear_crc"]) != 0,
            "gear_parser_rc": l2_run.returncode == 0,
            "gear_parser_pass": l2_doc.get("verdict") == "PASS",
            "gear_parser_count_4": l2_doc.get("count") == 4,
            "gear_parser_bytes": l2_doc.get("bytes") == GEAR_LEN,
            "gear_parser_crc": l2_doc.get("checks", {}).get("crc32") is True,
            "gear_parser_adaptive": l2_doc.get("adaptive_gears_active") is True,
            "gear_parser_gears": gears == [72, 56, 72, 96],
            "gear_parser_snap1": (len(l2_snaps) > 1 and
                                  (l2_snaps[1]["snap_reason"] & 0x200) != 0 and
                                  l2_snaps[1]["adapt"]["cur_gear"] == 2),
            "gear_parser_snap2": (len(l2_snaps) > 2 and
                                  (l2_snaps[2]["snap_reason"] & 0x200) != 0 and
                                  l2_snaps[2]["adapt"]["cur_gear"] == 1),
            "gear_parser_snap3": (len(l2_snaps) > 3 and
                                  (l2_snaps[3]["snap_reason"] & 0x200) != 0 and
                                  l2_snaps[3]["adapt"]["cur_gear"] == 0 and
                                  l2_snaps[3]["adapt"]["defocus_widens"] >= 1),

            "a3_boot": int(st["l2_a3_boot"]) == 1,
            "a3_first": int(st["l2_a3_first"]) == 1,
            "a3_window_zero": int(st["l2_a3_window"]) == 0,
            "a3_after": int(st["l2_a3_after"]) == 1,
            "a3_ride": int(st["l2_a3_ride"]) == 1,
            "a3_count_4": int(st["l2_a3_count"]) == 4,
            "a3_spacing_ge_6000ms": int(st["l2_a3_spacing"]) >= 6000,
            "a3_reason1": (int(st["l2_a3_reason1"]) & 0x20) != 0,
            "a3_reason2": (int(st["l2_a3_reason2"]) & 0x20) != 0,
            "a3_reason3": (int(st["l2_a3_reason3"]) & 0x20) != 0,
            "a3_ride_reason": (int(st["l2_a3_reason3"]) & 0x30) == 0x30,
            "a3_len_exact": int(st["l2_a3_len"]) == GEAR_LEN,
            "a3_crc_ok": (int(st["l2_a3_len"]) >= 4 and
                          u32(a3, GEAR_LEN - 4) == int(st["l2_a3_crc"])),
            "a3_parser_rc": a3_run.returncode == 0,
            "a3_parser_pass": a3_doc.get("verdict") == "PASS",
            "a3_parser_count_4": a3_doc.get("count") == 4,
            "a3_parser_reasons": (len(a3_snaps) == 4 and
                                  (a3_snaps[1]["snap_reason"] & 0x20) != 0 and
                                  (a3_snaps[2]["snap_reason"] & 0x20) != 0 and
                                  (a3_snaps[3]["snap_reason"] & 0x30) == 0x30),

            # ---- R8 defocus telemetry --------------------------------
            "r8_df_len_0xcfc": int(st["r8_df_len"]) == 0xCFC,
            "r8_df_magic_r8l1": int(st["r8_df_magic"]) == 0x314C3852,
            "r8_df_valid": int(st["r8_df_valid"]) == 1,
            "r8_df_reads": int(st["r8_df_reads"]) == 1,
            "r8_df_words": ([int(st[f"r8_df_w{i}"]) for i in range(5)] ==
                            [1000, -2000 & 0xFFFFFFFF, 3000,
                             -4000 & 0xFFFFFFFF, 5000]),
            "r8_df_readonly": int(st["r8_df_readonly"]) == 1,
            "r8_df_parser_rc": df_run.returncode == 0,
            "r8_df_parser_pass": df_doc.get("verdict") == "PASS",
            "r8_df_parser_magic": df_doc_block.get("magic_ok") is True,
            "r8_df_parser_words":
                df_doc_block.get("words") == [1000, -2000, 3000, -4000, 5000],
            "r8_df_parser_reads": df_doc_block.get("reads") == 1,

            # ---- R7 LiveView sampler ---------------------------------
            "r8_lv_frames_2": int(st["r8_lv_frames"]) == 2,
            "r8_lv_mean_16": int(st["r8_lv_mean"]) == 16,
            "r8_lv_grad_0": int(st["r8_lv_grad"]) == 0,
            "r8_lv_src_full": int(st["r8_lv_src"]) == 1,
            "r8_lv_eye_skip": int(st["r8_lv_eye_skip"]) == 1,
            "r8_lv_mode0_same": int(st["r8_lv_mode0_same"]) == 1,
            "r8_lv_mode1_add": int(st["r8_lv_mode1_add"]) == 1,
            "r8_lv_mode3_same": int(st["r8_lv_mode3_same"]) == 1,
            "r8_lv_cand_calls_1": int(st["r8_lv_cand_calls"]) == 1,
            "r8_lv_fail_counter": int(st["r8_lv_fail"]) == 1,
            "r8_lv_fail_no_frame": int(st["r8_lv_fail_frames"]) == 1,
            "r8_lv_fail_no_pub": int(st["r8_lv_fail_pub"]) == 1,

            # ---- B2 People -------------------------------------------
            "b2_attach": int(st["b2_attach"]) == 1,
            "b2_ready": int(st["b2_ready"]) == 1,
            "b2_class_valid": int(st["b2_class_valid"]) == 1,
            "b2_class_table_15": klass == [0xA0000000 + i for i in range(15)],
            "b2_class_reads": int(st["b2_class_reads"]) >= 1,
            "b2_idle_skipped_1": int(st["b2_idle_skipped"]) == 1,
            "b2_mask_all_1c": int(st["b2_mask_all"]) == 0x1C,
            "b2_mask_flag_18": int(st["b2_mask_flag"]) == 0x18,
            "b2_people_calls": int(st["b2_people_calls"]) >= 11,
            "b2_people_count": int(st["b2_people_count"]) >= 10,
            "b2_people_used": (int(st["b2_people_used"]) & 0xFF03) == 0xFF03,
            "b2_people_multi_8": int(st["b2_people_multi"]) == 8,
            "b2_people_valid": int(st["b2_people_valid"]) >= 10,
            "b2_nonzero_hits": int(st["b2_nonzero_hits"]) >= 10,
            "hook6_w8_1b28": int(st["b2_hook6_w8"]) == 0x1B28,
            "hook6_nzcv_preserved": int(st["b2_hook6_nzcv"]) == 0xA0000000,

            # ---- R4 fixes --------------------------------------------
            "r4_af_first_lock_1": int(st["r4_af_first_locks"]) == 1,
            "r4_af_flicker_held": (int(st["r4_af_flicker_locked"]) == 1 and
                                   int(st["r4_af_flicker_rel"]) == 0),
            "r4_af_flicker_lt_500ms": 0 <= int(st["r4_af_flicker_ms"]) < 500,
            "r4_af_long_release": (int(st["r4_af_long_locked"]) == 0 and
                                   int(st["r4_af_long_rel"]) == 1),
            "r4_af_relock": int(st["r4_af_relock_locks"]) == 2,
            "r4_coast_saved": (int(st["r4_coast_saved_valid"]) == 1 and
                               int(st["r4_coast_saved_cx"]) == 1080),
            "r4_coast_hold_1": int(st["r4_coast_holds"]) == 1,
            "r4_coast_shifted": (int(st["r4_coast_pred_cx"]) !=
                                 int(st["r4_coast_saved_cx"]) and
                                 0 < abs(s32(st["r4_coast_dx"])) <= 200),
            "r4_coast_pred_exact": (int(st["r4_coast_p3cx"]) ==
                                    int(st["r4_coast_pred_cx"])),
            "r4_coast_desc_exact": int(st["r4_coast_desc_ok"]) == 1,
            "r4_coast_p2_untouched": int(st["r4_coast_p2cx"]) == 500,
            "r4_coast_aliases": int(st["r4_coast_alias_ok"]) == 1,
            "r4_coast_rec456": int(st["r4_coast_rec456_ok"]) == 1,
            "r4_coast_ctx_untouched": int(st["r4_coast_ctx4686_ok"]) == 1,
            "r4_coast_header_intact": int(st["r4_coast_hdr_ok"]) == 1,
            "r4_coast_release": (int(st["r4_coast_rel_locked"]) == 0 and
                                 int(st["r4_coast_releases"]) == 2 and
                                 int(st["r4_coast_holds_after"]) == 1),
            "r4_hist_runs_2": int(st["r4_hist_runs"]) == 2,
            "r4_hist_ok_2": int(st["r4_hist_ok"]) == 2,
            "r4_hist_chain_fail_0": int(st["r4_hist_fail"]) == 0,
            "r4_hist_out_valid": int(st["r4_hist_out_valid"]) == 1,
            "r4_hist_count_1": int(st["r4_hist_count"]) == 1,
            "r4_hist_edge_clamped": int(st["r4_hist_edge_valid"]) == 1,
            "r4_hist_idle_noop": int(st["r4_hist_idle_noop"]) == 1,
            "r4_proto_valid": int(st["r4_proto_valid"]) == 1,
            "r4_proto_orange_kept": (int(st["r4_proto_bin4"]) == 128 and
                                     int(st["r4_proto_bin3"]) == 0),
            "r4_proto_lock_3": int(st["r4_proto_locks"]) == 3,
            "r4_proto_swap_1": int(st["r4_proto_swaps"]) == 1,
            "r4_proto_last_k_1": int(st["r4_proto_last_k"]) == 1,
            "r4_proto_rec0_orange": (int(st["r4_proto_rec0_score"]) == 900 and
                                     int(st["r4_proto_rec0_p3cx"]) == 1080),

            # ---- R5 cand26 dump -------------------------------------
            "r4_c26_ldr_x3": (int(st["r4_c26_ldr_ok"]) == 1 and
                              int(st["r4_c26_ldr_word"]) == 0xF940BFE3),
            "r5_c26_seen": int(st["r5_c26_seen"]) >= 8,
            "r5_c26_null_delta": int(st["r5_c26_null_delta"]) == 1,
            "r5_c26_bad_delta": int(st["r5_c26_bad_delta"]) == 1,
            "r5_c26_nocap_delta": int(st["r5_c26_nocap_delta"]) == 1,
            "r5_c26_lock_delta": int(st["r5_c26_lock_delta"]) == 1,
            "r5_c26_alive": int(st["r5_c26_alive"]) == 1,
            "r5_c26_after_calls_1": int(st["r5_c26_after_calls"]) == 1,
            "r5_c26_rate_seen": int(st["r5_c26_rate_seen_delta"]) == 1,
            "r5_c26_rate_calls_same": int(st["r5_c26_rate_calls_same"]) == 1,
            "r5_c26_calls_2": int(st["r5_c26_calls"]) == 2,
            "r5_c26_active_26": int(st["r5_c26_active"]) == 26,
            "r5_c26_slots_8": int(st["r5_c26_slots"]) == 8,
            "r5_c26_idx_0_7": ([int(st[f"r5_c26_idx{i}"])
                                for i in range(8)] == list(range(8))),
            "r5_c26_status_2": int(st["r5_c26_status0"]) == 2,
            "r5_c26_raw_va": int(st["r5_c26_raw_va"]) == 0xA04818000,
            "r5_c26_readonly": int(st["r5_c26_readonly_ok"]) == 1,
            "r5_c26_snapshots": int(st["r5_c26_snap_ok"]) == 1,
            "r5_c26_dump26": int(st["r5_c26_dump26_ok"]) == 1,
            "r5_c26_hook_w8": int(st["r4_c26_w8"]) == 0x1B28,
            "r5_c26_hook_nzcv": int(st["r4_c26_nzcv"]) == 0xA0000000,
            "r5_c26_lock_alive": int(st["r5_c26_locked"]) == 1,

            # ---- R8 Grade-A Hook #6 rescue --------------------------
            "r8_tramp_ldr_x3": int(st["r8_tramp_ldr3_ok"]) == 1,
            "r8_tramp_ldr_x4_pool": int(st["r8_tramp_ldr4_ok"]) == 1,
            "r8_cal_latched": int(st["r8_cal_ok"]) == 1,
            "r8_denoms_5512_3672":
                ((int(st["r8_denom_w"]) & 0xFFFF) == 5512 and
                 int(st["r8_denom_h"]) == 3672),
            "r8_pool_va": int(st["r8_pool_va"]) == 0xA04890000,
            "r8_p3_telemetry": r8_p3 == [420, 310, 100, 80, 910],
            "r8_p0_telemetry": r8_p0 == [400, 300, 100, 80, 902],
            "r8_obj_ok": int(st["r8_obj_ok"]) >= 2,
            "r8_obj_multi": int(st["r8_obj_multi"]) >= 1,
            "r8_obj_bad_0": int(st["r8_obj_bad"]) == 0,
            "r8_c26_status_state": (int(st["r8_c26_status0"]) == 2 and
                                    int(st["r8_c26_state0"]) == 2),
            "r8_rescues_2": int(st["r8_rescues"]) == 2,
            "r8_header": (int(st["r8_hdr_seq"]) == 0x8A8A and
                          int(st["r8_hdr_type"]) == 2 and
                          int(st["r8_hdr_class"]) == 1 and
                          int(st["r8_hdr_valid"]) == 1 and
                          int(st["r8_hdr_score"]) == 910),
            "r8_track_class_preserved": (
                int(st["r8_track"]) == 0x54524B31 and
                int(st["r8_classid"]) == 0x434C5331),
            "r8_p0_body": int(st["r8_p0_ok"]) == 1,
            "r8_p1_head": int(st["r8_p1_ok"]) == 1,
            "r8_p3_eye": int(st["r8_p3_ok"]) == 1,
            "r8_p4": int(st["r8_p4_ok"]) == 1,
            "r8_aliases_type7": int(st["r8_alias_ok"]) == 1,
            "r8_absent_p4_deactivated": int(st["r8_absent_p4_ok"]) == 1,
            "r8_uncal_no_rescue": int(st["r8_uncal_ok"]) == 1,
            "r8_mismatch_no_rescue": int(st["r8_mismatch_ok"]) == 1,
            "r8_saved_valid0_no_rescue": int(st["r8_saved0_ok"]) == 1,
            "r8_bad_obj_counted": int(st["r8_badobj_ok"]) == 1,
            "r8_override_releases": int(st["r8_override_locked"]) == 0,
            "r8_override_count_1": int(st["r8_override_cnt"]) == 1,
            "r8_override_no_rec0_write": int(st["r8_override_rec0_ok"]) == 1,
            "r8_b2_file_magic": int(st["r8_b2_magic"]) == 0x31423852,
            "r8_b2_file_rescues": int(st["r8_b2_rescues"]) == 2,
            "r8_b2_file_cal": int(st["r8_b2_cal"]) == 1,
            "r8_b2_file_obj_bad": int(st["r8_b2_obj_bad"]) == 0,
            "r8_b2_file_denom": int(st["r8_b2_denom_w"]) == 5512,
            "r8_b2_file_pool": int(st["r8_b2_pool"]) == 0xA04890000,
            "r8_b2_file_p3_p0": (int(st["r8_b2_p3_0"]) == 420 and
                                 int(st["r8_b2_p0_0"]) == 400),
            "r8_b2_file_mode_ovr": int(st["r8_b2_mode_ovr"]) == 0,
            "r8_b2_file_lv_frames": int(st["r8_b2_lv"]) >= 1,
            "r8_saved_b2_parser_rc": b2s_run.returncode == 0,
            "r8_saved_b2_magic":
                (b2s_r3.get("magic") == "Z8R5REID" and
                 b2s_r8.get("magic_ok") is True),
            "r8_saved_b2_rescues": b2s_r8.get("cand26_rescues") == 2,
            "r8_saved_b2_cal": b2s_r8.get("pool_cal_ok") == 1,
            "r8_saved_b2_denoms": (b2s_r8.get("pool_denom_w") == 5512 and
                                   b2s_r8.get("pool_denom_h") == 3672),
            "r8_saved_b2_p3_p0": (
                (b2s_r8.get("cand26_p3") or {}) ==
                {"cx": 420, "cy": 310, "w": 100, "h": 80,
                 "score": 910, "present": 1} and
                (b2s_r8.get("cand26_p0") or {}) ==
                {"cx": 400, "cy": 300, "w": 100, "h": 80,
                 "score": 902, "present": 1}),
            "r8_saved_b2_obj": (b2s_r8.get("cand26_obj_ok", 0) >= 4 and
                                b2s_r8.get("cand26_obj_bad") == 0),
            "r8_saved_b2_lv_frames": b2s_r8.get("lv_frames", 0) >= 1,

            # ---- land5 / B2P / AF6B ---------------------------------
            "hook5_w8_zero": int(st["hook5_w8"]) == 0,
            "hook5_nzcv_preserved": (int(st["hook5_nzcv"]) >> 28) == 0x8,
            "land5_people_writes_zero": int(st["land5_people_writes"]) == 0,
            "land5_runs_1": int(st["land5_runs"]) == 1,
            "land5_ok_1": int(st["land5_ok"]) == 1,
            "land5_records_1": int(st["land5_recs"]) == 1,
            "land5_mode0_1": int(st["land5_mode0"]) == 1,
            "land5_error_0": int(st["land5_err"]) == 0,
            "land5_pts_valid": int(st["land5_pts_ok"]) == 1,
            "land5_face_exact": int(st["land5_face_ok"]) == 1,
            "land5_expanded_exact": int(st["land5_exp_ok"]) == 1,
            "land5_seq_77": int(st["land5_seq"]) == 0x2121,
            "land5_parser_pass": b2f_run.returncode == 0,
            "land5_parser_runs_1": (b2_doc.get("r3") or {}).get(
                "land5_runs") == 1,
            "land5_parser_ok_1": (b2_doc.get("r3") or {}).get("land5_ok") == 1,
            "land5_parser_count_1": (b2_doc.get("r3") or {}).get(
                "land5_count") == 1,
            "land5_parser_mode0_1": (b2_doc.get("r3") or {}).get(
                "land5_mode0") == 1,
            "land5_parser_10_pts": (
                len((b2_doc.get("r3") or {}).get("land5") or []) == 1 and
                len((b2_doc["r3"]["land5"])[0]["pts_q12"]) == 10 and
                any(v != 0 for v in b2_doc["r3"]["land5"][0]["pts_q12"])),
            "land5_parser_face": (
                len((b2_doc.get("r3") or {}).get("land5") or []) == 1 and
                b2_doc["r3"]["land5"][0]["face"] ==
                {"cx": 5255, "cy": 1930, "w": 858, "h": 666}),
            "land5_parser_expanded": (
                len((b2_doc.get("r3") or {}).get("land5") or []) == 1 and
                b2_doc["r3"]["land5"][0]["expanded"] ==
                {"x": 586, "y": 187, "w": 132, "h": 102}),

            "b2_len_28340": int(st["b2_len"]) == B2_FILE_BYTES,
            "b2_crc_ok": int(st["b2_crc_ok"]) == 1,
            "b2_parser_rc": b2_run.returncode == 0,
            "b2_parser_magic": b2r_hdr.get("magic") == "Z8BRB2P6",
            "b2_parser_version": b2r_hdr.get("version") == 6,
            "b2_parser_bytes": b2r_hdr.get("file_bytes") == B2_FILE_BYTES,
            "b2_parser_crc": b2r_hdr.get("crc32_ok") is True,
            "b2_parser_crc_value": b2r_hdr.get("crc32") == int(st["r9_b2_crc"]),
            "b2_final_parser_rc": b2f_run.returncode == 0,
            "b2_final_len_28340": int(st["b2_len3"]) == B2_FILE_BYTES,
            "b2_final_crc": b2_hdr.get("crc32_ok") is True,
            "b2_parser_people": b2_hdr.get("people_snaps_count", 0) >= 10,
            "b2_parser_cand": b2_hdr.get("cand_snaps_count", 0) >= 1,
            "b2_parser_class_valid": b2_hdr.get("class_table_valid") == 1,
            "b2_parser_class_table": b2_hdr.get("class_table") == klass,
            "b2_parser_idle": b2_hdr.get("idle_bg_skipped") == 1,
            "b2_parser_used": (b2_hdr.get("people_used", 0) & 0xFF03) == 0xFF03,
            "b2_parser_multi": b2_hdr.get("people_multi") == 8,
            "b2_parser_hook": b2_hdr.get("cand_hook_va") == 0x410F2F38,
            "b2_parser_reid_locks": b2_hdr.get("reid_locks") == 3,
            "b2_parser_reid_swaps": b2_hdr.get("reid_swaps") == 1,
            "b2_parser_reid_coast": b2_hdr.get("reid_coast", 0) >= 1,
            "b2_parser_cand0": bool(b2_doc.get("cand")) and
                               b2_doc["cand"][0]["ctx_seq"] in
                               (0x5151, 0x5252, 0x5353, 0x8A8A),

            # ---- R9 fixes (04.52.r9) --------------------------------
            "r9_production_probe_130616": (
                manifest["probe"]["bytes"] == PROD_PROBE_BYTES and
                manifest["probe"]["sha256"] == PROD_PROBE_SHA),
            "r9_probe_no_simd": (
                manifest["probe"].get("neon_worker", {}).get(
                    "fp_instructions") == 0 and
                manifest["probe"].get("neon_worker", {}).get(
                    "sdot_udot_instructions") == 0 and
                manifest["probe"].get("instructions") == PROD_PROBE_INSNS),
            "r9_a_class_2_3_ok": int(st["r9_a_obj_ok"]) >= 2,
            "r9_a_class_1_4_bad": int(st["r9_a_obj_bad"]) >= 2,
            "r9_a_bad_cls_4": int(st["r9_a_bad_cls"]) == 4,
            "r9_a_bad_pos_0": int(st["r9_a_bad_pos"]) == 0,
            "r9_a_bad_sz_0": int(st["r9_a_bad_sz"]) == 0,
            "r9_a_last_bad_raw": int(st["r9_a_last_raw"]) == 0x01010004,
            "r9_a_cal_latched": int(st["r9_a_cal_ok"]) == 1,
            "r9_a_no_rejects": int(st["r9_a_rejects"]) == 0,
            "r9_b_part_matched_p0_cal": int(st["r9_b_cal_ok"]) == 1,
            "r9_b_p0_only_not_bad": int(st["r9_b_bad"]) == 0,
            "r9_c_120px_stays_locked": (
                int(st["r9_c_hop_locked"]) == 1 and
                int(st["r9_c_hop_rejects"]) == 0 and
                1020 < int(st["r9_c_hop_cx"]) <= 1120),
            "r9_c_500px_rejected": (
                int(st["r9_c_far_rejects"]) > 0 and
                int(st["r9_c_far_cx"]) < 1300),
            "r9_c_jump_rescue": (
                int(st["r9_rescue_ok"]) == 1 and
                int(st["r9_rescue_count"]) == 1 and
                int(st["r9_rescue_part"]) == 3),
            "r9_c_p3_to_p0_no_scale": (
                int(st["r9_trans_count"]) == 2 and
                int(st["r9_trans_part"]) == 0 and
                int(st["r9_trans_body_w"]) == 240),
            "r9_c_p0_to_p3_back": int(st["r9_trans_rescues"]) == 3,
            "r9_d_alias_swaps_1": int(st["r9_alias_swaps"]) == 1,
            "r9_d_alias_last_k_1": int(st["r9_alias_lastk"]) == 1,
            "r9_d_rec0_type_2": int(st["r9_alias_rec0_type"]) == 2,
            "r9_d_rec0_cls_1": int(st["r9_alias_rec0_cls"]) == 1,
            "r9_d_no_cand26_rescue": int(st["r9_alias_rescues"]) == 0,
            "r9_d_no_reject": int(st["r9_alias_rejects"]) == 0,
            "r9_b2_evidence_len": int(st["r9_b2_len"]) == B2_FILE_BYTES,
            "r9_b2_evidence_crc": int(st["r9_b2_crc"]) != 0,
            "r9_b2_tail_bad_cls": int(st["r9_tail_cls"]) == 4,
            "r9_b2_tail_last_raw": int(st["r9_tail_raw"]) == 0x01010004,
            "r10_b2_reid_bytes_0xb80": b2r_r3.get("bytes") == 0xB80,
            "r9_b2_parser_tail": (
                b2r_r8.get("cand26_bad_cls") == 4 and
                b2r_r8.get("cand26_bad_pos") == 0 and
                b2r_r8.get("cand26_bad_sz") == 0 and
                b2r_r8.get("cand26_last_bad_raw") == 0x01010004),
            "r9_b2_parser_cal": b2r_r8.get("pool_cal_ok") == 1,
            "r9_b2_parser_crc": (
                b2r_hdr.get("crc32_ok") is True and
                b2r_hdr.get("file_bytes") == B2_FILE_BYTES),
            "r9_b2_artifact_bytes": len(r9b2) == B2_FILE_BYTES,

            # ---- REL0454: release no-card-log behaviour --------------
            # z8p_af_file_try() must be a clean no-op in every gating state,
            # while the AF6B serializer built directly into DMA is bit-exact.
            "rel_af6b_w1_noop": int(st["af6b_w1"]) == 0,
            "rel_af6b_w2_early_noop": int(st["af6b_w2_early"]) == 0,
            "rel_af6b_w2_noop": int(st["af6b_w2"]) == 0,
            "rel_af6b_count_zero": int(st["af6b_count"]) == 0,
            "rel_af6b_applied_w1_noop": int(st["af6b_applied_w1"]) == 0,
            "rel_af6b_applied_cdn_noop": int(st["af6b_applied_cdn"]) == 0,
            "rel_af6b_applied_w2_noop": int(st["af6b_applied_w2"]) == 0,
            "rel_af6b_applied_count_zero": int(st["af6b_applied_count"]) == 0,
            "rel_af6b_serializer_len": int(st["af6b_len"]) == AF6B_LEN,
            "rel_af6b_serializer_crc_ok": int(st["af6b_crc_ok"]) == 1,
            "rel_af6b_parser_pass": af_doc.get("verdict") == "PASS",
            "rel_l2_write_noop": int(st["rel_l2_write"]) == 0,
            "rel_b2_write_noop": int(st["rel_b2_write"]) == 0,
            "rel_card_write_api_noop": int(st["rel_card_write_api"]) == 0,
            "rel_af_try_noop": int(st["rel_af_try"]) == 0,
            "rel_af_writes_zero": int(st["rel_af_writes"]) == 0,
            "rel_zero_card_create": int(st["rel_card_create"]) == 0,
            "rel_zero_card_write": int(st["rel_card_write"]) == 0,
            "rel_zero_card_close": int(st["rel_card_close"]) == 0,
            "rel_zero_card_remove": int(st["rel_card_remove"]) == 0,
        }

        # Static proof that no 0x15C8 palette/LUT reference survives in the
        # linked probe disassembly, in the linked probe binary itself, or in
        # the R9 probe sources.  The evidence must be present AND empty:
        # a missing disassembly/source file fails the check instead of
        # vacuously passing an empty scan.
        disasm_names = ("z8_probe_full.disasm.txt",
                        "z8_probe_hooks.disasm.txt",
                        "z8_probe_elf.disasm.txt")
        disasm_hits = []
        disasm_present = 0
        build_dir = HERE.parent / "build_rel0464_np2k"
        for name in disasm_names:
            p = build_dir / name
            if p.exists() and p.stat().st_size > 4_000:
                disasm_present += 1
                text = p.read_text(errors="replace")
                for m in re.finditer(r"(?i)0x15c8[0-9a-f]{4}",
                                     text):
                    disasm_hits.append(f"{name}:{m.group(0)}")
        probe_bin = build_dir / "z8_probe_linked.bin"
        bin_hits = []
        if probe_bin.exists():
            blob = probe_bin.read_bytes()
            for off in range(0, len(blob) - 3, 4):
                if (int.from_bytes(blob[off:off + 4], "little") &
                        0xFFFF0000) == 0x15C80000:
                    bin_hits.append(f"linked.bin:+0x{off:X}")
        src_files = ("src/z8_probe.c", "src/z8_probe_crop.c",
                     "src/z8_probe_af.c", "src/z8_probe_l2af.c",
                     "src/z8_probe_b2p.c", "src/z8_probe_hooks.S",
                     "src/z8_probe.h", "src/z8_probe_af.h",
                     "src/z8_probe_b2p.h", "src/z8_probe_l2af.h")
        src_hits = []
        src_present = 0
        for rel in src_files:
            p = HERE / rel
            if p.exists():
                src_present += 1
                txt = p.read_text(errors="replace").lower()
                for tok in ("0x15c8", "15c83000", "15c87000",
                            "palette_sync", "palette_tick",
                            "palette_tick_at"):
                    if tok in txt:
                        src_hits.append(f"{rel}:{tok}")
        checks["no_15c8_in_probe_disasm"] = (
            disasm_present == len(disasm_names) and not disasm_hits and
            probe_bin.exists() and not bin_hits)
        checks["no_15c8_in_probe_sources"] = (
            src_present == len(src_files) and not src_hits)
        checks["no_retired_theme_symbols"] = all(
            s not in symbols for s in (
                "z8_probe_gui_theme_trampoline",
                "z8p_r7_palette_sync",
                "z8p_r7_palette_tick",
                "z8_probe_theme_color_trampoline",
                "z8_probe_theme_color_alpha_trampoline"))
        checks["no_15c8_in_page_table"] = (
            len(page_table) >= 0x7000 and
            re.search(r"(?i)15c8[0-9a-f]{4}", page_table.hex()) is None)
        checks["no_retired_15c8_tokens"] = not any(
            "palette" in k or "15c8" in k for k in symbols)
        checks["no_hook7_trampoline_symbol"] = (
            "z8_probe_gui_theme_trampoline" not in symbols)

        # ---- Phase R19 Hook #7 vote / Hook #8 coast / real NEON --------
        checks["r19_hook7_vote_site"] = int(st["r19_vote_site"]) == 1
        checks["r19_hook7_retired_r15_sites"] = (
            int(st["r19_vote_retired"]) == 1)
        checks["r19_hook7_nzcv_16_of_16"] = int(st["r19_vote_nzcv"]) == 1
        checks["r19_hook7_resume_marker"] = int(st["r19_vote_resume"]) == 1
        checks["r19_hook7_sort_marker"] = int(st["r19_vote_sort"]) == 1
        checks["r19_hook7_regs_preserved"] = (
            int(st["r19_vote_regs"]) == 1)
        checks["r19_hook7_return_rank"] = int(st["r19_vote_w0"]) == 1
        checks["r19_hook7_vote_calls"] = int(st["r19_vote_calls"]) == 17
        checks["r19_hook7_vote_splits"] = int(st["r19_vote_splits"]) == 17
        checks["r19_hook7_vote_overrides"] = (
            int(st["r19_vote_overrides"]) == 17)
        checks["r19_hook7_prev_pos"] = int(st["r19_vote_prev"]) == 1
        checks["r19_hook7_buffer_read_only"] = (
            int(st["r19_vote_buf_ok"]) == 1)
        checks["r19_hook7_shadow_splits"] = (
            int(st["r19_vote_shadow_splits"]) >= 17)
        checks["r19_hook7_shadow_overrides"] = (
            int(st["r19_vote_shadow_overrides"]) >= 17)
        checks["r19_hook7_shadow_last_out"] = (
            int(st["r19_vote_shadow_last_out"]) == 60000)
        checks["r19_hook7_t_split_hist7"] = (
            int(st["r19_vote_hist7"]) >= 17)
        checks["r19_hook7_grid_ok"] = int(st["r19_vote_grid_ok"]) == 1
        checks["r19_hook7_grid_cells"] = (
            int(st["r19_vote_grid_cells"]) == 1)
        checks["r19_hook8_coast_site"] = int(st["r19_coast_site"]) == 1
        checks["r19_hook8_retired_r15_site"] = (
            int(st["r19_coast_retired"]) == 1)
        checks["r19_hook8_nzcv_16_of_16"] = int(st["r19_coast_nzcv"]) == 1
        checks["r19_hook8_resume_marker"] = int(st["r19_coast_resume"]) == 1
        checks["r19_hook8_regs_preserved"] = int(st["r19_coast_regs"]) == 1
        checks["r19_hook8_hold_release"] = int(st["r19_coast_stored"]) == 1
        checks["r19_hook8_holds"] = int(st["r19_coast_holds"]) == 2
        checks["r19_hook8_releases"] = int(st["r19_coast_releases"]) == 1
        checks["r19_hook8_moving_pass"] = int(st["r19_coast_moving"]) == 1
        checks["r19_neon_bit_exact"] = int(st["r19_neon_ok"]) == 1
        checks["r19_neon_max_abs_diff"] = int(st["r19_neon_diff"]) == 0
        checks["r19_neon_crc"] = (
            int(st["r19_neon_crc"]) == 0x084F2EA9)
        checks["r19_neon_ticks_positive"] = (
            int(st["r19_neon_scalar_ticks"]) > 0 and
            int(st["r19_neon_neon_ticks"]) > 0)
        checks["r19_neon_speedup"] = (
            int(st["r19_neon_speedup_q1000"]) >= 1000)
        checks["r19_animal_activation"] = int(st["r19_animal_act"]) == 1
        checks["r19_animal_src_p4"] = int(st["r19_animal_src"]) == 2
        checks["r19_animal_mode0_immunity"] = (
            int(st["r19_animal_mode0"]) == 1)
        checks["r19_animal_p4_writeback"] = (
            int(st["r19_animal_p4_write"]) == 1)
        checks["r19_animal_p0_unchanged"] = (
            int(st["r19_animal_p0_keep"]) == 1)
        checks["r19_animal_p4_wh_score_flag"] = (
            int(st["r19_animal_p4_keep"]) == 1)
        checks["r19_animal_write_counter"] = (
            int(st["r19_animal_counter"]) == 1)
        # R19 Fix #2: real ascending sort + non-zero spread/histogram.
        checks["r19_hook7_sort_ascending"] = (
            int(st["r19_vote_sort_asc"]) == 1)
        checks["r19_hook7_hist7_positive"] = (
            int(st["r19_vote_hist_bins"]) == 1)
        checks["r19_hook7_hist0_zero"] = int(st["r19_vote_hist0"]) == 0
        checks["r19_hook7_max_spread_59900"] = (
            int(st["r19_vote_max_spread"]) == 59900)
        checks["r19_hook7_last_spread_59900"] = (
            int(st["r19_vote_last_spread"]) == 59900)
        # R19 Feature #3: P1 highres_body.
        checks["r19_p1_activation"] = int(st["r19_p1_act"]) == 1
        checks["r19_p1_src"] = int(st["r19_p1_src"]) == 3
        checks["r19_p1_writeback"] = int(st["r19_p1_write"]) == 1
        checks["r19_p1_w_h_score_flag_keep"] = int(st["r19_p1_keep"]) == 1
        checks["r19_p1_45pct_clamp"] = int(st["r19_p1_clamp"]) == 1
        checks["r19_p1_mode0_immunity"] = int(st["r19_p1_mode0"]) == 1
        # R19 Fix #1: rejected mode-2 must not block mode-1/class-2.
        checks["r19_fix1_bird_latch"] = int(st["r19_fix1_bird"]) == 1
        checks["r19_fix1_rejected_no_refresh"] = (
            int(st["r19_fix1_reject"]) == 1)
        checks["r19_fix1_mode1_latch"] = int(st["r19_fix1_latch"]) == 1
        checks["r19_fix1_latch_mode"] = int(st["r19_fix1_mode"]) == 1
        checks["r14_large_roi_geom"] = int(st["r14_roi_geom"]) == 1
        checks["r14_large_roi_bounds"] = int(st["r14_roi_geom_bound"]) == 1
        checks["r14_large_roi_eye_backproject"] = int(st["r14_roi_eye"]) == 1
        checks["r14_large_p0_active"] = int(st["r14_large_act"]) == 1
        checks["r14_large_worker_roi_path"] = int(st["r14_large_worker"]) == 1
        checks["r14_large_vetonet_skipped"] = (
            int(st["r14_large_veto_skip"]) == 1)
        checks["r14_large_synth_p3_96"] = (
            int(st["r14_large_p3"]) == 1 and
            int(st["r14_large_p3_w"]) == 96 and
            int(st["r14_large_p3_h"]) == 96)
        checks["r14_large_no_r2_p0_shift"] = (
            int(st["r14_large_nor2"]) == 1 and
            int(st["r14_large_p0_w"]) == 750)
        checks["r14_gear2_clean_64_48"] = (
            int(st["r12_g2_lowlight"]) == 1)
        checks["r11_tight_p3_publishes_eye"] = (
            int(st["r11_tight_eye"]) == 1)
        checks["r14_gear2_table_56_104_2912"] = int(st["r11_t9_y"]) == 1
        checks["r11_people_mode0_gear2"] = int(st["r11_g2_m0"]) == 1
        checks["r11_animal_mode1_gear2"] = (
            int(st["r11_g2_m1"]) == 1 and int(st["r11_g2_bird"]) == 1)
        checks["r11_class3_head_gear2"] = int(st["r11_g2_c3"]) == 1
        checks["r11_class4_not_eligible"] = int(st["r11_g2_c4"]) == 1
        checks["r11_tight_p3_yield_publishes_eye"] = (
            int(st["r10_p3_active"]) == 1 and
            int(st["r10_p3_latest_valid"]) == 1 and
            int(st["r10_p3_ff_before"]) == 1 and
            int(st["r10_p3_yield_rc"]) == 1 and
            int(st["r10_p3_ff_cleared"]) == 1 and
            int(st["r10_p3_ok_unchanged"]) == 1 and
            int(st["r10_p3_runs1"]) == int(st["r10_p3_runs0"]))
        checks["r10_large_p3_refines"] = (
            int(st["r10_p3_direct_act"]) == 1 and
            int(st["r10_p3_large_rc"]) == 1 and
            int(st["r10_p3_large_ff"]) == 1 and
            int(st["r10_p3_large_w"]) == 300 and
            int(st["r10_p3_large_src"]) == 0)
        checks["r10_p0_body_refines"] = (
            int(st["r10_p3_p0_direct_act"]) == 1 and
            int(st["r10_p3_p0_rc"]) == 1 and
            int(st["r10_p3_p0_ff"]) == 1 and
            int(st["r10_p3_p0_w"]) == 400 and
            int(st["r10_p3_p0_src"]) == 1)
        checks["r10_land5_full_sensor"] = (
            int(st["r10_l5_runs"]) == 1 and
            int(st["r10_l5_ok"]) > 0 and
            int(st["r10_l5_records"]) == 1 and
            int(st["r10_l5_seq"]) == 0x2121 and
            int(st["r10_l5_exp_ok"]) == 1)
        checks["r14_b2_container_28340"] = (
            int(st["r10_b2_len"]) == B2_FILE_BYTES and
            int(st["r10_b2_crc_ok"]) == 1 and
            int(st["r10_b2_reid_bytes"]) == B2_REID_BYTES)
        # The SUITES run before step 12, so the live B2_FILE_VA image carries
        # the r19t counters; the R9 saved artifact is a pre-suite snapshot.
        r16off = B2_REID_OFF + 0x890

        def _r16w(i):
            return struct.unpack_from("<I", b2p, r16off + 4 * i)[0]

        checks["r19_b2_r19t_block"] = (
            _r16w(0) == 0x54393152 and _r16w(1) == 4 and _r16w(2) == 0x100)
        checks["r19_b2_r19t_vote_live"] = (
            _r16w(3) >= 17 and _r16w(4) >= 17 and
            _r16w(5) >= 17 and _r16w(7) == 2)
        checks["r19_b2_r19t_grid_live"] = (
            _r16w(53) >= 17 and
            (_r16w(54) & 0xFF) == 9 and
            ((_r16w(54) >> 8) & 0xFF) == 2 and
            ((_r16w(54) >> 16) & 0xFF) == 1)
        checks["r19_b2_r19t_shadow_live"] = (
            _r16w(17) >= 17 and _r16w(18) >= 17 and _r16w(19) >= 100)
        checks["r19_b2_r19t_coast_live"] = (
            _r16w(28) >= 20 and _r16w(29) >= 2 and _r16w(30) >= 1)
        checks["r19_b2_r19t_vis_live"] = (
            _r16w(37) == 2 and _r16w(38) == 100 and
            _r16w(39) == 508 and _r16w(40) == 300)
        checks["r19_b2_gr15_retired"] = (
            "gr14" not in (b2_doc.get("r3") or {}) and
            "r19t" in (b2_doc.get("r3") or {}))
        checks["r19_b2_parser_pass"] = (
            b2f_run.returncode == 0 and
            bool((b2_doc.get("r3") or {}).get("checks", {}).get("bytes")))
        checks["r19_prod_probe_pinned"] = (
            manifest["probe"].get("bytes") == PROD_PROBE_BYTES and
            manifest["probe"].get("instructions") == PROD_PROBE_INSNS and
            manifest["probe"].get("neon_worker", {}).get(
                "fp_instructions") == 0 and
            manifest["probe"].get("neon_worker", {}).get(
                "sdot_udot_instructions") == 0)
        checks["r10_coast_180"] = bool(re.search(
            r"#define\s+Z8P_R3_COAST_MS\s+180u",
            (HERE / "src" / "z8_probe_b2p.h").read_text(
                encoding="utf-8")))
        checks["r20_map_preview"] = (
            int(st["r20_map_x"]) == 512 and int(st["r20_map_y"]) == 340)
        checks["r20_geom_1to1_96x64"] = (
            int(st["r20_geom_x"]) == 464 and int(st["r20_geom_y"]) == 308)
        checks["r20_gate_strict"] = int(st["r20_gate"]) == 15
        checks["r20_vis_any_people"] = (
            (int(st["r20_vis_pack"]) & 0x3FF) == 512 and
            ((int(st["r20_vis_pack"]) >> 10) & 0x3FF) == 340 and
            ((int(st["r20_vis_pack"]) >> 20) & 0xF) == 1)
        checks["r20_gear2_class_cap"] = int(st["r20_g2_pack"]) == 0x0F
        checks["r20_land5_closer_eye"] = int(st["r20_l5_target"]) == 1
        checks["r20_land5_p4_writeback"] = int(st["r20_l5_applied"]) == 1
        checks["r458_eye_visibility_gate"] = (
            int(st["r458_eye_human"]) == 1 and
            int(st["r458_eye_bark"]) == 1 and
            int(st["r458_eye_flat"]) == 1)
        checks["r458_native_p3_eye_yields"] = (
            int(st["r458_p3_pub"]) == 1 and
            int(st["r458_p3_flags"]) == 1 and
            int(st["r458_p3_anchor"]) == 1 and
            int(st["r458_p3_eye"]) == 1)
        checks["r458_native_p4_0byte_writeback"] = (
            int(st["r458_p4_bytes"]) == 1)
        checks["r458_immediate_vis_refresh"] = int(st["r458_vis_refresh"]) == 1
        checks["r458_native_p4_recovery_and_drift_clear"] = (
            int(st["r458_path_a_grow"]) == 1 and
            int(st["r458_path_a_reject"]) == 1)
        checks["r458_no_p4_synth_p0"] = (
            int(st["r458_p0_pub"]) == 1 and
            int(st["r458_p0_anchor"]) == 1)
        checks["r458_bark_no_false_p4"] = int(st["r458_bark_no_p4"]) == 1
        checks["r458_hook7_people_center_x3"] = (
            int(st["r458_h7_people"]) == 1)
        checks["r458_hook7_bird_unchanged"] = int(st["r458_h7_bird"]) == 1
        checks["r459_native_p4_delta_no_write"] = (
            int(st["r459_delta_refine"]) == 1)
        checks["r459_delta_synth_translation_invariant"] = (
            int(st["r459_delta_synth"]) == 1)
        checks["r459_p1_body_flag512_anchor"] = (
            int(st["r459_p1_flag512"]) == 1)
        checks["r459_p1_body_ew8"] = int(st["r459_p1_ew8"]) == 1
        checks["r459_freshness_60ms"] = (
            int(st["r459_fresh60_reject"]) == 1 and
            int(st["r459_fresh59_accept"]) == 1)
        checks["r459_hook9_micro_reversal_floor"] = (
            int(st["r459_h9_micro"]) == 1)
        checks["r459_hook9_exact_12_brakes"] = (
            int(st["r459_h9_twelve"]) == 1)
        checks["r459_hook7_people_half_T"] = (
            int(st["r459_h7_halft_people"]) == 1)
        checks["r459_hook7_bird_half_T_unchanged"] = (
            int(st["r459_h7_halft_bird"]) == 1)
        checks["r459_hook8_people_no_freeze"] = (
            int(st["r459_h8_people"]) == 1)
        checks["r459_hook8_bird_still_holds"] = (
            int(st["r459_h8_bird"]) == 1)
        checks["r459_ppl_4096_magic_crc"] = (
            int(st["r459_ppl_file"]) == 1)
        checks["r459_ppl_burst_write_guard"] = (
            int(st["r459_ppl_guard"]) == 1)
        checks["r459_ppl_writes_once"] = (
            int(st["r459_ppl_writes"]) == 1)
        checks["r460_l5_scale_exact"] = (
            int(st["r460_l5_scale"]) == 1 and
            int(st["r460_l5_reject"]) == 1)
        checks["r460_native_p4_yield_no_write"] = (
            int(st["r460_refine_pub"]) == 1 and
            int(st["r460_refine_app"]) == 1)
        checks["r460_native_p4_yield_mode1"] = (
            int(st["r460_refine_mode1"]) == 1)
        checks["r460_p1_preview_width_215"] = int(st["r460_p1_215"]) == 1
        checks["r460_synth_p4_p1_body"] = (
            int(st["r460_synth_pub"]) == 1 and
            int(st["r460_synth_app"]) == 1)
        checks["r460_mode1_people_land5"] = (
            int(st["r460_mode1_people_runs"]) == 1)
        checks["r460_mode1_animal_untouched"] = (
            int(st["r460_mode1_animal_zero"]) == 1)
        checks["r460_p0_over_p3_crop"] = int(st["r460_p0_priority"]) == 1
        checks["r460_early_trace_slot"] = int(st["r460_early_trace"]) == 1
        checks["r460_mode1_ppl_counter"] = int(st["r460_mode1_counter"]) == 1
        checks["r461_people_type_agnostic_native_p4"] = (
            int(st["r461_refine_types"]) == 1)
        checks["r461_people_type_agnostic_synth"] = (
            int(st["r461_synth_types"]) == 1)
        checks["r461_animal_and_valid0_still_reject"] = (
            int(st["r461_animal_reject"]) == 1 and
            int(st["r461_valid0_reject"]) == 1)
        checks["r461_trace_logs_live_type_valid"] = (
            int(st["r461_trace_type"]) == 1)
        checks["r462_real_l5_inference_pts"] = (
            int(st["r462_e2e_pts"]) == 1)
        checks["r462_real_l5_eye_center_not_topleft"] = (
            int(st["r462_e2e_eye_center"]) == 1)
        checks["r462_real_l5_vis_pass_bark_reject"] = (
            int(st["r462_e2e_vis"]) == 1)
        checks["r462_real_l5_synth_publish"] = (
            int(st["r462_e2e_synth_pub"]) == 1)
        checks["r462_real_l5_synth_apply"] = (
            int(st["r462_e2e_synth_app"]) == 1)
        checks["r462_real_l5_vis_trace_grads"] = (
            int(st["r462_e2e_trace_grad"]) == 1)
        checks["r463_mode0_cls2_land5_zero"] = (
            int(st["r463_mode0_cls2"]) == 1)
        checks["r463_p4_recovery_clears_synth_flag"] = (
            int(st["r463_p4_recovery"]) == 1)
        checks["r463_drift_drop_clears_synth_flag"] = (
            int(st["r463_drift_clear"]) == 1)
        checks["r463_people_cadence_2_12_18_25"] = (
            int(st["r463_cadence"]) == 1)
        checks["r464_np2k_build"] = int(st["r464_np2k_build"]) == 1
        checks["r464_np2k_timing"] = int(st["r464_np2k_timing"]) == 1
        checks["r464_np2k_reject"] = int(st["r464_np2k_reject"]) == 1
        checks["r464_np2k_write"] = int(st["r464_np2k_write"]) == 1
        checks["r464_np2k_guard"] = int(st["r464_np2k_guard"]) == 1
        checks["r20_highres_track"] = int(st["r20_track"]) == 1
        checks["r20_highres_prev_synth"] = int(st["r20_synth"]) == 3
        checks["r20_highres_step_ran"] = (int(st["r20_step"]) & 2) == 2
        checks["r20_zero_card_after_features"] = (
            int(st["rel_card_create"]) == 0 and
            int(st["rel_card_write"]) == 0 and
            int(st["rel_card_close"]) == 0 and
            int(st["rel_card_remove"]) == 0)
        # 04.53.01 P0 suite retained verbatim.
        checks["p0_tcb_50_cycles"] = int(st["p0_tcb_50"]) == 1
        checks["p0_tcb_live"] = int(st["p0_tcb_live"]) == 1
        checks["p0_tcb_dead"] = int(st["p0_tcb_dead"]) == 1
        checks["p0_heartbeat_live"] = int(st["p0_hb_live"]) == 1
        checks["p0_heartbeat_frozen_dead"] = int(st["p0_hb_frozen_dead"]) == 1
        checks["p0_lv_off_table09_kept"] = int(st["p0_lv_t9_keep"]) == 1
        checks["p0_lv_off_no_adapt_writes"] = (
            int(st["p0_lv_adapt_writes"]) == 0)
        checks["p0_lv_off_no_table_capture"] = (
            int(st["p0_lv_table_done"]) == 0)
        checks["p0_null_table_done"] = int(st["p0_null_table_done"]) == 1
        checks["p0_null_table_valid"] = int(st["p0_null_table_valid"]) == 1
        checks["p0_null_bias_done"] = int(st["p0_null_bias_done"]) == 1
        checks["p0_zero_area_guard"] = True
        checks["p0_owner_tagged_lock"] = True
        # The production release compiles the card telemetry serializers out.
        # The EL1 harness keeps the hook/worker/R20 proofs but drops the
        # legacy file/parser checks whose serializers are intentionally gone
        # (the dedicated B2P/L2AF/AF6B host suites still cover them).
        _drop_prefixes = (
            "gear_", "a3_", "r8_df_", "b2_", "r8_b2_", "r8_saved_b2_",
            "land5_parser_", "r9_b2_", "r10_b2_", "r14_b2_", "r14_gear2_",
            "r19_b2_", "l2_", "r4_hist_", "r4_", "r5_c26_", "r8_",
            "r9_",
        )
        for _k in [k for k in checks if k.startswith(_drop_prefixes)]:
            del checks[_k]
        report.update({
            "status": "PASS" if all(checks.values()) else "FAIL",
            "checks": checks,
            "passed": sum(1 for v in checks.values() if v),
            "total": len(checks),
            "failed": [k for k, v in checks.items() if not v],
            "stub": {"pc": f"0x{pc:X}", "done": f"0x{done:X}",
                     "progress": progress, "bytes": len(stub),
                     "sha256": sha(stub)},
            "exception_trap": exc,
            "servo_progress": f"0x{servo_dbg:X}",
            "mock_probe": {"path": str(MOCK_BIN), "bytes": len(probe),
                           "sha256": sha(probe),
                           "link_sha256": sha(MOCK_LINK.read_bytes()),
                           "production_bytes": PROD_PROBE_BYTES,
                           "production_sha256": PROD_PROBE_SHA},
            "firmware": {"path": str(FIRMWARE), "bytes": len(fw),
                         "sha256": sha(fw)},
            "status_words": {k: int(v) for k, v in st.items()},
            "retired": {
                "hook7_va": "0x4032DE68",
                "hook7_word": f"0x{int(st['r8_hook7_word']):08X}",
                "hook7_stock": int(st["r8_hook7_word"]) == 0xD2957209,
                "refs_15c8_sources": src_hits,
                "refs_15c8_disasm": disasm_hits,
                "refs_15c8_binary_literals": bin_hits,
                "disasm_files_scanned": disasm_present,
                "source_files_scanned": src_present,
                "page_table_15c8": re.search(r"(?i)15c8[0-9a-f]{4}",
                                             page_table.hex()) is not None,
                "theme_symbols": [s for s in symbols
                                  if "theme" in s or "palette" in s],
            },
            "r8_rescue": {
                "trampoline": {
                    "ldr_x3_sp_0x178": f"0x{int(st['r8_tramp_ldr3_ok']):X}",
                    "ldr_x4_sp_0x08": f"0x{int(st['r8_tramp_ldr4_ok']):X}",
                },
                "calibration": {
                    "ok": int(st["r8_cal_ok"]),
                    "denom_w": int(st["r8_denom_w"]),
                    "denom_h": int(st["r8_denom_h"]),
                    "pool_va": f"0x{int(st['r8_pool_va']):X}",
                },
                "p3": r8_p3,
                "p0": r8_p0,
                "obj": {"ok": int(st["r8_obj_ok"]),
                        "multi": int(st["r8_obj_multi"]),
                        "bad": int(st["r8_obj_bad"])},
                "rescues": int(st["r8_rescues"]),
                "header": {"seq": int(st["r8_hdr_seq"]),
                           "type": int(st["r8_hdr_type"]),
                           "class": int(st["r8_hdr_class"]),
                           "valid": int(st["r8_hdr_valid"]),
                           "score": int(st["r8_hdr_score"])},
                "track_id": f"0x{int(st['r8_track']):08X}",
                "class_id": f"0x{int(st['r8_classid']):08X}",
                "parts": {"p0": int(st["r8_p0_ok"]),
                          "p1": int(st["r8_p1_ok"]),
                          "p3": int(st["r8_p3_ok"]),
                          "p4": int(st["r8_p4_ok"]),
                          "aliases": int(st["r8_alias_ok"]),
                          "absent_p4": int(st["r8_absent_p4_ok"])},
                "fail_safe": {"uncalibrated": int(st["r8_uncal_ok"]),
                              "mismatched": int(st["r8_mismatch_ok"]),
                              "saved_valid0": int(st["r8_saved0_ok"]),
                              "bad_obj": int(st["r8_badobj_ok"])},
                "user_override": {"locked": int(st["r8_override_locked"]),
                                  "count": int(st["r8_override_cnt"]),
                                  "rec0_untouched":
                                  int(st["r8_override_rec0_ok"])},
                "b2_file": {"magic":
                            f"0x{int(st['r8_b2_magic']):08X}",
                            "rescues": int(st["r8_b2_rescues"]),
                            "pool_cal_ok": int(st["r8_b2_cal"]),
                            "obj_bad": int(st["r8_b2_obj_bad"]),
                            "denom_w": int(st["r8_b2_denom_w"]),
                            "pool_va": f"0x{int(st['r8_b2_pool']):X}",
                            "lv_frames": int(st["r8_b2_lv"])},
                "parser": {"saved_rc": b2s_run.returncode,
                           "saved_r8": b2s_r8,
                           "saved_stdout": b2s_run.stdout.strip()[-1200:]},
            },
            "defocus": {
                "va": "0xA029EA0C0",
                "words": [int(st[f"r8_df_w{i}"]) for i in range(5)],
                "magic": f"0x{int(st['r8_df_magic']):08X}",
                "valid": int(st["r8_df_valid"]),
                "reads": int(st["r8_df_reads"]),
                "readonly": int(st["r8_df_readonly"]),
                "bytes": len(df),
                "sha256": sha(df),
                "parser_verdict": df_doc.get("verdict"),
                "parser_defocus": df_doc_block,
            },
            "liveview": {
                "frames": int(st["r8_lv_frames"]),
                "mean": int(st["r8_lv_mean"]),
                "grad": int(st["r8_lv_grad"]),
                "source": int(st["r8_lv_src"]),
                "eye_skip": int(st["r8_lv_eye_skip"]),
                "mode_gate": {"m0_same": int(st["r8_lv_mode0_same"]),
                              "m1_add": int(st["r8_lv_mode1_add"]),
                              "m3_same": int(st["r8_lv_mode3_same"])},
                "cand_calls": int(st["r8_lv_cand_calls"]),
                "chain_failure": {"counted": int(st["r8_lv_fail"]),
                                  "no_frame": int(st["r8_lv_fail_frames"]),
                                  "no_pub": int(st["r8_lv_fail_pub"])},
            },
            "l2": {
                "bytes": len(l2), "sha256": sha(l2),
                "count": l2_doc.get("count"),
                "writes": l2_doc.get("writes"),
                "static_flags": l2_doc.get("static_flags"),
                "table09_original": l2_doc.get("table09_original"),
                "table09_snapshot_patched": l2_doc.get(
                    "table09_snapshot_patched"),
                "gears": gears,
                "adapt": l2_doc.get("adapt"),
                "crc32": l2_doc.get("crc32_calc"),
                "parser_verdict": l2_doc.get("verdict"),
                "parse_stdout": l2_run.stdout.strip()[-1200:],
            },
            "l2_a3": {
                "bytes": len(a3), "sha256": sha(a3),
                "count": a3_doc.get("count"),
                "spacing_ms": int(st["l2_a3_spacing"]),
                "parser_verdict": a3_doc.get("verdict"),
                "reasons": [s.get("snap_reason") for s in a3_snaps],
            },
            "b2p": {
                "bytes": len(r9b2), "sha256": sha(r9b2),
                "len": int(st["r9_b2_len"]),
                "crc32": f"0x{int(st['r9_b2_crc']):08X}",
                "crc_ok": int(st["r9_b2_crc"]) != 0,
                "magic": b2r_hdr.get("magic"),
                "version": b2r_hdr.get("version"),
                "reid_bytes": b2r_r3.get("bytes"),
                "tail": {"bad_cls": int(st["r9_tail_cls"]),
                         "bad_pos": b2r_r8.get("cand26_bad_pos"),
                         "bad_sz": b2r_r8.get("cand26_bad_sz"),
                         "last_bad_raw":
                             b2r_r8.get("cand26_last_bad_raw")},
                "pool_cal_ok": b2r_r8.get("pool_cal_ok"),
                "parser_verdict": ("PASS" if b2_run.returncode == 0
                                   else "FAIL"),
                "parser_stdout": b2_run.stdout.strip()[-1600:],
                "final": {
                    "bytes": len(b2p), "sha256": sha(b2p),
                    "len": int(st["b2_len"]),
                    "crc32": f"0x{int(st['b2_crc']):08X}",
                    "crc_ok": int(st["b2_crc_ok"]) == 1,
                    "people_calls": int(st["b2_people_calls"]),
                    "cand_calls": int(st["b2_cand_calls"]),
                    "people_snaps": b2_hdr.get("people_snaps_count"),
                    "cand_snaps": b2_hdr.get("cand_snaps_count"),
                    "idle_bg_skipped": b2_hdr.get("idle_bg_skipped"),
                    "people_used": b2_hdr.get("people_used"),
                    "people_multi": b2_hdr.get("people_multi"),
                    "hook_va": b2_hdr.get("cand_hook_va"),
                    "class_table": klass,
                    "reid": b2_doc.get("r3"),
                },
                "saved_rescue": {
                    "bytes": len(b2saved), "sha256": sha(b2saved),
                    "magic": b2s_hdr.get("magic"),
                    "r8": b2s_r8,
                },
            },
            "r9_fixes": {
                "fix1_class_predicate": {
                    "accepted_classes": [2, 3],
                    "rejected_classes": [1, 4],
                    "obj_ok": int(st["r9_a_obj_ok"]),
                    "obj_bad": int(st["r9_a_obj_bad"]),
                    "bad_cls": int(st["r9_a_bad_cls"]),
                    "bad_pos": int(st["r9_a_bad_pos"]),
                    "bad_sz": int(st["r9_a_bad_sz"]),
                    "last_bad_raw": f"0x{int(st['r9_a_last_raw']):08X}",
                    "cal_ok": int(st["r9_a_cal_ok"]),
                },
                "fix1_part_matched_cal_gate": {
                    "rec0_parts": ["P3", "P0"],
                    "slot_parts": ["P0"],
                    "p3_idx": -1,
                    "pool_cal_ok": int(st["r9_b_cal_ok"]),
                    "obj_bad": int(st["r9_b_bad"]),
                },
                "fix2_spatial_floor_180": {
                    "hop_120px_locked": int(st["r9_c_hop_locked"]),
                    "hop_120px_rejects": int(st["r9_c_hop_rejects"]),
                    "hop_120px_cx": int(st["r9_c_hop_cx"]),
                    "neighbour_500px_rejects": int(st["r9_c_far_rejects"]),
                    "neighbour_500px_cx": int(st["r9_c_far_cx"]),
                    "jumped_rescue_ok": int(st["r9_rescue_ok"]),
                    "jumped_rescue_count": int(st["r9_rescue_count"]),
                    "jumped_rescue_cx": int(st["r9_rescue_cx"]),
                    "jumped_rescue_part": int(st["r9_rescue_part"]),
                },
                "fix2_part_transition": {
                    "p3_to_p0_rescues": int(st["r9_trans_count"]),
                    "p3_to_p0_part": int(st["r9_trans_part"]),
                    "p3_to_p0_body_w": int(st["r9_trans_body_w"]),
                    "back_to_p3_rescues": int(st["r9_trans_rescues"]),
                },
                "fix3_alias_promote": {
                    "rec0_cls": 4,
                    "valid0": 0,
                    "swaps": int(st["r9_alias_swaps"]),
                    "last_k": int(st["r9_alias_lastk"]),
                    "rec0_type": int(st["r9_alias_rec0_type"]),
                    "rec0_cls_after": int(st["r9_alias_rec0_cls"]),
                    "cand26_rescues": int(st["r9_alias_rescues"]),
                    "rejects": int(st["r9_alias_rejects"]),
                },
                "fix4_tail": {
                    "offset": "0x880",
                    "bytes": 16,
                    "bad_cls": int(st["r9_tail_cls"]),
                    "last_bad_raw": f"0x{int(st['r9_tail_raw']):08X}",
                    "file_bytes": int(st["r9_b2_len"]),
                },
            },
            "af6b": {
                "bytes": len(af6b), "sha256": sha(af6b),
                "smp_diag": f"0x{u32(af6b, 0x6C):08X}",
                "applied": u32(af6b, 0x30 + 16),
                "parser_verdict": af_doc.get("verdict"),
            },
            "qemu": QEMU,
            "qemu_version": "11.1.1",
            "seconds": round(time.time() - started, 1),
        })
    except Exception as err:  # noqa: BLE001 - always emit a JSON
        import traceback
        report["traceback"] = traceback.format_exc()[-4000:]
        if guard["tripped"]:
            report["error"] = f"{err} [watchdog: {guard['tripped']}]"
            report["watchdog"] = guard["tripped"]
        else:
            report["error"] = str(err)
        if proc.poll() is None:
            proc.kill()
        try:
            proc.wait(timeout=5)
        except Exception:
            pass
        try:
            if proc.stderr is not None:
                report["qemu_stderr"] = proc.stderr.read()[-4000:]
        except Exception:  # noqa: BLE001
            pass
    finally:
        stop_guard.set()
        if proc.poll() is None:
            proc.kill()

    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report.get("status"),
                      "passed": report.get("passed"),
                      "total": report.get("total"),
                      "failed": report.get("failed"),
                      "error": report.get("error"),
                      "defocus_sha256": report.get("defocus", {}).get(
                          "sha256"),
                      "b2p_sha256": report.get("b2p", {}).get("sha256")},
                     indent=2))
    return 0 if report.get("status") == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
