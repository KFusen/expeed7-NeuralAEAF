#!/usr/bin/env python3
"""04.64.00 Part B runner: probe stats, status map and check labels."""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
P = HERE / "stage_rel0464_np2k" / "r20_clean_partB_el1_wsl_direct.py"
text = P.read_text(encoding="utf-8")


def rep(old: str, new: str, count: int = 1) -> None:
    global text
    n = text.count(old)
    if n != count:
        sys.stderr.write("MATCH COUNT %d (want %d): %s\n" % (n, count, old[:120]))
        raise SystemExit(1)
    text = text.replace(old, new)


rep("PROD_PROBE_BYTES = 130_856", "PROD_PROBE_BYTES = 129_608")
rep("PROD_PROBE_INSNS = 15_035", "PROD_PROBE_INSNS = 14_716")

rep('''    "r462_e2e_synth_app": 1113, "r462_e2e_trace_grad": 1114,
''',
    '''    "r462_e2e_synth_app": 1113, "r462_e2e_trace_grad": 1114,
    "r463_mode0_cls2": 1115, "r463_p4_recovery": 1116,
    "r463_drift_clear": 1117, "r463_cadence": 1118,
''')

rep('''        checks["r458_no_p4_synth_p3"] = (
            int(st["r458_p3_pub"]) == 1 and
            int(st["r458_p3_flags"]) == 1 and
            int(st["r458_p3_anchor"]) == 1 and
            int(st["r458_p3_eye"]) == 1)
        checks["r458_synth_p4_12_bytes"] = int(st["r458_p4_bytes"]) == 1
        checks["r458_immediate_vis_refresh"] = int(st["r458_vis_refresh"]) == 1
        checks["r458_path_a_relaxed_size"] = (
            int(st["r458_path_a_grow"]) == 1 and
            int(st["r458_path_a_reject"]) == 1)''',
    '''        checks["r458_native_p3_eye_yields"] = (
            int(st["r458_p3_pub"]) == 1 and
            int(st["r458_p3_flags"]) == 1 and
            int(st["r458_p3_anchor"]) == 1 and
            int(st["r458_p3_eye"]) == 1)
        checks["r458_native_p4_0byte_writeback"] = (
            int(st["r458_p4_bytes"]) == 1)
        checks["r458_immediate_vis_refresh"] = int(st["r458_vis_refresh"]) == 1
        checks["r458_native_p4_recovery_and_drift_clear"] = (
            int(st["r458_path_a_grow"]) == 1 and
            int(st["r458_path_a_reject"]) == 1)''')

rep('''        checks["r459_delta_refine_translation_invariant"] = (
            int(st["r459_delta_refine"]) == 1)''',
    '''        checks["r459_native_p4_delta_no_write"] = (
            int(st["r459_delta_refine"]) == 1)''')

rep('''        checks["r460_refine_p4_real_shape"] = (
            int(st["r460_refine_pub"]) == 1 and
            int(st["r460_refine_app"]) == 1)
        checks["r460_refine_p4_mode1"] = int(st["r460_refine_mode1"]) == 1''',
    '''        checks["r460_native_p4_yield_no_write"] = (
            int(st["r460_refine_pub"]) == 1 and
            int(st["r460_refine_app"]) == 1)
        checks["r460_native_p4_yield_mode1"] = (
            int(st["r460_refine_mode1"]) == 1)''')

rep('''        checks["r461_people_type_agnostic_refine"] = (
            int(st["r461_refine_types"]) == 1)''',
    '''        checks["r461_people_type_agnostic_native_p4"] = (
            int(st["r461_refine_types"]) == 1)''')

rep('''        checks["r462_real_l5_vis_trace_grads"] = (
            int(st["r462_e2e_trace_grad"]) == 1)''',
    '''        checks["r462_real_l5_vis_trace_grads"] = (
            int(st["r462_e2e_trace_grad"]) == 1)
        checks["r463_mode0_cls2_land5_zero"] = (
            int(st["r463_mode0_cls2"]) == 1)
        checks["r463_p4_recovery_clears_synth_flag"] = (
            int(st["r463_p4_recovery"]) == 1)
        checks["r463_drift_drop_clears_synth_flag"] = (
            int(st["r463_drift_clear"]) == 1)
        checks["r463_people_cadence_2_12_18_25"] = (
            int(st["r463_cadence"]) == 1)''')

P.write_text(text, encoding="utf-8", newline="")
print("patched", P)
