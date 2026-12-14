import pathlib
p=pathlib.Path("scripts/r20_verify.py"); s=p.read_text(encoding="utf-8")
old='''    # --- V2 vs stock classification ------------------------------------------'''
new='''    # --- artifact vs S2b: every non-weight byte must be identical -------------
    s2b_body, _ = C.load_container_body(C.S2B_BIN, 0)
    covered_mask = np.zeros(C.BODY_LEN, bool)
    for o in mats:
        covered_mask[o["weight_off"]:o["weight_off"] + 512] = True
        if o["bias_off"] is not None:
            covered_mask[o["bias_off"]:o["bias_off"] + 32] = True
    a = np.frombuffer(body, np.uint8)
    b = np.frombuffer(s2b_body, np.uint8)
    outside_diff = int(np.sum((a != b) & (~covered_mask)))
    inside_diff = int(np.sum((a != b) & covered_mask))

    # --- V2 vs stock classification ------------------------------------------'''
assert old in s
s=s.replace(old,new,1)
old2='''            "all_weight_bias_spans_are_exact_f16": bool(f16_ok),
        },'''
new2='''            "all_weight_bias_spans_are_exact_f16": bool(f16_ok),
            "vs_s2b_byte_differences_outside_weight_spans": outside_diff,
            "vs_s2b_byte_differences_inside_weight_spans": inside_diff,
            "vs_s2b_instruction_layout_identical": outside_diff == 0,
        },'''
assert old2 in s
s=s.replace(old2,new2,1)
p.write_text(s,encoding="utf-8")
print("patched verify")
