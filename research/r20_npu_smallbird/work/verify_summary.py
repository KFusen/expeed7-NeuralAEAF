import json
d=json.load(open("eval/r20_verify_r20.json",encoding="utf-8"))
print("bytes",d["body_bytes"],"sha",d["body_sha256"])
print("layout",{k:d["layout"][k] for k in ("n_matrix","n_batches","roundtrip_byte_differences","all_weight_bias_spans_are_exact_f16","vs_s2b_byte_differences_outside_weight_spans","vs_s2b_instruction_layout_identical")})
print("cpu",d["cpu_unmodified_core"])
print("sha_matches_path",d["sha_matches_path_bytes"])
print("mirror",d["mirror"])
