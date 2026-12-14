import json
d=json.load(open(r"C:\Users\chyfa\.gemini\antigravity\scratch\z8-311-expeed7-models\selftrain\sony_research\stage_s2b_npu_distill\eval\s2b_bench_645.json"))
for env in ("5_branch_gull","7_small_gull","8_flying_eagle","9_ferry_scene","10_nonbird_neg"):
    r=d["raw"]["s2b"]["per_env"][env]
    c=d["cascade"]["s2b"]["per_env"][env]
    print(env)
    print("  raw:",{k:r.get(k) for k in ("frames","eye","head","body","miss","pos_avg","eye_pct","any_pct","neg_fp_frames")})
    print("  cas:",{k:c.get(k) for k in ("frames","eye","head","body","miss","pos_avg","eye_pct","any_pct","neg_fp_frames","head_to_eye","body_to_eye")})
# frame verdict compare s2b raw eye in 9
for env in ("7_small_gull","9_ferry_scene","8_flying_eagle"):
    fr=d["frame_verdicts"]["s2b"]
    print(env, [ (f["frame"],f["verdict"],f["lock_path"],f["n_kept"]) for f in fr if f["env"]==env][:20])
