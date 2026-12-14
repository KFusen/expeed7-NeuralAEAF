import json
m=json.load(open("r20_npu_metrics.json",encoding="utf-8"))
print("primary",m["primary"],"verdict",m["verdict"])
c=m["candidates"]["M_a0100_b0100"]
print("cas score",c["cascade"]["score"],"neg",c["cascade"]["neg_fp_frames"])
for e in ("2_lowlight_gull","4_blur_gull","7_small_gull","8_flying_eagle","9_ferry_scene","5_branch_gull"):
    print(e,c["cascade"]["per_env"][e]["pos_avg"])
print("gate",m["gate"])
