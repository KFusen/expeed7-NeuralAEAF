import json
d=json.load(open("eval/screen_probe.json"))
def get(n,env,k): return d["raw"][n]["per_env"][env].get(k)
print(f"{'model':14s} {'score':>7s} {'neg':>3s} | " + " | ".join(f"{e[:11]:>11s}" for e in ("5_branch_gull","7_small_gull","8_flying_eagle","9_ferry_scene")))
for n in ["v2","s2b","pF_a0080","pF_a0120","pF_a0160","pF_a0200","pF_a0250","pF_a0300","pF_a0400"]:
    cells=[f"{get(n,e,'pos_avg'):11.2f}" for e in ("5_branch_gull","7_small_gull","8_flying_eagle","9_ferry_scene")]
    print(f"{n:14s} {d['raw'][n]['score']:7.2f} {d['raw'][n]['neg_fp_frames']:3d} | "+" | ".join(cells))
print()
# deltas vs s2b
for n in ["pF_a0120","pF_a0200","pF_a0300"]:
    print(n, {e: round(get(n,e,'pos_avg')-get('s2b',e,'pos_avg'),2) for e in ("5_branch_gull","7_small_gull","8_flying_eagle","9_ferry_scene")},
          "eye%", {e: round(get(n,e,'eye_pct')-get('s2b',e,'eye_pct'),2) for e in ("5_branch_gull","7_small_gull","8_flying_eagle","9_ferry_scene")})
