import json
d=json.load(open("eval/r20_screen_N.json"))
envs=("5_branch_gull","7_small_gull","8_flying_eagle","9_ferry_scene")
def g(n,e): return d["raw"][n]["per_env"][e]["pos_avg"]
base={e:g("s2b",e) for e in envs}
print(f"{'model':20s} {'score':>7s} {'neg':>3s} " + " ".join(f"{e[:6]:>7s}" for e in envs))
for n in sorted(d["raw"], key=lambda x:-d["raw"][x]["score"]):
    print(f"{n:20s} {d['raw'][n]['score']:7.2f} {d['raw'][n]['neg_fp_frames']:3d} " + " ".join(f"{g(n,e)-base[e]:+7.1f}" for e in envs))
