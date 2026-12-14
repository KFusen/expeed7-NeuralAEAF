import json
d=json.load(open("eval/r20_screen_all.json"))
envs=("5_branch_gull","7_small_gull","8_flying_eagle","9_ferry_scene")
def g(n,e,k): return d["raw"][n]["per_env"][e].get(k)
base={e:g("s2b",e,"pos_avg") for e in envs}
print(f"{'model':18s} {'score':>7s} {'neg':>3s} " + " ".join(f"{e[:7]:>8s}" for e in envs) + "   delta(7,8,9)")
for n in sorted(d["raw"], key=lambda x:-d["raw"][x]["score"]):
    cells=" ".join(f"{g(n,e,'pos_avg'):8.2f}" for e in envs)
    dlt=" ".join(f"{g(n,e,'pos_avg')-base[e]:+6.1f}" for e in envs[1:])
    print(f"{n:18s} {d['raw'][n]['score']:7.2f} {d['raw'][n]['neg_fp_frames']:3d} {cells}   {dlt}")
