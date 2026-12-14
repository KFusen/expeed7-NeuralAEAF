import json
a=json.load(open("eval/r20_screen_all.json")); b=json.load(open("eval/r20_screen_C.json"))
envs=("5_branch_gull","7_small_gull","8_flying_eagle","9_ferry_scene")
def g(d,n,e,k): return d["raw"][n]["per_env"][e].get(k)
base={e:70.42 if e=="8_flying_eagle" else (53.83 if e=="7_small_gull" else (63.83 if e=="5_branch_gull" else 30.08)) for e in envs}
rows=[]
for d in (a,b):
    for n in d["raw"]:
        if n in ("v2","s2b"): continue
        sc=d["raw"][n]["score"]; neg=d["raw"][n]["neg_fp_frames"]
        dl=[g(d,n,e,"pos_avg")-base[e] for e in envs]
        rows.append((sc,neg,n,dl))
rows.sort(reverse=True)
print(f"{'model':18s} {'score':>7s} {'neg':>3s} {'5br':>6s} {'7sm':>6s} {'8ea':>6s} {'9fe':>6s}")
for sc,neg,n,dl in rows[:18]:
    print(f"{n:18s} {sc:7.2f} {neg:3d} "+" ".join(f"{x:+6.1f}" for x in dl))
