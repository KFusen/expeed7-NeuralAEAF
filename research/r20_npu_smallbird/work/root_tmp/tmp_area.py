import json, numpy as np, collections
p=r"C:\Users\chyfa\.gemini\antigravity\scratch\z8-311-expeed7-models\selftrain\sony_research\stage_s2b_npu_distill\eval\s2b_bench_645.json"
d=json.load(open(p))
thr=(800,800,801,801,800,800)
for env in d["frames"]:
    rows=[r for r in d["rows"]["s2b"] if r["env"]==env and r["slot"] in (4,5) and r["score"]>=thr[4]]
    if not rows: 
        print(env,"no cam body"); continue
    # best per frame
    by={}
    for r in rows:
        k=r["frame"]
        if k not in by or r["score"]>by[k]["score"]: by[k]=r
    areas=[100.0*r["w"]*r["h"]/(384*256) for r in by.values()]
    sides=[r["w"] for r in by.values()]
    print(f"{env:18s} n={len(by):3d} area% med={np.median(areas):6.2f} p10={np.percentile(areas,10):6.2f} p90={np.percentile(areas,90):6.2f} w med={np.median(sides):5.1f} p10={np.percentile(sides,10):5.1f} p90={np.percentile(sides,90):5.1f}")
print()
# also all slots for 9_ferry and 7_small: eye/head sizes
for env in ("7_small_gull","8_flying_eagle","9_ferry_scene","5_branch_gull"):
    print("==",env)
    for slot,name in ((0,"head"),(4,"body")):
        rows=[r for r in d["rows"]["s2b"] if r["env"]==env and r["slot"]==slot and r["score"]>=thr[slot]]
        by={}
        for r in rows:
            k=r["frame"]
            if k not in by or r["score"]>by[k]["score"]: by[k]=r
        if by:
            ar=[100.0*r["w"]*r["h"]/(384*256) for r in by.values()]
            print(f"  {name}: n={len(by)} area% med={np.median(ar):.2f} min={min(ar):.2f} max={max(ar):.2f}  w med={np.median([r['w'] for r in by.values()]):.1f}")
