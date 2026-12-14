import json, numpy as np
meta=json.load(open("cache/train/meta.json",encoding="utf-8"))
from collections import defaultdict
d=defaultdict(list); nobj=defaultdict(list)
for e in meta:
    b=[o for o in e["objects"] if o["cls"]==4]
    if b:
        bb=b[0]["box"]; d[e["kind"]].append(100.0*(bb[2]-bb[0])*(bb[3]-bb[1])/(384*256))
    nobj[e["kind"]].append(len(e["objects"]))
print(f"{'kind':16s} {'n':>5s} {'area%med':>9s} {'p10':>6s} {'p90':>6s} {'wmed':>5s} {'objs':>5s}")
for k in sorted(d):
    a=np.array(d[k]); n=np.array(nobj[k])
    bw=[o["box"][2]-o["box"][0] for e in meta if e["kind"]==k for o in e["objects"] if o["cls"]==4]
    print(f"{k:16s} {len(a):5d} {np.median(a):9.2f} {np.percentile(a,10):6.2f} {np.percentile(a,90):6.2f} {np.median(bw):5.1f} {np.mean(n):5.1f}")
