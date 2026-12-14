import json
for s in (60,120,168):
    p=f"eval/r20P_val_s{s:04d}.json"
    try: d=json.load(open(p))
    except Exception as e: print(p,"missing",e); continue
    print(f"== step {s} pos={d['pos_avg']} neg={d['neg_fp_frames']}/{d['n_neg']}")
    for k,v in d["per_kind"].items():
        print(f"   {k:16s} n={v['n']:3d} pos={v['pos_avg']:6.2f} eye%={v.get('eye_pct',0):5.1f} body%={v.get('body_pct',0):5.1f}")
