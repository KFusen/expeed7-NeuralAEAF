import json
d=json.load(open("eval/r20_cub_test.json",encoding="utf-8"))
print("models",list(d["raw"]))
for n,r in d["raw"].items():
    c=r.get("cascade",{})
    print(f"{n:18s} body={r['body_recall_pct']:6.2f} head={r['head_recall_pct']:6.2f} eye_pres={r['eye_presence_pct']:6.2f} eye12={r['eye_hit12_pct']:6.2f} eye24={r['eye_hit24_pct']:6.2f} errmed={r['eye_err_median_px']} lock={c.get('eye_lock_pct')} cas12={c.get('cascade_eye_hit12_pct')} cas24={c.get('cascade_eye_hit24_pct')} paths={c.get('path_counts')}")
