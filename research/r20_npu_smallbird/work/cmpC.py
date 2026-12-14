import json,glob
f=sorted(glob.glob("eval/r20C_val_s*.json"))[-1]
b=json.load(open("eval/r20C_val_baseline.json")); d=json.load(open(f))
print("latest",f)
for k in b["per_kind"]:
    bb=b["per_kind"][k]; ff=d["per_kind"].get(k,{})
    print(f"{k:16s} base_pos={bb.get('pos_avg',0):6.2f} now={ff.get('pos_avg',0):6.2f} base_eye={bb.get('eye_pct',0):5.1f} now_eye={ff.get('eye_pct',0):5.1f} base_body={bb.get('body_pct',0):5.1f} now_body={ff.get('body_pct',0):5.1f}")
