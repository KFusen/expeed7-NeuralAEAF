import json
b=json.load(open("eval/r20P_val_baseline.json"))
f=json.load(open("eval/r20P_val_s0180.json"))
print(f"{'kind':16s} {'base_pos':>8s} {'s180_pos':>8s} {'base_eye':>8s} {'s180_eye':>8s}")
for k in b["per_kind"]:
    bb=b["per_kind"][k]; ff=f["per_kind"].get(k,{})
    print(f"{k:16s} {bb.get('pos_avg',0):8.2f} {ff.get('pos_avg',0):8.2f} {bb.get('eye_pct',0):8.1f} {ff.get('eye_pct',0):8.1f}")
print("baseline", {k:b[k] for k in ("pos_avg","eye_recall_pct","body_recall_pct","neg_fp_frames")})
