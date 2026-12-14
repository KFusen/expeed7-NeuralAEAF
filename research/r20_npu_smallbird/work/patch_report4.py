import pathlib
p=pathlib.Path("scripts/r20_report.py"); s=p.read_text(encoding="utf-8")
old='''    if hA.get("saved"):
        b = hA.get("baseline", {})
        z = hA["saved"][-1]
        L.append(f"- Run A (small/distant): 4,600 samples, 460 steps, lr "
                 f"{hA.get('args', {}).get('lr')}. Val (300): pos_avg "
                 f"{b.get('pos_avg')}→{z.get('pos_avg')}, body_recall "
                 f"{b.get('body_recall_pct')}→{z.get('body_recall_pct')}%, "
                 f"eye {b.get('eye_recall_pct')}→{z.get('eye_recall_pct')}%, "
                 f"negFP {b.get('neg_fp_frames')}→{z.get('neg_fp_frames')}/{b.get('n_neg')}.")'''
new='''    if hA.get("saved"):
        b = hA.get("baseline", {})
        z = hA["saved"][-1]
        zv = load(f"r20A_val_s{z['step']:04d}.json", {}) or {}
        L.append(f"- Run A (small/distant): 4,600 samples, 460 steps, lr "
                 f"{hA.get('args', {}).get('lr')}. Val (300): pos_avg "
                 f"{b.get('pos_avg')}→{z.get('pos_avg')}, body_recall "
                 f"{b.get('body_recall_pct')}→{zv.get('body_recall_pct')}%, "
                 f"eye {b.get('eye_recall_pct')}→{zv.get('eye_recall_pct')}%, "
                 f"negFP {b.get('neg_fp_frames')}→{zv.get('neg_fp_frames')}/{zv.get('n_neg')}.")'''
assert old in s
s=s.replace(old,new,1)
old2='''        L.append(f"- Run C (large-flight add-on): 5,600 = A's 4,600 + 1,000 large "
                 f"flying/perched CUB birds (16–40% area), 560 steps, lr "
                 f"{hC.get('args', {}).get('lr')}. ValC (450): pos_avg "
                 f"{b.get('pos_avg')}→{z.get('pos_avg')}, negFP "
                 f"{b.get('neg_fp_frames')}→{z.get('neg_fp_frames')}/{b.get('n_neg')}. "'''
new2='''        zv = load(f"r20C_val_s{z['step']:04d}.json", {}) or {}
        L.append(f"- Run C (large-flight add-on): 5,600 = A's 4,600 + 1,000 large "
                 f"flying/perched CUB birds (16–40% area), 560 steps, lr "
                 f"{hC.get('args', {}).get('lr')}. ValC (450): pos_avg "
                 f"{b.get('pos_avg')}→{z.get('pos_avg')}, negFP "
                 f"{b.get('neg_fp_frames')}→{zv.get('neg_fp_frames')}/{zv.get('n_neg')}. "'''
assert old2 in s
s=s.replace(old2,new2,1)
p.write_text(s,encoding="utf-8")
print("patched run metrics")
