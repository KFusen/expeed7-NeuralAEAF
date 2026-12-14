import pathlib
p=pathlib.Path("scripts/r20_report.py"); s=p.read_text(encoding="utf-8")
old='''    L.append("Δ cas is relative to the shipped S2b cascade score 65.6415. `stock` "
             "was added after the finalist sweep and re-run on this exact evaluator "
             "to reproduce the published 68.4101 / 19-FP reference; it is shown for "
             "context, not as an R20 candidate (it fails the ≤6 negFP charter).")'''
new='''    L.append("Δ cas is relative to the shipped S2b cascade score 65.6415. `stock` "
             "was added after the finalist sweep and re-run on this exact evaluator "
             "to reproduce the published 68.4101 / 19-FP reference; it is shown for "
             "context, not as an R20 candidate (it fails the ≤6 negFP charter).")
    if "stock" in by and (by["stock"].get("cas") or {}).get("per_env"):
        sp = by["stock"]["cas"]["per_env"]
        L.append("")
        L.append(f"Stock context: stock reaches 9_ferry {sp.get('9_ferry_scene', {}).get('pos_avg')} "
                 f"and 7_small {sp.get('7_small_gull', {}).get('pos_avg')} with "
                 f"{by['stock']['cas'].get('head_to_eye')} head→eye locks, but pays "
                 f"{(by['stock'].get('cas') or {}).get('neg_fp_frames')}/105 cascade "
                 f"negFP. The S2b/R20 charter is the low-FP body, so the gate is "
                 f"relative to S2b; stock is not a drop-in replacement under that "
                 f"charter.")'''
assert old in s
s=s.replace(old,new,1)
# CUB note
old2='''    L.append("## 7. Backlit green parrot probe")'''
new2='''    L.append("Stock's CUB body recall is higher (98.08%) but its eye@12px is much "
             "lower (71.50%): the stock body localises bodies, the S2b/R20 lineage "
             "localises eyes. R20 keeps the S2b eye advantage (84.0–84.6%) within "
             "~1 pt.")
    L.append("")
    L.append("## 7. Backlit green parrot probe")'''
assert old2 in s
s=s.replace(old2,new2,1)
p.write_text(s,encoding="utf-8")
print("patched stock context")
