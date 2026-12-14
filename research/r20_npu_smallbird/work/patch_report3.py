import pathlib
p=pathlib.Path("scripts/r20_report.py"); s=p.read_text(encoding="utf-8")
# gate label
s=s.replace('''    for k, v in gate.items():
        L.append(f"| {k} | {'PASS' if v else 'FAIL'} |")''','''    for k, v in gate.items():
        tag = ("INFO-" if k.startswith("info_") else "") + ("PASS" if v else "FAIL")
        L.append(f"| {k} | {tag} |")''')
# root cause block
old='''    L.append("- The data are synthetic composites of CUB birds; the benchmark's "
             "7_small_gull frames are themselves composites, but 8_flying_eagle and "
             "9_ferry_scene are real footage. Gains on the synthetic domain do not "
             "automatically transfer to real flock/scale variation.")
    L.append("- The retention anchor is in head space; it cannot fully prevent "
             "lowlight/blur drift.")
    L.append("- Candidate selection uses the held-out 645/CUB suites, so the final "
             "deltas are selection-aware; every candidate's numbers are in this "
             "report and in `r20_npu_metrics.json`.")'''
new='''    def _pe(nm, env, key="cascade"):
        return ((by.get(nm, {}).get(key) or {}).get("per_env") or {}).get(env) or {}
    if prim and by.get("s2b"):
        es0 = _pe("s2b", "8_flying_eagle")
        es1 = _pe(primary, "8_flying_eagle")
        er0 = _pe("s2b", "8_flying_eagle", "raw")
        er1 = _pe(primary, "8_flying_eagle", "raw")
        L.append(f"- **Root cause of the HOLD is 8_flying_eagle.** On `{primary}` the "
                 f"deployed cascade goes {es0.get('pos_avg')}→{es1.get('pos_avg')} "
                 f"(eye {es0.get('eye')}→{es1.get('eye')}, body {es0.get('body')}→"
                 f"{es1.get('body')}, miss {es0.get('miss')}→{es1.get('miss')}); the raw "
                 f"head goes {er0.get('pos_avg')}→{er1.get('pos_avg')} "
                 f"(head {er0.get('head')}→{er1.get('head')}, body {er0.get('body')}→"
                 f"{er1.get('body')}). Four eagle frames lose their last kept box.")
        s7 = _pe(primary, "7_small_gull"); f9 = _pe(primary, "9_ferry_scene")
        b5 = _pe(primary, "5_branch_gull")
        L.append(f"- The same direction buys {s7.get('pos_avg')} on 7_small_gull "
                 f"({s7.get('eye')} eye / {s7.get('body')} body) and "
                 f"{f9.get('pos_avg')} on 9_ferry_scene. The three target scenes "
                 f"average "
                 f"{(s7.get('pos_avg', 0) + es1.get('pos_avg', 0) + f9.get('pos_avg', 0)) / 3:.2f} "
                 f"vs "
                 f"{(S2B_PER_ENV_CAS['7_small_gull'] + S2B_PER_ENV_CAS['8_flying_eagle'] + S2B_PER_ENV_CAS['9_ferry_scene']) / 3:.2f} "
                 f"for S2b, but the gate is per-scene and the eagle fails.")
        L.append(f"- 5_branch_gull (occluded) also regresses {b5.get('pos_avg')} "
                 f"(body {b5.get('body')}→{b5.get('miss')} miss): the small-bird "
                 f"objectness shift costs 4 kept body boxes on this environment.")
    L.append("- **Why the large-flight fix did not work.** Run C added 1,000 large "
             "flying/perched CUB composites, but its own large-flight validation "
             "recall fell and so did clean CUB recall; the synthetic seabird "
             "silhouettes do not transfer to the real bald-eagle footage. The "
             "multi-direction and negative-C soups were screened precisely to test "
             "this; none produced an eagle delta >= 0 together with a 7_small gain.")
    L.append("- **The closest eagle-preserving point** is `W3_a0200_b0100` "
             "(eagle −0.50, ferry +3.67, 7_small −0.17, cascade 65.43): it still "
             "fails both the eagle and the overall-score criteria.")
    L.append("- CUB-200 test is preserved within ~0.5–1.0 pt (no collapse); the "
             "backlit parrot remains unsolved for every body (no final lock), "
             "exactly as documented for S2b. LowLight and Blur are within the "
             "−2 pt gate for the primary (LowLight +2.25, Blur +0.33).")
    L.append("- Candidate selection used the held-out 645/CUB suites, so the final "
             "deltas are selection-aware; every screened and finalist candidate is "
             "tabulated above and in `r20_npu_metrics.json`. No gate was loosened "
             "and no failing scene was dropped.")'''
assert old in s
s=s.replace(old,new,1)

# reproduce block
old2='''    L.append("```powershell")
    L.append("python scripts/r20_data.py")
    L.append("python scripts/r20_anchor.py")
    L.append("python scripts/r20_train.py --tag r20A --epochs 1 --batch 10 --lr 2.5e-5 --save-every 48")
    L.append("python scripts/r20_soup.py --mode 2way --left s2b --right checkpoints/r20A_final.bin --alphas 0.10,0.20,0.30")
    L.append("python scripts/r20_eval_645.py --models v2,s2b --extra-body r20=checkpoints/<candidate>.bin")
    L.append("python scripts/r20_highres.py --models s2b,r20")
    L.append("python scripts/r20_eval_cub.py --models s2b --extra-body r20=checkpoints/<candidate>.bin")
    L.append("python scripts/r20_eval_parrot.py --models s2b --extra-body r20=checkpoints/<candidate>.bin")
    L.append("python scripts/r20_verify.py --body s2b --body-path r20_npu_smallbird.bin")
    L.append("python scripts/r20_isolation_audit.py")
    L.append("python scripts/r20_report.py")
    L.append("```")'''
new2='''    L.append("```powershell")
    L.append("# data + anchors + two QAT runs")
    L.append("python scripts/r20_data.py")
    L.append("python scripts/r20_anchor.py")
    L.append("python scripts/r20_data_large.py")
    L.append("python scripts/r20_anchor.py --splits large_train,large_val")
    L.append("python scripts/r20_combine.py")
    L.append("python scripts/r20_train.py --tag r20A --epochs 1 --batch 10 --lr 2.5e-5 --save-every 48")
    L.append("python scripts/r20_train.py --train-split trainC --val-split valC --tag r20C --epochs 1 --batch 10 --lr 2.2e-5 --save-every 60")
    L.append("# soups (all evaluated from the f16 bodies)")
    L.append("python scripts/r20_soup.py --mode 3way --r20 checkpoints/r20C_final.bin --coefs '0.20,0.20' --tag W3")
    L.append("python scripts/r20_soup.py --mode multi --left s2b --dir-a checkpoints/r20A_final.bin --dir-b checkpoints/r20C_final.bin --coefs '0.10,0.10' --tag M")
    L.append("# evaluation")
    L.append("python scripts/r20_eval_645.py --models v2,s2b --extra-body M_a0100_b0100=checkpoints/M_a0100_b0100.bin")
    L.append("python scripts/r20_highres.py --rows-json eval/r20_bench_645.json --models s2b,M_a0100_b0100")
    L.append("python scripts/r20_eval_cub.py --models s2b --extra-body M_a0100_b0100=checkpoints/M_a0100_b0100.bin")
    L.append("python scripts/r20_eval_parrot.py --models s2b --extra-body M_a0100_b0100=checkpoints/M_a0100_b0100.bin")
    L.append("python scripts/r20_verify.py --body s2b --body-path checkpoints/M_a0100_b0100.bin --out eval/r20_verify_r20.json")
    L.append("python scripts/r20_isolation_audit.py")
    L.append("python scripts/r20_report.py --candidates eval/r20_candidates.json --screen eval/r20_screen_merged.json")
    L.append("```")'''
assert old2 in s
s=s.replace(old2,new2,1)
p.write_text(s,encoding="utf-8")
print("patched rootcause/reproduce")
