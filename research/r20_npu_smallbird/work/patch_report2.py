import pathlib, json
p=pathlib.Path("scripts/r20_report.py"); s=p.read_text(encoding="utf-8")

# 1) method: add run A/C details after the VRAM/checkpoint bullets
old='''    L.append("- Soups are computed from the evaluated f16 bodies, so every row is "
             "reproducible from files in this stage.")'''
new='''    hA = load("r20A_history.json", {}) or {}
    hC = load("r20C_history.json", {}) or {}
    if hA.get("saved"):
        b = hA.get("baseline", {})
        z = hA["saved"][-1]
        L.append(f"- Run A (small/distant): 4,600 samples, 460 steps, lr "
                 f"{hA.get('args', {}).get('lr')}. Val (300): pos_avg "
                 f"{b.get('pos_avg')}→{z.get('pos_avg')}, body_recall "
                 f"{b.get('body_recall_pct')}→{z.get('body_recall_pct')}%, "
                 f"eye {b.get('eye_recall_pct')}→{z.get('eye_recall_pct')}%, "
                 f"negFP {b.get('neg_fp_frames')}→{z.get('neg_fp_frames')}/{b.get('n_neg')}.")
    if hC.get("saved"):
        b = hC.get("baseline", {})
        z = hC["saved"][-1]
        zl = (z.get("per_kind") or {}).get("large_flight", {})
        bl = (b.get("per_kind") or {}).get("large_flight", {})
        bc = (b.get("per_kind") or {}).get("clean", {})
        zc = (z.get("per_kind") or {}).get("clean", {})
        L.append(f"- Run C (large-flight add-on): 5,600 = A's 4,600 + 1,000 large "
                 f"flying/perched CUB birds (16–40% area), 560 steps, lr "
                 f"{hC.get('args', {}).get('lr')}. ValC (450): pos_avg "
                 f"{b.get('pos_avg')}→{z.get('pos_avg')}, negFP "
                 f"{b.get('neg_fp_frames')}→{z.get('neg_fp_frames')}/{b.get('n_neg')}. "
                 f"Large-flight recall fell {bl.get('pos_avg')}→{zl.get('pos_avg')} "
                 f"and clean {bc.get('pos_avg')}→{zc.get('pos_avg')}: synthetic "
                 f"large-bird replay did not preserve the real eagle.")
    L.append("- Candidate families: s2b + a·(run-A ckpt − s2b), s2b + "
             "a·(run-C ckpt − s2b), v2/s2b/run-C 3-way soups, and multi-direction "
             "s2b + a·(run-A − s2b) + b·(run-C − s2b). Negative coefficients of "
             "the run-C direction were also screened to test whether subtracting "
             "the large-bird cost could restore the eagle.")
    L.append("- Soups are computed from the evaluated f16 bodies, so every row is "
             "reproducible from files in this stage.")'''
assert old in s
s=s.replace(old,new,1)

# 2) candidate body table after the main candidate table
old2='''    L.append("Δ cas is relative to the shipped S2b cascade score 65.6415.")'''
new2='''    L.append("Δ cas is relative to the shipped S2b cascade score 65.6415.")
    L.append("")
    L.append("Finalist bodies (all 1,543,726 B):")
    L.append("")
    L.append("| model | body path | SHA-256 |")
    L.append("|---|---|---|")
    for nm in order:
        r = by[nm]
        if nm in ("v2",):
            continue
        L.append(f"| `{nm}` | `{r.get('body')}` | `{r.get('sha') or (bench.get('models', {}).get(nm, {}) or {}).get('body_sha256')}` |")'''
assert old2 in s
s=s.replace(old2,new2,1)

# 3) guarded delta note
old3='''    L.append("| model | base cas | +highres raw | +highres guarded | guarded eye% | guarded negFP | Δ guarded |")'''
new3='''    L.append("`Δ guarded` is the highres gain over the same model's deployed "
             "cascade base (so 6.435 for S2b reproduces the published R18 Table 3).")
    L.append("")
    L.append("| model | base cas | +highres raw | +highres guarded | guarded eye% | guarded negFP | Δ guarded |")'''
assert old3 in s
s=s.replace(old3,new3,1)

# 4) remove duplicate parallel line
old4='''        L.append(f"- Parallel firmware dispatch tree `selftrain/z8_probe` mtime hits "
                 f"(not attributable to this stage): "
                 f"{(iso.get('parallel_dispatch_tree') or {}).get('n_hits')} files.")'''
new4=''''''
assert old4 in s
s=s.replace(old4,new4,1)
p.write_text(s,encoding="utf-8")
print("patched method/body/guarded")
