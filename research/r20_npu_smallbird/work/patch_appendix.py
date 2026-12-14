import pathlib
p=pathlib.Path("scripts/r20_report.py"); s=p.read_text(encoding="utf-8")
old='''    L.append("## 4. Per-environment 645 (cascade pos_avg)")'''
new='''    if screen.get("models"):
        L.append("### 3b. Appendix — every screened candidate (5-env raw proxy)")
        L.append("")
        L.append("Screening uses the raw NPU rubric on the five decisive environments "
                 "(5/7/8/9/10) and is the pre-selection signal; the finalists above "
                 "were then run through the full deployed cascade. Deltas are raw "
                 "pos_avg vs S2b on the same five environments.")
        L.append("")
        L.append("| model | raw score | negFP | 5_branch Δ | 7_small Δ | 8_flying Δ | 9_ferry Δ |")
        L.append("|---|---|---|---|---|---|---|")
        senc = screen.get("envs") or ["5_branch_gull", "7_small_gull",
                                      "8_flying_eagle", "9_ferry_scene"]
        sb = (screen.get("models") or {}).get("s2b", {}).get("per_env", {})
        for nm, sc in sorted(screen["models"].items(),
                             key=lambda kv: -kv[1].get("score", 0)):
            pe = sc.get("per_env", {})
            L.append("| " + " | ".join([
                f"`{nm}`", fnum(sc.get("score")), str(sc.get("neg_fp_frames", "—")),
                fnum(pe.get("5_branch_gull", 0) - sb.get("5_branch_gull", 0)),
                fnum(pe.get("7_small_gull", 0) - sb.get("7_small_gull", 0)),
                fnum(pe.get("8_flying_eagle", 0) - sb.get("8_flying_eagle", 0)),
                fnum(pe.get("9_ferry_scene", 0) - sb.get("9_ferry_scene", 0)),
            ]) + " |")
        L.append("")
    L.append("## 4. Per-environment 645 (cascade pos_avg)")'''
assert old in s
s=s.replace(old,new,1)
p.write_text(s,encoding="utf-8")
print("patched appendix")
