import pathlib
p=pathlib.Path("scripts/r20_report.py"); s=p.read_text(encoding="utf-8")
s=s.replace('''    bench = load("r20_bench_645.json", {})''','''    bench = load("r20_bench_645_all.json", {}) or load("r20_bench_645.json", {})''')
s=s.replace('''    cub = load("r20_cub_test.json", {})''','''    cub = load("r20_cub_all.json", {}) or load("r20_cub_test.json", {})''')
s=s.replace('''    order = [nm for nm in ("v2", "s2b") if nm in by] + \\
            [nm for nm in by if nm not in ("v2", "s2b")]''','''    order = [nm for nm in ("stock", "v2", "s2b") if nm in by] + \\
            [nm for nm in by if nm not in ("stock", "v2", "s2b")]''')
s=s.replace('''    L.append("Δ cas is relative to the shipped S2b cascade score 65.6415.")''','''    L.append("Δ cas is relative to the shipped S2b cascade score 65.6415. `stock` "
             "was added after the finalist sweep and re-run on this exact evaluator "
             "to reproduce the published 68.4101 / 19-FP reference; it is shown for "
             "context, not as an R20 candidate (it fails the ≤6 negFP charter).")''')
p.write_text(s,encoding="utf-8")
print("patched report stock")
