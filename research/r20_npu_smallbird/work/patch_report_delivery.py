import pathlib
p=pathlib.Path("scripts/r20_report.py"); s=p.read_text(encoding="utf-8")
s=s.replace('''    L.append("## 1. Delivery")''','''    L.append("## 1. Artifact integrity (best candidate)")
    if not ship:
        L.append("")
        L.append("HOLD: this body is *not* published as `pcnnp744_r20.bin`. The "
                 "integrity proof is reported because it is the best candidate and "
                 "the same proof would be used if it were shipped.")''')
p.write_text(s,encoding="utf-8")
print("ok")
