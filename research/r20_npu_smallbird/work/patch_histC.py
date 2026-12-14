import pathlib
p=pathlib.Path("scripts/r20_report.py"); s=p.read_text(encoding="utf-8")
s=s.replace('''    hist = load("r20A_history.json", {})''','''    hist = load("r20A_history.json", {})
    histC = load("r20C_history.json", {})''')
s=s.replace('''        "training": hist,''','''        "training": hist,
        "training_C": histC,''')
p.write_text(s,encoding="utf-8")
print("ok")
