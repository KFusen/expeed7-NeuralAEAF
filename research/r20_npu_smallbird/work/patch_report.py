import pathlib
p=pathlib.Path("scripts/r20_report.py"); s=p.read_text(encoding="utf-8")
s=s.replace('''        r["high"] = ((high.get("models") or {}).get(nm) or {}).get("guarded")''','''        r["high"] = ((high.get("models") or {}).get(nm) or {}).get("guarded")
        r["high_raw"] = ((high.get("models") or {}).get(nm) or {}).get("raw")''')
s=s.replace('''        hb, hg = r.get("high_base") or {}, r.get("high") or {}
        if not hg:
            continue
        L.append(f"| `{nm}` | {fnum(hb.get('score'))} | {fnum(hg.get('score'))} | "
                 f"{fnum(hg.get('score'))} | {pct(hg.get('eye_pct'))} | "
                 f"{hg.get('neg_fp')} | {fnum(hg.get('delta_score'), 3)} |")''','''        hb, hg, hr = r.get("high_base") or {}, r.get("high") or {}, r.get("high_raw") or {}
        if not hg:
            continue
        L.append(f"| `{nm}` | {fnum(hb.get('score'))} | {fnum(hr.get('score'))} | "
                 f"{fnum(hg.get('score'))} | {pct(hg.get('eye_pct'))} | "
                 f"{hg.get('neg_fp')} | {fnum(hg.get('delta_score'), 3)} |")''')
s=s.replace('''    man = load("dataset_manifest.json", {}) or {}
    dm = payload.get("dataset_manifest") or (iso.get("dataset_manifest") or {})''','''    dm = iso.get("dataset_manifest") or {}''')
p.write_text(s,encoding="utf-8")
print("patched report")
