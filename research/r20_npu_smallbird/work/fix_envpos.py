import pathlib
p=pathlib.Path("scripts/r20_report.py"); s=p.read_text(encoding="utf-8")
s=s.replace('''        r["cas"] = (bench.get("cascade") or {}).get(nm)''','''        r["cascade"] = (bench.get("cascade") or {}).get(nm)
        r["cas"] = r["cascade"]''')
s=s.replace('''    print("DBG prim", primary, "low", env_pos(prim, "2_lowlight_gull"), "blur", env_pos(prim, "4_blur_gull"), "s2blow", S2B_PER_ENV_CAS["2_lowlight_gull"])
''','''''')
p.write_text(s,encoding="utf-8")
print("fixed env_pos key")
