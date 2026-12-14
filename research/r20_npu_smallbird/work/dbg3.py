import pathlib
p=pathlib.Path("scripts/r20_report.py"); s=p.read_text(encoding="utf-8")
s=s.replace('''    gate["lowlight_within_2pt"] = (''','''    print("DBG prim", primary, "low", env_pos(prim, "2_lowlight_gull"), "blur", env_pos(prim, "4_blur_gull"), "s2blow", S2B_PER_ENV_CAS["2_lowlight_gull"])
    gate["lowlight_within_2pt"] = (''')
p.write_text(s,encoding="utf-8")
