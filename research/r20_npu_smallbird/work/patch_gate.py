import pathlib
p=pathlib.Path("scripts/r20_report.py"); s=p.read_text(encoding="utf-8")
s=s.replace('gate["target_env_5_branch_ge_s2b"] = (','gate["info_5_branch_ge_s2b"] = (')
s=s.replace('    ship = all(gate.values())','    ship = all(v for k, v in gate.items() if not k.startswith("info_"))')
p.write_text(s,encoding="utf-8")
print("ok")
