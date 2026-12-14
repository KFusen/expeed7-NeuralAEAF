import pathlib
p=pathlib.Path("scripts/r20_report.py"); s=p.read_text(encoding="utf-8")
s=s.replace('''        L.append(f"- The same direction buys {s7.get('pos_avg')} on 7_small_gull "
                 f"({s7.get('eye')} eye / {s7.get('body')} body) and "
                 f"{f9.get('pos_avg')} on 9_ferry_scene. The three target scenes "''','''        L.append(f"- The same direction reaches {s7.get('pos_avg')} on "
                 f"7_small_gull ({s7.get('eye')} eye / {s7.get('body')} body) and "
                 f"{f9.get('pos_avg')} on 9_ferry_scene. The three target scenes "''')
s=s.replace('''        L.append(f"- 5_branch_gull (occluded) also regresses {b5.get('pos_avg')} "
                 f"(body {b5.get('body')}→{b5.get('miss')} miss): the small-bird "
                 f"objectness shift costs 4 kept body boxes on this environment.")''','''        L.append(f"- 5_branch_gull (occluded) also regresses to {b5.get('pos_avg')} "
                 f"(body {b5.get('body')} kept, {b5.get('miss')} miss vs S2b's "
                 f"{_pe('s2b', '5_branch_gull').get('body')}/"
                 f"{_pe('s2b', '5_branch_gull').get('miss')}): the small-bird "
                 f"objectness shift costs 4 kept body boxes on this environment.")''')
s=s.replace('''        L.append(f"| body sha matches file | {verify.get('sha_matches_path_bytes')} |")''','''        L.append(f"| body sha matches file | {verify.get('sha_matches_path_bytes')} |")
        L.append(f"| S2b-identical bytes outside weight spans | "
                 f"{lay.get('vs_s2b_byte_differences_outside_weight_spans')} |")''')
p.write_text(s,encoding="utf-8")
print("ok")
