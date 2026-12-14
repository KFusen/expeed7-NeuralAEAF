import pathlib
p=pathlib.Path("scripts/r20_report.py"); s=p.read_text(encoding="utf-8")
s=s.replace('''        L.append(f"| `{nm}` | {cv.get('final_path')} | {fnum(cv.get('eye_err_px'), 3)} | "
                 f"{nv.get('final_path')} | {fnum(nv.get('eye_err_px'), 3)} | "
                 f"{fnum(cv.get('best_path_eye_err_px'), 3)} |")''','''        L.append(f"| `{nm}` | {cv.get('final_path') or 'none'} | {fnum(cv.get('eye_err_px'), 3)} | "
                 f"{nv.get('final_path') or 'none'} | {fnum(nv.get('eye_err_px'), 3)} | "
                 f"{fnum(cv.get('best_path_eye_err_px'), 3)} |")''')
p.write_text(s,encoding="utf-8")
print("ok")
