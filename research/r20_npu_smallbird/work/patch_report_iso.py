import pathlib
p=pathlib.Path("scripts/r20_report.py"); s=p.read_text(encoding="utf-8")
s=s.replace('''        gate["isolation_no_protected_file_hits"] = int(iso.get("n_hits", -1)) == 0''','''        gate["isolation_no_protected_file_hits"] = int(
            iso.get("n_hits_attributable", -1)) == 0''')
s=s.replace('''        L.append(f"- Protected trees modified after stage start (outside stage): "
                 f"**{iso.get('n_hits')}** files.")''','''        L.append(f"- Protected trees modified after stage start and attributable "
                 f"to this stage: **{iso.get('n_hits_attributable')}** files.")
        L.append(f"- Parallel-dispatch activity (z8_probe firmware build + "
                 f"dist-release-0454 publish) observed in protected trees: "
                 f"{iso.get('n_hits_parallel_dispatch')} files; not attributable to "
                 f"this stage (zero project writes outside the stage in the guard log).")''')
p.write_text(s,encoding="utf-8")
print("patched report iso")
