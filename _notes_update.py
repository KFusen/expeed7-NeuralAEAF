import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parent
pack = ROOT / "stage_rel0464_np2k" / "pack_r20_clean.py"
tpl = (ROOT / "_notes_template.txt").read_text(encoding="utf-8")
src = pack.read_text(encoding="utf-8")
pat = re.compile(r'    notes = f"""\n.*?\n"""\n', re.S)
new = '    notes = f"""\n' + tpl + '"""\n'
out, n = pat.subn(new, src)
assert n == 1, f"matched {n}"
pack.write_text(out, encoding="utf-8", newline="")
print("notes block replaced")
