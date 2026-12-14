import json
import sys

d = json.load(open(sys.argv[1]))
syms = d.get("symbols", {})
rows = []
for name, v in syms.items():
    if isinstance(v, dict):
        rows.append((v.get("size", 0), v.get("addr", ""), name))
    else:
        rows.append((0, "", name))
rows.sort(reverse=True)
for size, addr, name in rows[:80]:
    print(f"{size:7d}  {addr:>12}  {name}")
