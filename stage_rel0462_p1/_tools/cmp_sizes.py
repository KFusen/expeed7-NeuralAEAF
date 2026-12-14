import json
import subprocess
import sys

obj = "/tmp/r19_cc/z8_probe_combined.o"
out = subprocess.check_output(
    ["aarch64-linux-gnu-nm", "--print-size", "--size-sort", "--radix=d", obj],
    text=True)
cur = {}
for line in out.splitlines():
    parts = line.split()
    if len(parts) == 4 and parts[2] in ("T", "t", "R", "r", "D", "d", "B", "b"):
        cur[parts[3]] = int(parts[1])

r16 = json.load(open("build_r16/z8_probe_link.json"))["symbols"]
rows = []
for name, v in cur.items():
    old = 0
    if name in r16 and isinstance(r16[name], dict):
        old = r16[name].get("size", 0)
    rows.append((cur[name] - old, cur[name], old, name))
rows.sort(reverse=True)
print(f"{'delta':>7} {'new':>6} {'old':>6}  name")
for d, n, o, name in rows:
    if abs(d) >= 8:
        print(f"{d:7d} {n:6d} {o:6d}  {name}")
print("total text-ish", sum(cur.values()))
