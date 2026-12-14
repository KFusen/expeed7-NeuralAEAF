"""Dump a VA range to a text file with raw instruction bytes."""
import sys
from z import dis_list

va = int(sys.argv[1], 16)
n = int(sys.argv[2], 16)
out = sys.argv[3]
lines = []
for a, b, m, o in dis_list(va, n):
    lines.append(f"VA 0x{a:X}: {b:8s}  {m:8s} {o}")
open(out, "w").write("\n".join(lines) + "\n")
print(f"{len(lines)} instructions -> {out}")
