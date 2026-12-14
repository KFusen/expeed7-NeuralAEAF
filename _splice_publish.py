import pathlib

p = pathlib.Path(r"selftrain/rel_0462_p1/stage_rel0462_p1/src/z8_probe_b2p.c")
t = p.read_text(encoding="utf-8")
start_marker = "/* Anchor-part score + flag==512 evidence for the People probe. */"
end_marker = "/* CPU0 apply."
i = t.index(start_marker)
j = t.index(end_marker)
new = pathlib.Path(r"selftrain/rel_0462_p1/_new_publish.c.txt").read_text(
    encoding="utf-8")
t = t[:i] + new + "\n" + t[j:]
p.write_text(t, encoding="utf-8", newline="\n")
print("publish replaced; removed", j - i, "chars, inserted", len(new))
