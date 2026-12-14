import pathlib

p = pathlib.Path(r"selftrain/rel_0464_np2k/stage_rel0464_np2k/src/test_z8_probe_host.c")
lines = p.read_text(encoding="utf-8").splitlines(keepends=True)
new = pathlib.Path(r"selftrain/rel_0464_np2k/_new_host_people_eye.c.txt").read_text(
    encoding="utf-8")
start = None
end = None
for i, ln in enumerate(lines):
    if ln.startswith("static void test_rel0464_people_eye(void)"):
        start = i
    if start is not None and ln.startswith("}"):
        end = i
        break
assert start is not None and end is not None, (start, end)
print("replacing lines", start + 1, "..", end + 1)
lines[start:end + 1] = [new]
p.write_text("".join(lines), encoding="utf-8", newline="\n")
