import pathlib

root = pathlib.Path(r"selftrain/rel_0460_p1")
pairs = [
    ("build_rel0459_p1", "build_rel0460_p1"),
    ("stage_rel0459_p1", "stage_rel0460_p1"),
    ("dist-probe-0459-p1", "dist-probe-0460-p1"),
    ("Z_8_0459.bin", "Z_8_0460.bin"),
    ("04.59.00", "04.60.00"),
    ("eg2070_045900.bi", "eg2070_046000.bi"),
    ("eg2070_0459r1.bi", "eg2070_0460r1.bi"),
    ("C 4.59", "C 4.60"),
    ("04.59", "04.60"),
    ("REL0459_P1", "REL0460_P1"),
    ("z8-probe-0459-p1", "z8-probe-0460-p1"),
    ("rel0459", "rel0460"),
    ("REL0459", "REL0460"),
    ("0459", "0460"),
    ("0x52800729", "0x52800609"),
    ("mov w9,#0x39", "mov w9,#0x30"),
    ("mov w9, #0x39", "mov w9, #0x30"),
    ("0x352E3430u", "0x362E3430u"),
    ("0x30302E39u", "0x30302E30u"),
]
changed = []
for p in sorted(root.rglob("*")):
    if p.name == "_rename460.py":
        continue
    if p.suffix.lower() not in (".py", ".sh", ".c", ".h", ".s", ".md", ".json", ".txt"):
        continue
    try:
        t = p.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        continue
    o = t
    for a, b in pairs:
        t = t.replace(a, b)
    if t != o:
        p.write_text(t, encoding="utf-8", newline="\n")
        changed.append(str(p.relative_to(root)))
print("\n".join(changed))
print("files:", len(changed))
