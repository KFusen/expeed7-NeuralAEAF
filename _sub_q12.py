import pathlib

ROOT = pathlib.Path(__file__).resolve().parent
FILES = [
    ROOT / "stage_rel0464_np2k/src/test_z8_probe_host.c",
    ROOT / "stage_rel0464_np2k/src/test_z8_probe_r20.c",
    ROOT / "stage_rel0464_np2k/src/test_z8_probe_af.c",
    ROOT / "stage_rel0464_np2k/r20_clean_partB_el1_stub.c",
]
SUBS = [
    ("20 << 12", "1707"), ("18 << 12", "1536"), ("24 << 12", "2048"),
    ("28 << 12", "2389"), ("10 * 4096", "853"), ("14 * 4096", "1195"),
    ("40 * 4096", "3413"), ("45 * 4096", "3840"), ("24 * 4096", "2048"),
    ("48 * 4096 + 1", "4097"),
]
for p in FILES:
    s = p.read_text(encoding="utf-8")
    o = s
    for a, b in SUBS:
        s = s.replace(a, b)
    if s != o:
        p.write_text(s, encoding="utf-8", newline="")
        print("patched", p)
