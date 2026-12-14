import pathlib
p = pathlib.Path("stage_rel0464_np2k/verify_r20_clean_fw.py")
t = p.read_text(encoding="utf-8")
old1 = "u32(base_pkg.eg, 0xEB2A04) == 0x52800689"
new1 = "u32(base_pkg.eg, 0xEB2A04) == 0x52800649"
old2 = '"checks=1226 failures=0 PASS"'
new2 = '"checks=1243 failures=0 PASS"'
old3 = '''    # "04.52" -> "04.64" changes only the tens digit; the units '2' and the
    # `mov w9,#0x32` display word are already identical in the base.
    check("public_version_only_exact_bytes_changed",
          [i for i in range(12)
           if eg[PUB_VER_OFF + i] != base_pkg.eg[PUB_VER_OFF + i]] == [5])'''
new3 = '''    # "04.52" -> "04.64" changes the tens digit (byte 5) and the units digit
    # (byte 8, the `mov w9,#0x32` -> `mov w9,#0x33` display word).  No other
    # public-version byte may move.
    check("public_version_only_exact_bytes_changed",
          [i for i in range(12)
           if eg[PUB_VER_OFF + i] != base_pkg.eg[PUB_VER_OFF + i]] == [5, 8])'''
for o, n in ((old1, new1), (old2, new2), (old3, new3)):
    if o not in t:
        raise SystemExit("missing: " + o[:60])
    t = t.replace(o, n)
p.write_text(t, encoding="utf-8", newline="")
print("ok")
