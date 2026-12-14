import pathlib

root = pathlib.Path(__file__).resolve().parent
stub = root / "stage_rel0457_r1" / "r20_clean_partB_el1_stub.c"
block = (root / "_rev_partb_block.c").read_text()
text = stub.read_text()
start = text.index("#define REV_GLOBAL")
end = text.index("struct hook6_args {")
new = text[:start] + block + text[end:]
stub.write_text(new)
print("replaced", len(text), "->", len(new))
