import pathlib, re
# eval scripts: point default s2b body at the shipped S2b artifact
for f in ("r20_eval_645.py","r20_eval_cub.py","r20_eval_parrot.py"):
    p=pathlib.Path("scripts")/f; s=p.read_text(encoding="utf-8")
    s=s.replace('default=str(C.CKPT / "s2b_best.bin")','default=str(C.S2B_BIN)')
    s=s.replace('default=str(C.EVAL / "s2b_bench_645.json")','default=str(C.EVAL / "r20_bench_645.json")')
    s=s.replace('default=str(C.EVAL / "s2b_cub_test.json")','default=str(C.EVAL / "r20_cub_test.json")')
    s=s.replace('default=str(C.EVAL / "s2b_parrot.json")','default=str(C.EVAL / "r20_parrot.json")')
    s=s.replace('Stage S2b','Stage R20')
    p.write_text(s,encoding="utf-8")
# verify: default output + body choice text
p=pathlib.Path("scripts/r20_verify.py"); s=p.read_text(encoding="utf-8")
s=s.replace('default=str(HERE / "eval/s2b_verify.json")','default=str(HERE / "eval/r20_verify.json")')
s=s.replace('Stage S2b','Stage R20')
p.write_text(s,encoding="utf-8")
# layout: fix PROJ
p=pathlib.Path("scripts/r20_layout.py"); s=p.read_text(encoding="utf-8")
s=s.replace("PROJ = HERE.parents[2]","PROJ = HERE.parents[1]")
s=s.replace('Stage S2b','Stage R20')
p.write_text(s,encoding="utf-8")
print("ok")
