import pathlib
p=pathlib.Path("scripts/r20_soup.py"); s=p.read_text(encoding="utf-8")
s=s.replace('''    ap.add_argument("--mode", choices=["2way", "3way"], default="2way")''','''    ap.add_argument("--mode", choices=["2way", "3way", "multi"], default="2way")''')
s=s.replace('''    ap.add_argument("--coefs", default="0.12,0.10;0.20,0.10;0.12,0.20;0.20,0.20;0.25,0.15",
                    help="3-way a,b pairs: a=s2b weight, b=r20 weight, rest v2")''','''    ap.add_argument("--coefs", default="0.12,0.10;0.20,0.10;0.12,0.20;0.20,0.20;0.25,0.15",
                    help="3-way a,b pairs: a=s2b weight, b=r20 weight, rest v2; "
                         "multi: semicolon list of a,b direction weights")
    ap.add_argument("--dir-a", default="", help="multi: first direction body/checkpoint")
    ap.add_argument("--dir-b", default="", help="multi: second direction body/checkpoint")''')
old='''    else:
        wv, bv, _, idv = load_wb("v2")'''
new='''    elif args.mode == "multi":
        wb, bb, _, idb = load_wb(args.left)
        wa, ba, _, ida = load_wb(args.dir_a)
        wc, bc, _, idc = load_wb(args.dir_b)
        da_w, da_b = wa - wb, ba - bb
        dc_w, dc_b = wc - wb, bc - bb
        print(f"[soup] multi base={idb} dirA={ida} dirB={idc} template={tsha[:16]}")
        for spec in [x for x in args.coefs.split(";") if x.strip()]:
            a, b = [float(v) for v in spec.split(",")]
            w = wb + a * da_w + b * dc_w
            bbias = bb + a * da_b + b * dc_b
            rows.append(save(args.tag, f"a{int(round(a*1000)):04d}_b{int(round(b*1000)):04d}",
                             w, bbias, template,
                             {"a": a, "b": b, "base": idb, "dirA": ida, "dirB": idc},
                             out_dir))
        desc = {"base": idb, "dirA": ida, "dirB": idc}
    else:
        wv, bv, _, idv = load_wb("v2")'''
assert old in s
s=s.replace(old,new,1)
p.write_text(s,encoding="utf-8")
print("patched soup multi")
