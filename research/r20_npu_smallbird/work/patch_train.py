import pathlib
p=pathlib.Path("scripts/r20_train.py"); s=p.read_text(encoding="utf-8")
s=s.replace('''    ap.add_argument("--save-every", type=int, default=48)''','''    ap.add_argument("--anchor-mask", default="not_gt",
                    choices=["v2", "not_gt"])
    ap.add_argument("--save-every", type=int, default=48)''')
s=s.replace('''                is_neg=isneg, neg_obj_weight=args.neg_obj_weight,
                neg_obj_margin=args.neg_obj_margin)''','''                is_neg=isneg, neg_obj_weight=args.neg_obj_weight,
                neg_obj_margin=args.neg_obj_margin,
                anchor_mask_mode=args.anchor_mask)''')
assert s.count("anchor_mask")>=2
p.write_text(s,encoding="utf-8")
print("patched train")

