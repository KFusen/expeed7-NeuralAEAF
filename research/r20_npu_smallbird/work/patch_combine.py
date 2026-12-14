import pathlib
p=pathlib.Path("scripts/r20_combine.py"); s=p.read_text(encoding="utf-8")
s=s.replace('''    n2 = combine(["val", "large_val"], "valC")
    m = json.loads((C.CACHE / "combine_manifest.json").read_text(encoding="utf-8")) \\
        if False else None
    print(f"[done] trainC={n1} valC={n2}")''','''    n2 = combine(["val", "large_val"], "valC")
    print(f"[done] trainC={n1} valC={n2}")''')
p.write_text(s,encoding="utf-8")

p=pathlib.Path("scripts/r20_train.py"); s=p.read_text(encoding="utf-8")
s=s.replace('''def exact_validate(model, body_path):
    meta = json.loads((C.CACHE / "val/meta.json").read_text(encoding="utf-8"))
    imgs = np.load(C.CACHE / "val/images_u8.npy", mmap_mode="r")''','''def exact_validate(model, body_path, split="val"):
    meta = json.loads((C.CACHE / split / "meta.json").read_text(encoding="utf-8"))
    imgs = np.load(C.CACHE / split / "images_u8.npy", mmap_mode="r")''')
s=s.replace('''    ap.add_argument("--tag", default="r20A")''','''    ap.add_argument("--tag", default="r20A")
    ap.add_argument("--train-split", default="train")
    ap.add_argument("--val-split", default="val")''')
s=s.replace('''    train = R20TrainSet("train")''','''    train = R20TrainSet(args.train_split)''')
s=s.replace('''    val_meta = json.loads((C.CACHE / "val/meta.json").read_text(encoding="utf-8"))
    val_imgs = np.load(C.CACHE / "val/images_u8.npy", mmap_mode="r")''','''    val_meta = json.loads((C.CACHE / args.val_split / "meta.json").read_text(encoding="utf-8"))
    val_imgs = np.load(C.CACHE / args.val_split / "images_u8.npy", mmap_mode="r")''')
s=s.replace('''                vm, body = exact_validate(model, bp)''','''                vm, body = exact_validate(model, bp, args.val_split)''')
p.write_text(s,encoding="utf-8")
print("ok", s.count("args.val_split"))
