import pathlib
p=pathlib.Path("scripts/r20_eval_cub.py"); s=p.read_text(encoding="utf-8")
s=s.replace('''    ap.add_argument("--out", default=str(C.EVAL / "r20_cub_test.json"))''','''    ap.add_argument("--test-root", default=str(C.S2B_CACHE / "test"),
                    help="read-only CUB official-test canvas cache (built by S2b)")
    ap.add_argument("--out", default=str(C.EVAL / "r20_cub_test.json"))''')
s=s.replace('''    meta = json.loads((C.CACHE / "test/meta.json").read_text())
    imgs = np.load(C.CACHE / "test/images_u8.npy", mmap_mode="r")''','''    test_root = pathlib.Path(args.test_root)
    meta = json.loads((test_root / "meta.json").read_text(encoding="utf-8"))
    imgs = np.load(test_root / "images_u8.npy", mmap_mode="r")''')
assert "test_root" in s
p.write_text(s,encoding="utf-8")
print("patched cub test root")
