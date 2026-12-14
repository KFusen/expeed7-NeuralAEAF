import re, pathlib
p=pathlib.Path("scripts/r20_data.py"); s=p.read_text(encoding="utf-8")
s=s.replace("""            canvas, objs = _paste_patch(canvas, patch, crop_box, p, (px, py),
                                        alpha_frac=0.10, flip=bool(rng.integers(0, 2)),
                                        angle=ang)""","""            msk = "ellipse" if rng.random() < 0.70 else "rect"
            canvas, objs = _paste_patch(canvas, patch, crop_box, p, (px, py),
                                        alpha_frac=0.10, flip=bool(rng.integers(0, 2)),
                                        angle=ang, mask=msk)""")
s=s.replace("""        canvas, objs = _paste_patch(canvas, patch, crop_box, p, (px, py),
                                    alpha_frac=0.12, flip=flip, angle=ang)""","""        if mode in ("lowlight", "blur", "backlit"):
            msk = "rect"
        else:
            msk = "ellipse" if rng.random() < 0.70 else "rect"
        canvas, objs = _paste_patch(canvas, patch, crop_box, p, (px, py),
                                    alpha_frac=0.12, flip=flip, angle=ang, mask=msk)""")
p.write_text(s,encoding="utf-8")
print("patched", s.count('mask=msk'))
