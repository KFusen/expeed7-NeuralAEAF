#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Visual GT-alignment preview for the R20 distant-small-bird builder."""
from __future__ import annotations

import pathlib
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.dont_write_bytecode = True
HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
import r20_common as C  # noqa: E402
import r20_data as D  # noqa: E402


def draw(canvas, objs, title):
    im = Image.fromarray(canvas, "RGB").resize((C.CANVAS_W * 2, C.CANVAS_H * 2),
                                               Image.Resampling.NEAREST)
    d = ImageDraw.Draw(im)
    for o in objs:
        b = [v * 2 for v in o["box"]]
        col = {4: (0, 255, 60), 1: (255, 170, 0), 3: (255, 0, 220)}[o["cls"]]
        d.rectangle(b, outline=col, width=1)
    font = ImageFont.truetype(r"C:\Windows\Fonts\segoeui.ttf", 12)
    d.rectangle([0, 0, 300, 15], fill=(0, 0, 0))
    d.text((2, 1), title, fill=(240, 240, 240), font=font)
    return im


def main():
    rows = C.read_jsonl(C.BIRD_HEAD_ROOT / "bird_head_train.jsonl")
    neg, _ = D._coco_index()
    rng = np.random.default_rng(5)
    fly = [r for r in rows if any(t in r["class_name"].lower() for t in D.FLIGHT_TAGS)]
    picks = []
    for mode in ("distant_perch", "distant_flight", "flock", "distant_branch",
                 "distant_shrink", "clean", "lowlight", "blur", "backlit"):
        for j in range(2):
            row = fly[j] if mode in ("distant_flight", "flock") else rows[(j * 37 + 11) % len(rows)]
            bg = neg[int(rng.integers(0, len(neg)))][1]
            if mode == "clean":
                got = D.compose_clean(row, 1)
            else:
                got = D.compose_distant(row, 100 + j, mode, bg, np.random.default_rng(100 + j))
            if got is None:
                continue
            native, objs = got
            canvas = D._student_from_native(native)
            picks.append(draw(canvas, D._scale_labels(objs), f"{mode} #{j}"))
    for j in range(2):
        bg = neg[int(rng.integers(0, len(neg)))][1]
        im, _ = D.make_negative(bg, 300 + j, np.random.default_rng(300 + j))
        picks.append(draw(D._student_from_native(im), [], f"negative #{j}"))
    cols = 6
    rows_n = (len(picks) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * C.CANVAS_W * 2, rows_n * C.CANVAS_H * 2), (24, 24, 24))
    for i, im in enumerate(picks):
        sheet.paste(im, ((i % cols) * C.CANVAS_W * 2, (i // cols) * C.CANVAS_H * 2))
    p = HERE / "work/preview_dataset.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(p)
    print(p, sheet.size, "panels", len(picks))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
