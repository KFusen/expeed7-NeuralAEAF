#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Concatenate R20 caches (small-bird + large-bird) into trainC / valC."""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

sys.dont_write_bytecode = True
HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
import r20_common as C  # noqa: E402


def combine(srcs, dst):
    metas, imgs = [], []
    for s in srcs:
        root = C.CACHE / s
        metas.append(json.loads((root / "meta.json").read_text(encoding="utf-8")))
        imgs.append(np.load(root / "images_u8.npy", mmap_mode="r"))
    out = C.CACHE / dst
    out.mkdir(parents=True, exist_ok=True)
    meta = []
    for m in metas:
        meta.extend(m)
    for i, e in enumerate(meta):
        e["index"] = i
    n = len(meta)
    mem = np.lib.format.open_memmap(out / "images_u8.npy", mode="w+",
                                    dtype=np.uint8,
                                    shape=(n, C.CANVAS_H, C.CANVAS_W, 3))
    k = 0
    for arr in imgs:
        for i in range(arr.shape[0]):
            mem[k] = arr[i]
            k += 1
    mem.flush()
    del mem
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    kept = []
    for name in ("s2b_fine_f16.npy", "s2b_coarse_f16.npy",
                 "v2_fine_f16.npy", "v2_coarse_f16.npy"):
        parts = []
        for s in srcs:
            p = C.CACHE / s / name
            if not p.is_file():
                parts = None
                break
            parts.append(np.load(p, mmap_mode="r"))
        if parts:
            arr = np.concatenate([np.asarray(p) for p in parts], 0)
            np.save(out / name, arr)
            kept.append({"name": name, "shape": list(arr.shape)})
    hist = {}
    for e in meta:
        hist[e["kind"]] = hist.get(e["kind"], 0) + 1
    (out / "combine_manifest.json").write_text(json.dumps({
        "schema": "stage-r20/combine-v1", "sources": srcs, "n": n,
        "kind_counts": hist, "arrays": kept}, indent=2) + "\n", encoding="utf-8")
    print(f"[{dst}] n={n} kinds={hist} arrays={[x['name'] for x in kept]}")
    return n


def main():
    n1 = combine(["train", "large_train"], "trainC")
    n2 = combine(["val", "large_val"], "valC")
    print(f"[done] trainC={n1} valC={n2}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
