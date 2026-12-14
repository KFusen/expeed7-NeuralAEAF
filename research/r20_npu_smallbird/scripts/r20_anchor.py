#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Cache V2 and S2b head-space anchors for the R20 train/val canvases.

The R20 fine-tune is initialised from pcnnp744_s2b.bin, so the retention anchor
is the *S2b* head output (not V2): that preserves exactly the behaviour the
deployed S2b body has today while the distant-bird loss moves the head.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np

sys.dont_write_bytecode = True
HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
import r20_common as C  # noqa: E402
import r20_exact as X  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--splits", default="train,val")
    args = ap.parse_args()
    t0 = time.perf_counter()
    for split in [s for s in args.splits.split(",") if s.strip()]:
        root = C.CACHE / split
        meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
        imgs = np.load(root / "images_u8.npy", mmap_mode="r")
        n = len(meta) if not args.limit else min(args.limit, len(meta))
        canvases = [np.asarray(imgs[i], np.uint8) for i in range(n)]
        for name, body in (("v2", X.load_body("v2")), ("s2b", X.load_body("s2b"))):
            t = time.perf_counter()
            runner = X.ExactRunner(body, batch=args.batch)
            f, c, _recs = runner.heads(canvases, batch=args.batch)
            np.save(root / f"{name}_fine_f16.npy", f.astype(np.float16))
            np.save(root / f"{name}_coarse_f16.npy", c.astype(np.float16))
            print(f"[{split}] {name}: {f.shape}/{c.shape} in "
                  f"{time.perf_counter()-t:.1f}s sha={C.sha256_bytes(body)[:16]}",
                  flush=True)
        (root / "anchor_manifest.json").write_text(json.dumps({
            "schema": "stage-r20/anchor-v1",
            "n": n,
            "v2_body_sha256": C.V2_BODY_SHA,
            "s2b_body_sha256": C.S2B_BODY_SHA,
            "note": "s2b_* is the retention anchor; v2_* is kept for the 3-way soup diagnostics",
        }, indent=2) + "\n", encoding="utf-8")
    print(f"[done] {time.perf_counter()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
