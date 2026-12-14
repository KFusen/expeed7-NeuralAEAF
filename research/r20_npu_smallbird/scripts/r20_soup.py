#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Stage R20 weight soups over pcnnp_744 bodies (2-way and 3-way).

Every output is repacked into the exact 1,543,726-byte V2 layout from the
already-quantised f16 bodies/checkpoints that were actually evaluated, so any
row in the report is reproducible from published files alone.

2-way:  w(a)   = (1-a) * left + a * right
3-way:  w(a,b) = (1-a-b) * v2 + a * s2b + b * r20
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

sys.dont_write_bytecode = True
HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
import r20_common as C  # noqa: E402
import r20_exact as X  # noqa: E402


def load_wb(spec: str):
    p = pathlib.Path(spec)
    if spec in ("v2", "stock", "s2b"):
        body = X.load_body(spec)
        w, b, _ = C.unpack_weights(body)
        return w, b, body, f"{spec}:{C.sha256_bytes(body)[:16]}"
    if not p.is_file() and (C.CKPT / p.name).is_file():
        p = C.CKPT / p.name
    if not p.is_file():
        raise SystemExit(f"missing body/checkpoint: {spec}")
    if p.suffix == ".pt":
        import torch
        st = torch.load(p, map_location="cpu", weights_only=True)
        return (st["weight"].float().numpy(), st["bias"].float().numpy(),
                None, f"{p.name}:{C.sha256_file(p)[:16]}")
    body = p.read_bytes()
    if len(body) != C.BODY_LEN:
        body, _ = C.load_container_body(p)
    w, b, _ = C.unpack_weights(body)
    return w, b, body, f"{p.name}:{C.sha256_bytes(body)[:16]}"


def save(tag, suffix, w, b, template, meta, out_dir):
    body = C.repack_weights(w, b, template)
    if len(body) != C.BODY_LEN:
        raise SystemExit(f"{tag}: {len(body)} bytes")
    name = f"{tag}_{suffix}.bin"
    path = out_dir / name
    path.write_bytes(body)
    row = {"tag": tag, "suffix": suffix, "path": str(path), "bytes": len(body),
           "sha256": C.sha256_bytes(body), **meta}
    print(f"[soup] {name} {len(body)}B sha={row['sha256'][:16]} "
          f"meta={json.dumps(meta)}", flush=True)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["2way", "3way", "multi"], default="2way")
    ap.add_argument("--left", default="s2b")
    ap.add_argument("--right", default="")
    ap.add_argument("--alphas", default="0.10,0.150,0.20,0.25,0.30,0.40,0.50")
    ap.add_argument("--r20", default="")
    ap.add_argument("--coefs", default="0.12,0.10;0.20,0.10;0.12,0.20;0.20,0.20;0.25,0.15",
                    help="3-way a,b pairs: a=s2b weight, b=r20 weight, rest v2; "
                         "multi: semicolon list of a,b direction weights")
    ap.add_argument("--dir-a", default="", help="multi: first direction body/checkpoint")
    ap.add_argument("--dir-b", default="", help="multi: second direction body/checkpoint")
    ap.add_argument("--tag", default="soup")
    ap.add_argument("--out-dir", default=str(C.CKPT))
    args = ap.parse_args()
    template = X.load_body("v2")
    tsha = C.sha256_bytes(template)
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    if args.mode == "2way":
        wl, bl, body_l, idl = load_wb(args.left)
        wr, br, _, idr = load_wb(args.right)
        if wl.shape != wr.shape or bl.shape != br.shape:
            raise SystemExit("shape mismatch")
        print(f"[soup] 2-way left={idl} right={idr} template={tsha[:16]}")
        for a in [float(x) for x in args.alphas.split(",") if x.strip()]:
            w = (1.0 - a) * wl + a * wr
            b = (1.0 - a) * bl + a * br
            rows.append(save(args.tag, f"a{int(round(a * 1000)):04d}", w, b,
                             template, {"alpha": a, "left": idl, "right": idr},
                             out_dir))
        desc = {"left": idl, "right": idr}
    elif args.mode == "multi":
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
        wv, bv, _, idv = load_wb("v2")
        ws, bs, _, ids = load_wb("s2b")
        wr, br, _, idr = load_wb(args.r20)
        print(f"[soup] 3-way v2={idv} s2b={ids} r20={idr} template={tsha[:16]}")
        for spec in [x for x in args.coefs.split(";") if x.strip()]:
            a, b = [float(v) for v in spec.split(",")]
            if a + b > 1.0:
                raise SystemExit(f"bad coefs {spec}")
            c = 1.0 - a - b
            w = c * wv + a * ws + b * wr
            bb = c * bv + a * bs + b * br
            rows.append(save(args.tag, f"a{int(round(a*1000)):04d}_b{int(round(b*1000)):04d}",
                             w, bb, template, {"a_s2b": a, "b_r20": b, "c_v2": c,
                                               "v2": idv, "s2b": ids, "r20": idr},
                             out_dir))
        desc = {"v2": idv, "s2b": ids, "r20": idr}
        # also the plain 2-way s2b + b*(r20-s2b) for the same b values
        for spec in [x for x in args.coefs.split(";") if x.strip()]:
            a, b = [float(v) for v in spec.split(",")]
            w = (1.0 - b) * ws + b * wr
            bb = (1.0 - b) * bs + b * br
            rows.append(save(args.tag + "2", f"b{int(round(b*1000)):04d}", w, bb,
                             template, {"a_s2b": 1.0 - b, "b_r20": b,
                                        "left": ids, "right": idr}, out_dir))
    C.write_json(out_dir / f"{args.tag}_meta.json",
                 {"schema": "stage-r20/soup-v1", "mode": args.mode,
                  "template_sha256": tsha, "inputs": desc, "rows": rows})
    print(f"[saved] {out_dir / (args.tag + '_meta.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
