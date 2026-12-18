#!/usr/bin/env python3
"""
eval_bird_v2_qdata.py -- silicon INT16 A/B evaluation of bird 0x20 v1 vs v2 qdata.

Smoke:  python eval_bird_v2_qdata.py --smoke --steps 2
Full:   python eval_bird_v2_qdata.py
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("TORCH_HOME", os.path.join(os.environ.get("Z8_TRAIN_ROOT", "."), "cache", "torch"))
sys.dont_write_bytecode = True

import argparse                                                  # noqa: E402
import json                                                      # noqa: E402
import math                                                      # noqa: E402
from pathlib import Path                                         # noqa: E402
from typing import Any, Dict, List, Optional, Sequence           # noqa: E402

import numpy as np                                               # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as C                                              # noqa: E402
from train_bird_skeleton_v2 import (                             # noqa: E402
    NABIRDS_DIR, N_KP, VARIANT, BirdEvalDataset, BirdValDataset, bird_negative_splits,
    load_coco_bird_index, load_nabirds, nabirds_eval_split,
)
from train_people_skeleton_v2 import NegImageDataset, _even_subset  # noqa: E402

FP_THRS = (0.25, 0.30, 0.35)


def _run(raw: bytes, dataset, batch_size: int, conf: float, acc: Dict[str, int]):
    """Yield ``(batch, detections_per_image)`` from the INT16 simulator."""
    spec = C.p2q.VARIANTS[VARIANT]
    for batch in C.make_loader(dataset, batch_size=batch_size, shuffle=False):
        q = C.p2q.run_qdata_int16(raw, batch["image"])
        acc["wraps"] += int(q["wraps"])
        h1 = q["head1_logits"].cpu().numpy()
        h2 = q["head2_logits"].cpu().numpy()
        yield batch, [C.decode_skeleton_boxes(h1[b], h2[b], spec, conf_thr=conf)
                      for b in range(len(h1))]


def eval_cub(raw: bytes, ds, batch_size: int, conf: float, acc) -> Dict[str, Any]:
    hits, seen = np.zeros(N_KP), np.zeros(N_KP)
    eye_hits = eye_total = body_hits = body_total = 0
    errs: List[float] = []
    ious: List[float] = []
    for batch, dets_b in _run(raw, ds, batch_size, conf, acc):
        kps, vis, bb = (batch[k].numpy() for k in ("kps", "vis", "body_box"))
        for b, dets in enumerate(dets_b):
            for j in range(N_KP):
                if vis[b, j] > 0.5:
                    seen[j] += 1
                    if any(math.hypot(d[1] - kps[b, j, 0], d[2] - kps[b, j, 1]) < 15.0
                           for d in dets[j][:2]):
                        hits[j] += 1
            eyes = [kps[b, j] for j in (0, 1) if vis[b, j] > 0.5]
            if eyes:
                eye_total += 1
                top = sorted(dets[0] + dets[1], reverse=True)[:1]
                if top:
                    err = min(math.hypot(top[0][1] - e[0], top[0][2] - e[1]) for e in eyes)
                    if err < 15.0:
                        eye_hits += 1
                        errs.append(float(err))
            x, y, w, h = (float(v) for v in bb[b])
            if w > 4 and h > 4:
                body_total += 1
                gt = (x + w * 0.5, y + h * 0.5, w, h)
                iou = max((C.box_iou_cxcywh(d[1:], gt) for d in dets[7][:2]), default=0.0)
                ious.append(iou)
                body_hits += int(iou >= 0.5)
    return {
        "n": len(ds),
        "eye_recall_15px": round(eye_hits / max(eye_total, 1), 4),
        "eye_med_px": round(float(np.median(errs)) if errs else 999.0, 2),
        "body_recall_iou50": round(body_hits / max(body_total, 1), 4),
        "body_mean_iou": round(float(np.mean(ious)) if ious else 0.0, 4),
        "kp_recall_15px": round(float(hits.sum() / max(seen.sum(), 1)), 4),
        "per_kp": {C.BIRD_CLASSES[j]: round(float(hits[j] / max(seen[j], 1)), 4)
                   for j in range(N_KP)},
    }


def eval_wild(raw: bytes, records: Sequence[Dict[str, Any]], batch_size: int,
              conf: float, acc) -> Dict[str, Any]:
    ds = NegImageDataset([Path(r["path"]) for r in records])
    ious: List[float] = []
    kp_inside = 0
    cursor = 0
    for _, dets_b in _run(raw, ds, batch_size, conf, acc):
        for dets in dets_b:
            rec = records[cursor]
            cursor += 1
            sx, sy = 384.0 / rec["width"], 256.0 / rec["height"]
            gts = [(x * sx, y * sy, w * sx, h * sy) for x, y, w, h in rec["boxes"]]
            pairs = sorted(((C.box_iou_cxcywh(d[1:], (x + w / 2, y + h / 2, w, h)), i, k)
                            for i, (x, y, w, h) in enumerate(gts)
                            for k, d in enumerate(dets[7])), reverse=True)
            matched: Dict[int, float] = {}
            used = set()
            for iou, i, k in pairs:               # one detection per GT bird
                if i not in matched and k not in used:
                    matched[i] = iou
                    used.add(k)
            for i, (x, y, w, h) in enumerate(gts):
                ious.append(matched.get(i, 0.0))
                kp_inside += int(any(x <= d[1] <= x + w and y <= d[2] <= y + h
                                     for j in range(N_KP) for d in dets[j]))
    n = max(len(ious), 1)
    return {
        "n_images": len(records), "n_birds": len(ious),
        "wild_body_recall_iou50": round(sum(i >= 0.5 for i in ious) / n, 4),
        "wild_body_mean_iou": round(float(np.mean(ious)) if ious else 0.0, 4),
        "wild_any_kp_in_body_rate": round(kp_inside / n, 4),
    }


def eval_negatives(raw: bytes, paths: Sequence[Path], batch_size: int, acc) -> Dict[str, Any]:
    cnt = {t: [0, 0, 0, 0] for t in FP_THRS}          # any, eye, body, boxes
    n = 0
    for _, dets_b in _run(raw, NegImageDataset(paths), batch_size, min(FP_THRS), acc):
        for dets in dets_b:
            n += 1
            for t in FP_THRS:
                f = {c: [d for d in v if d[0] >= t] for c, v in dets.items()}
                nb = sum(len(v) for v in f.values())
                cnt[t][0] += int(nb > 0)
                cnt[t][1] += int(bool(f[0] or f[1]))
                cnt[t][2] += int(bool(f[7]))
                cnt[t][3] += nb
    d = max(n, 1)
    rep: Dict[str, Any] = {"n": n}
    for t in FP_THRS:
        a, e, b, boxes = cnt[t]
        rep[f"thr_{t:.2f}"] = {"any_fp_rate": round(a / d, 4), "eye_fp_rate": round(e / d, 4),
                               "body_fp_rate": round(b / d, 4), "boxes_per_img": round(boxes / d, 4)}
    return rep


def _flatten(d: Dict[str, Any], prefix: str = "") -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flatten(v, f"{prefix}{k}."))
        elif isinstance(v, (int, float)):
            out[f"{prefix}{k}"] = v
    return out


def markdown_table(r1: Dict[str, Any], r2: Dict[str, Any]) -> str:
    a, b = _flatten(r1), _flatten(r2)
    lines = ["| metric | v1 | v2 | delta |", "|---|---:|---:|---:|"]
    lines += [f"| {k} | {a[k]:g} | {b[k]:g} | {b[k] - a[k]:+.4g} |" for k in a if k in b]
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--v1", default=None)
    ap.add_argument("--v2", default=None)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--conf-thr", type=float, default=0.25)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args(argv)

    smoke = args.smoke
    bs = 2 if smoke else args.batch_size
    limit = args.steps * bs if smoke else None
    v1 = Path(args.v1) if args.v1 else C.EXPORT_DIR / "bird_skeleton_0x20.bin"
    v2 = Path(args.v2) if args.v2 else (
        (C.SMOKE_EXPORT_DIR if smoke else C.EXPORT_DIR) / "bird_skeleton_0x20_v2.bin")
    if smoke and not v1.is_file():
        print(f"[warn] {v1} missing; smoke compares v2 against itself", flush=True)
        v1 = v2
    for p in (v1, v2):
        if not p.is_file():
            ap.error(f"qdata not found: {p}")
    json_out = Path(args.json_out) if args.json_out else (
        (C.SMOKE_EXPORT_DIR if smoke else C.EXPORT_DIR) / "bird_0x20_v1_vs_v2_silicon_eval.json")

    cub = BirdValDataset(max_samples=limit or 500)
    nab = load_nabirds()
    if nab is None and not smoke:
        ap.error(f"NABirds not found under {NABIRDS_DIR}")
    # odd half of the NABirds test split: unused by training-time model selection
    nab_ds = (BirdEvalDataset(nabirds_eval_split(nab[1], limit or 500, final=True))
              if nab is not None else None)
    neg_coco, wild = load_coco_bird_index("val")
    wild = _even_subset(wild, limit or 200)
    _, _, neg_bird = bird_negative_splits()                  # disjoint from v2 train/selection
    neg_bird = neg_bird[:limit or 200]
    neg_coco = _even_subset(neg_coco[1::2], limit or 300)    # odd half: unused by selection

    results: Dict[str, Dict[str, Any]] = {}
    for name, path in (("v1", v1), ("v2", v2)):
        raw = path.read_bytes()
        acc = {"wraps": 0}
        res: Dict[str, Any] = {
            "cub_test": eval_cub(raw, cub, bs, args.conf_thr, acc),
            "coco_wild": eval_wild(raw, wild, bs, args.conf_thr, acc),
            "neg_bird": eval_negatives(raw, neg_bird, bs, acc),
            "neg_coco": eval_negatives(raw, neg_coco, bs, acc),
        }
        if nab_ds is not None:
            res["nabirds_test"] = eval_cub(raw, nab_ds, bs, args.conf_thr, acc)
        res["wraps"] = acc["wraps"]
        results[name] = res
        print(f"[{name}] {path}\n{json.dumps(res, indent=2)}", flush=True)

    table = markdown_table(results["v1"], results["v2"])
    print("\n" + table, flush=True)
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps({"v1_qdata": str(v1), "v2_qdata": str(v2), **results,
                                    "compare_markdown": table}, indent=2), encoding="utf-8")
    json_out.with_suffix(".md").write_text(table + "\n", encoding="utf-8")
    bad = [k for k, r in results.items() if r["wraps"] != 0]
    if bad:
        print(f"[FAIL] non-zero INT16 wraps in {bad}", file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
