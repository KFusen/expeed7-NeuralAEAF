#!/usr/bin/env python3
"""
eval_people_v2_qdata.py -- real NeuPro-S INT16 silicon evaluator for People 0x1F qdata.

Reports (via ``C.p2q.run_qdata_int16``):
* wraps (must be 0 for PASS)
* COCO-val2017 people: eye / head / keypoint recall, per-kp
* back-view subset (vis_eyes == 0), profile-view subset (vis_eyes == 1)
* COCO-val2017 strictly non-person images + held-out CUB-BG trees: FP rates at
  conf 0.25 / 0.30 / 0.35
* optional bark-stress (same deterministic 50-sample seed=2026 protocol as
  eval_skeleton_qdata.py)

Examples:
    python eval_people_v2_qdata.py --qdata exports/people_skeleton_0x1f_v2.bin --bark-stress
    python eval_people_v2_qdata.py --compare exports/people_skeleton_0x1f.bin exports/people_skeleton_0x1f_v2.bin
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as C                            # noqa: E402
from yuv420_augment import (                   # noqa: E402
    bark_strip_occlusion,
    to_np2k_input,
)
from train_people_skeleton_v2 import (         # noqa: E402
    COCOPeopleV2Dataset,
    NegImageDataset,
    _even_subset,
)

FP_THRS = (0.25, 0.30, 0.35)
Dets = Dict[int, list]


def _filter(dets: Dets, thr: float) -> Dets:
    return {c: [d for d in lst if d[0] >= thr] for c, lst in dets.items()}


def _run(raw: bytes, loader, spec, acc: Dict[str, Any], base_thr: float):
    """Yield ``(batch, [dets per image])`` and accumulate wraps."""
    for batch in loader:
        q = C.p2q.run_qdata_int16(raw, batch["image"])
        acc["wraps"] += int(q["wraps"])
        for k, v in q["layer_wraps"].items():
            acc["layer_wraps"][k] = acc["layer_wraps"].get(k, 0) + int(v)
        h1 = q["head1_logits"].cpu().numpy()
        h2 = q["head2_logits"].cpu().numpy()
        dets = [C.decode_skeleton_boxes(h1[b], h2[b], spec, conf_thr=base_thr)
                for b in range(len(h1))]
        yield batch, dets


def _eye_eval(dets: Dets, kps: np.ndarray, vis: np.ndarray):
    """Returns ``(hit, err)``; ``hit is None`` if no visible GT eye."""
    vis_eyes = [(float(kps[j, 0]), float(kps[j, 1])) for j in (0, 1) if vis[j] > 0.5]
    if not vis_eyes:
        return None, None
    eye_dets = sorted(dets[0] + dets[1], key=lambda x: x[0], reverse=True)
    if not eye_dets:
        return False, None
    err = min(math.hypot(d[1] - ex, d[2] - ey) for d in eye_dets[:2] for ex, ey in vis_eyes)
    return err < 15.0, err


def _head_iou(dets: Dets, hb: np.ndarray) -> Optional[float]:
    hx, hy, hw, hh = [float(v) for v in hb]
    if not (hw > 4.0 and hh > 4.0):
        return None
    gt = (hx + hw * 0.5, hy + hh * 0.5, hw, hh)
    return max((C.box_iou_cxcywh(d[1:], gt) for d in dets[9][:3]), default=0.0)


def _neg_report(raw, paths, spec, acc) -> Dict[str, Any]:
    ds = NegImageDataset(paths)
    rep: Dict[str, Any] = {"n": len(ds)}
    if not len(ds):
        for thr in FP_THRS:
            rep[f"thr_{thr:.2f}"] = {"any_fp_rate": 0.0, "eye_fp_rate": 0.0,
                                     "head_fp_rate": 0.0, "boxes_per_img": 0.0}
        return rep
    loader = C.make_loader(ds, batch_size=16, shuffle=False, num_workers=0)
    cnt = {t: [0, 0, 0, 0] for t in FP_THRS}   # any, eye, head, boxes
    n = 0
    for _, dets_b in _run(raw, loader, spec, acc, min(FP_THRS)):
        for dets in dets_b:
            n += 1
            for t in FP_THRS:
                f = _filter(dets, t)
                nb = sum(len(v) for v in f.values())
                cnt[t][0] += int(nb > 0)
                cnt[t][1] += int(len(f[0]) + len(f[1]) > 0)
                cnt[t][2] += int(len(f[9]) > 0)
                cnt[t][3] += nb
    for t in FP_THRS:
        a, e, h, b = cnt[t]
        rep[f"thr_{t:.2f}"] = {
            "any_fp_rate": round(a / max(n, 1), 4),
            "eye_fp_rate": round(e / max(n, 1), 4),
            "head_fp_rate": round(h / max(n, 1), 4),
            "boxes_per_img": round(b / max(n, 1), 4),
        }
    return rep


def eval_people_qdata(qdata_path: Path, max_samples: int, neg_coco: int, neg_tree: int,
                      conf_thr: float, bark_stress: bool, batch_size: int) -> Dict[str, Any]:
    spec = C.p2q.VARIANTS["people_0x1f"]
    raw = qdata_path.read_bytes()
    acc: Dict[str, Any] = {"wraps": 0, "layer_wraps": {}}

    ds = COCOPeopleV2Dataset(split="val", augment=False, max_samples=max_samples)
    loader = C.make_loader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    kp_hits = np.zeros(9, dtype=np.int64)
    kp_vis = np.zeros(9, dtype=np.int64)
    kp_errs: List[List[float]] = [[] for _ in range(9)]
    eye_hits = eye_total = 0
    eye_errs: List[float] = []
    head_hits = head_total = 0
    head_ious: List[float] = []
    # back-view
    n_back = back_head_hits = 0
    back_ious: List[float] = []
    sh_hits = sh_total = 0
    # profile
    n_profile = prof_eye_hits = prof_eye_total = prof_head_hits = prof_head_total = 0

    for batch, dets_b in _run(raw, loader, spec, acc, conf_thr):
        kps = batch["kps"].numpy()
        vis = batch["vis"].numpy()
        hb = batch["head_box"].numpy()
        for b, dets in enumerate(dets_b):
            dets = _filter(dets, conf_thr)
            for j in range(9):
                if vis[b, j] > 0.5:
                    kp_vis[j] += 1
                    if dets[j]:
                        gx, gy = float(kps[b, j, 0]), float(kps[b, j, 1])
                        err = min(math.hypot(d[1] - gx, d[2] - gy) for d in dets[j][:3])
                        kp_errs[j].append(err)
                        if err < 15.0:
                            kp_hits[j] += 1
            hit, err = _eye_eval(dets, kps[b], vis[b])
            if hit is not None:
                eye_total += 1
                if hit:
                    eye_hits += 1
                    eye_errs.append(err)
            iou = _head_iou(dets, hb[b])
            if iou is not None:
                head_total += 1
                head_ious.append(iou)
                head_hits += int(iou >= 0.5)

            n_vis_eyes = int(vis[b, 0] > 0.5) + int(vis[b, 1] > 0.5)
            if n_vis_eyes == 0 and iou is not None:
                n_back += 1
                back_ious.append(iou)
                back_head_hits += int(iou >= 0.5)
                for j in (5, 6):
                    if vis[b, j] > 0.5:
                        sh_total += 1
                        if dets[j]:
                            e = min(math.hypot(d[1] - float(kps[b, j, 0]), d[2] - float(kps[b, j, 1]))
                                    for d in dets[j][:3])
                            sh_hits += int(e < 15.0)
            elif n_vis_eyes == 1:
                n_profile += 1
                if hit is not None:
                    prof_eye_total += 1
                    prof_eye_hits += int(bool(hit))
                if iou is not None:
                    prof_head_total += 1
                    prof_head_hits += int(iou >= 0.5)

    # ---- negatives ----
    coco_paths = _even_subset(ds.neg_coco_paths, neg_coco)
    tree_paths = _even_subset(ds.cub_bg_val[-300:], neg_tree)
    assert not (set(tree_paths) & set(ds.cub_bg_train)), "tree eval set overlaps training backgrounds"
    neg_coco_rep = _neg_report(raw, coco_paths, spec, acc)
    neg_tree_rep = _neg_report(raw, tree_paths, spec, acc)

    # ---- bark stress ----
    bark_report: Dict[str, Any] = {}
    if bark_stress:
        rng = np.random.default_rng(2026)
        n_bark = min(len(ds), max(10, min(max_samples, 50)))
        vis_eye_ok = vis_eye_tot = occ_eye_fp = occ_eye_tot = 0
        bark_errs: List[float] = []
        for idx in range(n_bark):
            item = ds[idx]
            bgr = item["image"].numpy().transpose(1, 2, 0)
            rgb = np.clip(np.rint(bgr[:, :, ::-1] * 255.0), 0, 255).astype(np.uint8)
            k9 = item["kps"].numpy().astype(np.float64)
            v9 = item["vis"].numpy().astype(np.float64)
            if v9[0] < 0.5 or v9[1] < 0.5:
                continue
            occ_img, k_occ, v_occ, strips = bark_strip_occlusion(
                rgb, k9, v9, rng=rng, n_strips=1, force_occlude=0, protect=(1, 2, 5, 6))
            x = torch.from_numpy(to_np2k_input(occ_img)).unsqueeze(0)
            q = C.p2q.run_qdata_int16(raw, x)
            acc["wraps"] += int(q["wraps"])
            for k, v in q["layer_wraps"].items():
                acc["layer_wraps"][k] = acc["layer_wraps"].get(k, 0) + int(v)
            dets = C.decode_skeleton_boxes(
                q["head1_logits"][0].cpu().numpy(),
                q["head2_logits"][0].cpu().numpy(), spec, conf_thr=conf_thr)
            eye_dets = dets[0] + dets[1]
            vis_eye_tot += 1
            ex1, ey1 = float(k_occ[1, 0]), float(k_occ[1, 1])
            if eye_dets:
                e1 = min(math.hypot(d[1] - ex1, d[2] - ey1) for d in eye_dets)
                if e1 < 15.0:
                    vis_eye_ok += 1
                    bark_errs.append(e1)
            if v_occ[0] < 0.5 and strips:
                occ_eye_tot += 1
                a, b_x = strips[0]
                if any(a <= d[1] < b_x for d in eye_dets):
                    occ_eye_fp += 1
        bark_report = {
            "n_tree_peek": vis_eye_tot,
            "visible_eye_recall_15px": round(vis_eye_ok / max(vis_eye_tot, 1), 4),
            "visible_eye_med_px": round(float(np.median(bark_errs)) if bark_errs else 999.0, 2),
            "occluded_bark_eye_fp_rate": round(occ_eye_fp / max(occ_eye_tot, 1), 4),
        }

    per_kp = {
        C.PEOPLE_CLASSES[j]: {
            "recall_15px": round(float(kp_hits[j]) / max(int(kp_vis[j]), 1), 4),
            "med_px": round(float(np.median(kp_errs[j])) if kp_errs[j] else 999.0, 2),
            "n": int(kp_vis[j]),
        } for j in range(9)
    }
    wraps = int(acc["wraps"])
    return {
        "variant": "people_0x1f",
        "qdata": str(qdata_path),
        "conf_thr": conf_thr,
        "wraps": wraps,
        "layer_wraps": acc["layer_wraps"],
        "pass": wraps == 0,
        "coco_people": {
            "dataset": "COCO-val2017",
            "n": len(ds),
            "eye_recall_15px": round(eye_hits / max(eye_total, 1), 4),
            "eye_med_px": round(float(np.median(eye_errs)) if eye_errs else 999.0, 2),
            "head_recall_iou50": round(head_hits / max(head_total, 1), 4),
            "head_mean_iou": round(float(np.mean(head_ious)) if head_ious else 0.0, 4),
            "kp_recall_15px": round(float(kp_hits.sum()) / max(int(kp_vis.sum()), 1), 4),
            "per_kp": per_kp,
        },
        "back_view": {
            "n_back": n_back,
            "back_head_recall_iou50": round(back_head_hits / max(n_back, 1), 4),
            "back_head_mean_iou": round(float(np.mean(back_ious)) if back_ious else 0.0, 4),
            "back_shoulder_recall_15px": round(sh_hits / max(sh_total, 1), 4),
        },
        "profile_view": {
            "n_profile": n_profile,
            "profile_eye_recall_15px": round(prof_eye_hits / max(prof_eye_total, 1), 4),
            "profile_head_recall_iou50": round(prof_head_hits / max(prof_head_total, 1), 4),
        },
        "neg_coco": neg_coco_rep,
        "neg_tree": neg_tree_rep,
        "bark_stress": bark_report,
    }


# --------------------------------------------------------------------------
# reporting
# --------------------------------------------------------------------------
def _get(res: Dict[str, Any], path: str) -> Any:
    cur: Any = res
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def _rows() -> List[tuple]:
    rows = [
        ("wraps", "wraps", "int"),
        ("people eye recall@15px", "coco_people.eye_recall_15px", "pct"),
        ("people eye med px", "coco_people.eye_med_px", "num"),
        ("people head recall@IoU.5", "coco_people.head_recall_iou50", "pct"),
        ("people head mean IoU", "coco_people.head_mean_iou", "num"),
        ("people kp recall@15px", "coco_people.kp_recall_15px", "pct"),
        ("back n", "back_view.n_back", "int"),
        ("back head recall@IoU.5", "back_view.back_head_recall_iou50", "pct"),
        ("back head mean IoU", "back_view.back_head_mean_iou", "num"),
        ("back shoulder recall@15px", "back_view.back_shoulder_recall_15px", "pct"),
        ("profile n", "profile_view.n_profile", "int"),
        ("profile eye recall@15px", "profile_view.profile_eye_recall_15px", "pct"),
        ("profile head recall@IoU.5", "profile_view.profile_head_recall_iou50", "pct"),
    ]
    for grp, label in (("neg_coco", "negCOCO"), ("neg_tree", "negTree")):
        for t in FP_THRS:
            for key, nm in (("any_fp_rate", "any FP"), ("eye_fp_rate", "eye FP"),
                            ("head_fp_rate", "head FP"), ("boxes_per_img", "boxes/img")):
                rows.append((f"{label} {nm} @{t:.2f}", f"{grp}.thr_{t:.2f}.{key}",
                             "num" if key == "boxes_per_img" else "pct"))
    rows += [
        ("bark n_tree_peek", "bark_stress.n_tree_peek", "int"),
        ("bark visible eye recall", "bark_stress.visible_eye_recall_15px", "pct"),
        ("bark visible eye med px", "bark_stress.visible_eye_med_px", "num"),
        ("bark occluded-eye FP", "bark_stress.occluded_bark_eye_fp_rate", "pct"),
    ]
    return rows


def _fmt(v: Any, kind: str) -> str:
    if v is None:
        return "-"
    if kind == "pct":
        return f"{float(v) * 100:.1f}%"
    if kind == "int":
        return str(int(v))
    return f"{float(v):.3f}"


def _delta(a: Any, b: Any, kind: str) -> str:
    if a is None or b is None:
        return "-"
    d = float(b) - float(a)
    if kind == "pct":
        return f"{d * 100:+.1f}pp"
    if kind == "int":
        return f"{int(d):+d}"
    return f"{d:+.3f}"


def compare_table(r1: Dict[str, Any], r2: Dict[str, Any]) -> str:
    n1, n2 = Path(r1["qdata"]).name, Path(r2["qdata"]).name
    lines = [f"| metric | v1 ({n1}) | v2 ({n2}) | delta |",
             "|---|---:|---:|---:|"]
    for label, path, kind in _rows():
        a, b = _get(r1, path), _get(r2, path)
        if a is None and b is None:
            continue
        lines.append(f"| {label} | {_fmt(a, kind)} | {_fmt(b, kind)} | {_delta(a, b, kind)} |")
    return "\n".join(lines)


def print_summary(res: Dict[str, Any]) -> None:
    print("=" * 78)
    print(f"SILICON INT16 EVAL people_0x1f  qdata={Path(res['qdata']).name}  "
          f"n={res['coco_people']['n']}  wraps={res['wraps']}  "
          f"{'PASS' if res['pass'] else 'FAIL'}")
    print("=" * 78)
    print(json.dumps(res, indent=2, ensure_ascii=False))


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--qdata", action="append", nargs="+", default=None,
                    help="one or more qdata paths (may repeat)")
    ap.add_argument("--compare", nargs=2, metavar=("V1", "V2"), default=None)
    ap.add_argument("--max-samples", type=int, default=500)
    ap.add_argument("--neg-coco", type=int, default=300)
    ap.add_argument("--neg-tree", type=int, default=300)
    ap.add_argument("--conf-thr", type=float, default=0.25)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--bark-stress", action="store_true")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args(argv)

    paths: List[Path] = []
    for grp in (args.qdata or []):
        paths += [Path(p) for p in grp]
    if args.compare:
        paths += [Path(p) for p in args.compare]
    if not paths:
        ap.error("provide --qdata <path> [...] or --compare <v1> <v2>")
    seen = set()
    uniq: List[Path] = []
    for p in paths:
        if str(p) not in seen:
            seen.add(str(p))
            uniq.append(p)
    for p in uniq:
        if not p.is_file():
            ap.error(f"qdata not found: {p}")

    results: Dict[str, Dict[str, Any]] = {}
    for p in uniq:
        res = eval_people_qdata(p, args.max_samples, args.neg_coco, args.neg_tree,
                                args.conf_thr, args.bark_stress, args.batch_size)
        results[str(p)] = res
        print_summary(res)

    table = None
    if args.compare:
        table = compare_table(results[str(Path(args.compare[0]))], results[str(Path(args.compare[1]))])
        print("\n## v1 vs v2 comparison\n")
        print(table)

    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        if len(uniq) == 1:
            payload: Any = results[str(uniq[0])]
        else:
            payload = {"results": list(results.values())}
            if table:
                payload["compare_markdown"] = table
        out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    failed = [r for r in results.values() if r["wraps"] != 0]
    for r in failed:
        print(f"[FAIL] non-zero INT16 wraps: {r['wraps']} ({Path(r['qdata']).name})", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
