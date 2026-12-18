#!/usr/bin/env python3
"""
eval_skeleton_qdata.py -- Exact CEVA NeuPro-S INT16 silicon evaluator for compiled ``.bin`` blobs.

Runs every test image strictly through ``pytorch_to_qdata.run_qdata_int16()``
(the real hardware INT16 datapath: Bias / clip / shift / Scale / aux=14 / a2 /
EO_LAYERS / 4x4 & 3x3 & 1x1 weight tilings) and decodes detections with the
exact Nikon ELF3 YOLO formula.

Examples
--------
    python training/skeleton_npu/scripts/eval_skeleton_qdata.py ^
        --variant bird_0x20 --qdata exports/bird_skeleton_0x20.bin --max-samples 200

    python training/skeleton_npu/scripts/eval_skeleton_qdata.py ^
        --variant people_0x1f --qdata exports/people_skeleton_0x1f.bin --max-samples 200 --bark-stress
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
from yuv420_augment import bark_strip_occlusion, to_np2k_input  # noqa: E402
from train_bird_skeleton import CUBBirdDataset  # noqa: E402
from train_people_skeleton import COCOPeopleDataset, CelebAPeopleDataset  # noqa: E402


def eval_bird_qdata(qdata_path: Path, max_samples: int, conf_thr: float,
                    neg_samples: int, batch_size: int) -> Dict[str, Any]:
    spec = C.p2q.VARIANTS["bird_0x20"]
    raw = qdata_path.read_bytes()
    ds = CUBBirdDataset(root=C.CUB_DIR, split="test", augment=False, max_samples=max_samples)
    loader = C.make_loader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    total_wraps = 0
    layer_wraps: Dict[str, int] = {}
    kp_hits = np.zeros(7, dtype=np.int64)
    kp_vis = np.zeros(7, dtype=np.int64)
    kp_errs: List[List[float]] = [[] for _ in range(7)]
    eye_hits = 0
    eye_total = 0
    eye_errs: List[float] = []
    body_hits = 0
    body_total = 0
    body_ious: List[float] = []

    for batch in loader:
        q = C.p2q.run_qdata_int16(raw, batch["image"])
        total_wraps += int(q["wraps"])
        for k, v in q["layer_wraps"].items():
            layer_wraps[k] = layer_wraps.get(k, 0) + int(v)
        h1 = q["head1_logits"].cpu().numpy()
        h2 = q["head2_logits"].cpu().numpy()
        kps = batch["kps"].numpy()
        vis = batch["vis"].numpy()
        bb = batch["body_box"].numpy()

        for b in range(len(h1)):
            dets = C.decode_skeleton_boxes(h1[b], h2[b], spec, conf_thr=conf_thr)
            for j in range(7):
                if vis[b, j] > 0.5:
                    kp_vis[j] += 1
                    gx, gy = float(kps[b, j, 0]), float(kps[b, j, 1])
                    if dets[j]:
                        err = min(math.hypot(d[1] - gx, d[2] - gy) for d in dets[j][:2])
                        kp_errs[j].append(err)
                        if err < 15.0:
                            kp_hits[j] += 1
            vis_eyes = [(float(kps[b, j, 0]), float(kps[b, j, 1]))
                        for j in (0, 1) if vis[b, j] > 0.5]
            if vis_eyes:
                eye_total += 1
                eye_dets = sorted(dets[0] + dets[1], key=lambda x: x[0], reverse=True)
                if eye_dets:
                    err = min(math.hypot(eye_dets[0][1] - ex, eye_dets[0][2] - ey)
                              for ex, ey in vis_eyes)
                    if err < 15.0:
                        eye_hits += 1
                        eye_errs.append(err)
            bx, by, bw, bh = [float(v) for v in bb[b]]
            if bw > 4.0 and bh > 4.0:
                body_total += 1
                gt = (bx + bw * 0.5, by + bh * 0.5, bw, bh)
                best_iou = max((C.box_iou_cxcywh(d[1:], gt) for d in dets[7][:2]), default=0.0)
                body_ious.append(best_iou)
                if best_iou >= 0.50:
                    body_hits += 1

    # Hard negatives FP check
    neg_paths = C.image_paths(C.NEG_DIR, limit=neg_samples)
    neg_fp = 0
    if neg_paths:
        from PIL import Image
        neg_tensors = []
        for p in neg_paths:
            with Image.open(p) as im:
                rgb = np.asarray(im.convert("RGB").resize((384, 256), Image.BILINEAR), dtype=np.uint8)
            neg_tensors.append(torch.from_numpy(to_np2k_input(rgb)))
        for i in range(0, len(neg_tensors), batch_size):
            xb = torch.stack(neg_tensors[i:i + batch_size], 0)
            q = C.p2q.run_qdata_int16(raw, xb)
            total_wraps += int(q["wraps"])
            h1 = q["head1_logits"].cpu().numpy()
            h2 = q["head2_logits"].cpu().numpy()
            for b in range(len(h1)):
                dets = C.decode_skeleton_boxes(h1[b], h2[b], spec, conf_thr=conf_thr)
                if any(dets[c] for c in range(spec.n_classes)):
                    neg_fp += 1

    per_kp = {
        C.BIRD_CLASSES[j]: {
            "recall_15px": round(float(kp_hits[j]) / max(int(kp_vis[j]), 1), 4),
            "med_px": round(float(np.median(kp_errs[j])) if kp_errs[j] else 999.0, 2),
            "n": int(kp_vis[j]),
        }
        for j in range(7)
    }
    return {
        "variant": "bird_0x20",
        "qdata": str(qdata_path),
        "n_test": len(ds),
        "conf_thr": conf_thr,
        "wraps": total_wraps,
        "layer_wraps": layer_wraps,
        "eye_recall_15px": round(float(eye_hits) / max(eye_total, 1), 4),
        "eye_med_px": round(float(np.median(eye_errs)) if eye_errs else 999.0, 2),
        "body_recall_iou50": round(float(body_hits) / max(body_total, 1), 4),
        "body_mean_iou": round(float(np.mean(body_ious)) if body_ious else 0.0, 4),
        "kp_recall_15px": round(float(kp_hits.sum()) / max(int(kp_vis.sum()), 1), 4),
        "neg_tested": len(neg_paths),
        "neg_fp_rate": round(float(neg_fp) / max(len(neg_paths), 1), 4),
        "per_kp": per_kp,
    }


def eval_people_qdata(qdata_path: Path, max_samples: int, conf_thr: float,
                      bark_stress: bool, batch_size: int) -> Dict[str, Any]:
    spec = C.p2q.VARIANTS["people_0x1f"]
    raw = qdata_path.read_bytes()
    coco_root = C.WORKSPACE / "datasets" / "coco2017"
    use_coco = ((coco_root / "annotations" / "person_keypoints_val2017.json").exists() and
                (coco_root / "images" / "val2017").is_dir() and
                any((coco_root / "images" / "val2017").glob("*.jpg")))
    if use_coco:
        ds = COCOPeopleDataset(root=coco_root, split="val", augment=False, max_samples=max_samples)
        ds_name = "COCO-val2017"
    else:
        ds = CelebAPeopleDataset(split="val", augment=False, max_samples=max_samples)
        ds_name = "CelebA-val"
    loader = C.make_loader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    total_wraps = 0
    layer_wraps: Dict[str, int] = {}
    kp_hits = np.zeros(9, dtype=np.int64)
    kp_vis = np.zeros(9, dtype=np.int64)
    kp_errs: List[List[float]] = [[] for _ in range(9)]
    eye_hits = 0
    eye_total = 0
    eye_errs: List[float] = []
    head_hits = 0
    head_total = 0
    head_ious: List[float] = []

    for batch in loader:
        q = C.p2q.run_qdata_int16(raw, batch["image"])
        total_wraps += int(q["wraps"])
        for k, v in q["layer_wraps"].items():
            layer_wraps[k] = layer_wraps.get(k, 0) + int(v)
        h1 = q["head1_logits"].cpu().numpy()
        h2 = q["head2_logits"].cpu().numpy()
        kps = batch["kps"].numpy()
        vis = batch["vis"].numpy()
        hb = batch["head_box"].numpy()

        for b in range(len(h1)):
            dets = C.decode_skeleton_boxes(h1[b], h2[b], spec, conf_thr=conf_thr)
            for j in range(9):
                if vis[b, j] > 0.5:
                    kp_vis[j] += 1
                    gx, gy = float(kps[b, j, 0]), float(kps[b, j, 1])
                    if dets[j]:
                        err = min(math.hypot(d[1] - gx, d[2] - gy) for d in dets[j][:3])
                        kp_errs[j].append(err)
                        if err < 15.0:
                            kp_hits[j] += 1
            vis_eyes = [(float(kps[b, j, 0]), float(kps[b, j, 1]))
                        for j in (0, 1) if vis[b, j] > 0.5]
            if vis_eyes:
                eye_total += 1
                eye_dets = sorted(dets[0] + dets[1], key=lambda x: x[0], reverse=True)
                if eye_dets:
                    err = min(math.hypot(d[1] - ex, d[2] - ey)
                              for d in eye_dets[:2] for ex, ey in vis_eyes)
                    if err < 15.0:
                        eye_hits += 1
                        eye_errs.append(err)
            hx, hy, hw, hh = [float(v) for v in hb[b]]
            if hw > 4.0 and hh > 4.0:
                head_total += 1
                gt = (hx + hw * 0.5, hy + hh * 0.5, hw, hh)
                best_iou = max((C.box_iou_cxcywh(d[1:], gt) for d in dets[9][:3]), default=0.0)
                head_ious.append(best_iou)
                if best_iou >= 0.50:
                    head_hits += 1

    bark_report: Dict[str, Any] = {}
    if bark_stress:
        rng = np.random.default_rng(2026)
        n_bark = min(len(ds), max(10, min(max_samples, 50)))
        vis_eye_ok = 0
        vis_eye_tot = 0
        occ_eye_fp = 0
        occ_eye_tot = 0
        bark_errs: List[float] = []
        for idx in range(n_bark):
            item = ds[idx]
            # Recover RGB uint8 from BGR [0,1] for deterministic bark strip test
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
            total_wraps += int(q["wraps"])
            dets = C.decode_skeleton_boxes(
                q["head1_logits"][0].cpu().numpy(),
                q["head2_logits"][0].cpu().numpy(), spec, conf_thr=conf_thr)
            eye_dets = dets[0] + dets[1]
            # Visible eye (1) recall
            vis_eye_tot += 1
            ex1, ey1 = float(k_occ[1, 0]), float(k_occ[1, 1])
            if eye_dets:
                e1 = min(math.hypot(d[1] - ex1, d[2] - ey1) for d in eye_dets)
                if e1 < 15.0:
                    vis_eye_ok += 1
                    bark_errs.append(e1)
            # Occluded eye (0) false positive on bark strip
            if v_occ[0] < 0.5 and strips:
                occ_eye_tot += 1
                a, b_x = strips[0]
                if any(a <= d[1] < b_x for d in eye_dets):
                    occ_eye_fp += 1
        bark_report = {
            "n_tree_peek": vis_eye_tot,
            "visible_eye_recall_15px": round(float(vis_eye_ok) / max(vis_eye_tot, 1), 4),
            "visible_eye_med_px": round(float(np.median(bark_errs)) if bark_errs else 999.0, 2),
            "occluded_bark_eye_fp_rate": round(float(occ_eye_fp) / max(occ_eye_tot, 1), 4),
        }

    per_kp = {
        C.PEOPLE_CLASSES[j]: {
            "recall_15px": round(float(kp_hits[j]) / max(int(kp_vis[j]), 1), 4),
            "med_px": round(float(np.median(kp_errs[j])) if kp_errs[j] else 999.0, 2),
            "n": int(kp_vis[j]),
        }
        for j in range(9)
    }
    return {
        "variant": "people_0x1f",
        "dataset": ds_name,
        "qdata": str(qdata_path),
        "n_test": len(ds),
        "conf_thr": conf_thr,
        "wraps": total_wraps,
        "layer_wraps": layer_wraps,
        "eye_recall_15px": round(float(eye_hits) / max(eye_total, 1), 4),
        "eye_med_px": round(float(np.median(eye_errs)) if eye_errs else 999.0, 2),
        "head_recall_iou50": round(float(head_hits) / max(head_total, 1), 4),
        "head_mean_iou": round(float(np.mean(head_ious)) if head_ious else 0.0, 4),
        "kp_recall_15px": round(float(kp_hits.sum()) / max(int(kp_vis.sum()), 1), 4),
        "bark_stress": bark_report,
        "per_kp": per_kp,
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", choices=("bird_0x20", "people_0x1f"), required=True)
    ap.add_argument("--qdata", required=True)
    ap.add_argument("--max-samples", type=int, default=200)
    ap.add_argument("--neg-samples", type=int, default=100)
    ap.add_argument("--conf-thr", type=float, default=0.25)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--bark-stress", action="store_true")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args(argv)

    qp = Path(args.qdata)
    if args.variant == "bird_0x20":
        res = eval_bird_qdata(qp, args.max_samples, args.conf_thr, args.neg_samples, args.batch_size)
    else:
        res = eval_people_qdata(qp, args.max_samples, args.conf_thr, args.bark_stress, args.batch_size)

    print("=" * 76)
    print(f"SILICON INT16 EVAL: {res['variant']}  qdata={qp.name}  n={res['n_test']}  wraps={res['wraps']}")
    print("=" * 76)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    if res["wraps"] != 0:
        print(f"[FAIL] non-zero INT16 wraps: {res['wraps']}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
