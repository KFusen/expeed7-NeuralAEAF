#!/usr/bin/env python3
"""
eval_people_v4_qdata.py -- silicon INT16 comparison of people 0x1F v3 vs v4 (spinal
centerline schema) on the v2 evaluator's splits.

"Spine head" = neck + k * (neck - pelvis), a host-side rule that is not in the firmware.

Smoke:  python eval_people_v4_qdata.py --smoke --steps 2
Full:   python eval_people_v4_qdata.py
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("TORCH_HOME", os.path.join(os.environ.get("Z8_TRAIN_ROOT", "."), "cache", "torch"))
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import argparse                                                  # noqa: E402
import json                                                      # noqa: E402
import math                                                      # noqa: E402
from pathlib import Path                                         # noqa: E402
from typing import Any, Dict, List, Optional                     # noqa: E402

import numpy as np                                               # noqa: E402
import torch                                                     # noqa: E402
from PIL import Image, ImageDraw, ImageFont                      # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as C                                              # noqa: E402
import train_people_skeleton_v2 as V2                            # noqa: E402
import train_people_skeleton_v4 as P                             # noqa: E402
from yuv420_augment import bark_strip_occlusion                  # noqa: E402

NAMES = {"v3": "people_skeleton_0x1f_v3.bin", "v4": "people_skeleton_0x1f_v4.bin"}
SHOWCASE = (51314, 22479, 25057, 32887, 22371, 6894)
THRS = (0.25, 0.30, 0.35)
W, H = 384, 256


def unify(dets, version: str) -> Dict[str, Optional[list]]:
    if version == "v4":
        keys = ("eye", "nose", "ear", "head_box", "neck_base", "chest_mid", "pelvis_mid",
                "shoulder", "elbow", "body_box")
        return {k: dets[i] for i, k in enumerate(keys)}

    def merge(a, b):
        return sorted(dets[a] + dets[b], reverse=True)

    return {"eye": merge(0, 1), "nose": dets[2], "ear": merge(3, 4), "head_box": dets[9],
            "neck_base": None, "chest_mid": None, "pelvis_mid": None,
            "shoulder": merge(5, 6), "elbow": merge(7, 8), "body_box": None}


def simulate(raw: bytes, images: torch.Tensor, version: str, acc) -> List[dict]:
    q = C.p2q.run_qdata_int16(raw, images)
    acc["wraps"] += int(q["wraps"])
    h1 = q["head1_logits"].cpu().numpy()
    h2 = q["head2_logits"].cpu().numpy()
    spec = C.p2q.VARIANTS[P.VARIANT]
    return [unify(C.decode_skeleton_boxes(h1[b], h2[b], spec, conf_thr=0.25), version)
            for b in range(len(h1))]


# --------------------------------------------------------------------------
# spinal-centerline extrapolation
# --------------------------------------------------------------------------
def spine_of(u, body=None) -> Dict[str, Optional[tuple]]:
    """Best neck / chest / pelvis detection belonging to ``body`` (largest confident one)."""
    if body is None and u["body_box"]:
        body = max(u["body_box"], key=lambda d: d[0] * d[3] * d[4])
    out = {}
    for key in ("neck_base", "chest_mid", "pelvis_mid"):
        dets = u[key] or []
        if body is not None:
            dets = [d for d in dets if abs(d[1] - body[1]) <= 0.6 * body[3]
                    and abs(d[2] - body[2]) <= 0.6 * body[4]]
        out[key] = dets[0] if dets else None
    return out


def project_head(spine, k: float) -> Optional[tuple]:
    neck, pelvis = spine["neck_base"], spine["pelvis_mid"]
    if neck is None or pelvis is None:
        return None
    return neck[1] + k * (neck[1] - pelvis[1]), neck[2] + k * (neck[2] - pelvis[2])


def _rate(a, b) -> Optional[float]:
    return round(float(a) / b, 4) if b else None


def _med(v) -> Optional[float]:
    return round(float(np.median(v)), 3) if v else None


class HeadCentre:
    """Hit = predicted centre within half the GT head-box side."""

    def __init__(self):
        self.n = self.solved = self.hit = 0
        self.errs: List[float] = []

    def add(self, point, head) -> None:
        x, y, w, h = head
        self.n += 1
        if point is None:
            return
        err = math.hypot(point[0] - (x + w / 2), point[1] - (y + h / 2))
        self.solved += 1
        self.hit += err <= 0.5 * max(w, h)
        self.errs.append(err)

    def report(self) -> Dict[str, Any]:
        return {"n": self.n, "solved_rate": _rate(self.solved, self.n),
                "hit_rate": _rate(self.hit, self.n), "med_px": _med(self.errs)}


def head_points(u, k: float):
    det = (u["head_box"][0][1], u["head_box"][0][2]) if u["head_box"] else None
    spine = project_head(spine_of(u), k)
    return (("head_box", det), ("spine", spine), ("head_box_else_spine", det or spine))


# --------------------------------------------------------------------------
# positives
# --------------------------------------------------------------------------
def eval_coco(raw, version, ds: P.PeopleEvalSet, bs: int, k: float, acc) -> Dict[str, Any]:
    point_keys = {"eye": (0, 1), "nose": (2,), "ear": (3, 4), "shoulder": (5, 6),
                  "elbow": (7, 8), "neck_base": (P.NECK,), "chest_mid": (P.CHEST,),
                  "pelvis_mid": (P.PELVIS,)}
    tops = {"nose": 3, "neck_base": 3, "chest_mid": 3, "pelvis_mid": 3}
    hits = {key: 0 for key in point_keys}
    seen = {key: 0 for key in point_keys}
    errs: Dict[str, List[float]] = {key: [] for key in point_keys}
    eye_hit = eye_n = body_hit = body_n = head_hit = 0
    head_ious: List[float] = []
    back_ious: List[float] = []
    sh_hit = sh_n = n_profile = prof_eye = prof_eye_n = prof_head = prof_head_n = 0
    heads = {grp: {m: HeadCentre() for m in ("head_box", "spine", "head_box_else_spine")}
             for grp in ("all", "back")}
    gt_k: List[float] = []
    n_fitted = 0
    for batch in C.make_loader(ds, batch_size=bs, shuffle=False):
        for i, u in zip(batch["i"].tolist(), simulate(raw, batch["image"], version, acc)):
            g = ds.gt(i)
            pts, vis, head = g["pts"], g["vis"], g["head"]
            n_fitted += g["fitted"]
            for key, idx in point_keys.items():
                if u[key] is None:
                    continue
                for j in idx:
                    if vis[j] > 0.5:
                        seen[key] += 1
                        if u[key]:
                            e = min(math.hypot(d[1] - pts[j, 0], d[2] - pts[j, 1])
                                    for d in u[key][:tops.get(key, 6)])
                            errs[key].append(e)
                            hits[key] += e < 15
            # v2 eye protocol: top-2 detections, error kept for hits only
            eyes = pts[:2][vis[:2] > 0.5]
            hit = None
            if len(eyes):
                e = min((math.hypot(d[1] - x, d[2] - y) for d in u["eye"][:2] for x, y in eyes),
                        default=None)
                hit = e is not None and e < 15
                eye_n += 1
                eye_hit += hit
                if hit:
                    errs.setdefault("eye_hit", []).append(e)
            iou = P.box_hit(u["head_box"], head)
            if u["body_box"] is not None:
                b_iou = P.box_hit(u["body_box"], g["body"])
                if b_iou is not None:
                    body_n += 1
                    body_hit += b_iou >= 0.5
            n_eyes = int((vis[:2] > 0.5).sum())
            if iou is not None:
                head_ious.append(iou)
                head_hit += iou >= 0.5
                groups = ["all"] + (["back"] if n_eyes == 0 else [])
                for name, point in head_points(u, k):
                    for grp in groups:
                        heads[grp][name].add(point, head)
                if vis[P.NECK] > 0.5 and vis[P.PELVIS] > 0.5:
                    spine = pts[P.NECK] - pts[P.PELVIS]
                    length = float(spine @ spine)
                    if length > 100:
                        gt_k.append(float((head[:2] + head[2:] / 2 - pts[P.NECK]) @ spine) / length)
            if n_eyes == 0 and iou is not None:
                back_ious.append(iou)
                for j in (5, 6):
                    if vis[j] > 0.5:
                        sh_n += 1
                        sh_hit += any(math.hypot(d[1] - pts[j, 0], d[2] - pts[j, 1]) < 15
                                      for d in u["shoulder"][:6])
            elif n_eyes == 1:
                n_profile += 1
                prof_eye_n += 1
                prof_eye += bool(hit)
                if iou is not None:
                    prof_head_n += 1
                    prof_head += iou >= 0.5
    points = {key: {"n": seen[key], "recall_15px": _rate(hits[key], seen[key]),
                    "med_px": _med(errs[key])} for key in point_keys if key != "eye"}
    return {
        "coco": {"n": len(ds), "gt_17pt_rate": _rate(n_fitted, len(ds)),
                 "eye_recall_15px": _rate(eye_hit, eye_n),
                 "eye_med_px": _med(errs.get("eye_hit", [])),
                 "head_recall_iou50": _rate(head_hit, len(head_ious)),
                 "head_mean_iou": round(float(np.mean(head_ious)), 4) if head_ious else None,
                 "body_box_recall_iou50": _rate(body_hit, body_n), "points": points},
        "back_view": {"n": len(back_ious),
                      "head_recall_iou50": _rate(sum(v >= 0.5 for v in back_ious), len(back_ious)),
                      "head_mean_iou": (round(float(np.mean(back_ious)), 4) if back_ious else None),
                      "shoulder_recall_15px": _rate(sh_hit, sh_n)},
        "profile_view": {"n": n_profile, "eye_recall_15px": _rate(prof_eye, prof_eye_n),
                         "head_recall_iou50": _rate(prof_head, prof_head_n)},
        "head_centre": {grp: {m: h.report() for m, h in v.items()} for grp, v in heads.items()},
        "gt_spine_k_median": _med(gt_k),
    }


def eval_bark(raw, version, ds: P.PeopleEvalSet, k: float, acc, n: int) -> Dict[str, Any]:
    """Seed-2026 eye-occlusion protocol of the v2 evaluator."""
    rng = np.random.default_rng(2026)
    total = ok = occ = occ_fp = 0
    errs: List[float] = []
    heads = {m: HeadCentre() for m in ("head_box", "spine", "head_box_else_spine")}
    for i in range(min(len(ds), n)):
        item = ds.val_ds[i]
        k9 = item["kps"].numpy().astype(np.float64)
        v9 = item["vis"].numpy().astype(np.float64)
        if v9[0] < 0.5 or v9[1] < 0.5:
            continue
        bgr = item["image"].numpy().transpose(1, 2, 0)
        rgb = np.clip(np.rint(bgr[:, :, ::-1] * 255.0), 0, 255).astype(np.uint8)
        img, k_occ, v_occ, strips = bark_strip_occlusion(
            rgb, k9, v9, rng=rng, n_strips=1, force_occlude=0, protect=(1, 2, 5, 6))
        x = torch.from_numpy(V2._fast_to_np2k_input(img)).unsqueeze(0)
        u = simulate(raw, x, version, acc)[0]
        total += 1
        e = min((math.hypot(d[1] - k_occ[1, 0], d[2] - k_occ[1, 1]) for d in u["eye"]),
                default=999.0)
        if e < 15:
            ok += 1
            errs.append(e)
        if v_occ[0] < 0.5 and strips:
            occ += 1
            a, b = strips[0]
            occ_fp += any(a <= d[1] < b for d in u["eye"])
        head = item["head_box"].numpy()
        if head[2] > 4 and head[3] > 4:
            for name, point in head_points(u, k):
                heads[name].add(point, head)
    return {"n": total, "visible_eye_recall_15px": _rate(ok, total),
            "visible_eye_med_px": _med(errs), "occluded_eye_fp_rate": _rate(occ_fp, occ),
            "head_centre": {m: h.report() for m, h in heads.items()}}


def eval_negative(raw, version, paths, bs: int, acc) -> Dict[str, Any]:
    cnt = {t: {"any": 0, "eye": 0, "head": 0, "body": 0} for t in THRS}
    n = 0
    for batch in C.make_loader(V2.NegImageDataset(list(paths)), batch_size=bs, shuffle=False):
        for u in simulate(raw, batch["image"], version, acc):
            n += 1
            for t in THRS:
                fired = {key: any(d[0] >= t for d in (v or [])) for key, v in u.items()}
                cnt[t]["any"] += any(fired.values())
                cnt[t]["eye"] += fired["eye"]
                cnt[t]["head"] += fired["head_box"]
                cnt[t]["body"] += fired["body_box"]
    res: Dict[str, Any] = {"n": n}
    for t in THRS:
        for key, v in cnt[t].items():
            if key != "body" or version == "v4":
                res[f"{key}_fp@{t:.2f}"] = _rate(v, n)
    return res


# --------------------------------------------------------------------------
# contact sheet
# --------------------------------------------------------------------------
def contact_sheet(raws: Dict[str, bytes], k: float, out: Path) -> None:
    paths = [C.COCO_DIR / "images" / "val2017" / f"{i:012d}.jpg" for i in SHOWCASE]
    paths = [p for p in paths if p.is_file()]
    if not paths:
        print("[sheet] no showcase images found", flush=True)
        return
    imgs = []
    for p in paths:
        with Image.open(p) as im:
            imgs.append(np.asarray(im.convert("RGB").resize((W, H), Image.BILINEAR), np.uint8))
    sheet = Image.new("RGB", (768 * len(raws), 532 * len(paths)), (20, 20, 20))
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 16)
    except OSError:
        font = ImageFont.load_default()
    batch = torch.stack([torch.from_numpy(V2._fast_to_np2k_input(a)) for a in imgs])
    dots = (("eye", (255, 40, 40)), ("nose", (255, 140, 200)), ("ear", (170, 110, 255)),
            ("shoulder", (0, 255, 120)), ("elbow", (0, 230, 255)))
    gold, orange = (255, 200, 0), (255, 110, 0)
    for col, (name, raw) in enumerate(raws.items()):
        for row, u in enumerate(simulate(raw, batch, name, {"wraps": 0})):
            ox, oy = 768 * col, 532 * row
            sheet.paste(Image.fromarray(imgs[row]).resize((768, 512), Image.BILINEAR),
                        (ox, oy + 20))
            draw.text((ox + 4, oy), f"{name} INT16  {paths[row].stem}", fill=(255, 255, 255),
                      font=font)
            oy += 20

            def xy(x, y):
                return ox + 2 * x, oy + 2 * y

            def dot(x, y, r, colour):
                cx, cy = xy(x, y)
                draw.ellipse((cx - r, cy - r, cx + r, cy + r), outline=colour, width=3)

            for key, colour in (("body_box", (80, 160, 255)), ("head_box", (255, 60, 255))):
                for d in (u[key] or [])[:4]:
                    draw.rectangle((*xy(d[1] - d[3] / 2, d[2] - d[4] / 2),
                                    *xy(d[1] + d[3] / 2, d[2] + d[4] / 2)),
                                   outline=colour, width=2)
            for key, colour in dots:
                for d in u[key][:6]:
                    dot(d[1], d[2], 5, colour)
            bodies = sorted(u["body_box"] or [], key=lambda d: -d[0])[:4] or [None]
            for body in bodies:
                spine = spine_of(u, body)
                chain = [spine[n] for n in ("neck_base", "chest_mid", "pelvis_mid") if spine[n]]
                if len(chain) > 1:
                    draw.line([xy(d[1], d[2]) for d in chain], fill=gold, width=5)
                for d in chain:
                    dot(d[1], d[2], 7, gold)
                head = project_head(spine, k)
                if head:
                    neck = spine["neck_base"]
                    draw.line([xy(neck[1], neck[2]), xy(*head)], fill=orange, width=4)
                    dot(head[0], head[1], 10, orange)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    print(f"[sheet] {out}", flush=True)


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def _flatten(d, prefix: str = "") -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, v in d.items():
        if isinstance(v, dict):
            out.update(_flatten(v, f"{prefix}{key}."))
        else:
            out[prefix + key] = v
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--spine-k", type=float, default=0.42,
                    help="head centre = neck + k * (neck - pelvis)")
    args = ap.parse_args(argv)

    smoke = args.smoke
    bs = 2 if smoke else args.batch_size
    limit = args.steps * bs if smoke else None
    paths = {n: C.EXPORT_DIR / f for n, f in NAMES.items()}
    if smoke:
        paths["v4"] = C.SMOKE_EXPORT_DIR / NAMES["v4"]
        if not paths["v3"].is_file():
            paths["v3"] = C.SMOKE_EXPORT_DIR / NAMES["v3"]
    for p in paths.values():
        if not p.is_file():
            ap.error(f"qdata not found: {p}")

    val_ds = V2.COCOPeopleV2Dataset(split="val", augment=False, max_samples=limit or 500)
    ds = P.PeopleEvalSet(val_ds, P.load_coco_persons("val"))
    negatives = {"neg_coco": V2._even_subset(val_ds.neg_coco_paths, limit or 300),
                 "neg_tree": V2._even_subset(val_ds.cub_bg_val[-300:], limit or 300)}
    assert not (set(negatives["neg_tree"]) & set(val_ds.cub_bg_train)), \
        "tree eval set overlaps training backgrounds"

    results: Dict[str, Dict[str, Any]] = {}
    raws = {n: p.read_bytes() for n, p in paths.items()}
    for name, raw in raws.items():
        acc = {"wraps": 0}
        res = eval_coco(raw, name, ds, bs, args.spine_k, acc)
        res["bark_stress"] = eval_bark(raw, name, ds, args.spine_k, acc,
                                       min(len(ds), limit or 50))
        for key, lst in negatives.items():
            res[key] = eval_negative(raw, name, lst, bs, acc)
        res["wraps"] = acc["wraps"]
        results[name] = res
        print(f"[{name}] {paths[name]}\n{json.dumps(res, indent=2)}", flush=True)

    flat = {n: _flatten(r) for n, r in results.items()}
    keys = list(dict.fromkeys(k for f in flat.values() for k in f))
    lines = ["# People 0x1F v3 vs v4 silicon INT16 evaluation", "",
             f"`spine` = neck + {args.spine_k} * (neck - pelvis), a host-side rule, not firmware. "
             "v3 has no spine / body_box outputs. L/R classes of v3 are merged.", "",
             "| metric | " + " | ".join(flat) + " |", "|---|" + "---:|" * len(flat)]
    for key in keys:
        cells = [f"{f[key]:g}" if f.get(key) is not None else "-" for f in flat.values()]
        lines.append(f"| {key} | " + " | ".join(cells) + " |")
    table = "\n".join(lines)
    print("\n" + table, flush=True)
    stem = (C.SMOKE_EXPORT_DIR if smoke else C.EXPORT_DIR) / "people_0x1f_v3_vs_v4_silicon_eval"
    stem.parent.mkdir(parents=True, exist_ok=True)
    stem.with_suffix(".json").write_text(json.dumps(
        {"qdata": {n: str(p) for n, p in paths.items()}, "spine_k": args.spine_k, **results},
        indent=2, ensure_ascii=False), encoding="utf-8")
    stem.with_suffix(".md").write_text(table + "\n", encoding="utf-8")

    sheet = (C.SMOKE_EXPORT_DIR if smoke else C.RUN_DIR) / "people_v3_vs_v4_silicon_vis.png"
    contact_sheet(raws, args.spine_k, sheet)

    bad = [n for n, r in results.items() if r["wraps"] != 0]
    if bad:
        print(f"[FAIL] non-zero INT16 wraps in {bad}", file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
