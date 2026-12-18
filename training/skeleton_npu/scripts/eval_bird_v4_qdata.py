#!/usr/bin/env python3
"""
eval_bird_v4_qdata.py -- silicon INT16 comparison of bird 0x20 v3 (old 7-keypoint schema)
vs v4 (full-anatomy schema).

``raw`` = top eye detection.  ``geom`` = the v4 Geometric Triangulation Solver, a host-side
simulation that is not in the firmware.  Real-Z8 ground truth is the manifest's teacher
pseudo-labels, i.e. agreement with that teacher.

Smoke:  python eval_bird_v4_qdata.py --smoke --steps 2
Full:   python eval_bird_v4_qdata.py  [--torture-dir DIR]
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
import train_bird_skeleton_v2 as V2                              # noqa: E402
import train_bird_skeleton_v4 as T                               # noqa: E402
from prepare_z8_real_birds import (                              # noqa: E402
    DATA_DIR, DIAG_SHOTS, SMOKE_DATA_DIR, load_manifest, record_arrays,
)
from train_people_skeleton_v2 import _even_subset, _fast_to_np2k_input  # noqa: E402

NAMES = {"v3": "bird_skeleton_0x20_v3.bin", "v4": "bird_skeleton_0x20_v4.bin"}
TORTURE = ("media_1797518395886_0b22b6de.jpg", "media_1797518536992_cf4069fb.jpg")
TORTURE_ROOTS = tuple(p for p in [os.environ.get("Z8_TRAIN_ROOT", "."), os.environ.get("Z8_EXTRA_EVAL_DIR", "")] if p)
THRESHOLDS = (0.25, 0.30, 0.35)
FAR_PX = 22.0


# --------------------------------------------------------------------------
# model output -> common anatomy names
# --------------------------------------------------------------------------
def unify(dets, version: str) -> Dict[str, Optional[list]]:
    if version == "v3":
        return {"eye": sorted(dets[0] + dets[1], reverse=True), "head_box": None,
                "beak": dets[2], "crown": dets[3], "wing": sorted(dets[4] + dets[5], reverse=True),
                "legs": None, "tail": dets[6], "body": dets[7]}
    keys = ("eye", "head_box", "beak", "crown", "wing", "legs", "tail", "body")
    return {k: dets[i] for i, k in enumerate(keys)}


def simulate(raw: bytes, images: torch.Tensor, version: str, acc) -> List[dict]:
    q = C.p2q.run_qdata_int16(raw, images)
    acc["wraps"] += int(q["wraps"])
    h1 = q["head1_logits"].cpu().numpy()
    h2 = q["head2_logits"].cpu().numpy()
    spec = C.p2q.VARIANTS[T.VARIANT]
    return [unify(C.decode_skeleton_boxes(h1[b], h2[b], spec, conf_thr=0.25), version)
            for b in range(len(h1))]


# --------------------------------------------------------------------------
# geometric triangulation solver
# --------------------------------------------------------------------------
def solve_geom(u) -> Optional[tuple]:
    """``(x, y, tier)`` in 384x256.

    tier 1: an eye candidate agreeing with the head geometry; tier 2: eye position
    triangulated from two of beak / crown / head_box; tier 3: unsupported raw eye.
    """
    def top(key):
        v = u[key]
        return v[0] if v and v[0][0] >= 0.30 else None

    beak, crown, head = top("beak"), top("crown"), top("head_box")
    if beak and crown and math.hypot(beak[1] - crown[1], beak[2] - crown[2]) > 60:
        if beak[0] >= crown[0]:
            crown = None
        else:
            beak = None
    prior = None
    if beak and crown:
        prior = ((2 * beak[1] + 3 * crown[1]) / 5, (2 * beak[2] + 3 * crown[2]) / 5)
        if head:
            prior = (0.75 * prior[0] + 0.25 * head[1], 0.75 * prior[1] + 0.25 * head[2])
    elif head and (beak or crown):
        a = beak or crown
        prior = ((a[1] + 2 * head[1]) / 3, (a[2] + 2 * head[2]) / 3)

    reach = max(16.0, 0.5 * max(head[3], head[4])) if head else 22.0
    best, rank = None, -1e9
    for e in u["eye"][:6]:
        score, x, y = e[0], e[1], e[2]
        if head and (abs(x - head[1]) > 0.6 * head[3] or abs(y - head[2]) > 0.6 * head[4]):
            continue
        if prior:
            d = math.hypot(x - prior[0], y - prior[1])
            if d > reach:
                continue
            r = score + 0.20 * (1.0 - d / reach)
        else:
            near = any(a and math.hypot(x - a[1], y - a[2]) <= 45 for a in (beak, crown))
            if not (near or head):
                continue
            r = score
        if r > rank:
            best, rank = e, r
    if best:
        return best[1], best[2], 1
    if prior:
        return prior[0], prior[1], 2
    if u["eye"] and u["eye"][0][0] >= 0.36:
        return u["eye"][0][1], u["eye"][0][2], 3
    return None


# --------------------------------------------------------------------------
# datasets
# --------------------------------------------------------------------------
class PositiveSet(torch.utils.data.Dataset):
    """Resized samples; ``rotate`` applies a fixed per-index 90..160 degree rotation."""

    def __init__(self, samples, rotate: bool = False):
        self.base = T.EvalSet(samples)
        self.rotate = rotate

    def __len__(self) -> int:
        return len(self.base)

    def load(self, i: int):
        img, pts, vis, boxes = self.base.load(i)
        if self.rotate:
            rng = np.random.default_rng(90210 + i)
            angle = float(rng.uniform(90, 160)) * (1 if rng.random() < 0.5 else -1)
            img, pts, vis, boxes = T.rotate_fit(img, pts, vis, boxes, angle)
            boxes = T.grow_boxes(boxes, pts, vis)
        return img, pts, vis, boxes

    def __getitem__(self, i: int) -> Dict[str, Any]:
        return {"image": torch.from_numpy(_fast_to_np2k_input(self.load(i)[0])), "i": i}


def z8_sample(r) -> T.Sample:
    """Manifest 7-keypoint teacher labels -> 15-point anatomy."""
    kps, vis7, boxes = record_arrays(r)
    slots = [T.L_EYE, T.R_EYE, T.BEAK, T.CROWN, T.L_WING, T.R_WING, T.TAIL]
    pts = np.zeros((len(boxes), T.N_PTS, 2))
    vis = np.zeros((len(boxes), T.N_PTS))
    pts[:, slots], vis[:, slots] = kps, vis7
    return T.Sample(r["path"], pts, vis, boxes, human=False)


# --------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------
def _rate(a, b) -> Optional[float]:
    return round(float(a) / b, 4) if b else None


def eval_positive(raw: bytes, version: str, ds: PositiveSet, bs: int, acc) -> Dict[str, Any]:
    stat: Dict[str, List[int]] = {k: [0, 0] for k in
                                  ("body", "head_box", "beak", "crown", "legs")}
    sim = {k: {"solved": 0, "hit": 0, "drift": 0, "errs": []} for k in ("raw", "geom")}
    tiers = {1: 0, 2: 0, 3: 0}
    n_eye = hit15 = hit8 = drift = beats = 0
    errs: List[float] = []
    for batch in C.make_loader(ds, batch_size=bs, shuffle=False):
        for i, u in zip(batch["i"].tolist(), simulate(raw, batch["image"], version, acc)):
            _, pts, vis, boxes = ds.load(i)
            n = len(pts)
            for m in range(n):
                for key, j_list in (("beak", (T.BEAK,)), ("crown", (T.CROWN,)), ("legs", T.LEGS)):
                    if u[key] is None:
                        continue
                    for j in j_list:
                        if vis[m, j] > 0.5:
                            stat[key][1] += 1
                            stat[key][0] += any(
                                math.hypot(d[1] - pts[m, j, 0], d[2] - pts[m, j, 1]) < 15
                                for d in u[key][:2 * n])
                for key, box in (("body", boxes[m]),
                                 ("head_box", T.derive_head_box(pts[m], vis[m], boxes[m]))):
                    x, y, w, h = box
                    if u[key] is None or w <= 4 or h <= 4:
                        continue
                    gt = (x + w / 2, y + h / 2, w, h)
                    stat[key][1] += 1
                    stat[key][0] += any(C.box_iou_cxcywh(d[1:], gt) >= 0.5
                                        for d in u[key][:2 * n])
            eyes = pts[:, list(T.EYES)][vis[:, list(T.EYES)] > 0.5].reshape(-1, 2)
            if not len(eyes):
                continue

            def dist(x, y):
                return float(np.hypot(eyes[:, 0] - x, eyes[:, 1] - y).min())

            n_eye += 1
            preds = u["eye"]
            drift += any(dist(d[1], d[2]) > FAR_PX for d in preds)
            if preds:
                top = dist(preds[0][1], preds[0][2])
                beats += top > FAR_PX
                hit8 += top < 8
                if top < 15:
                    hit15 += 1
                    errs.append(top)
            pose = solve_geom(u)
            if pose:
                tiers[pose[2]] += 1
            for name, p in (("raw", (preds[0][1], preds[0][2]) if preds else None),
                            ("geom", pose[:2] if pose else None)):
                if p is None:
                    continue
                d = dist(*p)
                sim[name]["solved"] += 1
                sim[name]["hit"] += d < 15
                sim[name]["drift"] += d > FAR_PX
                sim[name]["errs"].append(d)

    def med(v):
        return round(float(np.median(v)), 2) if v else None

    res = {"n": len(ds), "n_with_eye": n_eye,
           "eye_recall_15px": _rate(hit15, n_eye), "eye_recall_8px": _rate(hit8, n_eye),
           "eye_med_px": med(errs),
           "head_box_iou50": _rate(*stat["head_box"]), "body_recall_iou50": _rate(*stat["body"]),
           "beak_recall": _rate(*stat["beak"]), "crown_recall": _rate(*stat["crown"]),
           "legs_recall": _rate(*stat["legs"]),
           "wing_drift_eye_rate": _rate(drift, n_eye), "wing_beats_eye_rate": _rate(beats, n_eye)}
    for name, s in sim.items():
        res[name] = {"solved_rate": _rate(s["solved"], n_eye), "hit_rate": _rate(s["hit"], n_eye),
                     "drift_rate": _rate(s["drift"], n_eye), "med_px": med(s["errs"])}
    res["geom"].update({f"tier{k}_rate": _rate(v, n_eye) for k, v in tiers.items()})
    return res


def _cold_eye(u) -> Optional[tuple]:
    """Eye position if body >= .45, eye >= .38 and beak/crown >= .30 within 45 px."""
    if not any(b[0] >= 0.45 for b in u["body"]):
        return None
    for e in u["eye"]:
        if e[0] >= 0.38 and any(a[0] >= 0.30 and math.hypot(e[1] - a[1], e[2] - a[2]) <= 45
                                for a in u["beak"] + u["crown"]):
            return e[1], e[2]
    return None


def eval_negative(raw: bytes, version: str, paths, bs: int, acc) -> Dict[str, Any]:
    """Frame 2 is frame 1 shifted by 2 px with mild sensor noise."""
    ds = T.NegImageDataset(list(paths))
    any_fp = {t: 0 for t in THRESHOLDS}
    eye_fp = {t: 0 for t in THRESHOLDS}
    n = cold1 = cold2 = 0
    gen = torch.Generator().manual_seed(77)
    for batch in C.make_loader(ds, batch_size=bs, shuffle=False):
        x = batch["image"]
        x2 = torch.roll(x, shifts=(2, 2), dims=(2, 3))
        x2 = (x2 + 0.008 * torch.randn(x2.shape, generator=gen)).clamp(0, 1)
        first = simulate(raw, x, version, acc)
        second = simulate(raw, x2, version, acc)
        for u, v in zip(first, second):
            n += 1
            for t in THRESHOLDS:
                any_fp[t] += any(d[0] >= t for k in u if u[k] for d in u[k])
                eye_fp[t] += any(d[0] >= t for d in u["eye"])
            a, b = _cold_eye(u), _cold_eye(v)
            cold1 += a is not None
            cold2 += (a is not None and b is not None
                      and math.hypot(a[0] - b[0], a[1] - b[1]) <= 45)
    res: Dict[str, Any] = {"n": n}
    for t in THRESHOLDS:
        res[f"any_fp@{t:.2f}"] = _rate(any_fp[t], n)
        res[f"eye_fp@{t:.2f}"] = _rate(eye_fp[t], n)
    res["cold_start_fp_1frame"] = _rate(cold1, n)
    res["cold_start_fp_2frame"] = _rate(cold2, n)
    return res


# --------------------------------------------------------------------------
# contact sheets
# --------------------------------------------------------------------------
def find_torture(extra: Optional[str]) -> List[Path]:
    found = []
    for name in TORTURE:
        for root in ([extra] if extra else []) + list(TORTURE_ROOTS):
            hit = next((p for p in Path(root).rglob(name)), None) if Path(root).is_dir() else None
            if hit:
                found.append(hit)
                break
        else:
            print(f"[sheet] torture shot not found: {name} (use --torture-dir)", flush=True)
    return found


def contact_sheet(raws: Dict[str, bytes], samples, titles, bs: int, out: Path) -> None:
    if not samples:
        print(f"[sheet] nothing to draw for {out.name}", flush=True)
        return
    ds = PositiveSet(samples)
    sheet = Image.new("RGB", (768 * len(raws), 532 * len(samples)), (20, 20, 20))
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 16)
    except OSError:
        font = ImageFont.load_default()
    colours = (("body", (80, 160, 255)), ("head_box", (255, 60, 255)))
    for col, (name, raw) in enumerate(raws.items()):
        for start in range(0, len(ds), bs):
            idx = range(start, min(start + bs, len(ds)))
            batch = torch.stack([ds[i]["image"] for i in idx])
            for row, u in zip(idx, simulate(raw, batch, name, {"wraps": 0})):
                img, pts, vis, _ = ds.load(row)
                ox, oy = 768 * col, 532 * row
                sheet.paste(Image.fromarray(img).resize((768, 512), Image.BILINEAR), (ox, oy + 20))
                draw.text((ox + 4, oy), f"{name}  {titles[row]}", fill=(255, 255, 255), font=font)
                oy += 20

                def ring(x, y, r, colour):
                    draw.ellipse((ox + 2 * x - r, oy + 2 * y - r, ox + 2 * x + r, oy + 2 * y + r),
                                 outline=colour, width=2)

                for key, colour in colours:
                    for d in (u[key] or [])[:2]:
                        draw.rectangle((ox + 2 * d[1] - d[3], oy + 2 * d[2] - d[4],
                                        ox + 2 * d[1] + d[3], oy + 2 * d[2] + d[4]),
                                       outline=colour, width=2)
                for m in range(len(pts)):
                    for j in T.EYES:
                        if vis[m, j] > 0.5:
                            ring(*pts[m, j], 12, (0, 255, 0))
                for d in u["beak"][:2]:
                    ring(d[1], d[2], 4, (255, 150, 0))
                for d in u["crown"][:2]:
                    ring(d[1], d[2], 4, (0, 255, 255))
                for d in u["eye"]:
                    ring(d[1], d[2], 6, (255, 40, 40))
                pose = solve_geom(u)
                if pose:
                    ring(pose[0], pose[1], 18, (255, 230, 0))
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    print(f"[sheet] green=GT eye red=model eye yellow=geom eye -> {out}", flush=True)


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def _flatten(d, prefix: str = "") -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flatten(v, f"{prefix}{k}."))
        else:
            out[prefix + k] = v
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--torture-dir", default=None)
    ap.add_argument("--v4-bin", default=None)
    ap.add_argument("--tag", default="")
    args = ap.parse_args(argv)

    smoke = args.smoke
    bs = 2 if smoke else args.batch_size
    limit = args.steps * bs if smoke else None
    paths = {n: C.EXPORT_DIR / f for n, f in NAMES.items()}
    if args.v4_bin:
        paths["v4"] = Path(args.v4_bin)
    elif smoke:
        paths["v4"] = C.SMOKE_EXPORT_DIR / NAMES["v4"]
        if not paths["v3"].is_file():
            paths["v3"] = C.SMOKE_EXPORT_DIR / NAMES["v3"]
    for p in paths.values():
        if not p.is_file():
            ap.error(f"qdata not found: {p}")
    manifest = Path(args.manifest) if args.manifest else DATA_DIR / "manifest.json"
    if smoke and not args.manifest and (SMOKE_DATA_DIR / "manifest.json").is_file():
        manifest = SMOKE_DATA_DIR / "manifest.json"
    if not manifest.is_file():
        ap.error(f"manifest not found: {manifest}")
    records = load_manifest(manifest)
    real = [r for r in records if r["split"] == "eval"]
    out_dir = C.SMOKE_EXPORT_DIR if smoke else C.EXPORT_DIR
    stem = out_dir / f"bird_0x20_v3_vs_v4{args.tag}_silicon_eval"

    cub = T.load_cub("test", limit or 500)[:limit or 500]
    positives = {"cub_test": PositiveSet(cub),
                 "cub_rotated": PositiveSet(cub[:limit or 200], rotate=True)}
    nab15, nab7 = T.load_nabirds15(), V2.load_nabirds()
    if nab15 is not None and nab7 is not None:
        # same image list as the v3 evaluation, with 11-part labels attached
        by_path = {str(s.path): s for part in nab15 for s in part}
        chosen = V2.nabirds_eval_split(nab7[1], limit or 500, final=True)
        positives["nabirds_test"] = PositiveSet([by_path[str(it[0])] for it in chosen])
    elif not smoke:
        ap.error(f"NABirds not found under {V2.NABIRDS_DIR}")
    positives["eval_real_z8"] = PositiveSet([z8_sample(r) for r in real][:limit])
    neg_coco, _ = V2.load_coco_bird_index("val")
    _, _, neg_bird = V2.bird_negative_splits()
    negatives = {"neg_bird": neg_bird[:limit or 200],
                 "neg_coco": _even_subset(neg_coco[1::2], limit or 300)}

    results: Dict[str, Dict[str, Any]] = {}
    raws = {n: p.read_bytes() for n, p in paths.items()}
    for name, raw in raws.items():
        acc = {"wraps": 0}
        res: Dict[str, Any] = {k: eval_positive(raw, name, ds, bs, acc)
                               for k, ds in positives.items()}
        for k, lst in negatives.items():
            res[k] = eval_negative(raw, name, lst, bs, acc)
        res["wraps"] = acc["wraps"]
        results[name] = res
        print(f"[{name}] {paths[name]}\n{json.dumps(res, indent=2)}", flush=True)

    flat = {n: _flatten(r) for n, r in results.items()}
    keys = list(dict.fromkeys(k for f in flat.values() for k in f))
    lines = ["# Bird 0x20 v3 vs v4 silicon INT16 evaluation", "",
             "Real-Z8 ground truth is teacher pseudo-labels. `geom` is a host-side solver "
             "simulation, not firmware. v3 has no head_box / legs outputs. `eye_med_px` is over "
             "15 px hits only; `raw/geom.med_px` over all solved.", "",
             "| metric | " + " | ".join(flat) + " |", "|---|" + "---:|" * len(flat)]
    for k in keys:
        cells = [f"{f[k]:g}" if f.get(k) is not None else "-" for f in flat.values()]
        lines.append(f"| {k} | " + " | ".join(cells) + " |")
    table = "\n".join(lines)
    print("\n" + table, flush=True)
    stem.parent.mkdir(parents=True, exist_ok=True)
    stem.with_suffix(".json").write_text(json.dumps(
        {"qdata": {n: str(p) for n, p in paths.items()}, "manifest": str(manifest), **results},
        indent=2, ensure_ascii=False), encoding="utf-8")
    stem.with_suffix(".md").write_text(table + "\n", encoding="utf-8")

    diag = C.RUN_DIR / "bird_real_diag"
    suffix = ("_smoke" if smoke else "") + args.tag
    torture = find_torture(args.torture_dir)
    blank = [T.Sample(p, np.zeros((1, T.N_PTS, 2)), np.zeros((1, T.N_PTS)), np.zeros((1, 4)))
             for p in torture]
    contact_sheet(raws, blank, [p.name for p in torture], bs,
                  diag / f"v3_vs_v4_white_eyes{suffix}.png")
    by_key = {(r["species"], r["stem"]): r for r in records}
    rows = [by_key[(sp, st.lower())] for sp, st in DIAG_SHOTS if (sp, st.lower()) in by_key]
    contact_sheet(raws, [z8_sample(r) for r in rows],
                  [f"{r['species']} {r['stem']}" for r in rows], bs,
                  diag / f"v3_vs_v4_12hard{suffix}.png")

    bad = [n for n, r in results.items() if r["wraps"] != 0]
    if bad:
        print(f"[FAIL] non-zero INT16 wraps in {bad}", file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
