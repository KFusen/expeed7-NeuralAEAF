#!/usr/bin/env python3
"""
eval_bird_v3_qdata.py -- silicon INT16 comparison of bird 0x20 qdata (v1 / v2 / v3),
including wing-drift metrics, the blind real-Z8 split and a simulation of
np2k_bird_pose_solve().

"old" solver = exact port of np2k_bird_pose_solve() in z8_probe_np2k.c.
"new" solver = a PROPOSED head-consistency rule; it is not in the firmware.
Real-Z8 ground truth = teacher pseudo-labels, i.e. agreement with the teacher.

Smoke:  python eval_bird_v3_qdata.py --smoke --steps 2
Full:   python eval_bird_v3_qdata.py                 (or --compare v2 v3)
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
from typing import Any, Dict, List, Optional, Sequence           # noqa: E402

import numpy as np                                               # noqa: E402
import torch                                                     # noqa: E402
from PIL import Image, ImageDraw, ImageFont                      # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as C                                              # noqa: E402
import train_bird_skeleton_v2 as V2                              # noqa: E402
from eval_bird_v2_qdata import _flatten, eval_negatives, eval_wild  # noqa: E402
from prepare_z8_real_birds import (                              # noqa: E402
    DATA_DIR, DIAG_SHOTS, SMOKE_DATA_DIR, load_manifest, record_arrays,
)
from train_people_skeleton_v2 import _even_subset, _fast_to_np2k_input  # noqa: E402

VARIANT, N_KP = V2.VARIANT, V2.N_KP
NAMES = {"v1": "bird_skeleton_0x20.bin", "v2": "bird_skeleton_0x20_v2.bin",
         "v3": "bird_skeleton_0x20_v3.bin"}
FAR_PX = 22.0
MAX_BOXES = 16


# --------------------------------------------------------------------------
# firmware solver simulation
# --------------------------------------------------------------------------
def fw_boxes(dets) -> List[tuple]:
    """Top-16 ``(x, y, w, h, score_permille, cls)`` boxes in 384x256."""
    out = [(int(round(min(max(x, 0.0), 383.0))), int(round(min(max(y, 0.0), 255.0))),
            int(round(w)), int(round(h)), int(s * 1000), c)
           for c, v in dets.items() for s, x, y, w, h in v if s >= 0.25]
    return sorted(out, key=lambda b: -b[4])[:MAX_BOXES]


def _md(a, b) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])          # np2k_dist is Manhattan


def _mapped(x: int, y: int):
    return min((x * 43 + 1) >> 1, 8255), min((y * 43 + 1) >> 1, 5503)


def solve_old(b: List[tuple]):
    """np2k_bird_pose_solve() with no ROI and req_corr=0.  Returns (tier, ex, ey)."""
    best, rank = None, 0
    for e in b:
        if e[5] > 1 or e[4] < 360:
            continue
        corr = any(2 <= o[5] <= 7 and o[5] != 6 and o[4] >= 340 and _md(o, e) <= 90 for o in b)
        r = e[4] + (60 if corr else 0)
        if best is None or r > rank:
            best, rank = e, r
    if best is not None:
        return (1, *_mapped(best[0], best[1]))
    return _fallback(b, body_cls=(4, 5, 7))


def solve_new(b: List[tuple]):
    """Proposal: an eye needs a beak/crown (>= 250, <= 45 Manhattan) and, when a body
    box exists, must lie inside 1.15x of one.  Wings no longer act as "body"."""
    bodies = [o for o in b if o[5] == 7 and o[4] >= 340]
    best = None
    for e in b:
        if e[5] > 1 or e[4] < 360:
            continue
        if not any(o[5] in (2, 3) and o[4] >= 250 and _md(o, e) <= 45 for o in b):
            continue
        if bodies and not any(abs(e[0] - o[0]) <= 0.575 * o[2]
                              and abs(e[1] - o[1]) <= 0.575 * o[3] for o in bodies):
            continue
        if best is None or e[4] > best[4]:
            best = e
    if best is not None:
        return (1, *_mapped(best[0], best[1]))
    return _fallback(b, body_cls=(7,))


def _fallback(b: List[tuple], body_cls):
    """Tiers 2/3 of the firmware solver (strict '>' keeps the first maximum)."""
    beak = crown = body = None
    for o in b:
        x, y, s, c = o[0], o[1], o[4], o[5]
        if c == 2 and s >= 380 and (beak is None or s > beak[4]):
            beak = o
        elif c == 3 and s >= 380 and (crown is None or s > crown[4]):
            crown = o
        elif c in body_cls and s >= 360 and (body is None or s > body[4]):
            body = o
    if beak and crown and _md(beak, crown) <= 45:
        return (2, *_mapped(((3 * crown[0] + 2 * beak[0]) * 51) >> 8,
                            ((3 * crown[1] + 2 * beak[1]) * 51) >> 8))
    if crown and crown[4] >= 440 and body and _md(crown, body) <= 120:
        return (3, *_mapped(crown[0], crown[1]))
    if beak and beak[4] >= 400 and body and body[4] >= 400 and _md(beak, body) <= 90:
        return (3, *_mapped((3 * beak[0] + body[0]) >> 2, (3 * beak[1] + body[1]) >> 2))
    return None


# --------------------------------------------------------------------------
# evaluation
# --------------------------------------------------------------------------
class PositiveSet(torch.utils.data.Dataset):
    """``(path, kps (M,7,2), vis (M,7), boxes (M,4))`` items, all instances."""

    def __init__(self, items):
        self.items = list(items)

    def __len__(self) -> int:
        return len(self.items)

    def load(self, i: int):
        path, kps, vis, box = self.items[i]
        with Image.open(path) as im:
            ow, oh = im.size
            img = np.asarray(im.convert("RGB").resize((384, 256), Image.BILINEAR), dtype=np.uint8)
        sx, sy = 384 / ow, 256 / oh
        return img, kps * (sx, sy), vis, box * (sx, sy, sx, sy)

    def __getitem__(self, i: int) -> Dict[str, Any]:
        return {"image": torch.from_numpy(_fast_to_np2k_input(self.load(i)[0])), "i": i}


def simulate(raw: bytes, images: torch.Tensor, acc) -> List[dict]:
    q = C.p2q.run_qdata_int16(raw, images)
    acc["wraps"] += int(q["wraps"])
    h1 = q["head1_logits"].cpu().numpy()
    h2 = q["head2_logits"].cpu().numpy()
    spec = C.p2q.VARIANTS[VARIANT]
    return [C.decode_skeleton_boxes(h1[b], h2[b], spec, conf_thr=0.25) for b in range(len(h1))]


def eval_positive(raw: bytes, ds: PositiveSet, batch_size: int, acc) -> Dict[str, Any]:
    hits, seen = np.zeros(N_KP), np.zeros(N_KP)
    n_eye = eye_hit = drift = beats = n_body = body_hit = n_noeye = noeye_fire = 0
    errs: List[float] = []
    sim = {k: {"solved": 0, "hit": 0, "drift": 0, "tier1": 0} for k in ("old", "new")}
    for batch in C.make_loader(ds, batch_size=batch_size, shuffle=False):
        for i, dets in zip(batch["i"].tolist(), simulate(raw, batch["image"], acc)):
            _, kps, vis, boxes = ds.load(i)
            for m in range(len(kps)):
                for j in range(N_KP):
                    if vis[m, j] > 0.5:
                        seen[j] += 1
                        hits[j] += any(math.hypot(d[1] - kps[m, j, 0], d[2] - kps[m, j, 1]) < 15
                                       for d in dets[j][:2 * len(kps)])
                x, y, w, h = boxes[m]
                if w > 4 and h > 4:
                    n_body += 1
                    gt = (x + w / 2, y + h / 2, w, h)
                    body_hit += any(C.box_iou_cxcywh(d[1:], gt) >= 0.5
                                    for d in dets[7][:2 * len(kps)])
            eyes = kps[:, :2][vis[:, :2] > 0.5].reshape(-1, 2)
            preds = sorted(dets[0] + dets[1], reverse=True)
            if not len(eyes):
                n_noeye += 1
                noeye_fire += bool(preds)
                continue

            def dist(x, y):
                return float(np.hypot(eyes[:, 0] - x, eyes[:, 1] - y).min())

            n_eye += 1
            drift += any(dist(d[1], d[2]) > FAR_PX for d in preds)
            if preds:
                top = dist(preds[0][1], preds[0][2])
                beats += top > FAR_PX
                if top < 15:
                    eye_hit += 1
                    errs.append(top)
            boxes_fw = fw_boxes(dets)
            for name, solver in (("old", solve_old), ("new", solve_new)):
                pose = solver(boxes_fw)
                if pose is None:
                    continue
                d = dist(pose[1] * 384 / 8256, pose[2] * 256 / 5504)
                sim[name]["solved"] += 1
                sim[name]["tier1"] += pose[0] == 1
                sim[name]["hit"] += d < 15
                sim[name]["drift"] += d > FAR_PX

    def rate(a, b):
        return round(float(a) / max(b, 1), 4)

    return {
        "n": len(ds), "n_with_eye": n_eye, "n_without_eye": n_noeye,
        "eye_recall_15px": rate(eye_hit, n_eye),
        "eye_med_px": round(float(np.median(errs)) if errs else 999.0, 2),
        "body_recall_iou50": rate(body_hit, n_body),
        "kp_recall_15px": rate(hits.sum(), seen.sum()),
        "wing_drift_eye_rate": rate(drift, n_eye),
        "wing_beats_eye_rate": rate(beats, n_eye),
        "eye_fire_rate_without_gt_eye": rate(noeye_fire, n_noeye),
        "solver": {k: {f"{m}_rate": rate(v[m], n_eye) for m in v} for k, v in sim.items()},
    }


# --------------------------------------------------------------------------
# contact sheet
# --------------------------------------------------------------------------
def contact_sheet(raws: Dict[str, bytes], records, batch_size: int, out: Path) -> None:
    by_key = {(r["species"], r["stem"]): r for r in records}
    rows = [by_key[(sp, st.lower())] for sp, st in DIAG_SHOTS if (sp, st.lower()) in by_key]
    if not rows:
        print("[sheet] no diagnostic shots in the manifest", flush=True)
        return
    ds = PositiveSet([(r["path"], *record_arrays(r)) for r in rows])
    names = list(raws)
    sheet = Image.new("RGB", (384 * len(names), 276 * len(rows)), (20, 20, 20))
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 14)
    except OSError:
        font = ImageFont.load_default()
    for col, name in enumerate(names):
        for s in range(0, len(rows), batch_size):
            batch = [ds[i]["image"] for i in range(s, min(s + batch_size, len(rows)))]
            for k, dets in enumerate(simulate(raws[name], torch.stack(batch), {"wraps": 0})):
                row = s + k
                img, kps, vis, _ = ds.load(row)
                ox, oy = 384 * col, 276 * row
                sheet.paste(Image.fromarray(img), (ox, oy + 20))
                draw.text((ox + 4, oy + 2), f"{name}  {rows[row]['species']} {rows[row]['stem']}",
                          fill=(255, 255, 255), font=font)
                oy += 20

                def ring(x, y, r, color):
                    draw.ellipse((ox + x - r, oy + y - r, ox + x + r, oy + y + r),
                                 outline=color, width=2)

                for x, y in kps[:, :2][vis[:, :2] > 0.5]:
                    ring(x, y, 7, (0, 255, 0))             # teacher eye
                for d in dets[7][:2]:
                    draw.rectangle((ox + d[1] - d[3] / 2, oy + d[2] - d[4] / 2,
                                    ox + d[1] + d[3] / 2, oy + d[2] + d[4] / 2),
                                   outline=(80, 160, 255))
                for d in dets[0] + dets[1]:
                    ring(d[1], d[2], 3, (255, 40, 40))     # model eyes
                pose = solve_new(fw_boxes(dets))
                if pose:
                    ring(pose[1] * 384 / 8256, pose[2] * 256 / 5504, 11, (255, 220, 0))
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    print(f"[sheet] green=teacher eye, red=model eye, yellow=new solver -> {out}", flush=True)


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--compare", nargs="+", choices=list(NAMES), default=["v1", "v2", "v3"])
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--manifest", default=None)
    args = ap.parse_args(argv)

    smoke = args.smoke
    bs = 2 if smoke else args.batch_size
    limit = args.steps * bs if smoke else None
    paths = {n: C.EXPORT_DIR / NAMES[n] for n in args.compare}
    if smoke:
        for n in paths:
            alt = C.SMOKE_EXPORT_DIR / NAMES[n]
            if n == "v3" or not paths[n].is_file():
                paths[n] = alt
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
    stem = out_dir / "bird_0x20_v2_vs_v3_silicon_eval"

    cub = V2.BirdValDataset(max_samples=limit or 500)
    cub_items = [(C.CUB_DIR / "images" / rel, k.reshape(1, N_KP, 2), v.reshape(1, N_KP),
                  b.reshape(1, 4)) for rel, k, v, b in cub.base.items]
    positives = {"cub_test": PositiveSet(cub_items[:limit or 500])}
    nab = V2.load_nabirds()
    if nab is not None:
        positives["nabirds_test"] = PositiveSet(
            V2.nabirds_eval_split(nab[1], limit or 500, final=True))
    elif not smoke:
        ap.error(f"NABirds not found under {V2.NABIRDS_DIR}")
    positives["eval_real_z8"] = PositiveSet(
        [(r["path"], *record_arrays(r)) for r in real][:limit])
    neg_coco, wild = V2.load_coco_bird_index("val")
    wild = _even_subset(wild, limit or 200)
    _, _, neg_bird = V2.bird_negative_splits()
    neg_bird = neg_bird[:limit or 200]
    neg_coco = _even_subset(neg_coco[1::2], limit or 300)

    results: Dict[str, Dict[str, Any]] = {}
    raws = {n: p.read_bytes() for n, p in paths.items()}
    for name, raw in raws.items():
        acc = {"wraps": 0}
        res: Dict[str, Any] = {k: eval_positive(raw, ds, bs, acc) for k, ds in positives.items()}
        res["coco_wild"] = eval_wild(raw, wild, bs, 0.25, acc)
        res["neg_bird"] = eval_negatives(raw, neg_bird, bs, acc)
        res["neg_coco"] = eval_negatives(raw, neg_coco, bs, acc)
        res["wraps"] = acc["wraps"]
        results[name] = res
        print(f"[{name}] {paths[name]}\n{json.dumps(res, indent=2)}", flush=True)

    flat = {n: _flatten(r) for n, r in results.items()}
    names = list(flat)
    lines = ["# Bird 0x20 silicon INT16 evaluation", "",
             "Real-Z8 ground truth is teacher pseudo-labels. `solver.new` is a proposed rule, "
             "not firmware.", "",
             "| metric | " + " | ".join(names) + " |",
             "|---|" + "---:|" * len(names)]
    lines += [f"| {k} | " + " | ".join(f"{flat[n][k]:g}" if k in flat[n] else "-" for n in names)
              + " |" for k in flat[names[0]]]
    table = "\n".join(lines)
    print("\n" + table, flush=True)
    stem.parent.mkdir(parents=True, exist_ok=True)
    stem.with_suffix(".json").write_text(json.dumps(
        {"qdata": {n: str(p) for n, p in paths.items()}, "manifest": str(manifest), **results},
        indent=2, ensure_ascii=False), encoding="utf-8")
    stem.with_suffix(".md").write_text(table + "\n", encoding="utf-8")

    sheet_models = {n: raws[n] for n in ("v2", "v3") if n in raws} or raws
    sheet_name = "v2_vs_v3_12hard_smoke.png" if smoke else "v2_vs_v3_12hard.png"
    contact_sheet(sheet_models, records, bs, C.RUN_DIR / "bird_real_diag" / sheet_name)

    bad = [n for n, r in results.items() if r["wraps"] != 0]
    if bad:
        print(f"[FAIL] non-zero INT16 wraps in {bad}", file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
