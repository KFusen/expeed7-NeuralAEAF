#!/usr/bin/env python3
"""
pseudo_label_people_yolo11x.py -- attach YOLO11x-pose keypoints to the ground-truth heads of
CrowdHuman (hbox) and WiderFace (face box) for train_people_skeleton_v3.py.

Output: {"source", "images": [{"path", "width", "height", "persons":
         [{"hbox": [x,y,w,h], "kps": [[x, y, conf] * 9], ...}]}]}   (conf 0 = not labelled)

Smoke:  python pseudo_label_people_yolo11x.py --smoke --steps 2
Full:   python pseudo_label_people_yolo11x.py --batch-size 32 --imgsz 640
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("TORCH_HOME", os.path.join(os.environ.get("Z8_TRAIN_ROOT", "."), "cache", "torch"))
os.environ.setdefault("YOLO_CONFIG_DIR", os.path.join(os.environ.get("Z8_TRAIN_ROOT", "."), "cache", "yolo"))
os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.environ.get("Z8_TRAIN_ROOT", "."), "cache", "matplotlib"))
os.environ.setdefault("YOLO_AUTOINSTALL", "false")        # no surprise pip installs
os.makedirs(os.environ["YOLO_CONFIG_DIR"], exist_ok=True)
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)
if os.environ.get("Z8_PYDEPS"): sys.path.insert(0, os.environ["Z8_PYDEPS"])
sys.dont_write_bytecode = True

import argparse                                                  # noqa: E402
import json                                                      # noqa: E402
import math                                                      # noqa: E402
from pathlib import Path                                         # noqa: E402
from typing import Any, Dict, List, Optional, Sequence, Tuple    # noqa: E402

import numpy as np                                               # noqa: E402
import torch                                                     # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as C                                              # noqa: E402

DATA_ROOT = C.WORKSPACE / "datasets"
WEIGHTS = C.WORKSPACE / "cache" / "yolo" / "yolo11x-pose.pt"
COCO_TO_CANON = (1, 2, 0, 3, 4, 5, 6, 7, 8)
KP_CONF = 0.40
Box = Sequence[float]


class RawImageDataset(torch.utils.data.Dataset):
    """Decoded BGR images (ultralytics' numpy convention), no EXIF rotation."""

    def __init__(self, paths: Sequence[str]):
        self.paths = list(paths)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> Tuple[int, np.ndarray]:
        from PIL import Image
        with Image.open(self.paths[i]) as im:
            return i, np.ascontiguousarray(np.asarray(im.convert("RGB"))[:, :, ::-1])


def _keep_list(batch):
    return batch


def _clip_xywh(box: Box, w: int, h: int) -> List[float]:
    x1, y1 = max(float(box[0]), 0.0), max(float(box[1]), 0.0)
    x2, y2 = min(float(box[0] + box[2]), float(w)), min(float(box[1] + box[3]), float(h))
    return [x1, y1, max(x2 - x1, 0.0), max(y2 - y1, 0.0)]


def _iou_xyxy_xywh(a: Box, b: Box) -> float:
    iw = max(0.0, min(a[2], b[0] + b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + b[2] * b[3] - inter
    return inter / max(union, 1e-9)


def _inside(x: float, y: float, box: Box, margin: float) -> bool:
    bx, by, bw, bh = box
    return (bx - margin * bw <= x <= bx + bw * (1 + margin)
            and by - margin * bh <= y <= by + bh * (1 + margin))


def _canon_kps(kp17: np.ndarray, w: int, h: int, head: Box, face_margin: float) -> np.ndarray:
    """COCO-17 -> canonical 9; face points far from the GT head are rejected."""
    out = np.zeros((9, 3))
    for j, src in enumerate(COCO_TO_CANON):
        x, y, conf = (float(v) for v in kp17[src])
        if conf < KP_CONF or not (0 <= x < w and 0 <= y < h):
            continue
        if j < 5 and not _inside(x, y, head, face_margin):
            continue
        out[j] = (x, y, conf)
    return out


def match_crowdhuman(persons: List[dict], boxes: np.ndarray, kps: np.ndarray,
                     w: int, h: int) -> int:
    cands = []
    for i, p in enumerate(persons):
        hx, hy, hw, hh = p["hbox"]
        cx, cy = hx + hw / 2, hy + hh / 2
        for d, box in enumerate(boxes):
            iou = max(_iou_xyxy_xywh(box, p["vbox"]), _iou_xyxy_xywh(box, p["fbox"]))
            if iou >= 0.25:
                cands.append((1.0 + iou, i, d))          # IoU matches take priority
            elif box[0] <= cx <= box[2] and box[1] <= cy <= (box[1] + box[3]) / 2:
                cands.append((iou, i, d))                # head in the upper half
    done_p, done_d = set(), set()
    for _, i, d in sorted(cands, reverse=True):
        if i not in done_p and d not in done_d:
            persons[i]["kps"] = _canon_kps(kps[d], w, h, persons[i]["hbox"], 0.35).tolist()
            done_p.add(i)
            done_d.add(d)
    return len(done_p)


def match_widerface(persons: List[dict], boxes: np.ndarray, kps: np.ndarray,
                    w: int, h: int) -> int:
    cands = []
    for d, det in enumerate(kps):
        face = [(float(x), float(y)) for x, y, c in det[:5] if c >= KP_CONF]
        if not face:
            continue
        for i, p in enumerate(persons):
            n_in = sum(_inside(x, y, p["hbox"], 0.125) for x, y in face)   # box grown 25%
            if n_in * 2 >= len(face):
                cands.append((n_in, n_in / len(face), i, d))
    done_p, done_d = set(), set()
    for _, _, i, d in sorted(cands, reverse=True):
        if i not in done_p and d not in done_d:
            persons[i]["kps"] = _canon_kps(kps[d], w, h, persons[i]["hbox"], 0.125).tolist()
            done_p.add(i)
            done_d.add(d)
    return len(done_p)


def _face_to_head(box: Box, w: int, h: int) -> List[float]:
    """WiderFace face box -> full-head box (COCO / CrowdHuman convention)."""
    x, y, bw, bh = box
    cx, cy = x + 0.5 * bw, y + 0.5 * bh - 0.08 * bh
    nw, nh = 1.18 * bw, 1.22 * bh
    return _clip_xywh([cx - 0.5 * nw, cy - 0.5 * nh, nw, nh], w, h)


def read_crowdhuman(root: Path, limit: Optional[int]) -> List[Dict[str, Any]]:
    index: Dict[str, str] = {}
    for folder, _, files in os.walk(root):                 # one scan, any nesting
        for name in files:
            if name.lower().endswith((".jpg", ".jpeg", ".png")):
                index[os.path.splitext(name)[0]] = os.path.join(folder, name)
    records: List[Dict[str, Any]] = []
    with open(root / "annotation_train.odgt", "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            path = index.get(row["ID"])
            if path is None:
                continue
            persons = [{"hbox": g["hbox"], "fbox": g.get("fbox", g["hbox"]),
                        "vbox": g.get("vbox", g["hbox"])}
                       for g in row["gtboxes"]
                       if g.get("tag") == "person" and g.get("extra", {}).get("ignore", 0) != 1
                       and g.get("head_attr", {}).get("ignore", 0) != 1 and "hbox" in g]
            if persons:
                records.append({"path": path, "persons": persons})
                if limit and len(records) >= limit:
                    break
    return records


def read_widerface(root: Path, limit: Optional[int]) -> List[Dict[str, Any]]:
    lines = (root / "wider_face_split" / "wider_face_train_bbx_gt.txt").read_text(
        encoding="utf-8").splitlines()
    img_root = root / "WIDER_train" / "images"
    records: List[Dict[str, Any]] = []
    i = 0
    while i + 1 < len(lines):
        rel, n = lines[i].strip(), int(lines[i + 1])
        rows = [[int(v) for v in ln.split()] for ln in lines[i + 2: i + 2 + n]]
        i += 2 + max(n, 1)                      # a 0-face entry still has one dummy row
        faces = [r[:4] for r in rows if r[7] == 0 and r[2] >= 16 and r[3] >= 16]
        path = img_root / rel
        if 1 <= len(faces) <= 12 and path.is_file():
            records.append({"path": str(path), "persons": [{"hbox": b} for b in faces]})
            if limit and len(records) >= limit:
                break
    return records


def label(model, records: List[Dict[str, Any]], source: str, out_path: Path,
          batch_size: int, imgsz: int, num_workers: int) -> None:
    loader = torch.utils.data.DataLoader(
        RawImageDataset([r["path"] for r in records]), batch_size=batch_size, shuffle=False,
        num_workers=num_workers, persistent_workers=(num_workers > 0), collate_fn=_keep_list)
    images: List[Dict[str, Any]] = []
    n_inst = n_matched = n_back = n_kp = 0
    for bi, batch in enumerate(loader):
        with torch.amp.autocast("cuda", dtype=torch.float16):     # fp16 without half=
            results = model.predict([img for _, img in batch], imgsz=imgsz, conf=0.20,
                                    iou=0.55, device=0, verbose=False)
        for (idx, img), res in zip(batch, results):
            rec = records[idx]
            h, w = img.shape[:2]
            persons = []
            for p in rec["persons"]:
                hbox = _clip_xywh(p["hbox"], w, h)
                if hbox[2] < 10 or hbox[3] < 10:
                    continue
                entry = {"hbox": hbox, "kps": np.zeros((9, 3)).tolist()}
                for key in ("fbox", "vbox"):
                    if key in p:
                        entry[key] = _clip_xywh(p[key], w, h)
                persons.append(entry)
            if not persons:
                continue
            if res.keypoints is not None and len(res.boxes):
                match = match_crowdhuman if source == "crowdhuman" else match_widerface
                n_matched += match(persons, res.boxes.xyxy.float().cpu().numpy(),
                                   res.keypoints.data.float().cpu().numpy(), w, h)
            if source == "widerface":      # after matching, which uses the tight face box
                for p in persons:
                    p["hbox"] = _face_to_head(p["hbox"], w, h)
            for p in persons:
                k = np.asarray(p["kps"])
                n_inst += 1
                n_kp += int((k[:, 2] > 0).sum())
                n_back += int(not (k[:5, 2] > 0).any())
            images.append({"path": rec["path"], "width": w, "height": h, "persons": persons})
        if (bi + 1) % 50 == 0:
            print(f"  [{source}] {bi + 1}/{len(loader)} batches", flush=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"source": source, "images": images},
                                   separators=(",", ":")), encoding="utf-8")
    print(f"[{source}] images={len(images)} instances={n_inst} yolo_matched={n_matched} "
          f"back_view_heads(no face kp)={n_back} "
          f"avg_kp_per_instance={n_kp / max(n_inst, 1):.2f} -> {out_path}", flush=True)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--num-workers", type=int, default=6)
    args = ap.parse_args(argv)

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    if not WEIGHTS.is_file():
        raise SystemExit(f"missing weights: {WEIGHTS}")
    from ultralytics import YOLO
    model = YOLO(str(WEIGHTS))

    smoke = args.smoke
    limit = 16 if smoke else None
    batch_size = max(1, math.ceil(16 / max(args.steps, 1))) if smoke else args.batch_size
    num_workers = 0 if smoke else args.num_workers
    out_dir = C.SMOKE_EXPORT_DIR if smoke else DATA_ROOT
    jobs = (
        ("crowdhuman", DATA_ROOT / "crowdhuman", "annotation_train.odgt",
         read_crowdhuman, "crowdhuman_yolo11x_v3.json"),
        ("widerface", DATA_ROOT / "wider_face",
         "wider_face_split/wider_face_train_bbx_gt.txt",
         read_widerface, "widerface_yolo11x_v3.json"),
    )
    for source, root, ann, reader, out_name in jobs:
        if not (root / ann).is_file():
            if not smoke:
                raise SystemExit(f"missing {root / ann}")
            print(f"[{source}] skipped: {root / ann} not found", flush=True)
            continue
        records = reader(root, limit)
        if not records:
            raise SystemExit(f"{source}: no usable images under {root}")
        label(model, records, source, out_dir / out_name, batch_size, args.imgsz, num_workers)
    return 0


if __name__ == "__main__":
    sys.exit(main())
